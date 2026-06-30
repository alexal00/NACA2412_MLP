"""PyTorch DNN components for Cp prediction."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
    from torch import nn
except ImportError:  # Keeps static inspection friendly before dependencies are installed.
    torch = None
    Dataset = object
    nn = None

from cp_surrogate.data import TARGET_COLUMNS


if nn is not None:

    class PressureDataset(Dataset):
        """Tensor dataset for pressure-coefficient regression."""

        def __init__(self, features, targets):
            self.features = torch.as_tensor(features, dtype=torch.float32)
            self.targets = torch.as_tensor(targets, dtype=torch.float32)
            if self.features.ndim != 2:
                raise ValueError("features must be a 2D array.")
            if self.targets.ndim != 2:
                raise ValueError("targets must be a 2D array.")
            if len(self.features) != len(self.targets):
                raise ValueError("features and targets must have the same row count.")

        def __len__(self):
            return self.features.shape[0]

        def __getitem__(self, index):
            return self.features[index], self.targets[index]

    class CpMLP(nn.Module):
        """Small MLP mapping four inputs to lower/upper inviscid/viscous Cp outputs."""

        def __init__(
            self,
            input_dim=4,
            output_dim=len(TARGET_COLUMNS),
            hidden_sizes=(128, 128, 64),
        ):
            super().__init__()
            layers = []
            previous_dim = input_dim
            for hidden_dim in hidden_sizes:
                layers.append(nn.Linear(previous_dim, hidden_dim))
                layers.append(nn.ReLU())
                previous_dim = hidden_dim
            layers.append(nn.Linear(previous_dim, output_dim))
            self.network = nn.Sequential(*layers)

        def forward(self, x):
            return self.network(x)

else:

    class PressureDataset:  # type: ignore[no-redef]
        """Placeholder used before PyTorch is installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError("Install torch before using PressureDataset.")

    class CpMLP:  # type: ignore[no-redef]
        """Placeholder used before PyTorch is installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError("Install torch before using CpMLP.")


def _to_numpy(tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _mae_from_batches(
    predictions,
    targets,
    inverse_transform: Callable[[np.ndarray], np.ndarray] | None,
) -> float:
    pred_np = _to_numpy(predictions)
    target_np = _to_numpy(targets)
    if inverse_transform is not None:
        pred_np = inverse_transform(pred_np)
        target_np = inverse_transform(target_np)
    return float(np.mean(np.abs(target_np - pred_np)))


def _evaluate_loader(
    model,
    data_loader,
    loss_fn,
    device,
    inverse_transform: Callable[[np.ndarray], np.ndarray] | None,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    total_rows = 0
    with torch.no_grad():
        for features, targets in data_loader:
            features = features.to(device)
            targets = targets.to(device)
            predictions = model(features)
            loss = loss_fn(predictions, targets)
            batch_size = features.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_mae += _mae_from_batches(predictions, targets, inverse_transform) * batch_size
            total_rows += batch_size
    if total_rows == 0:
        raise ValueError("Cannot evaluate an empty DataLoader.")
    return total_loss / total_rows, total_mae / total_rows


def train_loop(
    model,
    train_loader,
    val_loader,
    optimizer,
    loss_fn,
    epochs,
    device,
    *,
    inverse_target_transform: Callable[[np.ndarray], np.ndarray] | None = None,
    patience: int | None = None,
    min_delta: float = 0.0,
    restore_best_weights: bool = True,
):
    """Train a PyTorch model and return epoch-wise loss and MAE history.

    The loss is computed in the tensor space supplied by the loaders. For this
    project that is usually standardized Cp. MAE is reported after
    ``inverse_target_transform`` when provided, so the history can be read in
    physical Cp units.
    """

    if torch is None:
        raise ImportError("Install torch before using train_loop.")

    history: list[dict[str, Any]] = []
    best_val_loss = np.inf
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_train_mae = 0.0
        total_train_rows = 0

        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            predictions = model(features)
            loss = loss_fn(predictions, targets)
            loss.backward()
            optimizer.step()

            batch_size = features.shape[0]
            total_train_loss += float(loss.item()) * batch_size
            total_train_mae += (
                _mae_from_batches(predictions, targets, inverse_target_transform) * batch_size
            )
            total_train_rows += batch_size

        if total_train_rows == 0:
            raise ValueError("Cannot train on an empty DataLoader.")

        train_loss = total_train_loss / total_train_rows
        train_mae = total_train_mae / total_train_rows
        val_loss, val_mae = _evaluate_loader(
            model,
            val_loader,
            loss_fn,
            device,
            inverse_target_transform,
        )

        improved = val_loss < best_val_loss - min_delta
        if improved:
            best_val_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_mae": train_mae,
                "val_mae": val_mae,
                "best_val_loss": best_val_loss,
            }
        )

        if patience is not None and epochs_without_improvement >= patience:
            break

    if restore_best_weights and best_state is not None:
        model.load_state_dict(best_state)

    return history


def architecture_table(model) -> list[dict[str, Any]]:
    """Return a compact layer-by-layer architecture description."""

    if nn is None:
        raise ImportError("Install torch before inspecting CpMLP.")

    rows: list[dict[str, Any]] = []
    for layer_index, layer in enumerate(model.network, start=1):
        if isinstance(layer, nn.Linear):
            rows.append(
                {
                    "layer": layer_index,
                    "type": "Linear",
                    "input_features": layer.in_features,
                    "output_features": layer.out_features,
                    "activation": "",
                    "parameters": layer.in_features * layer.out_features + layer.out_features,
                    "trainable": True,
                }
            )
        else:
            rows.append(
                {
                    "layer": layer_index,
                    "type": layer.__class__.__name__,
                    "input_features": np.nan,
                    "output_features": np.nan,
                    "activation": layer.__class__.__name__,
                    "parameters": 0,
                    "trainable": False,
                }
            )
    return rows


def count_trainable_parameters(model) -> int:
    """Return the number of trainable PyTorch parameters."""

    if torch is None:
        raise ImportError("Install torch before inspecting CpMLP.")
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))
