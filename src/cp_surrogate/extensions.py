"""Optional extension analyses for the Cp surrogate project."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from cp_surrogate.data import CASE_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMNS
from cp_surrogate.evaluation import load_saved_dnn, predict_saved_dnn
from cp_surrogate.metrics import regression_metrics
from cp_surrogate.models import feature_target_arrays, make_random_forest_regressor
from cp_surrogate.split import case_based_split

try:
    import torch
    from torch import nn
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - exercised only before dependencies exist.
    torch = None
    nn = None
    Dataset = object


CASE_FEATURE_COLUMNS = ("reynolds", "alpha_deg", "flap_deg")


@dataclass
class CurveSequenceData:
    """Case-level tensors for complete pressure-curve prediction."""

    case_table: pd.DataFrame
    x_grid: np.ndarray
    case_features: np.ndarray
    curves: np.ndarray
    target_columns: tuple[str, ...]


def build_curve_sequence_data(
    df: pd.DataFrame,
    *,
    case_feature_columns: tuple[str, ...] = CASE_FEATURE_COLUMNS,
    target_columns: tuple[str, ...] = tuple(TARGET_COLUMNS),
    x_column: str = "x_percent",
) -> CurveSequenceData:
    """Convert row-wise Cp records into one fixed-length curve per case.

    Missing chordwise stations are filled by linear interpolation within the
    same aerodynamic case. The resulting tensors have shapes:
    ``case_features=(n_cases, n_case_features)`` and
    ``curves=(n_cases, n_x, n_targets)``.
    """

    required = [*case_feature_columns, x_column, *target_columns]
    _require_columns(df, required)
    x_grid = np.sort(df[x_column].astype(float).unique())
    case_rows = []
    curve_rows = []

    for case_key, group in df.groupby(list(case_feature_columns), sort=True):
        if not isinstance(case_key, tuple):
            case_key = (case_key,)
        case_rows.append(dict(zip(case_feature_columns, case_key, strict=True)))
        curve = (
            group.groupby(x_column, sort=True)[list(target_columns)]
            .mean()
            .reindex(x_grid)
            .interpolate(method="index", limit_direction="both")
        )
        curve_rows.append(curve.to_numpy(dtype=float))

    case_table = pd.DataFrame(case_rows)
    return CurveSequenceData(
        case_table=case_table,
        x_grid=x_grid,
        case_features=case_table[list(case_feature_columns)].to_numpy(dtype=float),
        curves=np.stack(curve_rows).astype(float),
        target_columns=tuple(target_columns),
    )


if nn is not None:

    class CurveSequenceDataset(Dataset):
        """Torch dataset of complete pressure curves."""

        def __init__(self, case_features, curves):
            self.case_features = torch.as_tensor(case_features, dtype=torch.float32)
            self.curves = torch.as_tensor(curves, dtype=torch.float32)
            if self.case_features.ndim != 2:
                raise ValueError("case_features must be a 2D array.")
            if self.curves.ndim != 3:
                raise ValueError("curves must be a 3D array: cases x x_grid x targets.")
            if len(self.case_features) != len(self.curves):
                raise ValueError("case_features and curves must contain the same cases.")

        def __len__(self):
            return self.curves.shape[0]

        def __getitem__(self, index):
            return self.case_features[index], self.curves[index]

    class CpCurveSequenceModel(nn.Module):
        """GRU decoder that predicts a complete Cp curve from case conditions."""

        def __init__(
            self,
            case_feature_dim: int = len(CASE_FEATURE_COLUMNS),
            hidden_size: int = 128,
            output_dim: int = len(TARGET_COLUMNS),
            recurrent_layers: int = 1,
        ):
            super().__init__()
            self.case_encoder = nn.Sequential(
                nn.Linear(case_feature_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
            )
            self.x_encoder = nn.Sequential(nn.Linear(1, hidden_size), nn.ReLU())
            self.decoder = nn.GRU(
                input_size=2 * hidden_size,
                hidden_size=hidden_size,
                num_layers=recurrent_layers,
                batch_first=True,
            )
            self.output = nn.Linear(hidden_size, output_dim)

        def forward(self, case_features, x_grid):
            if x_grid.ndim == 1:
                x_values = x_grid.view(1, -1, 1).expand(case_features.shape[0], -1, -1)
            elif x_grid.ndim == 2:
                x_values = x_grid.unsqueeze(-1)
            else:
                x_values = x_grid
            case_code = self.case_encoder(case_features).unsqueeze(1)
            case_code = case_code.expand(-1, x_values.shape[1], -1)
            x_code = self.x_encoder(x_values)
            sequence_input = torch.cat([case_code, x_code], dim=-1)
            decoded, _ = self.decoder(sequence_input)
            return self.output(decoded)

else:

    class CurveSequenceDataset:  # type: ignore[no-redef]
        """Placeholder used before PyTorch is installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError("Install torch before using CurveSequenceDataset.")

    class CpCurveSequenceModel:  # type: ignore[no-redef]
        """Placeholder used before PyTorch is installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError("Install torch before using CpCurveSequenceModel.")


def curve_smoothness_penalty(curves) -> Any:
    """Return mean squared second difference along the chordwise dimension."""

    if torch is not None and isinstance(curves, torch.Tensor):
        if curves.shape[1] < 3:
            return curves.new_tensor(0.0)
        second_difference = curves[:, 2:, :] - 2.0 * curves[:, 1:-1, :] + curves[:, :-2, :]
        return torch.mean(second_difference.square())

    array = np.asarray(curves, dtype=float)
    if array.shape[1] < 3:
        return 0.0
    second_difference = array[:, 2:, :] - 2.0 * array[:, 1:-1, :] + array[:, :-2, :]
    return float(np.mean(np.square(second_difference)))


def sequence_mse_with_smoothness(
    prediction,
    target,
    *,
    smoothness_weight: float = 0.0,
) -> Any:
    """MSE sequence loss plus optional smoothness regularization."""

    if smoothness_weight < 0:
        raise ValueError("smoothness_weight must be non-negative.")
    if torch is not None and isinstance(prediction, torch.Tensor):
        mse = torch.mean((prediction - target).square())
        return mse + smoothness_weight * curve_smoothness_penalty(prediction)

    prediction_array = np.asarray(prediction, dtype=float)
    target_array = np.asarray(target, dtype=float)
    mse = float(np.mean(np.square(prediction_array - target_array)))
    return mse + smoothness_weight * curve_smoothness_penalty(prediction_array)


def ensemble_prediction_summary(
    model_dirs: list[Path] | tuple[Path, ...],
    frame: pd.DataFrame,
    *,
    device: str = "cpu",
    batch_size: int = 8192,
) -> pd.DataFrame:
    """Return mean and standard deviation from multiple saved DNN checkpoints."""

    if len(model_dirs) < 1:
        raise ValueError("Pass at least one model directory.")
    predictions = []
    labels = []
    for model_dir in model_dirs:
        saved = load_saved_dnn(Path(model_dir), label=Path(model_dir).name, device=device)
        predictions.append(predict_saved_dnn(saved, frame, batch_size=batch_size))
        labels.append(saved.label)

    stacked = np.stack(predictions)
    summary = frame[list(FEATURE_COLUMNS)].copy()
    for target_index, target in enumerate(TARGET_COLUMNS):
        values = stacked[:, :, target_index]
        summary[f"{target}_mean"] = values.mean(axis=0)
        summary[f"{target}_std"] = values.std(axis=0, ddof=0)
        for model_index, label in enumerate(labels):
            summary[f"{target}_{label}"] = values[model_index]
    return summary


def compare_row_vs_case_split(
    df: pd.DataFrame,
    *,
    model_factory: Callable[[], Any] | None = None,
    max_train_rows: int | None = 30_000,
    max_test_rows: int | None = 20_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare row-random and case-based splits to expose leakage risk."""

    model_factory = model_factory or (
        lambda: make_random_forest_regressor(
            n_estimators=80,
            max_depth=20,
            min_samples_leaf=1,
            random_state=random_state,
            n_jobs=1,
        )
    )
    row_train, row_test = train_test_split(
        df,
        train_size=0.70,
        random_state=random_state,
        shuffle=True,
    )
    case_train, _, case_test = case_based_split(df, random_state=random_state)

    return pd.concat(
        [
            _fit_and_score_split(
                "row_random_split",
                row_train,
                row_test,
                model_factory=model_factory,
                max_train_rows=max_train_rows,
                max_test_rows=max_test_rows,
                random_state=random_state,
            ),
            _fit_and_score_split(
                "case_based_split",
                case_train,
                case_test,
                model_factory=model_factory,
                max_train_rows=max_train_rows,
                max_test_rows=max_test_rows,
                random_state=random_state,
            ),
        ],
        ignore_index=True,
    )


def _fit_and_score_split(
    split_strategy: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    model_factory: Callable[[], Any],
    max_train_rows: int | None,
    max_test_rows: int | None,
    random_state: int,
) -> pd.DataFrame:
    train_fit = _sample_rows(train_df, max_train_rows, random_state=random_state)
    test_eval = _sample_rows(test_df, max_test_rows, random_state=random_state + 1)
    X_train, y_train = feature_target_arrays(train_fit)
    X_test, y_test = feature_target_arrays(test_eval)
    model = model_factory()
    model.fit(X_train, y_train)
    y_pred = np.asarray(model.predict(X_test), dtype=float)
    metrics = regression_metrics(y_test, y_pred)
    summary = metrics[metrics["target"].eq("all_targets")].copy()
    summary.insert(0, "split_strategy", split_strategy)
    summary.insert(1, "train_rows", len(train_fit))
    summary.insert(2, "test_rows", len(test_eval))
    summary.insert(3, "unique_train_cases", _count_cases(train_fit))
    summary.insert(4, "unique_test_cases", _count_cases(test_eval))
    overlapping_cases = _overlapping_cases(train_fit, test_eval)
    summary.insert(5, "overlapping_cases", overlapping_cases)
    summary.insert(
        6,
        "test_case_overlap_fraction",
        overlapping_cases / max(_count_cases(test_eval), 1),
    )
    return summary


def _sample_rows(df: pd.DataFrame, max_rows: int | None, *, random_state: int) -> pd.DataFrame:
    if max_rows is None or len(df) <= max_rows:
        return df.copy()
    return df.sample(n=max_rows, random_state=random_state).sort_index().copy()


def _count_cases(df: pd.DataFrame) -> int:
    return int(df[list(CASE_COLUMNS)].drop_duplicates().shape[0])


def _overlapping_cases(train_df: pd.DataFrame, test_df: pd.DataFrame) -> int:
    train_cases = {
        tuple(row)
        for row in train_df[list(CASE_COLUMNS)].drop_duplicates().to_numpy(dtype=float)
    }
    test_cases = {
        tuple(row)
        for row in test_df[list(CASE_COLUMNS)].drop_duplicates().to_numpy(dtype=float)
    }
    return len(train_cases & test_cases)


def _require_columns(frame: pd.DataFrame, columns: list[str] | tuple[str, ...]) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"Dataframe is missing required columns: {missing}")
