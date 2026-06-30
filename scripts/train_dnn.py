"""Train the final PyTorch DNN pressure surrogate."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.getenv("TMPDIR", "/tmp")) / "matplotlib"))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader

from cp_surrogate.data import CASE_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMNS
from cp_surrogate.metrics import case_level_metrics, regression_metrics
from cp_surrogate.paths import FIGURES_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from cp_surrogate.plotting import plot_predicted_vs_true, plot_residuals
from cp_surrogate.pytorch_model import (
    CpMLP,
    PressureDataset,
    architecture_table,
    count_trainable_parameters,
    train_loop,
)
from cp_surrogate.split import case_based_split

DEFAULT_DATA_PATH = PROCESSED_DATA_DIR / "xflr5_pressures.csv"
DEFAULT_OUTPUT_DIR = MODELS_DIR / "dnn"
RANDOM_STATE = 42


@dataclass
class DNNRunConfig:
    """Configuration for one PyTorch DNN training run."""

    data_path: Path = DEFAULT_DATA_PATH
    output_dir: Path = DEFAULT_OUTPUT_DIR
    figures_dir: Path = FIGURES_DIR
    random_state: int = RANDOM_STATE
    hidden_sizes: tuple[int, ...] = (128, 128, 64)
    epochs: int = 120
    batch_size: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    patience: int | None = 20
    min_delta: float = 1e-5
    max_train_rows: int | None = None
    max_eval_rows: int | None = None
    evaluate_test: bool = True
    save_model: bool = True
    device: str = "auto"
    num_workers: int = 0
    sample_case: tuple[float, float, float] | None = (500_000.0, 0.0, 5.0)

    @classmethod
    def quick(
        cls,
        *,
        output_dir: Path = DEFAULT_OUTPUT_DIR,
        figures_dir: Path = FIGURES_DIR,
    ) -> "DNNRunConfig":
        """Return a smaller configuration suitable for notebooks and smoke runs."""

        return cls(
            output_dir=output_dir,
            figures_dir=figures_dir,
            epochs=30,
            batch_size=1024,
            patience=8,
            max_train_rows=40_000,
            max_eval_rows=None,
        )


@dataclass
class DNNRunResult:
    """In-memory outputs from a DNN training run."""

    output_dir: Path
    history: pd.DataFrame
    summary_metrics: pd.DataFrame
    target_metrics: pd.DataFrame
    case_metrics: pd.DataFrame
    architecture: pd.DataFrame
    test_predictions: pd.DataFrame
    sample_case_predictions: pd.DataFrame
    training_seconds: float = 0.0
    artifact_paths: dict[str, Path] = field(default_factory=dict)
    model: Any = field(default=None, repr=False)
    feature_scaler: Any = field(default=None, repr=False)
    target_scaler: Any = field(default=None, repr=False)


def load_pressure_dataframe(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the processed pressure table from CSV or pickle."""

    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {data_path}")
    if data_path.suffix == ".pkl":
        return pd.read_pickle(data_path)
    return pd.read_csv(data_path)


def _sample_rows(
    df: pd.DataFrame,
    max_rows: int | None,
    *,
    random_state: int,
) -> pd.DataFrame:
    if max_rows is None or len(df) <= max_rows:
        return df.copy()
    return df.sample(n=max_rows, random_state=random_state).sort_index().copy()


def _set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _make_loader(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    random_state: int,
    num_workers: int,
) -> DataLoader:
    dataset = PressureDataset(features, targets)
    generator = torch.Generator()
    generator.manual_seed(random_state)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=num_workers,
    )


def _predict_scaled(
    model: nn.Module,
    X_scaled: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X_scaled), batch_size):
            batch = torch.as_tensor(X_scaled[start : start + batch_size], dtype=torch.float32)
            batch = batch.to(device)
            predictions.append(model(batch).detach().cpu().numpy())
    return np.vstack(predictions)


def _prediction_frame(
    split_name: str,
    frame: pd.DataFrame,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    columns = list(dict.fromkeys([*CASE_COLUMNS, *FEATURE_COLUMNS, *TARGET_COLUMNS]))
    if "case_id" in frame.columns:
        columns.append("case_id")
    comparison = frame[columns].copy()
    comparison.insert(0, "split", split_name)
    for index, target in enumerate(TARGET_COLUMNS):
        comparison[f"{target}_pred"] = y_pred[:, index]
        comparison[f"{target}_error"] = comparison[target] - comparison[f"{target}_pred"]
    return comparison


def _evaluate_split(
    model: nn.Module,
    split_name: str,
    frame: pd.DataFrame,
    *,
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
    batch_size: int,
    device: torch.device,
    max_rows: int | None,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    eval_frame = _sample_rows(frame, max_rows, random_state=random_state)
    X_scaled = feature_scaler.transform(eval_frame[FEATURE_COLUMNS])
    y_true = eval_frame[TARGET_COLUMNS].to_numpy(dtype=float)
    y_pred_scaled = _predict_scaled(model, X_scaled, batch_size=batch_size, device=device)
    y_pred = target_scaler.inverse_transform(y_pred_scaled)
    y_true_scaled = target_scaler.transform(eval_frame[TARGET_COLUMNS])
    scaled_mse_loss = float(np.mean(np.square(y_true_scaled - y_pred_scaled)))

    metrics = regression_metrics(y_true, y_pred)
    summary = metrics[metrics["target"].eq("all_targets")].copy()
    summary["scaled_mse_loss"] = scaled_mse_loss
    target_metrics = metrics[~metrics["target"].eq("all_targets")].copy()
    for table in (summary, target_metrics):
        table.insert(0, "split", split_name)
        table.insert(0, "model", "pytorch_dnn")

    predictions = _prediction_frame(split_name, eval_frame, y_pred)
    case_metrics = case_level_metrics(predictions, model="pytorch_dnn", split=split_name)
    return summary, target_metrics, case_metrics, predictions


def _choose_sample_case(
    test_df: pd.DataFrame,
    sample_case: tuple[float, float, float] | None,
) -> pd.DataFrame:
    if sample_case is not None:
        reynolds, flap_deg, alpha_deg = sample_case
        mask = (
            test_df["reynolds"].eq(reynolds)
            & test_df["flap_deg"].eq(flap_deg)
            & test_df["alpha_deg"].eq(alpha_deg)
        )
        if mask.any():
            return test_df.loc[mask].sort_values("x_percent").copy()

    first_case = test_df[list(CASE_COLUMNS)].drop_duplicates().iloc[0]
    mask = (
        test_df["reynolds"].eq(first_case["reynolds"])
        & test_df["alpha_deg"].eq(first_case["alpha_deg"])
        & test_df["flap_deg"].eq(first_case["flap_deg"])
    )
    return test_df.loc[mask].sort_values("x_percent").copy()


def _target_label(column: str) -> str:
    return column.removeprefix("cp_").replace("_", " ")


def _plot_training_history(history: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = history["epoch"].to_numpy(dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    axes[0].plot(epochs, history["train_loss"], label="train loss")
    axes[0].plot(epochs, history["val_loss"], label="validation loss")
    axes[0].set_title("MSE loss on scaled Cp targets")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["train_mae"], label="train MAE")
    axes[1].plot(epochs, history["val_mae"], label="validation MAE")
    axes[1].set_title("MAE in original Cp units")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_architecture(architecture: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    linear_layers = architecture[architecture["type"].eq("Linear")].reset_index(drop=True)
    labels = ["Input\n4 features"]
    for index, row in linear_layers.iterrows():
        if index == len(linear_layers) - 1:
            labels.append(f"Output\n{int(row['output_features'])} Cp values")
        else:
            labels.append(
                f"Dense {index + 1}\n{int(row['output_features'])} neurons\nReLU"
            )

    fig, ax = plt.subplots(figsize=(max(9, 2.2 * len(labels)), 3.8))
    ax.set_axis_off()
    x_positions = np.linspace(0.07, 0.93, len(labels))
    y = 0.52
    box_width = min(0.16, 0.74 / len(labels))
    box_height = 0.34
    colors = ["#d9edf7", "#e7f4df", "#e7f4df", "#e7f4df", "#fde2cf"]

    for index, (x, label) in enumerate(zip(x_positions, labels, strict=True)):
        patch = FancyBboxPatch(
            (x - box_width / 2, y - box_height / 2),
            box_width,
            box_height,
            boxstyle="round,pad=0.025,rounding_size=0.025",
            linewidth=1.2,
            edgecolor="#3a3a3a",
            facecolor=colors[index % len(colors)],
            transform=ax.transAxes,
        )
        ax.add_patch(patch)
        ax.text(x, y, label, ha="center", va="center", fontsize=10, transform=ax.transAxes)
        if index < len(labels) - 1:
            arrow = FancyArrowPatch(
                (x + box_width / 2 + 0.008, y),
                (x_positions[index + 1] - box_width / 2 - 0.008, y),
                arrowstyle="->",
                mutation_scale=14,
                linewidth=1.2,
                color="#3a3a3a",
                transform=ax.transAxes,
            )
            ax.add_patch(arrow)

    total_parameters = int(architecture["parameters"].sum())
    ax.text(
        0.5,
        0.12,
        f"Trainable parameters: {total_parameters:,}",
        ha="center",
        va="center",
        fontsize=11,
        transform=ax.transAxes,
    )
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_residuals_vs_predicted(predictions: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), squeeze=False)
    for axis, target in zip(axes.ravel(), TARGET_COLUMNS, strict=True):
        axis.scatter(
            predictions[f"{target}_pred"],
            predictions[f"{target}_error"],
            s=10,
            alpha=0.42,
        )
        axis.axhline(0.0, color="black", linewidth=1)
        axis.set_title(_target_label(target))
        axis.set_xlabel("Predicted Cp")
        axis.set_ylabel("Residual true - predicted")
        axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_sample_case_cp(predictions: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    case = predictions.sort_values("x_percent")
    x = case["x_percent"].to_numpy(dtype=float) / 100.0
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=True)
    for axis, kind in zip(axes, ("inviscid", "viscous"), strict=True):
        for surface, linestyle in (("upper", "--"), ("lower", "-")):
            target = f"cp_{surface}_{kind}"
            axis.plot(
                x,
                case[target],
                linestyle=linestyle,
                linewidth=2.0,
                label=f"true {surface}",
            )
            axis.plot(
                x,
                case[f"{target}_pred"],
                linestyle=linestyle,
                linewidth=1.5,
                color="black",
                alpha=0.75,
                label=f"pred {surface}",
            )
        axis.set_title(f"{kind.title()} Cp")
        axis.set_xlabel("x/c")
        axis.set_ylabel("Cp")
        axis.invert_yaxis()
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_worst_cases(case_metrics: pd.DataFrame, output_path: Path, *, top_n: int = 12) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    worst = case_metrics[case_metrics["split"].eq("test")].head(top_n).copy()
    worst["case"] = (
        "Re="
        + (worst["reynolds"] / 1_000_000.0).map("{:.1f}M".format)
        + ", a="
        + worst["alpha_deg"].map("{:g}".format)
        + ", d="
        + worst["flap_deg"].map("{:g}".format)
    )
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh(worst["case"][::-1], worst["case_rmse"][::-1], color="#52796f")
    ax.set_xlabel("Case RMSE")
    ax.set_title("Worst test cases by RMSE")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.device):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _config_payload(config: DNNRunConfig) -> dict[str, Any]:
    payload = asdict(config)
    payload["data_path"] = str(config.data_path)
    payload["output_dir"] = str(config.output_dir)
    payload["figures_dir"] = str(config.figures_dir)
    payload["hidden_sizes"] = list(config.hidden_sizes)
    return payload


def _save_outputs(
    result: DNNRunResult,
    *,
    config: DNNRunConfig,
    device: torch.device,
    training_seconds: float,
) -> None:
    output_dir = result.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config.figures_dir.mkdir(parents=True, exist_ok=True)

    artifact_paths = {
        "history": output_dir / "dnn_history.csv",
        "summary_metrics": output_dir / "dnn_summary_metrics.csv",
        "target_metrics": output_dir / "dnn_target_metrics.csv",
        "case_metrics": output_dir / "dnn_case_metrics.csv",
        "architecture": output_dir / "dnn_architecture.csv",
        "summary_json": output_dir / "dnn_summary.json",
        "architecture_plot": config.figures_dir / "dnn_architecture.png",
        "history_plot": config.figures_dir / "dnn_training_history.png",
    }
    if config.save_model:
        artifact_paths.update(
            {
                "model": output_dir / "dnn_model.pt",
                "scalers": output_dir / "dnn_scalers.joblib",
            }
        )
    if not result.test_predictions.empty:
        artifact_paths.update(
            {
                "test_predictions": output_dir / "dnn_test_predictions.csv",
                "predicted_vs_true_plot": config.figures_dir / "dnn_predicted_vs_true.png",
                "residuals_x_plot": config.figures_dir / "dnn_residuals_vs_x.png",
                "residuals_predicted_plot": config.figures_dir / "dnn_residuals_vs_predicted.png",
                "worst_cases_plot": config.figures_dir / "dnn_worst_case_rmse.png",
            }
        )
    if not result.sample_case_predictions.empty:
        artifact_paths.update(
            {
                "sample_case_predictions": output_dir / "dnn_sample_case_predictions.csv",
                "sample_case_plot": config.figures_dir / "dnn_sample_case_cp_curve.png",
            }
        )

    result.history.to_csv(artifact_paths["history"], index=False)
    result.summary_metrics.to_csv(artifact_paths["summary_metrics"], index=False)
    result.target_metrics.to_csv(artifact_paths["target_metrics"], index=False)
    result.case_metrics.to_csv(artifact_paths["case_metrics"], index=False)
    result.architecture.to_csv(artifact_paths["architecture"], index=False)
    if "test_predictions" in artifact_paths:
        result.test_predictions.to_csv(artifact_paths["test_predictions"], index=False)
    if "sample_case_predictions" in artifact_paths:
        result.sample_case_predictions.to_csv(
            artifact_paths["sample_case_predictions"],
            index=False,
        )

    _plot_architecture(result.architecture, artifact_paths["architecture_plot"])
    _plot_training_history(result.history, artifact_paths["history_plot"])
    if "predicted_vs_true_plot" in artifact_paths:
        plot_predicted_vs_true(
            result.test_predictions[TARGET_COLUMNS].to_numpy(dtype=float),
            result.test_predictions[[f"{target}_pred" for target in TARGET_COLUMNS]].to_numpy(
                dtype=float
            ),
            output_path=artifact_paths["predicted_vs_true_plot"],
            target_names=TARGET_COLUMNS,
        )
        plt.close("all")
        plot_residuals(result.test_predictions, output_path=artifact_paths["residuals_x_plot"])
        plt.close("all")
        _plot_residuals_vs_predicted(
            result.test_predictions,
            artifact_paths["residuals_predicted_plot"],
        )
        _plot_worst_cases(result.case_metrics, artifact_paths["worst_cases_plot"])
    if "sample_case_plot" in artifact_paths:
        _plot_sample_case_cp(result.sample_case_predictions, artifact_paths["sample_case_plot"])

    if config.save_model:
        torch.save(
            {
                "model_state_dict": result.model.state_dict(),
                "input_dim": len(FEATURE_COLUMNS),
                "output_dim": len(TARGET_COLUMNS),
                "hidden_sizes": tuple(config.hidden_sizes),
                "feature_columns": list(FEATURE_COLUMNS),
                "target_columns": list(TARGET_COLUMNS),
                "architecture": result.architecture.to_dict(orient="records"),
                "config": _config_payload(config),
            },
            artifact_paths["model"],
        )
        joblib.dump(
            {
                "feature_scaler": result.feature_scaler,
                "target_scaler": result.target_scaler,
                "feature_columns": list(FEATURE_COLUMNS),
                "target_columns": list(TARGET_COLUMNS),
            },
            artifact_paths["scalers"],
        )

    summary_payload = {
        "config": _config_payload(config),
        "device": str(device),
        "training_seconds": training_seconds,
        "trainable_parameters": int(result.architecture["parameters"].sum()),
        "metrics": result.summary_metrics.to_dict(orient="records"),
        "artifacts": {key: str(path) for key, path in artifact_paths.items()},
    }
    artifact_paths["summary_json"].write_text(
        json.dumps(summary_payload, indent=2, default=_json_default),
        encoding="utf-8",
    )
    result.artifact_paths.update(artifact_paths)


def run_dnn_training(config: DNNRunConfig | None = None) -> DNNRunResult:
    """Train the PyTorch DNN and return metrics plus saved artifact paths."""

    config = config or DNNRunConfig()
    _set_random_seed(config.random_state)
    device = _resolve_device(config.device)

    df = load_pressure_dataframe(config.data_path)
    train_df, val_df, test_df = case_based_split(df, random_state=config.random_state)
    train_fit_df = _sample_rows(
        train_df,
        config.max_train_rows,
        random_state=config.random_state,
    )
    val_fit_df = _sample_rows(
        val_df,
        config.max_eval_rows,
        random_state=config.random_state + 10,
    )

    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    X_train = feature_scaler.fit_transform(train_fit_df[FEATURE_COLUMNS])
    y_train = target_scaler.fit_transform(train_fit_df[TARGET_COLUMNS])
    X_val = feature_scaler.transform(val_fit_df[FEATURE_COLUMNS])
    y_val = target_scaler.transform(val_fit_df[TARGET_COLUMNS])

    train_loader = _make_loader(
        X_train,
        y_train,
        batch_size=config.batch_size,
        shuffle=True,
        random_state=config.random_state,
        num_workers=config.num_workers,
    )
    val_loader = _make_loader(
        X_val,
        y_val,
        batch_size=config.batch_size,
        shuffle=False,
        random_state=config.random_state,
        num_workers=config.num_workers,
    )

    model = CpMLP(
        input_dim=len(FEATURE_COLUMNS),
        output_dim=len(TARGET_COLUMNS),
        hidden_sizes=config.hidden_sizes,
    ).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    start = time.perf_counter()
    history = train_loop(
        model,
        train_loader,
        val_loader,
        optimizer,
        loss_fn,
        config.epochs,
        device,
        inverse_target_transform=target_scaler.inverse_transform,
        patience=config.patience,
        min_delta=config.min_delta,
        restore_best_weights=True,
    )
    training_seconds = time.perf_counter() - start

    split_frames = {"train": train_df, "validation": val_df}
    if config.evaluate_test:
        split_frames["test"] = test_df
    summary_tables = []
    target_tables = []
    case_tables = []
    prediction_tables = {}
    for split_index, (split_name, split_df) in enumerate(split_frames.items()):
        summary, target_metrics, case_metrics, predictions = _evaluate_split(
            model,
            split_name,
            split_df,
            feature_scaler=feature_scaler,
            target_scaler=target_scaler,
            batch_size=config.batch_size,
            device=device,
            max_rows=config.max_eval_rows,
            random_state=config.random_state + 100 + split_index,
        )
        summary_tables.append(summary)
        target_tables.append(target_metrics)
        case_tables.append(case_metrics)
        prediction_tables[split_name] = predictions

    test_predictions = prediction_tables.get("test", pd.DataFrame())
    sample_case_predictions = pd.DataFrame()
    if config.evaluate_test:
        sample_case_df = _choose_sample_case(test_df, config.sample_case)
        _, _, _, sample_case_predictions = _evaluate_split(
            model,
            "sample_case",
            sample_case_df,
            feature_scaler=feature_scaler,
            target_scaler=target_scaler,
            batch_size=config.batch_size,
            device=device,
            max_rows=None,
            random_state=config.random_state + 200,
        )

    architecture = pd.DataFrame(architecture_table(model))
    result = DNNRunResult(
        output_dir=config.output_dir,
        history=pd.DataFrame(history),
        summary_metrics=pd.concat(summary_tables, ignore_index=True),
        target_metrics=pd.concat(target_tables, ignore_index=True),
        case_metrics=pd.concat(case_tables, ignore_index=True),
        architecture=architecture,
        test_predictions=test_predictions,
        sample_case_predictions=sample_case_predictions,
        training_seconds=training_seconds,
        model=model,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
    )
    _save_outputs(result, config=config, device=device, training_seconds=training_seconds)
    return result


def _parse_hidden_sizes(value: str) -> tuple[int, ...]:
    try:
        sizes = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("hidden sizes must be comma-separated integers") from exc
    if not sizes or any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError("hidden sizes must contain positive integers")
    return sizes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--quick", action="store_true", help="Use a smaller smoke-run config.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--hidden-sizes", type=_parse_hidden_sizes, default=None)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-eval-rows", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--skip-test-eval",
        action="store_true",
        help="Only evaluate train/validation splits. Useful for hyperparameter tuning.",
    )
    parser.add_argument("--no-save-model", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = (
        DNNRunConfig.quick(output_dir=args.output_dir, figures_dir=args.figures_dir)
        if args.quick
        else DNNRunConfig(output_dir=args.output_dir, figures_dir=args.figures_dir)
    )
    config.data_path = args.data_path
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
    if args.weight_decay is not None:
        config.weight_decay = args.weight_decay
    if args.patience is not None:
        config.patience = args.patience
    if args.hidden_sizes is not None:
        config.hidden_sizes = args.hidden_sizes
    if args.max_train_rows is not None:
        config.max_train_rows = args.max_train_rows
    if args.max_eval_rows is not None:
        config.max_eval_rows = args.max_eval_rows
    if args.device is not None:
        config.device = args.device
    if args.skip_test_eval:
        config.evaluate_test = False
    config.save_model = not args.no_save_model

    result = run_dnn_training(config)
    print("\nPyTorch DNN architecture:")
    print(result.architecture.to_string(index=False))
    print(f"\nTrainable parameters: {count_trainable_parameters(result.model):,}")
    print("\nSummary metrics:")
    print(
        result.summary_metrics[["split", "rmse", "mae", "r2", "max_abs_error"]]
        .sort_values("split")
        .to_string(index=False)
    )
    print(f"\nArtifacts written to: {result.output_dir}")


if __name__ == "__main__":
    main()
