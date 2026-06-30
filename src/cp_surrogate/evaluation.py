"""Final evaluation helpers for saved Cp surrogate artifacts."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cp_surrogate.data import CASE_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMNS
from cp_surrogate.metrics import case_level_metrics, regression_metrics
from cp_surrogate.paths import FIGURES_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from cp_surrogate.pytorch_model import CpMLP
from cp_surrogate.split import case_based_split

try:
    import torch
except ImportError:  # pragma: no cover - exercised only before dependencies exist.
    torch = None


DEFAULT_DATA_PATH = PROCESSED_DATA_DIR / "xflr5_pressures.csv"
DEFAULT_BASELINE_DIR = MODELS_DIR / "baselines"
DEFAULT_DNN_BASELINE_DIR = MODELS_DIR / "dnn"
DEFAULT_ADVANCED_DNN_DIR = MODELS_DIR / "dnn_selected"
DEFAULT_FINAL_OUTPUT_DIR = MODELS_DIR / "final_comparison"
DEFAULT_FINAL_FIGURES_DIR = FIGURES_DIR / "final_comparison"
RANDOM_STATE = 42


@dataclass
class SavedDNN:
    """Loaded PyTorch surrogate and preprocessing artifacts."""

    model_dir: Path
    label: str
    model: Any
    feature_scaler: Any
    target_scaler: Any
    checkpoint: dict[str, Any]
    feature_columns: list[str]
    target_columns: list[str]
    device: Any


@dataclass
class DNNArtifactEvaluation:
    """Metrics and predictions recomputed from a saved DNN checkpoint."""

    label: str
    summary_metrics: pd.DataFrame
    target_metrics: pd.DataFrame
    case_metrics: pd.DataFrame
    predictions: pd.DataFrame
    model_dir: Path


@dataclass
class FinalComparisonResult:
    """Tables and plot paths for the final model comparison."""

    output_dir: Path
    figures_dir: Path
    summary_metrics: pd.DataFrame
    target_metrics: pd.DataFrame
    case_metrics: pd.DataFrame
    dnn_evaluations: dict[str, DNNArtifactEvaluation] = field(default_factory=dict)
    artifact_paths: dict[str, Path] = field(default_factory=dict)


def load_pressure_dataframe(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the processed pressure dataset."""

    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {data_path}")
    if data_path.suffix == ".pkl":
        return pd.read_pickle(data_path)
    return pd.read_csv(data_path)


def load_saved_dnn(
    model_dir: Path = DEFAULT_ADVANCED_DNN_DIR,
    *,
    label: str | None = None,
    device: str = "cpu",
) -> SavedDNN:
    """Load a saved ``scripts/train_dnn.py`` checkpoint and scalers."""

    if torch is None:
        raise ImportError("Install torch before loading saved DNN artifacts.")

    model_dir = Path(model_dir)
    model_path = model_dir / "dnn_model.pt"
    scaler_path = model_dir / "dnn_scalers.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Saved DNN checkpoint not found: {model_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Saved DNN scalers not found: {scaler_path}")

    resolved_device = torch.device(device)
    try:
        checkpoint = torch.load(model_path, map_location=resolved_device, weights_only=False)
    except TypeError:  # Older PyTorch versions do not accept weights_only.
        checkpoint = torch.load(model_path, map_location=resolved_device)
    scalers = joblib.load(scaler_path)

    feature_columns = list(checkpoint.get("feature_columns", scalers.get("feature_columns", FEATURE_COLUMNS)))
    target_columns = list(checkpoint.get("target_columns", scalers.get("target_columns", TARGET_COLUMNS)))
    hidden_sizes = tuple(checkpoint.get("hidden_sizes", (128, 128, 64)))

    model = CpMLP(
        input_dim=int(checkpoint.get("input_dim", len(feature_columns))),
        output_dim=int(checkpoint.get("output_dim", len(target_columns))),
        hidden_sizes=hidden_sizes,
    ).to(resolved_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return SavedDNN(
        model_dir=model_dir,
        label=label or model_dir.name,
        model=model,
        feature_scaler=scalers["feature_scaler"],
        target_scaler=scalers["target_scaler"],
        checkpoint=checkpoint,
        feature_columns=feature_columns,
        target_columns=target_columns,
        device=resolved_device,
    )


def predict_saved_dnn(
    saved: SavedDNN,
    frame: pd.DataFrame,
    *,
    batch_size: int = 8192,
) -> np.ndarray:
    """Predict unscaled Cp targets for a dataframe using a loaded DNN."""

    _require_columns(frame, saved.feature_columns)
    X_scaled = saved.feature_scaler.transform(frame[saved.feature_columns])
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X_scaled), batch_size):
            batch = torch.as_tensor(
                X_scaled[start : start + batch_size],
                dtype=torch.float32,
                device=saved.device,
            )
            predictions.append(saved.model(batch).detach().cpu().numpy())
    if not predictions:
        return np.empty((0, len(saved.target_columns)), dtype=float)
    return saved.target_scaler.inverse_transform(np.vstack(predictions))


def prediction_frame(
    frame: pd.DataFrame,
    y_pred: np.ndarray,
    *,
    model_name: str,
    split: str,
    target_columns: list[str] | tuple[str, ...] = TARGET_COLUMNS,
) -> pd.DataFrame:
    """Return true and predicted Cp values with case metadata."""

    columns = list(dict.fromkeys([*CASE_COLUMNS, *FEATURE_COLUMNS, *target_columns]))
    if "case_id" in frame.columns:
        columns.append("case_id")
    comparison = frame[columns].copy()
    comparison.insert(0, "split", split)
    comparison.insert(0, "model", model_name)
    for index, target in enumerate(target_columns):
        comparison[f"{target}_pred"] = y_pred[:, index]
        comparison[f"{target}_error"] = comparison[target] - comparison[f"{target}_pred"]
    return comparison


def evaluate_saved_dnn(
    model_dir: Path,
    *,
    df: pd.DataFrame | None = None,
    data_path: Path = DEFAULT_DATA_PATH,
    label: str | None = None,
    split: str = "test",
    random_state: int = RANDOM_STATE,
    device: str = "cpu",
    batch_size: int = 8192,
) -> DNNArtifactEvaluation:
    """Recompute metrics from a saved DNN checkpoint on a case-based split."""

    saved = load_saved_dnn(model_dir, label=label, device=device)
    frame = load_pressure_dataframe(data_path) if df is None else df.copy()
    train_df, val_df, test_df = case_based_split(frame, random_state=random_state)
    split_frames = {
        "train": train_df,
        "validation": val_df,
        "val": val_df,
        "test": test_df,
    }
    if split not in split_frames:
        raise ValueError(f"split must be one of {sorted(split_frames)}, got {split!r}.")
    eval_frame = split_frames[split]

    y_true = eval_frame[saved.target_columns].to_numpy(dtype=float)
    y_pred = predict_saved_dnn(saved, eval_frame, batch_size=batch_size)
    metrics = regression_metrics(y_true, y_pred, target_names=saved.target_columns)
    summary = metrics[metrics["target"].eq("all_targets")].copy()
    target_metrics = metrics[~metrics["target"].eq("all_targets")].copy()
    for table in (summary, target_metrics):
        table.insert(0, "split", "validation" if split == "val" else split)
        table.insert(0, "model", saved.label)
        table.insert(1, "artifact_dir", str(saved.model_dir))

    predictions = prediction_frame(
        eval_frame,
        y_pred,
        model_name=saved.label,
        split="validation" if split == "val" else split,
        target_columns=saved.target_columns,
    )
    cases = case_level_metrics(
        predictions,
        target_columns=saved.target_columns,
        model=saved.label,
        split="validation" if split == "val" else split,
    )
    cases.insert(1, "artifact_dir", str(saved.model_dir))
    return DNNArtifactEvaluation(
        label=saved.label,
        summary_metrics=summary,
        target_metrics=target_metrics,
        case_metrics=cases,
        predictions=predictions,
        model_dir=saved.model_dir,
    )


def predict_case_curve(
    *,
    reynolds: float,
    alpha_deg: float,
    flap_deg: float,
    model_dir: Path = DEFAULT_ADVANCED_DNN_DIR,
    points: int = 101,
    device: str = "cpu",
    batch_size: int = 8192,
) -> pd.DataFrame:
    """Predict a complete Cp curve for evenly spaced ``x_percent`` values."""

    if points < 2:
        raise ValueError("points must be at least 2.")
    saved = load_saved_dnn(model_dir, device=device)
    frame = pd.DataFrame(
        {
            "reynolds": float(reynolds),
            "alpha_deg": float(alpha_deg),
            "flap_deg": float(flap_deg),
            "x_percent": np.linspace(0.0, 100.0, points),
        }
    )
    y_pred = predict_saved_dnn(saved, frame, batch_size=batch_size)
    for index, target in enumerate(saved.target_columns):
        frame[f"{target}_pred"] = y_pred[:, index]
    return frame


def build_final_comparison(
    *,
    data_path: Path = DEFAULT_DATA_PATH,
    baseline_dir: Path = DEFAULT_BASELINE_DIR,
    dnn_baseline_dir: Path = DEFAULT_DNN_BASELINE_DIR,
    advanced_dnn_dir: Path = DEFAULT_ADVANCED_DNN_DIR,
    output_dir: Path = DEFAULT_FINAL_OUTPUT_DIR,
    figures_dir: Path = DEFAULT_FINAL_FIGURES_DIR,
    random_state: int = RANDOM_STATE,
    device: str = "cpu",
    batch_size: int = 8192,
) -> FinalComparisonResult:
    """Create final comparison tables and figures from baseline and DNN artifacts."""

    output_dir = Path(output_dir)
    figures_dir = Path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = load_pressure_dataframe(data_path)
    baseline_summary, baseline_targets, baseline_cases = _load_baseline_tables(
        Path(baseline_dir)
    )
    summary_tables = [_select_baseline_summary_rows(baseline_summary)]
    target_tables = [_select_baseline_target_rows(baseline_targets)]
    case_tables = [_select_baseline_case_rows(baseline_cases)]

    dnn_evaluations: dict[str, DNNArtifactEvaluation] = {}
    for label, directory in (
        ("baseline_dnn", Path(dnn_baseline_dir)),
        ("advanced_dnn", Path(advanced_dnn_dir)),
    ):
        if (directory / "dnn_model.pt").exists() and (directory / "dnn_scalers.joblib").exists():
            evaluation = evaluate_saved_dnn(
                directory,
                df=df,
                label=label,
                split="test",
                random_state=random_state,
                device=device,
                batch_size=batch_size,
            )
            dnn_evaluations[label] = evaluation
            summary_tables.append(evaluation.summary_metrics)
            target_tables.append(evaluation.target_metrics)
            case_tables.append(evaluation.case_metrics)

    summary_metrics = _clean_comparison_table(pd.concat(summary_tables, ignore_index=True))
    target_metrics = _clean_comparison_table(pd.concat(target_tables, ignore_index=True))
    case_metrics = _clean_comparison_table(pd.concat(case_tables, ignore_index=True))

    artifact_paths = {
        "summary_metrics": output_dir / "final_model_comparison.csv",
        "target_metrics": output_dir / "final_target_comparison.csv",
        "case_metrics": output_dir / "final_case_comparison.csv",
        "summary_plot": figures_dir / "final_model_rmse_mae.png",
        "target_plot": figures_dir / "final_target_rmse.png",
        "case_plot": figures_dir / "final_case_rmse_boxplot.png",
    }
    summary_metrics.to_csv(artifact_paths["summary_metrics"], index=False)
    target_metrics.to_csv(artifact_paths["target_metrics"], index=False)
    case_metrics.to_csv(artifact_paths["case_metrics"], index=False)

    _plot_summary_comparison(summary_metrics, artifact_paths["summary_plot"])
    _plot_target_heatmap(target_metrics, artifact_paths["target_plot"])
    _plot_case_rmse_boxplot(case_metrics, artifact_paths["case_plot"])
    sample_path = _plot_dnn_sample_curve(dnn_evaluations, figures_dir)
    if sample_path is not None:
        artifact_paths["dnn_sample_curve"] = sample_path

    return FinalComparisonResult(
        output_dir=output_dir,
        figures_dir=figures_dir,
        summary_metrics=summary_metrics,
        target_metrics=target_metrics,
        case_metrics=case_metrics,
        dnn_evaluations=dnn_evaluations,
        artifact_paths=artifact_paths,
    )


def _require_columns(frame: pd.DataFrame, columns: list[str] | tuple[str, ...]) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"Dataframe is missing required columns: {missing}")


def _load_baseline_tables(
    baseline_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = {
        "summary": baseline_dir / "baseline_summary_metrics.csv",
        "targets": baseline_dir / "baseline_target_metrics.csv",
        "cases": baseline_dir / "baseline_case_metrics.csv",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Baseline metrics not found. Run scripts/train_baselines.py first. "
            f"Missing: {missing}"
        )
    return (
        pd.read_csv(paths["summary"]),
        pd.read_csv(paths["targets"]),
        pd.read_csv(paths["cases"]),
    )


def _select_baseline_summary_rows(summary: pd.DataFrame) -> pd.DataFrame:
    test = summary[summary["split"].eq("test") & summary["target"].eq("all_targets")].copy()
    rows = []
    interpolators = test[test["model"].str.contains("interpolator", case=False, na=False)]
    if not interpolators.empty:
        rows.append(interpolators.sort_values("rmse").iloc[[0]])
    random_forest = test[test["model"].eq("random_forest")]
    if not random_forest.empty:
        rows.append(random_forest.sort_values("rmse").iloc[[0]])
    if not rows:
        return pd.DataFrame(columns=summary.columns)
    selected = pd.concat(rows, ignore_index=True)
    selected["artifact_dir"] = ""
    return selected


def _select_baseline_target_rows(targets: pd.DataFrame) -> pd.DataFrame:
    test = targets[targets["split"].eq("test")].copy()
    selected_models = []
    interpolators = test[test["model"].str.contains("interpolator", case=False, na=False)]
    if not interpolators.empty:
        model_rmse = interpolators.groupby("model", as_index=False)["rmse"].mean()
        selected_models.append(model_rmse.sort_values("rmse").iloc[0]["model"])
    if test["model"].eq("random_forest").any():
        selected_models.append("random_forest")
    selected = test[test["model"].isin(selected_models)].copy()
    selected["artifact_dir"] = ""
    return selected


def _select_baseline_case_rows(cases: pd.DataFrame) -> pd.DataFrame:
    test = cases[cases["split"].eq("test")].copy()
    selected_models = []
    interpolators = test[test["model"].str.contains("interpolator", case=False, na=False)]
    if not interpolators.empty:
        model_rmse = interpolators.groupby("model", as_index=False)["case_rmse"].mean()
        selected_models.append(model_rmse.sort_values("case_rmse").iloc[0]["model"])
    if test["model"].eq("random_forest").any():
        selected_models.append("random_forest")
    selected = test[test["model"].isin(selected_models)].copy()
    selected["artifact_dir"] = ""
    return selected


def _clean_comparison_table(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned["model_label"] = cleaned["model"].map(_display_model_name).fillna(cleaned["model"])
    order = {
        "advanced_dnn": 0,
        "baseline_dnn": 1,
        "interpolator": 2,
        "random_forest": 3,
    }
    cleaned["_order"] = cleaned["model"].map(order).fillna(99)
    sort_columns = ["_order"]
    if "rmse" in cleaned.columns:
        sort_columns.append("rmse")
    if "case_rmse" in cleaned.columns:
        sort_columns.append("case_rmse")
    cleaned = cleaned.sort_values(sort_columns, ignore_index=True)
    return cleaned.drop(columns=["_order"])


def _display_model_name(model: str) -> str:
    names = {
        "advanced_dnn": "Advanced DNN",
        "baseline_dnn": "Baseline DNN",
        "interpolator": "Best baseline interpolator",
        "random_forest": "Random forest",
    }
    return names.get(model, model)


def _target_label(target: str) -> str:
    return target.removeprefix("cp_").replace("_", " ")


def _plot_summary_comparison(summary: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = summary[summary["target"].eq("all_targets")].copy()
    labels = plot_df["model_label"].tolist()
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for axis, metric, title in zip(
        axes,
        ("rmse", "mae"),
        ("Overall test RMSE", "Overall test MAE"),
        strict=True,
    ):
        axis.bar(x, plot_df[metric], color=["#3d5a80", "#98c1d9", "#52796f", "#ee6c4d"][: len(x)])
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=20, ha="right")
        axis.set_ylabel(metric.upper())
        axis.set_title(title)
        axis.grid(True, axis="y", alpha=0.28)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_target_heatmap(targets: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = targets[targets["target"].isin(TARGET_COLUMNS)].copy()
    if plot_df.empty:
        return
    pivot = plot_df.pivot_table(
        index="model_label",
        columns="target",
        values="rmse",
        aggfunc="mean",
    )
    pivot = pivot[[target for target in TARGET_COLUMNS if target in pivot.columns]]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    image = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([_target_label(column) for column in pivot.columns], rotation=25, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Per-target test RMSE")
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = pivot.iat[row, column]
            ax.text(column, row, f"{value:.3f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(image, ax=ax, label="RMSE")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_case_rmse_boxplot(cases: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if cases.empty:
        return
    labels = []
    values = []
    for label, group in cases.groupby("model_label", sort=False):
        labels.append(label)
        values.append(group["case_rmse"].to_numpy(dtype=float))

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.boxplot(values, tick_labels=labels, showfliers=False)
    ax.set_ylabel("Case RMSE")
    ax.set_title("Distribution of test case-level RMSE")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(True, axis="y", alpha=0.28)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_dnn_sample_curve(
    evaluations: dict[str, DNNArtifactEvaluation],
    figures_dir: Path,
) -> Path | None:
    if not evaluations:
        return None
    advanced = evaluations.get("advanced_dnn") or next(iter(evaluations.values()))
    case_keys = advanced.predictions[list(CASE_COLUMNS)].drop_duplicates()
    if case_keys.empty:
        return None
    first_case = case_keys.iloc[0]
    masks = {}
    for label, evaluation in evaluations.items():
        frame = evaluation.predictions
        masks[label] = (
            frame["reynolds"].eq(first_case["reynolds"])
            & frame["flap_deg"].eq(first_case["flap_deg"])
            & frame["alpha_deg"].eq(first_case["alpha_deg"])
        )

    sample = advanced.predictions.loc[masks[advanced.label]].sort_values("x_percent")
    if sample.empty:
        return None
    output_path = figures_dir / "final_dnn_sample_cp_curve.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=True)
    x = sample["x_percent"].to_numpy(dtype=float) / 100.0
    for axis, kind in zip(axes, ("inviscid", "viscous"), strict=True):
        for surface, linestyle in (("upper", "--"), ("lower", "-")):
            target = f"cp_{surface}_{kind}"
            axis.plot(x, sample[target], color="black", linewidth=2.0, linestyle=linestyle, label=f"true {surface}")
            for label, evaluation in evaluations.items():
                model_sample = evaluation.predictions.loc[masks[label]].sort_values("x_percent")
                if model_sample.empty:
                    continue
                axis.plot(
                    model_sample["x_percent"].to_numpy(dtype=float) / 100.0,
                    model_sample[f"{target}_pred"],
                    linewidth=1.4,
                    linestyle=linestyle,
                    alpha=0.82,
                    label=f"{_display_model_name(label)} {surface}",
                )
        axis.set_title(f"{kind.title()} Cp")
        axis.set_xlabel("x/c")
        axis.set_ylabel("Cp")
        axis.invert_yaxis()
        axis.grid(True, alpha=0.3)
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path
