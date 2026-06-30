"""One-factor-at-a-time hyperparameter tuning for the PyTorch Cp surrogate."""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.getenv("TMPDIR", "/tmp")) / "matplotlib"))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cp_surrogate.paths import FIGURES_DIR, MODELS_DIR
from scripts.train_dnn import DNNRunConfig, DNNRunResult, run_dnn_training

DEFAULT_TUNING_DIR = MODELS_DIR / "dnn_tuning"
DEFAULT_TUNING_FIGURES_DIR = FIGURES_DIR / "dnn_tuning"
PARAMETER_GROUPS = ("num_layers", "neurons", "learning_rate", "batch_size", "weight_decay")


@dataclass(frozen=True)
class TuningRunSpec:
    """Configuration values for one tuning run."""

    run_id: str
    group: str
    parameter: str
    value: str
    num_layers: int
    neurons: int
    hidden_sizes: tuple[int, ...]
    learning_rate: float
    batch_size: int
    weight_decay: float
    notes: str = ""

    def to_record(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "group": self.group,
            "parameter": self.parameter,
            "value": self.value,
            "num_layers": self.num_layers,
            "neurons": self.neurons,
            "hidden_sizes": _hidden_sizes_label(self.hidden_sizes),
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "weight_decay": self.weight_decay,
            "notes": self.notes,
        }


@dataclass
class TuningConfig:
    """Configuration for the reduced hyperparameter tuning campaign."""

    base_config: DNNRunConfig = field(default_factory=DNNRunConfig)
    output_dir: Path = DEFAULT_TUNING_DIR
    figures_dir: Path = DEFAULT_TUNING_FIGURES_DIR
    layer_counts: tuple[int, ...] = (1, 2, 3, 4)
    neuron_counts: tuple[int, ...] = (64, 128, 256)
    learning_rates: tuple[float, ...] = (1e-2, 1e-3, 3e-4)
    batch_sizes: tuple[int, ...] = (512, 1024, 2048)
    weight_decays: tuple[float, ...] = (0.0, 1e-5, 1e-4)
    include_combined_best: bool = True
    save_models: bool = False
    evaluate_test: bool = False
    continue_on_error: bool = False


@dataclass
class TuningResult:
    """Aggregated outputs from a tuning campaign."""

    output_dir: Path
    plan: pd.DataFrame
    results: pd.DataFrame
    parameter_effects: pd.DataFrame
    history: pd.DataFrame
    target_metrics: pd.DataFrame
    case_metrics: pd.DataFrame
    selected_run: dict[str, Any] | None


def hidden_sizes_from_factors(num_layers: int, neurons: int) -> tuple[int, ...]:
    """Build a compact MLP architecture from layer count and width factors.

    The default factors reproduce ``CpMLP(hidden_sizes=(128, 128, 64))``:
    three layers with a 128-neuron main width and a final bottleneck layer.
    """

    if num_layers < 1:
        raise ValueError("num_layers must be at least 1.")
    if neurons < 1:
        raise ValueError("neurons must be positive.")
    if num_layers == 1:
        return (neurons,)
    if num_layers == 2:
        return (neurons, neurons)
    bottleneck = max(1, neurons // 2)
    return (*([neurons] * (num_layers - 1)), bottleneck)


def build_one_factor_plan(config: TuningConfig | None = None) -> list[TuningRunSpec]:
    """Return the reduced tuning plan anchored on the baseline configuration."""

    config = config or TuningConfig()
    base = config.base_config
    baseline_layers = len(base.hidden_sizes)
    baseline_neurons = int(base.hidden_sizes[0])
    specs: list[TuningRunSpec] = []

    def add_spec(
        *,
        group: str,
        parameter: str,
        value: str,
        num_layers: int = baseline_layers,
        neurons: int = baseline_neurons,
        learning_rate: float = base.learning_rate,
        batch_size: int = base.batch_size,
        weight_decay: float = base.weight_decay,
        hidden_sizes: tuple[int, ...] | None = None,
        notes: str = "",
    ) -> None:
        hidden = hidden_sizes or hidden_sizes_from_factors(num_layers, neurons)
        run_id = _make_run_id(len(specs), group, value)
        specs.append(
            TuningRunSpec(
                run_id=run_id,
                group=group,
                parameter=parameter,
                value=value,
                num_layers=num_layers,
                neurons=neurons,
                hidden_sizes=hidden,
                learning_rate=learning_rate,
                batch_size=batch_size,
                weight_decay=weight_decay,
                notes=notes,
            )
        )

    add_spec(
        group="baseline",
        parameter="baseline",
        value="baseline",
        hidden_sizes=tuple(base.hidden_sizes),
        notes="Baseline configuration from CpMLP/DNNRunConfig.",
    )
    for num_layers in config.layer_counts:
        if num_layers == baseline_layers:
            continue
        add_spec(
            group="num_layers",
            parameter="num_layers",
            value=str(num_layers),
            num_layers=num_layers,
            notes="Only the number of hidden layers changes.",
        )
    for neurons in config.neuron_counts:
        if neurons == baseline_neurons:
            continue
        add_spec(
            group="neurons",
            parameter="neurons",
            value=str(neurons),
            neurons=neurons,
            notes="Only the hidden-layer width factor changes.",
        )
    for learning_rate in config.learning_rates:
        if math.isclose(learning_rate, base.learning_rate, rel_tol=1e-12, abs_tol=0.0):
            continue
        add_spec(
            group="learning_rate",
            parameter="learning_rate",
            value=_format_float(learning_rate),
            learning_rate=learning_rate,
            notes="Only the Adam learning rate changes.",
        )
    for batch_size in config.batch_sizes:
        if batch_size == base.batch_size:
            continue
        add_spec(
            group="batch_size",
            parameter="batch_size",
            value=str(batch_size),
            batch_size=batch_size,
            notes="Only the DataLoader batch size changes.",
        )
    for weight_decay in config.weight_decays:
        if math.isclose(weight_decay, base.weight_decay, rel_tol=1e-12, abs_tol=0.0):
            continue
        add_spec(
            group="weight_decay",
            parameter="weight_decay",
            value=_format_float(weight_decay),
            weight_decay=weight_decay,
            notes="Only Adam weight decay changes.",
        )
    return specs


def run_hyperparameter_tuning(config: TuningConfig | None = None) -> TuningResult:
    """Run the one-factor tuning campaign and write aggregate CSV/JSON outputs."""

    config = config or TuningConfig()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.figures_dir.mkdir(parents=True, exist_ok=True)

    specs = build_one_factor_plan(config)
    plan = pd.DataFrame([spec.to_record() for spec in specs])
    plan.to_csv(config.output_dir / "tuning_plan.csv", index=False)

    rows: list[dict[str, Any]] = []
    history_tables: list[pd.DataFrame] = []
    target_tables: list[pd.DataFrame] = []
    case_tables: list[pd.DataFrame] = []

    for spec in specs:
        _run_one_spec(
            spec,
            config=config,
            rows=rows,
            history_tables=history_tables,
            target_tables=target_tables,
            case_tables=case_tables,
            total_runs=len(specs),
        )
        _write_aggregate_outputs(
            config.output_dir,
            plan=plan,
            rows=rows,
            history_tables=history_tables,
            target_tables=target_tables,
            case_tables=case_tables,
            parameter_effects=None,
            selected_run=None,
        )

    results = pd.DataFrame(rows)
    if config.include_combined_best:
        combined_spec = _combined_best_spec(config, results, next_index=len(specs))
        if combined_spec is not None and not _matches_existing_spec(combined_spec, specs):
            specs.append(combined_spec)
            plan = pd.DataFrame([spec.to_record() for spec in specs])
            plan.to_csv(config.output_dir / "tuning_plan.csv", index=False)
            _run_one_spec(
                combined_spec,
                config=config,
                rows=rows,
                history_tables=history_tables,
                target_tables=target_tables,
                case_tables=case_tables,
                total_runs=len(specs),
            )
            results = pd.DataFrame(rows)

    parameter_effects = summarize_parameter_effects(results)
    selected_run = _selected_run(results)
    history = _concat_or_empty(history_tables)
    target_metrics = _concat_or_empty(target_tables)
    case_metrics = _concat_or_empty(case_tables)
    figure_paths = write_tuning_comparison_plots(
        results,
        history,
        config.figures_dir,
    )
    _write_aggregate_outputs(
        config.output_dir,
        plan=plan,
        rows=rows,
        history_tables=history_tables,
        target_tables=target_tables,
        case_tables=case_tables,
        parameter_effects=parameter_effects,
        selected_run=selected_run,
        figure_paths=figure_paths,
    )

    return TuningResult(
        output_dir=config.output_dir,
        plan=plan,
        results=results,
        parameter_effects=parameter_effects,
        history=history,
        target_metrics=target_metrics,
        case_metrics=case_metrics,
        selected_run=selected_run,
    )


def summarize_parameter_effects(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize validation-RMSE sensitivity for each one-factor group."""

    if results.empty or "status" not in results.columns:
        return pd.DataFrame()
    ok = results[results["status"].eq("ok")].copy()
    if ok.empty or "val_rmse" not in ok.columns:
        return pd.DataFrame()
    baseline = ok[ok["group"].eq("baseline")]
    if baseline.empty:
        return pd.DataFrame()
    baseline = baseline.iloc[0]
    baseline_rmse = float(baseline["val_rmse"])
    rows = []

    for group in PARAMETER_GROUPS:
        candidates = pd.concat(
            [baseline.to_frame().T, ok[ok["group"].eq(group)]],
            ignore_index=True,
        )
        candidates = candidates.dropna(subset=["val_rmse"])
        if candidates.empty:
            continue
        best = candidates.sort_values("val_rmse", kind="mergesort").iloc[0]
        worst = candidates.sort_values("val_rmse", ascending=False, kind="mergesort").iloc[0]
        rows.append(
            {
                "parameter": group,
                "candidate_count": int(len(candidates)),
                "baseline_value": _group_value(baseline, group),
                "baseline_val_rmse": baseline_rmse,
                "best_run_id": best["run_id"],
                "best_value": _group_value(best, group),
                "best_val_rmse": float(best["val_rmse"]),
                "best_delta_rmse_vs_baseline": float(best["val_rmse"] - baseline_rmse),
                "worst_run_id": worst["run_id"],
                "worst_value": _group_value(worst, group),
                "worst_val_rmse": float(worst["val_rmse"]),
                "range_val_rmse": float(worst["val_rmse"] - best["val_rmse"]),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["range_val_rmse", "best_delta_rmse_vs_baseline"],
        ascending=[False, True],
        ignore_index=True,
    )


def write_tuning_comparison_plots(
    results: pd.DataFrame,
    history: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Path]:
    """Write comparison plots for loss, improvement, convergence, and run time."""

    figures_dir.mkdir(parents=True, exist_ok=True)
    ok = _ok_results(results)
    if ok.empty:
        return {}

    ok = _with_baseline_percentages(ok)
    figure_paths = {
        "loss_comparison": figures_dir / "tuning_loss_comparison.png",
        "percent_improvement": figures_dir / "tuning_percent_improvement.png",
        "convergence": figures_dir / "tuning_convergence.png",
        "training_time": figures_dir / "tuning_training_time.png",
        "time_vs_improvement": figures_dir / "tuning_time_vs_improvement.png",
    }

    _plot_loss_comparison(ok, figure_paths["loss_comparison"])
    _plot_percent_improvement(ok, figure_paths["percent_improvement"])
    _plot_convergence(ok, figure_paths["convergence"])
    _plot_training_time(ok, figure_paths["training_time"])
    _plot_time_tradeoff(ok, figure_paths["time_vs_improvement"])
    if not history.empty:
        history_path = figures_dir / "tuning_loss_curves_by_run.png"
        _plot_loss_curves_by_run(history, history_path)
        figure_paths["loss_curves_by_run"] = history_path
    return figure_paths


def _run_one_spec(
    spec: TuningRunSpec,
    *,
    config: TuningConfig,
    rows: list[dict[str, Any]],
    history_tables: list[pd.DataFrame],
    target_tables: list[pd.DataFrame],
    case_tables: list[pd.DataFrame],
    total_runs: int,
) -> None:
    print(f"[{len(rows) + 1}/{total_runs}] Training {spec.run_id}: {spec.hidden_sizes}")
    run_config = _config_from_spec(config, spec)
    started = time.perf_counter()
    try:
        result = run_dnn_training(run_config)
    except Exception as exc:
        if not config.continue_on_error:
            raise
        rows.append(
            _failed_row(
                spec,
                run_config=run_config,
                error=exc,
                elapsed_seconds=time.perf_counter() - started,
            )
        )
        return

    elapsed_seconds = time.perf_counter() - started
    rows.append(_metric_row(spec, run_config, result, elapsed_seconds=elapsed_seconds))
    history_tables.append(_annotate_table(result.history, spec))
    target_tables.append(_annotate_table(result.target_metrics, spec))
    case_tables.append(_annotate_table(result.case_metrics, spec))


def _config_from_spec(config: TuningConfig, spec: TuningRunSpec) -> DNNRunConfig:
    run_config = copy.deepcopy(config.base_config)
    run_config.output_dir = config.output_dir / spec.run_id
    run_config.figures_dir = config.figures_dir / spec.run_id
    run_config.hidden_sizes = spec.hidden_sizes
    run_config.learning_rate = spec.learning_rate
    run_config.batch_size = spec.batch_size
    run_config.weight_decay = spec.weight_decay
    run_config.evaluate_test = config.evaluate_test
    run_config.save_model = config.save_models
    return run_config


def _metric_row(
    spec: TuningRunSpec,
    run_config: DNNRunConfig,
    result: DNNRunResult,
    *,
    elapsed_seconds: float,
) -> dict[str, Any]:
    row = spec.to_record()
    row.update(
        {
            "status": "ok",
            "error": "",
            "epochs_requested": run_config.epochs,
            "epochs_ran": int(result.history["epoch"].max()),
            "training_seconds": float(result.training_seconds),
            "total_seconds": float(elapsed_seconds),
            "trainable_parameters": int(result.architecture["parameters"].sum()),
            "output_dir": str(result.output_dir),
        }
    )

    history = result.history
    best_index = history["val_loss"].idxmin()
    best_history = history.loc[best_index]
    final_history = history.iloc[-1]
    row.update(
        {
            "best_epoch": int(best_history["epoch"]),
            "best_val_loss": float(best_history["val_loss"]),
            "train_loss_at_best": float(best_history["train_loss"]),
            "final_train_loss": float(final_history["train_loss"]),
            "final_val_loss": float(final_history["val_loss"]),
            "final_train_mae": float(final_history["train_mae"]),
            "final_val_mae": float(final_history["val_mae"]),
        }
    )

    for split in ("train", "validation", "test"):
        summary = _summary_for_split(result.summary_metrics, split)
        prefix = "val" if split == "validation" else split
        if summary is None:
            continue
        row.update(
            {
                f"{prefix}_eval_loss": float(summary["scaled_mse_loss"]),
                f"{prefix}_rmse": float(summary["rmse"]),
                f"{prefix}_mae": float(summary["mae"]),
                f"{prefix}_r2": float(summary["r2"]),
                f"{prefix}_max_abs_error": float(summary["max_abs_error"]),
            }
        )

    validation_cases = result.case_metrics[result.case_metrics["split"].eq("validation")]
    if not validation_cases.empty:
        case_rmse = validation_cases["case_rmse"].to_numpy(dtype=float)
        row.update(
            {
                "val_case_rmse_mean": float(np.mean(case_rmse)),
                "val_case_rmse_median": float(np.median(case_rmse)),
                "val_case_rmse_p95": float(np.percentile(case_rmse, 95)),
                "val_case_rmse_worst": float(np.max(case_rmse)),
            }
        )
    return row


def _failed_row(
    spec: TuningRunSpec,
    *,
    run_config: DNNRunConfig,
    error: Exception,
    elapsed_seconds: float,
) -> dict[str, Any]:
    row = spec.to_record()
    row.update(
        {
            "status": "failed",
            "error": repr(error),
            "epochs_requested": run_config.epochs,
            "epochs_ran": 0,
            "training_seconds": 0.0,
            "total_seconds": float(elapsed_seconds),
            "output_dir": str(run_config.output_dir),
        }
    )
    return row


def _summary_for_split(summary_metrics: pd.DataFrame, split: str) -> pd.Series | None:
    rows = summary_metrics[summary_metrics["split"].eq(split)]
    if rows.empty:
        return None
    return rows.iloc[0]


def _annotate_table(table: pd.DataFrame, spec: TuningRunSpec) -> pd.DataFrame:
    frame = table.copy()
    record = spec.to_record()
    record["run_label"] = _run_label_from_parts(spec.group, spec.value)
    for key, value in reversed(record.items()):
        frame.insert(0, key, value)
    return frame


def _combined_best_spec(
    config: TuningConfig,
    results: pd.DataFrame,
    *,
    next_index: int,
) -> TuningRunSpec | None:
    if results.empty or "status" not in results.columns:
        return None
    ok = results[results["status"].eq("ok")].copy()
    if ok.empty:
        return None

    best_by_group = {
        group: _best_candidate_for_group(ok, group)
        for group in PARAMETER_GROUPS
    }
    if any(row is None for row in best_by_group.values()):
        return None

    layers = int(best_by_group["num_layers"]["num_layers"])
    neurons = int(best_by_group["neurons"]["neurons"])
    learning_rate = float(best_by_group["learning_rate"]["learning_rate"])
    batch_size = int(best_by_group["batch_size"]["batch_size"])
    weight_decay = float(best_by_group["weight_decay"]["weight_decay"])
    run_id = _make_run_id(next_index, "combined_best", "ofat")
    return TuningRunSpec(
        run_id=run_id,
        group="combined_best",
        parameter="combined_best",
        value="ofat_selected",
        num_layers=layers,
        neurons=neurons,
        hidden_sizes=hidden_sizes_from_factors(layers, neurons),
        learning_rate=learning_rate,
        batch_size=batch_size,
        weight_decay=weight_decay,
        notes="Combines the best validation value found for each individual factor.",
    )


def _best_candidate_for_group(ok_results: pd.DataFrame, group: str) -> pd.Series | None:
    baseline = ok_results[ok_results["group"].eq("baseline")]
    candidates = pd.concat(
        [baseline, ok_results[ok_results["group"].eq(group)]],
        ignore_index=True,
    ).dropna(subset=["val_rmse"])
    if candidates.empty:
        return None
    return candidates.sort_values("val_rmse", kind="mergesort").iloc[0]


def _matches_existing_spec(candidate: TuningRunSpec, specs: list[TuningRunSpec]) -> bool:
    return any(
        (
            candidate.hidden_sizes == spec.hidden_sizes
            and math.isclose(candidate.learning_rate, spec.learning_rate)
            and candidate.batch_size == spec.batch_size
            and math.isclose(candidate.weight_decay, spec.weight_decay)
        )
        for spec in specs
    )


def _selected_run(results: pd.DataFrame) -> dict[str, Any] | None:
    if results.empty or "status" not in results.columns:
        return None
    ok = results[results["status"].eq("ok")].dropna(subset=["val_rmse"])
    if ok.empty:
        return None
    selected = ok.sort_values("val_rmse", kind="mergesort").iloc[0]
    return {
        key: _json_ready(value)
        for key, value in selected.to_dict().items()
        if not (isinstance(value, float) and np.isnan(value))
    }


def _write_aggregate_outputs(
    output_dir: Path,
    *,
    plan: pd.DataFrame,
    rows: list[dict[str, Any]],
    history_tables: list[pd.DataFrame],
    target_tables: list[pd.DataFrame],
    case_tables: list[pd.DataFrame],
    parameter_effects: pd.DataFrame | None,
    selected_run: dict[str, Any] | None,
    figure_paths: dict[str, Path] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    history = _concat_or_empty(history_tables)
    target_metrics = _concat_or_empty(target_tables)
    case_metrics = _concat_or_empty(case_tables)
    effects = parameter_effects if parameter_effects is not None else pd.DataFrame()

    paths = {
        "plan": output_dir / "tuning_plan.csv",
        "results": output_dir / "tuning_results.csv",
        "history": output_dir / "tuning_history.csv",
        "target_metrics": output_dir / "tuning_target_metrics.csv",
        "case_metrics": output_dir / "tuning_case_metrics.csv",
        "parameter_effects": output_dir / "tuning_parameter_effects.csv",
        "summary": output_dir / "tuning_summary.json",
    }
    plan.to_csv(paths["plan"], index=False)
    results.to_csv(paths["results"], index=False)
    history.to_csv(paths["history"], index=False)
    target_metrics.to_csv(paths["target_metrics"], index=False)
    case_metrics.to_csv(paths["case_metrics"], index=False)
    effects.to_csv(paths["parameter_effects"], index=False)

    summary = {
        "selected_run": selected_run,
        "completed_runs": int(results["status"].eq("ok").sum()) if "status" in results else 0,
        "failed_runs": int(results["status"].eq("failed").sum()) if "status" in results else 0,
        "most_influential_parameter": (
            effects.iloc[0].to_dict() if not effects.empty else None
        ),
        "artifacts": {key: str(path) for key, path in paths.items()},
        "figures": {
            key: str(path)
            for key, path in (figure_paths or {}).items()
        },
    }
    paths["summary"].write_text(
        json.dumps(summary, indent=2, default=_json_default),
        encoding="utf-8",
    )


def _concat_or_empty(tables: list[pd.DataFrame]) -> pd.DataFrame:
    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True)


def _ok_results(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty or "status" not in results.columns:
        return pd.DataFrame()
    ok = results[results["status"].eq("ok")].copy()
    if ok.empty:
        return ok
    ok["run_order"] = np.arange(len(ok))
    ok["run_label"] = ok.apply(_run_label, axis=1)
    return ok


def _with_baseline_percentages(ok: pd.DataFrame) -> pd.DataFrame:
    baseline = ok[ok["group"].eq("baseline")]
    if baseline.empty:
        return ok
    baseline = baseline.iloc[0]
    fields = [
        ("best_val_loss", "val_loss_improvement_pct"),
        ("val_rmse", "val_rmse_improvement_pct"),
        ("train_loss_at_best", "train_loss_improvement_pct"),
        ("training_seconds", "training_time_increase_pct"),
    ]
    frame = ok.copy()
    for source, output in fields:
        if source not in frame.columns:
            continue
        baseline_value = float(baseline[source])
        if baseline_value == 0.0:
            frame[output] = np.nan
            continue
        if source == "training_seconds":
            frame[output] = 100.0 * (frame[source] - baseline_value) / baseline_value
        else:
            frame[output] = 100.0 * (baseline_value - frame[source]) / baseline_value
    return frame


def _run_label(row: pd.Series) -> str:
    return _run_label_from_parts(row["group"], row["value"])


def _run_label_from_parts(group: str, value: str) -> str:
    if group == "baseline":
        return "baseline"
    if group == "combined_best":
        return "combined best"
    return f"{group}={value}"


def _plot_loss_comparison(ok: pd.DataFrame, output_path: Path) -> None:
    columns = [
        column
        for column in ("train_loss_at_best", "best_val_loss", "test_eval_loss")
        if column in ok.columns
    ]
    if not columns:
        return
    labels = {
        "train_loss_at_best": "train",
        "best_val_loss": "validation",
        "test_eval_loss": "test",
    }
    plot_df = ok.sort_values("best_val_loss").set_index("run_label")[columns]
    plot_df = plot_df.rename(columns=labels)
    ax = plot_df.plot.bar(figsize=(max(9, 0.62 * len(plot_df)), 5.2), width=0.78)
    ax.set_title("Final loss comparison by tuning configuration")
    ax.set_xlabel("")
    ax.set_ylabel("Scaled MSE loss")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(title="Split")
    ax.tick_params(axis="x", labelrotation=45)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def _plot_percent_improvement(ok: pd.DataFrame, output_path: Path) -> None:
    if "val_loss_improvement_pct" not in ok.columns:
        return
    plot_df = ok.sort_values("run_order")
    colors = np.where(plot_df["val_loss_improvement_pct"] >= 0.0, "#52796f", "#b56576")
    fig, ax = plt.subplots(figsize=(max(9, 0.62 * len(plot_df)), 5))
    ax.bar(plot_df["run_label"], plot_df["val_loss_improvement_pct"], color=colors)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title("Validation loss improvement relative to baseline")
    ax.set_xlabel("")
    ax.set_ylabel("Improvement in scaled MSE loss (%)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", labelrotation=45)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_convergence(ok: pd.DataFrame, output_path: Path) -> None:
    if "best_val_loss" not in ok.columns:
        return
    plot_df = ok.sort_values("run_order").copy()
    baseline_loss = float(plot_df.loc[plot_df["group"].eq("baseline"), "best_val_loss"].iloc[0])
    plot_df["cumulative_best_val_loss"] = plot_df["best_val_loss"].cummin()
    plot_df["cumulative_improvement_pct"] = (
        100.0 * (baseline_loss - plot_df["cumulative_best_val_loss"]) / baseline_loss
        if baseline_loss != 0.0
        else np.nan
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(plot_df["run_order"], plot_df["best_val_loss"], marker="o", label="run")
    axes[0].plot(
        plot_df["run_order"],
        plot_df["cumulative_best_val_loss"],
        marker="o",
        label="cumulative best",
    )
    axes[0].set_title("Validation loss across tuning iterations")
    axes[0].set_xlabel("Run order")
    axes[0].set_ylabel("Scaled MSE loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        plot_df["run_order"],
        plot_df["cumulative_improvement_pct"],
        marker="o",
        color="#52796f",
    )
    axes[1].set_title("Cumulative improvement over baseline")
    axes[1].set_xlabel("Run order")
    axes[1].set_ylabel("Improvement (%)")
    axes[1].grid(True, alpha=0.3)
    for axis in axes:
        axis.set_xticks(plot_df["run_order"])
        axis.set_xticklabels(plot_df["run_label"], rotation=45, ha="right")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_training_time(ok: pd.DataFrame, output_path: Path) -> None:
    if "training_seconds" not in ok.columns:
        return
    plot_df = ok.sort_values("training_seconds")
    fig, ax = plt.subplots(figsize=(max(9, 0.62 * len(plot_df)), 5))
    ax.bar(plot_df["run_label"], plot_df["training_seconds"], color="#6c757d")
    ax.set_title("Training time by tuning configuration")
    ax.set_xlabel("")
    ax.set_ylabel("Training time (seconds)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", labelrotation=45)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_time_tradeoff(ok: pd.DataFrame, output_path: Path) -> None:
    required = {"training_seconds", "val_loss_improvement_pct", "trainable_parameters"}
    if not required.issubset(ok.columns):
        return
    plot_df = ok.copy()
    sizes = 80.0 + 420.0 * (
        (plot_df["trainable_parameters"] - plot_df["trainable_parameters"].min())
        / max(1.0, plot_df["trainable_parameters"].max() - plot_df["trainable_parameters"].min())
    )
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    scatter = ax.scatter(
        plot_df["training_seconds"],
        plot_df["val_loss_improvement_pct"],
        s=sizes,
        c=plot_df["best_val_loss"],
        cmap="viridis_r",
        alpha=0.82,
        edgecolor="black",
        linewidth=0.5,
    )
    for _, row in plot_df.iterrows():
        ax.annotate(
            row["run_label"],
            (row["training_seconds"], row["val_loss_improvement_pct"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
        )
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title("Validation improvement versus training time")
    ax.set_xlabel("Training time (seconds)")
    ax.set_ylabel("Validation loss improvement (%)")
    ax.grid(True, alpha=0.3)
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Best validation loss")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_loss_curves_by_run(history: pd.DataFrame, output_path: Path) -> None:
    required = {"run_id", "epoch", "train_loss", "val_loss"}
    if not required.issubset(history.columns):
        return
    history = history.copy()
    if "run_label" not in history.columns and {"group", "value"}.issubset(history.columns):
        history["run_label"] = history.apply(
            lambda row: _run_label_from_parts(row["group"], row["value"]),
            axis=1,
        )
    elif "run_label" not in history.columns:
        history["run_label"] = history["run_id"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=False)
    for _, run_history in history.groupby("run_id", sort=False):
        label = run_history["run_label"].iloc[0]
        axes[0].plot(run_history["epoch"], run_history["train_loss"], alpha=0.75, label=label)
        axes[1].plot(run_history["epoch"], run_history["val_loss"], alpha=0.75, label=label)
    axes[0].set_title("Training loss curves")
    axes[1].set_title("Validation loss curves")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Scaled MSE loss")
        axis.grid(True, alpha=0.3)
    axes[1].legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _group_value(row: pd.Series, group: str) -> Any:
    if group == "num_layers":
        return int(row["num_layers"])
    if group == "neurons":
        return int(row["neurons"])
    if group == "learning_rate":
        return float(row["learning_rate"])
    if group == "batch_size":
        return int(row["batch_size"])
    if group == "weight_decay":
        return float(row["weight_decay"])
    return row.get("value")


def _hidden_sizes_label(hidden_sizes: tuple[int, ...]) -> str:
    return ",".join(str(size) for size in hidden_sizes)


def _format_float(value: float) -> str:
    return f"{value:g}"


def _make_run_id(index: int, group: str, value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9]+", "_", f"{group}_{value}").strip("_").lower()
    return f"{index:02d}_{token}"


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _parse_int_tuple(value: str) -> tuple[int, ...]:
    try:
        items = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integers.") from exc
    if not items:
        raise argparse.ArgumentTypeError("At least one integer is required.")
    return items


def _parse_float_tuple(value: str) -> tuple[float, ...]:
    try:
        items = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated floats.") from exc
    if not items:
        raise argparse.ArgumentTypeError("At least one float is required.")
    return items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_TUNING_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_TUNING_FIGURES_DIR)
    parser.add_argument("--quick", action="store_true", help="Use a smaller smoke-run base config.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-eval-rows", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--random-state", type=int, default=None)
    parser.add_argument("--layer-counts", type=_parse_int_tuple, default=(1, 2, 3, 4))
    parser.add_argument("--neuron-counts", type=_parse_int_tuple, default=(64, 128, 256))
    parser.add_argument("--learning-rates", type=_parse_float_tuple, default=(1e-2, 1e-3, 3e-4))
    parser.add_argument("--batch-sizes", type=_parse_int_tuple, default=(512, 1024, 2048))
    parser.add_argument("--weight-decays", type=_parse_float_tuple, default=(0.0, 1e-5, 1e-4))
    parser.add_argument("--save-models", action="store_true", help="Persist model weights for every run.")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Also evaluate the test split for every tuning run. Use only for diagnostics.",
    )
    parser.add_argument(
        "--no-combined-best",
        action="store_true",
        help="Do not train the combined best candidate after one-factor runs.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record failed runs and continue with the remaining plan.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_config = (
        DNNRunConfig.quick(output_dir=args.output_dir, figures_dir=args.figures_dir)
        if args.quick
        else DNNRunConfig(output_dir=args.output_dir, figures_dir=args.figures_dir)
    )
    if args.data_path is not None:
        base_config.data_path = args.data_path
    if args.epochs is not None:
        base_config.epochs = args.epochs
    if args.patience is not None:
        base_config.patience = args.patience
    if args.max_train_rows is not None:
        base_config.max_train_rows = args.max_train_rows
    if args.max_eval_rows is not None:
        base_config.max_eval_rows = args.max_eval_rows
    if args.device is not None:
        base_config.device = args.device
    if args.random_state is not None:
        base_config.random_state = args.random_state

    tuning_config = TuningConfig(
        base_config=base_config,
        output_dir=args.output_dir,
        figures_dir=args.figures_dir,
        layer_counts=args.layer_counts,
        neuron_counts=args.neuron_counts,
        learning_rates=args.learning_rates,
        batch_sizes=args.batch_sizes,
        weight_decays=args.weight_decays,
        include_combined_best=not args.no_combined_best,
        save_models=args.save_models,
        evaluate_test=args.evaluate_test,
        continue_on_error=args.continue_on_error,
    )
    result = run_hyperparameter_tuning(tuning_config)

    ok = result.results[result.results["status"].eq("ok")]
    if not ok.empty:
        columns = [
            "run_id",
            "group",
            "value",
            "hidden_sizes",
            "learning_rate",
            "batch_size",
            "weight_decay",
            "best_val_loss",
            "val_rmse",
            "val_mae",
            "training_seconds",
        ]
        print("\nValidation ranking:")
        print(ok.sort_values("val_rmse")[columns].to_string(index=False))
    if not result.parameter_effects.empty:
        print("\nParameter effects:")
        print(result.parameter_effects.to_string(index=False))
    print(f"\nTuning artifacts written to: {result.output_dir}")


if __name__ == "__main__":
    main()
