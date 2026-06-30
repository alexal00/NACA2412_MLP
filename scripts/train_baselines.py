"""Train and evaluate baseline regressors for Cp prediction."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("MPLCONFIGDIR", str(Path(os.getenv("TMPDIR", "/tmp")) / "matplotlib"))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler

from cp_surrogate.data import CASE_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMNS
from cp_surrogate.models import (
    LinearCpInterpolator,
    build_keras_linear_regression,
    feature_target_arrays,
    make_polynomial_regression_pipeline,
    make_random_forest_regressor,
    make_sklearn_linear_regression_pipeline,
)
from cp_surrogate.paths import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from cp_surrogate.split import case_based_split

DEFAULT_DATA_PATH = PROCESSED_DATA_DIR / "xflr5_pressures.csv"
DEFAULT_OUTPUT_DIR = MODELS_DIR / "baselines"
RANDOM_STATE = 42


@dataclass
class BaselineRunConfig:
    """Configuration for one baseline-training run."""

    data_path: Path = DEFAULT_DATA_PATH
    output_dir: Path = DEFAULT_OUTPUT_DIR
    random_state: int = RANDOM_STATE
    max_train_rows: int | None = None
    max_eval_rows: int | None = None
    save_models: bool = True
    keras_epochs: int = 80
    keras_batch_size: int = 512
    keras_patience: int = 10
    keras_learning_rates: tuple[float, ...] = (1e-2,)
    keras_l2_values: tuple[float, ...] = (0.0, 1e-6, 1e-4, 1e-2)
    keras_normalize_options: tuple[bool, ...] = (True, False)
    sklearn_linear_alphas: tuple[float, ...] = (1e-6, 1e-4, 1e-2, 1.0, 10.0)
    sklearn_linear_normalize_options: tuple[bool, ...] = (True, False)
    sklearn_linear_cv: int = 3
    polynomial_degrees: tuple[int, ...] = (1, 2, 3)
    polynomial_alphas: tuple[float, ...] = (0.0, 1e-6, 1e-4, 1e-2, 1.0)
    polynomial_normalize_options: tuple[bool, ...] = (True, False)
    polynomial_cv: int = 3
    forest_n_estimators: int = 200
    forest_max_depth_options: tuple[int | None, ...] = (None, 20)
    forest_min_samples_leaf_options: tuple[int, ...] = (1, 3)
    forest_cv: int = 3
    feature_importance_repeats: int = 3
    sample_case: tuple[float, float, float] | None = (500_000.0, 0.0, 5.0)
    interpolation_query: tuple[float, float, float, float] = (350_000.0, 11.0, 3.0, 50.0)

    @classmethod
    def quick(
        cls,
        *,
        output_dir: Path = DEFAULT_OUTPUT_DIR,
        max_train_rows: int = 12_000,
        max_eval_rows: int = 4_000,
    ) -> "BaselineRunConfig":
        """Return a smaller configuration suitable for notebooks and smoke runs."""

        return cls(
            output_dir=output_dir,
            max_train_rows=max_train_rows,
            max_eval_rows=max_eval_rows,
            keras_epochs=20,
            keras_batch_size=512,
            keras_patience=5,
            keras_l2_values=(0.0, 1e-4),
            keras_normalize_options=(True,),
            sklearn_linear_alphas=(1e-4, 1e-2),
            sklearn_linear_normalize_options=(True,),
            sklearn_linear_cv=2,
            polynomial_alphas=(1e-4, 1e-2),
            polynomial_normalize_options=(True,),
            polynomial_cv=2,
            forest_n_estimators=60,
            forest_max_depth_options=(16, None),
            forest_min_samples_leaf_options=(1, 3),
            forest_cv=2,
            feature_importance_repeats=2,
        )


@dataclass
class BaselineRunResult:
    """In-memory outputs from a baseline-training run."""

    output_dir: Path
    summary_metrics: pd.DataFrame
    target_metrics: pd.DataFrame
    case_metrics: pd.DataFrame
    search_results: pd.DataFrame
    linear_coefficients: pd.DataFrame
    feature_relevance: pd.DataFrame
    sample_case_predictions: pd.DataFrame
    interpolation_sample: pd.DataFrame
    artifact_paths: dict[str, Path] = field(default_factory=dict)
    models: dict[str, Any] = field(default_factory=dict, repr=False)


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


def _effective_cv(cv: int, row_count: int) -> int:
    if cv < 2:
        raise ValueError("cv must be at least 2.")
    if row_count < 2:
        raise ValueError("At least two training rows are required.")
    return min(cv, row_count)


def _target_metric_rows(
    model_name: str,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for index, target_name in enumerate(TARGET_COLUMNS):
        target_true = y_true[:, index]
        target_pred = y_pred[:, index]
        rows.append(
            {
                "model": model_name,
                "split": split,
                "target": target_name,
                "rmse": float(np.sqrt(mean_squared_error(target_true, target_pred))),
                "mae": float(mean_absolute_error(target_true, target_pred)),
                "r2": float(r2_score(target_true, target_pred)),
                "max_abs_error": float(np.max(np.abs(target_true - target_pred))),
            }
        )
    return rows


def _overall_metric_row(
    model_name: str,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | str]:
    errors = y_true - y_pred
    return {
        "model": model_name,
        "split": split,
        "target": "all_targets",
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "mae": float(np.mean(np.abs(errors))),
        "r2": float(r2_score(y_true, y_pred, multioutput="uniform_average")),
        "max_abs_error": float(np.max(np.abs(errors))),
    }


def _case_metric_rows(
    model_name: str,
    split: str,
    frame: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    errors = y_true - y_pred
    case_frame = frame[list(CASE_COLUMNS)].copy()
    case_frame["row_rmse"] = np.sqrt(np.mean(np.square(errors), axis=1))
    grouped = (
        case_frame.groupby(list(CASE_COLUMNS), as_index=False)
        .agg(case_rmse=("row_rmse", lambda values: float(np.sqrt(np.mean(np.square(values))))),
             rows=("row_rmse", "size"))
        .sort_values("case_rmse", ascending=False, ignore_index=True)
    )
    grouped.insert(0, "split", split)
    grouped.insert(0, "model", model_name)
    return grouped


def _predict_model(model: Any, X: np.ndarray | pd.DataFrame) -> np.ndarray:
    try:
        prediction = model.predict(X, verbose=0)
    except TypeError:
        prediction = model.predict(X)
    if isinstance(prediction, pd.DataFrame):
        prediction = prediction.to_numpy(dtype=float)
    return np.asarray(prediction, dtype=float)


def evaluate_model(
    model_name: str,
    model: Any,
    splits: dict[str, pd.DataFrame],
    *,
    max_eval_rows: int | None,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate one fitted model on train, validation, and test splits."""

    summary_rows = []
    target_rows = []
    case_tables = []
    for split_index, (split_name, frame) in enumerate(splits.items()):
        eval_frame = _sample_rows(
            frame,
            max_eval_rows,
            random_state=random_state + split_index,
        )
        X, y_true = feature_target_arrays(eval_frame)
        if isinstance(model, LinearCpInterpolator):
            y_pred = _predict_model(model, eval_frame[FEATURE_COLUMNS])
        else:
            y_pred = _predict_model(model, X)
        summary_rows.append(_overall_metric_row(model_name, split_name, y_true, y_pred))
        target_rows.extend(_target_metric_rows(model_name, split_name, y_true, y_pred))
        case_tables.append(_case_metric_rows(model_name, split_name, eval_frame, y_true, y_pred))
    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(target_rows),
        pd.concat(case_tables, ignore_index=True),
    )


def linear_coefficient_table(model: Any, X_reference: np.ndarray) -> pd.DataFrame:
    """Return raw and standardized scikit-linear coefficients per target."""

    if not hasattr(model, "named_steps") or "regressor" not in model.named_steps:
        raise TypeError("Expected a fitted scikit-learn pipeline with a regressor step.")
    regressor = model.named_steps["regressor"]
    coefficients = np.asarray(regressor.coef_, dtype=float)
    if coefficients.ndim == 1:
        coefficients = coefficients.reshape(1, -1)

    scaler = model.named_steps.get("scaler", "passthrough")
    if scaler == "passthrough":
        feature_scale = np.std(X_reference, axis=0, ddof=0)
        standardized_coefficients = coefficients * feature_scale
        coefficient_space = "raw_input"
    else:
        standardized_coefficients = coefficients
        coefficient_space = "standardized_input"

    rows = []
    for target_index, target_name in enumerate(TARGET_COLUMNS):
        for feature_index, feature_name in enumerate(FEATURE_COLUMNS):
            standardized_value = float(standardized_coefficients[target_index, feature_index])
            rows.append(
                {
                    "target": target_name,
                    "feature": feature_name,
                    "coefficient": float(coefficients[target_index, feature_index]),
                    "standardized_coefficient": standardized_value,
                    "abs_standardized_coefficient": abs(standardized_value),
                    "coefficient_space": coefficient_space,
                }
            )

    table = pd.DataFrame(rows)
    aggregate = (
        table.groupby("feature", as_index=False)["abs_standardized_coefficient"]
        .mean()
        .rename(columns={"abs_standardized_coefficient": "mean_abs_standardized_coefficient"})
        .sort_values("mean_abs_standardized_coefficient", ascending=False, ignore_index=True)
    )
    total = aggregate["mean_abs_standardized_coefficient"].sum()
    aggregate["relative_importance"] = (
        aggregate["mean_abs_standardized_coefficient"] / total if total else 0.0
    )
    aggregate["rank"] = np.arange(1, len(aggregate) + 1)
    aggregate.insert(0, "target", "mean_abs_all_targets")
    aggregate["coefficient"] = np.nan
    aggregate["standardized_coefficient"] = np.nan
    aggregate["abs_standardized_coefficient"] = aggregate[
        "mean_abs_standardized_coefficient"
    ]
    aggregate["coefficient_space"] = coefficient_space
    aggregate = aggregate[
        [
            "target",
            "feature",
            "coefficient",
            "standardized_coefficient",
            "abs_standardized_coefficient",
            "mean_abs_standardized_coefficient",
            "relative_importance",
            "rank",
            "coefficient_space",
        ]
    ]
    table["mean_abs_standardized_coefficient"] = np.nan
    table["relative_importance"] = np.nan
    table["rank"] = np.nan
    return pd.concat([aggregate, table], ignore_index=True, sort=False)


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y_true - y_pred))))


def permutation_feature_relevance(
    models: dict[str, Any],
    test_df: pd.DataFrame,
    config: BaselineRunConfig,
) -> pd.DataFrame:
    """Estimate feature relevance by shuffling one feature at a time."""

    eval_df = _sample_rows(
        test_df,
        config.max_eval_rows,
        random_state=config.random_state + 100,
    )
    X_base, y_true = feature_target_arrays(eval_df)
    rows = []
    rng = np.random.default_rng(config.random_state)
    for model_name, model in models.items():
        if isinstance(model, LinearCpInterpolator):
            baseline_prediction = _predict_model(model, eval_df[FEATURE_COLUMNS])
        else:
            baseline_prediction = _predict_model(model, X_base)
        baseline_rmse = _rmse(y_true, baseline_prediction)

        for feature_name in FEATURE_COLUMNS:
            shuffled_rmses = []
            for _ in range(config.feature_importance_repeats):
                shuffled_df = eval_df.copy()
                shuffled_df[feature_name] = rng.permutation(shuffled_df[feature_name].to_numpy())
                X_shuffled, _ = feature_target_arrays(shuffled_df)
                if isinstance(model, LinearCpInterpolator):
                    shuffled_prediction = _predict_model(model, shuffled_df[FEATURE_COLUMNS])
                else:
                    shuffled_prediction = _predict_model(model, X_shuffled)
                shuffled_rmses.append(_rmse(y_true, shuffled_prediction))

            mean_shuffled_rmse = float(np.mean(shuffled_rmses))
            rows.append(
                {
                    "model": model_name,
                    "feature": feature_name,
                    "baseline_rmse": baseline_rmse,
                    "permuted_rmse": mean_shuffled_rmse,
                    "rmse_increase": mean_shuffled_rmse - baseline_rmse,
                    "relative_rmse_increase": (
                        (mean_shuffled_rmse - baseline_rmse) / baseline_rmse
                        if baseline_rmse
                        else np.nan
                    ),
                    "rmse_std": float(np.std(shuffled_rmses, ddof=0)),
                    "n_repeats": config.feature_importance_repeats,
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["model", "rmse_increase"],
        ascending=[True, False],
        ignore_index=True,
    )


def train_keras_linear_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: BaselineRunConfig,
) -> tuple[Any, pd.DataFrame]:
    """Train the one-layer Keras linear-regression baseline with grid search."""

    import keras as keras_module

    if hasattr(keras_module.utils, "set_random_seed"):
        keras_module.utils.set_random_seed(config.random_state)

    rows: list[dict[str, Any]] = []
    best_model = None
    best_score = np.inf
    best_history: dict[str, list[float]] | None = None
    best_params: dict[str, Any] = {}
    for normalize in config.keras_normalize_options:
        for l2_value in config.keras_l2_values:
            for learning_rate in config.keras_learning_rates:
                model = build_keras_linear_regression(
                    input_dim=X_train.shape[1],
                    output_dim=y_train.shape[1],
                    normalize=normalize,
                    X_adapt=X_train,
                    learning_rate=learning_rate,
                    l2_value=l2_value,
                )
                callbacks = [
                    keras_module.callbacks.EarlyStopping(
                        monitor="val_loss",
                        patience=config.keras_patience,
                        restore_best_weights=True,
                    )
                ]
                history = model.fit(
                    X_train,
                    y_train,
                    validation_data=(X_val, y_val),
                    epochs=config.keras_epochs,
                    batch_size=config.keras_batch_size,
                    callbacks=callbacks,
                    verbose=0,
                )
                score = float(np.min(history.history["val_loss"]))
                params = {
                    "normalize": normalize,
                    "l2": l2_value,
                    "learning_rate": learning_rate,
                }
                rows.append(
                    {
                        "model": "keras_linear",
                        **params,
                        "score_name": "val_loss",
                        "score": score,
                        "epochs_ran": len(history.history["loss"]),
                    }
                )
                if score < best_score:
                    best_model = model
                    best_score = score
                    best_history = history.history
                    best_params = params

    if best_model is None:
        raise RuntimeError("No Keras linear-regression candidate was trained.")
    best_model.baseline_metadata_ = {
        "model_type": "keras_linear",
        "best_params": best_params,
        "best_score": best_score,
        "history": best_history,
    }
    return best_model, pd.DataFrame(rows).sort_values("score", ignore_index=True)


def train_sklearn_linear_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: BaselineRunConfig,
) -> tuple[Any, pd.DataFrame]:
    """Train scikit-learn linear baselines with grid search."""

    estimator = make_sklearn_linear_regression_pipeline(alpha=1e-4, normalize=True)
    scaler_options = [
        StandardScaler() if normalize else "passthrough"
        for normalize in config.sklearn_linear_normalize_options
    ]
    param_grid = [
        {
            "scaler": scaler_options,
            "regressor": [LinearRegression()],
        },
        {
            "scaler": scaler_options,
            "regressor": [Ridge()],
            "regressor__alpha": list(config.sklearn_linear_alphas),
        },
    ]
    search = GridSearchCV(
        estimator,
        param_grid=param_grid,
        cv=_effective_cv(config.sklearn_linear_cv, len(X_train)),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    search.best_estimator_.baseline_metadata_ = {
        "model_type": "sklearn_linear",
        "best_params": search.best_params_,
        "best_score": search.best_score_,
    }
    rows = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    rows.insert(0, "model", "sklearn_linear")
    return search.best_estimator_, rows


def train_polynomial_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: BaselineRunConfig,
) -> tuple[Any, pd.DataFrame]:
    """Train polynomial Ridge baselines with grid search."""

    estimator = make_polynomial_regression_pipeline(degree=1, alpha=1e-4, normalize=True)
    param_grid = {
        "scaler": [
            StandardScaler() if normalize else "passthrough"
            for normalize in config.polynomial_normalize_options
        ],
        "polynomial__degree": list(config.polynomial_degrees),
        "regressor__alpha": list(config.polynomial_alphas),
    }
    search = GridSearchCV(
        estimator,
        param_grid=param_grid,
        cv=_effective_cv(config.polynomial_cv, len(X_train)),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    search.best_estimator_.baseline_metadata_ = {
        "model_type": "polynomial_ridge",
        "best_params": search.best_params_,
        "best_score": search.best_score_,
    }
    rows = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    rows.insert(0, "model", "polynomial_ridge")
    return search.best_estimator_, rows


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: BaselineRunConfig,
) -> tuple[Any, pd.DataFrame]:
    """Train random-forest baselines with grid search over regularization settings."""

    estimator = make_random_forest_regressor(
        n_estimators=config.forest_n_estimators,
        random_state=config.random_state,
        n_jobs=1,
    )
    param_grid = {
        "n_estimators": [config.forest_n_estimators],
        "max_depth": list(config.forest_max_depth_options),
        "min_samples_leaf": list(config.forest_min_samples_leaf_options),
    }
    search = GridSearchCV(
        estimator,
        param_grid=param_grid,
        cv=_effective_cv(config.forest_cv, len(X_train)),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    search.best_estimator_.baseline_metadata_ = {
        "model_type": "random_forest",
        "best_params": search.best_params_,
        "best_score": search.best_score_,
    }
    rows = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    rows.insert(0, "model", "random_forest")
    return search.best_estimator_, rows


def _prediction_frame(model_name: str, frame: pd.DataFrame, y_pred: np.ndarray) -> pd.DataFrame:
    comparison = frame[list(FEATURE_COLUMNS) + list(TARGET_COLUMNS)].copy()
    comparison.insert(0, "model", model_name)
    for index, target in enumerate(TARGET_COLUMNS):
        comparison[f"pred_{target}"] = y_pred[:, index]
        comparison[f"err_{target}"] = comparison[target] - comparison[f"pred_{target}"]
    return comparison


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


def _sample_case_predictions(
    models: dict[str, Any],
    sample_case_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    X_sample, _ = feature_target_arrays(sample_case_df)
    for model_name, model in models.items():
        if isinstance(model, LinearCpInterpolator):
            y_pred = _predict_model(model, sample_case_df[FEATURE_COLUMNS])
        else:
            y_pred = _predict_model(model, X_sample)
        rows.append(_prediction_frame(model_name, sample_case_df, y_pred))
    return pd.concat(rows, ignore_index=True)


def _interpolation_sample_prediction(
    interpolator: LinearCpInterpolator,
    config: BaselineRunConfig,
) -> pd.DataFrame:
    reynolds, flap_deg, alpha_deg, x_percent = config.interpolation_query
    prediction = interpolator.predict_point(
        reynolds=reynolds,
        flap_deg=flap_deg,
        alpha_deg=alpha_deg,
        x_percent=x_percent,
    )
    row = {
        "reynolds": reynolds,
        "flap_deg": flap_deg,
        "alpha_deg": alpha_deg,
        "x_percent": x_percent,
    }
    for target, value in zip(TARGET_COLUMNS, prediction, strict=True):
        row[f"pred_{target}"] = value
    return pd.DataFrame([row])


def _plot_sample_case(sample_predictions: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    targets_to_plot = ["cp_lower_viscous", "cp_upper_viscous"]
    models = list(sample_predictions["model"].drop_duplicates())
    fig, axes = plt.subplots(1, len(targets_to_plot), figsize=(13, 5), sharex=True)
    for axis, target in zip(axes, targets_to_plot, strict=True):
        first_model = sample_predictions[sample_predictions["model"].eq(models[0])]
        axis.plot(
            first_model["x_percent"],
            first_model[target],
            color="black",
            linewidth=2.0,
            label="real",
        )
        for model_name in models:
            model_frame = sample_predictions[sample_predictions["model"].eq(model_name)]
            axis.plot(
                model_frame["x_percent"],
                model_frame[f"pred_{target}"],
                linewidth=1.3,
                label=model_name,
            )
        axis.set_title(target)
        axis.set_xlabel("x_percent")
        axis.set_ylabel("Cp")
        axis.invert_yaxis()
        axis.grid(True, alpha=0.3)
    axes[-1].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _save_outputs(
    result: BaselineRunResult,
    models: dict[str, Any],
    *,
    save_models: bool,
) -> None:
    output_dir = result.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_paths = {
        "summary_metrics": output_dir / "baseline_summary_metrics.csv",
        "target_metrics": output_dir / "baseline_target_metrics.csv",
        "case_metrics": output_dir / "baseline_case_metrics.csv",
        "search_results": output_dir / "baseline_search_results.csv",
        "linear_coefficients": output_dir / "sklearn_linear_coefficients.csv",
        "feature_relevance": output_dir / "linear_vs_interpolator_feature_relevance.csv",
        "sample_case_predictions": output_dir / "sample_case_predictions.csv",
        "interpolation_sample": output_dir / "interpolation_sample_prediction.csv",
        "sample_case_plot": REPORTS_DIR / "figures" / "baseline_sample_case_comparison.png",
        "summary_json": output_dir / "baseline_summary.json",
    }
    result.summary_metrics.to_csv(artifact_paths["summary_metrics"], index=False)
    result.target_metrics.to_csv(artifact_paths["target_metrics"], index=False)
    result.case_metrics.to_csv(artifact_paths["case_metrics"], index=False)
    result.search_results.to_csv(artifact_paths["search_results"], index=False)
    result.linear_coefficients.to_csv(artifact_paths["linear_coefficients"], index=False)
    result.feature_relevance.to_csv(artifact_paths["feature_relevance"], index=False)
    result.sample_case_predictions.to_csv(artifact_paths["sample_case_predictions"], index=False)
    result.interpolation_sample.to_csv(artifact_paths["interpolation_sample"], index=False)
    _plot_sample_case(result.sample_case_predictions, artifact_paths["sample_case_plot"])

    if save_models:
        model_dir = output_dir / "fitted_models"
        model_dir.mkdir(parents=True, exist_ok=True)
        for model_name, model in models.items():
            if model_name == "keras_linear":
                model.save(model_dir / "keras_linear.keras")
            else:
                joblib.dump(model, model_dir / f"{model_name}.joblib")

    summary_payload = {
        "metrics": result.summary_metrics.to_dict(orient="records"),
        "artifacts": {key: str(path) for key, path in artifact_paths.items()},
    }
    artifact_paths["summary_json"].write_text(
        json.dumps(summary_payload, indent=2, default=_json_default),
        encoding="utf-8",
    )
    result.artifact_paths.update(artifact_paths)


def run_baseline_training(config: BaselineRunConfig | None = None) -> BaselineRunResult:
    """Run all baseline trainings and return metrics plus sample predictions."""

    config = config or BaselineRunConfig()
    df = load_pressure_dataframe(config.data_path)
    train_df, val_df, test_df = case_based_split(df, random_state=config.random_state)
    train_fit_df = _sample_rows(train_df, config.max_train_rows, random_state=config.random_state)
    val_fit_df = _sample_rows(val_df, config.max_eval_rows, random_state=config.random_state + 10)

    X_train, y_train = feature_target_arrays(train_fit_df)
    X_val, y_val = feature_target_arrays(val_fit_df)

    print(f"Training rows: {len(train_fit_df):,}; validation rows: {len(val_fit_df):,}")
    interpolator = LinearCpInterpolator().fit(train_df)
    keras_linear, keras_search = train_keras_linear_regression(
        X_train,
        y_train,
        X_val,
        y_val,
        config,
    )
    sklearn_linear, sklearn_linear_search = train_sklearn_linear_regression(
        X_train,
        y_train,
        config,
    )
    polynomial, polynomial_search = train_polynomial_regression(X_train, y_train, config)
    random_forest, forest_search = train_random_forest(X_train, y_train, config)

    models = {
        "interpolator": interpolator,
        "keras_linear": keras_linear,
        "sklearn_linear": sklearn_linear,
        "polynomial_ridge": polynomial,
        "random_forest": random_forest,
    }
    splits = {"train": train_df, "validation": val_df, "test": test_df}

    summary_tables = []
    target_tables = []
    case_tables = []
    for model_name, model in models.items():
        summary, target, case_metrics = evaluate_model(
            model_name,
            model,
            splits,
            max_eval_rows=config.max_eval_rows,
            random_state=config.random_state,
        )
        summary_tables.append(summary)
        target_tables.append(target)
        case_tables.append(case_metrics)

    sample_case_df = _choose_sample_case(test_df, config.sample_case)
    sample_predictions = _sample_case_predictions(models, sample_case_df)
    interpolation_sample = _interpolation_sample_prediction(interpolator, config)
    linear_coefficients = linear_coefficient_table(sklearn_linear, X_train)
    feature_relevance = permutation_feature_relevance(
        {"interpolator": interpolator, "sklearn_linear": sklearn_linear},
        test_df,
        config,
    )

    result = BaselineRunResult(
        output_dir=config.output_dir,
        summary_metrics=pd.concat(summary_tables, ignore_index=True),
        target_metrics=pd.concat(target_tables, ignore_index=True),
        case_metrics=pd.concat(case_tables, ignore_index=True),
        search_results=pd.concat(
            [keras_search, sklearn_linear_search, polynomial_search, forest_search],
            ignore_index=True,
            sort=False,
        ),
        linear_coefficients=linear_coefficients,
        feature_relevance=feature_relevance,
        sample_case_predictions=sample_predictions,
        interpolation_sample=interpolation_sample,
        models=models,
    )
    _save_outputs(result, models, save_models=config.save_models)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--quick", action="store_true", help="Use smaller notebook-friendly grids.")
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-eval-rows", type=int, default=None)
    parser.add_argument("--keras-epochs", type=int, default=None)
    parser.add_argument("--forest-trees", type=int, default=None)
    parser.add_argument("--no-save-models", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = (
        BaselineRunConfig.quick(output_dir=args.output_dir)
        if args.quick
        else BaselineRunConfig(output_dir=args.output_dir)
    )
    config.data_path = args.data_path
    if args.max_train_rows is not None:
        config.max_train_rows = args.max_train_rows
    if args.max_eval_rows is not None:
        config.max_eval_rows = args.max_eval_rows
    if args.keras_epochs is not None:
        config.keras_epochs = args.keras_epochs
    if args.forest_trees is not None:
        config.forest_n_estimators = args.forest_trees
    config.save_models = not args.no_save_models

    result = run_baseline_training(config)
    test_summary = (
        result.summary_metrics[result.summary_metrics["split"].eq("test")]
        .sort_values("rmse")
        .reset_index(drop=True)
    )
    print("\nTest summary:")
    print(test_summary[["model", "rmse", "mae", "r2", "max_abs_error"]].to_string(index=False))
    print(f"\nArtifacts written to: {result.output_dir}")


if __name__ == "__main__":
    main()
