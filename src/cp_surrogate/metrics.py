"""Regression metrics for multi-output Cp prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cp_surrogate.data import CASE_COLUMNS, TARGET_COLUMNS


def _as_2d_array(values, *, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 1D or 2D array.")
    return array


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    residual_sum = float(np.sum(np.square(y_true - y_pred)))
    centered_sum = float(np.sum(np.square(y_true - np.mean(y_true, axis=0))))
    if centered_sum == 0.0:
        return np.nan
    return 1.0 - residual_sum / centered_sum


def _prediction_column(frame: pd.DataFrame, target: str) -> str:
    candidates = (f"{target}_pred", f"pred_{target}")
    for column in candidates:
        if column in frame.columns:
            return column
    raise ValueError(
        f"Missing prediction column for {target!r}. Expected one of {candidates}."
    )


def regression_metrics(y_true, y_pred, target_names=tuple(TARGET_COLUMNS)):
    """Return MAE, RMSE, R2, and max absolute error per target."""

    true = _as_2d_array(y_true, name="y_true")
    pred = _as_2d_array(y_pred, name="y_pred")
    if true.shape != pred.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, got {true.shape} and {pred.shape}."
        )
    if len(target_names) != true.shape[1]:
        raise ValueError("target_names must contain one name per target column.")

    rows = []
    for index, target_name in enumerate(target_names):
        errors = true[:, index] - pred[:, index]
        rows.append(
            {
                "target": target_name,
                "mae": float(np.mean(np.abs(errors))),
                "rmse": float(np.sqrt(np.mean(np.square(errors)))),
                "r2": _r2_score(true[:, [index]], pred[:, [index]]),
                "max_abs_error": float(np.max(np.abs(errors))),
            }
        )

    all_errors = true - pred
    rows.append(
        {
            "target": "all_targets",
            "mae": float(np.mean(np.abs(all_errors))),
            "rmse": float(np.sqrt(np.mean(np.square(all_errors)))),
            "r2": float(np.nanmean([row["r2"] for row in rows])),
            "max_abs_error": float(np.max(np.abs(all_errors))),
        }
    )
    return pd.DataFrame(rows)


def case_level_metrics(
    df_with_predictions,
    target_columns=tuple(TARGET_COLUMNS),
    group_columns=tuple(CASE_COLUMNS),
    *,
    model: str | None = None,
    split: str | None = None,
):
    """Compute errors grouped by Reynolds, alpha, and flap angle."""
    required_columns = set(group_columns).union(target_columns)
    missing_columns = sorted(required_columns.difference(df_with_predictions.columns))
    if missing_columns:
        raise ValueError(f"Dataframe is missing required columns: {missing_columns}")

    frame = df_with_predictions.copy()
    residual_columns = []
    for target in target_columns:
        pred_column = _prediction_column(frame, target)
        residual_column = f"{target}_error"
        frame[residual_column] = frame[target] - frame[pred_column]
        residual_columns.append(residual_column)

    residuals = frame[residual_columns].to_numpy(dtype=float)
    frame["row_rmse"] = np.sqrt(np.mean(np.square(residuals), axis=1))
    frame["row_mae"] = np.mean(np.abs(residuals), axis=1)
    frame["row_max_abs_error"] = np.max(np.abs(residuals), axis=1)

    grouped = (
        frame.groupby(list(group_columns), as_index=False)
        .agg(
            case_rmse=("row_rmse", lambda values: float(np.sqrt(np.mean(np.square(values))))),
            case_mae=("row_mae", "mean"),
            max_abs_error=("row_max_abs_error", "max"),
            rows=("row_rmse", "size"),
        )
        .sort_values("case_rmse", ascending=False, ignore_index=True)
    )
    if split is not None:
        grouped.insert(0, "split", split)
    if model is not None:
        grouped.insert(0, "model", model)
    return grouped
