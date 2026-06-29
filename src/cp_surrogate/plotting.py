"""Plotting helpers for Cp surrogate evaluation and dataset exploration."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd

from cp_surrogate.aero import extract_naca4_code, naca4_coordinates
from cp_surrogate.data import TARGET_COLUMNS
from cp_surrogate.exploration import filter_cases

CASE_COLUMNS = ["reynolds", "flap_deg", "alpha_deg"]
CP_KINDS = ("inviscid", "viscous")
SURFACES = ("lower", "upper")


def _save_figure(fig: plt.Figure, output_path: str | Path | None) -> None:
    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")


def _as_1d(values) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 1:
        return array
    if array.ndim == 2 and 1 in array.shape:
        return array.ravel()
    return array


def _iter_cp_kinds(cp_kind: str) -> tuple[str, ...]:
    if cp_kind == "both":
        return CP_KINDS
    if cp_kind not in CP_KINDS:
        raise ValueError(f"cp_kind must be one of {(*CP_KINDS, 'both')}, got {cp_kind!r}.")
    return (cp_kind,)


def _cp_column(surface: str, cp_kind: str) -> str:
    if surface not in SURFACES:
        raise ValueError(f"surface must be one of {SURFACES}, got {surface!r}.")
    if cp_kind not in CP_KINDS:
        raise ValueError(f"cp_kind must be one of {CP_KINDS}, got {cp_kind!r}.")
    return f"cp_{surface}_{cp_kind}"


def _prediction_column(frame: pd.DataFrame, column: str) -> str:
    pred_column = f"{column}_pred"
    return pred_column if pred_column in frame.columns else column


def _target_label(column: str) -> str:
    return column.removeprefix("cp_").replace("_", " ")


def _case_label(case_df: pd.DataFrame, *, include_coefficients: bool = True) -> str:
    row = case_df.iloc[0]
    label = (
        f"Re={row['reynolds'] / 1e6:.1f}M, "
        f"alpha={row['alpha_deg']:g} deg, delta={row['flap_deg']:g} deg"
    )
    if include_coefficients and {"cl", "cd", "cm"}.issubset(case_df.columns):
        label += f" | CL={row['cl']:.3f}, CD={row['cd']:.3f}, CM={row['cm']:.3f}"
    return label


def _line_value(value: float | Iterable[float] | None) -> str:
    if value is None:
        return "all"
    if isinstance(value, (int, float, np.number, str)):
        return f"{float(value):g}"
    values = [f"{float(item):g}" for item in value]
    return ", ".join(values)


def _default_group_columns(case_df: pd.DataFrame) -> list[str]:
    candidates = ["flap_deg", "alpha_deg"]
    varying = [column for column in candidates if case_df[column].nunique() > 1]
    return varying or candidates


def _format_group_label(columns: list[str], key) -> str:
    if not isinstance(key, tuple):
        key = (key,)
    labels = []
    for column, value in zip(columns, key, strict=False):
        unit = " deg" if column in {"flap_deg", "alpha_deg"} else ""
        labels.append(f"{column}={value:g}{unit}")
    return ", ".join(labels)


def _add_airfoil_background(
    ax: plt.Axes,
    *,
    naca_code: str,
    flap_deg: float,
    chord: float = 1.0,
    flap_hinge: float = 0.75,
) -> None:
    geometry = naca4_coordinates(
        naca_code,
        chord=chord,
        n_points=300,
        flap_deflection_deg=flap_deg,
        flap_hinge=flap_hinge,
    )
    x_profile = np.concatenate(
        [
            geometry["upper_x"].to_numpy() / chord,
            geometry["lower_x"].to_numpy()[::-1] / chord,
        ]
    )
    y_profile = np.concatenate(
        [
            geometry["upper_y"].to_numpy() / chord,
            geometry["lower_y"].to_numpy()[::-1] / chord,
        ]
    )
    scale = max(np.nanmax(np.abs(y_profile)), 1e-9)
    y_axes = 0.10 + 0.08 * y_profile / scale
    transform = blended_transform_factory(ax.transData, ax.transAxes)
    ax.fill(
        x_profile,
        y_axes,
        color="0.75",
        alpha=0.28,
        linewidth=0.8,
        edgecolor="0.45",
        transform=transform,
        zorder=0,
    )


def plot_loss_curve(history, output_path=None):
    """Plot training and validation loss vs epoch."""

    history_df = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(7, 4))
    for column in history_df.columns:
        ax.plot(history_df.index + 1, history_df[column], marker="o", label=column)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training history")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save_figure(fig, output_path)
    return fig, ax


def plot_predicted_vs_true(y_true, y_pred, output_path=None, target_names=None):
    """Scatter predicted Cp values against true Cp values."""

    true = _as_1d(y_true)
    pred = _as_1d(y_pred)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    if true.ndim == 1:
        true = true.reshape(-1, 1)
        pred = pred.reshape(-1, 1)

    if target_names is None and true.shape[1] == len(TARGET_COLUMNS):
        target_names = TARGET_COLUMNS
    if target_names is None:
        target_names = [f"Target {index + 1}" for index in range(true.shape[1])]
    if len(target_names) != true.shape[1]:
        raise ValueError("target_names must have one label per target column.")

    fig, axes = plt.subplots(1, true.shape[1], figsize=(5 * true.shape[1], 4), squeeze=False)
    for index, ax in enumerate(axes.ravel()):
        ax.scatter(true[:, index], pred[:, index], s=10, alpha=0.45)
        limits = [
            min(float(true[:, index].min()), float(pred[:, index].min())),
            max(float(true[:, index].max()), float(pred[:, index].max())),
        ]
        ax.plot(limits, limits, color="black", linewidth=1)
        ax.set_xlabel("True Cp")
        ax.set_ylabel("Predicted Cp")
        ax.set_title(_target_label(target_names[index]))
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, output_path)
    return fig, axes.ravel()


def plot_cp_curve(case_df, prediction_df=None, output_path=None, *, cp_kind: str = "viscous"):
    """Plot true and optional predicted Cp curves for one or more cases."""

    fig, ax = plot_cp_reynolds_evolution(case_df, output_path=None, cp_kind=cp_kind)
    if prediction_df is not None:
        pred = prediction_df.sort_values("x_percent")
        x = pred["x_percent"].to_numpy(dtype=float) / 100.0
        for kind in _iter_cp_kinds(cp_kind):
            lower_column = _prediction_column(pred, _cp_column("lower", kind))
            upper_column = _prediction_column(pred, _cp_column("upper", kind))
            ax.plot(
                x,
                pred[upper_column],
                color="black",
                linestyle=":",
                label=f"predicted upper {kind}",
            )
            ax.plot(
                x,
                pred[lower_column],
                color="black",
                linestyle="-.",
                label=f"predicted lower {kind}",
            )
        ax.legend(fontsize=8)
    _save_figure(fig, output_path)
    return fig, ax


def plot_cp_reynolds_evolution(
    df: pd.DataFrame,
    *,
    reynolds: float | Iterable[float] | None = None,
    flap_deg: float | Iterable[float] | None = None,
    alpha_deg: float | Iterable[float] | None = None,
    naca_code: str | None = None,
    chord: float = 1.0,
    flap_hinge: float = 0.75,
    show_airfoil: bool = True,
    colors: Iterable[str] | None = None,
    markers: Iterable[str] | None = None,
    cp_kind: str = "both",
    figsize: tuple[float, float] = (10, 6),
    title: str | None = None,
    ax: plt.Axes | None = None,
    output_path: str | Path | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot lower/upper Cp curves for selected cases with inverted Cp axis."""

    filtered = filter_cases(df, reynolds=reynolds, flap_deg=flap_deg, alpha_deg=alpha_deg)
    if filtered.empty:
        raise ValueError("No pressure cases match the requested filters.")
    cp_kinds = _iter_cp_kinds(cp_kind)
    required_cp_columns = {
        _cp_column(surface, kind)
        for surface in SURFACES
        for kind in cp_kinds
    }
    missing_cp_columns = sorted(required_cp_columns.difference(filtered.columns))
    if missing_cp_columns:
        raise ValueError(f"Missing Cp columns: {missing_cp_columns}")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    color_cycle = list(colors) if colors is not None else plt.rcParams["axes.prop_cycle"].by_key()["color"]
    marker_cycle = list(markers) if markers is not None else [None]
    grouped = filtered.groupby(CASE_COLUMNS, sort=True)
    for index, (_, case_df) in enumerate(grouped):
        case = case_df.sort_values("x_percent")
        x = case["x_percent"].to_numpy(dtype=float) / 100.0
        color = color_cycle[index % len(color_cycle)]
        marker = marker_cycle[index % len(marker_cycle)]
        label = _case_label(case)
        for kind in cp_kinds:
            suffix = f" {kind}"
            alpha = 0.68 if kind == "inviscid" and len(cp_kinds) > 1 else 1.0
            ax.plot(
                x,
                case[_cp_column("upper", kind)],
                color=color,
                linestyle="--",
                marker=marker,
                markevery=10,
                linewidth=1.7,
                alpha=alpha,
                label=f"{label} upper{suffix}",
            )
            ax.plot(
                x,
                case[_cp_column("lower", kind)],
                color=color,
                linestyle="-",
                marker=marker,
                markevery=10,
                linewidth=1.7,
                alpha=alpha,
                label=f"{label} lower{suffix}",
            )

    first_case = filtered.iloc[0]
    inferred_naca = naca_code or extract_naca4_code(
        first_case["airfoil_name"] if "airfoil_name" in filtered else None
    )
    if show_airfoil:
        _add_airfoil_background(
            ax,
            naca_code=inferred_naca,
            flap_deg=float(first_case["flap_deg"]),
            chord=chord,
            flap_hinge=flap_hinge,
        )

    ax.set_xlabel("x/c")
    ax.set_ylabel("Cp")
    ax.set_xlim(-0.02, 1.02)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.28)
    if title is None:
        title = (
            f"Cp evolution ({cp_kind}) "
            f"(Re={_line_value(reynolds)}, alpha={_line_value(alpha_deg)} deg, "
            f"delta={_line_value(flap_deg)} deg)"
        )
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save_figure(fig, output_path)
    return fig, ax


def plot_aero_coefficients_evolution(
    df: pd.DataFrame,
    *,
    reynolds: float | Iterable[float] | None = None,
    flap_deg: float | Iterable[float] | None = None,
    alpha_deg: float | Iterable[float] | None = None,
    coefficient_columns: tuple[str, ...] = ("cl", "cd", "cm"),
    group_columns: list[str] | None = None,
    markers: Iterable[str] | None = None,
    figsize: tuple[float, float] = (9, 8),
    output_path: str | Path | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot global CL, CD, and CM evolution against Reynolds number."""

    filtered = filter_cases(df, reynolds=reynolds, flap_deg=flap_deg, alpha_deg=alpha_deg)
    if filtered.empty:
        raise ValueError("No aerodynamic cases match the requested filters.")

    missing_coefficients = [column for column in coefficient_columns if column not in filtered]
    if missing_coefficients:
        raise ValueError(f"Missing coefficient columns: {missing_coefficients}")

    case_df = (
        filtered.groupby(CASE_COLUMNS, sort=True)
        .agg({coefficient: "first" for coefficient in coefficient_columns})
        .reset_index()
    )
    group_columns = group_columns or _default_group_columns(case_df)
    marker_cycle = list(markers) if markers is not None else ["o", "s", "^", "D", "v", "P", "X"]

    fig, axes = plt.subplots(
        len(coefficient_columns),
        1,
        figsize=figsize,
        sharex=True,
        squeeze=False,
    )
    axes_array = axes.ravel()
    for group_index, (key, group) in enumerate(case_df.groupby(group_columns, sort=True)):
        group = group.sort_values("reynolds")
        label = _format_group_label(group_columns, key)
        x = group["reynolds"].to_numpy(dtype=float) / 1e6
        marker = marker_cycle[group_index % len(marker_cycle)]
        for ax, coefficient in zip(axes_array, coefficient_columns, strict=True):
            ax.plot(x, group[coefficient], marker=marker, linewidth=1.8, label=label)

    for ax, coefficient in zip(axes_array, coefficient_columns, strict=True):
        ax.set_ylabel(coefficient.upper())
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes_array[-1].set_xlabel("Reynolds number [million]")
    fig.suptitle("Global aerodynamic coefficient evolution", y=0.995)
    fig.tight_layout()
    _save_figure(fig, output_path)
    return fig, axes_array


def plot_residuals(df_with_predictions, output_path=None, target_columns=None):
    """Plot residuals against x_percent for Cp target predictions."""

    target_columns = list(TARGET_COLUMNS if target_columns is None else target_columns)
    required_columns = {"x_percent"}
    for column in target_columns:
        required_columns.add(column)
        required_columns.add(f"{column}_pred")
    missing_columns = sorted(required_columns.difference(df_with_predictions.columns))
    if missing_columns:
        raise ValueError(f"df_with_predictions is missing columns: {missing_columns}")

    frame = df_with_predictions.copy()
    residual_columns = []
    for column in target_columns:
        residual_column = f"{column}_residual"
        frame[residual_column] = frame[column] - frame[f"{column}_pred"]
        residual_columns.append(residual_column)

    fig, ax = plt.subplots(figsize=(8, 4))
    for column, residual_column in zip(target_columns, residual_columns, strict=True):
        ax.scatter(
            frame["x_percent"],
            frame[residual_column],
            s=12,
            alpha=0.45,
            label=_target_label(column),
        )
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xlabel("x/c [%]")
    ax.set_ylabel("Cp residual")
    ax.set_title("Pressure coefficient residuals")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _save_figure(fig, output_path)
    return fig, ax
