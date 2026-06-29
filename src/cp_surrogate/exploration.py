"""Dataset exploration helpers for the XFLR5 pressure dataset."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from cp_surrogate.data import TARGET_COLUMNS

CASE_COLUMNS = ["reynolds", "flap_deg", "alpha_deg"]
GLOBAL_COEFFICIENTS = ["cl", "cd", "cm"]


def _numeric_mask(series: pd.Series, values: float | Iterable[float] | None) -> np.ndarray:
    if values is None:
        return np.ones(len(series), dtype=bool)
    if isinstance(values, (str, bytes)):
        values = [float(values)]
    try:
        values_array = np.asarray(list(values), dtype=float)
    except TypeError:
        values_array = np.asarray([values], dtype=float)
    column = series.to_numpy(dtype=float)
    return np.logical_or.reduce([np.isclose(column, value) for value in values_array])


def filter_cases(
    df: pd.DataFrame,
    *,
    reynolds: float | Iterable[float] | None = None,
    flap_deg: float | Iterable[float] | None = None,
    alpha_deg: float | Iterable[float] | None = None,
) -> pd.DataFrame:
    """Filter rows by Reynolds number, flap deflection, and angle of attack."""

    mask = (
        _numeric_mask(df["reynolds"], reynolds)
        & _numeric_mask(df["flap_deg"], flap_deg)
        & _numeric_mask(df["alpha_deg"], alpha_deg)
    )
    return df.loc[mask].copy()


def case_table(df: pd.DataFrame, *, include_cp_stats: bool = True) -> pd.DataFrame:
    """Return one row per unique Reynolds/flap/alpha case."""

    aggregations: dict[str, str | list[str]] = {
        "source_file": "first",
        "points_in_block": "first",
    }
    for optional_column in ["airfoil_name", "reynolds_million", *GLOBAL_COEFFICIENTS]:
        if optional_column in df.columns:
            aggregations[optional_column] = "first"
    if include_cp_stats:
        aggregations.update(
            {
                column: ["min", "max", "mean"]
                for column in TARGET_COLUMNS
                if column in df.columns
            }
        )

    table = df.groupby(CASE_COLUMNS, sort=True).agg(aggregations).reset_index()
    table.columns = [
        "_".join(part for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in table.columns
    ]
    table = table.rename(
        columns={
            column: column.removesuffix("_first")
            for column in table.columns
            if column.endswith("_first")
        }
    )
    return table


def dataset_case_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize the available values of Reynolds, flap, and angle of attack."""

    rows = []
    for column in CASE_COLUMNS:
        values = np.sort(df[column].dropna().unique())
        rows.append(
            {
                "parameter": column,
                "n_values": len(values),
                "min": float(values[0]) if len(values) else np.nan,
                "max": float(values[-1]) if len(values) else np.nan,
                "values": values.tolist(),
            }
        )
    return pd.DataFrame(rows)


def case_grid_coverage(
    df: pd.DataFrame,
    *,
    expected_reynolds: Iterable[float] | None = None,
) -> pd.DataFrame:
    """Show Reynolds coverage for each flap/angle-of-attack combination."""

    cases = case_table(df, include_cp_stats=False)
    expected = (
        np.sort(cases["reynolds"].unique())
        if expected_reynolds is None
        else np.asarray(list(expected_reynolds), dtype=float)
    )
    coverage = (
        cases.groupby(["flap_deg", "alpha_deg"], sort=True)
        .agg(
            n_reynolds=("reynolds", "nunique"),
            reynolds_min=("reynolds", "min"),
            reynolds_max=("reynolds", "max"),
            reynolds_values=("reynolds", lambda values: sorted(values.unique())),
            n_points=("points_in_block", "first"),
        )
        .reset_index()
    )
    coverage["complete_reynolds_sweep"] = coverage["n_reynolds"] == len(expected)
    return coverage


def reynolds_evolution_table(
    df: pd.DataFrame,
    *,
    alpha_deg: float,
    flap_deg: float,
    include_cp_stats: bool = True,
) -> pd.DataFrame:
    """Return case-level values sorted by Reynolds for fixed alpha and flap."""

    filtered = filter_cases(df, alpha_deg=alpha_deg, flap_deg=flap_deg)
    if filtered.empty:
        raise ValueError(f"No cases found for alpha={alpha_deg} and flap={flap_deg}.")

    table = case_table(filtered, include_cp_stats=include_cp_stats).sort_values("reynolds")
    for coefficient in GLOBAL_COEFFICIENTS:
        if coefficient in table.columns:
            table[f"{coefficient}_delta_vs_prev_re"] = table[coefficient].diff()
    return table.reset_index(drop=True)
