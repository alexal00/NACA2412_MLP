"""Case-based train/validation/test splitting."""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd
from sklearn.model_selection import train_test_split

from .data import CASE_COLUMNS

CASE_ID_COLUMN = "case_id"
DEFAULT_STRATIFY_COLUMNS = ("flap_deg", "alpha_deg")


def _format_case_value(value) -> str:
    """Format numeric case values compactly while keeping stable IDs."""

    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.notna(numeric):
        return f"{float(numeric):g}"
    return str(value)


def _require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    missing_columns = sorted(set(columns).difference(df.columns))
    if missing_columns:
        raise ValueError(f"Dataframe is missing required columns: {missing_columns}")


def add_case_id(df: pd.DataFrame, *, case_id_column: str = CASE_ID_COLUMN) -> pd.DataFrame:
    """Return a copy with a stable aerodynamic case identifier.

    The identifier follows the convention:
    ``Re{reynolds_million}_flap{flap_deg}_aoa{alpha_deg}``.

    If ``reynolds_million`` is not present, it is derived from ``reynolds / 1e6``.
    Rows with the same Reynolds number, flap deflection, and angle of attack
    receive the same ID and must remain together during splitting.
    """

    _require_columns(df, ["flap_deg", "alpha_deg"])
    if "reynolds_million" not in df.columns:
        _require_columns(df, ["reynolds"])

    frame = df.copy()
    reynolds_million = (
        frame["reynolds_million"]
        if "reynolds_million" in frame.columns
        else frame["reynolds"] / 1_000_000.0
    )
    frame[case_id_column] = [
        f"Re{_format_case_value(re_million)}_"
        f"flap{_format_case_value(flap)}_"
        f"aoa{_format_case_value(alpha)}"
        for re_million, flap, alpha in zip(
            reynolds_million,
            frame["flap_deg"],
            frame["alpha_deg"],
            strict=True,
        )
    ]
    return frame


def _case_table(
    df: pd.DataFrame,
    *,
    case_id_column: str,
    stratify_columns: Sequence[str] | None,
) -> pd.DataFrame:
    columns = [case_id_column, *CASE_COLUMNS]
    if "reynolds_million" in df.columns:
        columns.append("reynolds_million")
    if stratify_columns is not None:
        columns.extend(stratify_columns)
    columns = list(dict.fromkeys(columns))

    cases = df[columns].drop_duplicates(subset=case_id_column).reset_index(drop=True)
    if len(cases) < 3:
        raise ValueError("At least three unique cases are required for train/val/test splitting.")

    if cases[case_id_column].duplicated().any():
        raise ValueError("case_id values must identify unique aerodynamic cases.")
    return cases


def _stratify_labels(
    cases: pd.DataFrame,
    stratify_columns: Sequence[str] | None,
) -> pd.Series | None:
    if not stratify_columns:
        return None
    _require_columns(cases, stratify_columns)
    return cases[list(stratify_columns)].astype(str).agg("|".join, axis=1)


def _train_test_split_cases(
    cases: pd.DataFrame,
    *,
    train_size: float,
    random_state: int,
    stratify_labels: pd.Series | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a case table, retrying without stratification when data is too sparse."""

    if stratify_labels is None or stratify_labels.nunique() <= 1:
        return train_test_split(
            cases,
            train_size=train_size,
            random_state=random_state,
            shuffle=True,
        )

    try:
        return train_test_split(
            cases,
            train_size=train_size,
            random_state=random_state,
            shuffle=True,
            stratify=stratify_labels,
        )
    except ValueError:
        return train_test_split(
            cases,
            train_size=train_size,
            random_state=random_state,
            shuffle=True,
        )


def case_based_split(
    df: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
    *,
    stratify_columns: Sequence[str] | None = DEFAULT_STRATIFY_COLUMNS,
    case_id_column: str = CASE_ID_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split complete aerodynamic cases into train, validation, and test dataframes.

    The split is performed on unique case IDs rather than individual pressure
    rows, preventing leakage between points from the same XFLR5 experiment.
    By default, case IDs are stratified by flap deflection and angle of attack
    before being assigned to train/validation/test.
    """

    split_sizes = (train_size, val_size, test_size)
    if any(size <= 0.0 for size in split_sizes):
        raise ValueError("Split sizes must be positive.")
    if abs(sum(split_sizes) - 1.0) > 1e-9:
        raise ValueError("Split sizes must sum to 1.0")

    frame = add_case_id(df, case_id_column=case_id_column)
    cases = _case_table(
        frame,
        case_id_column=case_id_column,
        stratify_columns=stratify_columns,
    )

    train_cases, holdout_cases = _train_test_split_cases(
        cases,
        train_size=train_size,
        random_state=random_state,
        stratify_labels=_stratify_labels(cases, stratify_columns),
    )
    relative_val_size = val_size / (val_size + test_size)
    holdout_stratify_labels = _stratify_labels(holdout_cases, stratify_columns)
    val_cases, test_cases = _train_test_split_cases(
        holdout_cases,
        train_size=relative_val_size,
        random_state=random_state + 1,
        stratify_labels=holdout_stratify_labels,
    )

    split_case_ids = {
        "train": set(train_cases[case_id_column]),
        "val": set(val_cases[case_id_column]),
        "test": set(test_cases[case_id_column]),
    }
    if split_case_ids["train"] & split_case_ids["val"]:
        raise RuntimeError("Train and validation case IDs overlap.")
    if split_case_ids["train"] & split_case_ids["test"]:
        raise RuntimeError("Train and test case IDs overlap.")
    if split_case_ids["val"] & split_case_ids["test"]:
        raise RuntimeError("Validation and test case IDs overlap.")

    train_df = frame[frame[case_id_column].isin(split_case_ids["train"])].copy()
    val_df = frame[frame[case_id_column].isin(split_case_ids["val"])].copy()
    test_df = frame[frame[case_id_column].isin(split_case_ids["test"])].copy()
    return train_df, val_df, test_df
