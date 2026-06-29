"""Checks for processed dataset feature and target columns."""
from __future__ import annotations

import pandas as pd
import pytest

from cp_surrogate.data import FEATURE_COLUMNS, TARGET_COLUMNS
from cp_surrogate.paths import PROCESSED_DATA_DIR


PROCESSED_CSV_PATHS = (
    PROCESSED_DATA_DIR / "xflr5_pressures.csv",
    PROCESSED_DATA_DIR / "xflr5_dataset.csv",
)
PROCESSED_PICKLE_PATH = PROCESSED_DATA_DIR / "xflr5_dataset.pkl"
EXPECTED_COLUMNS = set(FEATURE_COLUMNS + TARGET_COLUMNS)
OLD_TARGET_COLUMNS = {"cp_intrados", "cp_extrados"}


def _csv_columns(path):
    return pd.read_csv(path, nrows=0).columns


def _pickle_columns(path):
    return pd.read_pickle(path).columns


@pytest.mark.parametrize("path", PROCESSED_CSV_PATHS)
def test_processed_csv_has_expected_feature_and_target_columns(path) -> None:
    assert path.exists(), f"Processed CSV not found: {path}"

    columns = _csv_columns(path)

    assert EXPECTED_COLUMNS.issubset(columns)
    assert OLD_TARGET_COLUMNS.isdisjoint(columns)


def test_processed_pickle_has_expected_feature_and_target_columns() -> None:
    assert PROCESSED_PICKLE_PATH.exists(), f"Processed pickle not found: {PROCESSED_PICKLE_PATH}"

    columns = _pickle_columns(PROCESSED_PICKLE_PATH)

    assert EXPECTED_COLUMNS.issubset(columns)
    assert OLD_TARGET_COLUMNS.isdisjoint(columns)


def test_processed_csv_and_pickle_share_the_same_schema() -> None:
    pickle_columns = list(_pickle_columns(PROCESSED_PICKLE_PATH))

    for csv_path in PROCESSED_CSV_PATHS:
        assert list(_csv_columns(csv_path)) == pickle_columns
