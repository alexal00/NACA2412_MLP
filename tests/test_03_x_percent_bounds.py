"""Checks for chordwise x_percent bounds in processed datasets."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cp_surrogate.data import CASE_COLUMNS
from cp_surrogate.paths import PROCESSED_DATA_DIR


PROCESSED_DATASETS = (
    PROCESSED_DATA_DIR / "xflr5_pressures.csv",
    PROCESSED_DATA_DIR / "xflr5_dataset.csv",
    PROCESSED_DATA_DIR / "xflr5_dataset.pkl",
)


def _load_x_percent_frame(path):
    columns = CASE_COLUMNS + ["x_percent"]
    if path.suffix == ".pkl":
        return pd.read_pickle(path)[columns]
    return pd.read_csv(path, usecols=columns)


@pytest.mark.parametrize("path", PROCESSED_DATASETS)
def test_x_percent_is_finite_and_bounded(path) -> None:
    assert path.exists(), f"Processed dataset not found: {path}"

    frame = _load_x_percent_frame(path)
    x_percent = frame["x_percent"]

    assert x_percent.notna().all()
    assert np.isfinite(x_percent).all()
    assert x_percent.ge(0.0).all()
    assert x_percent.le(100.0).all()

    maximum = float(x_percent.max())
    assert np.isclose(maximum, 1.0) or np.isclose(maximum, 100.0)


@pytest.mark.parametrize("path", PROCESSED_DATASETS)
def test_each_case_covers_the_full_chord_range(path) -> None:
    frame = _load_x_percent_frame(path)
    bounds = frame.groupby(CASE_COLUMNS)["x_percent"].agg(["min", "max"])

    assert np.isclose(bounds["min"], 0.0).all()
    assert np.logical_or(
        np.isclose(bounds["max"], 1.0),
        np.isclose(bounds["max"], 100.0),
    ).all()
