from __future__ import annotations

import numpy as np
import pandas as pd

from cp_surrogate.data import TARGET_COLUMNS
from cp_surrogate.extensions import (
    build_curve_sequence_data,
    compare_row_vs_case_split,
    curve_smoothness_penalty,
)


def _extension_dataframe() -> pd.DataFrame:
    records = []
    for reynolds in [300_000.0, 400_000.0, 500_000.0]:
        for flap_deg in [0.0, 6.0]:
            alpha_deg = 2.0 + flap_deg / 6.0
            for x_percent in [0.0, 50.0, 100.0]:
                base = reynolds / 1e6 + 0.1 * alpha_deg + 0.02 * flap_deg + x_percent / 100.0
                records.append(
                    {
                        "reynolds": reynolds,
                        "alpha_deg": alpha_deg,
                        "flap_deg": flap_deg,
                        "x_percent": x_percent,
                        "cp_lower_inviscid": base,
                        "cp_lower_viscous": base + 0.1,
                        "cp_upper_inviscid": -base,
                        "cp_upper_viscous": -base + 0.1,
                    }
                )
    return pd.DataFrame.from_records(records)


def test_build_curve_sequence_data_groups_complete_cases() -> None:
    sequence_data = build_curve_sequence_data(_extension_dataframe())

    assert sequence_data.case_features.shape == (6, 3)
    assert sequence_data.curves.shape == (6, 3, len(TARGET_COLUMNS))
    np.testing.assert_allclose(sequence_data.x_grid, [0.0, 50.0, 100.0])


def test_curve_smoothness_penalty_is_zero_for_linear_curves() -> None:
    linear_curve = np.array(
        [
            [
                [0.0, 1.0],
                [0.5, 1.5],
                [1.0, 2.0],
            ]
        ],
        dtype=float,
    )

    assert curve_smoothness_penalty(linear_curve) == 0.0


def test_compare_row_vs_case_split_returns_two_strategies() -> None:
    comparison = compare_row_vs_case_split(
        _extension_dataframe(),
        max_train_rows=None,
        max_test_rows=None,
        random_state=7,
    )

    assert set(comparison["split_strategy"]) == {"row_random_split", "case_based_split"}
    assert comparison["rmse"].notna().all()
