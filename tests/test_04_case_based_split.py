"""Checks for case-based train/validation/test splitting."""
from __future__ import annotations

import pandas as pd

from cp_surrogate.split import add_case_id, case_based_split


def _synthetic_pressure_rows() -> pd.DataFrame:
    rows = []
    for reynolds_million in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        for flap_deg in [0.0, 6.0]:
            for alpha_deg in [-5.0, 0.0, 5.0]:
                for point_index, x_percent in enumerate([0.0, 50.0, 100.0]):
                    rows.append(
                        {
                            "reynolds_million": reynolds_million,
                            "reynolds": reynolds_million * 1_000_000.0,
                            "flap_deg": flap_deg,
                            "alpha_deg": alpha_deg,
                            "point_index": point_index,
                            "x_percent": x_percent,
                        }
                    )
    return pd.DataFrame(rows)


def test_add_case_id_uses_reynolds_million_flap_and_alpha() -> None:
    df = pd.DataFrame(
        {
            "reynolds_million": [0.5, 0.5, 1.2],
            "reynolds": [500000.0, 500000.0, 1200000.0],
            "flap_deg": [6.0, 6.0, 0.0],
            "alpha_deg": [-3.0, -3.0, 5.0],
        }
    )

    with_case_id = add_case_id(df)

    assert "case_id" not in df.columns
    assert with_case_id["case_id"].tolist() == [
        "Re0.5_flap6_aoa-3",
        "Re0.5_flap6_aoa-3",
        "Re1.2_flap0_aoa5",
    ]


def test_case_based_split_keeps_pressure_rows_from_same_case_together() -> None:
    df = _synthetic_pressure_rows()

    train_df, val_df, test_df = case_based_split(
        df,
        train_size=0.60,
        val_size=0.20,
        test_size=0.20,
        random_state=7,
    )

    train_cases = set(train_df["case_id"])
    val_cases = set(val_df["case_id"])
    test_cases = set(test_df["case_id"])

    assert train_cases
    assert val_cases
    assert test_cases
    assert train_cases.isdisjoint(val_cases)
    assert train_cases.isdisjoint(test_cases)
    assert val_cases.isdisjoint(test_cases)
    assert train_cases | val_cases | test_cases == set(add_case_id(df)["case_id"])

    for split_df in [train_df, val_df, test_df]:
        rows_per_case = split_df.groupby("case_id").size()
        assert rows_per_case.eq(3).all()


def test_case_based_split_can_derive_case_id_from_reynolds() -> None:
    df = _synthetic_pressure_rows().drop(columns="reynolds_million")

    with_case_id = add_case_id(df)

    assert with_case_id["case_id"].str.startswith("Re").all()
    assert "Re0.3_flap0_aoa-5" in set(with_case_id["case_id"])
