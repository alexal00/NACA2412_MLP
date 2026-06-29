"""Checks for parsing raw XFLR5 pressure CSV files."""
from __future__ import annotations

import numpy as np

from cp_surrogate.data import CASE_COLUMNS, TARGET_COLUMNS, parse_xflr5_file
from cp_surrogate.paths import RAW_DATA_DIR


REQUIRED_COLUMNS = {
    "source_file",
    "airfoil_name",
    "reynolds",
    "flap_deg",
    "alpha_deg",
    "point_index",
    "lower_raw_point_index",
    "upper_raw_point_index",
    "raw_points_in_block",
    "points_in_block",
    "leading_edge_shared",
    "x_percent",
    "cl",
    "cd",
    "cm",
    *TARGET_COLUMNS,
}


def test_all_raw_csv_files_parse_without_errors() -> None:
    raw_files = sorted(RAW_DATA_DIR.glob("Re_*.csv"))

    assert raw_files, f"No raw XFLR5 CSV files found in {RAW_DATA_DIR}"

    for raw_file in raw_files:
        parsed = parse_xflr5_file(raw_file)

        assert not parsed.empty, f"{raw_file.name} parsed to an empty dataframe"
        assert REQUIRED_COLUMNS.issubset(parsed.columns)
        assert parsed["source_file"].eq(raw_file.name).all()
        assert parsed.groupby(CASE_COLUMNS).size().between(51, 52).all()


def test_known_positive_lift_case_has_paired_upper_and_lower_surfaces() -> None:
    parsed = parse_xflr5_file(RAW_DATA_DIR / "Re_0.5_0.csv")
    case = parsed[parsed["alpha_deg"].eq(5.0)].sort_values("point_index")

    assert len(case) == 51
    assert case["raw_points_in_block"].eq(101).all()
    assert case["points_in_block"].eq(51).all()
    assert case["leading_edge_shared"].all()
    assert case["point_index"].tolist() == list(range(len(case)))
    assert np.isclose(case["x_percent"].iloc[0], 0.0)
    assert np.isclose(case["x_percent"].iloc[-1], 100.0)

    leading_edge = case.iloc[0]
    trailing_edge = case.iloc[-1]
    assert np.isclose(leading_edge["cp_lower_viscous"], leading_edge["cp_upper_viscous"])
    assert np.isclose(trailing_edge["cp_lower_viscous"], trailing_edge["cp_upper_viscous"])

    station = case[np.isclose(case["x_percent"], 10.0)].iloc[0]
    assert station["cp_lower_viscous"] > station["cp_upper_viscous"]
    assert station["cp_lower_inviscid"] > station["cp_upper_inviscid"]
    assert not np.isclose(station["cp_lower_inviscid"], station["cp_lower_viscous"])
