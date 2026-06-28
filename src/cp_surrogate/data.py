"""Data loading and parsing scaffolds.

Student task:
1. Read all Re_*.csv files from data/raw.
2. Extract Reynolds, flap angle, alpha blocks, aerodynamic totals, and Cp values.
3. Build one tabular dataset with features and targets.
"""

from pathlib import Path


FEATURE_COLUMNS = ["reynolds", "alpha_deg", "flap_deg", "x_percent"]
TARGET_COLUMNS = ["cp_intrados", "cp_extrados"]
CASE_COLUMNS = ["reynolds", "alpha_deg", "flap_deg"]


def parse_xflr5_file(file_path: Path):
    """Parse one XFLR5 pressure CSV file.

    Return a dataframe with one row per surface pressure point.

    Required output columns:
    - reynolds
    - alpha_deg
    - flap_deg
    - point_index
    - x_percent
    - cp_intrados
    - cp_extrados
    - cl
    - cd
    - cm
    """
    raise NotImplementedError("Implement the parser as part of Milestone 4.")


def build_pressure_dataframe(raw_dir: Path):
    """Parse all raw Re_*.csv files and concatenate them."""
    raise NotImplementedError("Loop over raw files and combine parsed dataframes.")


def save_processed_dataset(df, output_path: Path) -> None:
    """Save the processed dataset as CSV or parquet."""
    raise NotImplementedError("Choose CSV first; parquet is optional.")

