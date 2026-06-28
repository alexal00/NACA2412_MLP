"""Case-based train/validation/test splitting."""

from .data import CASE_COLUMNS


def add_case_id(df):
    """Create a stable case identifier from Reynolds, alpha, and flap angle."""
    raise NotImplementedError("Build a case id from CASE_COLUMNS.")


def case_based_split(df, train_size=0.70, val_size=0.15, test_size=0.15, random_state=42):
    """Split complete aerodynamic cases without row leakage."""
    if abs(train_size + val_size + test_size - 1.0) > 1e-9:
        raise ValueError("Split sizes must sum to 1.0")
    raise NotImplementedError("Use grouped case ids to split complete cases.")

