"""Build the processed pressure dataset from raw XFLR5 CSV files."""

from cp_surrogate.data import build_pressure_dataframe, save_processed_dataset
from cp_surrogate.paths import PROCESSED_DATA_DIR, RAW_DATA_DIR


def main() -> None:
    output_path = PROCESSED_DATA_DIR / "xflr5_pressures.csv"
    df = build_pressure_dataframe(RAW_DATA_DIR)
    save_processed_dataset(df, output_path)
    print(f"Saved processed dataset to {output_path}")


if __name__ == "__main__":
    main()
