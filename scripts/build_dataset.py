"""Build the processed pressure dataset from raw XFLR5 CSV files."""

from cp_surrogate.data import build_pressure_dataframe, save_processed_dataset
from cp_surrogate.paths import PROCESSED_DATA_DIR, RAW_DATA_DIR


def main():
    output_path = PROCESSED_DATA_DIR / "xflr5_pressures.csv"
    df = build_pressure_dataframe(RAW_DATA_DIR)
    df.to_pickle(PROCESSED_DATA_DIR / "xflr5_dataset.pkl")

    save_processed_dataset(df, output_path)
    print(f"Saved processed dataset to {output_path}")    

    cases = df[["source_file", "alpha_deg"]].drop_duplicates()
    summary = {
        "files": df["source_file"].nunique(),
        "alpha_cases": len(cases),
        "rows": len(df),
        "reynolds_min": int(df["reynolds"].min()),
        "reynolds_max": int(df["reynolds"].max()),
        "flap_min": df["flap_deg"].min(),
        "flap_max": df["flap_deg"].max(),
        "alpha_min": df["alpha_deg"].min(),
        "alpha_max": df["alpha_deg"].max(),
        "points_per_block_min": int(df["points_in_block"].min()),
        "points_per_block_max": int(df["points_in_block"].max()),
    }

    print("Generated combined dataset matrix")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"pickle: {PROCESSED_DATA_DIR.name}")
    print(f"csv: {PROCESSED_DATA_DIR.name}")
    print()
    print(df.head(10).to_string(index=False))




if __name__ == "__main__":
    main()
