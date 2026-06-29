"""Build the processed pressure dataset from raw XFLR5 CSV files."""

from cp_surrogate.data import TARGET_COLUMNS, build_pressure_dataframe, save_processed_dataset
from cp_surrogate.paths import PROCESSED_DATA_DIR, RAW_DATA_DIR


def main():
    output_path = PROCESSED_DATA_DIR / "xflr5_pressures.csv"
    dataset_pickle_path = PROCESSED_DATA_DIR / "xflr5_dataset.pkl"
    dataset_csv_path = PROCESSED_DATA_DIR / "xflr5_dataset.csv"
    df = build_pressure_dataframe(RAW_DATA_DIR)
    df.to_pickle(dataset_pickle_path)
    df.to_csv(dataset_csv_path, index=False)

    save_processed_dataset(df, output_path)
    print(f"Saved processed dataset to {output_path}")    
    print(f"Saved dataset pickle to {dataset_pickle_path}")
    print(f"Saved dataset CSV to {dataset_csv_path}")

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
        "raw_points_per_block_min": int(df["raw_points_in_block"].min()),
        "raw_points_per_block_max": int(df["raw_points_in_block"].max()),
        "paired_points_per_block_min": int(df["points_in_block"].min()),
        "paired_points_per_block_max": int(df["points_in_block"].max()),
    }

    print("Generated combined dataset matrix")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"pickle: {dataset_pickle_path.name}")
    print(f"csv: {output_path.name}")
    print(f"dataset_csv: {dataset_csv_path.name}")
    print(f"targets: {', '.join(TARGET_COLUMNS)}")
    print()
    print(df.head(10).to_string(index=False))




if __name__ == "__main__":
    main()
