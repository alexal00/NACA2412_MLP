"""Compare row-random and case-based splits to demonstrate leakage."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.getenv("TMPDIR", "/tmp")) / "matplotlib"))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib.pyplot as plt

from cp_surrogate.evaluation import DEFAULT_DATA_PATH, load_pressure_dataframe
from cp_surrogate.extensions import compare_row_vs_case_split
from cp_surrogate.paths import FIGURES_DIR, MODELS_DIR

DEFAULT_OUTPUT_PATH = MODELS_DIR / "final_comparison" / "leakage_split_comparison.csv"
DEFAULT_FIGURE_PATH = FIGURES_DIR / "final_comparison" / "leakage_split_comparison.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE_PATH)
    parser.add_argument("--max-train-rows", type=int, default=30_000)
    parser.add_argument("--max-test-rows", type=int, default=20_000)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_pressure_dataframe(args.data_path)
    comparison = compare_row_vs_case_split(
        df,
        max_train_rows=args.max_train_rows,
        max_test_rows=args.max_test_rows,
        random_state=args.random_state,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.output, index=False)
    _plot_leakage_comparison(comparison, args.figure)

    print("\nRow-vs-case split comparison:")
    print(
        comparison[
            [
                "split_strategy",
                "rmse",
                "mae",
                "r2",
                "overlapping_cases",
                "test_case_overlap_fraction",
            ]
        ].to_string(index=False)
    )
    print(f"\nTable written to: {args.output}")
    print(f"Figure written to: {args.figure}")


def _plot_leakage_comparison(comparison, figure_path: Path) -> None:
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.bar(
        comparison["split_strategy"].str.replace("_", " "),
        comparison["rmse"],
        color=["#98c1d9", "#ee6c4d"],
    )
    ax.set_ylabel("Test RMSE")
    ax.set_title("Random row split can hide case leakage")
    ax.grid(True, axis="y", alpha=0.28)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
