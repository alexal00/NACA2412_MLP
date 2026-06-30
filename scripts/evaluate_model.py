"""Evaluate saved baseline and DNN artifacts and generate final plots."""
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

from cp_surrogate.evaluation import (
    DEFAULT_ADVANCED_DNN_DIR,
    DEFAULT_BASELINE_DIR,
    DEFAULT_DATA_PATH,
    DEFAULT_DNN_BASELINE_DIR,
    DEFAULT_FINAL_FIGURES_DIR,
    DEFAULT_FINAL_OUTPUT_DIR,
    build_final_comparison,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--dnn-baseline-dir", type=Path, default=DEFAULT_DNN_BASELINE_DIR)
    parser.add_argument("--advanced-dnn-dir", type=Path, default=DEFAULT_ADVANCED_DNN_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FINAL_OUTPUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FINAL_FIGURES_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_final_comparison(
        data_path=args.data_path,
        baseline_dir=args.baseline_dir,
        dnn_baseline_dir=args.dnn_baseline_dir,
        advanced_dnn_dir=args.advanced_dnn_dir,
        output_dir=args.output_dir,
        figures_dir=args.figures_dir,
        random_state=args.random_state,
        device=args.device,
        batch_size=args.batch_size,
    )

    print("\nFinal model comparison on the case-based test split:")
    print(
        result.summary_metrics[
            ["model_label", "rmse", "mae", "r2", "max_abs_error"]
        ].to_string(index=False)
    )
    print(f"\nComparison tables written to: {result.output_dir}")
    print(f"Figures written to: {result.figures_dir}")


if __name__ == "__main__":
    main()
