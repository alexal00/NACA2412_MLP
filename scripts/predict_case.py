"""Predict Cp curves for one Reynolds, alpha, and flap setting."""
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

from cp_surrogate.evaluation import DEFAULT_ADVANCED_DNN_DIR, predict_case_curve


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reynolds", type=float, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--flap", type=float, required=True)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_ADVANCED_DNN_DIR)
    parser.add_argument("--points", type=int, default=101)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8192)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = predict_case_curve(
        reynolds=args.reynolds,
        alpha_deg=args.alpha,
        flap_deg=args.flap,
        model_dir=args.model_dir,
        points=args.points,
        device=args.device,
        batch_size=args.batch_size,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.output, index=False)
        print(f"Predicted curve written to: {args.output}")
    print(predictions.to_string(index=False, max_rows=20))


if __name__ == "__main__":
    main()
