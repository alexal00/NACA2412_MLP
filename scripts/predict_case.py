"""Predict Cp curves for one Reynolds, alpha, and flap setting."""

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reynolds", type=float, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--flap", type=float, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(
        "Load the trained model and predict x_percent=0..100 for "
        f"Re={args.reynolds}, alpha={args.alpha}, flap={args.flap}."
    )


if __name__ == "__main__":
    main()
