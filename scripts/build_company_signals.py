"""Build paper-style company demand signals from SKU forecast rows."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.replication.company_signals import build_company_signals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="SKU forecast Parquet file")
    parser.add_argument("--history", type=Path,
                        help="Earlier SKU forecasts needed for causal error correction")
    parser.add_argument("--output", type=Path, required=True, help="Company signal Parquet file")
    parser.add_argument("--prediction-column", default="prediction")
    parser.add_argument("--baseline-column", default="lag_qty_1w")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    frame = pd.read_parquet(args.input)
    if args.history:
        history = pd.read_parquet(args.history)
        frame = pd.concat([history, frame], ignore_index=True)
    result = build_company_signals(
        frame,
        prediction_column=args.prediction_column,
        baseline_column=args.baseline_column,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    print(f"Wrote {len(result)} company-week signals to {args.output}")


if __name__ == "__main__":
    main()
