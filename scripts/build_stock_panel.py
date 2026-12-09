"""Align weekly forecast origins with later adjusted-close return targets."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.replication.market_panel import build_close_return_panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origins", type=Path, required=True)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    origins = pd.read_parquet(args.origins)
    prices = pd.read_parquet(args.prices)
    output = build_close_return_panel(origins, prices)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(args.output, index=False)
    print(f"Wrote {len(output)} issuer-week rows to {args.output}")


if __name__ == "__main__":
    main()
