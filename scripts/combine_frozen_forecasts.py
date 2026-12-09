"""Append later SKU forecasts to an unchanged archived first-half panel."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.replication.frozen_cohort import combine_frozen_forecasts


def _read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived", type=Path, required=True)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--last-archived-week", required=True)
    parser.add_argument("--expected-archived-weeks", type=int, default=26)
    parser.add_argument("--expected-extension-weeks", type=int, default=18)
    parser.add_argument("--archived-prediction-column", default="prediction")
    parser.add_argument("--archived-baseline-column", default="lag_qty_1w")
    parser.add_argument("--extension-prediction-column", default="prediction")
    parser.add_argument("--extension-baseline-column", default="lag_qty_1w")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    archived = _read(args.archived).rename(columns={
        args.archived_prediction_column: "prediction",
        args.archived_baseline_column: "lag_qty_1w",
    })
    extension = _read(args.extension).rename(columns={
        args.extension_prediction_column: "prediction",
        args.extension_baseline_column: "lag_qty_1w",
    })
    combined = combine_frozen_forecasts(
        archived, extension,
        last_archived_week=args.last_archived_week,
        expected_archived_weeks=args.expected_archived_weeks,
        expected_extension_weeks=args.expected_extension_weeks,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(args.output, index=False)
    print(f"Wrote {len(combined)} SKU forecasts to {args.output}")


if __name__ == "__main__":
    main()
