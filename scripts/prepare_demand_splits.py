"""Validate an engineered SKU-week feature table and write temporal splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Engineered SKU-week Parquet file")
    parser.add_argument("--config", type=Path, default=Path("configs/data_spike_uplift.yaml"))
    parser.add_argument("--train-end-year", type=int, default=2023)
    parser.add_argument("--validation-year", type=int, default=2024)
    parser.add_argument("--test-year", type=int, default=2025)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    frame = pd.read_parquet(args.input)
    required = {"sku", "week_start_date", "company_name", config["target"]["regression"]}
    required.update(config.get("feature_include", []))
    missing = sorted(required.difference(frame))
    if missing:
        parser.error(f"Input is missing configured columns: {missing}")
    frame["week_start_date"] = pd.to_datetime(frame.week_start_date, errors="raise")
    if frame.duplicated(["sku", "week_start_date"]).any():
        parser.error("Duplicate SKU-week rows")
    target = pd.to_numeric(frame[config["target"]["regression"]], errors="coerce")
    if not np.isfinite(target).all() or (target < 0).any():
        parser.error("Next-week quantity must be finite and nonnegative")
    if not args.train_end_year < args.validation_year < args.test_year:
        parser.error("Split years must increase")
    years = frame.week_start_date.dt.year
    masks = {
        "train": years.le(args.train_end_year),
        "valid": years.eq(args.validation_year),
        "test": years.eq(args.test_year),
    }
    for label, mask in masks.items():
        if not mask.any():
            parser.error(f"No rows for {label} split")
        path = Path(config["paths"][label])
        if path.exists():
            parser.error(f"Split already exists: {path}")
    for label, mask in masks.items():
        path = Path(config["paths"][label])
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.loc[mask].sort_values(["week_start_date", "sku"]).to_parquet(path, index=False)
        print(f"{label}: {int(mask.sum())} rows -> {path}")


if __name__ == "__main__":
    main()
