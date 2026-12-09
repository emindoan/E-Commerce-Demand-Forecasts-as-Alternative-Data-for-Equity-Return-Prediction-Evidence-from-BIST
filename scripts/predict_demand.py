"""Apply a trained demand model to engineered future SKU-week features."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Saved final_model.joblib")
    parser.add_argument("--input", type=Path, required=True, help="Engineered SKU-week Parquet file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/data_spike_uplift.yaml"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    config = yaml.safe_load(args.config.read_text())
    frame = pd.read_parquet(args.input)
    required = {"sku", "company_name", "week_start_date", "weighted_weekly_price",
                "total_quantity", "total_revenue", "lag_qty_1w"}
    required.update(config.get("feature_include", []))
    missing = sorted(required.difference(frame))
    if missing:
        parser.error(f"Input is missing columns: {missing}")
    frame["week_start_date"] = pd.to_datetime(frame.week_start_date, errors="raise")
    if frame.duplicated(["company_name", "sku", "week_start_date"]).any():
        parser.error("Duplicate SKU-week rows")
    model = joblib.load(args.model)
    features = config["feature_include"]
    prediction = np.asarray(model.predict(frame[features]), dtype=float).reshape(-1)
    if len(prediction) != len(frame) or not np.isfinite(prediction).all():
        parser.error("Model returned invalid predictions")
    output_columns = ["sku", "company_name", "week_start_date", "weighted_weekly_price",
                      "total_quantity", "total_revenue", "lag_qty_1w"]
    if config["target"]["regression"] in frame:
        output_columns.append(config["target"]["regression"])
    result = frame[output_columns].copy()
    result["prediction"] = np.clip(prediction, 0.0, None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    print(f"Wrote {len(result)} SKU forecasts to {args.output}")


if __name__ == "__main__":
    main()
