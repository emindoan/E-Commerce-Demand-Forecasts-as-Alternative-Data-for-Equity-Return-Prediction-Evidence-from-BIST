#!/usr/bin/env python3
"""Add paired uncertainty and demand-regime diagnostics to a TabFM/MinT run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_tabfm_mint_hurdle_spike import (
    ROOT,
    TARGET,
    fit_spike_thresholds,
    normalized_bias,
    spike_labels,
    wmape,
)


def paired_week_block_bootstrap(
    frame: pd.DataFrame,
    challenger: str,
    reference: str,
    *,
    repetitions: int = 5000,
    block_weeks: int = 4,
    seed: int = 20260904,
) -> dict[str, float | int | str]:
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(frame["week_start_date"]).unique()))
    companies = sorted(frame["company_name"].unique())
    actual = frame.pivot(index="week_start_date", columns="company_name", values="actual").loc[
        dates, companies
    ].to_numpy(float)
    challenger_values = frame.pivot(
        index="week_start_date", columns="company_name", values=challenger
    ).loc[dates, companies].to_numpy(float)
    reference_values = frame.pivot(
        index="week_start_date", columns="company_name", values=reference
    ).loc[dates, companies].to_numpy(float)
    delta = wmape(actual, challenger_values) - wmape(actual, reference_values)
    rng = np.random.default_rng(seed)
    n_weeks = len(dates)
    n_blocks = int(np.ceil(n_weeks / block_weeks))
    offsets = np.arange(block_weeks)
    draws = np.empty(repetitions, dtype=float)
    for repetition in range(repetitions):
        starts = rng.integers(0, n_weeks, size=n_blocks)
        indices = ((starts[:, None] + offsets[None, :]) % n_weeks).ravel()[:n_weeks]
        draws[repetition] = wmape(
            actual[indices], challenger_values[indices]
        ) - wmape(actual[indices], reference_values[indices])
    return {
        "challenger": challenger,
        "reference": reference,
        "delta_wmape": delta,
        "ci_lower": float(np.quantile(draws, 0.025)),
        "ci_upper": float(np.quantile(draws, 0.975)),
        "probability_challenger_better": float(np.mean(draws < 0.0)),
        "repetitions": repetitions,
        "block_weeks": block_weeks,
    }


def regime_metrics(
    actual: np.ndarray,
    actual_spike: np.ndarray,
    predictions: pd.DataFrame,
    methods: list[str],
) -> pd.DataFrame:
    actual = np.asarray(actual, dtype=float)
    masks = {
        "zero": actual == 0,
        "normal_positive": (actual > 0) & ~actual_spike,
        "spike_positive": actual_spike,
    }
    rows = []
    for regime, mask in masks.items():
        for method in methods:
            prediction = predictions[method].to_numpy(float)[mask]
            observed = actual[mask]
            rows.append(
                {
                    "regime": regime,
                    "method": method,
                    "rows": int(mask.sum()),
                    "actual_quantity_share": float(observed.sum() / actual.sum()),
                    "wmape": wmape(observed, prediction),
                    "mae": float(np.mean(np.abs(observed - prediction))),
                    "normalized_bias": normalized_bias(observed, prediction),
                    "predicted_positive_rate": float(np.mean(prediction > 0)),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=5000)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    config = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))

    valid_company = pd.read_parquet(run_dir / "valid_company_week_predictions.parquet")
    test_company = pd.read_parquet(run_dir / "test_company_week_predictions.parquet")
    mint = pd.read_parquet(run_dir / "test_tabfm_mint_company_week_predictions.parquet")
    test_company = test_company.merge(
        mint[["company_name", "week_start_date", "tabfm_mint_shrink"]],
        on=["company_name", "week_start_date"],
        how="left",
        validate="one_to_one",
    )
    bootstrap_rows = [
        {"period": "2024 model-selection", **paired_week_block_bootstrap(
            valid_company,
            "tabfm_hurdle_spike",
            "dynamic_p95_hybrid",
            repetitions=args.repetitions,
        )},
        {"period": "2025 holdout diagnostic", **paired_week_block_bootstrap(
            test_company,
            "tabfm_hurdle_spike",
            "dynamic_p95_hybrid",
            repetitions=args.repetitions,
        )},
        {"period": "2025 holdout diagnostic", **paired_week_block_bootstrap(
            test_company,
            "tabfm_mint_shrink",
            "dynamic_p95_hybrid",
            repetitions=args.repetitions,
        )},
        {"period": "2025 holdout diagnostic", **paired_week_block_bootstrap(
            test_company,
            "tabfm_mint_shrink",
            "tabfm_hurdle_spike",
            repetitions=args.repetitions,
        )},
    ]
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.to_csv(run_dir / "paired_week_block_bootstrap.csv", index=False)

    history_columns = ["company_name", "buycat_name", "week_start_date", TARGET]
    history = pd.concat(
        [
            pd.read_parquet(ROOT / config["paths"][split], columns=history_columns)
            for split in ("train", "valid")
        ],
        ignore_index=True,
    )
    test_raw = pd.read_parquet(
        ROOT / config["paths"]["test"], columns=["sku", *history_columns]
    )
    hurdle = config["hurdle"]
    threshold_model = fit_spike_thresholds(
        history,
        history[TARGET].to_numpy(float),
        quantile=float(hurdle["spike_quantile"]),
        minimum_quantity=float(hurdle["minimum_spike_quantity"]),
        min_group_rows=int(hurdle["min_group_positive_rows"]),
        group_levels=[list(level) for level in hurdle["spike_group_levels"]],
    )
    test_predictions = pd.read_parquet(run_dir / "test_all_sku_predictions.parquet")
    regime_source = test_predictions.merge(
        test_raw[["sku", "company_name", "week_start_date", "buycat_name", TARGET]],
        on=["sku", "company_name", "week_start_date"],
        how="left",
        validate="one_to_one",
    )
    if not np.allclose(regime_source["actual"], regime_source[TARGET]):
        raise AssertionError("Saved predictions and raw test targets are misaligned")
    actual_spike = spike_labels(
        regime_source,
        regime_source["actual"].to_numpy(float),
        threshold_model,
    )
    regime = regime_metrics(
        regime_source["actual"].to_numpy(float),
        actual_spike,
        regime_source,
        ["dynamic_p95_hybrid", "tabfm_hurdle_spike"],
    )
    regime.to_csv(run_dir / "test_regime_metrics.csv", index=False)

    metrics = pd.read_csv(run_dir / "model_comparison_metrics.csv")
    test_metrics = metrics.loc[
        metrics["period"].str.startswith("2025")
        & metrics["method"].isin(
            ["dynamic_p95_hybrid", "tabfm_hurdle_spike", "tabfm_mint_shrink"]
        )
    ]
    lookup = test_metrics.set_index(["level", "method"])["wmape"]
    decision = {
        "decision": "not_better_than_dynamic_p95_hybrid",
        "holdout_company_wmape": {
            "dynamic_p95_hybrid": float(lookup["company-week", "dynamic_p95_hybrid"]),
            "tabfm_hurdle_spike": float(lookup["company-week", "tabfm_hurdle_spike"]),
            "tabfm_mint_shrink": float(lookup["company-week", "tabfm_mint_shrink"]),
        },
        "holdout_total_wmape": {
            "dynamic_p95_hybrid": float(lookup["total-week", "dynamic_p95_hybrid"]),
            "tabfm_hurdle_spike": float(lookup["total-week", "tabfm_hurdle_spike"]),
            "tabfm_mint_shrink": float(lookup["total-week", "tabfm_mint_shrink"]),
        },
        "bootstrap": bootstrap_rows,
        "interpretation": "MinT improves raw TabFM aggregation but does not close the gap to the existing Dynamic-P95 hybrid on 2025.",
    }
    (run_dir / "decision_summary.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(bootstrap.to_string(index=False))
    print(regime.to_string(index=False))
    print(json.dumps(decision, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
