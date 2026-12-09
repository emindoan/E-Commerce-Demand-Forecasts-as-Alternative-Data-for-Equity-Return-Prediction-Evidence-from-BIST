"""Run matched demand-to-return model comparisons on a supplied issuer panel."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.replication.inference import benjamini_hochberg, paired_comparison
from src.replication.stock_models import evaluate_stock_panel


def _read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True, help="Issuer-week returns, prices, and macro inputs")
    parser.add_argument("--signals", type=Path, help="Company signals from build_company_signals.py")
    parser.add_argument("--target", default="is_adjusted_close_return")
    parser.add_argument("--targets", nargs="+", help="Return targets to fit in one run")
    parser.add_argument("--train-year", type=int, default=2025)
    parser.add_argument("--test-year", type=int, default=2026)
    parser.add_argument("--consensus-max-age-days", type=int, default=28)
    parser.add_argument("--consensus-ages", nargs="+", type=int,
                        help="Run separate dated-consensus panels for each age limit")
    parser.add_argument("--output", type=Path, help="New run directory")
    args = parser.parse_args()
    panel = _read(args.panel)
    panel["week_start_date"] = pd.to_datetime(panel["week_start_date"], errors="raise")
    if args.signals:
        signals = _read(args.signals)
        signals["week_start_date"] = pd.to_datetime(signals["week_start_date"], errors="raise")
        columns = ["company_name", "week_start_date", "p95_adaptive_signal",
                   "log_current_platform_qty", "platform_qty_growth4_asinh"]
        optional = ["p95_raw_signal", "lag1_adaptive_signal", "fourweek_adaptive_signal",
                    "log_current_platform_revenue", "log_lag1_platform_revenue"]
        columns += [name for name in optional if name in signals]
        panel = panel.drop(columns=[name for name in columns[2:] if name in panel])
        panel = panel.merge(
            signals[columns], on=columns[:2], how="left", validate="one_to_one", indicator=True
        )
        if not panel._merge.eq("both").all():
            parser.error("Company signals are missing for one or more stock-panel issuer-weeks")
        panel = panel.drop(columns="_merge")
    metric_frames, prediction_frames, pairs = [], [], []
    targets = args.targets or [args.target]
    ages = args.consensus_ages or [args.consensus_max_age_days]
    for age in ages:
        for target in targets:
            metrics, predictions = evaluate_stock_panel(
                panel, target=target, train_year=args.train_year,
                test_year=args.test_year, consensus_max_age_days=age,
            )
            # The full population is independent of the consensus age limit.
            if age != ages[0]:
                metrics = metrics.loc[metrics.population.ne("full")]
                predictions = predictions.loc[predictions.population.ne("full")]
            metrics = metrics.assign(consensus_max_age_days=age)
            predictions = predictions.assign(consensus_max_age_days=age)
            metric_frames.append(metrics)
            prediction_frames.append(predictions)
            for population, baseline, challenger in (
                ("full", "M2", "M3"),
                ("consensus", "C2", "C3"),
            ):
                if predictions.population.eq(population).any():
                    pairs.append({
                        **paired_comparison(
                            predictions, population=population,
                            baseline_block=baseline, challenger_block=challenger,
                        ),
                        "target": target,
                        "consensus_max_age_days": age,
                    })
    metrics = pd.concat(metric_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    contrasts = pd.DataFrame(pairs)
    contrasts["bh_q"] = float("nan")
    family = (
        contrasts.population.eq("consensus")
        & contrasts.target.isin(["is_adjusted_close_return", "rolling_beta_excess_close_return"])
        & contrasts.consensus_max_age_days.isin([14, 28])
    )
    if family.sum() == 4 and contrasts.loc[family, ["target", "consensus_max_age_days"]].drop_duplicates().shape[0] == 4:
        contrasts.loc[family, "bh_q"] = benjamini_hochberg(
            contrasts.loc[family, "hac_two_sided_p"].to_numpy(float)
        )
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or Path("experiments/new_runs") / f"{run_id}_stock_replication"
    output.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    contrasts.to_csv(output / "paired_contrasts.csv", index=False)
    print(f"Wrote {len(metrics)} comparisons to {output}")


if __name__ == "__main__":
    main()
