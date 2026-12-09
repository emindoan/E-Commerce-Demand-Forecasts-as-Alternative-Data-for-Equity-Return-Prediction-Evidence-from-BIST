#!/usr/bin/env python3
"""Run a standard MinT-shrink reconciliation baseline without changing prior runs.

Hierarchy: Total -> five companies.
Company-level base forecasts are the existing Dynamic-P95 hybrid bottom-up totals.
The independently generated total-level base forecast is seasonal naive (lag 52).
MinT shrinkage uses only residuals available before the evaluated period.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from hierarchicalforecast.methods import MinTrace


ROOT = Path(__file__).resolve().parents[1]
PANEL_ROOT = ROOT / (
    "outputs/thesis_analysis/p95_lightgbm_only/20260807T072547998905Z/"
    "adaptive_comparison/20260807T073302208058Z/company_week_datasets/"
    "p95_spike_v2"
)
RAW_PATHS = {
    "train": ROOT / "data/processed/train_df_imputed.parquet",
    "valid": ROOT / "data/processed/valid_df_imputed.parquet",
    "test": ROOT / "data/processed/test_df_imputed.parquet",
}
COMPANY_ALIASES = {
    "Arcelik": "Company A",
    "Gubre Fabrikalari": "Company B",
    "Mavi": "Company C",
    "Sisecam": "Company D",
    "Ulker": "Company E",
}
SPLIT_LABELS = {
    "valid": "2024 model-selection period",
    "test": "2025 frozen-configuration holdout diagnostic",
}


def wmape(actual: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.abs(actual - prediction).sum() / np.abs(actual).sum())


def normalized_bias(actual: np.ndarray, prediction: np.ndarray) -> float:
    return float((prediction - actual).sum() / np.abs(actual).sum())


def load_company_panels() -> pd.DataFrame:
    frames = []
    columns = [
        "company_name",
        "week_start_date",
        "target_next_week_qty",
        "bottom_up_point",
        "adaptive_bottom_up_point",
        "adaptive_correction_factor_8w",
    ]
    for split in ("train", "valid", "test"):
        frame = pd.read_parquet(
            PANEL_ROOT / f"{split}_company_week.parquet", columns=columns
        ).copy()
        frame["split"] = split
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)
    panel["week_start_date"] = pd.to_datetime(panel["week_start_date"])
    return panel.sort_values(["company_name", "week_start_date"]).reset_index(
        drop=True
    )


def load_total_history() -> pd.Series:
    frames = []
    columns = ["week_start_date", "target_next_week_qty"]
    for path in RAW_PATHS.values():
        frames.append(pd.read_parquet(path, columns=columns))
    raw = pd.concat(frames, ignore_index=True)
    raw["week_start_date"] = pd.to_datetime(raw["week_start_date"])
    return raw.groupby("week_start_date", observed=True)[
        "target_next_week_qty"
    ].sum().sort_index()


def hierarchy_arrays(
    panel: pd.DataFrame,
    split_names: tuple[str, ...],
    companies: list[str],
    total_history: pd.Series,
) -> tuple[np.ndarray, np.ndarray, list[pd.Timestamp]]:
    sample = panel.loc[panel["split"].isin(split_names)].copy()
    actual = sample.pivot(
        index="week_start_date", columns="company_name", values="target_next_week_qty"
    ).sort_index()[companies]
    base = sample.pivot(
        index="week_start_date", columns="company_name", values="bottom_up_point"
    ).sort_index()[companies]
    if actual.isna().any().any() or base.isna().any().any():
        raise ValueError("The company hierarchy is incomplete for the requested split")
    dates = list(actual.index)
    lag_dates = [date - pd.Timedelta(weeks=52) for date in dates]
    missing = [date for date in lag_dates if date not in total_history.index]
    if missing:
        raise ValueError(f"Seasonal-naive total history missing for: {missing[:3]}")
    total_snaive = total_history.reindex(lag_dates).to_numpy(dtype=float)
    y = np.vstack(
        [actual.sum(axis=1).to_numpy(dtype=float), actual.to_numpy(dtype=float).T]
    )
    y_hat = np.vstack([total_snaive, base.to_numpy(dtype=float).T])
    return y, y_hat, dates


def adaptive_recompute(
    panel: pd.DataFrame, through_split: str, companies: list[str]
) -> pd.DataFrame:
    allowed = ("train", "valid") if through_split == "valid" else (
        "train",
        "valid",
        "test",
    )
    sample = panel.loc[panel["split"].isin(allowed)].copy()
    output = []
    for company in companies:
        group = sample.loc[sample["company_name"] == company].sort_values(
            "week_start_date"
        )
        prior_errors: list[float] = []
        for row in group.itertuples(index=False):
            if prior_errors:
                factor = float(np.exp(np.median(prior_errors[-8:])))
                factor = float(np.clip(factor, 0.65, 1.45))
            else:
                factor = 1.0
            prediction = max((float(row.bottom_up_point) + 1.0) * factor - 1.0, 0.0)
            output.append(
                {
                    "company_name": company,
                    "week_start_date": row.week_start_date,
                    "split": row.split,
                    "adaptive_recomputed": prediction,
                    "adaptive_factor_recomputed": factor,
                }
            )
            prior_errors.append(
                float(
                    np.log(
                        (float(row.target_next_week_qty) + 1.0)
                        / (float(row.bottom_up_point) + 1.0)
                    )
                )
            )
    result = pd.DataFrame(output)
    return result.loc[result["split"] == through_split].sort_values(
        ["week_start_date", "company_name"]
    )


def benchmark(callable_, repetitions: int = 200) -> tuple[float, float, float]:
    samples = []
    for _ in range(repetitions):
        started = time.perf_counter()
        callable_()
        samples.append(time.perf_counter() - started)
    values = np.asarray(samples, dtype=float)
    return float(np.median(values)), float(np.quantile(values, 0.10)), float(
        np.quantile(values, 0.90)
    )


def paired_week_bootstrap(
    frame: pd.DataFrame, repetitions: int = 5000, block_weeks: int = 4
) -> dict[str, float]:
    dates = sorted(frame["week_start_date"].unique())
    actual = frame.pivot(
        index="week_start_date", columns="company", values="actual"
    ).loc[dates]
    adaptive = frame.pivot(
        index="week_start_date", columns="company", values="adaptive"
    ).loc[dates]
    mint = frame.pivot(index="week_start_date", columns="company", values="mint").loc[
        dates
    ]
    y = actual.to_numpy(dtype=float)
    a = adaptive.to_numpy(dtype=float)
    m = mint.to_numpy(dtype=float)
    point = wmape(y, a) - wmape(y, m)
    rng = np.random.default_rng(20260810)
    t = len(dates)
    blocks = int(np.ceil(t / block_weeks))
    deltas = np.empty(repetitions, dtype=float)
    offsets = np.arange(block_weeks)
    for rep in range(repetitions):
        starts = rng.integers(0, t, size=blocks)
        indices = ((starts[:, None] + offsets[None, :]) % t).ravel()[:t]
        deltas[rep] = wmape(y[indices], a[indices]) - wmape(y[indices], m[indices])
    return {
        "delta_adaptive_minus_mint": point,
        "ci_lower": float(np.quantile(deltas, 0.025)),
        "ci_upper": float(np.quantile(deltas, 0.975)),
        "probability_mint_better": float(np.mean(deltas > 0.0)),
        "bootstrap_repetitions": repetitions,
        "block_weeks": block_weeks,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--benchmark-repetitions", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    panel = load_company_panels()
    total_history = load_total_history()
    companies = sorted(panel["company_name"].unique())
    if set(companies) != set(COMPANY_ALIASES):
        raise ValueError("Unexpected company set")
    s_matrix = np.vstack([np.ones(len(companies)), np.eye(len(companies))])

    split_arrays = {
        split: hierarchy_arrays(panel, (split,), companies, total_history)
        for split in ("train", "valid", "test")
    }
    metric_rows = []
    prediction_frames = []
    runtime_rows = []
    bootstrap_rows = []

    # Trigger Numba/JIT before collecting warm-run timings.
    y_train, yhat_train, _ = split_arrays["train"]
    warmup = MinTrace(method="mint_shrink", nonnegative=False)
    warmup.fit_predict(
        S=s_matrix,
        y_hat=yhat_train[:, -2:],
        y_insample=y_train[:, :-2],
        y_hat_insample=yhat_train[:, :-2],
    )

    for split in ("valid", "test"):
        y_eval, yhat_eval, dates = split_arrays[split]
        if split == "valid":
            y_insample, yhat_insample, _ = split_arrays["train"]
        else:
            y_valid, yhat_valid, _ = split_arrays["valid"]
            y_insample = np.concatenate([y_train, y_valid], axis=1)
            yhat_insample = np.concatenate([yhat_train, yhat_valid], axis=1)

        def mint_call() -> np.ndarray:
            reconciler = MinTrace(method="mint_shrink", nonnegative=False)
            return reconciler.fit_predict(
                S=s_matrix,
                y_hat=yhat_eval,
                y_insample=y_insample,
                y_hat_insample=yhat_insample,
            )["mean"]

        started = time.perf_counter()
        reconciled = mint_call()
        observed_seconds = time.perf_counter() - started
        mint_median, mint_p10, mint_p90 = benchmark(
            mint_call, repetitions=args.benchmark_repetitions
        )

        adaptive_input = panel.loc[
            panel["split"].isin(("train", "valid") if split == "valid" else ("train", "valid", "test"))
        ]

        def adaptive_call() -> pd.DataFrame:
            return adaptive_recompute(adaptive_input, split, companies)

        adaptive_result = adaptive_call()
        adaptive_median, adaptive_p10, adaptive_p90 = benchmark(
            adaptive_call, repetitions=args.benchmark_repetitions
        )
        runtime_rows.extend(
            [
                {
                    "period": SPLIT_LABELS[split],
                    "method": "Adaptive 8-week bias correction",
                    "observed_seconds": adaptive_median,
                    "median_seconds": adaptive_median,
                    "p10_seconds": adaptive_p10,
                    "p90_seconds": adaptive_p90,
                    "benchmark_repetitions": args.benchmark_repetitions,
                    "scope": "post-processing only; file I/O and Stage-1 excluded",
                },
                {
                    "period": SPLIT_LABELS[split],
                    "method": "MinT-shrink reconciliation",
                    "observed_seconds": observed_seconds,
                    "median_seconds": mint_median,
                    "p10_seconds": mint_p10,
                    "p90_seconds": mint_p90,
                    "benchmark_repetitions": args.benchmark_repetitions,
                    "scope": "covariance fit plus reconciliation; file I/O and base forecasts excluded",
                },
            ]
        )

        eval_panel = panel.loc[panel["split"] == split].sort_values(
            ["week_start_date", "company_name"]
        )
        adaptive_result = adaptive_result.merge(
            eval_panel[
                [
                    "company_name",
                    "week_start_date",
                    "target_next_week_qty",
                    "bottom_up_point",
                    "adaptive_bottom_up_point",
                    "adaptive_correction_factor_8w",
                ]
            ],
            on=["company_name", "week_start_date"],
            how="left",
            validate="one_to_one",
        )
        max_adaptive_diff = float(
            np.abs(
                adaptive_result["adaptive_recomputed"]
                - adaptive_result["adaptive_bottom_up_point"]
            ).max()
        )
        if max_adaptive_diff > 1e-8:
            raise AssertionError(f"Adaptive reconstruction differs by {max_adaptive_diff}")

        rows = []
        for date_index, date in enumerate(dates):
            for company_index, company in enumerate(companies):
                source = eval_panel.loc[
                    (eval_panel["week_start_date"] == date)
                    & (eval_panel["company_name"] == company)
                ].iloc[0]
                rows.append(
                    {
                        "period": SPLIT_LABELS[split],
                        "week_start_date": date,
                        "company": COMPANY_ALIASES[company],
                        "actual": float(source.target_next_week_qty),
                        "bottom_up": float(source.bottom_up_point),
                        "adaptive": float(source.adaptive_bottom_up_point),
                        "mint": float(reconciled[company_index + 1, date_index]),
                        "total_seasonal_naive_base": float(yhat_eval[0, date_index]),
                        "mint_reconciled_total": float(reconciled[0, date_index]),
                    }
                )
        predictions = pd.DataFrame(rows)
        prediction_frames.append(predictions)

        y_company = predictions["actual"].to_numpy(dtype=float)
        methods = {
            "Bottom-up hybrid": predictions["bottom_up"].to_numpy(dtype=float),
            "Adaptive 8-week bias correction": predictions["adaptive"].to_numpy(dtype=float),
            "MinT-shrink reconciliation": predictions["mint"].to_numpy(dtype=float),
        }
        actual_total = predictions.groupby("week_start_date", observed=True)[
            "actual"
        ].sum().to_numpy(dtype=float)
        total_methods = {
            "Bottom-up hybrid": predictions.groupby("week_start_date", observed=True)[
                "bottom_up"
            ].sum().to_numpy(dtype=float),
            "Adaptive 8-week bias correction": predictions.groupby(
                "week_start_date", observed=True
            )["adaptive"].sum().to_numpy(dtype=float),
            "MinT-shrink reconciliation": predictions.groupby(
                "week_start_date", observed=True
            )["mint_reconciled_total"].first().to_numpy(dtype=float),
        }
        runtime_map = {
            row["method"]: row["median_seconds"]
            for row in runtime_rows
            if row["period"] == SPLIT_LABELS[split]
        }
        for method, forecast in methods.items():
            metric_rows.append(
                {
                    "period": SPLIT_LABELS[split],
                    "method": method,
                    "company_wmape": wmape(y_company, forecast),
                    "company_normalized_bias": normalized_bias(y_company, forecast),
                    "total_wmape": wmape(actual_total, total_methods[method]),
                    "postprocess_median_seconds": runtime_map.get(method, 0.0),
                    "negative_company_forecasts": int(np.sum(forecast < 0.0)),
                }
            )
        coherence_error = float(
            np.max(np.abs(reconciled[0] - reconciled[1:].sum(axis=0)))
        )
        if coherence_error > 1e-6:
            raise AssertionError(f"MinT output is not coherent: {coherence_error}")
        bootstrap_rows.append(
            {"period": SPLIT_LABELS[split], **paired_week_bootstrap(predictions)}
        )

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    runtimes = pd.DataFrame(runtime_rows)
    bootstrap = pd.DataFrame(bootstrap_rows)
    metrics.to_csv(output / "mint_adaptive_metrics.csv", index=False)
    predictions.to_csv(output / "mint_adaptive_company_week_predictions.csv", index=False)
    runtimes.to_csv(output / "mint_adaptive_runtime.csv", index=False)
    bootstrap.to_csv(output / "mint_adaptive_paired_bootstrap.csv", index=False)
    manifest = {
        "library": "hierarchicalforecast",
        "library_version": __import__("hierarchicalforecast").__version__,
        "python": platform.python_version(),
        "hierarchy": "Total -> five companies",
        "company_base_forecast": "Dynamic-P95 hybrid Stage-1 bottom-up company total",
        "total_base_forecast": "seasonal naive lag 52 weeks",
        "reconciler": "MinTrace(method='mint_shrink', nonnegative=False)",
        "covariance_information_boundary": {
            "2024": "2023 OOF residuals only",
            "2025": "2023 OOF plus 2024 model-selection residuals; no 2025 outcomes",
        },
        "test_interpretation": "post-hoc comparator; not a pristine one-shot test of MinT",
        "runtime_scope": "post-processing only; excludes data loading and Stage-1/base-forecast generation",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    summary = {
        "metrics": metrics.to_dict(orient="records"),
        "runtime": runtimes.to_dict(orient="records"),
        "bootstrap": bootstrap.to_dict(orient="records"),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(metrics.to_string(index=False))
    print(runtimes.to_string(index=False))
    print(bootstrap.to_string(index=False))
    print(output)


if __name__ == "__main__":
    main()
