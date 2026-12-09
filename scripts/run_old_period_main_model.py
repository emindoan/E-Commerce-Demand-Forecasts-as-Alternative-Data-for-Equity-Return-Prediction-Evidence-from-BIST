"""Second-period run of the locked Dynamic-P95 hybrid and return models.

The 2013--2017 file is a separate period from the sealed study, which ends in
August 2026. The hybrid is the model in ``configs/models/spike_uplift_hurdle.yaml``.
Each later block is forecast from weeks that have already closed. The opening
history is the training prefix required by that contract. It is not a 2017-only
holdout. The 2026-trained artifact is not applied backward.
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import importlib.util
import json
import sys
from pathlib import Path

import lightgbm  # noqa: F401  Imported before torch so the two OpenMP runtimes can coexist.

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def _load_period_module():
    spec = importlib.util.spec_from_file_location(
        "old_period_robustness",
        ROOT / "scripts/run_old_period_robustness.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_period = _load_period_module()
CONFIG = _period.CONFIG
TARGET = _period.TARGET
add_features = _period.add_features
aggregate_company = _period.aggregate_company
bh_adjust = _period.bh_adjust
forward_returns = _period.forward_returns
portfolio_results = _period.portfolio_results
thesis_signal_panel = _period.thesis_signal_panel
wmape = _period.wmape
from src.equity_signal.robustness import walk_forward_pooled_bayesian  # noqa: E402
from src.equity_signal.statistics import (  # noqa: E402
    newey_west_mean_test,
    weekly_information_coefficients,
)
from src.equity_signal.stock_models import walk_forward_stock_models  # noqa: E402

import torch

torch.backends.mkldnn.enabled = False

from src.models.spike_uplift_hurdle_model import SpikeUpliftHurdleModel  # noqa: E402

OUTPUT = ROOT / "outputs/old_period_robustness/main_model_period"
RAW = ROOT / "data/raw/price_elast_raw_data_ed_olddate_with_all_features.parquet"


def complete_feature_contract(raw: pd.DataFrame) -> pd.DataFrame:
    frame = add_features(raw)
    frame["sku"] = frame["sku"].astype(str)
    for column in ("company_name", "brand", "buycat_name", "mainCategoryId", "h3_desc"):
        frame[column] = frame[column].astype("string").fillna("__MISSING__")
    price = pd.to_numeric(frame["weighted_weekly_price"], errors="coerce")
    frame["category_price_rank"] = frame.groupby(
        ["week_start_date", "buycat_name"], observed=True
    )["weighted_weekly_price"].rank(method="average", pct=True)
    frame["brand_price_rank"] = frame.groupby(
        ["week_start_date", "brand"], observed=True
    )["weighted_weekly_price"].rank(method="average", pct=True)
    category = (
        frame.groupby(["buycat_name", "week_start_date"], observed=True, as_index=False)[
            "category_week_qty"
        ]
        .first()
        .sort_values(["buycat_name", "week_start_date"])
    )
    category["category_growth_1w"] = category.groupby("buycat_name", observed=True)[
        "category_week_qty"
    ].pct_change()
    category["category_growth_4w"] = category.groupby("buycat_name", observed=True)[
        "category_week_qty"
    ].pct_change(4)
    brand = (
        frame.groupby(["brand", "week_start_date"], observed=True, as_index=False)[
            "brand_week_qty"
        ]
        .first()
        .sort_values(["brand", "week_start_date"])
    )
    brand["brand_growth_1w"] = brand.groupby("brand", observed=True)[
        "brand_week_qty"
    ].pct_change()
    frame = frame.merge(
        category[["buycat_name", "week_start_date", "category_growth_1w", "category_growth_4w"]],
        on=["buycat_name", "week_start_date"],
        how="left",
        validate="many_to_one",
    )
    frame = frame.merge(
        brand[["brand", "week_start_date", "brand_growth_1w"]],
        on=["brand", "week_start_date"],
        how="left",
        validate="many_to_one",
    )
    for source, destination in (
        ("category_growth_1w", "fe_category_growth_1w_asinh"),
        ("category_growth_4w", "fe_category_growth_4w_asinh"),
        ("brand_growth_1w", "fe_brand_growth_1w_asinh"),
    ):
        frame[destination] = np.arcsinh(
            pd.to_numeric(frame[source], errors="coerce").replace([np.inf, -np.inf], np.nan)
        )
    for column in ("category_growth_1w", "category_growth_4w", "brand_growth_1w"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    ordered = frame.sort_values(["sku", "week_start_date"])
    frame["rolling_price_std_8w"] = (
        pd.to_numeric(ordered["weighted_weekly_price"], errors="coerce")
        .groupby(ordered["sku"], observed=True)
        .transform(lambda values: values.rolling(8, min_periods=3).std())
        .reindex(frame.index)
    )
    price_lags = [column for column in frame.columns if column.startswith("price_lag_")]
    frame["fe_price_history_count"] = frame[price_lags].notna().sum(axis=1)
    frame["fe_avg_discount_rate_missing"] = frame["avg_discount_rate"].isna().astype("int8")
    frame["fe_current_price_missing"] = price.isna().astype("int8")
    if "has_29_ekim" not in frame.columns:
        october = pd.to_datetime(
            {
                "year": frame["week_start_date"].dt.year,
                "month": 10,
                "day": 29,
            }
        )
        frame["has_29_ekim"] = (
            (frame["week_start_date"] <= october)
            & (october < frame["week_start_date"] + pd.Timedelta(days=7))
        ).astype("int8")
    return frame.sort_values(["week_start_date", "company_name", "sku"]).reset_index(drop=True)


def locked_model_config() -> dict:
    config = yaml.safe_load(
        (ROOT / "configs/models/spike_uplift_hurdle.yaml").read_text(encoding="utf-8")
    )
    # The equity signal uses the point forecast. Scenario draws do not enter it.
    config["probabilistic_forecast"] = False
    config["occurrence_classifier"]["params"]["verbose"] = 0
    config["occurrence_classifier"]["params"]["device_name"] = "cpu"
    config["spike_regressors"]["fttransformer"]["device"] = "cpu"
    config["spike_regressors"]["fttransformer"].pop("progressbar", None)
    config["normal_regressors"]["bhm"]["progressbar"] = False
    return config


def _allow_pytensor_on_this_macos() -> None:
    """PyTensor adds -ld64 on macOS 15+, and this linker flag is absent here."""

    import pytensor.link.c.cmodule as cmodule

    original = cmodule.GCC_compiler.compile_args

    def compile_args(march_flags: bool = True):
        return [flag for flag in original(march_flags=march_flags) if flag != "-ld64"]

    cmodule.GCC_compiler.compile_args = staticmethod(compile_args)


def forecast_period(frame: pd.DataFrame) -> pd.DataFrame:
    _allow_pytensor_on_this_macos()
    weeks = list(pd.Series(frame["week_start_date"].unique()).sort_values())
    pieces = []
    config = locked_model_config()
    for start in range(66, len(weeks), 26):
        history_end = weeks[start] - pd.Timedelta(days=7)
        history = frame.loc[frame["week_start_date"].lt(history_end)].copy()
        history_weeks = list(pd.Series(history["week_start_date"].unique()).sort_values())
        validation_weeks = set(history_weeks[-13:])
        train = history.loc[~history["week_start_date"].isin(validation_weeks)].reset_index(drop=True)
        valid = history.loc[history["week_start_date"].isin(validation_weeks)].reset_index(drop=True)
        predict = frame.loc[frame["week_start_date"].isin(weeks[start : start + 26])].reset_index(drop=True)
        print(
            f"fit {weeks[start].date()} train_rows={len(train)} "
            f"valid_rows={len(valid)} predict_rows={len(predict)}",
            flush=True,
        )
        model = SpikeUpliftHurdleModel(config)
        model.fit(train, train[TARGET].to_numpy(float), valid, valid[TARGET].to_numpy(float))
        predicted = np.clip(np.asarray(model.predict(predict), dtype=float), 0, None)
        output = predict[["sku", "company_name", "week_start_date", TARGET, "weighted_weekly_price", "total_revenue"]].copy()
        output["prediction__dynamic_p95"] = predicted
        output["prediction__naive_lag_1"] = predict["total_quantity"].to_numpy(float)
        pieces.append(output)
        print(f"done {weeks[start].date()} wmape={wmape(output[TARGET].to_numpy(float), predicted):.4f}", flush=True)
    return pd.concat(pieces, ignore_index=True)


def information_coefficients(signals: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries, weekly = [], []
    for column in (
        "forecast_surprise_raw",
        "forecast_surprise_z",
        "predicted_demand_growth",
    ):
        ic = weekly_information_coefficients(
            signals.dropna(subset=[column, "idiosyncratic_return"]),
            column,
            "idiosyncratic_return",
            min_companies=int(config["returns"]["min_companies_for_ic"]),
        )
        test = newey_west_mean_test(ic["spearman_ic"], lags=config["returns"]["hac_lags"])
        p_value = float(2 * norm.sf(abs(test["t_stat"]))) if np.isfinite(test["t_stat"]) else np.nan
        summaries.append(
            {
                "signal": column,
                "mean_rank_ic": test["mean"],
                "hac_se": test["standard_error"],
                "t_stat": test["t_stat"],
                "ci_95_low": test["mean"] - 1.96 * test["standard_error"],
                "ci_95_high": test["mean"] + 1.96 * test["standard_error"],
                "p_value": p_value,
                "weeks": test["n"],
            }
        )
        weekly.append(ic.assign(signal=column))
    summary = pd.DataFrame(summaries)
    summary["bh_adjusted_p"] = bh_adjust(summary["p_value"].fillna(1.0))
    return summary, pd.concat(weekly, ignore_index=True)


def loss_summary(predictions: pd.DataFrame, model_name: str) -> dict:
    group = predictions.loc[predictions["model"].eq(model_name)].copy()
    zero = predictions.loc[predictions["model"].eq("zero_return"), ["company_name", "week_start_date", "actual_return"]]
    matched = group.merge(zero, on=["company_name", "week_start_date"], suffixes=("", "_zero"))
    error = matched["actual_return"] - matched["prediction"]
    zero_error = matched["actual_return"] - 0.0
    matched["loss_difference"] = error.abs() - zero_error.abs()
    weekly = matched.groupby("week_start_date", observed=True)["loss_difference"].mean()
    test = newey_west_mean_test(weekly, lags=4)
    denominator = float(np.sum(zero_error.to_numpy() ** 2))
    return {
        "model": model_name,
        "observations": int(len(matched)),
        "weeks": int(matched["week_start_date"].nunique()),
        "mae": float(error.abs().mean()),
        "zero_mae": float(zero_error.abs().mean()),
        "out_of_sample_r2_vs_zero": 1.0 - float(np.sum(error.to_numpy() ** 2)) / denominator,
        "directional_accuracy": float(np.mean(np.sign(matched["prediction"]) == np.sign(matched["actual_return"]))),
        "loss_difference_mean": test["mean"],
        "loss_t_stat": test["t_stat"],
        "loss_one_sided_p": float(norm.cdf(test["t_stat"])) if np.isfinite(test["t_stat"]) else np.nan,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    featured = complete_feature_contract(pd.read_parquet(RAW))
    predictions = forecast_period(featured)
    predictions.to_parquet(OUTPUT / "01_sku_predictions.parquet", index=False)
    company = aggregate_company(predictions)
    prices = pd.read_parquet(ROOT / config["prices"])
    market = pd.read_parquet(ROOT / config["market_prices"])
    aligned = forward_returns(company, prices, market, config)
    signals = thesis_signal_panel(aligned)
    signals["signal_generated_at"] = pd.to_datetime(signals["signal_generated_at"], utc=True)
    signals["_evaluation_row"] = True
    signals.to_parquet(OUTPUT / "02_signal_panel.parquet", index=False)
    ic_summary, weekly = information_coefficients(signals, config)
    renamed = signals.rename(
        columns={
            "forecast_surprise_raw": "signal__raw",
            "forecast_surprise_z": "signal__z",
            "predicted_demand_growth": "signal__growth",
        }
    )
    renamed = renamed.drop(
        columns=[
            column
            for column in renamed
            if column.startswith("signal__")
            and column not in {"signal__raw", "signal__z", "signal__growth"}
        ]
    )
    portfolio_summary, portfolio_weekly = portfolio_results(renamed, config)
    separate, _status = walk_forward_stock_models(
        signals,
        models=["arx", "bayesian_ridge", "elastic_net"],
        model_params={"arx": {"alpha": 1.0}, "elastic_net": {"alpha": 0.01, "l1_ratio": 0.2}},
        target_column="idiosyncratic_return",
        demand_features=["forecast_surprise_z", "forecast_surprise_raw", "predicted_demand_growth"],
        min_train_observations=52,
        retrain_every=1,
        fail_fast=False,
    )
    pooled = walk_forward_pooled_bayesian(
        signals,
        target_column="idiosyncratic_return",
        demand_features=["forecast_surprise_z", "forecast_surprise_raw", "predicted_demand_growth"],
        min_train_observations=104,
    )
    stock = pd.concat([separate, pooled], ignore_index=True)
    stock.to_parquet(OUTPUT / "03_stock_model_predictions.parquet", index=False)
    stock_metrics = [
        loss_summary(stock, model)
        for model in (
            "bayesian_ridge",
            "arx",
            "elastic_net",
            "pooled_bayes_full",
            "pooled_bayes_demand_only",
            "pooled_bayes_momentum_1w",
        )
        if model in set(stock["model"])
    ]
    actual = predictions[TARGET].to_numpy(float)
    result = {
        "evidence_status": "separate_historical_period_locked_dynamic_p95_hybrid",
        "model_config": "configs/models/spike_uplift_hurdle.yaml",
        "prediction_start": str(predictions["week_start_date"].min().date()),
        "prediction_end": str(predictions["week_start_date"].max().date()),
        "sku_rows": int(len(predictions)),
        "company_weeks": int(len(signals)),
        "sku_wmape_dynamic_p95": wmape(actual, predictions["prediction__dynamic_p95"].to_numpy(float)),
        "sku_wmape_naive": wmape(actual, predictions["prediction__naive_lag_1"].to_numpy(float)),
        "company_wmape_dynamic_p95": wmape(
            company["actual_revenue_proxy"].to_numpy(float),
            company["forecast_revenue__dynamic_p95"].to_numpy(float),
        ),
        "signal_ic": json.loads(ic_summary.to_json(orient="records")),
        "portfolio": json.loads(portfolio_summary.to_json(orient="records")),
        "stock_models": stock_metrics,
        "note": (
            "Opening weeks train the hybrid. Every later week in 2013--2017 is scored. "
            "The sealed 2026 model is not reused."
        ),
    }
    ic_summary.to_csv(OUTPUT / "04_signal_ic.csv", index=False)
    weekly.to_csv(OUTPUT / "05_weekly_ic.csv", index=False)
    portfolio_summary.to_csv(OUTPUT / "06_portfolio.csv", index=False)
    portfolio_weekly.to_csv(OUTPUT / "07_portfolio_weekly.csv", index=False)
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
