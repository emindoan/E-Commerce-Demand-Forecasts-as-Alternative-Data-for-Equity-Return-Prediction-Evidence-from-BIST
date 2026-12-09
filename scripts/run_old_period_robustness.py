"""Different-period (2013--2017) demand-to-equity robustness study.

The 2017 test period is fixed in ``configs/old_period_robustness.yaml``. Models
are trained only on earlier rows. The script reports all declared candidates;
it does not select a signal by its realized stock-return sign.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from src.equity_signal.portfolio import backtest_long_short, construct_rank_weights
from src.equity_signal.signals import construct_demand_signals
from src.equity_signal.statistics import (
    newey_west_mean_test,
    weekly_information_coefficients,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/old_period_robustness.yaml"
TARGET = "target_next_week_qty"
KEYS = ["sku", "company_name", "week_start_date"]
COMPANY_TICKER = {
    "Arcelik": "ARCLK",
    "Gubre Fabrikalari": "GUBRF",
    "Mavi": "MAVI",
    "Sisecam": "SISE",
    "Ulker": "ULKER",
}
CATEGORICAL = ["company_name", "brand", "buycat_name", "mainCategoryId", "h3_desc"]
BASE_NUMERIC = [
    "total_quantity",
    "total_revenue",
    "weighted_weekly_price",
    "relative_price_category",
    "stockout_ratio",
    "weekly_stock_flag",
    "weekly_onsale_flag",
    "total_weekly_discount",
    "max_discount_rate",
    "avg_discount_rate",
    "week_of_year",
    "week_sin",
    "week_cos",
    "sku_age_weeks",
    "min_distance_to_payday",
    "platform_week_qty",
    "brand_week_qty",
    "category_week_qty",
    "lag_qty_1w",
    "lag_qty_2w",
    "lag_qty_4w",
    "lag_qty_8w",
    "lag_qty_12w",
    "lag_qty_24w",
    "lag_qty_28w",
    "lag_qty_36w",
    "lag_qty_42w",
    "lag_qty_52w",
    "price_lag_1w",
    "price_lag_4w",
    "price_lag_12w",
    "price_lag_52w",
    "rolling_avg_qty_4w",
    "rolling_avg_qty_8w",
    "rolling_avg_qty_12w",
    "rolling_price_4w",
    "rolling_price_12w",
    "price_change_1w",
    "price_change_4w",
    "price_vs_rolling12",
    "sales_trend_4w_vs_12w",
    "weeks_since_last_sale",
    "weeks_since_last_stockout",
    "qty_std_12w",
    "ema_qty_4w",
    "ema_qty_12w",
    "ema_price_4w",
    "ema_price_12w",
    "sku_importance_ratio",
    "platform_growth",
    "brand_acceleration",
    "platform_acceleration",
]
FLAGS = [
    column
    for column in [
        "next_week_has_ramazan",
        "next_week_has_kurban",
        "next_week_has_new_year",
        "next_week_has_23_nisan",
        "next_week_has_may_holidays",
        "next_week_has_30_agustos",
        "next_week_has_29_ekim",
        "next_week_has_school_back",
        "next_week_has_anneler_gunu",
        "next_week_has_kasim_camp",
        "next_week_has_11_11_camp",
        "next_week_has_sepet_camp",
        "next_week_has_flash_sale_camp",
        "next_week_has_coupon_camp",
        "next_week_has_efsane_camp",
        "next_week_has_mega_camp",
        "next_week_has_premium_camp",
        "next_week_has_avantaj_camp",
        "is_holiday_week",
        "is_november_campaign",
        "is_black_friday",
        "is_11_11",
        "is_back_to_school",
        "is_new_year",
        "is_eid",
        "is_mothers_day",
        "is_fathers_day",
        "is_valentine",
        "is_summer_sale",
        "is_payday_week",
        "is_ramadan",
    ]
]
DERIVED = [
    "rolling_std_qty_12w",
    "rolling_cv_qty_12w",
    "active_weeks_last_12w",
    "active_weeks_last_26w",
    "fe_log_weighted_price",
    "fe_price_category_log_ratio",
    "fe_price_vs_roll12_log",
    "fe_log_demand_4w",
    "fe_log_demand_12w",
    "fe_sales_momentum_log_4v12",
    "fe_current_vs_roll12_log",
    "fe_never_sold",
    "fe_weeks_since_last_sale_capped",
    "fe_current_campaign_count",
    "fe_next_week_campaign_count",
    "fe_next_week_calendar_event_count",
    "fe_total_weekly_discount_log",
]
FEATURES = CATEGORICAL + BASE_NUMERIC + FLAGS + DERIVED


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wmape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = float(np.abs(actual).sum())
    return float(np.abs(actual - predicted).sum() / denominator)


def add_features(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["week_start_date"] = pd.to_datetime(frame["week_start_date"])
    for column in ["max_discount_rate", "avg_discount_rate"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    lag12 = [f"lag_qty_{lag}w" for lag in (1, 2, 4, 8, 12)]
    lag26 = lag12 + [f"lag_qty_{lag}w" for lag in (24,)]
    frame["rolling_std_qty_12w"] = frame[lag12].astype(float).std(axis=1)
    frame["rolling_cv_qty_12w"] = frame["rolling_std_qty_12w"] / (
        frame["rolling_avg_qty_12w"].astype(float).abs() + 1.0
    )
    frame["active_weeks_last_12w"] = frame[lag12].gt(0).sum(axis=1)
    frame["active_weeks_last_26w"] = frame[lag26].gt(0).sum(axis=1)
    price = pd.to_numeric(frame["weighted_weekly_price"], errors="coerce").clip(lower=0)
    category_price = pd.to_numeric(frame["lag1_category_avg_price"], errors="coerce")
    frame["fe_log_weighted_price"] = np.log1p(price)
    frame["fe_price_category_log_ratio"] = np.log(
        (price + 1.0) / (category_price.clip(lower=0) + 1.0)
    )
    frame["fe_price_vs_roll12_log"] = np.log1p(
        pd.to_numeric(frame["price_vs_rolling12"], errors="coerce").clip(lower=-0.999)
    )
    frame["fe_log_demand_4w"] = np.log1p(frame["rolling_avg_qty_4w"].clip(lower=0))
    frame["fe_log_demand_12w"] = np.log1p(frame["rolling_avg_qty_12w"].clip(lower=0))
    frame["fe_sales_momentum_log_4v12"] = (
        frame["fe_log_demand_4w"] - frame["fe_log_demand_12w"]
    )
    frame["fe_current_vs_roll12_log"] = np.log(
        (frame["total_quantity"].astype(float).clip(lower=0) + 1.0)
        / (frame["rolling_avg_qty_12w"].astype(float).clip(lower=0) + 1.0)
    )
    frame["fe_never_sold"] = frame[lag26].sum(axis=1).eq(0).astype("int8")
    frame["fe_weeks_since_last_sale_capped"] = (
        pd.to_numeric(frame["weeks_since_last_sale"], errors="coerce")
        .fillna(104)
        .clip(0, 104)
    )
    current_campaigns = [column for column in frame if column.startswith("has_") and column.endswith("_camp")]
    next_campaigns = [
        column for column in frame if column.startswith("next_week_has_") and column.endswith("_camp")
    ]
    next_calendar = [
        column
        for column in frame
        if column.startswith("next_week_has_") and column not in next_campaigns
    ]
    frame["fe_current_campaign_count"] = frame[current_campaigns].fillna(0).sum(axis=1)
    frame["fe_next_week_campaign_count"] = frame[next_campaigns].fillna(0).sum(axis=1)
    frame["fe_next_week_calendar_event_count"] = frame[next_calendar].fillna(0).sum(axis=1)
    frame["fe_total_weekly_discount_log"] = np.log1p(
        pd.to_numeric(frame["total_weekly_discount"], errors="coerce").clip(lower=0)
    )
    frame = frame.sort_values(["week_start_date", "company_name", "sku"]).reset_index(drop=True)
    return frame


def split_data(frame: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    split = config["splits"]
    date = frame["week_start_date"]
    train = frame.loc[date.le(pd.Timestamp(split["train_end"]))].copy()
    valid = frame.loc[
        date.between(
            pd.Timestamp(split["validation_start"]),
            pd.Timestamp(split["validation_end"]),
        )
    ].copy()
    test = frame.loc[
        date.between(pd.Timestamp(split["test_start"]), pd.Timestamp(split["test_end"]))
    ].copy()
    return {"train": train, "validation": valid, "test": test}


def encode_features(
    train: pd.DataFrame, other: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    left = pd.DataFrame(index=train.index)
    right = pd.DataFrame(index=other.index)
    for column in FEATURES:
        if column in CATEGORICAL:
            values = train[column].astype("string").fillna("__MISSING__")
            categories = pd.Index(values.unique())
            mapping = pd.Series(np.arange(len(categories)), index=categories)
            left[column] = values.map(mapping).fillna(-1).astype("int32")
            right[column] = (
                other[column]
                .astype("string")
                .fillna("__MISSING__")
                .map(mapping)
                .fillna(-1)
                .astype("int32")
            )
        else:
            left[column] = pd.to_numeric(train[column], errors="coerce").astype("float32")
            right[column] = pd.to_numeric(other[column], errors="coerce").astype("float32")
    return left, right


def lgb_params(config: dict, objective: str) -> dict:
    model = config["models"]
    return {
        "objective": objective,
        "learning_rate": model["learning_rate"],
        "n_estimators": model["n_estimators"],
        "num_leaves": model["num_leaves"],
        "min_child_samples": model["min_child_samples"],
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": model["random_seed"],
        "n_jobs": -1,
        "verbosity": -1,
    }


def fit_regressor(
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    valid_x: pd.DataFrame,
    valid_y: np.ndarray,
    config: dict,
    objective: str = "tweedie",
) -> lgb.LGBMRegressor:
    params = lgb_params(config, objective)
    if objective == "tweedie":
        params["tweedie_variance_power"] = 1.3
    model = lgb.LGBMRegressor(**params)
    model.fit(
        train_x,
        train_y,
        eval_set=[(valid_x, valid_y)],
        callbacks=[
            lgb.early_stopping(config["models"]["early_stopping_rounds"], verbose=False)
        ],
        categorical_feature=CATEGORICAL,
    )
    return model


def fit_classifier(
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    valid_x: pd.DataFrame,
    valid_y: np.ndarray,
    config: dict,
) -> lgb.LGBMClassifier:
    params = lgb_params(config, "binary")
    params["class_weight"] = "balanced"
    model = lgb.LGBMClassifier(**params)
    model.fit(
        train_x,
        train_y,
        eval_set=[(valid_x, valid_y)],
        callbacks=[
            lgb.early_stopping(config["models"]["early_stopping_rounds"], verbose=False)
        ],
        categorical_feature=CATEGORICAL,
    )
    return model


def spike_thresholds(frame: pd.DataFrame, config: dict) -> tuple[pd.Series, dict]:
    positive = frame.loc[frame[TARGET].gt(0)]
    q = float(config["models"]["spike_quantile"])
    minimum = float(config["models"]["minimum_spike_quantity"])
    min_rows = int(config["models"]["minimum_group_rows"])
    global_threshold = max(minimum, float(positive[TARGET].quantile(q)))
    maps: dict[tuple[str, ...], pd.Series] = {}
    for keys in [("company_name", "buycat_name"), ("buycat_name",), ("company_name",)]:
        grouped = positive.groupby(list(keys), observed=True)[TARGET].agg(
            rows="size", threshold=lambda values: values.quantile(q)
        )
        grouped = grouped.loc[grouped["rows"].ge(min_rows), "threshold"].clip(lower=minimum)
        maps[keys] = grouped
    threshold = pd.Series(global_threshold, index=frame.index, dtype=float)
    for keys in reversed(list(maps)):
        mapping = maps[keys]
        if mapping.empty:
            continue
        if len(keys) > 1:
            labels = pd.Series(
                list(frame[list(keys)].itertuples(index=False, name=None)),
                index=frame.index,
            )
        else:
            labels = frame[keys[0]]
        values = pd.to_numeric(labels.map(mapping), errors="coerce").astype(float)
        threshold = values.fillna(threshold)
    return threshold, {"global": global_threshold, "maps": maps}


def apply_spike_thresholds(frame: pd.DataFrame, threshold_data: dict) -> pd.Series:
    threshold = pd.Series(threshold_data["global"], index=frame.index, dtype=float)
    for keys in reversed(list(threshold_data["maps"])):
        mapping = threshold_data["maps"][keys]
        if mapping.empty:
            continue
        if len(keys) > 1:
            labels = pd.Series(
                list(frame[list(keys)].itertuples(index=False, name=None)),
                index=frame.index,
            )
        else:
            labels = frame[keys[0]]
        values = pd.to_numeric(labels.map(mapping), errors="coerce").astype(float)
        threshold = values.fillna(threshold)
    return threshold


def optimal_f1_threshold(actual: np.ndarray, probability: np.ndarray) -> float:
    candidates = np.arange(0.1, 0.91, 0.05)
    scores = [f1_score(actual, probability >= value, zero_division=0) for value in candidates]
    return float(candidates[int(np.argmax(scores))])


def fit_predict_models(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    predict: pd.DataFrame,
    config: dict,
    *,
    p95_only: bool = False,
) -> pd.DataFrame:
    train_x, valid_x = encode_features(train, valid)
    _, predict_x = encode_features(train, predict)
    train_y = train[TARGET].to_numpy(float)
    valid_y = valid[TARGET].to_numpy(float)
    output = predict[KEYS + [TARGET, "weighted_weekly_price", "total_revenue"]].copy()
    output["prediction__naive_lag_1"] = predict["total_quantity"].to_numpy(float)
    output["prediction__seasonal_lag_52"] = predict["lag_qty_52w"].to_numpy(float)
    if not p95_only:
        direct = fit_regressor(train_x, train_y, valid_x, valid_y, config)
        output["prediction__lightgbm_direct"] = np.clip(direct.predict(predict_x), 0, None)

    occurrence = fit_classifier(
        train_x, train_y > 0, valid_x, valid_y > 0, config
    )
    positive = train_y > 0
    valid_positive = valid_y > 0
    occurrence_probability = occurrence.predict_proba(predict_x)[:, 1]
    if not p95_only:
        quantity = fit_regressor(
            train_x.loc[positive],
            train_y[positive],
            valid_x.loc[valid_positive],
            valid_y[valid_positive],
            config,
        )
        output["prediction__hurdle"] = occurrence_probability * np.clip(
            quantity.predict(predict_x), 0, None
        )

    threshold_train, threshold_data = spike_thresholds(train, config)
    threshold_valid = apply_spike_thresholds(valid, threshold_data)
    train_spike = train_y > threshold_train.to_numpy()
    valid_spike = valid_y > threshold_valid.to_numpy()
    spike_classifier = fit_classifier(
        train_x.loc[positive],
        train_spike[positive],
        valid_x.loc[valid_positive],
        valid_spike[valid_positive],
        config,
    )
    normal_rows = positive & ~train_spike
    valid_normal = valid_positive & ~valid_spike
    spike_rows = positive & train_spike
    valid_spike_rows = valid_positive & valid_spike
    normal_model = fit_regressor(
        train_x.loc[normal_rows],
        train_y[normal_rows],
        valid_x.loc[valid_normal],
        valid_y[valid_normal],
        config,
    )
    spike_model = fit_regressor(
        train_x.loc[spike_rows],
        train_y[spike_rows],
        valid_x.loc[valid_spike_rows],
        valid_y[valid_spike_rows],
        config,
    )
    spike_probability = spike_classifier.predict_proba(predict_x)[:, 1]
    normal_prediction = np.clip(normal_model.predict(predict_x), 0, None)
    spike_prediction = np.clip(spike_model.predict(predict_x), 0, None)
    output["prediction__dynamic_p95"] = occurrence_probability * (
        (1.0 - spike_probability) * normal_prediction
        + spike_probability * spike_prediction
    )
    return output


def demand_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    actual = predictions[TARGET].to_numpy(float)
    for column in [column for column in predictions if column.startswith("prediction__")]:
        predicted = predictions[column].to_numpy(float)
        rows.append(
            {
                "model": column.removeprefix("prediction__"),
                "rows": len(predictions),
                "wmape": wmape(actual, predicted),
                "mae": float(np.mean(np.abs(actual - predicted))),
                "bias": float((predicted - actual).sum() / np.abs(actual).sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("wmape", ignore_index=True)


def aggregate_company(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    price = frame["weighted_weekly_price"].astype(float).clip(lower=0)
    frame["actual_revenue_proxy"] = frame[TARGET].astype(float) * price
    frame["current_revenue_proxy"] = frame["total_revenue"].astype(float)
    model_columns = [column for column in frame if column.startswith("prediction__")]
    for column in model_columns:
        frame[column.replace("prediction__", "forecast_revenue__")] = frame[column] * price
    aggregations = {
        "actual_quantity": (TARGET, "sum"),
        "actual_revenue_proxy": ("actual_revenue_proxy", "sum"),
        "current_revenue_proxy": ("current_revenue_proxy", "sum"),
    }
    for column in model_columns:
        aggregations[column] = (column, "sum")
        revenue = column.replace("prediction__", "forecast_revenue__")
        aggregations[revenue] = (revenue, "sum")
    company = (
        frame.groupby(["company_name", "week_start_date"], observed=True)
        .agg(**aggregations)
        .reset_index()
    )
    company["ticker"] = company["company_name"].map(COMPANY_TICKER)
    naive = company["forecast_revenue__naive_lag_1"]
    for column in [column for column in company if column.startswith("forecast_revenue__")]:
        model = column.removeprefix("forecast_revenue__")
        company[f"signal__{model}"] = np.log1p(company[column]) - np.log1p(naive)
        company[f"growth__{model}"] = np.log1p(company[column]) - np.log1p(
            company["current_revenue_proxy"].clip(lower=0)
        )
    return company.sort_values(["week_start_date", "ticker"], ignore_index=True)


def forward_returns(
    company: pd.DataFrame, prices: pd.DataFrame, market: pd.DataFrame, config: dict
) -> pd.DataFrame:
    holding = int(config["returns"]["holding_sessions"])
    beta_window = int(config["returns"]["beta_window_sessions"])
    beta_min = int(config["returns"]["beta_min_sessions"])
    market = market.sort_values("trade_date").copy()
    market["market_daily_return"] = market["close_adjusted"].pct_change()
    price_groups = {key: value.sort_values("trade_date") for key, value in prices.groupby("ticker")}
    rows = []
    for row in company.itertuples(index=False):
        ticker_prices = price_groups.get(row.ticker)
        if ticker_prices is None:
            continue
        signal_date = pd.Timestamp(row.week_start_date) + pd.Timedelta(days=7)
        eligible = ticker_prices.loc[ticker_prices["trade_date"].ge(signal_date)]
        if len(eligible) < holding:
            continue
        entry = eligible.iloc[0]
        exit_row = eligible.iloc[holding - 1]
        entry_date = pd.Timestamp(entry.trade_date)
        exit_date = pd.Timestamp(exit_row.trade_date)
        stock_return = float(exit_row.close_adjusted / entry.open_adjusted - 1.0)
        market_entry = market.loc[market["trade_date"].eq(entry_date)]
        market_exit = market.loc[market["trade_date"].eq(exit_date)]
        if market_entry.empty or market_exit.empty:
            continue
        market_return = float(
            market_exit.iloc[0].close_adjusted / market_entry.iloc[0].open_adjusted - 1.0
        )
        stock_daily = ticker_prices[["trade_date", "close_adjusted"]].copy()
        stock_daily["stock_daily_return"] = stock_daily["close_adjusted"].pct_change()
        history = stock_daily.merge(
            market[["trade_date", "market_daily_return"]], on="trade_date", how="inner"
        )
        history = history.loc[history["trade_date"].lt(entry_date)].dropna().tail(beta_window)
        if len(history) >= beta_min and history["market_daily_return"].var() > 0:
            beta = float(
                history["stock_daily_return"].cov(history["market_daily_return"])
                / history["market_daily_return"].var()
            )
            idiosyncratic = stock_return - beta * market_return
        else:
            beta = np.nan
            idiosyncratic = stock_return - market_return
        values = row._asdict()
        values.update(
            {
                "signal_date": signal_date,
                "entry_date": entry_date,
                "exit_date": exit_date,
                "forward_return": stock_return,
                "market_return": market_return,
                "market_beta": beta,
                "idiosyncratic_return": idiosyncratic,
            }
        )
        rows.append(values)
    return pd.DataFrame(rows)


def bh_adjust(p_values: pd.Series) -> pd.Series:
    count = len(p_values)
    order = np.argsort(p_values.to_numpy())
    adjusted = np.empty(count)
    running = 1.0
    for position in range(count - 1, -1, -1):
        index = order[position]
        running = min(running, p_values.iloc[index] * count / (position + 1))
        adjusted[index] = running
    return pd.Series(adjusted, index=p_values.index)


def signal_tests(panel: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries, weekly = [], []
    signal_columns = [column for column in panel if column.startswith("signal__")]
    for signal in signal_columns:
        ic = weekly_information_coefficients(
            panel,
            signal,
            "idiosyncratic_return",
            min_companies=int(config["returns"]["min_companies_for_ic"]),
        )
        if ic.empty:
            continue
        test = newey_west_mean_test(ic["spearman_ic"], lags=config["returns"]["hac_lags"])
        p_value = (
            float(2 * norm.sf(abs(test["t_stat"])))
            if np.isfinite(test["t_stat"])
            else np.nan
        )
        summaries.append(
            {
                "signal": signal.removeprefix("signal__"),
                "mean_rank_ic": test["mean"],
                "hac_se": test["standard_error"],
                "t_stat": test["t_stat"],
                "ci_95_low": test["mean"] - 1.96 * test["standard_error"],
                "ci_95_high": test["mean"] + 1.96 * test["standard_error"],
                "p_value": p_value,
                "weeks": test["n"],
            }
        )
        weekly.append(ic.assign(signal=signal.removeprefix("signal__")))
    summary = pd.DataFrame(summaries)
    if not summary.empty:
        summary["bh_adjusted_p"] = bh_adjust(summary["p_value"].fillna(1.0))
    return summary.sort_values("mean_rank_ic", ascending=False), pd.concat(weekly, ignore_index=True)


def portfolio_results(panel: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, weekly = [], []
    for signal in [column for column in panel if column.startswith("signal__")]:
        weights = construct_rank_weights(
            panel,
            signal,
            sector_neutral=False,
            position_cap=0.5,
        )
        if weights.empty:
            continue
        returns, metrics = backtest_long_short(
            weights,
            return_column="idiosyncratic_return",
            transaction_cost_bps=config["returns"]["transaction_cost_bps"],
            annual_borrow_bps=config["returns"]["annual_borrow_bps"],
            holding_sessions=config["returns"]["holding_sessions"],
        )
        if metrics.empty:
            continue
        model = signal.removeprefix("signal__")
        rows.append({"signal": model, **metrics.iloc[0].to_dict()})
        weekly.append(returns.assign(signal=model))
    return pd.DataFrame(rows).sort_values("annualized_return_arithmetic", ascending=False), pd.concat(
        weekly, ignore_index=True
    )


def stock_models(panel: pd.DataFrame, test_start: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    frame = panel.sort_values(["week_start_date", "ticker"]).copy()
    frame["return_lag_1"] = frame.groupby("ticker", observed=True)[
        "idiosyncratic_return"
    ].shift(1)
    frame["demand_signal"] = frame["signal__dynamic_p95"]
    predictions = []
    for date in sorted(frame.loc[frame["week_start_date"].ge(test_start), "week_start_date"].unique()):
        train = frame.loc[
            frame["week_start_date"].lt(date)
            & frame["return_lag_1"].notna()
            & frame["demand_signal"].notna()
        ].copy()
        test = frame.loc[
            frame["week_start_date"].eq(date)
            & frame["return_lag_1"].notna()
            & frame["demand_signal"].notna()
        ].copy()
        if train["week_start_date"].nunique() < 13 or len(train) < 40 or test.empty:
            continue
        companies = sorted(frame["ticker"].dropna().unique())

        def design(data: pd.DataFrame, features: list[str]) -> np.ndarray:
            numeric = data[features].to_numpy(float)
            dummies = pd.get_dummies(
                pd.Categorical(data["ticker"], categories=companies),
                drop_first=True,
                dtype=float,
            ).to_numpy()
            return np.column_stack([numeric, dummies])

        for model_name, features in {
            "momentum_only": ["return_lag_1"],
            "demand_only": ["demand_signal"],
            "momentum_plus_demand": ["return_lag_1", "demand_signal"],
        }.items():
            scaler = StandardScaler()
            train_x = scaler.fit_transform(design(train, features))
            test_x = scaler.transform(design(test, features))
            model = BayesianRidge().fit(train_x, train["idiosyncratic_return"])
            predicted = model.predict(test_x)
            for record, value in zip(test.itertuples(index=False), predicted, strict=True):
                predictions.append(
                    {
                        "week_start_date": pd.Timestamp(date),
                        "ticker": record.ticker,
                        "model": model_name,
                        "actual": record.idiosyncratic_return,
                        "prediction": float(value),
                    }
                )
        for record in test.itertuples(index=False):
            predictions.append(
                {
                    "week_start_date": pd.Timestamp(date),
                    "ticker": record.ticker,
                    "model": "zero",
                    "actual": record.idiosyncratic_return,
                    "prediction": 0.0,
                }
            )
    predictions = pd.DataFrame(predictions)
    metrics = {}
    zero = predictions.loc[predictions["model"].eq("zero")]
    zero_sse = float(np.sum(zero["actual"] ** 2))
    zero_loss = zero[
        ["week_start_date", "ticker", "actual", "prediction"]
    ].rename(columns={"prediction": "zero_prediction"})
    for model_name, group in predictions.groupby("model", observed=True):
        error = group["actual"] - group["prediction"]
        loss_test = {
            "mean": 0.0,
            "standard_error": np.nan,
            "t_stat": np.nan,
            "n": int(group["week_start_date"].nunique()),
        }
        one_sided_p = np.nan
        if model_name != "zero":
            matched = group.merge(
                zero_loss,
                on=["week_start_date", "ticker"],
                validate="one_to_one",
                suffixes=("", "_zero"),
            )
            matched["loss_difference"] = (
                (matched["actual"] - matched["prediction"]).abs()
                - (matched["actual_zero"] - matched["zero_prediction"]).abs()
            )
            weekly_loss = matched.groupby("week_start_date", observed=True)[
                "loss_difference"
            ].mean()
            loss_test = newey_west_mean_test(weekly_loss, lags=4)
            one_sided_p = (
                float(norm.cdf(loss_test["t_stat"]))
                if np.isfinite(loss_test["t_stat"])
                else np.nan
            )
        metrics[model_name] = {
            "observations": int(len(group)),
            "weeks": int(group["week_start_date"].nunique()),
            "mae": float(error.abs().mean()),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "directional_accuracy": float(
                (np.sign(group["prediction"]) == np.sign(group["actual"])).mean()
            ),
            "oos_r2_vs_zero": 1.0 - float(np.sum(error**2)) / zero_sse
            if model_name != "zero" and zero_sse > 0
            else 0.0,
            "mean_absolute_loss_difference_vs_zero": float(loss_test["mean"]),
            "hac_t_loss_difference": float(loss_test["t_stat"]),
            "one_sided_p_improves_zero": one_sided_p,
        }
    comparisons = {}
    for candidate, baseline in [
        ("demand_only", "momentum_only"),
        ("momentum_plus_demand", "momentum_only"),
        ("momentum_plus_demand", "demand_only"),
    ]:
        candidate_frame = predictions.loc[
            predictions["model"].eq(candidate),
            ["week_start_date", "ticker", "actual", "prediction"],
        ]
        baseline_frame = predictions.loc[
            predictions["model"].eq(baseline),
            ["week_start_date", "ticker", "prediction"],
        ].rename(columns={"prediction": "baseline_prediction"})
        matched = candidate_frame.merge(
            baseline_frame,
            on=["week_start_date", "ticker"],
            validate="one_to_one",
        )
        matched["loss_difference"] = (
            (matched["actual"] - matched["prediction"]).abs()
            - (matched["actual"] - matched["baseline_prediction"]).abs()
        )
        weekly_loss = matched.groupby("week_start_date", observed=True)[
            "loss_difference"
        ].mean()
        test = newey_west_mean_test(weekly_loss, lags=4)
        comparisons[f"{candidate}_versus_{baseline}"] = {
            "mean_absolute_loss_difference": float(test["mean"]),
            "hac_t": float(test["t_stat"]),
            "one_sided_p_candidate_improves": float(norm.cdf(test["t_stat"])),
        }
    metrics["incremental_comparisons"] = comparisons
    return predictions, metrics


def walk_forward_p95(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Predict every later week from earlier weeks. No year is held out."""

    weeks = list(pd.Series(frame["week_start_date"].unique()).sort_values())
    pieces = []
    for start in range(60, len(weeks), 13):
        history_end = weeks[start] - pd.Timedelta(days=7)
        history = frame.loc[frame["week_start_date"].lt(history_end)]
        history_weeks = list(pd.Series(history["week_start_date"].unique()).sort_values())
        if len(history_weeks) < 40:
            continue
        validation_weeks = set(history_weeks[-8:])
        train = history.loc[~history["week_start_date"].isin(validation_weeks)]
        valid = history.loc[history["week_start_date"].isin(validation_weeks)]
        predict = frame.loc[frame["week_start_date"].isin(weeks[start : start + 13])]
        print(
            f"walk-forward {weeks[start].date()} "
            f"train={train['week_start_date'].nunique()} "
            f"predict={predict['week_start_date'].nunique()}",
            flush=True,
        )
        pieces.append(
            fit_predict_models(train, valid, predict, config, p95_only=True)
        )
    return pd.concat(pieces, ignore_index=True)


def thesis_signal_panel(company: pd.DataFrame) -> pd.DataFrame:
    panel = company.rename(
        columns={
            "forecast_revenue__dynamic_p95": "forecast_revenue",
            "forecast_revenue__naive_lag_1": "baseline_revenue",
            "current_revenue_proxy": "current_revenue",
        }
    )
    panel["target_period"] = panel["week_start_date"] + pd.Timedelta(days=7)
    panel["signal_generated_at"] = panel["target_period"]
    return construct_demand_signals(
        panel,
        rolling_window=26,
        min_history=8,
        winsor_limit=5.0,
    )


def run_full_period(config: dict) -> None:
    output = ROOT / "outputs/old_period_robustness/full_period_walkforward"
    output.mkdir(parents=True, exist_ok=True)
    featured = add_features(pd.read_parquet(ROOT / config["raw_data"]))
    predictions = walk_forward_p95(featured, config)
    predictions.to_parquet(output / "01_sku_predictions.parquet", index=False)
    company = aggregate_company(predictions)
    prices = pd.read_parquet(ROOT / config["prices"])
    market = pd.read_parquet(ROOT / config["market_prices"])
    aligned = forward_returns(company, prices, market, config)
    signals = thesis_signal_panel(aligned)
    signals.to_parquet(output / "02_thesis_signal_panel.parquet", index=False)
    summaries, weekly = [], []
    for column in (
        "forecast_surprise_raw",
        "forecast_surprise_z",
        "predicted_demand_growth",
    ):
        ic = weekly_information_coefficients(
            signals,
            column,
            "idiosyncratic_return",
            min_companies=int(config["returns"]["min_companies_for_ic"]),
        )
        test = newey_west_mean_test(ic["spearman_ic"], lags=config["returns"]["hac_lags"])
        p_value = (
            float(2 * norm.sf(abs(test["t_stat"]))) if np.isfinite(test["t_stat"]) else np.nan
        )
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
    ic_summary = pd.DataFrame(summaries)
    ic_summary["bh_adjusted_p"] = bh_adjust(ic_summary["p_value"].fillna(1.0))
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
    actual = predictions[TARGET].to_numpy(float)
    predicted = predictions["prediction__dynamic_p95"].to_numpy(float)
    company_actual = company["actual_revenue_proxy"].to_numpy(float)
    company_predicted = company["forecast_revenue__dynamic_p95"].to_numpy(float)
    result = {
        "evidence_status": "full_period_causal_walkforward_same_signal_contract",
        "prediction_start": str(predictions["week_start_date"].min().date()),
        "prediction_end": str(predictions["week_start_date"].max().date()),
        "sku_rows": int(len(predictions)),
        "company_weeks": int(len(signals)),
        "sku_wmape_dynamic_p95": wmape(actual, predicted),
        "company_wmape_dynamic_p95": wmape(company_actual, company_predicted),
        "sku_wmape_naive": wmape(
            actual, predictions["prediction__naive_lag_1"].to_numpy(float)
        ),
        "signal_ic": json.loads(ic_summary.to_json(orient="records")),
        "portfolio": json.loads(portfolio_summary.to_json(orient="records")),
        "sealed_2026_reference": {
            "raw_ic": -0.0769,
            "z_ic": -0.142,
            "growth_ic": -0.088,
        },
    }
    ic_summary.to_csv(output / "03_signal_ic.csv", index=False)
    pd.concat(weekly, ignore_index=True).to_csv(output / "04_weekly_ic.csv", index=False)
    portfolio_summary.to_csv(output / "05_portfolio.csv", index=False)
    portfolio_weekly.to_csv(output / "06_portfolio_weekly.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, default=str))


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    output = ROOT / config["output_dir"]
    processed = ROOT / config["processed_dir"]
    output.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    raw_path = ROOT / config["raw_data"]
    raw = pd.read_parquet(raw_path)
    featured = add_features(raw)
    splits = split_data(featured, config)
    for name, frame in splits.items():
        frame.to_parquet(processed / f"{name}.parquet", index=False)

    validation_predictions = fit_predict_models(
        splits["train"], splits["validation"], splits["validation"], config
    )
    train_valid = pd.concat([splits["train"], splits["validation"]], ignore_index=True)
    test_predictions = fit_predict_models(
        train_valid, splits["validation"], splits["test"], config
    )
    validation_predictions.to_parquet(output / "01_validation_sku_predictions.parquet", index=False)
    test_predictions.to_parquet(output / "02_test_sku_predictions.parquet", index=False)
    validation_metrics = demand_metrics(validation_predictions)
    test_metrics = demand_metrics(test_predictions)
    validation_metrics.to_csv(output / "03_validation_demand_metrics.csv", index=False)
    test_metrics.to_csv(output / "04_test_demand_metrics.csv", index=False)

    company_validation = aggregate_company(validation_predictions)
    company_test = aggregate_company(test_predictions)
    company = pd.concat([company_validation, company_test], ignore_index=True)
    prices = pd.read_parquet(ROOT / config["prices"])
    market = pd.read_parquet(ROOT / config["market_prices"])
    aligned = forward_returns(company, prices, market, config)
    aligned.to_parquet(output / "05_company_signal_returns.parquet", index=False)
    test_start = pd.Timestamp(config["splits"]["test_start"])
    test_aligned = aligned.loc[aligned["week_start_date"].ge(test_start)].copy()
    ic_summary, weekly_ic = signal_tests(test_aligned, config)
    portfolio_summary, portfolio_weekly = portfolio_results(test_aligned, config)
    stock_predictions, stock_metrics = stock_models(aligned, test_start)
    ic_summary.to_csv(output / "06_signal_ic_summary.csv", index=False)
    weekly_ic.to_csv(output / "07_weekly_ic.csv", index=False)
    portfolio_summary.to_csv(output / "08_portfolio_summary.csv", index=False)
    portfolio_weekly.to_csv(output / "09_portfolio_weekly.csv", index=False)
    stock_predictions.to_parquet(output / "10_stock_model_predictions.parquet", index=False)

    best_demand = test_metrics.iloc[0].to_dict()
    positive = ic_summary.loc[ic_summary["mean_rank_ic"].gt(0)].copy()
    significant_positive = positive.loc[positive["bh_adjusted_p"].lt(0.05)]
    summary = {
        "evidence_status": "post_hoc_different_period_robustness_no_sign_selection",
        "raw_input": str(raw_path.relative_to(ROOT)),
        "raw_sha256": sha256(raw_path),
        "period": {
            "raw_start": str(featured["week_start_date"].min().date()),
            "raw_end": str(featured["week_start_date"].max().date()),
            **config["splits"],
        },
        "rows": {name: int(len(frame)) for name, frame in splits.items()},
        "weeks": {
            name: int(frame["week_start_date"].nunique()) for name, frame in splits.items()
        },
        "companies": sorted(featured["company_name"].unique().tolist()),
        "test_demand_metrics": json.loads(test_metrics.to_json(orient="records")),
        "best_test_demand_model": best_demand,
        "equity_coverage": {
            "aligned_test_rows": int(len(test_aligned)),
            "aligned_test_weeks": int(test_aligned["week_start_date"].nunique()),
            "tickers": sorted(test_aligned["ticker"].unique().tolist()),
            "mavi_first_price": str(
                prices.loc[prices["ticker"].eq("MAVI"), "trade_date"].min().date()
            ),
        },
        "signal_ic": json.loads(ic_summary.to_json(orient="records")),
        "positive_ic_signals": positive["signal"].tolist(),
        "bh_significant_positive_signals": significant_positive["signal"].tolist(),
        "portfolio": json.loads(portfolio_summary.to_json(orient="records")),
        "stock_models": stock_metrics,
        "interpretation_rule": (
            "All declared models and signals are reported. A positive point estimate "
            "is not called evidence unless its BH-adjusted p-value is below 0.05 and "
            "the cost-adjusted portfolio and incremental prediction agree."
        ),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    loaded = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if "--full-period" in sys.argv:
        run_full_period(loaded)
    else:
        main()
