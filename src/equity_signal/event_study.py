"""Small-sample fundamental-link and earnings-event research utilities."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.equity_signal.contracts import (
    DataContractError,
    require_columns,
    require_unique,
)

FISCAL_YEAR_START_MONTH = {"Mavi": 2}


def assign_reporting_period(
    dates: pd.Series,
    companies: pd.Series,
) -> pd.DataFrame:
    """Map dates to company fiscal year/quarter.

    Four firms use calendar quarters.  Mavi's fiscal year begins on 1 February,
    so February--April is Q1 and November--January is Q4 of the year in which
    that fiscal year began.
    """

    parsed = pd.to_datetime(dates, errors="raise").dt.normalize()
    company = companies.astype(str)
    year = parsed.dt.year.to_numpy(copy=True)
    month = parsed.dt.month.to_numpy()
    quarter = ((month - 1) // 3 + 1).astype(int)
    for name, start_month in FISCAL_YEAR_START_MONTH.items():
        mask = company.eq(name).to_numpy()
        shifted = (month[mask] - start_month) % 12
        quarter[mask] = shifted // 3 + 1
        year[mask] = year[mask] - (month[mask] < start_month)
    return pd.DataFrame(
        {
            "report_year": year.astype(int),
            "report_quarter": quarter.astype(int),
        },
        index=dates.index,
    )


def fiscal_period_bounds(
    company_name: str,
    report_year: int,
    report_quarter: int,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    start_month = FISCAL_YEAR_START_MONTH.get(company_name, 1)
    month_offset = (report_quarter - 1) * 3
    absolute_month = start_month + month_offset
    start_year = report_year + (absolute_month - 1) // 12
    start_month_actual = (absolute_month - 1) % 12 + 1
    start = pd.Timestamp(start_year, start_month_actual, 1)
    end = start + pd.DateOffset(months=3) - pd.Timedelta(days=1)
    return start.normalize(), end.normalize()


def _safe_log_ratio(current: pd.Series, previous: pd.Series) -> pd.Series:
    current_values = pd.to_numeric(current, errors="coerce")
    previous_values = pd.to_numeric(previous, errors="coerce")
    valid = (current_values > 0) & (previous_values > 0)
    output = pd.Series(np.nan, index=current.index, dtype=float)
    output.loc[valid] = np.log(current_values.loc[valid] / previous_values.loc[valid])
    return output


def _prior_year_values(
    frame: pd.DataFrame,
    columns: Iterable[str],
) -> pd.DataFrame:
    keys = ["company_name", "report_year", "report_quarter"]
    prior = frame[[*keys, *columns]].copy()
    prior["report_year"] += 1
    prior = prior.rename(columns={column: f"{column}_prior_year" for column in columns})
    return frame.merge(prior, on=keys, how="left", validate="one_to_one")


def apply_pit_adaptive_reconciliation(
    company_forecasts: pd.DataFrame,
    sku_history: pd.DataFrame,
    *,
    error_window: int = 8,
    lower_factor: float = 0.65,
    upper_factor: float = 1.45,
) -> pd.DataFrame:
    """Calibrate bottom-up company forecasts using only resolved past errors.

    A forecast targeting week ``u`` is not eligible for the calibration history
    until 02:00 Europe/Istanbul on week ``u + 7 days``.  This prevents the
    current target's realized demand from entering its own adaptive factor.
    """

    forecast_columns = [
        "company_name",
        "week_start_date",
        "target_period",
        "signal_generated_at",
        "forecast_revenue",
    ]
    history_columns = ["company_name", "week_start_date", "total_revenue"]
    require_columns(company_forecasts, forecast_columns, "company forecasts")
    require_columns(sku_history, history_columns, "SKU history")
    require_unique(
        company_forecasts,
        ["company_name", "week_start_date"],
        "company forecasts",
    )
    if error_window < 1 or not 0 < lower_factor <= upper_factor:
        raise ValueError("Adaptive reconciliation parameters are invalid")

    forecasts = company_forecasts.copy()
    forecasts["week_start_date"] = pd.to_datetime(
        forecasts["week_start_date"], errors="raise"
    ).dt.normalize()
    forecasts["target_period"] = pd.to_datetime(
        forecasts["target_period"], errors="raise"
    ).dt.normalize()
    forecasts["signal_generated_at"] = pd.to_datetime(
        forecasts["signal_generated_at"], errors="raise", utc=True
    )
    history = sku_history.copy()
    history["week_start_date"] = pd.to_datetime(
        history["week_start_date"], errors="raise"
    ).dt.normalize()
    actual = (
        history.groupby(
            ["company_name", "week_start_date"], observed=True, sort=True
        )["total_revenue"]
        .sum(min_count=1)
        .rename("realized_target_revenue")
        .reset_index()
        .rename(columns={"week_start_date": "target_period"})
    )
    forecasts = forecasts.merge(
        actual,
        on=["company_name", "target_period"],
        how="left",
        validate="many_to_one",
    )
    local_available = forecasts["target_period"] + pd.Timedelta(days=7, hours=2)
    forecasts["target_actual_available_at"] = local_available.dt.tz_localize(
        "Europe/Istanbul", ambiguous="raise", nonexistent="raise"
    ).dt.tz_convert("UTC")
    forecast_values = pd.to_numeric(
        forecasts["forecast_revenue"], errors="coerce"
    )
    actual_values = pd.to_numeric(
        forecasts["realized_target_revenue"], errors="coerce"
    )
    forecasts["resolved_log_error"] = np.log1p(actual_values) - np.log1p(
        forecast_values
    )

    factor = pd.Series(1.0, index=forecasts.index, dtype=float)
    observations = pd.Series(0, index=forecasts.index, dtype=int)
    for _, company in forecasts.groupby("company_name", observed=True, sort=True):
        company = company.sort_values("signal_generated_at")
        for index, row in company.iterrows():
            eligible = company.loc[
                company["target_actual_available_at"].le(row["signal_generated_at"])
                & company["resolved_log_error"].notna()
            ].sort_values("target_actual_available_at")
            history_errors = eligible["resolved_log_error"].tail(error_window)
            if history_errors.empty:
                continue
            factor.loc[index] = float(
                np.clip(
                    np.exp(history_errors.median()), lower_factor, upper_factor
                )
            )
            observations.loc[index] = len(history_errors)
    forecasts["adaptive_reconciliation_factor"] = factor
    forecasts["adaptive_history_observations"] = observations
    forecasts["adaptive_forecast_revenue"] = forecast_values * factor
    return forecasts.sort_values(
        ["week_start_date", "company_name"], ignore_index=True
    )


def build_quarterly_demand_features(
    company_forecasts: pd.DataFrame,
    sku_history: pd.DataFrame,
) -> pd.DataFrame:
    """Construct fiscal-quarter demand, share, pricing, and discount features."""

    forecast_required = [
        "company_name",
        "week_start_date",
        "forecast_revenue",
        "baseline_revenue",
        "signal_generated_at",
    ]
    sku_required = [
        "sku",
        "company_name",
        "week_start_date",
        "total_quantity",
        "total_revenue",
        "avg_discount_rate",
    ]
    require_columns(company_forecasts, forecast_required, "company forecasts")
    require_columns(sku_history, sku_required, "SKU history")
    require_unique(
        company_forecasts,
        ["company_name", "week_start_date"],
        "company forecasts",
    )
    require_unique(sku_history, ["sku", "week_start_date"], "SKU history")

    forecast = company_forecasts.copy()
    forecast["week_start_date"] = pd.to_datetime(
        forecast["week_start_date"], errors="raise"
    ).dt.normalize()
    if "target_period" in forecast:
        forecast["target_period"] = pd.to_datetime(
            forecast["target_period"], errors="raise"
        ).dt.normalize()
    else:
        forecast["target_period"] = forecast["week_start_date"] + pd.Timedelta(days=7)
    if "adaptive_forecast_revenue" not in forecast:
        forecast["adaptive_forecast_revenue"] = forecast["forecast_revenue"]
    if "adaptive_reconciliation_factor" not in forecast:
        forecast["adaptive_reconciliation_factor"] = 1.0
    if "adaptive_history_observations" not in forecast:
        forecast["adaptive_history_observations"] = 0
    forecast = forecast.sort_values(
        ["company_name", "target_period"], ignore_index=True
    )
    forecast["forecast_mean_4w"] = forecast.groupby(
        "company_name", observed=True
    )["forecast_revenue"].transform(
        lambda values: values.rolling(4, min_periods=4).mean()
    )
    forecast["forecast_mean_12w"] = forecast.groupby(
        "company_name", observed=True
    )["forecast_revenue"].transform(
        lambda values: values.rolling(12, min_periods=12).mean()
    )
    forecast["demand_momentum_4w_12w"] = _safe_log_ratio(
        forecast["forecast_mean_4w"], forecast["forecast_mean_12w"]
    )
    period = assign_reporting_period(forecast["target_period"], forecast["company_name"])
    forecast = pd.concat([forecast, period], axis=1)
    forecast["forecast_market_share"] = forecast["forecast_revenue"] / forecast.groupby(
        "target_period", observed=True
    )["forecast_revenue"].transform("sum")

    quarterly_forecast = (
        forecast.groupby(
            ["company_name", "report_year", "report_quarter"],
            observed=True,
            sort=True,
        )
        .agg(
            forecast_revenue_quarter=("forecast_revenue", "sum"),
            adaptive_forecast_revenue_quarter=(
                "adaptive_forecast_revenue",
                "sum",
            ),
            baseline_revenue_quarter=("baseline_revenue", "sum"),
            forecast_market_share=("forecast_market_share", "mean"),
            demand_momentum_4w_12w=("demand_momentum_4w_12w", "last"),
            adaptive_reconciliation_factor=(
                "adaptive_reconciliation_factor",
                "mean",
            ),
            adaptive_history_observations=(
                "adaptive_history_observations",
                "min",
            ),
            forecast_weeks=("target_period", "nunique"),
            first_signal_generated_at=("signal_generated_at", "min"),
            last_signal_generated_at=("signal_generated_at", "max"),
        )
        .reset_index()
    )
    quarterly_forecast["forecast_surprise_log_ratio"] = _safe_log_ratio(
        quarterly_forecast["forecast_revenue_quarter"],
        quarterly_forecast["baseline_revenue_quarter"],
    )
    quarterly_forecast["adaptive_forecast_surprise_log_ratio"] = _safe_log_ratio(
        quarterly_forecast["adaptive_forecast_revenue_quarter"],
        quarterly_forecast["baseline_revenue_quarter"],
    )

    raw = sku_history.copy()
    raw["week_start_date"] = pd.to_datetime(
        raw["week_start_date"], errors="raise"
    ).dt.normalize()
    raw["total_quantity"] = pd.to_numeric(raw["total_quantity"], errors="coerce").clip(
        lower=0
    )
    raw["total_revenue"] = pd.to_numeric(raw["total_revenue"], errors="coerce").clip(
        lower=0
    )
    raw["avg_discount_rate"] = pd.to_numeric(
        raw["avg_discount_rate"], errors="coerce"
    )
    raw["discount_observed_quantity"] = raw["total_quantity"].where(
        raw["avg_discount_rate"].notna(), 0.0
    )
    raw["discounted_quantity"] = raw["total_quantity"].where(
        raw["avg_discount_rate"].gt(0), 0.0
    )
    raw["discount_rate_quantity_product"] = (
        raw["total_quantity"] * raw["avg_discount_rate"].fillna(0.0) / 100.0
    )
    weekly = (
        raw.groupby(["company_name", "week_start_date"], observed=True, sort=True)
        .agg(
            platform_revenue=("total_revenue", "sum"),
            platform_quantity=("total_quantity", "sum"),
            discount_observed_quantity=("discount_observed_quantity", "sum"),
            discounted_quantity=("discounted_quantity", "sum"),
            discount_rate_quantity_product=(
                "discount_rate_quantity_product",
                "sum",
            ),
        )
        .reset_index()
    )
    period = assign_reporting_period(weekly["week_start_date"], weekly["company_name"])
    weekly = pd.concat([weekly, period], axis=1)
    quarterly_actual = (
        weekly.groupby(
            ["company_name", "report_year", "report_quarter"],
            observed=True,
            sort=True,
        )
        .agg(
            platform_revenue_quarter=("platform_revenue", "sum"),
            platform_quantity_quarter=("platform_quantity", "sum"),
            discount_observed_quantity=("discount_observed_quantity", "sum"),
            discounted_quantity=("discounted_quantity", "sum"),
            discount_rate_quantity_product=(
                "discount_rate_quantity_product",
                "sum",
            ),
            actual_weeks=("week_start_date", "nunique"),
        )
        .reset_index()
    )
    quarterly_actual["platform_unit_price"] = (
        quarterly_actual["platform_revenue_quarter"]
        / quarterly_actual["platform_quantity_quarter"].replace(0, np.nan)
    )
    quarterly_actual["discounted_volume_share"] = (
        quarterly_actual["discounted_quantity"]
        / quarterly_actual["discount_observed_quantity"].replace(0, np.nan)
    )
    quarterly_actual["quantity_weighted_discount_rate"] = (
        quarterly_actual["discount_rate_quantity_product"]
        / quarterly_actual["discount_observed_quantity"].replace(0, np.nan)
    )
    quarterly_actual["discount_quantity_coverage"] = (
        quarterly_actual["discount_observed_quantity"]
        / quarterly_actual["platform_quantity_quarter"].replace(0, np.nan)
    )

    output = quarterly_forecast.merge(
        quarterly_actual,
        on=["company_name", "report_year", "report_quarter"],
        how="left",
        validate="one_to_one",
    )
    expected = []
    for row in output.itertuples(index=False):
        start, end = fiscal_period_bounds(
            row.company_name, int(row.report_year), int(row.report_quarter)
        )
        expected.append(len(pd.date_range(start, end, freq="W-MON")))
    output["expected_forecast_weeks"] = expected
    output["forecast_week_coverage"] = (
        output["forecast_weeks"] / output["expected_forecast_weeks"].replace(0, np.nan)
    ).clip(upper=1.0)

    prior_columns = [
        "forecast_revenue_quarter",
        "adaptive_forecast_revenue_quarter",
        "baseline_revenue_quarter",
        "forecast_market_share",
        "platform_revenue_quarter",
        "platform_quantity_quarter",
        "platform_unit_price",
        "discounted_volume_share",
        "quantity_weighted_discount_rate",
    ]
    output = _prior_year_values(output, prior_columns)
    output["forecast_revenue_growth_yoy"] = _safe_log_ratio(
        output["forecast_revenue_quarter"],
        output["forecast_revenue_quarter_prior_year"],
    )
    output["adaptive_forecast_revenue_growth_yoy"] = _safe_log_ratio(
        output["adaptive_forecast_revenue_quarter"],
        output["adaptive_forecast_revenue_quarter_prior_year"],
    )
    output["baseline_revenue_growth_yoy"] = _safe_log_ratio(
        output["baseline_revenue_quarter"],
        output["baseline_revenue_quarter_prior_year"],
    )
    output["forecast_growth_surprise_yoy"] = (
        output["forecast_revenue_growth_yoy"]
        - output["baseline_revenue_growth_yoy"]
    )
    output["market_share_change_yoy"] = (
        output["forecast_market_share"] - output["forecast_market_share_prior_year"]
    )
    output["platform_revenue_growth_yoy"] = _safe_log_ratio(
        output["platform_revenue_quarter"],
        output["platform_revenue_quarter_prior_year"],
    )
    output["volume_growth_yoy"] = _safe_log_ratio(
        output["platform_quantity_quarter"],
        output["platform_quantity_quarter_prior_year"],
    )
    output["price_growth_yoy"] = _safe_log_ratio(
        output["platform_unit_price"], output["platform_unit_price_prior_year"]
    )
    output["pricing_power_score"] = output["price_growth_yoy"] + np.minimum(
        output["volume_growth_yoy"], 0.0
    )
    output["discounted_volume_share_change_yoy"] = (
        output["discounted_volume_share"]
        - output["discounted_volume_share_prior_year"]
    )
    output["discount_intensity_change_yoy"] = (
        output["quantity_weighted_discount_rate"]
        - output["quantity_weighted_discount_rate_prior_year"]
    )

    output = output.sort_values(
        ["company_name", "report_year", "report_quarter"]
    ).reset_index(drop=True)
    output["forecast_revenue_fytd"] = output.groupby(
        ["company_name", "report_year"], observed=True
    )["forecast_revenue_quarter"].cumsum()
    output["baseline_revenue_fytd"] = output.groupby(
        ["company_name", "report_year"], observed=True
    )["baseline_revenue_quarter"].cumsum()
    output["adaptive_forecast_revenue_fytd"] = output.groupby(
        ["company_name", "report_year"], observed=True
    )["adaptive_forecast_revenue_quarter"].cumsum()
    output = _prior_year_values(
        output,
        [
            "forecast_revenue_fytd",
            "baseline_revenue_fytd",
            "adaptive_forecast_revenue_fytd",
        ],
    )
    output["forecast_revenue_fytd_growth_yoy"] = _safe_log_ratio(
        output["forecast_revenue_fytd"], output["forecast_revenue_fytd_prior_year"]
    )
    output["baseline_revenue_fytd_growth_yoy"] = _safe_log_ratio(
        output["baseline_revenue_fytd"], output["baseline_revenue_fytd_prior_year"]
    )
    output["adaptive_forecast_revenue_fytd_growth_yoy"] = _safe_log_ratio(
        output["adaptive_forecast_revenue_fytd"],
        output["adaptive_forecast_revenue_fytd_prior_year"],
    )
    output["forecast_revision_momentum"] = np.nan
    output["forecast_revision_status"] = "unavailable_single_vintage_per_target"
    return output.sort_values(
        ["report_year", "report_quarter", "company_name"], ignore_index=True
    )


def attach_reported_revenue_growth(
    quarterly_features: pd.DataFrame,
    financials: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["company_name", "report_year", "report_quarter"]
    require_columns(
        financials,
        [*keys, "reported_revenue_cumulative"],
        "quarterly financials",
    )
    require_unique(financials, keys, "quarterly financials")
    output = quarterly_features.merge(
        financials,
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    prior = financials[[*keys, "reported_revenue_cumulative"]].copy()
    prior["report_year"] += 1
    prior = prior.rename(
        columns={"reported_revenue_cumulative": "reported_revenue_prior_year"}
    )
    output = output.merge(prior, on=keys, how="left", validate="one_to_one")
    output["reported_revenue_growth_yoy"] = _safe_log_ratio(
        output["reported_revenue_cumulative"],
        output["reported_revenue_prior_year"],
    )
    return output


def attach_cpi_real_growth(
    panel: pd.DataFrame,
    macro_monthly: pd.DataFrame,
) -> pd.DataFrame:
    """Add flow-consistent CPI-deflated growth measures.

    Cumulative sales are flows, so the deflator is the arithmetic mean of the
    monthly CPI levels over the fiscal-year-to-date interval, compared with the
    same interval one year earlier.  The financial input is a current
    standardized history and may already contain TAS 29 restatements.  The real
    target is therefore explicitly labelled a sensitivity, not an audited
    reconstruction of the originally reported nominal statement.
    """

    require_columns(
        panel,
        [
            "company_name",
            "report_year",
            "report_quarter",
            "forecast_revenue_fytd_growth_yoy",
            "adaptive_forecast_revenue_fytd_growth_yoy",
            "baseline_revenue_fytd_growth_yoy",
            "reported_revenue_growth_yoy",
        ],
        "quarterly fundamental panel",
    )
    require_columns(
        macro_monthly,
        ["observation_period", "cpi_2003_100"],
        "Turkish monthly macro series",
    )
    cpi = macro_monthly[["observation_period", "cpi_2003_100"]].copy()
    cpi["observation_period"] = pd.PeriodIndex(
        cpi["observation_period"].astype(str), freq="M"
    )
    cpi["cpi_2003_100"] = pd.to_numeric(cpi["cpi_2003_100"], errors="coerce")
    cpi = cpi.dropna().set_index("observation_period")["cpi_2003_100"]
    if cpi.index.has_duplicates:
        raise DataContractError("Monthly CPI has duplicate observation periods")

    current_means: list[float] = []
    prior_means: list[float] = []
    statuses: list[str] = []
    for row in panel.itertuples(index=False):
        company = str(row.company_name)
        year = int(row.report_year)
        quarter = int(row.report_quarter)
        current_start, _ = fiscal_period_bounds(company, year, 1)
        _, current_end = fiscal_period_bounds(company, year, quarter)
        prior_start, _ = fiscal_period_bounds(company, year - 1, 1)
        _, prior_end = fiscal_period_bounds(company, year - 1, quarter)
        current_periods = pd.period_range(current_start, current_end, freq="M")
        prior_periods = pd.period_range(prior_start, prior_end, freq="M")
        current_values = cpi.reindex(current_periods)
        prior_values = cpi.reindex(prior_periods)
        if current_values.isna().any() or prior_values.isna().any():
            current_means.append(np.nan)
            prior_means.append(np.nan)
            statuses.append("missing_cpi_months")
            continue
        current_means.append(float(current_values.mean()))
        prior_means.append(float(prior_values.mean()))
        statuses.append(
            "sensitivity_current_standardized_history_may_include_tas29"
        )

    output = panel.copy()
    output["cpi_fytd_current_mean"] = current_means
    output["cpi_fytd_prior_year_mean"] = prior_means
    output["cpi_fytd_inflation_log"] = _safe_log_ratio(
        output["cpi_fytd_current_mean"], output["cpi_fytd_prior_year_mean"]
    )
    output["reported_revenue_real_growth_yoy"] = (
        output["reported_revenue_growth_yoy"] - output["cpi_fytd_inflation_log"]
    )
    output["forecast_revenue_fytd_real_growth_yoy"] = (
        output["forecast_revenue_fytd_growth_yoy"]
        - output["cpi_fytd_inflation_log"]
    )
    output["adaptive_forecast_revenue_fytd_real_growth_yoy"] = (
        output["adaptive_forecast_revenue_fytd_growth_yoy"]
        - output["cpi_fytd_inflation_log"]
    )
    output["baseline_revenue_fytd_real_growth_yoy"] = (
        output["baseline_revenue_fytd_growth_yoy"]
        - output["cpi_fytd_inflation_log"]
    )
    output["real_growth_deflation_status"] = statuses
    return output


def attach_event_macro_benchmark(
    event_panel: pd.DataFrame,
    retail_releases: pd.DataFrame,
) -> pd.DataFrame:
    """Attach an event-time public retail-growth benchmark.

    Monthly TUIK annual-growth values officially released by the filing timestamp
    and inside the corresponding fiscal-year-to-date interval are converted to
    log changes and averaged.  This is a public macro benchmark; it is not
    analyst consensus.
    """

    require_columns(
        event_panel,
        [
            "company_name",
            "report_year",
            "report_quarter",
            "published_at_local",
            "forecast_revenue_fytd_real_growth_yoy",
            "adaptive_forecast_revenue_fytd_real_growth_yoy",
        ],
        "earnings-event panel",
    )
    require_columns(
        retail_releases,
        [
            "observation_period",
            "retail_volume_growth_yoy_pct",
            "release_at_local",
        ],
        "TUIK retail press releases",
    )
    retail = retail_releases.copy()
    retail["observation_period_parsed"] = pd.PeriodIndex(
        retail["observation_period"].astype(str), freq="M"
    )
    retail["release_at_local"] = pd.to_datetime(
        retail["release_at_local"], errors="raise", utc=True
    ).dt.tz_convert("Europe/Istanbul")
    retail["retail_volume_growth_yoy_pct"] = pd.to_numeric(
        retail["retail_volume_growth_yoy_pct"], errors="coerce"
    )

    benchmark: list[float] = []
    observations: list[int] = []
    latest_observations: list[str | None] = []
    latest_releases: list[pd.Timestamp | None] = []
    statuses: list[str] = []
    for row in event_panel.itertuples(index=False):
        event_time = pd.Timestamp(row.published_at_local)
        if event_time.tzinfo is None:
            event_time = event_time.tz_localize("Europe/Istanbul")
        else:
            event_time = event_time.tz_convert("Europe/Istanbul")
        fiscal_start, _ = fiscal_period_bounds(
            str(row.company_name), int(row.report_year), 1
        )
        _, fiscal_end = fiscal_period_bounds(
            str(row.company_name), int(row.report_year), int(row.report_quarter)
        )
        start_period = fiscal_start.to_period("M")
        end_period = fiscal_end.to_period("M")
        sample = retail.loc[
            retail["release_at_local"].le(event_time)
            & retail["observation_period_parsed"].between(start_period, end_period)
            & retail["retail_volume_growth_yoy_pct"].notna()
        ].copy()
        if sample.empty:
            benchmark.append(np.nan)
            observations.append(0)
            latest_observations.append(None)
            latest_releases.append(None)
            statuses.append("no_released_fytd_retail_observation")
            continue
        if sample["retail_volume_growth_yoy_pct"].le(-100).any():
            raise DataContractError("TUIK retail annual growth is not log-transformable")
        log_growth = np.log1p(sample["retail_volume_growth_yoy_pct"] / 100.0)
        benchmark.append(float(log_growth.mean()))
        observations.append(len(sample))
        latest_observations.append(str(sample["observation_period_parsed"].max()))
        latest_releases.append(sample["release_at_local"].max())
        statuses.append(
            "exact_release_time_public_macro_benchmark_not_analyst_consensus"
        )

    output = event_panel.copy()
    output["public_macro_retail_growth_yoy_log"] = benchmark
    output["public_macro_retail_observations"] = observations
    output["public_macro_retail_latest_observation"] = latest_observations
    output["public_macro_retail_latest_release_at_local"] = latest_releases
    output["public_macro_benchmark_status"] = statuses
    output["macro_adjusted_forecast_anomaly"] = (
        output["forecast_revenue_fytd_real_growth_yoy"]
        - output["public_macro_retail_growth_yoy_log"]
    )
    output["macro_adjusted_adaptive_forecast_anomaly"] = (
        output["adaptive_forecast_revenue_fytd_real_growth_yoy"]
        - output["public_macro_retail_growth_yoy_log"]
    )
    return output


def calculate_event_cars(
    events: pd.DataFrame,
    stock_prices: pd.DataFrame,
    index_prices: pd.DataFrame,
    security_master: pd.DataFrame,
    *,
    market_close_time: time = time(18, 10),
    estimation_start: int = -120,
    estimation_end: int = -21,
    min_estimation_observations: int = 60,
) -> pd.DataFrame:
    """Estimate orthogonalized market/sector CARs around KAP timestamps."""

    require_columns(
        events,
        [
            "company_name",
            "ticker",
            "report_year",
            "report_quarter",
            "published_at_local",
        ],
        "earnings events",
    )
    require_columns(
        stock_prices,
        ["ticker", "trade_date", "close_adjusted"],
        "stock prices",
    )
    require_columns(index_prices, ["trade_date", "source_symbol", "close"], "indices")
    require_columns(
        security_master,
        ["company_name", "ticker", "sector_index"],
        "security master",
    )
    master = security_master.set_index("ticker")
    stock = stock_prices.copy()
    stock["trade_date"] = pd.to_datetime(stock["trade_date"], errors="raise").dt.normalize()
    stock = stock.sort_values(["ticker", "trade_date"])
    stock["stock_return"] = stock.groupby("ticker", observed=True)[
        "close_adjusted"
    ].pct_change()
    indices = index_prices.copy()
    indices["trade_date"] = pd.to_datetime(
        indices["trade_date"], errors="raise"
    ).dt.normalize()
    wide = indices.pivot_table(
        index="trade_date", columns="source_symbol", values="close", aggfunc="last"
    ).sort_index()
    returns = wide.pct_change(fill_method=None)

    rows: list[dict[str, object]] = []
    for event in events.sort_values("published_at_local").itertuples(index=False):
        ticker = str(event.ticker)
        ticker_prices = stock.loc[stock["ticker"].eq(ticker)].reset_index(drop=True)
        published = pd.Timestamp(event.published_at_local)
        if published.tzinfo is not None:
            published = published.tz_convert("Europe/Istanbul").tz_localize(None)
        date = published.normalize()
        sessions = ticker_prices["trade_date"]
        candidates = sessions.loc[sessions.ge(date)]
        if candidates.empty:
            rows.append(
                {
                    "company_name": event.company_name,
                    "ticker": ticker,
                    "report_year": int(event.report_year),
                    "report_quarter": int(event.report_quarter),
                    "event_status": "event_after_price_history",
                }
            )
            continue
        event_session = candidates.iloc[0]
        if event_session == date and published.time() > market_close_time:
            later = sessions.loc[sessions.gt(date)]
            if later.empty:
                rows.append(
                    {
                        "company_name": event.company_name,
                        "ticker": ticker,
                        "report_year": int(event.report_year),
                        "report_quarter": int(event.report_quarter),
                        "event_status": "after_close_without_next_session",
                    }
                )
                continue
            event_session = later.iloc[0]
        positions = ticker_prices.index[ticker_prices["trade_date"].eq(event_session)]
        if len(positions) != 1:
            raise DataContractError(f"Could not resolve one event session for {ticker}")
        position = int(positions[0])
        estimation_left = max(position + estimation_start, 0)
        estimation_right = position + estimation_end + 1
        estimation = ticker_prices.iloc[estimation_left:estimation_right][
            ["trade_date", "stock_return"]
        ].copy()
        sector = str(master.loc[ticker, "sector_index"])
        risk = returns[["XU100", sector]].rename(
            columns={"XU100": "market_return", sector: "sector_return"}
        )
        estimation = estimation.merge(
            risk,
            left_on="trade_date",
            right_index=True,
            how="inner",
            validate="one_to_one",
        ).dropna()
        if len(estimation) < min_estimation_observations:
            rows.append(
                {
                    "company_name": event.company_name,
                    "ticker": ticker,
                    "report_year": int(event.report_year),
                    "report_quarter": int(event.report_quarter),
                    "event_session": event_session,
                    "estimation_observations": len(estimation),
                    "event_status": "insufficient_estimation_history",
                }
            )
            continue
        sector_design = np.column_stack(
            [np.ones(len(estimation)), estimation["market_return"].to_numpy(float)]
        )
        sector_coefficients = np.linalg.lstsq(
            sector_design, estimation["sector_return"].to_numpy(float), rcond=None
        )[0]
        estimation["sector_residual"] = estimation["sector_return"] - (
            sector_design @ sector_coefficients
        )
        stock_design = np.column_stack(
            [
                np.ones(len(estimation)),
                estimation["market_return"].to_numpy(float),
                estimation["sector_residual"].to_numpy(float),
            ]
        )
        coefficients = np.linalg.lstsq(
            stock_design, estimation["stock_return"].to_numpy(float), rcond=None
        )[0]
        window_left = position - 1
        window_right = position + 2
        if window_left < 0 or window_right > len(ticker_prices):
            continue
        window = ticker_prices.iloc[window_left:window_right][
            ["trade_date", "stock_return"]
        ].copy()
        window = window.merge(
            risk,
            left_on="trade_date",
            right_index=True,
            how="left",
            validate="one_to_one",
        )
        sector_window_design = np.column_stack(
            [np.ones(len(window)), window["market_return"].to_numpy(float)]
        )
        window["sector_residual"] = window["sector_return"] - (
            sector_window_design @ sector_coefficients
        )
        expected_design = np.column_stack(
            [
                np.ones(len(window)),
                window["market_return"].to_numpy(float),
                window["sector_residual"].to_numpy(float),
            ]
        )
        window["abnormal_return"] = window["stock_return"] - (
            expected_design @ coefficients
        )
        if not np.isfinite(window["abnormal_return"]).all():
            continue
        momentum_window = ticker_prices.iloc[max(position - 21, 0) : position - 1][
            "stock_return"
        ].dropna()
        pre_event_momentum = (
            float(np.prod(1.0 + momentum_window.to_numpy(float)) - 1.0)
            if len(momentum_window) == 20
            else np.nan
        )
        rows.append(
            {
                "company_name": event.company_name,
                "ticker": ticker,
                "report_year": int(event.report_year),
                "report_quarter": int(event.report_quarter),
                "published_at_local": event.published_at_local,
                "event_session": event_session,
                "window_start": window["trade_date"].iloc[0],
                "window_end": window["trade_date"].iloc[-1],
                "abnormal_return_m1": float(window["abnormal_return"].iloc[0]),
                "abnormal_return_0": float(window["abnormal_return"].iloc[1]),
                "abnormal_return_p1": float(window["abnormal_return"].iloc[2]),
                "car_m1_p1": float(window["abnormal_return"].sum()),
                "car_0_p1": float(window["abnormal_return"].iloc[1:].sum()),
                "pre_event_momentum_20d": pre_event_momentum,
                "beta_market": float(coefficients[1]),
                "beta_sector_orthogonal": float(coefficients[2]),
                "estimation_alpha_daily": float(coefficients[0]),
                "sector_on_market_alpha_daily": float(sector_coefficients[0]),
                "sector_on_market_beta": float(sector_coefficients[1]),
                "estimation_observations": len(estimation),
                "event_status": "ok",
            }
        )
    return pd.DataFrame(rows)


def calculate_post_earnings_drift(
    event_cars: pd.DataFrame,
    stock_prices: pd.DataFrame,
    index_prices: pd.DataFrame,
    security_master: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (20, 40, 60),
    start_offset: int = 2,
) -> pd.DataFrame:
    """Calculate post-announcement cumulative abnormal returns.

    The first drift observation is event session ``+2`` so the conventional
    ``[-1,+1]`` announcement window and the drift window do not overlap.  A
    20-session horizon therefore covers sessions ``[+2,+21]``.  Risk-model
    coefficients are those already estimated before each event by
    :func:`calculate_event_cars`; they are never re-estimated with post-event
    returns.
    """

    required_cars = [
        "company_name",
        "ticker",
        "report_year",
        "report_quarter",
        "event_session",
        "event_status",
        "beta_market",
        "beta_sector_orthogonal",
        "estimation_alpha_daily",
        "sector_on_market_alpha_daily",
        "sector_on_market_beta",
    ]
    require_columns(event_cars, required_cars, "event CAR estimates")
    require_columns(
        stock_prices,
        ["ticker", "trade_date", "close_adjusted"],
        "stock prices",
    )
    require_columns(index_prices, ["trade_date", "source_symbol", "close"], "indices")
    require_columns(
        security_master,
        ["company_name", "ticker", "sector_index"],
        "security master",
    )
    if start_offset < 0 or not horizons or any(horizon < 1 for horizon in horizons):
        raise ValueError("PEAD offsets and horizons must be positive")

    stock = stock_prices.copy()
    stock["trade_date"] = pd.to_datetime(
        stock["trade_date"], errors="raise"
    ).dt.normalize()
    stock = stock.sort_values(["ticker", "trade_date"])
    stock["stock_return"] = stock.groupby("ticker", observed=True)[
        "close_adjusted"
    ].pct_change()

    indices = index_prices.copy()
    indices["trade_date"] = pd.to_datetime(
        indices["trade_date"], errors="raise"
    ).dt.normalize()
    wide = indices.pivot_table(
        index="trade_date", columns="source_symbol", values="close", aggfunc="last"
    ).sort_index()
    returns = wide.pct_change(fill_method=None)
    master = security_master.set_index("ticker")

    rows: list[dict[str, object]] = []
    valid = event_cars.loc[event_cars["event_status"].eq("ok")].copy()
    for event in valid.sort_values("event_session").itertuples(index=False):
        ticker = str(event.ticker)
        ticker_prices = stock.loc[stock["ticker"].eq(ticker)].reset_index(drop=True)
        event_session = pd.Timestamp(event.event_session).normalize()
        positions = ticker_prices.index[
            ticker_prices["trade_date"].eq(event_session)
        ]
        if len(positions) != 1:
            raise DataContractError(
                f"Could not resolve one PEAD event session for {ticker}"
            )
        position = int(positions[0])
        sector = str(master.loc[ticker, "sector_index"])
        risk = returns[["XU100", sector]].rename(
            columns={"XU100": "market_return", sector: "sector_return"}
        )
        result: dict[str, object] = {
            "company_name": event.company_name,
            "ticker": ticker,
            "report_year": int(event.report_year),
            "report_quarter": int(event.report_quarter),
            "event_session": event_session,
            "pead_start_offset": start_offset,
        }
        for horizon in sorted(set(horizons)):
            left = position + start_offset
            right = left + horizon
            prefix = f"pead_{horizon}d"
            if right > len(ticker_prices):
                result[prefix] = np.nan
                result[f"{prefix}_end"] = pd.NaT
                result[f"{prefix}_status"] = "insufficient_forward_sessions"
                continue
            window = ticker_prices.iloc[left:right][
                ["trade_date", "stock_return"]
            ].copy()
            window = window.merge(
                risk,
                left_on="trade_date",
                right_index=True,
                how="left",
                validate="one_to_one",
            )
            sector_residual = window["sector_return"] - (
                float(event.sector_on_market_alpha_daily)
                + float(event.sector_on_market_beta) * window["market_return"]
            )
            expected = (
                float(event.estimation_alpha_daily)
                + float(event.beta_market) * window["market_return"]
                + float(event.beta_sector_orthogonal) * sector_residual
            )
            abnormal = window["stock_return"] - expected
            if len(window) != horizon or not np.isfinite(abnormal).all():
                result[prefix] = np.nan
                result[f"{prefix}_end"] = pd.NaT
                result[f"{prefix}_status"] = "incomplete_risk_return_window"
                continue
            result[prefix] = float(abnormal.sum())
            result[f"{prefix}_end"] = window["trade_date"].iloc[-1]
            result[f"{prefix}_status"] = "ok"
        rows.append(result)
    return pd.DataFrame(rows)


def _seasonal_calendar_design(dates: pd.Series) -> np.ndarray:
    """Return deterministic, known-in-advance weekly calendar regressors."""

    parsed = pd.to_datetime(dates, errors="raise").dt.normalize()
    day_number = (parsed - pd.Timestamp("2000-01-03")).dt.days.to_numpy(float)
    annual_phase = 2.0 * np.pi * day_number / 365.2425
    month = parsed.dt.month.to_numpy()
    day = parsed.dt.day.to_numpy()
    contains_november_11 = (
        (parsed.le(pd.to_datetime(parsed.dt.year.astype(str) + "-11-11")))
        & ((parsed + pd.Timedelta(days=6)).ge(
            pd.to_datetime(parsed.dt.year.astype(str) + "-11-11")
        ))
    ).to_numpy(float)
    november_campaign = (month == 11).astype(float)
    year_end = ((month == 12) | ((month == 1) & (day <= 7))).astype(float)
    return np.column_stack(
        [
            day_number,
            np.sin(annual_phase),
            np.cos(annual_phase),
            np.sin(2.0 * annual_phase),
            np.cos(2.0 * annual_phase),
            contains_november_11,
            november_campaign,
            year_end,
        ]
    )


def build_point_in_time_seasonal_expectations(
    company_forecasts: pd.DataFrame,
    sku_history: pd.DataFrame,
    *,
    min_history: int = 52,
    max_history: int = 104,
    ridge_alpha: float = 10.0,
) -> pd.DataFrame:
    """Fit a causal calendar-ridge expectation for each company-week.

    This is a parsimonious synthetic-expectation proxy, not analyst consensus.
    Each fit uses at most ``max_history`` realized company weeks whose explicit
    availability timestamp precedes the current forecast timestamp.  Revenue is
    modelled on ``log1p`` scale with trend, annual/semiannual Fourier terms, an
    11.11-week indicator, a November indicator, and a year-end indicator.
    """

    require_columns(
        company_forecasts,
        [
            "company_name",
            "week_start_date",
            "signal_generated_at",
            "forecast_revenue",
        ],
        "company forecasts",
    )
    require_columns(
        sku_history,
        ["company_name", "week_start_date", "total_revenue"],
        "SKU history",
    )
    if min_history < 3 or max_history < min_history or ridge_alpha <= 0:
        raise ValueError("Seasonal expectation parameters are invalid")

    forecasts = company_forecasts.copy()
    forecasts["week_start_date"] = pd.to_datetime(
        forecasts["week_start_date"], errors="raise"
    ).dt.normalize()
    if "target_period" in forecasts:
        forecasts["target_period"] = pd.to_datetime(
            forecasts["target_period"], errors="raise"
        ).dt.normalize()
    else:
        forecasts["target_period"] = forecasts["week_start_date"] + pd.Timedelta(
            days=7
        )
    forecasts["signal_generated_at"] = pd.to_datetime(
        forecasts["signal_generated_at"], errors="raise", utc=True
    )
    require_unique(
        forecasts,
        ["company_name", "week_start_date"],
        "company forecasts",
    )

    actual = sku_history.copy()
    actual["week_start_date"] = pd.to_datetime(
        actual["week_start_date"], errors="raise"
    ).dt.normalize()
    actual["total_revenue"] = pd.to_numeric(
        actual["total_revenue"], errors="coerce"
    ).clip(lower=0)
    actual = (
        actual.groupby(
            ["company_name", "week_start_date"], observed=True, sort=True
        )["total_revenue"]
        .sum(min_count=1)
        .rename("actual_company_revenue")
        .reset_index()
        .rename(columns={"week_start_date": "actual_week"})
    )
    local_available = actual["actual_week"] + pd.Timedelta(days=7, hours=2)
    actual["actual_available_at"] = local_available.dt.tz_localize(
        "Europe/Istanbul", ambiguous="raise", nonexistent="raise"
    ).dt.tz_convert("UTC")

    rows: list[dict[str, object]] = []
    for forecast in forecasts.sort_values(
        ["signal_generated_at", "company_name"]
    ).itertuples(index=False):
        history = actual.loc[
            actual["company_name"].eq(forecast.company_name)
            & actual["actual_available_at"].le(forecast.signal_generated_at)
            & actual["actual_company_revenue"].notna()
        ].sort_values("actual_week").tail(max_history)
        row: dict[str, object] = {
            "company_name": forecast.company_name,
            "week_start_date": forecast.week_start_date,
            "target_period": forecast.target_period,
            "signal_generated_at": forecast.signal_generated_at,
            "forecast_revenue": float(forecast.forecast_revenue),
            "seasonal_history_observations": len(history),
            "seasonal_model": "ridge_log_revenue_calendar_fourier",
        }
        if len(history) < min_history:
            row["seasonal_expected_revenue"] = np.nan
            row["synthetic_seasonal_surprise"] = np.nan
            row["seasonal_expectation_status"] = "insufficient_resolved_history"
            rows.append(row)
            continue
        model = make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))
        model.fit(
            _seasonal_calendar_design(history["actual_week"]),
            np.log1p(history["actual_company_revenue"].to_numpy(float)),
        )
        prediction_log = float(
            model.predict(
                _seasonal_calendar_design(pd.Series([forecast.target_period]))
            )[0]
        )
        expected = max(float(np.expm1(prediction_log)), 0.0)
        row["seasonal_expected_revenue"] = expected
        row["synthetic_seasonal_surprise"] = (
            float(forecast.forecast_revenue) - expected
        ) / max(expected, 1e-12)
        row["seasonal_expectation_status"] = "ok"
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["week_start_date", "company_name"], ignore_index=True
    )


def aggregate_seasonal_expectations(
    weekly_expectations: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate causal seasonal expectations to fiscal FYTD anomalies."""

    require_columns(
        weekly_expectations,
        [
            "company_name",
            "target_period",
            "forecast_revenue",
            "seasonal_expected_revenue",
            "seasonal_expectation_status",
        ],
        "weekly seasonal expectations",
    )
    weekly = weekly_expectations.loc[
        weekly_expectations["seasonal_expectation_status"].eq("ok")
    ].copy()
    period = assign_reporting_period(weekly["target_period"], weekly["company_name"])
    weekly = pd.concat([weekly.reset_index(drop=True), period.reset_index(drop=True)], axis=1)
    quarterly = (
        weekly.groupby(
            ["company_name", "report_year", "report_quarter"],
            observed=True,
            sort=True,
        )
        .agg(
            seasonal_forecast_revenue_quarter=("forecast_revenue", "sum"),
            seasonal_expected_revenue_quarter=("seasonal_expected_revenue", "sum"),
            seasonal_available_weeks=("target_period", "nunique"),
            seasonal_min_history=("seasonal_history_observations", "min"),
        )
        .reset_index()
        .sort_values(["company_name", "report_year", "report_quarter"])
    )
    quarterly["seasonal_forecast_revenue_fytd"] = quarterly.groupby(
        ["company_name", "report_year"], observed=True
    )["seasonal_forecast_revenue_quarter"].cumsum()
    quarterly["seasonal_expected_revenue_fytd"] = quarterly.groupby(
        ["company_name", "report_year"], observed=True
    )["seasonal_expected_revenue_quarter"].cumsum()
    quarterly["synthetic_seasonal_anomaly_fytd"] = _safe_log_ratio(
        quarterly["seasonal_forecast_revenue_fytd"],
        quarterly["seasonal_expected_revenue_fytd"],
    )
    return quarterly.reset_index(drop=True)


def grouped_rank_information_coefficients(
    panel: pd.DataFrame,
    signal_column: str,
    target_column: str,
    *,
    min_companies: int = 3,
) -> pd.DataFrame:
    require_columns(
        panel,
        ["report_year", "report_quarter", signal_column, target_column],
        "quarterly rank panel",
    )
    rows = []
    for keys, group in panel.groupby(
        ["report_year", "report_quarter"], observed=True, sort=True
    ):
        sample = group[[signal_column, target_column]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if (
            len(sample) < min_companies
            or sample[signal_column].nunique() < 2
            or sample[target_column].nunique() < 2
        ):
            continue
        rows.append(
            {
                "report_year": int(keys[0]),
                "report_quarter": int(keys[1]),
                "companies": len(sample),
                "spearman_ic": float(
                    spearmanr(sample[signal_column], sample[target_column]).statistic
                ),
            }
        )
    return pd.DataFrame(rows)


def grouped_rank_permutation_test(
    panel: pd.DataFrame,
    signal_column: str,
    target_column: str,
    *,
    simulations: int = 50_000,
    seed: int = 20_260_825,
    min_companies: int = 3,
) -> dict[str, float | int]:
    groups = []
    observed_ics = grouped_rank_information_coefficients(
        panel, signal_column, target_column, min_companies=min_companies
    )
    valid_keys = set(
        zip(
            observed_ics["report_year"],
            observed_ics["report_quarter"],
            strict=True,
        )
    )
    for keys, group in panel.groupby(
        ["report_year", "report_quarter"], observed=True, sort=True
    ):
        if keys not in valid_keys:
            continue
        sample = group[[signal_column, target_column]].dropna()
        signal_rank = sample[signal_column].rank(method="average").to_numpy(float)
        target_rank = sample[target_column].rank(method="average").to_numpy(float)
        signal_centered = signal_rank - signal_rank.mean()
        target_centered = target_rank - target_rank.mean()
        denominator = np.sqrt(
            np.sum(signal_centered**2) * np.sum(target_centered**2)
        )
        groups.append((signal_centered, target_centered, denominator))
    if not groups:
        return {
            "observed_mean_ic": np.nan,
            "periods": 0,
            "simulations": simulations,
            "p_two_sided": np.nan,
            "p_one_sided_positive": np.nan,
        }
    observed = float(observed_ics["spearman_ic"].mean())
    rng = np.random.default_rng(seed)
    null = np.zeros(simulations, dtype=float)
    for signal, target, denominator in groups:
        scores = np.empty(simulations, dtype=float)
        for draw in range(simulations):
            scores[draw] = float(signal @ target[rng.permutation(len(target))] / denominator)
        null += scores / len(groups)
    return {
        "observed_mean_ic": observed,
        "periods": len(groups),
        "simulations": simulations,
        "p_two_sided": float((1 + np.sum(np.abs(null) >= abs(observed))) / (simulations + 1)),
        "p_one_sided_positive": float((1 + np.sum(null >= observed)) / (simulations + 1)),
        "null_mean": float(null.mean()),
        "null_standard_deviation": float(null.std(ddof=1)),
    }


def fixed_effect_permutation_test(
    panel: pd.DataFrame,
    signal_column: str,
    target_column: str,
    *,
    simulations: int = 50_000,
    seed: int = 20_260_825,
) -> dict[str, float | int]:
    sample = panel[["company_name", signal_column, target_column]].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    sample["x"] = sample[signal_column] - sample.groupby(
        "company_name", observed=True
    )[signal_column].transform("mean")
    sample["y"] = sample[target_column] - sample.groupby(
        "company_name", observed=True
    )[target_column].transform("mean")
    denominator = float(np.sum(sample["x"] ** 2))
    if len(sample) < 8 or denominator <= 0:
        return {"observations": len(sample), "slope": np.nan, "p_two_sided": np.nan}
    slope = float(np.sum(sample["x"] * sample["y"]) / denominator)
    fitted = slope * sample["x"]
    within_r2 = 1.0 - float(np.sum((sample["y"] - fitted) ** 2)) / float(
        np.sum(sample["y"] ** 2)
    )
    company_indices = [
        group.index.to_numpy()
        for _, group in sample.groupby("company_name", observed=True, sort=True)
    ]
    y = sample["y"].to_numpy(float)
    x = sample["x"].to_numpy(float)
    index_positions = {index: position for position, index in enumerate(sample.index)}
    grouped_positions = [
        np.array([index_positions[index] for index in indices], dtype=int)
        for indices in company_indices
    ]
    rng = np.random.default_rng(seed)
    null = np.empty(simulations, dtype=float)
    for draw in range(simulations):
        permuted = y.copy()
        for positions in grouped_positions:
            permuted[positions] = y[positions][rng.permutation(len(positions))]
        null[draw] = float(x @ permuted / denominator)
    return {
        "observations": len(sample),
        "companies": int(sample["company_name"].nunique()),
        "slope": slope,
        "within_r2": within_r2,
        "spearman": float(spearmanr(sample["x"], sample["y"]).statistic),
        "simulations": simulations,
        "p_two_sided": float((1 + np.sum(np.abs(null) >= abs(slope))) / (simulations + 1)),
        "p_one_sided_positive": float((1 + np.sum(null >= slope)) / (simulations + 1)),
    }


def walk_forward_bayesian_panel(
    panel: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    *,
    min_train_periods: int = 4,
    min_train_observations: int = 18,
) -> pd.DataFrame:
    required = [
        "company_name",
        "report_year",
        "report_quarter",
        *feature_columns,
        target_column,
    ]
    require_columns(panel, required, "Bayesian quarterly panel")
    sample = panel[required].replace([np.inf, -np.inf], np.nan).dropna().copy()
    sample["period_index"] = sample["report_year"] * 4 + sample["report_quarter"]
    companies = sorted(sample["company_name"].unique())

    def design(frame: pd.DataFrame) -> np.ndarray:
        numeric = frame[feature_columns].to_numpy(float)
        dummies = pd.get_dummies(
            pd.Categorical(frame["company_name"], categories=companies),
            drop_first=True,
            dtype=float,
        ).to_numpy(float)
        return np.column_stack([numeric, dummies])

    rows = []
    periods = sorted(sample["period_index"].unique())
    for period in periods:
        train = sample.loc[sample["period_index"].lt(period)]
        test = sample.loc[sample["period_index"].eq(period)]
        if (
            train["period_index"].nunique() < min_train_periods
            or len(train) < min_train_observations
            or test.empty
        ):
            continue
        model = make_pipeline(StandardScaler(), BayesianRidge())
        model.fit(design(train), train[target_column].to_numpy(float))
        prediction = model.predict(design(test))
        for row, predicted in zip(test.itertuples(index=False), prediction, strict=True):
            rows.append(
                {
                    "company_name": row.company_name,
                    "report_year": int(row.report_year),
                    "report_quarter": int(row.report_quarter),
                    "actual": float(getattr(row, target_column)),
                    "prediction": float(predicted),
                    "zero_prediction": 0.0,
                    "train_observations": len(train),
                    "train_periods": int(train["period_index"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def evaluate_bayesian_predictions(predictions: pd.DataFrame) -> dict[str, float | int]:
    require_columns(
        predictions,
        [
            "report_year",
            "report_quarter",
            "actual",
            "prediction",
            "zero_prediction",
        ],
        "Bayesian predictions",
    )
    if predictions.empty:
        return {"observations": 0, "periods": 0}
    actual = predictions["actual"].to_numpy(float)
    predicted = predictions["prediction"].to_numpy(float)
    zero = predictions["zero_prediction"].to_numpy(float)
    error = actual - predicted
    zero_error = actual - zero
    weekly_loss = predictions.assign(
        loss_difference=np.abs(error) - np.abs(zero_error)
    ).groupby(["report_year", "report_quarter"], observed=True)[
        "loss_difference"
    ].mean()
    nonzero = weekly_loss.loc[weekly_loss.ne(0)].to_numpy(float)
    paired_p = (
        float(wilcoxon(nonzero, alternative="less").pvalue) if len(nonzero) else np.nan
    )
    denominator = float(np.sum(zero_error**2))
    return {
        "observations": len(predictions),
        "periods": int(
            predictions[["report_year", "report_quarter"]].drop_duplicates().shape[0]
        ),
        "mae": float(np.mean(np.abs(error))),
        "zero_mae": float(np.mean(np.abs(zero_error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "zero_rmse": float(np.sqrt(np.mean(zero_error**2))),
        "out_of_sample_r2_vs_zero": 1.0 - float(np.sum(error**2)) / denominator
        if denominator > 0
        else np.nan,
        "directional_accuracy": float(np.mean(np.sign(predicted) == np.sign(actual))),
        "period_mean_loss_difference": float(weekly_loss.mean()),
        "wilcoxon_loss_one_sided_p": paired_p,
    }


def compare_model_predictions(
    predictions: pd.DataFrame,
    *,
    baseline_model: str,
) -> pd.DataFrame:
    """Compare model absolute loss with a baseline on matched fiscal periods."""

    required = [
        "model",
        "company_name",
        "report_year",
        "report_quarter",
        "actual",
        "prediction",
    ]
    require_columns(predictions, required, "quarterly model predictions")
    keys = ["company_name", "report_year", "report_quarter"]
    baseline = predictions.loc[
        predictions["model"].eq(baseline_model), [*keys, "actual", "prediction"]
    ].rename(columns={"prediction": "baseline_prediction"})
    rows = []
    for model, candidate in predictions.groupby("model", observed=True, sort=True):
        if model == baseline_model:
            continue
        matched = candidate[[*keys, "actual", "prediction"]].merge(
            baseline,
            on=keys,
            how="inner",
            suffixes=("", "_baseline"),
            validate="one_to_one",
        )
        if matched.empty:
            continue
        if not np.allclose(matched["actual"], matched["actual_baseline"]):
            raise DataContractError("Incremental models have mismatched targets")
        matched["loss_difference"] = (
            (matched["actual"] - matched["prediction"]).abs()
            - (matched["actual"] - matched["baseline_prediction"]).abs()
        )
        period_loss = matched.groupby(
            ["report_year", "report_quarter"], observed=True
        )["loss_difference"].mean()
        nonzero = period_loss.loc[period_loss.ne(0)].to_numpy(float)
        p_value = (
            float(wilcoxon(nonzero, alternative="less").pvalue)
            if len(nonzero)
            else np.nan
        )
        rows.append(
            {
                "baseline_model": baseline_model,
                "model": model,
                "observations": len(matched),
                "periods": len(period_loss),
                "mean_absolute_loss_difference": float(
                    matched["loss_difference"].mean()
                ),
                "period_mean_loss_difference": float(period_loss.mean()),
                "positive_improvement_periods": int(period_loss.lt(0).sum()),
                "wilcoxon_improvement_one_sided_p": p_value,
            }
        )
    return pd.DataFrame(rows)
