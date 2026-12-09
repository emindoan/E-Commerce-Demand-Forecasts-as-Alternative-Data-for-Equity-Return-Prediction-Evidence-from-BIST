"""Point-in-time public expectation proxies for demand-to-equity signals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.equity_signal.contracts import require_columns, require_unique
from src.equity_signal.event_study import assign_reporting_period


def _safe_log_ratio(current: pd.Series, previous: pd.Series) -> pd.Series:
    current_values = pd.to_numeric(current, errors="coerce")
    previous_values = pd.to_numeric(previous, errors="coerce")
    valid = current_values.gt(0) & previous_values.gt(0)
    output = pd.Series(np.nan, index=current.index, dtype=float)
    output.loc[valid] = np.log(
        current_values.loc[valid] / previous_values.loc[valid]
    )
    return output


def _campaign_columns(frame: pd.DataFrame) -> list[str]:
    next_week_flags = [
        column
        for column in frame.columns
        if column.startswith("next_week_has_") and "camp" in column
    ]
    if next_week_flags:
        return sorted(next_week_flags)
    if "fe_next_week_campaign_count" in frame.columns:
        return ["fe_next_week_campaign_count"]
    raise ValueError("No next-week campaign columns were found")


def build_company_week_campaign_intensity(
    sku_features: pd.DataFrame,
    *,
    company_column: str = "company_name",
    date_column: str = "week_start_date",
    sku_column: str = "sku",
) -> pd.DataFrame:
    """Aggregate known next-week campaign flags to company-week intensity."""

    require_columns(
        sku_features,
        [company_column, date_column, sku_column],
        "SKU campaign features",
    )
    columns = _campaign_columns(sku_features)
    data = sku_features[[company_column, date_column, sku_column, *columns]].copy()
    data[date_column] = pd.to_datetime(
        data[date_column], errors="raise"
    ).dt.normalize()
    campaign_count = (
        data[columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1)
    )
    data["_planned_campaign_sku"] = campaign_count.gt(0).astype(float)
    data["_planned_campaign_count"] = campaign_count
    output = (
        data.groupby([company_column, date_column], observed=True, sort=True)
        .agg(
            campaign_sku_count=(sku_column, "nunique"),
            planned_campaign_sku_count=("_planned_campaign_sku", "sum"),
            mean_planned_campaign_count=("_planned_campaign_count", "mean"),
            max_planned_campaign_count=("_planned_campaign_count", "max"),
        )
        .reset_index()
    )
    output["planned_campaign_sku_share"] = (
        output["planned_campaign_sku_count"]
        / output["campaign_sku_count"].replace(0, np.nan)
    )
    output["campaign_columns_used"] = ",".join(columns)
    require_unique(
        output,
        [company_column, date_column],
        "company-week campaign intensity",
    )
    return output


def attach_latest_retail_macro_benchmark(
    company_weeks: pd.DataFrame,
    retail_releases: pd.DataFrame,
    *,
    signal_timestamp_column: str = "signal_generated_at",
) -> pd.DataFrame:
    """Attach the latest officially released retail-volume YoY benchmark."""

    require_columns(
        company_weeks,
        [signal_timestamp_column],
        "company-week expectation panel",
    )
    require_columns(
        retail_releases,
        [
            "observation_period",
            "retail_volume_growth_yoy_pct",
            "release_at_local",
        ],
        "TUIK retail releases",
    )
    data = company_weeks.copy()
    data["_row_order"] = np.arange(len(data))
    data["_signal_at_utc"] = pd.to_datetime(
        data[signal_timestamp_column], errors="raise", utc=True
    )
    releases = retail_releases.copy()
    releases["_release_at_utc"] = pd.to_datetime(
        releases["release_at_local"], errors="raise", utc=True
    )
    growth = pd.to_numeric(
        releases["retail_volume_growth_yoy_pct"], errors="coerce"
    )
    releases["public_macro_retail_growth_yoy_log"] = np.log1p(growth / 100.0)
    releases = releases.rename(
        columns={
            "observation_period": "public_macro_retail_latest_observation",
            "_release_at_utc": "public_macro_retail_release_at_utc",
        }
    )[
        [
            "public_macro_retail_latest_observation",
            "public_macro_retail_release_at_utc",
            "public_macro_retail_growth_yoy_log",
        ]
    ].dropna(subset=["public_macro_retail_release_at_utc"])
    releases = releases.sort_values("public_macro_retail_release_at_utc")
    joined = pd.merge_asof(
        data.sort_values("_signal_at_utc"),
        releases,
        left_on="_signal_at_utc",
        right_on="public_macro_retail_release_at_utc",
        direction="backward",
    )
    joined["public_macro_benchmark_status"] = np.where(
        joined["public_macro_retail_growth_yoy_log"].notna(),
        "latest_official_retail_release_known_before_signal",
        "no_official_retail_release_known_before_signal",
    )
    return joined.sort_values("_row_order").drop(
        columns=["_row_order", "_signal_at_utc"]
    )


def construct_public_residual_demand_signal(
    company_weeks: pd.DataFrame,
    sku_features: pd.DataFrame,
    retail_releases: pd.DataFrame,
    *,
    forecast_column: str = "forecast_revenue",
    seasonal_expected_column: str = "seasonal_expected_revenue",
    company_column: str = "company_name",
    date_column: str = "week_start_date",
    target_date_column: str = "target_period",
    signal_timestamp_column: str = "signal_generated_at",
    campaign_threshold: float = 0.25,
    min_campaign_history: int = 8,
    max_campaign_history: int = 104,
    lower_log_adjustment: float = -0.50,
    upper_log_adjustment: float = 0.50,
) -> pd.DataFrame:
    """Build forecast-minus-public-expectation residual demand surprise.

    The public expectation proxy is:

    ``seasonal expected revenue * campaign-regime adjustment * latest public macro``.

    Campaign adjustment is estimated walk-forward from resolved prior target
    weeks only.  Analyst consensus is not imputed; the output carries an
    explicit unavailable status so it cannot be mistaken for a hidden input.
    """

    required = [
        company_column,
        date_column,
        target_date_column,
        signal_timestamp_column,
        forecast_column,
        seasonal_expected_column,
    ]
    require_columns(company_weeks, required, "company-week public expectation panel")
    require_columns(
        sku_features,
        [company_column, date_column, "total_revenue"],
        "SKU public expectation features",
    )
    require_unique(
        company_weeks,
        [company_column, date_column],
        "company-week public expectation panel",
    )
    if not 0 <= campaign_threshold <= 1:
        raise ValueError("campaign_threshold must be in [0, 1]")
    if min_campaign_history < 1 or max_campaign_history < min_campaign_history:
        raise ValueError("Campaign history windows are invalid")
    if lower_log_adjustment > upper_log_adjustment:
        raise ValueError("Campaign adjustment bounds are invalid")

    data = company_weeks.copy()
    data[date_column] = pd.to_datetime(data[date_column], errors="raise").dt.normalize()
    data[target_date_column] = pd.to_datetime(
        data[target_date_column], errors="raise"
    ).dt.normalize()
    data[signal_timestamp_column] = pd.to_datetime(
        data[signal_timestamp_column], errors="raise", utc=True
    )

    sku = sku_features.copy()
    sku[date_column] = pd.to_datetime(sku[date_column], errors="raise").dt.normalize()
    sku["total_revenue"] = pd.to_numeric(sku["total_revenue"], errors="coerce").clip(
        lower=0
    )
    actuals = (
        sku.groupby([company_column, date_column], observed=True, sort=True)[
            "total_revenue"
        ]
        .sum(min_count=1)
        .rename("realized_target_revenue")
        .reset_index()
        .rename(columns={date_column: target_date_column})
    )
    data = data.drop(
        columns=["realized_target_revenue", "target_actual_available_at"],
        errors="ignore",
    )
    data = data.merge(
        actuals,
        on=[company_column, target_date_column],
        how="left",
        validate="many_to_one",
    )
    target_available_local = data[target_date_column] + pd.Timedelta(days=7, hours=2)
    data["target_actual_available_at"] = target_available_local.dt.tz_localize(
        "Europe/Istanbul", ambiguous="raise", nonexistent="raise"
    ).dt.tz_convert("UTC")

    campaign = build_company_week_campaign_intensity(
        sku,
        company_column=company_column,
        date_column=date_column,
    )
    data = data.merge(
        campaign,
        on=[company_column, date_column],
        how="left",
        validate="many_to_one",
    )
    data["planned_campaign_sku_share"] = data["planned_campaign_sku_share"].fillna(0.0)
    data["campaign_regime"] = np.where(
        data["planned_campaign_sku_share"].ge(campaign_threshold),
        "high_planned_campaign_intensity",
        "low_planned_campaign_intensity",
    )

    data = attach_latest_retail_macro_benchmark(
        data,
        retail_releases,
        signal_timestamp_column=signal_timestamp_column,
    )
    seasonal = pd.to_numeric(data[seasonal_expected_column], errors="coerce")
    realized = pd.to_numeric(data["realized_target_revenue"], errors="coerce")
    data["_resolved_log_seasonal_error"] = np.log(realized / seasonal).where(
        realized.gt(0) & seasonal.gt(0)
    )

    log_adjustment = pd.Series(np.nan, index=data.index, dtype=float)
    observations = pd.Series(0, index=data.index, dtype=int)
    source = pd.Series("unavailable", index=data.index, dtype=object)
    sorted_data = data.sort_values([signal_timestamp_column, company_column])
    for index, row in sorted_data.iterrows():
        eligible = sorted_data.loc[
            sorted_data[company_column].eq(row[company_column])
            & sorted_data["target_actual_available_at"].le(row[signal_timestamp_column])
            & sorted_data["_resolved_log_seasonal_error"].notna()
        ].sort_values("target_actual_available_at")
        same_regime = eligible.loc[eligible["campaign_regime"].eq(row["campaign_regime"])]
        if len(same_regime) >= min_campaign_history:
            sample = same_regime.tail(max_campaign_history)
            source.loc[index] = "company_campaign_regime_median"
        elif len(eligible) >= min_campaign_history:
            sample = eligible.tail(max_campaign_history)
            source.loc[index] = "company_all_campaign_regimes_median"
        else:
            global_eligible = sorted_data.loc[
                sorted_data["target_actual_available_at"].le(row[signal_timestamp_column])
                & sorted_data["_resolved_log_seasonal_error"].notna()
            ].sort_values("target_actual_available_at")
            global_same = global_eligible.loc[
                global_eligible["campaign_regime"].eq(row["campaign_regime"])
            ]
            if len(global_same) >= min_campaign_history:
                sample = global_same.tail(max_campaign_history)
                source.loc[index] = "global_campaign_regime_median"
            elif len(global_eligible) >= min_campaign_history:
                sample = global_eligible.tail(max_campaign_history)
                source.loc[index] = "global_all_campaign_regimes_median"
            else:
                sample = pd.DataFrame()
        if sample.empty:
            log_adjustment.loc[index] = 0.0
            source.loc[index] = "neutral_no_sufficient_resolved_history"
            continue
        median = float(sample["_resolved_log_seasonal_error"].median())
        log_adjustment.loc[index] = float(
            np.clip(median, lower_log_adjustment, upper_log_adjustment)
        )
        observations.loc[index] = len(sample)

    data["campaign_expected_log_adjustment"] = log_adjustment
    data["campaign_expected_adjustment_factor"] = np.exp(log_adjustment)
    data["campaign_adjustment_observations"] = observations
    data["campaign_adjustment_source"] = source
    macro = pd.to_numeric(data["public_macro_retail_growth_yoy_log"], errors="coerce")
    data["public_expected_revenue"] = seasonal * np.exp(log_adjustment + macro)
    forecast = pd.to_numeric(data[forecast_column], errors="coerce")
    data["proprietary_residual_demand_surprise"] = _safe_log_ratio(
        forecast, data["public_expected_revenue"]
    )
    data["proprietary_residual_demand_surprise_rank"] = data.groupby(
        date_column, observed=True
    )["proprietary_residual_demand_surprise"].rank(method="average", pct=True)
    data["analyst_consensus_revenue"] = np.nan
    data["analyst_consensus_status"] = (
        "unavailable_external_point_in_time_consensus_feed_required"
    )
    data["public_residual_signal_status"] = np.where(
        data["proprietary_residual_demand_surprise"].notna(),
        "ok_seasonal_campaign_macro_no_analyst_consensus",
        "missing_public_expectation_component",
    )
    return data.drop(columns=["_resolved_log_seasonal_error"]).sort_values(
        [date_column, company_column], ignore_index=True
    )


def aggregate_public_residual_expectations(
    weekly_expectations: pd.DataFrame,
    *,
    company_column: str = "company_name",
    target_date_column: str = "target_period",
    forecast_column: str = "forecast_revenue",
) -> pd.DataFrame:
    """Aggregate weekly public expectation proxies to fiscal FYTD anomalies."""

    require_columns(
        weekly_expectations,
        [
            company_column,
            target_date_column,
            forecast_column,
            "public_expected_revenue",
            "public_residual_signal_status",
            "campaign_adjustment_observations",
        ],
        "weekly public residual expectations",
    )
    weekly = weekly_expectations.loc[
        weekly_expectations["public_residual_signal_status"].eq(
            "ok_seasonal_campaign_macro_no_analyst_consensus"
        )
    ].copy()
    period = assign_reporting_period(weekly[target_date_column], weekly[company_column])
    weekly = pd.concat([weekly.reset_index(drop=True), period.reset_index(drop=True)], axis=1)
    quarterly = (
        weekly.groupby(
            [company_column, "report_year", "report_quarter"],
            observed=True,
            sort=True,
        )
        .agg(
            public_residual_forecast_revenue_quarter=(forecast_column, "sum"),
            public_expected_revenue_quarter=("public_expected_revenue", "sum"),
            public_residual_available_weeks=(target_date_column, "nunique"),
            public_residual_min_campaign_history=(
                "campaign_adjustment_observations",
                "min",
            ),
            public_residual_mean_campaign_factor=(
                "campaign_expected_adjustment_factor",
                "mean",
            ),
            public_residual_mean_campaign_share=(
                "planned_campaign_sku_share",
                "mean",
            ),
        )
        .reset_index()
        .sort_values([company_column, "report_year", "report_quarter"])
    )
    quarterly["public_residual_forecast_revenue_fytd"] = quarterly.groupby(
        [company_column, "report_year"], observed=True
    )["public_residual_forecast_revenue_quarter"].cumsum()
    quarterly["public_expected_revenue_fytd"] = quarterly.groupby(
        [company_column, "report_year"], observed=True
    )["public_expected_revenue_quarter"].cumsum()
    quarterly["proprietary_residual_demand_anomaly_fytd"] = _safe_log_ratio(
        quarterly["public_residual_forecast_revenue_fytd"],
        quarterly["public_expected_revenue_fytd"],
    )
    quarterly["public_expectation_components"] = (
        "seasonal_transition_or_ridge + campaign_regime_median + latest_TUIK_retail"
    )
    quarterly["analyst_consensus_status"] = (
        "unavailable_external_point_in_time_consensus_feed_required"
    )
    return quarterly.reset_index(drop=True)
