"""SKU-to-company aggregation using point-in-time economic weights."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.equity_signal.contracts import (
    DataContractError,
    require_columns,
    require_unique,
)


def _unit_price(
    frame: pd.DataFrame,
    price_column: str,
    current_revenue_column: str,
    current_quantity_column: str,
) -> pd.Series:
    if price_column in frame:
        price = pd.to_numeric(frame[price_column], errors="coerce")
    else:
        price = pd.Series(np.nan, index=frame.index, dtype=float)
    current_revenue = pd.to_numeric(frame[current_revenue_column], errors="coerce")
    current_quantity = pd.to_numeric(frame[current_quantity_column], errors="coerce")
    realized_unit_revenue = current_revenue / current_quantity.where(
        current_quantity > 0
    )
    price = price.where(price > 0).fillna(realized_unit_revenue.where(realized_unit_revenue > 0))

    company_week_median = price.groupby(
        [frame["company_name"], frame["week_start_date"]], observed=True
    ).transform("median")
    company_median = price.groupby(frame["company_name"], observed=True).transform(
        "median"
    )
    price = price.fillna(company_week_median).fillna(company_median)
    if price.isna().any() or (price <= 0).any():
        raise DataContractError(
            "A positive point-in-time price proxy could not be assigned to every SKU"
        )
    return price.astype(float)


def aggregate_sku_forecasts(
    forecasts: pd.DataFrame,
    prediction_column: str,
    baseline_prediction_column: str,
    *,
    date_column: str = "week_start_date",
    company_column: str = "company_name",
    sku_column: str = "sku",
    price_column: str = "weighted_weekly_price",
    current_revenue_column: str = "total_revenue",
    current_quantity_column: str = "total_quantity",
    target_offset_days: int = 7,
    signal_offset_days: int = 7,
    signal_hour_local: int = 2,
    signal_timezone: str = "Europe/Istanbul",
) -> pd.DataFrame:
    """Convert quantity forecasts to company revenue forecasts and aggregate.

    Forecasts are converted to money once and then summed.  Historical revenue
    weights must not be applied again after this conversion.
    """

    required = [
        sku_column,
        company_column,
        date_column,
        prediction_column,
        baseline_prediction_column,
        current_revenue_column,
        current_quantity_column,
    ]
    require_columns(forecasts, required, "SKU forecasts")
    require_unique(forecasts, [company_column, sku_column, date_column], "SKU forecasts")
    data = forecasts.copy()
    data[date_column] = pd.to_datetime(data[date_column], errors="raise").dt.normalize()
    # Internal helper expects canonical names while accepting configurable inputs.
    canonical = data.rename(
        columns={company_column: "company_name", date_column: "week_start_date"}
    )
    price = _unit_price(
        canonical,
        price_column,
        current_revenue_column,
        current_quantity_column,
    )
    alternative_quantity = pd.to_numeric(data[prediction_column], errors="coerce")
    baseline_quantity = pd.to_numeric(
        data[baseline_prediction_column], errors="coerce"
    )
    if (
        alternative_quantity.isna().any()
        or baseline_quantity.isna().any()
        or (alternative_quantity < 0).any()
        or (baseline_quantity < 0).any()
    ):
        raise DataContractError("Forecast quantities must be finite and nonnegative")
    data["_unit_price"] = price.to_numpy()
    data["_alternative_revenue"] = alternative_quantity * data["_unit_price"]
    data["_baseline_revenue"] = baseline_quantity * data["_unit_price"]
    data["_priced"] = data["_unit_price"].notna().astype(int)

    output = (
        data.groupby([company_column, date_column], observed=True, sort=True)
        .agg(
            forecast_revenue=("_alternative_revenue", "sum"),
            baseline_revenue=("_baseline_revenue", "sum"),
            current_revenue=(current_revenue_column, "sum"),
            current_quantity=(current_quantity_column, "sum"),
            forecast_sku_count=(sku_column, "nunique"),
            priced_sku_count=("_priced", "sum"),
        )
        .reset_index()
    )
    output["price_coverage"] = (
        output["priced_sku_count"] / output["forecast_sku_count"].clip(lower=1)
    )
    output["target_period"] = output[date_column] + pd.Timedelta(
        days=target_offset_days
    )
    local = (
        output[date_column]
        + pd.Timedelta(days=signal_offset_days)
        + pd.Timedelta(hours=signal_hour_local)
    )
    output["signal_generated_at"] = local.dt.tz_localize(
        signal_timezone, ambiguous="raise", nonexistent="raise"
    ).dt.tz_convert("UTC")
    return output.sort_values([date_column, company_column], ignore_index=True)
