"""Company-level demand growth, surprise, and revision signals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.equity_signal.contracts import (
    DataContractError,
    require_columns,
    require_unique,
)


def _past_robust_scale(values: pd.Series, window: int, min_history: int) -> pd.Series:
    shifted = values.shift(1)

    def robust_scale(sample: pd.Series) -> float:
        median = sample.median()
        mad = (sample - median).abs().median()
        scale = 1.4826 * mad
        if not np.isfinite(scale) or scale <= 1e-9:
            scale = sample.std(ddof=1)
        return float(scale) if np.isfinite(scale) and scale > 1e-9 else np.nan

    return shifted.rolling(window, min_periods=min_history).apply(
        robust_scale, raw=False
    )


def construct_demand_signals(
    company_forecasts: pd.DataFrame,
    *,
    company_column: str = "company_name",
    date_column: str = "week_start_date",
    forecast_column: str = "forecast_revenue",
    baseline_column: str = "baseline_revenue",
    current_revenue_column: str = "current_revenue",
    rolling_window: int = 26,
    min_history: int = 8,
    winsor_limit: float = 5.0,
) -> pd.DataFrame:
    required = [
        company_column,
        date_column,
        "target_period",
        "signal_generated_at",
        forecast_column,
        baseline_column,
        current_revenue_column,
    ]
    require_columns(company_forecasts, required, "company forecasts")
    require_unique(company_forecasts, [company_column, date_column], "company forecasts")
    if rolling_window < min_history or min_history < 2:
        raise ValueError("Signal normalization windows are invalid")
    data = company_forecasts.copy().sort_values(
        [company_column, date_column], ignore_index=True
    )
    forecast = pd.to_numeric(data[forecast_column], errors="coerce")
    baseline = pd.to_numeric(data[baseline_column], errors="coerce")
    current = pd.to_numeric(data[current_revenue_column], errors="coerce")
    if forecast.isna().any() or baseline.isna().any() or current.isna().any():
        raise DataContractError("Company revenue forecasts contain nonnumeric values")

    data["predicted_demand_growth"] = forecast / current.replace(0, np.nan) - 1.0
    data["forecast_surprise_raw"] = (
        forecast - baseline
    ) / baseline.replace(0, np.nan)
    data["surprise_scale_pit"] = data.groupby(
        company_column, observed=True
    )["forecast_surprise_raw"].transform(
        lambda values: _past_robust_scale(values, rolling_window, min_history)
    )
    data["forecast_surprise_z"] = (
        data["forecast_surprise_raw"] / data["surprise_scale_pit"]
    ).clip(-winsor_limit, winsor_limit)

    # A revision is valid only if multiple forecast vintages refer to the same
    # target period. One-step weekly forecasts ordinarily have no such rows.
    vintage_sorted = data.sort_values(
        [company_column, "target_period", date_column]
    )
    vintage_sorted["forecast_revision"] = vintage_sorted.groupby(
        [company_column, "target_period"], observed=True
    )[forecast_column].diff()
    data = data.merge(
        vintage_sorted[[company_column, date_column, "forecast_revision"]],
        on=[company_column, date_column],
        how="left",
        validate="one_to_one",
    )

    for source in (
        "predicted_demand_growth",
        "forecast_surprise_raw",
        "forecast_surprise_z",
        "forecast_revision",
    ):
        data[f"{source}_rank"] = data.groupby(date_column, observed=True)[
            source
        ].rank(method="average", pct=True)
    return data.sort_values([date_column, company_column], ignore_index=True)
