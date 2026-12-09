"""Convert SKU forecasts into the company signal used by the return models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.equity_signal.aggregation import aggregate_sku_forecasts


def _correct_revenue(
    company: pd.DataFrame,
    forecast: pd.Series,
    *,
    maturity_days: int,
    correction_window: int,
    factor_bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Use only previously matured errors from the same issuer and forecast."""
    factors = np.ones(len(company), dtype=float)
    forecast_values = forecast.to_numpy(float)
    for _, group in company.groupby("company_name", observed=True, sort=False):
        history: list[tuple[pd.Timestamp, float]] = []
        for row in group.itertuples():
            eligible = [
                error for origin, error in history
                if origin + pd.Timedelta(days=maturity_days) <= row.week_start_date
            ]
            if len(eligible) >= correction_window:
                factors[row.Index] = float(np.clip(
                    np.exp(np.median(eligible[-correction_window:])), *factor_bounds
                ))
            if np.isfinite(row.actual_target_revenue):
                history.append((
                    row.week_start_date,
                    float(np.log((row.actual_target_revenue + 1.0) /
                                 (forecast_values[row.Index] + 1.0))),
                ))
    corrected = np.maximum(0.0, (forecast_values + 1.0) * factors - 1.0)
    return corrected, factors


def _four_week_revenue_mean(company: pd.DataFrame) -> np.ndarray:
    """Mean of one to four observed company weeks in the last 21 days."""
    result = np.empty(len(company), dtype=float)
    for _, group in company.groupby("company_name", observed=True, sort=False):
        past: list[tuple[pd.Timestamp, float]] = []
        for row in group.itertuples():
            past.append((row.week_start_date, float(row.current_revenue)))
            recent = [value for day, value in past if
                      row.week_start_date - pd.Timedelta(days=21) <= day <= row.week_start_date]
            result[row.Index] = float(np.mean(recent[-4:]))
    return result


def build_company_signals(
    sku_forecasts: pd.DataFrame,
    *,
    prediction_column: str = "prediction",
    baseline_column: str = "lag_qty_1w",
    maturity_days: int = 14,
    correction_window: int = 8,
    factor_bounds: tuple[float, float] = (0.65, 1.45),
) -> pd.DataFrame:
    """Aggregate origin-time priced demand and apply a causal revenue correction.

    The target for an origin is the following contiguous week's observed company
    e-commerce revenue. Its error enters the correction only after the stated
    maturity interval. The return target is never used here.
    """
    if maturity_days < 14 or correction_window < 1:
        raise ValueError("Demand errors must mature for at least fourteen days")
    if not 0 < factor_bounds[0] <= factor_bounds[1]:
        raise ValueError("Invalid correction bounds")
    company = aggregate_sku_forecasts(
        sku_forecasts,
        prediction_column=prediction_column,
        baseline_prediction_column=baseline_column,
    ).sort_values(["company_name", "week_start_date"], ignore_index=True)
    company["actual_target_revenue"] = company.groupby("company_name", observed=True)[
        "current_revenue"
    ].shift(-1)
    next_origin = company.groupby("company_name", observed=True)["week_start_date"].shift(-1)
    company.loc[
        next_origin.ne(company.week_start_date + pd.Timedelta(days=7)),
        "actual_target_revenue",
    ] = np.nan

    company["adaptive_forecast_revenue"], company["adaptive_factor"] = _correct_revenue(
        company, company.forecast_revenue, maturity_days=maturity_days,
        correction_window=correction_window, factor_bounds=factor_bounds,
    )
    company["fourweek_forecast_revenue"] = _four_week_revenue_mean(company)
    for name, forecast in (("lag1", company.baseline_revenue),
                           ("fourweek", company.fourweek_forecast_revenue)):
        company[f"{name}_corrected_revenue"], company[f"{name}_adaptive_factor"] = _correct_revenue(
            company, forecast, maturity_days=maturity_days,
            correction_window=correction_window, factor_bounds=factor_bounds,
        )
    denominator = company.baseline_revenue.replace(0, np.nan)
    company["p95_raw_signal"] = np.arcsinh(
        (company.forecast_revenue - company.baseline_revenue) / denominator
    ).clip(-5, 5)
    company["p95_adaptive_signal"] = np.arcsinh(
        (company.adaptive_forecast_revenue - company.baseline_revenue) / denominator
    ).clip(-5, 5)
    for name in ("lag1", "fourweek"):
        company[f"{name}_adaptive_signal"] = np.arcsinh(
            (company[f"{name}_corrected_revenue"] - company.baseline_revenue) / denominator
        ).clip(-5, 5)
    company["log_current_platform_revenue"] = np.log1p(company.current_revenue)
    lag_revenue = company.groupby("company_name", observed=True).current_revenue.shift(1)
    lag_date = company.groupby("company_name", observed=True).week_start_date.shift(1)
    company["log_lag1_platform_revenue"] = np.log1p(
        lag_revenue.where((company.week_start_date - lag_date).dt.days.eq(7))
    )
    company["log_current_platform_qty"] = np.log1p(company.current_quantity)
    lag4 = company.groupby("company_name", observed=True).current_quantity.shift(4)
    lag4_date = company.groupby("company_name", observed=True).week_start_date.shift(4)
    lag4 = lag4.where((company.week_start_date - lag4_date).dt.days.eq(28))
    company["platform_qty_growth4_asinh"] = np.arcsinh(
        (company.current_quantity - lag4) / lag4.replace(0, np.nan)
    ).clip(-5, 5)
    return company.sort_values(["week_start_date", "company_name"], ignore_index=True)
