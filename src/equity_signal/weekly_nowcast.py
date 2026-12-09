"""Point-in-time weekly fiscal-quarter nowcast revision signals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.equity_signal.contracts import (
    DataContractError,
    require_columns,
    require_unique,
)
from src.equity_signal.event_study import (
    _seasonal_calendar_design,
    assign_reporting_period,
    fiscal_period_bounds,
)


def build_weekly_quarter_nowcast_revisions(
    company_forecasts: pd.DataFrame,
    company_actuals: pd.DataFrame,
    *,
    min_history: int = 52,
    max_history: int = 104,
    ridge_alpha: float = 10.0,
) -> pd.DataFrame:
    """Build a causal hybrid quarter nowcast and its weekly revision.

    The proprietary input is a one-week forecast, not a full remaining-quarter
    forecast. The quarter proxy combines resolved quarter-to-date actuals, the
    proprietary forecast for the next target week, and causal seasonal-ridge
    expectations for all later Mondays in the same fiscal quarter.
    """

    require_columns(
        company_forecasts,
        [
            "company_name",
            "week_start_date",
            "target_period",
            "signal_generated_at",
            "forecast_revenue",
        ],
        "weekly quarter-nowcast forecasts",
    )
    require_columns(
        company_actuals,
        ["company_name", "week_start_date", "total_revenue"],
        "weekly company actuals",
    )
    if min_history < 3 or max_history < min_history or ridge_alpha <= 0:
        raise ValueError("Quarter-nowcast seasonal parameters are invalid")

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
    forecasts["forecast_revenue"] = pd.to_numeric(
        forecasts["forecast_revenue"], errors="coerce"
    )
    require_unique(
        forecasts,
        ["company_name", "week_start_date"],
        "weekly quarter-nowcast forecasts",
    )
    if (
        not np.isfinite(forecasts["forecast_revenue"]).all()
        or forecasts["forecast_revenue"].le(0).any()
    ):
        raise DataContractError("forecast_revenue must be finite and positive")

    actual = company_actuals.copy()
    actual["week_start_date"] = pd.to_datetime(
        actual["week_start_date"], errors="raise"
    ).dt.normalize()
    actual["total_revenue"] = pd.to_numeric(
        actual["total_revenue"], errors="coerce"
    )
    require_unique(
        actual,
        ["company_name", "week_start_date"],
        "weekly company actuals",
    )
    if (
        not np.isfinite(actual["total_revenue"]).all()
        or actual["total_revenue"].lt(0).any()
    ):
        raise DataContractError("total_revenue must be finite and nonnegative")
    local_available = actual["week_start_date"] + pd.Timedelta(days=7, hours=2)
    actual["actual_available_at"] = local_available.dt.tz_localize(
        "Europe/Istanbul", ambiguous="raise", nonexistent="raise"
    ).dt.tz_convert("UTC")

    rows: list[dict[str, object]] = []
    ordered = forecasts.sort_values(["signal_generated_at", "company_name"])
    for forecast in ordered.itertuples(index=False):
        reporting = assign_reporting_period(
            pd.Series([forecast.target_period]),
            pd.Series([forecast.company_name]),
        ).iloc[0]
        report_year = int(reporting["report_year"])
        report_quarter = int(reporting["report_quarter"])
        quarter_start, quarter_end = fiscal_period_bounds(
            forecast.company_name, report_year, report_quarter
        )
        remaining_weeks = pd.date_range(
            quarter_start, quarter_end, freq="W-MON"
        )
        remaining_weeks = remaining_weeks[remaining_weeks >= forecast.target_period]

        eligible = actual.loc[
            actual["company_name"].eq(forecast.company_name)
            & actual["actual_available_at"].le(forecast.signal_generated_at)
        ].sort_values("week_start_date")
        history = eligible.tail(max_history)
        row: dict[str, object] = {
            "company_name": forecast.company_name,
            "week_start_date": forecast.week_start_date,
            "target_period": forecast.target_period,
            "signal_generated_at": forecast.signal_generated_at,
            "report_year": report_year,
            "report_quarter": report_quarter,
            "quarter_start": quarter_start,
            "quarter_end": quarter_end,
            "forecast_revenue": float(forecast.forecast_revenue),
            "seasonal_history_observations": len(history),
            "quarter_nowcast_method": (
                "resolved_qtd_plus_one_week_proprietary_plus_causal_seasonal_remainder"
            ),
        }
        if len(history) < min_history or forecast.target_period not in remaining_weeks:
            row["quarter_nowcast_status"] = "insufficient_history_or_invalid_target"
            rows.append(row)
            continue

        model = make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))
        model.fit(
            _seasonal_calendar_design(history["week_start_date"]),
            np.log1p(history["total_revenue"].to_numpy(float)),
        )
        seasonal_remainder = np.maximum(
            np.expm1(
                model.predict(
                    _seasonal_calendar_design(pd.Series(remaining_weeks))
                )
            ),
            0.0,
        )
        current_expected = float(seasonal_remainder[0])
        resolved_qtd = eligible.loc[
            eligible["week_start_date"].ge(quarter_start)
            & eligible["week_start_date"].lt(forecast.target_period),
            "total_revenue",
        ].sum()
        seasonal_nowcast = float(resolved_qtd + seasonal_remainder.sum())
        proprietary_nowcast = float(
            seasonal_nowcast + forecast.forecast_revenue - current_expected
        )
        if seasonal_nowcast <= 0 or proprietary_nowcast <= 0:
            row["quarter_nowcast_status"] = "nonpositive_nowcast"
            rows.append(row)
            continue
        row.update(
            {
                "resolved_quarter_to_date_revenue": float(resolved_qtd),
                "current_week_seasonal_expectation": current_expected,
                "future_seasonal_remainder_revenue": float(
                    seasonal_remainder[1:].sum()
                ),
                "seasonal_quarter_nowcast": seasonal_nowcast,
                "proprietary_quarter_nowcast": proprietary_nowcast,
                "quarter_nowcast_gap": float(
                    np.log(proprietary_nowcast / seasonal_nowcast)
                ),
                "remaining_quarter_weeks": len(remaining_weeks),
                "quarter_nowcast_status": "ok_hybrid_proxy",
            }
        )
        rows.append(row)

    output = pd.DataFrame(rows).sort_values(
        ["company_name", "week_start_date"], ignore_index=True
    )
    group = ["company_name", "report_year", "report_quarter"]
    previous_week = output.groupby(group, observed=True)["week_start_date"].shift(1)
    consecutive = output["week_start_date"].sub(previous_week).dt.days.eq(7)
    previous_proprietary = output.groupby(group, observed=True)[
        "proprietary_quarter_nowcast"
    ].shift(1)
    previous_seasonal = output.groupby(group, observed=True)[
        "seasonal_quarter_nowcast"
    ].shift(1)
    output["proprietary_quarter_nowcast_revision"] = np.where(
        consecutive,
        np.log(output["proprietary_quarter_nowcast"] / previous_proprietary),
        np.nan,
    )
    output["seasonal_quarter_nowcast_revision"] = np.where(
        consecutive,
        np.log(output["seasonal_quarter_nowcast"] / previous_seasonal),
        np.nan,
    )
    output["quarter_nowcast_revision_residual"] = (
        output["proprietary_quarter_nowcast_revision"]
        - output["seasonal_quarter_nowcast_revision"]
    )
    output["quarter_nowcast_gap_change"] = output.groupby(
        group, observed=True
    )["quarter_nowcast_gap"].diff()
    return output.sort_values(
        ["week_start_date", "company_name"], ignore_index=True
    )
