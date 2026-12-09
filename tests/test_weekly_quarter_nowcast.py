import numpy as np
import pandas as pd

from src.equity_signal.weekly_nowcast import (
    build_weekly_quarter_nowcast_revisions,
)


def _actuals(include_future_spike: bool = True) -> pd.DataFrame:
    dates = pd.date_range("2025-10-06", periods=20, freq="7D")
    values = np.linspace(90.0, 120.0, len(dates))
    if include_future_spike:
        values[-1] = 10_000.0
    return pd.DataFrame(
        {
            "company_name": "A",
            "week_start_date": dates,
            "total_revenue": values,
        }
    )


def _forecasts() -> pd.DataFrame:
    target = pd.to_datetime(["2026-01-12", "2026-01-19", "2026-01-26"])
    signal_local = target + pd.Timedelta(hours=2)
    return pd.DataFrame(
        {
            "company_name": "A",
            "week_start_date": target - pd.Timedelta(days=7),
            "target_period": target,
            "signal_generated_at": signal_local.tz_localize(
                "Europe/Istanbul"
            ).tz_convert("UTC"),
            "forecast_revenue": [130.0, 135.0, 140.0],
        }
    )


def test_weekly_quarter_nowcast_produces_same_period_revisions():
    result = build_weekly_quarter_nowcast_revisions(
        _forecasts(), _actuals(), min_history=6, max_history=12
    )

    assert result["quarter_nowcast_status"].eq("ok_hybrid_proxy").all()
    assert result["report_quarter"].eq(1).all()
    assert result["quarter_nowcast_revision_residual"].isna().sum() == 1
    assert np.allclose(
        result["quarter_nowcast_revision_residual"],
        result["quarter_nowcast_gap_change"],
        equal_nan=True,
    )


def test_future_actual_does_not_change_an_earlier_nowcast():
    with_future = build_weekly_quarter_nowcast_revisions(
        _forecasts(), _actuals(True), min_history=6, max_history=12
    )
    without_future = build_weekly_quarter_nowcast_revisions(
        _forecasts(), _actuals(False), min_history=6, max_history=12
    )

    columns = ["seasonal_quarter_nowcast", "proprietary_quarter_nowcast"]
    assert np.allclose(with_future[columns], without_future[columns])
