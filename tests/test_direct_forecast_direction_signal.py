import numpy as np
import pandas as pd

from src.equity_signal.direct_signal import (
    construct_direct_forecast_signal,
    summarize_direct_forecast_signal,
)


def _panel() -> pd.DataFrame:
    rows = []
    dates = pd.date_range("2026-01-05", periods=4, freq="7D")
    forecasts = {"A": [100.0, 110.0, 99.0, 118.8], "B": [200.0, 180.0, 189.0, 170.1]}
    returns = {"A": [0.01, 0.03, -0.02, -0.01], "B": [-0.01, -0.02, 0.04, -0.03]}
    for ticker in ("A", "B"):
        for index, date in enumerate(dates):
            rows.append(
                {
                    "ticker": ticker,
                    "week_start_date": date,
                    "forecast_revenue": forecasts[ticker][index],
                    "forward_return": returns[ticker][index],
                    "risk_free_return": 0.001,
                }
            )
    return pd.DataFrame(rows)


def test_direct_signal_uses_only_the_preceding_company_forecast():
    result = construct_direct_forecast_signal(_panel())

    assert len(result) == 6
    first_a = result.loc[
        result["ticker"].eq("A") & result["week_start_date"].eq("2026-01-12")
    ].iloc[0]
    assert np.isclose(first_a["direct_forecast_change"], 0.10)
    assert bool(first_a["demand_up"])
    assert bool(first_a["stock_up"])
    assert bool(first_a["direction_match"])


def test_direct_signal_summary_reports_direction_table_and_company_results():
    panel = construct_direct_forecast_signal(_panel())
    summary, company, contingency = summarize_direct_forecast_signal(panel)

    row = summary.iloc[0]
    assert row["observations"] == 6
    assert row["direction_matches"] == 5
    assert np.isclose(row["directional_accuracy"], 5 / 6)
    assert set(company["ticker"]) == {"A", "B"}
    assert contingency[["stock_down", "stock_up"]].to_numpy().sum() == 6
