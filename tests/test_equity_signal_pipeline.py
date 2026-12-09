import numpy as np
import pandas as pd

from src.equity_signal.aggregation import aggregate_sku_forecasts
from src.equity_signal.market import align_forward_returns
from src.equity_signal.pipeline import EquitySignalPipeline
from src.equity_signal.portfolio import (
    backtest_binary_long_cash,
    backtest_long_short,
    construct_binary_long_cash_positions,
    construct_rank_weights,
)
from src.equity_signal.signals import construct_demand_signals
from src.equity_signal.statistics import (
    fama_macbeth_regression,
    summarize_information_coefficients,
    weekly_information_coefficients,
)
from src.equity_signal.walk_forward import expanding_walk_forward_folds


def _sku_forecasts(weeks=12):
    rows = []
    for week in pd.date_range("2026-01-05", periods=weeks, freq="7D"):
        for company_index, company in enumerate(("A", "B", "C"), start=1):
            for sku_index in range(2):
                current = 10.0 + company_index + sku_index
                rows.append(
                    {
                        "sku": f"{company}-{sku_index}",
                        "company_name": company,
                        "week_start_date": week,
                        "total_quantity": current,
                        "total_revenue": current * 10.0,
                        "weighted_weekly_price": 10.0,
                        "prediction_alt": current * (1 + 0.02 * company_index),
                        "prediction_base": current,
                    }
                )
    return pd.DataFrame(rows)


def test_revenue_aggregation_and_past_only_signal_scale():
    company = aggregate_sku_forecasts(
        _sku_forecasts(),
        "prediction_alt",
        "prediction_base",
        signal_offset_days=7,
    )
    signals = construct_demand_signals(
        company, rolling_window=8, min_history=4
    )

    first_a = company.loc[company["company_name"] == "A"].iloc[0]
    assert np.isclose(first_a["forecast_revenue"], (11 * 1.02 + 12 * 1.02) * 10)
    assert signals.groupby("week_start_date").size().eq(3).all()
    # Four historical observations are required and the current row is shifted out.
    a = signals.loc[signals["company_name"] == "A"].reset_index(drop=True)
    assert a.loc[:3, "surprise_scale_pit"].isna().all()


def test_open_to_fifth_session_close_alignment():
    company = aggregate_sku_forecasts(
        _sku_forecasts(weeks=1), "prediction_alt", "prediction_base"
    )
    signals = construct_demand_signals(company, rolling_window=4, min_history=2)
    master = pd.DataFrame(
        {
            "company_name": ["A", "B", "C"],
            "ticker": ["AA", "BB", "CC"],
            "sector": ["s1", "s1", "s2"],
            "exchange_timezone": ["Europe/Istanbul"] * 3,
            "market_open_time": ["10:00"] * 3,
            "effective_from": ["2020-01-01"] * 3,
            "effective_to": [None] * 3,
        }
    )
    dates = pd.date_range("2026-01-12", periods=5, freq="B")
    prices = pd.DataFrame(
        [
            {
                "ticker": ticker,
                "trade_date": date,
                "open_adjusted": 100.0,
                "close_adjusted": 100.0 + index,
            }
            for ticker in ("AA", "BB", "CC")
            for index, date in enumerate(dates)
        ]
    )
    aligned = align_forward_returns(signals, prices, master, holding_sessions=5)

    assert aligned["entry_date"].eq(pd.Timestamp("2026-01-12")).all()
    assert aligned["exit_date"].eq(pd.Timestamp("2026-01-16")).all()
    assert np.allclose(aligned["forward_return"], 0.04)


def test_ic_fama_macbeth_and_portfolio_are_runnable():
    rows = []
    for date_index, date in enumerate(pd.date_range("2026-01-05", periods=10, freq="7D")):
        for company_index, ticker in enumerate(("A", "B", "C", "D", "E")):
            signal = company_index - 2
            rows.append(
                {
                    "week_start_date": date,
                    "entry_date": date,
                    "exit_date": date + pd.Timedelta(days=4),
                    "ticker": ticker,
                    "sector": "one",
                    "signal": signal,
                    "forward_return": 0.01 * signal + 0.0001 * date_index,
                }
            )
    panel = pd.DataFrame(rows)
    ic = weekly_information_coefficients(panel, "signal")
    summary = summarize_information_coefficients(ic)
    coefficients, fm = fama_macbeth_regression(
        panel, "signal", sector_column=None
    )
    weights = construct_rank_weights(panel, "signal")
    returns, metrics = backtest_long_short(weights, transaction_cost_bps=0, annual_borrow_bps=0)

    assert np.allclose(ic["spearman_ic"], 1.0)
    assert np.isclose(
        summary.loc[summary["metric"] == "spearman_ic", "mean"].iloc[0], 1.0
    )
    assert len(coefficients) == 10
    assert fm.loc[fm["coefficient"] == "signal", "mean"].iloc[0] > 0
    assert (returns["net_return"] > 0).all()
    assert metrics["sharpe"].notna().all()


def test_binary_long_cash_uses_fixed_slots_and_cash_opportunity_cost():
    rows = []
    dates = pd.date_range("2026-01-05", periods=2, freq="7D")
    signals = ((1.0, -1.0, 2.0), (-1.0, 1.0, 2.0))
    stock_returns = ((0.03, -0.02, 0.00), (0.01, 0.04, -0.01))
    for date_index, date in enumerate(dates):
        for ticker_index, ticker in enumerate(("A", "B", "C")):
            rows.append(
                {
                    "week_start_date": date,
                    "entry_date": date + pd.Timedelta(days=7),
                    "exit_date": date + pd.Timedelta(days=11),
                    "ticker": ticker,
                    "signal": signals[date_index][ticker_index],
                    "forward_return": stock_returns[date_index][ticker_index],
                    "market_return": 0.02,
                    "risk_free_return": 0.001,
                }
            )
    panel = pd.DataFrame(rows)

    positions = construct_binary_long_cash_positions(panel, "signal")
    returns, metrics = backtest_binary_long_cash(
        positions, transaction_cost_bps=0
    )

    first = positions.loc[positions["week_start_date"].eq(dates[0])]
    assert np.allclose(first["stock_weight"], [1 / 3, 0, 1 / 3])
    assert np.isclose(first["cash_weight"].iloc[0], 1 / 3)
    assert np.isclose(returns.loc[0, "gross_return"], 0.03 / 3 + 0.001 / 3)
    assert np.isclose(returns.loc[0, "turnover"], 2 / 3)
    assert np.isclose(returns.loc[1, "turnover"], 1 / 3)
    assert metrics.loc[0, "active_company_observations"] == 4
    assert np.isclose(metrics.loc[0, "active_company_rate"], 4 / 6)


def test_walk_forward_gap_and_embargo():
    dates = pd.Series(pd.date_range("2024-01-01", periods=20, freq="7D"))
    folds = expanding_walk_forward_folds(
        dates,
        min_train_periods=8,
        test_periods=4,
        gap_periods=1,
        embargo_periods=1,
    )
    assert folds[0].train_end < folds[0].test_start
    assert len(folds[0].train_indices) == 8
    assert len(folds[0].test_indices) == 4


def test_end_to_end_pipeline_writes_research_artifacts(tmp_path):
    forecasts = _sku_forecasts(weeks=12)
    forecasts_path = tmp_path / "forecasts.parquet"
    forecasts.to_parquet(forecasts_path, index=False)
    master = pd.DataFrame(
        {
            "company_name": ["A", "B", "C"],
            "ticker": ["AA", "BB", "CC"],
            "sector": ["one", "one", "one"],
            "exchange_timezone": ["Europe/Istanbul"] * 3,
            "market_open_time": ["10:00"] * 3,
            "effective_from": ["2020-01-01"] * 3,
            "effective_to": [None] * 3,
        }
    )
    master_path = tmp_path / "master.csv"
    master.to_csv(master_path, index=False)
    prices = pd.DataFrame(
        [
            {
                "ticker": ticker,
                "trade_date": date,
                "open_adjusted": 100.0,
                "close_adjusted": 100.0 + ticker_index + 0.01 * index,
            }
            for ticker_index, ticker in enumerate(("AA", "BB", "CC"))
            for index, date in enumerate(
                pd.date_range("2026-01-12", "2026-04-17", freq="B")
            )
        ]
    )
    prices_path = tmp_path / "prices.parquet"
    prices.to_parquet(prices_path, index=False)
    output = tmp_path / "research"
    config = {
        "paths": {
            "sku_forecasts": str(forecasts_path),
            "security_master": str(master_path),
            "market_prices": str(prices_path),
            "controls": None,
            "factor_returns": None,
            "signal_history_company": None,
            "output_dir": str(output),
        },
        "forecast": {
            "prediction_column": "prediction_alt",
            "baseline_prediction_column": "prediction_base",
        },
        "aggregation": {"signal_offset_days": 7},
        "signals": {"rolling_window": 8, "min_history": 4},
        "returns": {"holding_sessions": 5},
        "research": {
            "signal_column": "forecast_surprise_raw_rank",
            "min_companies_for_ic": 3,
            "quantiles": 2,
            "hac_lags": 2,
            "control_columns": [],
            "fama_macbeth_sector_column": None,
            "factor_columns": [],
        },
        "portfolio": {
            "sector_neutral": False,
            "position_cap": 0.5,
            "transaction_cost_bps": 1.0,
            "annual_borrow_bps": 10.0,
        },
    }

    result = EquitySignalPipeline(config, project_root=tmp_path).run()

    assert result == output
    assert (output / "run_manifest.json").exists()
    assert (output / "12_portfolio_metrics.csv").exists()
    assert len(pd.read_parquet(output / "03_aligned_signal_returns.parquet")) == 36
