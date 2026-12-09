import numpy as np
import pandas as pd

from src.equity_signal.portfolio import (
    backtest_threshold_hedge,
    construct_threshold_positions,
)
from src.equity_signal.residualization import rolling_residualize_returns
from src.equity_signal.robustness import (
    add_lagged_return_control,
    construct_seasonal_transition_signal,
    ic_power_analysis,
    rank_ic_randomization_tests,
    walk_forward_pooled_bayesian,
)
from src.equity_signal.stock_models import (
    build_stock_model_features,
    evaluate_stock_model_predictions,
    walk_forward_stock_models,
)


def _return_panel(periods: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(19)
    dates = pd.date_range("2024-01-01", periods=periods, freq="7D")
    market = rng.normal(0.001, 0.02, periods)
    sector_specific = rng.normal(0.0, 0.012, periods)
    sector = 0.8 * market + sector_specific
    stock = 1.1 * market + 0.6 * sector_specific + rng.normal(0.0, 0.004, periods)
    return pd.DataFrame(
        {
            "company_name": "A",
            "week_start_date": dates,
            "signal_generated_at": dates.tz_localize("Europe/Istanbul").tz_convert(
                "UTC"
            ),
            "exit_date": dates + pd.Timedelta(days=4),
            "forward_return": stock,
            "market_return": market,
            "sector_return": sector,
            "bist30_futures_return": market * 0.95,
        }
    )


def test_rolling_residualization_is_strictly_past_only():
    panel = _return_panel()
    original = rolling_residualize_returns(panel, window=20, min_history=8)
    changed = panel.copy()
    changed.loc[changed.index >= 20, "forward_return"] += 2.0
    rerun = rolling_residualize_returns(changed, window=20, min_history=8)

    columns = ["beta_market", "beta_sector", "beta_bist30_futures"]
    assert np.allclose(
        original.loc[:20, columns], rerun.loc[:20, columns], equal_nan=True
    )
    assert original.loc[8:, "idiosyncratic_return"].notna().all()
    assert original.loc[7, "beta_observations"] == 7
    assert original.loc[8, "beta_observations"] == 8


def _stock_model_panel() -> pd.DataFrame:
    rows = []
    dates = pd.date_range("2024-01-01", periods=50, freq="7D")
    for company, slope in (("A", 0.02), ("B", -0.02)):
        previous = 0.0
        for index, date in enumerate(dates):
            signal = np.sin(index / 4)
            target = slope * signal + 0.2 * previous
            rows.append(
                {
                    "company_name": company,
                    "week_start_date": date,
                    "signal_generated_at": date.tz_localize(
                        "Europe/Istanbul"
                    ).tz_convert("UTC"),
                    "exit_date": date + pd.Timedelta(days=4),
                    "forecast_surprise_z": signal,
                    "forecast_surprise_raw": signal / 2,
                    "predicted_demand_growth": signal / 3,
                    "idiosyncratic_return": target,
                    "_evaluation_row": index >= 40,
                }
            )
            previous = target
    return pd.DataFrame(rows)


def test_stock_models_are_walk_forward_and_separate_by_company():
    predictions, statuses = walk_forward_stock_models(
        _stock_model_panel(),
        models=["arx", "bayesian_ridge"],
        lookback=2,
        min_train_observations=12,
    )
    metrics = evaluate_stock_model_predictions(predictions)

    assert set(predictions["company_name"]) == {"A", "B"}
    assert set(predictions["model"]) == {"arx", "bayesian_ridge"}
    assert (predictions["train_end"] < predictions["week_start_date"]).all()
    assert statuses["status"].eq("ok").all()
    assert metrics["mae"].lt(0.01).all()


def test_stock_model_lags_reject_calendar_gaps():
    panel = _stock_model_panel().loc[lambda frame: frame["company_name"].eq("A")]
    missing_date = panel.loc[10, "week_start_date"]
    panel = panel.loc[panel["week_start_date"].ne(missing_date)].copy()
    prepared, features, _ = build_stock_model_features(panel, lookback=2)
    after_gap = prepared.loc[
        prepared["week_start_date"].eq(missing_date + pd.Timedelta(days=7))
    ].iloc[0]

    assert pd.isna(after_gap["forecast_surprise_z__lag_1"])
    assert pd.isna(after_gap["idiosyncratic_return__lag_1"])
    assert features[-1] == "idiosyncratic_return__lag_1"


def test_threshold_hedge_holds_cash_and_uses_futures_beta_notional():
    dates = pd.date_range("2026-01-05", periods=3, freq="7D")
    signals = {
        dates[0]: {"AA": 0.2, "BB": 1.0},
        dates[1]: {"AA": 2.0, "BB": 0.0},
        dates[2]: {"AA": 0.5, "BB": 0.3},
    }
    rows = []
    for date in dates:
        for company, ticker, beta in (("A", "AA", 1.2), ("B", "BB", 0.8)):
            rows.append(
                {
                    "company_name": company,
                    "ticker": ticker,
                    "week_start_date": date,
                    "entry_date": date,
                    "exit_date": date + pd.Timedelta(days=4),
                    "forecast_surprise_z": signals[date][ticker],
                    "beta_bist30_futures": beta,
                    "forward_return": 0.03 if ticker == "AA" else 0.01,
                    "bist30_futures_return": 0.01,
                    "risk_free_return": 0.002,
                }
            )
    positions = construct_threshold_positions(pd.DataFrame(rows), threshold=1.5)
    returns, _ = backtest_threshold_hedge(
        positions,
        stock_transaction_cost_bps=0,
        futures_transaction_cost_bps=0,
    )

    assert returns.loc[0, "active_names"] == 0
    assert np.isclose(returns.loc[0, "net_return"], 0.002)
    assert returns.loc[1, "active_names"] == 1
    assert np.isclose(returns.loc[1, "futures_weight"], -1.2)
    assert np.isclose(returns.loc[1, "net_return"], 0.03 - 1.2 * 0.01)
    assert np.isclose(returns.loc[2, "net_return"], 0.002)


def test_pooled_bayesian_and_momentum_controls_remain_point_in_time():
    panel = _stock_model_panel()
    panel = add_lagged_return_control(panel)
    predictions = walk_forward_pooled_bayesian(
        panel,
        lookback=2,
        min_train_observations=24,
    )

    assert set(predictions["model"]) == {
        "lag1_return",
        "pooled_bayes_demand_only",
        "pooled_bayes_full",
        "pooled_bayes_momentum_1w",
        "zero_return",
    }
    fitted = predictions.loc[predictions["model"].str.startswith("pooled_")]
    assert (fitted["train_end"] < fitted["week_start_date"]).all()
    assert panel.loc[panel["_evaluation_row"], "idiosyncratic_momentum_1w"].notna().all()


def test_seasonal_transition_signal_uses_only_prior_year_quantities():
    dates = pd.date_range("2024-01-01", periods=55, freq="7D")
    frame = pd.DataFrame(
        {
            "company_name": "A",
            "week_start_date": dates,
            "target_period": dates + pd.Timedelta(days=7),
            "forecast_revenue": 120.0,
            "current_revenue": 100.0,
            "current_quantity": np.arange(1, 56, dtype=float),
        }
    )
    result = construct_seasonal_transition_signal(frame)
    row = result.loc[result["week_start_date"].eq(dates[52])].iloc[0]

    assert np.isclose(row["seasonal_transition_growth"], 2.0)
    assert np.isclose(row["seasonal_expected_revenue"], 200.0)
    assert np.isclose(row["seasonal_transition_surprise"], -0.4)


def test_rank_randomization_and_power_outputs_are_reproducible():
    dates = pd.date_range("2026-01-05", periods=12, freq="7D")
    rows = []
    for date in dates:
        for company, value in zip(list("ABCDE"), range(5), strict=True):
            rows.append(
                {
                    "company_name": company,
                    "week_start_date": date,
                    "signal": float(value),
                    "idiosyncratic_return": float(value),
                }
            )
    panel = pd.DataFrame(rows)
    first = rank_ic_randomization_tests(
        panel, ["signal"], simulations=1_000, random_state=7
    )
    second = rank_ic_randomization_tests(
        panel, ["signal"], simulations=1_000, random_state=7
    )
    curve, summary = ic_power_analysis(
        np.linspace(-0.4, 0.4, 12), target_effects=[0.05]
    )

    pd.testing.assert_frame_equal(first, second)
    assert first.loc[0, "observed_mean_spearman_ic"] == 1.0
    assert first.loc[0, "p_two_sided"] < 0.01
    assert curve.loc[0, "approximate_required_weeks"] > 0
    assert summary["current_weeks"] == 12
