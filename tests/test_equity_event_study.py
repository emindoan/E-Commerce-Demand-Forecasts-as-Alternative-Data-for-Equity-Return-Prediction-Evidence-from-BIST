from __future__ import annotations

import numpy as np
import pandas as pd

from src.equity_signal.event_study import (
    aggregate_seasonal_expectations,
    apply_pit_adaptive_reconciliation,
    assign_reporting_period,
    attach_cpi_real_growth,
    attach_event_macro_benchmark,
    build_point_in_time_seasonal_expectations,
    build_quarterly_demand_features,
    calculate_event_cars,
    calculate_post_earnings_drift,
    compare_model_predictions,
    grouped_rank_permutation_test,
    walk_forward_bayesian_panel,
)
from src.equity_signal.public_expectations import (
    aggregate_public_residual_expectations,
    build_company_week_campaign_intensity,
    construct_public_residual_demand_signal,
)


def test_assign_reporting_period_respects_mavi_fiscal_year() -> None:
    dates = pd.Series(pd.to_datetime(["2025-01-06", "2025-02-03", "2025-05-05", "2025-10-06"]))
    companies = pd.Series(["Mavi", "Mavi", "Mavi", "Arcelik"])
    result = assign_reporting_period(dates, companies)
    assert result.to_dict("records") == [
        {"report_year": 2024, "report_quarter": 4},
        {"report_year": 2025, "report_quarter": 1},
        {"report_year": 2025, "report_quarter": 2},
        {"report_year": 2025, "report_quarter": 4},
    ]


def test_quarterly_features_construct_share_price_and_discount_proxies() -> None:
    forecast_rows = []
    sku_rows = []
    for year, multiplier in [(2023, 1.0), (2024, 1.2)]:
        for week, date in enumerate(pd.date_range(f"{year}-01-01", periods=12, freq="W-MON")):
            for company, forecast, quantity, price in [
                ("Arcelik", 100.0 * multiplier, 10.0, 20.0 * multiplier),
                ("Ulker", 50.0 * multiplier, 5.0, 10.0 * multiplier),
            ]:
                forecast_rows.append(
                    {
                        "company_name": company,
                        "week_start_date": date,
                        "forecast_revenue": forecast,
                        "baseline_revenue": forecast / 1.1,
                        "target_period": date + pd.Timedelta(days=7),
                        "signal_generated_at": pd.Timestamp(date + pd.Timedelta(days=7), tz="UTC"),
                    }
                )
                sku_rows.append(
                    {
                        "sku": f"{company}-{week}",
                        "company_name": company,
                        "week_start_date": date,
                        "total_quantity": quantity,
                        "total_revenue": quantity * price,
                        "avg_discount_rate": 10.0 if company == "Arcelik" else 0.0,
                    }
                )
    features = build_quarterly_demand_features(
        pd.DataFrame(forecast_rows), pd.DataFrame(sku_rows)
    )
    current = features.loc[
        features["report_year"].eq(2024) & features["company_name"].eq("Arcelik")
    ].iloc[0]
    assert np.isclose(current["forecast_revenue_growth_yoy"], np.log(1.2))
    assert np.isclose(current["price_growth_yoy"], np.log(1.2))
    assert np.isclose(current["volume_growth_yoy"], 0.0)
    assert np.isclose(current["discounted_volume_share"], 1.0)
    weekly_share = 100.0 / 150.0
    assert np.isclose(current["forecast_market_share"], weekly_share)
    assert np.isclose(current["forecast_growth_surprise_yoy"], 0.0)
    assert np.isfinite(current["demand_momentum_4w_12w"])
    assert current["forecast_revision_status"] == "unavailable_single_vintage_per_target"


def test_cpi_deflation_uses_fiscal_year_to_date_average_levels() -> None:
    panel = pd.DataFrame(
        {
            "company_name": ["A"],
            "report_year": [2024],
            "report_quarter": [1],
            "forecast_revenue_fytd_growth_yoy": [np.log(2.0)],
            "adaptive_forecast_revenue_fytd_growth_yoy": [np.log(2.0)],
            "baseline_revenue_fytd_growth_yoy": [np.log(2.0)],
            "reported_revenue_growth_yoy": [np.log(2.0)],
        }
    )
    macro = pd.DataFrame(
        {
            "observation_period": [
                "2023-01",
                "2023-02",
                "2023-03",
                "2024-01",
                "2024-02",
                "2024-03",
            ],
            "cpi_2003_100": [100.0, 100.0, 100.0, 200.0, 200.0, 200.0],
        }
    )
    result = attach_cpi_real_growth(panel, macro)
    assert np.isclose(result.loc[0, "cpi_fytd_inflation_log"], np.log(2.0))
    assert np.isclose(result.loc[0, "reported_revenue_real_growth_yoy"], 0.0)
    assert "tas29" in result.loc[0, "real_growth_deflation_status"]


def test_event_macro_benchmark_uses_only_released_fytd_months() -> None:
    event_panel = pd.DataFrame(
        {
            "company_name": ["A"],
            "report_year": [2024],
            "report_quarter": [1],
            "published_at_local": [
                pd.Timestamp("2024-04-20 12:00", tz="Europe/Istanbul")
            ],
            "forecast_revenue_fytd_real_growth_yoy": [0.30],
            "adaptive_forecast_revenue_fytd_real_growth_yoy": [0.35],
        }
    )
    releases = pd.DataFrame(
        {
            "observation_period": ["2024-01", "2024-02", "2024-03"],
            "retail_volume_growth_yoy_pct": [10.0, 20.0, 30.0],
            "release_at_local": [
                pd.Timestamp("2024-03-11 10:00", tz="Europe/Istanbul"),
                pd.Timestamp("2024-04-16 10:00", tz="Europe/Istanbul"),
                pd.Timestamp("2024-05-13 10:00", tz="Europe/Istanbul"),
            ],
        }
    )
    result = attach_event_macro_benchmark(event_panel, releases)
    expected = np.mean([np.log1p(0.10), np.log1p(0.20)])
    assert result.loc[0, "public_macro_retail_observations"] == 2
    assert result.loc[0, "public_macro_retail_latest_observation"] == "2024-02"
    assert np.isclose(result.loc[0, "public_macro_retail_growth_yoy_log"], expected)
    assert np.isclose(result.loc[0, "macro_adjusted_forecast_anomaly"], 0.30 - expected)


def test_public_residual_signal_uses_released_macro_and_prior_campaign_uplift() -> None:
    dates = pd.date_range("2024-01-01", periods=2, freq="W-MON")
    signal_times = [
        (date + pd.Timedelta(days=7, hours=2))
        .tz_localize("Europe/Istanbul")
        .tz_convert("UTC")
        for date in dates
    ]
    company_weeks = pd.DataFrame(
        {
            "company_name": ["A", "A"],
            "week_start_date": dates,
            "target_period": dates + pd.Timedelta(days=7),
            "signal_generated_at": signal_times,
            "forecast_revenue": [120.0, 330.0],
            "seasonal_expected_revenue": [100.0, 100.0],
        }
    )
    sku_features = pd.DataFrame(
        {
            "sku": ["sku1", "sku1", "sku1", "sku1"],
            "company_name": ["A", "A", "A", "A"],
            "week_start_date": [
                pd.Timestamp("2024-01-01"),
                pd.Timestamp("2024-01-08"),
                pd.Timestamp("2024-01-15"),
                pd.Timestamp("2024-01-22"),
            ],
            "total_revenue": [100.0, 200.0, 100.0, 100.0],
            "next_week_has_kasim_camp": [1, 1, 0, 0],
        }
    )
    retail_releases = pd.DataFrame(
        {
            "observation_period": ["2023-12"],
            "retail_volume_growth_yoy_pct": [10.0],
            "release_at_local": [
                pd.Timestamp("2024-01-10 10:00", tz="Europe/Istanbul")
            ],
        }
    )

    intensity = build_company_week_campaign_intensity(sku_features)
    assert np.isclose(intensity.loc[0, "planned_campaign_sku_share"], 1.0)

    result = construct_public_residual_demand_signal(
        company_weeks,
        sku_features,
        retail_releases,
        min_campaign_history=1,
        lower_log_adjustment=-5.0,
        upper_log_adjustment=5.0,
    )
    assert result.loc[0, "public_residual_signal_status"] == (
        "missing_public_expectation_component"
    )
    assert result.loc[1, "campaign_adjustment_source"] == (
        "company_campaign_regime_median"
    )
    assert np.isclose(result.loc[1, "campaign_expected_adjustment_factor"], 2.0)
    assert np.isclose(result.loc[1, "public_expected_revenue"], 220.0)
    assert np.isclose(
        result.loc[1, "proprietary_residual_demand_surprise"],
        np.log(330.0 / 220.0),
    )
    assert result.loc[1, "analyst_consensus_status"] == (
        "unavailable_external_point_in_time_consensus_feed_required"
    )

    quarterly = aggregate_public_residual_expectations(result)
    assert np.isclose(
        quarterly.loc[0, "proprietary_residual_demand_anomaly_fytd"],
        np.log(330.0 / 220.0),
    )


def test_adaptive_reconciliation_uses_only_resolved_prior_targets() -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="W-MON")

    def signal_time(target: pd.Timestamp) -> pd.Timestamp:
        return (
            (target + pd.Timedelta(hours=2))
            .tz_localize("Europe/Istanbul")
            .tz_convert("UTC")
        )

    forecasts = pd.DataFrame(
        {
            "company_name": "A",
            "week_start_date": dates,
            "target_period": dates + pd.Timedelta(days=7),
            "signal_generated_at": [
                signal_time(target) for target in dates + pd.Timedelta(days=7)
            ],
            "forecast_revenue": [100.0, 100.0, 100.0],
        }
    )
    history = pd.DataFrame(
        {
            "sku": ["x", "x", "x"],
            "company_name": ["A", "A", "A"],
            "week_start_date": dates + pd.Timedelta(days=7),
            "total_revenue": [200.0, 10_000.0, 50.0],
        }
    )
    result = apply_pit_adaptive_reconciliation(forecasts, history)
    assert result.loc[0, "adaptive_reconciliation_factor"] == 1.0
    assert result.loc[0, "adaptive_history_observations"] == 0
    assert np.isclose(result.loc[1, "adaptive_reconciliation_factor"], 1.45)
    assert result.loc[1, "adaptive_history_observations"] == 1
    assert result.loc[1, "adaptive_reconciliation_factor"] < 2.0


def test_event_car_moves_after_close_disclosure_to_next_session() -> None:
    dates = pd.bdate_range("2023-01-02", periods=190)
    index = np.arange(len(dates), dtype=float)
    market_return = 0.001 * np.sin(index / 7.0)
    sector_noise = 0.0008 * np.cos(index / 5.0)
    sector_return = 0.6 * market_return + sector_noise
    stock_return = 0.0002 + 1.1 * market_return + 0.8 * sector_noise
    disclosure_position = 150
    event_position = disclosure_position + 1
    stock_return[event_position] += 0.05

    def levels(returns: np.ndarray, start: float) -> np.ndarray:
        result = np.empty_like(returns)
        result[0] = start
        for position in range(1, len(returns)):
            result[position] = result[position - 1] * (1.0 + returns[position])
        return result

    stock_prices = pd.DataFrame(
        {
            "ticker": "AAA",
            "trade_date": dates,
            "close_adjusted": levels(stock_return, 100.0),
        }
    )
    index_prices = pd.concat(
        [
            pd.DataFrame(
                {
                    "trade_date": dates,
                    "source_symbol": "XU100",
                    "close": levels(market_return, 1000.0),
                }
            ),
            pd.DataFrame(
                {
                    "trade_date": dates,
                    "source_symbol": "SEC",
                    "close": levels(sector_return, 900.0),
                }
            ),
        ],
        ignore_index=True,
    )
    event_local = pd.Timestamp(dates[disclosure_position]).tz_localize(
        "Europe/Istanbul"
    ) + pd.Timedelta(hours=18, minutes=30)
    events = pd.DataFrame(
        {
            "company_name": ["A"],
            "ticker": ["AAA"],
            "report_year": [2023],
            "report_quarter": [2],
            "published_at_local": [event_local],
        }
    )
    master = pd.DataFrame(
        {"company_name": ["A"], "ticker": ["AAA"], "sector_index": ["SEC"]}
    )
    result = calculate_event_cars(events, stock_prices, index_prices, master)
    assert result.loc[0, "event_status"] == "ok"
    assert result.loc[0, "event_session"] == dates[event_position]
    assert np.isclose(result.loc[0, "car_m1_p1"], 0.05, atol=5e-4)
    assert np.isfinite(result.loc[0, "pre_event_momentum_20d"])

    drift = calculate_post_earnings_drift(
        result,
        stock_prices,
        index_prices,
        master,
        horizons=(20,),
        start_offset=2,
    )
    assert drift.loc[0, "pead_20d_status"] == "ok"
    assert abs(drift.loc[0, "pead_20d"]) < 5e-4
    assert drift.loc[0, "pead_20d_end"] == dates[event_position + 21]


def test_seasonal_expectation_excludes_unresolved_future_revenue() -> None:
    actual_dates = pd.date_range("2022-01-03", periods=60, freq="W-MON")
    target = actual_dates[55]
    signal_generated = (
        (target + pd.Timedelta(hours=2))
        .tz_localize("Europe/Istanbul")
        .tz_convert("UTC")
    )
    forecasts = pd.DataFrame(
        {
            "company_name": ["A"],
            "week_start_date": [target - pd.Timedelta(days=7)],
            "target_period": [target],
            "signal_generated_at": [signal_generated],
            "forecast_revenue": [150.0],
        }
    )
    history = pd.DataFrame(
        {
            "sku": [f"sku-{position}" for position in range(len(actual_dates))],
            "company_name": "A",
            "week_start_date": actual_dates,
            "total_revenue": 100.0 + np.arange(len(actual_dates), dtype=float),
        }
    )
    first = build_point_in_time_seasonal_expectations(
        forecasts,
        history,
        min_history=52,
        max_history=104,
    )
    changed = history.copy()
    changed.loc[changed["week_start_date"].ge(target), "total_revenue"] = 1_000_000.0
    second = build_point_in_time_seasonal_expectations(
        forecasts,
        changed,
        min_history=52,
        max_history=104,
    )
    assert first.loc[0, "seasonal_expectation_status"] == "ok"
    assert first.loc[0, "seasonal_history_observations"] == 55
    assert np.isclose(
        first.loc[0, "seasonal_expected_revenue"],
        second.loc[0, "seasonal_expected_revenue"],
    )
    quarterly = aggregate_seasonal_expectations(first)
    assert len(quarterly) == 1
    assert np.isfinite(quarterly.loc[0, "synthetic_seasonal_anomaly_fytd"])


def test_rank_permutation_is_reproducible() -> None:
    panel = pd.DataFrame(
        {
            "report_year": np.repeat([2024, 2025], 5),
            "report_quarter": np.repeat([1, 1], 5),
            "signal": np.tile(np.arange(5), 2),
            "target": np.tile(np.arange(5), 2),
        }
    )
    first = grouped_rank_permutation_test(
        panel, "signal", "target", simulations=500, seed=123
    )
    second = grouped_rank_permutation_test(
        panel, "signal", "target", simulations=500, seed=123
    )
    assert first == second
    assert np.isclose(first["observed_mean_ic"], 1.0)


def test_walk_forward_bayesian_uses_only_earlier_periods() -> None:
    rows = []
    companies = ["A", "B", "C", "D", "E"]
    for period in range(1, 7):
        for position, company in enumerate(companies):
            value = period + position / 10
            rows.append(
                {
                    "company_name": company,
                    "report_year": 2023 + (period - 1) // 4,
                    "report_quarter": (period - 1) % 4 + 1,
                    "feature": value,
                    "target": 0.1 * value,
                }
            )
    predictions = walk_forward_bayesian_panel(
        pd.DataFrame(rows),
        ["feature"],
        "target",
        min_train_periods=4,
        min_train_observations=20,
    )
    assert predictions["report_year"].min() == 2024
    assert predictions["report_quarter"].min() == 1
    assert predictions["train_periods"].min() == 4


def test_incremental_model_comparison_uses_matched_period_losses() -> None:
    rows = []
    for year, quarter in [(2024, 1), (2024, 2)]:
        for company, actual in [("A", 0.02), ("B", -0.01)]:
            rows.extend(
                [
                    {
                        "model": "m0",
                        "company_name": company,
                        "report_year": year,
                        "report_quarter": quarter,
                        "actual": actual,
                        "prediction": 0.0,
                    },
                    {
                        "model": "m1",
                        "company_name": company,
                        "report_year": year,
                        "report_quarter": quarter,
                        "actual": actual,
                        "prediction": actual,
                    },
                ]
            )
    result = compare_model_predictions(pd.DataFrame(rows), baseline_model="m0")
    assert result.loc[0, "model"] == "m1"
    assert result.loc[0, "observations"] == 4
    assert result.loc[0, "positive_improvement_periods"] == 2
    assert result.loc[0, "mean_absolute_loss_difference"] < 0
