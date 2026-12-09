import numpy as np
import pandas as pd

from src.equity_signal.stock_ensembles import (
    fixed_weight_stock_ensembles,
    paired_absolute_loss_hac,
    walk_forward_partial_pooling_bayesian,
)


def _prediction_artifacts() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range("2026-01-05", periods=5, freq="7D")
    actual = {"A": 0.02, "B": -0.01}
    separate_rows = []
    pooled_rows = []
    for week, date in enumerate(dates):
        for company in ("A", "B"):
            target = actual[company] + week * 0.001
            for model, shift in (
                ("arx", 0.006),
                ("bayesian_ridge", 0.002),
                ("elastic_net", -0.001),
            ):
                separate_rows.append(
                    {
                        "company_name": company,
                        "week_start_date": date,
                        "model": model,
                        "prediction": target + shift,
                        "actual_return": target,
                    }
                )
            pooled_rows.append(
                {
                    "company_name": company,
                    "week_start_date": date,
                    "model": "pooled_bayes_full",
                    "prediction": target + 0.001,
                    "actual_return": target,
                }
            )
    return pd.DataFrame(separate_rows), pd.DataFrame(pooled_rows)


def test_fixed_weight_ensembles_use_declared_arithmetic_weights():
    separate, pooled = _prediction_artifacts()
    predictions, weights = fixed_weight_stock_ensembles(separate, pooled)
    first = predictions.loc[
        predictions["week_start_date"].eq(predictions["week_start_date"].min())
        & predictions["company_name"].eq("A")
    ].set_index("model")

    expected_pool_separate = 0.5 * (0.021 + 0.022)
    expected_linear = np.mean([0.026, 0.022, 0.019])
    assert np.isclose(
        first.loc["ensemble_pool_separate_50_50", "prediction"],
        expected_pool_separate,
    )
    assert np.isclose(first.loc["ensemble_linear_equal", "prediction"], expected_linear)
    assert weights.groupby("ensemble")["weight"].sum().eq(1.0).all()


def test_paired_hac_loss_test_uses_only_matched_company_weeks():
    separate, pooled = _prediction_artifacts()
    predictions, _ = fixed_weight_stock_ensembles(separate, pooled)
    result = paired_absolute_loss_hac(
        predictions,
        [("ensemble_pool_separate_50_50", "pooled_bayes_full")],
        hac_lags=2,
    )

    assert result.loc[0, "observations"] == 10
    assert result.loc[0, "weeks"] == 5
    assert result.loc[0, "mean"] > 0


def test_partial_pooling_is_expanding_and_point_in_time():
    dates = pd.date_range("2024-01-01", periods=36, freq="7D")
    rows = []
    for company, slope in (("A", 0.02), ("B", -0.01)):
        previous = 0.0
        for index, date in enumerate(dates):
            signal = np.sin(index / 4)
            target = slope * signal + 0.1 * previous
            rows.append(
                {
                    "company_name": company,
                    "week_start_date": date,
                    "signal_generated_at": date.tz_localize("UTC"),
                    "exit_date": date + pd.Timedelta(days=4),
                    "forecast_surprise_z": signal,
                    "forecast_surprise_raw": signal / 2,
                    "predicted_demand_growth": signal / 3,
                    "idiosyncratic_return": target,
                    "_evaluation_row": index >= 30,
                }
            )
            previous = target
    predictions = walk_forward_partial_pooling_bayesian(
        pd.DataFrame(rows),
        lookback=2,
        min_train_observations=40,
        firm_deviation_penalty_ratio=10.0,
    )

    assert len(predictions) == 12
    assert predictions["model"].eq("hierarchical_partial_pool_bayes").all()
    assert (predictions["train_end"] < predictions["week_start_date"]).all()
