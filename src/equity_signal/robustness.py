"""Post-hoc robustness tools for the demand-to-equity thesis.

These functions keep the same point-in-time boundary as the primary pipeline.
They are deliberately separate from the sealed primary run because analyses
motivated by examiner feedback are exploratory, not a second OOT confirmation.
"""

from __future__ import annotations

from math import ceil
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.equity_signal.contracts import require_columns, require_unique
from src.equity_signal.statistics import (
    benjamini_hochberg,
    newey_west_mean_test,
    normal_two_sided_p_value,
    weekly_information_coefficients,
)
from src.equity_signal.stock_models import build_stock_model_features


def add_lagged_return_control(
    panel: pd.DataFrame,
    *,
    target_column: str = "idiosyncratic_return",
    output_column: str = "idiosyncratic_momentum_1w",
    company_column: str = "company_name",
    date_column: str = "week_start_date",
    signal_timestamp_column: str = "signal_generated_at",
    outcome_available_column: str = "exit_date",
) -> pd.DataFrame:
    """Add a one-week return lag only when that outcome was already observable."""

    require_columns(
        panel,
        [
            company_column,
            date_column,
            target_column,
            signal_timestamp_column,
            outcome_available_column,
        ],
        "momentum-control panel",
    )
    require_unique(panel, [company_column, date_column], "momentum-control panel")
    data = panel.copy().sort_values([company_column, date_column], ignore_index=True)
    grouped = data.groupby(company_column, observed=True, sort=False)
    data[output_column] = grouped[target_column].shift(1)
    prior_exit = grouped[outcome_available_column].shift(1)
    prior_exit = pd.to_datetime(prior_exit, errors="coerce", utc=True)
    signal_time = pd.to_datetime(
        data[signal_timestamp_column], errors="raise", utc=True
    )
    data.loc[prior_exit.ge(signal_time) | prior_exit.isna(), output_column] = np.nan
    return data.sort_values([date_column, company_column], ignore_index=True)


def construct_seasonal_transition_signal(
    company_forecasts: pd.DataFrame,
    *,
    company_column: str = "company_name",
    date_column: str = "week_start_date",
    target_date_column: str = "target_period",
    forecast_column: str = "forecast_revenue",
    current_revenue_column: str = "current_revenue",
    current_quantity_column: str = "current_quantity",
    seasonal_days: int = 364,
) -> pd.DataFrame:
    """Build a price-level-adjusted seasonal-transition expectation.

    The expected next-week revenue applies last year's same-week quantity growth
    to current revenue.  It is a transparent internal seasonality proxy, not an
    analyst-consensus or public-information expectation.
    """

    required = [
        company_column,
        date_column,
        target_date_column,
        forecast_column,
        current_revenue_column,
        current_quantity_column,
    ]
    require_columns(company_forecasts, required, "seasonal-signal panel")
    require_unique(
        company_forecasts,
        [company_column, date_column],
        "seasonal-signal panel",
    )
    data = company_forecasts.copy()
    data[date_column] = pd.to_datetime(data[date_column], errors="raise").dt.normalize()
    data[target_date_column] = pd.to_datetime(
        data[target_date_column], errors="raise"
    ).dt.normalize()
    lookup = data[[company_column, date_column, current_quantity_column]].rename(
        columns={
            date_column: "_reference_date",
            current_quantity_column: "_reference_quantity",
        }
    )
    data["_seasonal_current_date"] = data[date_column] - pd.Timedelta(
        days=seasonal_days
    )
    data["_seasonal_target_date"] = data[target_date_column] - pd.Timedelta(
        days=seasonal_days
    )
    data = data.merge(
        lookup.rename(
            columns={
                "_reference_date": "_seasonal_current_date",
                "_reference_quantity": "seasonal_current_quantity",
            }
        ),
        on=[company_column, "_seasonal_current_date"],
        how="left",
        validate="many_to_one",
    )
    data = data.merge(
        lookup.rename(
            columns={
                "_reference_date": "_seasonal_target_date",
                "_reference_quantity": "seasonal_target_quantity",
            }
        ),
        on=[company_column, "_seasonal_target_date"],
        how="left",
        validate="many_to_one",
    )
    current_reference = pd.to_numeric(
        data["seasonal_current_quantity"], errors="coerce"
    )
    target_reference = pd.to_numeric(
        data["seasonal_target_quantity"], errors="coerce"
    )
    seasonal_growth = target_reference / current_reference.where(
        current_reference > 0
    )
    data["seasonal_transition_growth"] = seasonal_growth
    data["seasonal_expected_revenue"] = (
        pd.to_numeric(data[current_revenue_column], errors="coerce")
        * seasonal_growth
    )
    denominator = data["seasonal_expected_revenue"].where(
        data["seasonal_expected_revenue"] > 0
    )
    data["seasonal_transition_surprise"] = (
        pd.to_numeric(data[forecast_column], errors="coerce") - denominator
    ) / denominator
    data["seasonal_transition_surprise_rank"] = data.groupby(
        date_column, observed=True
    )["seasonal_transition_surprise"].rank(method="average", pct=True)
    return data.drop(columns=["_seasonal_current_date", "_seasonal_target_date"])


def walk_forward_pooled_bayesian(
    panel: pd.DataFrame,
    *,
    target_column: str = "idiosyncratic_return",
    demand_features: list[str] | None = None,
    company_column: str = "company_name",
    date_column: str = "week_start_date",
    signal_timestamp_column: str = "signal_generated_at",
    outcome_available_column: str = "exit_date",
    evaluation_column: str = "_evaluation_row",
    lookback: int = 4,
    min_train_observations: int = 260,
) -> pd.DataFrame:
    """Fit pooled Bayesian models with regularized company indicators.

    Three fitted variants isolate the incremental role of demand: full demand
    plus return lags, demand-only, and one-week-momentum-only.  Direct zero and
    lag-one predictions are emitted on the identical evaluation rows.
    """

    demand_features = list(
        demand_features
        or ["forecast_surprise_z", "forecast_surprise_raw", "predicted_demand_growth"]
    )
    prepared, feature_columns, _ = build_stock_model_features(
        panel,
        target_column=target_column,
        demand_features=demand_features,
        company_column=company_column,
        date_column=date_column,
        lookback=lookback,
    )
    require_columns(
        prepared,
        [
            signal_timestamp_column,
            outcome_available_column,
            evaluation_column,
        ],
        "pooled-model panel",
    )
    prepared[signal_timestamp_column] = pd.to_datetime(
        prepared[signal_timestamp_column], errors="raise", utc=True
    )
    prepared["_model_outcome_available"] = pd.to_datetime(
        prepared[outcome_available_column], errors="raise", utc=True
    )
    categories = sorted(prepared[company_column].astype(str).unique())
    company_dummies = pd.get_dummies(
        pd.Categorical(prepared[company_column].astype(str), categories=categories),
        prefix="company_fe",
        drop_first=True,
        dtype=float,
    )
    company_dummy_columns = company_dummies.columns.tolist()
    prepared = pd.concat(
        [prepared.reset_index(drop=True), company_dummies.reset_index(drop=True)],
        axis=1,
    )
    demand_lags = [
        column
        for column in feature_columns
        if any(column.startswith(f"{source}__") for source in demand_features)
    ]
    return_lag_one = f"{target_column}__lag_1"
    variants = {
        "pooled_bayes_full": feature_columns,
        "pooled_bayes_demand_only": demand_lags,
        "pooled_bayes_momentum_1w": [return_lag_one],
    }
    predictions: list[dict[str, Any]] = []
    evaluation = prepared.loc[prepared[evaluation_column].astype(bool)].copy()
    for signal_time, current in evaluation.groupby(
        signal_timestamp_column, observed=True, sort=True
    ):
        eligible = prepared.loc[
            prepared["_model_outcome_available"].lt(signal_time)
        ]
        for model_name, numeric_columns in variants.items():
            model_columns = [*numeric_columns, *company_dummy_columns]
            train = eligible.dropna(subset=[target_column, *model_columns])
            predict_rows = current.dropna(subset=[target_column, *model_columns])
            if len(train) < min_train_observations or predict_rows.empty:
                continue
            model = make_pipeline(StandardScaler(), BayesianRidge())
            model.fit(
                train[model_columns].to_numpy(float),
                train[target_column].to_numpy(float),
            )
            estimates = model.predict(predict_rows[model_columns].to_numpy(float))
            train_end = pd.Timestamp(train[date_column].max())
            for (_, row), estimate in zip(
                predict_rows.iterrows(), estimates, strict=True
            ):
                predictions.append(
                    {
                        company_column: row[company_column],
                        date_column: row[date_column],
                        "model": model_name,
                        "prediction": float(estimate),
                        "actual_return": float(row[target_column]),
                        "train_observations": len(train),
                        "train_end": train_end,
                        "features": ",".join(model_columns),
                    }
                )
        for _, row in current.dropna(subset=[target_column]).iterrows():
            common = {
                company_column: row[company_column],
                date_column: row[date_column],
                "actual_return": float(row[target_column]),
                "train_observations": 0,
                "train_end": pd.NaT,
            }
            predictions.append(
                {
                    **common,
                    "model": "zero_return",
                    "prediction": 0.0,
                    "features": "none",
                }
            )
            if np.isfinite(row[return_lag_one]):
                predictions.append(
                    {
                        **common,
                        "model": "lag1_return",
                        "prediction": float(row[return_lag_one]),
                        "features": return_lag_one,
                    }
                )
    output = pd.DataFrame(predictions)
    if output.empty:
        raise ValueError("Pooled walk-forward evaluation produced no predictions")
    require_unique(
        output,
        [company_column, date_column, "model"],
        "pooled predictions",
    )
    return output.sort_values(
        [date_column, company_column, "model"], ignore_index=True
    )


def evaluate_predictions_with_loss_tests(
    predictions: pd.DataFrame,
    *,
    benchmark_model: str = "zero_return",
    company_column: str = "company_name",
    date_column: str = "week_start_date",
    hac_lags: int = 4,
) -> pd.DataFrame:
    """Evaluate predictions and test weekly absolute-loss differences."""

    require_columns(
        predictions,
        [company_column, date_column, "model", "prediction", "actual_return"],
        "robustness predictions",
    )
    benchmark = predictions.loc[predictions["model"].eq(benchmark_model)].copy()
    if benchmark.empty:
        raise ValueError(f"Benchmark model is absent: {benchmark_model}")
    benchmark["benchmark_absolute_error"] = (
        benchmark["prediction"] - benchmark["actual_return"]
    ).abs()
    benchmark = benchmark[
        [company_column, date_column, "benchmark_absolute_error"]
    ]
    rows = []
    for model_name, group in predictions.groupby("model", observed=True, sort=True):
        group = group.merge(
            benchmark,
            on=[company_column, date_column],
            how="inner",
            validate="one_to_one",
        )
        error = group["prediction"] - group["actual_return"]
        correlations = []
        for _, company_group in group.groupby(
            company_column, observed=True, sort=True
        ):
            if len(company_group) >= 3:
                correlation = (
                    company_group[["prediction", "actual_return"]]
                    .corr()
                    .iloc[0, 1]
                )
                if np.isfinite(correlation):
                    correlations.append(float(correlation))
        group["loss_difference"] = error.abs() - group["benchmark_absolute_error"]
        weekly_loss = group.groupby(date_column, observed=True)[
            "loss_difference"
        ].mean()
        loss_test = newey_west_mean_test(weekly_loss, lags=hac_lags)
        rows.append(
            {
                "model": model_name,
                "observations": len(group),
                "weeks": int(group[date_column].nunique()),
                "mae": float(error.abs().mean()),
                "rmse": float(np.sqrt(np.mean(np.square(error)))),
                "directional_accuracy": float(
                    (np.sign(group["prediction"]) == np.sign(group["actual_return"])).mean()
                ),
                "mean_within_company_correlation": float(np.mean(correlations))
                if correlations
                else np.nan,
                "mae_difference_vs_zero": float(loss_test["mean"]),
                "loss_difference_hac_se": float(loss_test["standard_error"]),
                "loss_difference_t": float(loss_test["t_stat"]),
                "loss_difference_p_two_sided": normal_two_sided_p_value(
                    loss_test["t_stat"]
                )
                if np.isfinite(loss_test["t_stat"])
                else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("mae", ignore_index=True)


def rank_ic_randomization_tests(
    panel: pd.DataFrame,
    signal_columns: list[str],
    *,
    return_column: str = "idiosyncratic_return",
    date_column: str = "week_start_date",
    simulations: int = 50_000,
    random_state: int = 20_260_825,
) -> pd.DataFrame:
    """Monte Carlo within-week rank randomization tests for mean Spearman IC."""

    if simulations < 1_000:
        raise ValueError("At least 1,000 randomization simulations are required")
    rng = np.random.default_rng(random_state)
    rows = []
    for signal in signal_columns:
        require_columns(panel, [date_column, signal, return_column], "IC randomization")
        null_sum = np.zeros(simulations, dtype=float)
        observed = []
        valid_weeks = 0
        for _, group in panel.groupby(date_column, observed=True, sort=True):
            sample = group[[signal, return_column]].replace(
                [np.inf, -np.inf], np.nan
            ).dropna()
            if len(sample) < 3 or sample[signal].nunique() < 2:
                continue
            signal_rank = sample[signal].rank(method="average").to_numpy(float)
            return_rank = sample[return_column].rank(method="average").to_numpy(float)
            signal_centered = signal_rank - signal_rank.mean()
            return_centered = return_rank - return_rank.mean()
            denominator = np.sqrt(
                np.square(signal_centered).sum()
                * np.square(return_centered).sum()
            )
            observed.append(float(signal_centered @ return_centered / denominator))
            permutation = np.argsort(
                rng.random((simulations, len(sample))), axis=1
            )
            permuted = signal_centered[permutation]
            null_sum += (permuted @ return_centered) / denominator
            valid_weeks += 1
        if not valid_weeks:
            continue
        observed_mean = float(np.mean(observed))
        null_mean = null_sum / valid_weeks
        two_sided = float(
            (1 + np.count_nonzero(np.abs(null_mean) >= abs(observed_mean)))
            / (simulations + 1)
        )
        positive = float(
            (1 + np.count_nonzero(null_mean >= observed_mean))
            / (simulations + 1)
        )
        rows.append(
            {
                "signal": signal,
                "observed_mean_spearman_ic": observed_mean,
                "weeks": valid_weeks,
                "simulations": simulations,
                "p_two_sided": two_sided,
                "p_one_sided_positive": positive,
                "null_mean": float(null_mean.mean()),
                "null_standard_deviation": float(null_mean.std(ddof=1)),
            }
        )
    output = pd.DataFrame(rows)
    if not output.empty:
        output["p_two_sided_bh"] = benjamini_hochberg(output["p_two_sided"])
    return output


def ic_power_analysis(
    weekly_ic: pd.Series | np.ndarray,
    *,
    hac_lags: int = 4,
    alpha: float = 0.05,
    desired_power: float = 0.80,
    target_effects: list[float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Approximate MDE and required weeks under HAC standard-error scaling."""

    values = np.asarray(weekly_ic, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 8:
        raise ValueError("Power analysis requires at least eight weekly IC values")
    if not 0 < alpha < 1 or not 0 < desired_power < 1:
        raise ValueError("alpha and desired_power must lie strictly between zero and one")
    test = newey_west_mean_test(values, lags=hac_lags)
    critical = float(norm.ppf(1 - alpha / 2))
    power_quantile = float(norm.ppf(desired_power))
    multiplier = critical + power_quantile
    minimum_detectable_effect = multiplier * float(test["standard_error"])
    targets = target_effects or [0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]
    rows = []
    for effect in targets:
        required = ceil(
            len(values) * np.square(minimum_detectable_effect / abs(effect))
        )
        rows.append(
            {
                "target_mean_ic": float(effect),
                "approximate_required_weeks": int(required),
                "current_weeks": len(values),
                "alpha_two_sided": alpha,
                "desired_power": desired_power,
            }
        )
    summary = {
        "current_weeks": float(len(values)),
        "firm_week_rows": float(len(values) * 5),
        "hac_standard_error": float(test["standard_error"]),
        "minimum_detectable_mean_ic_80pct_power": float(minimum_detectable_effect),
        "observed_mean_ic": float(test["mean"]),
        "alpha_two_sided": alpha,
        "desired_power": desired_power,
    }
    return pd.DataFrame(rows), summary


def summarize_signal_with_hac(
    panel: pd.DataFrame,
    signal_columns: list[str],
    *,
    return_column: str = "idiosyncratic_return",
    hac_lags: int = 4,
) -> pd.DataFrame:
    """Return comparable HAC summaries for a list of rank signals."""

    rows = []
    for signal in signal_columns:
        ic = weekly_information_coefficients(
            panel, signal, return_column=return_column, min_companies=3
        )
        if ic.empty:
            rows.append({"signal": signal, "status": "unavailable"})
            continue
        result = newey_west_mean_test(ic["spearman_ic"], lags=hac_lags)
        rows.append(
            {
                "signal": signal,
                "status": "ok",
                **result,
                "median": float(ic["spearman_ic"].median()),
                "weekly_standard_deviation": float(
                    ic["spearman_ic"].std(ddof=1)
                ),
            }
        )
    return pd.DataFrame(rows)
