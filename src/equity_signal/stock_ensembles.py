"""Leakage-controlled post-hoc stock-model ensembles and MIDAS diagnostics.

The functions in this module do not alter the sealed primary experiment.  They
combine already-produced OOT forecasts or fit explicitly post-hoc challengers
whose information sets are cut off at each signal timestamp.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.equity_signal.contracts import require_columns, require_unique
from src.equity_signal.statistics import (
    newey_west_mean_test,
    normal_two_sided_p_value,
)
from src.equity_signal.stock_models import build_stock_model_features

KEYS = ["company_name", "week_start_date"]


def fixed_weight_stock_ensembles(
    separate_predictions: pd.DataFrame,
    pooled_predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create fixed-weight ensembles on the exact common OOT observations.

    Weights are fixed by design, not estimated on the evaluation outcomes.
    The returned prediction panel also contains the matched zero forecast and
    component forecasts needed for honest loss comparisons.
    """

    required = [*KEYS, "model", "prediction", "actual_return"]
    require_columns(separate_predictions, required, "separate predictions")
    require_columns(pooled_predictions, required, "pooled predictions")
    require_unique(separate_predictions, [*KEYS, "model"], "separate predictions")
    require_unique(pooled_predictions, [*KEYS, "model"], "pooled predictions")

    separate = separate_predictions.loc[
        separate_predictions["model"].isin(["arx", "bayesian_ridge", "elastic_net"])
    ].copy()
    wide = separate.pivot(index=KEYS, columns="model", values="prediction")
    actual = separate.groupby(KEYS, observed=True)["actual_return"].agg(
        lambda values: values.iloc[0] if values.nunique() == 1 else np.nan
    )
    pooled = pooled_predictions.loc[
        pooled_predictions["model"].eq("pooled_bayes_full"),
        [*KEYS, "prediction", "actual_return"],
    ].set_index(KEYS)
    wide["pooled_bayes_full"] = pooled["prediction"]
    wide["actual_return"] = actual
    wide = wide.dropna()
    if not np.allclose(
        wide["actual_return"].to_numpy(float),
        pooled.loc[wide.index, "actual_return"].to_numpy(float),
    ):
        raise ValueError("Separate and pooled artifacts disagree on actual returns")

    formulas: dict[str, dict[str, float]] = {
        "ensemble_pool_separate_50_50": {
            "pooled_bayes_full": 0.5,
            "bayesian_ridge": 0.5,
        },
        "ensemble_linear_equal": {
            "arx": 1.0 / 3.0,
            "bayesian_ridge": 1.0 / 3.0,
            "elastic_net": 1.0 / 3.0,
        },
        "ensemble_panel_regularized_equal": {
            "pooled_bayes_full": 0.25,
            "arx": 0.25,
            "bayesian_ridge": 0.25,
            "elastic_net": 0.25,
        },
    }
    for model_name, weights in formulas.items():
        wide[model_name] = sum(
            weight * wide[component] for component, weight in weights.items()
        )

    component_names = ["arx", "bayesian_ridge", "elastic_net", "pooled_bayes_full"]
    rows: list[pd.DataFrame] = []
    reset = wide.reset_index()
    for model_name in [*component_names, *formulas]:
        frame = reset[[*KEYS, "actual_return", model_name]].rename(
            columns={model_name: "prediction"}
        )
        frame["model"] = (
            "separate_bayesian_ridge" if model_name == "bayesian_ridge" else model_name
        )
        rows.append(frame)
    zero = reset[[*KEYS, "actual_return"]].copy()
    zero["prediction"] = 0.0
    zero["model"] = "zero_return"
    rows.append(zero)
    predictions = pd.concat(rows, ignore_index=True)
    require_unique(predictions, [*KEYS, "model"], "fixed ensemble predictions")

    weight_rows = [
        {"ensemble": ensemble, "component": component, "weight": weight}
        for ensemble, weights in formulas.items()
        for component, weight in weights.items()
    ]
    return predictions.sort_values([*KEYS, "model"]), pd.DataFrame(weight_rows)


def base_error_correlation_matrix(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return the OOT forecast-error correlation matrix for base models."""

    require_columns(
        predictions, [*KEYS, "model", "prediction", "actual_return"], "predictions"
    )
    data = predictions.copy()
    data["error"] = data["actual_return"] - data["prediction"]
    wide = data.pivot(index=KEYS, columns="model", values="error")
    matrix = wide.corr()
    return matrix.rename_axis("model").reset_index()


def _residual_learner(name: str, random_state: int) -> Any:
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=3,
            num_leaves=7,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            verbosity=-1,
            n_jobs=1,
            random_state=random_state,
        )
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=3,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="reg:squarederror",
            n_jobs=1,
            random_state=random_state,
        )
    raise ValueError(f"Unknown residual learner: {name}")


def walk_forward_residual_hybrid(
    panel: pd.DataFrame,
    base_predictions: pd.DataFrame,
    *,
    learner: str,
    target_column: str = "idiosyncratic_return",
    lookback: int = 4,
    min_residual_weeks: int = 8,
    random_state: int = 17,
) -> pd.DataFrame:
    """Correct pooled Bayes with a tree trained only on earlier OOT residuals.

    During the warm-up, the correction is exactly zero.  Thereafter, a residual
    becomes eligible only after its target exit precedes the current signal
    timestamp.  Thus neither fitted Bayesian residuals nor future OOT outcomes
    enter the second stage.
    """

    if min_residual_weeks < 3:
        raise ValueError("min_residual_weeks must be at least 3")
    require_columns(
        base_predictions,
        [*KEYS, "prediction", "actual_return"],
        "base predictions",
    )
    require_unique(base_predictions, KEYS, "base predictions")
    prepared, feature_columns, _ = build_stock_model_features(
        panel, target_column=target_column, lookback=lookback
    )
    base = base_predictions[[*KEYS, "prediction", "actual_return"]].rename(
        columns={"prediction": "base_prediction"}
    )
    evaluation = prepared.merge(base, on=KEYS, how="inner", validate="one_to_one")
    categories = sorted(evaluation["company_name"].astype(str).unique())
    dummies = pd.get_dummies(
        pd.Categorical(evaluation["company_name"].astype(str), categories=categories),
        prefix="company_fe",
        drop_first=True,
        dtype=float,
    )
    evaluation = pd.concat(
        [evaluation.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1
    )
    model_columns = [*feature_columns, *dummies.columns.tolist()]
    output_rows: list[dict[str, Any]] = []
    for date, current in evaluation.groupby(
        "week_start_date", observed=True, sort=True
    ):
        signal_time = pd.to_datetime(
            current["signal_generated_at"].iloc[0], errors="raise", utc=True
        )
        earlier = evaluation.loc[evaluation["week_start_date"].lt(date)].copy()
        earlier_exit = pd.to_datetime(earlier["exit_date"], errors="raise", utc=True)
        earlier = earlier.loc[earlier_exit.lt(signal_time)].dropna(subset=model_columns)
        correction = np.zeros(len(current), dtype=float)
        active = earlier["week_start_date"].nunique() >= min_residual_weeks
        if active:
            earlier["base_residual"] = (
                earlier["actual_return"] - earlier["base_prediction"]
            )
            model = _residual_learner(learner, random_state)
            model.fit(
                earlier[model_columns].to_numpy(float),
                earlier["base_residual"].to_numpy(float),
            )
            correction = np.asarray(
                model.predict(current[model_columns].to_numpy(float)), dtype=float
            )
        for (_, row), value in zip(current.iterrows(), correction, strict=True):
            output_rows.append(
                {
                    "company_name": row["company_name"],
                    "week_start_date": row["week_start_date"],
                    "model": f"pooled_bayes_residual_{learner}",
                    "prediction": float(row["base_prediction"] + value),
                    "actual_return": float(row["actual_return"]),
                    "base_prediction": float(row["base_prediction"]),
                    "residual_correction": float(value),
                    "stage2_active": bool(active),
                    "stage2_train_rows": len(earlier) if active else 0,
                    "stage2_train_weeks": int(earlier["week_start_date"].nunique())
                    if active
                    else 0,
                }
            )
    output = pd.DataFrame(output_rows)
    require_unique(output, [*KEYS, "model"], "residual-hybrid predictions")
    return output.sort_values([*KEYS, "model"], ignore_index=True)


def walk_forward_partial_pooling_bayesian(
    panel: pd.DataFrame,
    *,
    target_column: str = "idiosyncratic_return",
    lookback: int = 4,
    min_train_observations: int = 260,
    firm_deviation_penalty_ratio: float = 10.0,
) -> pd.DataFrame:
    """Fit global slopes plus strongly shrunk company-specific slope deviations.

    The expanded Gaussian design is an empirical-Bayes partial-pooling model.
    Scaling each firm interaction by ``1/sqrt(kappa)`` makes its effective prior
    penalty ``kappa`` times the global-slope penalty while BayesianRidge learns
    the common precision from each expanding training window.
    """

    if firm_deviation_penalty_ratio <= 1.0:
        raise ValueError(
            "firm deviations must be more strongly penalized than global slopes"
        )
    prepared, feature_columns, _ = build_stock_model_features(
        panel, target_column=target_column, lookback=lookback
    )
    prepared["signal_generated_at"] = pd.to_datetime(
        prepared["signal_generated_at"], errors="raise", utc=True
    )
    prepared["_outcome_available"] = pd.to_datetime(
        prepared["exit_date"], errors="raise", utc=True
    )
    companies = sorted(prepared["company_name"].astype(str).unique())

    def design(
        frame: pd.DataFrame, feature_mean: np.ndarray, feature_scale: np.ndarray
    ) -> np.ndarray:
        standardized = (
            frame[feature_columns].to_numpy(float) - feature_mean
        ) / feature_scale
        names = frame["company_name"].astype(str).to_numpy()
        intercept_dummies = np.column_stack(
            [(names == company).astype(float) for company in companies[1:]]
        )
        deviations = np.concatenate(
            [
                standardized
                * (names == company)[:, None]
                / np.sqrt(firm_deviation_penalty_ratio)
                for company in companies
            ],
            axis=1,
        )
        return np.column_stack([standardized, intercept_dummies, deviations])

    rows: list[dict[str, Any]] = []
    evaluation = prepared.loc[prepared["_evaluation_row"].astype(bool)]
    for signal_time, current in evaluation.groupby(
        "signal_generated_at", observed=True, sort=True
    ):
        train = prepared.loc[prepared["_outcome_available"].lt(signal_time)].dropna(
            subset=[target_column, *feature_columns]
        )
        predict_rows = current.dropna(subset=[target_column, *feature_columns])
        if len(train) < min_train_observations or predict_rows.empty:
            continue
        feature_mean = train[feature_columns].mean().to_numpy(float)
        feature_scale = train[feature_columns].std(ddof=0).to_numpy(float)
        feature_scale[feature_scale <= 1e-12] = 1.0
        model = BayesianRidge()
        model.fit(
            design(train, feature_mean, feature_scale),
            train[target_column].to_numpy(float),
        )
        estimates = model.predict(design(predict_rows, feature_mean, feature_scale))
        for (_, row), estimate in zip(predict_rows.iterrows(), estimates, strict=True):
            rows.append(
                {
                    "company_name": row["company_name"],
                    "week_start_date": row["week_start_date"],
                    "model": "hierarchical_partial_pool_bayes",
                    "prediction": float(estimate),
                    "actual_return": float(row[target_column]),
                    "train_observations": len(train),
                    "train_end": pd.Timestamp(train["week_start_date"].max()),
                    "firm_deviation_penalty_ratio": float(firm_deviation_penalty_ratio),
                }
            )
    output = pd.DataFrame(rows)
    require_unique(output, [*KEYS, "model"], "partial-pooling predictions")
    return output.sort_values([*KEYS, "model"], ignore_index=True)


def _add_daily_almon_terms(
    panel: pd.DataFrame,
    market_prices: pd.DataFrame,
    *,
    daily_lags: int,
    polynomial_degree: int,
) -> tuple[pd.DataFrame, list[str]]:
    require_columns(panel, ["ticker", "entry_date"], "MIDAS panel")
    require_columns(
        market_prices,
        ["ticker", "trade_date", "close_adjusted"],
        "daily market prices",
    )
    prices = market_prices.copy().sort_values(["ticker", "trade_date"])
    prices["trade_date"] = pd.to_datetime(prices["trade_date"], errors="raise")
    prices["daily_close_return"] = prices.groupby("ticker", observed=True)[
        "close_adjusted"
    ].pct_change()
    lookup = {
        str(ticker): group.dropna(subset=["daily_close_return"])
        .set_index("trade_date")["daily_close_return"]
        .sort_index()
        for ticker, group in prices.groupby("ticker", observed=True)
    }
    names = [f"midas_daily_almon_p{degree}" for degree in range(polynomial_degree + 1)]
    values: list[list[float]] = []
    normalized_lags = np.arange(1, daily_lags + 1, dtype=float) / daily_lags
    for row in panel.itertuples(index=False):
        series = lookup[str(row.ticker)]
        lagged = series.loc[series.index < pd.Timestamp(row.entry_date)].tail(
            daily_lags
        )
        lagged_values = lagged.to_numpy(float)[::-1]
        if len(lagged_values) != daily_lags:
            values.append([np.nan] * len(names))
            continue
        values.append(
            [
                float(np.sum(lagged_values * normalized_lags**degree))
                for degree in range(polynomial_degree + 1)
            ]
        )
    output = panel.copy()
    output[names] = values
    return output, names


def _add_latest_quarterly_growth(
    panel: pd.DataFrame,
    quarterly_financials: pd.DataFrame,
    earnings_events: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["company_name", "report_year", "report_quarter"]
    require_columns(
        quarterly_financials,
        [*keys, "reported_revenue_cumulative"],
        "quarterly financials",
    )
    require_columns(earnings_events, [*keys, "published_at_utc"], "earnings events")
    events = earnings_events.sort_values("published_at_utc").drop_duplicates(
        keys, keep="first"
    )[keys + ["published_at_utc"]]
    finance = quarterly_financials.merge(
        events, on=keys, how="inner", validate="one_to_one"
    )
    finance = finance.sort_values(["company_name", "report_quarter", "report_year"])
    finance["quarterly_revenue_yoy"] = finance.groupby(
        ["company_name", "report_quarter"], observed=True
    )["reported_revenue_cumulative"].transform(
        lambda values: np.log(values / values.shift(1))
    )
    finance = finance.dropna(subset=["quarterly_revenue_yoy"]).sort_values(
        ["company_name", "published_at_utc"]
    )
    output = panel.copy()
    output["quarterly_revenue_yoy"] = np.nan
    for company, indexes in output.groupby(
        "company_name", observed=True
    ).groups.items():
        left = output.loc[indexes, ["signal_generated_at"]].copy()
        left["_row_index"] = left.index
        left = left.sort_values("signal_generated_at")
        right = finance.loc[
            finance["company_name"].eq(company),
            ["published_at_utc", "quarterly_revenue_yoy"],
        ].sort_values("published_at_utc")
        matched = pd.merge_asof(
            left,
            right,
            left_on="signal_generated_at",
            right_on="published_at_utc",
            direction="backward",
            allow_exact_matches=False,
        )
        output.loc[matched["_row_index"], "quarterly_revenue_yoy"] = matched[
            "quarterly_revenue_yoy"
        ].to_numpy(float)
    return output


def walk_forward_almon_midas_bayesian(
    panel: pd.DataFrame,
    market_prices: pd.DataFrame,
    quarterly_financials: pd.DataFrame,
    earnings_events: pd.DataFrame,
    *,
    target_column: str = "idiosyncratic_return",
    lookback: int = 4,
    daily_lags: int = 20,
    polynomial_degree: int = 2,
    min_train_observations: int = 260,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit a pooled linear Almon-MIDAS Bayesian sensitivity model.

    Daily close returns enter through polynomial distributed-lag terms; weekly
    demand and return lags remain at weekly frequency; the latest disclosed
    cumulative-revenue growth is held until the next statement.  Financial
    values are current standardized histories, so this is a timing-controlled
    sensitivity rather than an exact statement-vintage test.
    """

    prepared, weekly_columns, _ = build_stock_model_features(
        panel, target_column=target_column, lookback=lookback
    )
    prepared, daily_columns = _add_daily_almon_terms(
        prepared,
        market_prices,
        daily_lags=daily_lags,
        polynomial_degree=polynomial_degree,
    )
    prepared = _add_latest_quarterly_growth(
        prepared, quarterly_financials, earnings_events
    )
    categories = sorted(prepared["company_name"].astype(str).unique())
    dummies = pd.get_dummies(
        pd.Categorical(prepared["company_name"].astype(str), categories=categories),
        prefix="company_fe",
        drop_first=True,
        dtype=float,
    )
    prepared = pd.concat(
        [prepared.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1
    )
    model_columns = [
        *weekly_columns,
        *daily_columns,
        "quarterly_revenue_yoy",
        *dummies.columns.tolist(),
    ]
    prepared["signal_generated_at"] = pd.to_datetime(
        prepared["signal_generated_at"], errors="raise", utc=True
    )
    prepared["_outcome_available"] = pd.to_datetime(
        prepared["exit_date"], errors="raise", utc=True
    )
    rows: list[dict[str, Any]] = []
    evaluation = prepared.loc[prepared["_evaluation_row"].astype(bool)]
    for signal_time, current in evaluation.groupby(
        "signal_generated_at", observed=True, sort=True
    ):
        train = prepared.loc[prepared["_outcome_available"].lt(signal_time)].dropna(
            subset=[target_column, *model_columns]
        )
        predict_rows = current.dropna(subset=[target_column, *model_columns])
        if len(train) < min_train_observations or predict_rows.empty:
            continue
        model = make_pipeline(StandardScaler(), BayesianRidge())
        model.fit(
            train[model_columns].to_numpy(float),
            train[target_column].to_numpy(float),
        )
        estimates = model.predict(predict_rows[model_columns].to_numpy(float))
        for (_, row), estimate in zip(predict_rows.iterrows(), estimates, strict=True):
            rows.append(
                {
                    "company_name": row["company_name"],
                    "week_start_date": row["week_start_date"],
                    "model": "pooled_bayes_almon_midas",
                    "prediction": float(estimate),
                    "actual_return": float(row[target_column]),
                    "train_observations": len(train),
                    "train_end": pd.Timestamp(train["week_start_date"].max()),
                }
            )
    predictions = pd.DataFrame(rows)
    require_unique(predictions, [*KEYS, "model"], "MIDAS predictions")
    contract = {
        "daily_lags": int(daily_lags),
        "polynomial_degree": int(polynomial_degree),
        "daily_features": daily_columns,
        "weekly_features": weekly_columns,
        "quarterly_feature": "quarterly_revenue_yoy",
        "financial_vintage_status": "current_standardized_history_not_event_vintage",
        "minimum_training_observations": int(min_train_observations),
        "target_column": target_column,
    }
    return predictions.sort_values([*KEYS, "model"], ignore_index=True), contract


def paired_absolute_loss_hac(
    predictions: pd.DataFrame,
    comparisons: list[tuple[str, str]],
    *,
    hac_lags: int = 4,
) -> pd.DataFrame:
    """Test weekly mean absolute-loss differences for named model pairs."""

    require_columns(
        predictions, [*KEYS, "model", "prediction", "actual_return"], "predictions"
    )
    data = predictions.copy()
    data["absolute_error"] = (data["prediction"] - data["actual_return"]).abs()
    rows: list[dict[str, Any]] = []
    for left, right in comparisons:
        pivot = (
            data.loc[data["model"].isin([left, right])]
            .pivot(index=KEYS, columns="model", values="absolute_error")
            .dropna()
        )
        if pivot.empty or left not in pivot or right not in pivot:
            raise ValueError(f"No matched observations for {left} versus {right}")
        difference = pivot[left] - pivot[right]
        weekly = difference.groupby("week_start_date", observed=True).mean()
        test = newey_west_mean_test(weekly, lags=hac_lags)
        rows.append(
            {
                "comparison": f"{left}_minus_{right}",
                "left_model": left,
                "right_model": right,
                "negative_favors": left,
                "observations": len(pivot),
                "weeks": len(weekly),
                **test,
                "p_two_sided": normal_two_sided_p_value(test["t_stat"]),
            }
        )
    return pd.DataFrame(rows)
