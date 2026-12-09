"""Matched issuer-week return-model comparisons for the thesis design."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, LinearRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PUBLIC = ["stock_ret_5d_prior", "stock_ret_20d_prior", "market_ret_5d_prior", "market_ret_20d_prior"]
MACRO = ["cpi_yoy_log", "real_sector_confidence_sa", "expected_total_orders_next_3m_sa"]
ACTIVITY = ["log_current_platform_qty", "platform_qty_growth4_asinh"]
P95 = "p95_adaptive_signal"
CONSENSUS = "log_bloomberg_sales_consensus"
ALMON = ["almon_0", "almon_1", "almon_2"]
ALTERNATIVES = ["p95_raw_signal", "lag1_adaptive_signal", "fourweek_adaptive_signal"]
REVENUE_CONTROLS = ["log_current_platform_revenue", "log_lag1_platform_revenue"]


def _transformer(features: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), features),
        ("issuer", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["company_name"]),
    ])


def _estimators() -> dict[str, Callable[[], object]]:
    return {
        "bayesian_ridge": BayesianRidge,
        "ols_arx": LinearRegression,
        "ridge": lambda: Ridge(alpha=1.0),
        "elastic_net": lambda: ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=20000),
        "pls_two_components": lambda: PLSRegression(n_components=2, scale=False),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=8, max_features=0.8,
            random_state=20261129, n_jobs=1,
        ),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(
            max_iter=100, max_leaf_nodes=5, min_samples_leaf=15,
            l2_regularization=1.0, learning_rate=0.05, random_state=20261129,
        ),
    }


def _predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    features: list[str],
    estimator: str,
) -> np.ndarray:
    y = train[target].to_numpy(float)
    if estimator == "historical_mean":
        return np.full(len(test), y.mean())
    if estimator == "pooled_partial_50_50":
        return (_predict(train, test, target, features, "bayesian_ridge")
                + _predict(train, test, target, features, "partial_pool_bayesian")) / 2
    if estimator == "separate_bayesian":
        output = np.empty(len(test), dtype=float)
        for issuer in test.company_name.unique():
            fit = train.loc[train.company_name.eq(issuer)]
            score = test.company_name.eq(issuer).to_numpy()
            if fit.empty:
                raise ValueError(f"No training history for {issuer}")
            transformer = _transformer(features)
            x_fit = transformer.fit_transform(fit)
            x_score = transformer.transform(test.loc[score])
            model = BayesianRidge().fit(x_fit, fit[target].to_numpy(float))
            output[score] = model.predict(x_score)
        return output
    transformer = _transformer(features)
    x_fit = np.asarray(transformer.fit_transform(train), dtype=float)
    x_score = np.asarray(transformer.transform(test), dtype=float)
    if estimator == "partial_pool_bayesian":
        # Firm-specific slope deviations have one-tenth the common-slope
        # prior variance when the interaction columns are divided by sqrt(10).
        n_numeric = len(features)
        for x in (x_fit, x_score):
            if x.shape[1] <= n_numeric:
                raise ValueError("No issuer indicators for partial pooling")
        def expand(x: np.ndarray) -> np.ndarray:
            deviations = [
                x[:, :n_numeric] * x[:, n_numeric + i, None] / np.sqrt(10.0)
                for i in range(x.shape[1] - n_numeric)
            ]
            return np.column_stack([x, *deviations])
        x_fit, x_score = expand(x_fit), expand(x_score)
        model = BayesianRidge()
    else:
        model = _estimators()[estimator]()
    model.fit(x_fit, y)
    return np.asarray(model.predict(x_score), dtype=float).reshape(-1)


def evaluate_stock_panel(
    panel: pd.DataFrame,
    *,
    target: str = "is_adjusted_close_return",
    train_year: int = 2025,
    test_year: int = 2026,
    consensus_max_age_days: int = 28,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit on one year and score matched following-year issuer-week rows.

    Every specification within a panel uses the same test keys. Consensus
    specifications use their own dated-consensus subset and fit rows.
    """
    required = {"company_name", "week_start_date", target, *PUBLIC, *MACRO, *ACTIVITY, P95}
    missing = sorted(required.difference(panel))
    if missing:
        raise ValueError(f"Stock panel is missing columns: {missing}")
    data = panel.copy()
    data["week_start_date"] = pd.to_datetime(data.week_start_date, errors="raise")
    if data.duplicated(["company_name", "week_start_date"]).any():
        raise ValueError("Duplicate issuer-week in stock panel")
    if data.company_name.isna().any():
        raise ValueError("Issuer labels must be present")
    data = data.loc[data.week_start_date.dt.year.isin([train_year, test_year])].copy()
    if data.empty or not np.isfinite(pd.to_numeric(data[target], errors="coerce")).all():
        raise ValueError("Training and test return targets must be finite")

    base = PUBLIC + MACRO + ACTIVITY
    specs: list[tuple[str, str, list[str], str]] = [
        ("full", "historical_mean", [], "historical_mean"),
        ("full", "M1", PUBLIC + MACRO, "bayesian_ridge"),
    ]
    for name, estimator in _estimators().items():
        for block, features in (("M2", base), ("M3", base + [P95])):
            specs.append(("full", block, features, name))
    for name in ("partial_pool_bayesian", "separate_bayesian"):
        for block, features in (("M2", base), ("M3", base + [P95])):
            specs.append(("full", block, features, name))
    for block, features in (("M2", base), ("M3", base + [P95])):
        specs.append(("full", block, features, "pooled_partial_50_50"))
    for alternative in ALTERNATIVES:
        if alternative in data:
            specs.append(("full", f"M3_{alternative}", base + [alternative], "bayesian_ridge"))
    for control in REVENUE_CONTROLS:
        if control in data:
            specs.extend([
                ("full", f"M2_{control}", base + [control], "bayesian_ridge"),
                ("full", f"M3_{control}", base + [control, P95], "bayesian_ridge"),
            ])
    if all(column in data for column in ALMON):
        specs.append(("full", "M3_almon", base + [P95] + ALMON, "bayesian_ridge"))
        specs.append(("full", "M2_almon", base + ALMON, "bayesian_ridge"))
        if "quarterly_revenue_yoy" in data:
            specs.extend([
                ("full", "M2_almon_kap", base + ALMON + ["quarterly_revenue_yoy"], "bayesian_ridge"),
                ("full", "M3_almon_kap", base + ALMON + ["quarterly_revenue_yoy", P95], "bayesian_ridge"),
            ])
    consensus_sample = None
    if CONSENSUS in data:
        if not {"safe_date", "as_of_date"}.issubset(data):
            raise ValueError("Consensus comparisons require safe_date and as_of_date")
        if consensus_max_age_days < 0:
            raise ValueError("Consensus maximum age cannot be negative")
        data["safe_date"] = pd.to_datetime(data.safe_date, errors="coerce")
        data["as_of_date"] = pd.to_datetime(data.as_of_date, errors="coerce")
        age = (data.safe_date - data.as_of_date).dt.days
        if (data[CONSENSUS].notna() & age.lt(0)).any():
            raise ValueError("Consensus as_of_date is later than the forecast safe_date")
        valid_consensus = (data[CONSENSUS].notna() & age.between(0, consensus_max_age_days))
        consensus_sample = data.loc[valid_consensus]
        for name in ("bayesian_ridge", "ols_arx"):
            for block, features in (("C2", base + [CONSENSUS]),
                                    ("C3", base + [CONSENSUS, P95])):
                specs.append(("consensus", block, features, name))
        for alternative in ALTERNATIVES:
            if alternative in data:
                specs.append(("consensus", f"C3_{alternative}", base + [CONSENSUS, alternative], "bayesian_ridge"))
        for control in REVENUE_CONTROLS:
            if control in data:
                specs.extend([
                    ("consensus", f"C2_{control}", base + [CONSENSUS, control], "bayesian_ridge"),
                    ("consensus", f"C3_{control}", base + [CONSENSUS, control, P95], "bayesian_ridge"),
                ])

    # Project only on the fit year; the test year cannot influence the residual.
    for population, baseline_features, residual_name in (
        ("full", base, "M3_orthogonal"),
        ("consensus", base + [CONSENSUS], "C3_orthogonal"),
    ):
        sample = data if population == "full" else consensus_sample
        if sample is None or sample.empty:
            continue
        train = sample.loc[sample.week_start_date.dt.year.eq(train_year)]
        if train.empty:
            continue
        transformer = _transformer(baseline_features)
        x_train = transformer.fit_transform(train)
        x_all = transformer.transform(sample)
        projection = BayesianRidge().fit(x_train, train[P95].to_numpy(float))
        data.loc[sample.index, f"{population}_orthogonal_p95"] = (
            sample[P95].to_numpy(float) - projection.predict(x_all)
        )
        if population == "consensus":
            consensus_sample = data.loc[sample.index].copy()
        specs.append((population, residual_name,
                      baseline_features + [f"{population}_orthogonal_p95"], "bayesian_ridge"))

    metrics: list[dict] = []
    predictions: list[pd.DataFrame] = []
    for population, block, features, estimator in specs:
        sample = data if population == "full" else consensus_sample
        train = sample.loc[sample.week_start_date.dt.year.eq(train_year)]
        test = sample.loc[sample.week_start_date.dt.year.eq(test_year)]
        if train.empty or test.empty:
            if population == "consensus":
                continue
            raise ValueError("Both training and test years need issuer-week rows")
        prediction = _predict(train, test, target, features, estimator)
        truth = test[target].to_numpy(float)
        historical = np.full(len(test), train[target].to_numpy(float).mean())
        historical_mse = float(np.mean((truth - historical) ** 2))
        predicted_sign = prediction > 0
        actual_sign = truth > 0
        metrics.append({
            "population": population, "block": block, "estimator": estimator,
            "target": target, "train_year": train_year, "test_year": test_year,
            "train_rows": len(train), "test_rows": len(test),
            "mae": float(np.mean(np.abs(truth - prediction))),
            "rmse": float(np.sqrt(np.mean((truth - prediction) ** 2))),
            "r2_vs_historical_mean": float(1 - np.mean((truth - prediction) ** 2) / historical_mse)
            if historical_mse > 0 else np.nan,
            "direction_accuracy": float(np.mean(predicted_sign == actual_sign)),
            "positive_recall": float(np.mean(predicted_sign[actual_sign])) if actual_sign.any() else np.nan,
            "negative_recall": float(np.mean(~predicted_sign[~actual_sign])) if (~actual_sign).any() else np.nan,
            "balanced_direction_accuracy": float(
                balanced_accuracy_score(actual_sign, predicted_sign)
            ) if np.unique(actual_sign).size == 2 else np.nan,
        })
        scored = test[["company_name", "week_start_date"]].copy()
        scored["target"] = target
        scored["population"] = population
        scored["block"] = block
        scored["estimator"] = estimator
        scored["prediction"] = prediction
        scored["actual"] = truth
        predictions.append(scored)
    return pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True)
