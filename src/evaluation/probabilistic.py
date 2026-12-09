"""Probabilistic forecast metrics and scenario-consistent aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import regression_metrics


def quantile_label(quantile: float) -> str:
    """Return a stable column suffix such as ``p10`` or ``p2_5``."""

    percentage = 100.0 * float(quantile)
    if np.isclose(percentage, round(percentage)):
        return f"p{round(percentage)}"
    return f"p{percentage:g}".replace(".", "_")


def pinball_errors(y_true, y_pred, quantile: float) -> np.ndarray:
    """Return observation-level asymmetric quantile losses."""

    actual = np.asarray(y_true, dtype=float).reshape(-1)
    prediction = np.asarray(y_pred, dtype=float).reshape(-1)
    if actual.size != prediction.size or actual.size == 0:
        raise ValueError("Pinball arrays must be non-empty and equally sized")
    quantile = float(quantile)
    if not 0.0 < quantile < 1.0:
        raise ValueError("Pinball quantile must be strictly between 0 and 1")
    residual = actual - prediction
    return np.maximum(quantile * residual, (quantile - 1.0) * residual)


def pinball_loss(y_true, y_pred, quantile: float) -> float:
    return float(pinball_errors(y_true, y_pred, quantile).mean())


def normalized_pinball_loss(y_true, y_pred, quantile: float) -> float:
    """Pinball loss normalized by total absolute demand (0-1 scale)."""

    actual = np.asarray(y_true, dtype=float).reshape(-1)
    denominator = np.abs(actual).sum()
    if denominator == 0:
        return float("nan")
    return float(pinball_errors(actual, y_pred, quantile).sum() / denominator)


def interval_score(y_true, lower, upper, alpha: float = 0.20) -> np.ndarray:
    """Observation-level central prediction interval score (lower is better)."""

    actual = np.asarray(y_true, dtype=float).reshape(-1)
    lower = np.asarray(lower, dtype=float).reshape(-1)
    upper = np.asarray(upper, dtype=float).reshape(-1)
    if actual.size != lower.size or actual.size != upper.size or actual.size == 0:
        raise ValueError("Interval arrays must be non-empty and equally sized")
    if not 0.0 < alpha < 1.0:
        raise ValueError("Interval alpha must be strictly between 0 and 1")
    width = upper - lower
    below_penalty = (2.0 / alpha) * (lower - actual) * (actual < lower)
    above_penalty = (2.0 / alpha) * (actual - upper) * (actual > upper)
    return width + below_penalty + above_penalty


def probabilistic_metrics(
    y_true, quantile_predictions: dict[float, np.ndarray]
) -> dict[str, float]:
    """Calculate quantile, median and central-interval metrics."""

    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predictions = {
        float(quantile): np.asarray(values, dtype=float).reshape(-1)
        for quantile, values in quantile_predictions.items()
    }
    if any(len(values) != len(actual) for values in predictions.values()):
        raise ValueError("Every quantile prediction must match actual length")
    if any(not np.isfinite(values).all() for values in predictions.values()):
        raise ValueError("Quantile predictions contain NaN or infinite values")

    result: dict[str, float] = {}
    for quantile in sorted(predictions):
        label = quantile_label(quantile)
        result[f"pinball_{label}"] = pinball_loss(
            actual, predictions[quantile], quantile
        )
        result[f"normalized_pinball_{label}"] = normalized_pinball_loss(
            actual, predictions[quantile], quantile
        )

    median = predictions.get(0.50)
    if median is not None:
        result.update(
            {
                f"p50_{name}": value
                for name, value in regression_metrics(actual, median).items()
            }
        )

    lower = predictions.get(0.10)
    upper = predictions.get(0.90)
    if lower is not None and upper is not None:
        covered = (actual >= lower) & (actual <= upper)
        scores = interval_score(actual, lower, upper, alpha=0.20)
        result.update(
            {
                "prediction_interval_80_coverage": float(covered.mean()),
                "prediction_interval_80_mean_width": float((upper - lower).mean()),
                "prediction_interval_80_normalized_width": _normalized_sum(
                    upper - lower, actual
                ),
                "prediction_interval_80_below_rate": float((actual < lower).mean()),
                "prediction_interval_80_above_rate": float((actual > upper).mean()),
                "interval_score_80": float(scores.mean()),
                "normalized_interval_score_80": _normalized_sum(scores, actual),
                "quantile_crossing_rate": float((lower > upper).mean()),
            }
        )
        if median is not None:
            wis = (0.5 * np.abs(actual - median) + 0.10 * scores) / 1.5
            result["wis_80"] = float(wis.mean())
            result["normalized_wis_80"] = _normalized_sum(wis, actual)
    return result


def aggregate_predictive_scenarios(
    dataframe: pd.DataFrame,
    y_true,
    point_prediction,
    predictive_samples,
    group_column: str,
    date_column: str,
    level: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Aggregate scenarios before taking quantiles.

    Summing row-level P10/P50/P90 values is statistically invalid.  This function
    first sums every predictive scenario within a business group and then computes
    the aggregate distribution.
    """

    if group_column not in dataframe.columns:
        return pd.DataFrame(), {}
    if level not in {"horizon", "week", "month"}:
        raise ValueError("Aggregation level must be horizon, week or month")
    if level != "horizon" and date_column not in dataframe.columns:
        return pd.DataFrame(), {}

    actual = np.asarray(y_true, dtype=float).reshape(-1)
    point = np.asarray(point_prediction, dtype=float).reshape(-1)
    samples = np.asarray(predictive_samples, dtype=float)
    if samples.ndim != 2 or samples.shape[0] != len(actual):
        raise ValueError("Predictive samples must have shape (n_rows, n_samples)")
    if len(point) != len(actual) or len(dataframe) != len(actual):
        raise ValueError("Aggregation inputs must have the same row count")

    keys = pd.DataFrame(
        {
            group_column: dataframe[group_column]
            .reset_index(drop=True)
            .astype("string")
            .fillna("__MISSING__")
        }
    )
    key_columns = [group_column]
    if level != "horizon":
        dates = pd.to_datetime(
            dataframe[date_column].reset_index(drop=True), errors="raise"
        )
        period_column = date_column if level == "week" else "month"
        keys[period_column] = (
            dates.dt.strftime("%Y-%m-%d")
            if level == "week"
            else dates.dt.to_period("M").astype("string")
        )
        key_columns.append(period_column)

    codes = keys.groupby(
        key_columns, observed=True, dropna=False, sort=False
    ).ngroup().to_numpy()
    n_groups = int(codes.max()) + 1
    group_keys = (
        keys.assign(__group_code=codes)
        .drop_duplicates("__group_code")
        .sort_values("__group_code", ignore_index=True)
    )
    aggregated_samples = np.zeros(
        (n_groups, samples.shape[1]), dtype=np.float64
    )
    np.add.at(aggregated_samples, codes, samples)
    aggregated_actual = np.bincount(codes, weights=actual, minlength=n_groups)
    aggregated_point = np.bincount(codes, weights=point, minlength=n_groups)
    row_count = np.bincount(codes, minlength=n_groups)
    quantiles = {
        quantile: np.quantile(aggregated_samples, quantile, axis=1)
        for quantile in (0.10, 0.50, 0.90)
    }

    table = group_keys[key_columns].copy()
    table["n_rows"] = row_count
    table["actual"] = aggregated_actual
    table["prediction"] = aggregated_point
    table["absolute_error"] = np.abs(aggregated_actual - aggregated_point)
    for quantile, values in quantiles.items():
        label = quantile_label(quantile)
        table[f"prediction_{label}"] = values
        table[f"pinball_{label}"] = pinball_errors(
            aggregated_actual, values, quantile
        )
    table["prediction_interval_80_covered"] = (
        (aggregated_actual >= quantiles[0.10])
        & (aggregated_actual <= quantiles[0.90])
    )
    table["prediction_interval_80_width"] = quantiles[0.90] - quantiles[0.10]

    summary = regression_metrics(aggregated_actual, aggregated_point)
    summary = {f"point_{key}": value for key, value in summary.items()}
    summary.update(probabilistic_metrics(aggregated_actual, quantiles))
    summary["n_groups"] = float(n_groups)
    return table.sort_values("actual", ascending=False, ignore_index=True), summary


def _normalized_sum(values, actual) -> float:
    denominator = np.abs(np.asarray(actual, dtype=float)).sum()
    if denominator == 0:
        return float("nan")
    return float(np.asarray(values, dtype=float).sum() / denominator)
