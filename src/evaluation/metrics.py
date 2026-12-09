"""Pure metric functions shared by every model and report."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    prediction = np.asarray(y_pred, dtype=float).reshape(-1)
    if actual.size != prediction.size:
        raise ValueError("y_true and y_pred must have the same length")
    if actual.size == 0:
        raise ValueError("Metrics cannot be calculated on an empty array")
    if not np.isfinite(actual).all() or not np.isfinite(prediction).all():
        raise ValueError("Metrics require finite y_true and y_pred values")
    return actual, prediction


def rmse(y_true, y_pred) -> float:
    actual, prediction = _arrays(y_true, y_pred)
    return float(np.sqrt(mean_squared_error(actual, prediction)))


def mae(y_true, y_pred) -> float:
    actual, prediction = _arrays(y_true, y_pred)
    return float(mean_absolute_error(actual, prediction))


def wmape(y_true, y_pred) -> float:
    """Weighted MAPE (also called WAPE); returned on a 0-1 scale."""

    actual, prediction = _arrays(y_true, y_pred)
    denominator = np.abs(actual).sum()
    if denominator == 0:
        return float("nan")
    return float(np.abs(actual - prediction).sum() / denominator)


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE returned on a 0-2 scale."""

    actual, prediction = _arrays(y_true, y_pred)
    denominator = np.abs(actual) + np.abs(prediction)
    terms = np.divide(
        2.0 * np.abs(actual - prediction),
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )
    return float(terms.mean())


def rmsle(y_true, y_pred) -> float:
    actual, prediction = _arrays(y_true, y_pred)
    if (actual < 0).any():
        raise ValueError("RMSLE is undefined for negative actual quantities")
    clipped_prediction = np.clip(prediction, 0, None)
    return float(
        np.sqrt(np.mean((np.log1p(actual) - np.log1p(clipped_prediction)) ** 2))
    )


def normalized_bias(y_true, y_pred) -> float:
    actual, prediction = _arrays(y_true, y_pred)
    denominator = np.abs(actual).sum()
    if denominator == 0:
        return float("nan")
    return float((prediction - actual).sum() / denominator)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "wmape": wmape(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "rmsle": rmsle(y_true, y_pred),
        "normalized_bias": normalized_bias(y_true, y_pred),
    }


def classification_metrics(y_true, y_pred, y_score=None) -> dict[str, float]:
    actual = np.asarray(y_true, dtype=int).reshape(-1)
    prediction = np.asarray(y_pred, dtype=int).reshape(-1)
    if actual.size != prediction.size or actual.size == 0:
        raise ValueError("Classification arrays must be non-empty and equally sized")

    result = {
        "accuracy": float(accuracy_score(actual, prediction)),
        "precision": float(precision_score(actual, prediction, zero_division=0)),
        "recall": float(recall_score(actual, prediction, zero_division=0)),
        "f1": float(f1_score(actual, prediction, zero_division=0)),
    }
    score = (
        prediction.astype(float)
        if y_score is None
        else np.asarray(y_score, dtype=float)
    )
    if np.unique(actual).size < 2:
        result.update({"roc_auc": float("nan"), "pr_auc": float("nan")})
    else:
        result.update(
            {
                "roc_auc": float(roc_auc_score(actual, score)),
                "pr_auc": float(average_precision_score(actual, score)),
            }
        )
    return result
