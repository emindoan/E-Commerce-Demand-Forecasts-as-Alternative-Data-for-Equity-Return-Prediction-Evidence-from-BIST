"""Threshold-selection and probability-calibration diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def select_event_threshold(
    y_true,
    probability,
    metric="f1",
    thresholds=None,
) -> tuple[float, pd.DataFrame]:
    """Choose a threshold on validation data, never on the final test data."""

    actual = (np.asarray(y_true, dtype=float) > 0).astype(int)
    score = np.asarray(probability, dtype=float)
    candidates = (
        np.linspace(0.05, 0.95, 91)
        if thresholds is None
        else np.asarray(thresholds, dtype=float)
    )
    scorers = {
        "f1": lambda truth, pred: f1_score(truth, pred, zero_division=0),
        "precision": lambda truth, pred: precision_score(truth, pred, zero_division=0),
        "recall": lambda truth, pred: recall_score(truth, pred, zero_division=0),
    }
    if metric not in scorers:
        raise ValueError(f"Unsupported threshold metric: {metric}")

    rows = []
    for threshold in candidates:
        predicted = (score >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "f1": float(f1_score(actual, predicted, zero_division=0)),
                "precision": float(precision_score(actual, predicted, zero_division=0)),
                "recall": float(recall_score(actual, predicted, zero_division=0)),
                "selection_score": float(scorers[metric](actual, predicted)),
            }
        )
    table = pd.DataFrame(rows)
    best_index = table["selection_score"].idxmax()
    return float(table.loc[best_index, "threshold"]), table


def calibration_table(y_true, probability, n_bins=10) -> pd.DataFrame:
    actual = (np.asarray(y_true, dtype=float) > 0).astype(int)
    score = np.clip(np.asarray(probability, dtype=float), 0, 1)
    bins = pd.cut(score, bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    return (
        pd.DataFrame({"bin": bins, "actual": actual, "probability": score})
        .groupby("bin", observed=True)
        .agg(
            n_rows=("actual", "size"),
            observed_positive_rate=("actual", "mean"),
            mean_probability=("probability", "mean"),
        )
        .reset_index()
    )
