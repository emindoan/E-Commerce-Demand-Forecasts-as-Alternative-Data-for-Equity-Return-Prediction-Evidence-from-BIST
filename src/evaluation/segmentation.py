"""Quantity-segment and business-dimension performance tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import regression_metrics

FIXED_BINS = [-np.inf, 0, 10, 50, 100, 250, np.inf]
FIXED_LABELS = ["0", "1-10", "11-50", "51-100", "101-250", "250+"]


def quantity_segments(y) -> pd.Series:
    values = pd.Series(np.asarray(y, dtype=float))
    return pd.cut(
        values,
        bins=FIXED_BINS,
        labels=FIXED_LABELS,
        include_lowest=True,
        right=True,
    )


def _metric_row(actual: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    row: dict[str, float | int] = {
        "n_rows": int(actual.size),
        "actual_sum": float(actual.sum()),
        "prediction_sum": float(prediction.sum()),
        "zero_rate": float((actual == 0).mean()),
    }
    row.update(regression_metrics(actual, prediction))
    return row


def segment_metrics(y_true, y_pred, quantiles=(0.95, 0.99)) -> pd.DataFrame:
    actual = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    segments = quantity_segments(actual)
    rows: list[dict] = []

    for label in FIXED_LABELS:
        mask = np.asarray(segments == label)
        if mask.any():
            rows.append(
                {
                    "segment_type": "fixed",
                    "segment": label,
                    **_metric_row(actual[mask], prediction[mask]),
                }
            )

    positive_actual = actual[actual > 0]
    for quantile in quantiles:
        if positive_actual.size == 0:
            continue
        threshold = float(np.quantile(positive_actual, quantile))
        mask = actual >= threshold
        rows.append(
            {
                "segment_type": "positive_demand_quantile",
                "segment": f"P{int(quantile * 100)}+",
                "threshold": threshold,
                **_metric_row(actual[mask], prediction[mask]),
            }
        )
    return pd.DataFrame(rows)


def grouped_metrics(
    dataframe: pd.DataFrame,
    y_true,
    y_pred,
    group_column: str,
    min_rows: int = 1,
) -> pd.DataFrame:
    if group_column not in dataframe.columns:
        return pd.DataFrame()

    working = pd.DataFrame(
        {
            group_column: dataframe[group_column]
            .astype("string")
            .fillna("__MISSING__"),
            "actual": np.asarray(y_true, dtype=float),
            "prediction": np.asarray(y_pred, dtype=float),
        }
    )
    rows = []
    for group_value, group in working.groupby(group_column, observed=True, sort=False):
        if len(group) < min_rows:
            continue
        rows.append(
            {
                group_column: group_value,
                **_metric_row(
                    group["actual"].to_numpy(), group["prediction"].to_numpy()
                ),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        "actual_sum", ascending=False, ignore_index=True
    )
