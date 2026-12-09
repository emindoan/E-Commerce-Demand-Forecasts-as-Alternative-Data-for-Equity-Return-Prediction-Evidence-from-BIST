import numpy as np
import pytest

from src.evaluation.calibration import select_event_threshold
from src.evaluation.metrics import (
    classification_metrics,
    regression_metrics,
    smape,
    wmape,
)


def test_regression_metrics_are_consistent():
    actual = np.array([0.0, 1.0, 2.0])
    prediction = np.array([0.0, 2.0, 1.0])
    metrics = regression_metrics(actual, prediction)

    assert wmape(actual, prediction) == pytest.approx(2 / 3)
    assert smape(actual, prediction) == pytest.approx(4 / 9)
    assert metrics["mae"] == pytest.approx(2 / 3)
    assert metrics["normalized_bias"] == pytest.approx(0.0)


def test_classification_metrics_include_probability_metrics():
    metrics = classification_metrics(
        [0, 0, 1, 1],
        [0, 1, 1, 1],
        [0.1, 0.6, 0.7, 0.9],
    )

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["recall"] == pytest.approx(1.0)
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["pr_auc"] <= 1


def test_threshold_selection_maximizes_f1():
    threshold, table = select_event_threshold(
        [0, 0, 1, 1],
        [0.10, 0.45, 0.55, 0.90],
        thresholds=[0.40, 0.50, 0.60],
    )

    assert threshold == pytest.approx(0.50)
    assert table.loc[table["threshold"] == threshold, "f1"].iloc[0] == pytest.approx(
        1.0
    )
