import numpy as np
import pandas as pd

from src.analysis.p95_classifier_ablation import (
    HierarchicalP95SpikeLabeler,
    P95ClassifierAblation,
    combine_p95_point_forecast,
    probability_classification_metrics,
)


def test_hierarchical_p95_labeler_uses_specific_group_then_global_fallback():
    frame = pd.DataFrame(
        {
            "company_name": ["A"] * 4 + ["B"] * 4,
            "buycat_name": ["X"] * 4 + ["Y"] * 4,
        }
    )
    target = np.array([1, 2, 3, 100, 1, 2, 3, 4], dtype=float)
    labeler = HierarchicalP95SpikeLabeler(
        quantile=0.75,
        minimum_quantity=1,
        minimum_positive_rows=4,
        group_levels=[["company_name", "buycat_name"]],
    ).fit(frame, target)

    thresholds = labeler.thresholds(
        pd.DataFrame(
            {
                "company_name": ["A", "B", "C"],
                "buycat_name": ["X", "Y", "Z"],
            }
        )
    )

    assert thresholds[0] > thresholds[1]
    assert thresholds[2] == labeler.global_threshold_


def test_combine_p95_point_forecast_applies_soft_spike_and_hard_occurrence():
    result = combine_p95_point_forecast(
        occurrence_probability=[0.9, 0.4],
        spike_probability=[0.25, 0.75],
        normal_quantity=[10.0, 10.0],
        spike_quantity=[30.0, 30.0],
        occurrence_threshold=0.5,
    )
    np.testing.assert_allclose(result, [15.0, 0.0])


def test_probability_metrics_include_discrimination_and_calibration():
    metrics = probability_classification_metrics(
        [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], threshold=0.5
    )
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["brier_score"] < 0.05


def test_cv_summary_preserves_missing_resumed_fit_time():
    table = pd.DataFrame(
        {
            "task": ["occurrence", "occurrence"],
            "candidate": ["tabnet", "tabnet"],
            "fit_seconds": [np.nan, np.nan],
            "accuracy": [0.8, 0.9],
            "precision": [0.8, 0.9],
            "recall": [0.8, 0.9],
            "f1": [0.8, 0.9],
            "roc_auc": [0.8, 0.9],
            "pr_auc": [0.8, 0.9],
            "brier_score": [0.2, 0.1],
            "log_loss": [0.5, 0.4],
        }
    )

    summary = P95ClassifierAblation._classifier_cv_summary(None, table)

    assert np.isnan(summary.loc[0, "fit_seconds_total"])
