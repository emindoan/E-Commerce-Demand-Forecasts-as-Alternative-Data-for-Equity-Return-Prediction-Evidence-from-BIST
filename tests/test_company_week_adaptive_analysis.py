import numpy as np
import pandas as pd

from src.analysis.company_week_adaptive_analysis import (
    add_reference_deltas,
    spike_labels,
    summarize_runs,
)


def test_spike_labels_become_less_frequent_as_ratio_increases():
    reference = np.array([100.0, 100.0, 100.0, 100.0])
    target = np.array([110.0, 130.0, 160.0, 220.0])

    low = spike_labels(reference, target, 1.2)
    high = spike_labels(reference, target, 2.0)

    assert low.sum() == 3
    assert high.sum() == 1
    assert np.all(high <= low)


def test_summary_and_reference_deltas_keep_cv_and_validation_separate():
    rows = []
    for variant, cv_values, validation in (
        ("full_system", [0.20, 0.30], 0.25),
        ("lightgbm_only", [0.35, 0.45], 0.40),
    ):
        for fold, value in enumerate(cv_values, start=1):
            rows.append(_metric_row(variant, "cv", fold, value))
        rows.append(_metric_row(variant, "validation", 0, validation))

    summary = summarize_runs(pd.DataFrame(rows), "variant")
    summary = add_reference_deltas(summary, "variant", "full_system")
    lightgbm = summary.loc[summary.variant == "lightgbm_only"].iloc[0]

    assert np.isclose(lightgbm.cv_wmape_mean, 0.40)
    assert np.isclose(lightgbm.validation_wmape, 0.40)
    assert np.isclose(lightgbm.validation_wmape_increase_vs_full, 0.15)


def _metric_row(variant, split, fold, wmape):
    return {
        "variant": variant,
        "split": split,
        "fold": fold,
        "fit_seconds": 2.0,
        "predict_seconds": 0.5,
        "model_size_mb": 1.0,
        "wmape": wmape,
        "smape": wmape,
        "mae": wmape,
        "rmse": wmape,
        "rmsle": wmape,
        "normalized_bias": 0.0,
    }
