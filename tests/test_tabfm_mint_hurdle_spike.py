import numpy as np
import pandas as pd

from scripts.run_tabfm_mint_hurdle_spike import (
    classification_context,
    fit_spike_thresholds,
    limit_to_complete_weeks,
    select_probability_threshold,
    spike_labels,
)


def test_group_spike_thresholds_use_most_specific_reliable_level():
    frame = pd.DataFrame(
        {
            "company_name": ["A"] * 4 + ["B"] * 4,
            "buycat_name": ["x"] * 8,
        }
    )
    target = np.array([1, 2, 3, 100, 10, 20, 30, 40], dtype=float)
    model = fit_spike_thresholds(
        frame,
        target,
        quantile=0.75,
        minimum_quantity=1.0,
        min_group_rows=4,
        group_levels=[["company_name", "buycat_name"], ["company_name"]],
    )

    thresholds = model.thresholds(frame)
    assert np.allclose(thresholds[:4], 27.25)
    assert np.allclose(thresholds[4:], 32.5)
    assert spike_labels(frame, target, model).tolist() == [False, False, False, True, False, False, False, True]


def test_classification_context_retains_both_hurdle_classes():
    frame = pd.DataFrame(
        {
            "company_name": ["A"] * 40 + ["B"] * 40,
            "week_start_date": pd.date_range("2022-01-03", periods=80, freq="W-MON"),
        }
    )
    labels = np.array([0, 1] * 40)
    context = classification_context(frame, labels, max_rows=24, seed=7)

    assert len(context) == 24
    assert set(context["_stage_target"]) == {0, 1}
    assert set(context["company_name"]) == {"A", "B"}


def test_probability_threshold_selects_best_f1_and_week_limit_is_coherent():
    threshold, table = select_probability_threshold(
        np.array([0, 0, 1, 1], dtype=bool),
        np.array([0.1, 0.4, 0.6, 0.9]),
        [0.3, 0.5, 0.7],
    )
    assert threshold == 0.5
    assert table.loc[table["selected"], "f1"].iloc[0] == 1.0

    weeks = pd.to_datetime(["2024-01-01"] * 3 + ["2024-01-08"] * 3)
    limited = limit_to_complete_weeks(pd.DataFrame({"week_start_date": weeks}), 4)
    assert limited["week_start_date"].nunique() == 1
    assert len(limited) == 3
