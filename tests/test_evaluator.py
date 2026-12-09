import json

import numpy as np
import pandas as pd

from src.evaluation.evaluator import Evaluator


def test_evaluator_writes_common_artifacts(tmp_path):
    frame = pd.DataFrame(
        {
            "sku": ["a", "a", "b", "b"],
            "mainCategoryId": [1, 1, 2, 2],
            "week_start_date": pd.date_range("2024-01-01", periods=4, freq="W-MON"),
        }
    )
    evaluator = Evaluator(save_plots=False)

    metrics = evaluator.evaluate(
        [0, 1, 5, 10],
        [0, 2, 4, 8],
        frame,
        "naive",
        tmp_path,
        "validation",
    )

    assert "wmape" in metrics
    assert (tmp_path / "validation_predictions.parquet").exists()
    assert (tmp_path / "validation_segment_metrics.csv").exists()
    assert (tmp_path / "validation_sku_metrics.csv").exists()
    payload = json.loads((tmp_path / "validation_metrics.json").read_text())
    assert payload["f1"] == metrics["f1"]


def test_evaluator_saves_quantiles_and_scenario_aggregates(tmp_path):
    frame = pd.DataFrame(
        {
            "company_name": ["c1", "c1"],
            "buycat_name": ["b1", "b1"],
            "week_start_date": pd.to_datetime(["2025-01-06", "2025-01-13"]),
        }
    )
    # Scenario alignment matters: aggregate P50 is 10, while summing row P50 is 0.
    samples = np.array([[0.0, 0.0, 10.0], [10.0, 0.0, 0.0]])
    quantiles = {
        q: np.quantile(samples, q, axis=1) for q in (0.10, 0.50, 0.90)
    }
    evaluator = Evaluator(save_plots=False)

    metrics = evaluator.evaluate(
        [4.0, 6.0],
        [5.0, 5.0],
        frame,
        "probabilistic",
        tmp_path,
        "test",
        quantile_predictions=quantiles,
        predictive_samples=samples,
    )

    predictions = pd.read_parquet(tmp_path / "test_predictions.parquet")
    aggregate = pd.read_csv(
        tmp_path / "test_company_name_horizon_probabilistic_metrics.csv"
    )
    assert {"prediction_p10", "prediction_p50", "prediction_p90"} <= set(
        predictions.columns
    )
    assert aggregate.loc[0, "prediction_p50"] == 10.0
    assert "prediction_interval_80_coverage" in metrics
    assert "company_name_horizon_p50_wmape" in metrics
