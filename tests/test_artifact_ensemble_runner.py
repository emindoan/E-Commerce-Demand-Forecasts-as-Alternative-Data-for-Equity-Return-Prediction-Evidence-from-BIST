import numpy as np

from src.training.artifact_ensemble_runner import ArtifactEnsembleRunner


def test_convex_weight_search_selects_best_component():
    runner = ArtifactEnsembleRunner.__new__(ArtifactEnsembleRunner)
    runner.config = {"weight_step": 0.5}
    actual = np.array([0.0, 2.0, 4.0])
    predictions = {
        "exact": actual.copy(),
        "high": actual + 2.0,
        "low": np.zeros_like(actual),
    }

    weights, search = runner._optimize_weights(actual, predictions)

    assert weights == {"exact": 1.0, "high": 0.0, "low": 0.0}
    assert search.iloc[0]["wmape"] == 0.0
    assert np.isclose(sum(weights.values()), 1.0)
