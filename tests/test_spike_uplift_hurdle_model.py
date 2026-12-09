import numpy as np
import pandas as pd

from src.models.spike_uplift_hurdle_model import SpikeUpliftHurdleModel


class _ProbabilityStub:
    def __init__(self, probability):
        self.probability = probability

    def predict_positive_probability(self, X):
        return np.full(len(X), self.probability)


class _RegressorStub:
    def __init__(self, prediction):
        self.prediction = prediction

    def predict(self, X):
        return np.full(len(X), self.prediction)


def test_spike_thresholds_use_most_specific_reliable_group():
    model = SpikeUpliftHurdleModel.__new__(SpikeUpliftHurdleModel)
    model.spike_quantile = 0.75
    model.minimum_spike_quantity = 10.0
    model.min_group_positive_rows = 3
    model.spike_group_levels = [
        ["company_name", "buycat_name"],
        ["buycat_name"],
    ]
    frame = pd.DataFrame(
        {
            "company_name": ["a"] * 4 + ["b"] * 4,
            "buycat_name": ["x"] * 4 + ["x"] * 4,
        }
    )
    target = np.array([1.0, 2.0, 3.0, 40.0, 10.0, 20.0, 30.0, 100.0])

    model._fit_spike_thresholds(frame, target)
    thresholds = model._row_spike_thresholds(frame)
    labels = model._spike_labels(frame, target)

    assert thresholds[0] != thresholds[4]
    assert labels.tolist() == [False, False, False, True, False, False, False, True]


def test_predictive_samples_represent_occurrence_and_spike_mixture():
    model = SpikeUpliftHurdleModel.__new__(SpikeUpliftHurdleModel)
    model.config = {
        "random_seed": 7,
        "round_predictive_samples": True,
        "max_prediction": 100.0,
        "prediction_quantiles": [0.10, 0.50, 0.90],
    }
    model.probabilistic_forecast = True
    model.predictive_draws = 200
    model.predictive_batch_size = 8
    model.normal_log_sigma_ = 0.10
    model.spike_log_sigma_ = 0.20
    model.occurrence_classifier = _ProbabilityStub(0.60)
    model.spike_classifier = _ProbabilityStub(0.25)
    model.normal_regressors = {"normal": _RegressorStub(2.0)}
    model.spike_regressors = {"spike": _RegressorStub(20.0)}
    model.normal_weights_ = {"normal": 1.0}
    model.spike_weights_ = {"spike": 1.0}
    frame = pd.DataFrame(index=range(5))

    samples = model.predict_samples(frame)
    quantiles = model.predict_quantiles(frame, samples=samples)

    assert samples.shape == (5, 200)
    assert np.array_equal(samples, model.predict_samples(frame))
    assert (samples == 0).any()
    assert (samples >= 10).any()
    assert np.all(quantiles[0.10] <= quantiles[0.50])
    assert np.all(quantiles[0.50] <= quantiles[0.90])
