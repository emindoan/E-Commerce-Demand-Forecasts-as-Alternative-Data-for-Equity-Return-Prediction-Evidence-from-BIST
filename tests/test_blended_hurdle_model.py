import numpy as np
import pandas as pd

from src.models.base_model import BaseModel
from src.models.blended_hurdle_model import BlendedHurdleModel


class _DummyModel(BaseModel):
    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        self.model = True
        return self

    def predict(self, X):
        return X[self.config.get("prediction_column", "probability")].to_numpy()

    def predict_positive_probability(self, X):
        if self.config.get("task") != "classification":
            return None
        return X["probability"].to_numpy()


def test_blended_hurdle_selects_threshold_and_best_regressor(monkeypatch):
    monkeypatch.setattr(
        "src.models.model_registry.create_model",
        lambda name, config: _DummyModel(config),
    )
    model = BlendedHurdleModel(
        {
            "classifier": {"model": "dummy"},
            "regressors": {
                "exact": {"model": "dummy", "prediction_column": "exact"},
                "high": {"model": "dummy", "prediction_column": "high"},
            },
            "threshold_min": 0.1,
            "threshold_max": 0.9,
            "threshold_step": 0.1,
            "blend_step": 0.1,
            "prediction_mode": "hard_threshold",
        }
    )
    train = pd.DataFrame(
        {
            "probability": [0.9, 0.7, 0.3, 0.1],
            "exact": [10.0, 20.0, 1.0, 1.0],
            "high": [20.0, 40.0, 1.0, 1.0],
        }
    )
    target = np.array([10.0, 20.0, 0.0, 0.0])

    model.fit(train, target, train, target)

    assert model.blend_weights_ == {"exact": 1.0, "high": 0.0}
    np.testing.assert_allclose(model.predict(train), target)
    assert model.get_refit_config()["optimize_blend"] is False
