"""Two-stage occurrence/quantity model using the common adapter contract."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from src.evaluation.calibration import select_event_threshold
from src.models.base_model import BaseModel


class HurdleModel(BaseModel):
    """Fit occurrence on all rows and quantity on actual-positive rows."""

    def __init__(self, config=None):
        super().__init__(config)
        from src.models.model_registry import create_model

        classifier_config = deepcopy(self.config["classifier"])
        regressor_config = deepcopy(self.config["regressor"])
        self.classifier_name = classifier_config.pop("model")
        self.regressor_name = regressor_config.pop("model")
        classifier_config["task"] = "classification"
        regressor_config["task"] = "regression"
        self.classifier = create_model(self.classifier_name, classifier_config)
        self.regressor = create_model(self.regressor_name, regressor_config)
        self.threshold = float(self.config.get("threshold", 0.5))
        self.prediction_mode = self.config.get("prediction_mode", "hard_threshold")
        if self.prediction_mode not in {"hard_threshold", "expected_value"}:
            raise ValueError(
                "prediction_mode must be 'hard_threshold' or 'expected_value'"
            )

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        train_target = np.asarray(y_train, dtype=float)
        train_event = (train_target > 0).astype(int)
        valid_event = None if y_valid is None else (np.asarray(y_valid) > 0).astype(int)
        self.classifier.fit(X_train, train_event, X_valid, valid_event)

        if (
            self.config.get("optimize_threshold", True)
            and X_valid is not None
            and y_valid is not None
            and np.unique(valid_event).size == 2
        ):
            probability = self.classifier.predict_positive_probability(X_valid)
            if probability is None:
                probability = self.classifier.predict(X_valid)
            step = float(self.config.get("threshold_step", 0.01))
            thresholds = np.arange(
                float(self.config.get("threshold_min", 0.05)),
                float(self.config.get("threshold_max", 0.95)) + step / 2,
                step,
            )
            self.threshold, self.threshold_optimization_ = select_event_threshold(
                y_valid,
                probability,
                metric=self.config.get("threshold_metric", "f1"),
                thresholds=thresholds,
            )

        positive_train = train_target > 0
        if not positive_train.any():
            raise ValueError("Hurdle quantity stage requires positive training targets")
        positive_valid = (
            None if y_valid is None else np.asarray(y_valid, dtype=float) > 0
        )
        has_positive_validation = positive_valid is not None and positive_valid.any()
        regression_valid_X = (
            X_valid.loc[positive_valid]
            if X_valid is not None and has_positive_validation
            else None
        )
        regression_valid_y = (
            np.asarray(y_valid)[positive_valid]
            if y_valid is not None and has_positive_validation
            else None
        )
        self.regressor.fit(
            X_train.loc[positive_train],
            train_target[positive_train],
            regression_valid_X,
            regression_valid_y,
        )
        self.model = {"classifier": self.classifier, "regressor": self.regressor}
        return self

    def predict(self, X):
        probability = self.predict_positive_probability(X)
        conditional_quantity = np.clip(self.regressor.predict(X), 0, None)
        if self.prediction_mode == "expected_value":
            return probability * conditional_quantity
        return np.where(probability >= self.threshold, conditional_quantity, 0.0)

    def predict_positive_probability(self, X):
        probability = self.classifier.predict_positive_probability(X)
        if probability is None:
            probability = self.classifier.predict(X)
        return np.asarray(probability, dtype=float)

    @property
    def event_threshold(self):
        return self.threshold

    def get_refit_config(self):
        config = super().get_refit_config()
        classifier_config = self.classifier.get_refit_config()
        classifier_config["model"] = self.classifier_name
        regressor_config = self.regressor.get_refit_config()
        regressor_config["model"] = self.regressor_name
        config["classifier"] = classifier_config
        config["regressor"] = regressor_config
        config["threshold"] = float(self.threshold)
        config["optimize_threshold"] = False
        return config

    def get_diagnostic_tables(self):
        if hasattr(self, "threshold_optimization_"):
            return {"threshold_optimization": self.threshold_optimization_}
        return {}

    def get_feature_importance(self):
        tables = []
        for stage, model in (
            ("classifier", self.classifier),
            ("regressor", self.regressor),
        ):
            importance = model.get_feature_importance()
            if importance is not None:
                importance = importance.copy()
                importance.insert(0, "stage", stage)
                tables.append(importance)
        return pd.concat(tables, ignore_index=True) if tables else None
