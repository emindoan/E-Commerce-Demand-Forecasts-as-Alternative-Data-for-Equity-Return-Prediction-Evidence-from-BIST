"""TabNet occurrence plus a validation-weighted ensemble of quantity regressors."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.calibration import select_event_threshold
from src.evaluation.metrics import mae, rmse, smape, wmape
from src.models.base_model import BaseModel


class BlendedHurdleModel(BaseModel):
    """Fit one classifier and blend two or more positive-demand regressors."""

    def __init__(self, config=None):
        super().__init__(config)
        from src.models.model_registry import create_model

        classifier_config = deepcopy(self.config["classifier"])
        self.classifier_name = classifier_config.pop("model")
        classifier_config["task"] = "classification"
        self.classifier = create_model(self.classifier_name, classifier_config)

        configured_regressors = self.config.get("regressors", {})
        if len(configured_regressors) < 2:
            raise ValueError("BlendedHurdleModel requires at least two regressors")
        self.regressor_names = {}
        self.regressors = {}
        for label, supplied_config in configured_regressors.items():
            regressor_config = deepcopy(supplied_config)
            model_name = regressor_config.pop("model")
            regressor_config["task"] = "regression"
            self.regressor_names[label] = model_name
            self.regressors[label] = create_model(model_name, regressor_config)

        self.threshold = float(self.config.get("threshold", 0.5))
        self.prediction_mode = self.config.get("prediction_mode", "hard_threshold")
        if self.prediction_mode not in {"hard_threshold", "expected_value"}:
            raise ValueError(
                "prediction_mode must be 'hard_threshold' or 'expected_value'"
            )
        supplied_weights = self.config.get("blend_weights", {})
        if supplied_weights:
            self.blend_weights_ = self._normalize_weights(supplied_weights)
        else:
            equal = 1.0 / len(self.regressors)
            self.blend_weights_ = {label: equal for label in self.regressors}

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        target = np.asarray(y_train, dtype=float).reshape(-1)
        if not np.isfinite(target).all() or (target < 0).any():
            raise ValueError("Hurdle target must be finite and non-negative")
        train_event = (target > 0).astype("int8")
        valid_target = None
        valid_event = None
        if y_valid is not None:
            valid_target = np.asarray(y_valid, dtype=float).reshape(-1)
            valid_event = (valid_target > 0).astype("int8")
        self.classifier.fit(X_train, train_event, X_valid, valid_event)

        if (
            self.config.get("optimize_threshold", True)
            and X_valid is not None
            and valid_target is not None
            and np.unique(valid_event).size == 2
        ):
            step = float(self.config.get("threshold_step", 0.01))
            thresholds = np.arange(
                float(self.config.get("threshold_min", 0.05)),
                float(self.config.get("threshold_max", 0.95)) + step / 2,
                step,
            )
            self.threshold, self.threshold_optimization_ = select_event_threshold(
                valid_target,
                self.predict_positive_probability(X_valid),
                metric=self.config.get("threshold_metric", "f1"),
                thresholds=thresholds,
            )

        positive_train = target > 0
        if not positive_train.any():
            raise ValueError("Quantity regressors require positive training targets")
        positive_valid = valid_target > 0 if valid_target is not None else None
        has_positive_valid = positive_valid is not None and positive_valid.any()
        valid_positive_X = (
            X_valid.loc[positive_valid]
            if X_valid is not None and has_positive_valid
            else None
        )
        valid_positive_y = (
            valid_target[positive_valid] if has_positive_valid else None
        )
        for regressor in self.regressors.values():
            regressor.fit(
                X_train.loc[positive_train],
                target[positive_train],
                valid_positive_X,
                valid_positive_y,
            )

        if (
            self.config.get("optimize_blend", True)
            and X_valid is not None
            and valid_target is not None
        ):
            self._optimize_blend(X_valid, valid_target)
        self.model = {
            "classifier": self.classifier,
            "regressors": self.regressors,
        }
        return self

    def predict(self, X):
        probability = self.predict_positive_probability(X)
        conditional = self._conditional_prediction(X)
        if self.prediction_mode == "expected_value":
            return probability * conditional
        return np.where(probability >= self.threshold, conditional, 0.0)

    def predict_positive_probability(self, X):
        probability = self.classifier.predict_positive_probability(X)
        if probability is None:
            probability = self.classifier.predict(X)
        return np.asarray(probability, dtype=float).reshape(-1)

    @property
    def event_threshold(self):
        return self.threshold

    def get_refit_config(self):
        config = super().get_refit_config()
        classifier = self.classifier.get_refit_config()
        classifier["model"] = self.classifier_name
        config["classifier"] = classifier
        refit_regressors = {}
        for label, regressor in self.regressors.items():
            regressor_config = regressor.get_refit_config()
            regressor_config["model"] = self.regressor_names[label]
            refit_regressors[label] = regressor_config
        config["regressors"] = refit_regressors
        config["threshold"] = float(self.threshold)
        config["optimize_threshold"] = False
        config["blend_weights"] = {
            label: float(weight) for label, weight in self.blend_weights_.items()
        }
        config["optimize_blend"] = False
        return config

    def get_diagnostic_tables(self):
        tables = {}
        if hasattr(self, "threshold_optimization_"):
            tables["threshold_optimization"] = self.threshold_optimization_
        if hasattr(self, "blend_optimization_"):
            tables["blend_optimization"] = self.blend_optimization_
        tables["blend_weights"] = pd.DataFrame(
            [
                {"regressor": label, "weight": weight}
                for label, weight in self.blend_weights_.items()
            ]
        )
        for stage, model in {
            "classifier": self.classifier,
            **self.regressors,
        }.items():
            for name, table in model.get_diagnostic_tables().items():
                tables[f"{stage}_{name}"] = table
        return tables

    def get_feature_importance(self):
        tables = []
        for stage, model in {
            "classifier": self.classifier,
            **self.regressors,
        }.items():
            importance = model.get_feature_importance()
            if importance is not None:
                table = importance.copy()
                table.insert(0, "stage", stage)
                tables.append(table)
        return pd.concat(tables, ignore_index=True) if tables else None

    def save(self, path: str | Path) -> Path:
        for model in [self.classifier, *self.regressors.values()]:
            move_to_cpu = getattr(model, "move_to_cpu", None)
            if move_to_cpu is not None:
                move_to_cpu()
        return super().save(path)

    def _conditional_prediction(self, X, predictions=None, weights=None):
        predictions = predictions or {
            label: np.clip(regressor.predict(X), 0.0, None)
            for label, regressor in self.regressors.items()
        }
        weights = weights or self.blend_weights_
        result = np.zeros(len(X), dtype=float)
        for label, prediction in predictions.items():
            result += float(weights[label]) * np.asarray(prediction, dtype=float)
        return np.clip(result, 0.0, float(self.config.get("max_prediction", 10_000.0)))

    def _optimize_blend(self, X_valid, y_valid):
        labels = list(self.regressors)
        predictions = {
            label: np.clip(self.regressors[label].predict(X_valid), 0.0, None)
            for label in labels
        }
        probability = self.predict_positive_probability(X_valid)
        metric_name = self.config.get("blend_metric", "wmape")
        metrics = {"wmape": wmape, "mae": mae, "rmse": rmse, "smape": smape}
        if metric_name not in metrics:
            raise ValueError(f"Unsupported blend metric: {metric_name}")
        scorer = metrics[metric_name]
        rows = []
        if len(labels) == 2:
            step = float(self.config.get("blend_step", 0.05))
            for first_weight in np.arange(0.0, 1.0 + step / 2, step):
                weights = {
                    labels[0]: float(min(first_weight, 1.0)),
                    labels[1]: float(1.0 - min(first_weight, 1.0)),
                }
                conditional = self._conditional_prediction(
                    X_valid, predictions=predictions, weights=weights
                )
                final = self._apply_occurrence(probability, conditional)
                rows.append(
                    {
                        **{f"weight_{label}": weight for label, weight in weights.items()},
                        metric_name: scorer(y_valid, final),
                    }
                )
        else:
            candidates = [self.blend_weights_]
            for label in labels:
                candidates.append(
                    {candidate: float(candidate == label) for candidate in labels}
                )
            for weights in candidates:
                conditional = self._conditional_prediction(
                    X_valid, predictions=predictions, weights=weights
                )
                final = self._apply_occurrence(probability, conditional)
                rows.append(
                    {
                        **{f"weight_{label}": weight for label, weight in weights.items()},
                        metric_name: scorer(y_valid, final),
                    }
                )
        self.blend_optimization_ = pd.DataFrame(rows).sort_values(
            metric_name, ignore_index=True
        )
        best = self.blend_optimization_.iloc[0]
        self.blend_weights_ = {
            label: float(best[f"weight_{label}"]) for label in labels
        }

    def _apply_occurrence(self, probability, conditional):
        if self.prediction_mode == "expected_value":
            return probability * conditional
        return np.where(probability >= self.threshold, conditional, 0.0)

    def _normalize_weights(self, supplied):
        missing = sorted(set(self.regressors) - set(supplied))
        if missing:
            raise ValueError(f"Blend weights are missing regressors: {missing}")
        values = {label: max(float(supplied[label]), 0.0) for label in self.regressors}
        total = sum(values.values())
        if total <= 0:
            raise ValueError("At least one blend weight must be positive")
        return {label: value / total for label, value in values.items()}
