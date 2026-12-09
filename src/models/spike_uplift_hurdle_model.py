"""Probabilistic normal/spike mixture for zero-heavy demand forecasting."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from src.evaluation.calibration import calibration_table, select_event_threshold
from src.evaluation.metrics import classification_metrics, wmape
from src.models.base_model import BaseModel


class SpikeUpliftHurdleModel(BaseModel):
    """Occurrence hurdle with separate normal and spike quantity experts."""

    def __init__(self, config=None):
        super().__init__(config)
        from src.models.model_registry import create_model

        self.threshold = float(self.config.get("threshold", 0.5))
        self.prediction_mode = self.config.get("prediction_mode", "hard_threshold")
        if self.prediction_mode not in {"hard_threshold", "expected_value"}:
            raise ValueError(
                "prediction_mode must be 'hard_threshold' or 'expected_value'"
            )
        self.spike_quantile = float(self.config.get("spike_quantile", 0.95))
        if not 0.5 < self.spike_quantile < 1.0:
            raise ValueError("spike_quantile must be between 0.5 and 1.0")
        self.spike_group_levels = [
            list(level) for level in self.config.get("spike_group_levels", [])
        ]
        self.min_group_positive_rows = int(
            self.config.get("min_group_positive_rows", 100)
        )
        self.minimum_spike_quantity = float(
            self.config.get("minimum_spike_quantity", 10.0)
        )
        self.spike_probability_threshold = float(
            self.config.get("spike_probability_threshold", 0.5)
        )
        self.probabilistic_forecast = bool(
            self.config.get("probabilistic_forecast", True)
        )
        self.predictive_draws = int(self.config.get("predictive_draws", 100))
        if self.predictive_draws < 2:
            raise ValueError("predictive_draws must be at least 2")
        self.predictive_batch_size = int(
            self.config.get("predictive_batch_size", 8192)
        )
        if self.predictive_batch_size < 1:
            raise ValueError("predictive_batch_size must be positive")

        occurrence_config = deepcopy(self.config["occurrence_classifier"])
        self.occurrence_name = occurrence_config.pop("model")
        occurrence_config["task"] = "classification"
        self._apply_runtime_overrides(self.occurrence_name, occurrence_config)
        self.occurrence_classifier = create_model(
            self.occurrence_name, occurrence_config
        )

        spike_classifier_config = deepcopy(self.config["spike_classifier"])
        self.spike_classifier_name = spike_classifier_config.pop("model")
        spike_classifier_config["task"] = "classification"
        self._apply_runtime_overrides(
            self.spike_classifier_name, spike_classifier_config
        )
        self.spike_classifier = create_model(
            self.spike_classifier_name, spike_classifier_config
        )

        normal_configs = self.config["normal_regressors"]
        spike_configs = self.config["spike_regressors"]
        if self.config.get("tree_only_tuning", False):
            normal_configs = self._tree_only(normal_configs, "normal")
            spike_configs = self._tree_only(spike_configs, "spike")
        self.normal_regressor_names, self.normal_regressors = self._create_children(
            normal_configs, create_model
        )
        self.spike_regressor_names, self.spike_regressors = self._create_children(
            spike_configs, create_model
        )
        self.normal_weights_ = self._initial_weights(
            self.normal_regressors, self.config.get("normal_weights", {})
        )
        self.spike_weights_ = self._initial_weights(
            self.spike_regressors, self.config.get("spike_weights", {})
        )

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        target = np.asarray(y_train, dtype=float).reshape(-1)
        if len(X_train) != len(target):
            raise ValueError("X_train and y_train must have equal lengths")
        if not np.isfinite(target).all() or (target < 0).any():
            raise ValueError("Demand target must be finite and non-negative")
        valid_target = (
            None
            if y_valid is None
            else np.asarray(y_valid, dtype=float).reshape(-1)
        )
        train_positive = target > 0
        if not train_positive.any():
            raise ValueError("Spike hurdle requires positive training quantities")

        valid_positive = valid_target > 0 if valid_target is not None else None
        valid_event = None if valid_target is None else valid_positive.astype("int8")
        self.occurrence_classifier.fit(
            X_train,
            train_positive.astype("int8"),
            X_valid,
            valid_event,
        )
        if (
            self.config.get("optimize_threshold", True)
            and X_valid is not None
            and valid_target is not None
            and np.unique(valid_event).size == 2
        ):
            probability = self._occurrence_probability(X_valid)
            step = float(self.config.get("threshold_step", 0.01))
            thresholds = np.arange(
                float(self.config.get("threshold_min", 0.05)),
                float(self.config.get("threshold_max", 0.95)) + step / 2,
                step,
            )
            self.threshold, self.threshold_optimization_ = select_event_threshold(
                valid_target,
                probability,
                metric=self.config.get("threshold_metric", "f1"),
                thresholds=thresholds,
            )

        self._fit_spike_thresholds(X_train, target)
        train_spike = train_positive & self._spike_labels(X_train, target)
        train_normal = train_positive & ~train_spike
        if not train_spike.any() or not train_normal.any():
            raise ValueError("Both normal and spike regimes need training rows")
        valid_spike = (
            None
            if valid_target is None
            else valid_positive & self._spike_labels(X_valid, valid_target)
        )
        valid_normal = (
            None if valid_target is None else valid_positive & ~valid_spike
        )

        self.spike_classifier.fit(
            X_train.loc[train_positive],
            train_spike[train_positive].astype("int8"),
            X_valid.loc[valid_positive]
            if X_valid is not None and valid_positive is not None
            else None,
            valid_spike[valid_positive].astype("int8")
            if valid_spike is not None
            else None,
        )
        self._evaluate_spike_classifier(
            X_valid,
            valid_positive,
            valid_spike,
        )

        self._fit_regime(
            "normal",
            self.normal_regressors,
            X_train,
            target,
            train_normal,
            X_valid,
            valid_target,
            valid_normal,
        )
        self._fit_regime(
            "spike",
            self.spike_regressors,
            X_train,
            target,
            train_spike,
            X_valid,
            valid_target,
            valid_spike,
        )
        self._fit_predictive_distribution(
            X_train,
            target,
            train_normal,
            train_spike,
            X_valid,
            valid_target,
            valid_normal,
            valid_spike,
        )
        self.model = {
            "occurrence_classifier": self.occurrence_classifier,
            "spike_classifier": self.spike_classifier,
            "normal_regressors": self.normal_regressors,
            "spike_regressors": self.spike_regressors,
        }
        self.regime_summary_ = pd.DataFrame(
            [
                {
                    "split": "train",
                    "positive_rows": int(train_positive.sum()),
                    "normal_rows": int(train_normal.sum()),
                    "spike_rows": int(train_spike.sum()),
                    "spike_rate_given_positive": float(
                        train_spike.sum() / train_positive.sum()
                    ),
                },
                {
                    "split": "validation",
                    "positive_rows": 0
                    if valid_positive is None
                    else int(valid_positive.sum()),
                    "normal_rows": 0 if valid_normal is None else int(valid_normal.sum()),
                    "spike_rows": 0 if valid_spike is None else int(valid_spike.sum()),
                    "spike_rate_given_positive": np.nan
                    if valid_positive is None or not valid_positive.any()
                    else float(valid_spike.sum() / valid_positive.sum()),
                },
            ]
        )
        return self

    def predict(self, X):
        (
            occurrence_probability,
            spike_probability,
            normal_prediction,
            spike_prediction,
        ) = self._conditional_components(X)
        conditional = (
            (1.0 - spike_probability) * normal_prediction
            + spike_probability * spike_prediction
        )
        conditional = np.clip(
            conditional, 0.0, float(self.config.get("max_prediction", 20_000.0))
        )
        if self.prediction_mode == "expected_value":
            return occurrence_probability * conditional
        return np.where(occurrence_probability >= self.threshold, conditional, 0.0)

    def predict_samples(self, X, n_samples=None):
        """Draw zero/normal/spike scenarios for P10/P50/P90 forecasts.

        The point model remains unchanged.  Predictive scenarios use calibrated
        occurrence and spike probabilities plus validation-calibrated log-scale
        residual dispersion for each quantity regime.
        """

        if not getattr(
            self,
            "probabilistic_forecast",
            bool(self.config.get("probabilistic_forecast", True)),
        ):
            return None
        draws = (
            int(getattr(self, "predictive_draws", 100))
            if n_samples is None
            else int(n_samples)
        )
        if draws < 2:
            raise ValueError("At least two predictive draws are required")
        (
            occurrence_probability,
            spike_probability,
            normal_prediction,
            spike_prediction,
        ) = self._conditional_components(X)
        normal_sigma = float(
            getattr(
                self,
                "normal_log_sigma_",
                self.config.get("normal_log_sigma", 0.65),
            )
        )
        spike_sigma = float(
            getattr(
                self,
                "spike_log_sigma_",
                self.config.get("spike_log_sigma", 1.00),
            )
        )
        maximum = float(self.config.get("max_prediction", 20_000.0))
        round_samples = bool(self.config.get("round_predictive_samples", True))
        seed = int(self.config.get("random_seed", 42)) + 20_000
        rng = np.random.default_rng(seed)
        scenarios = np.empty((len(X), draws), dtype=np.float32)

        batch_size = int(getattr(self, "predictive_batch_size", 8192))
        for start in range(0, len(X), batch_size):
            stop = min(start + batch_size, len(X))
            occurrence = rng.random((stop - start, draws)) < occurrence_probability[
                start:stop, None
            ]
            spike = rng.random((stop - start, draws)) < spike_probability[
                start:stop, None
            ]
            mean = np.where(
                spike,
                spike_prediction[start:stop, None],
                normal_prediction[start:stop, None],
            )
            sigma = np.where(spike, spike_sigma, normal_sigma)
            positive_mean = mean > 0
            safe_mean = np.maximum(mean, 1e-8)
            location = np.log(safe_mean) - 0.5 * np.square(sigma)
            sampled = np.exp(location + sigma * rng.standard_normal(mean.shape))
            sampled = np.where(occurrence & positive_mean, sampled, 0.0)
            if round_samples:
                sampled = np.where(
                    occurrence & positive_mean,
                    np.maximum(1.0, np.rint(sampled)),
                    0.0,
                )
            scenarios[start:stop] = np.clip(sampled, 0.0, maximum).astype(
                np.float32
            )
        return scenarios

    def predict_positive_probability(self, X):
        return self._occurrence_probability(X)

    def predict_spike_probability(self, X):
        probability = self.spike_classifier.predict_positive_probability(X)
        if probability is None:
            probability = self.spike_classifier.predict(X)
        return np.clip(np.asarray(probability, dtype=float).reshape(-1), 0.0, 1.0)

    @property
    def event_threshold(self):
        return self.threshold

    def get_refit_config(self):
        config = super().get_refit_config()
        occurrence = self.occurrence_classifier.get_refit_config()
        occurrence["model"] = self.occurrence_name
        config["occurrence_classifier"] = occurrence
        spike_classifier = self.spike_classifier.get_refit_config()
        spike_classifier["model"] = self.spike_classifier_name
        config["spike_classifier"] = spike_classifier
        config["normal_regressors"] = self._refit_children(
            self.normal_regressors, self.normal_regressor_names
        )
        config["spike_regressors"] = self._refit_children(
            self.spike_regressors, self.spike_regressor_names
        )
        config["normal_weights"] = self.normal_weights_
        config["spike_weights"] = self.spike_weights_
        config["optimize_regime_weights"] = False
        config["spike_probability_threshold"] = float(
            self.spike_probability_threshold
        )
        config["optimize_spike_threshold"] = False
        config["threshold"] = float(self.threshold)
        config["optimize_threshold"] = False
        if hasattr(self, "normal_log_sigma_") and hasattr(self, "spike_log_sigma_"):
            config["normal_log_sigma"] = float(self.normal_log_sigma_)
            config["spike_log_sigma"] = float(self.spike_log_sigma_)
            config["freeze_predictive_dispersion"] = True
        return config

    def get_diagnostic_tables(self):
        tables = {
            "spike_thresholds": self.spike_threshold_table_,
            "regime_summary": self.regime_summary_,
            "normal_weights": self._weight_table(self.normal_weights_),
            "spike_weights": self._weight_table(self.spike_weights_),
        }
        if hasattr(self, "threshold_optimization_"):
            tables["threshold_optimization"] = self.threshold_optimization_
        if hasattr(self, "spike_threshold_optimization_"):
            tables["spike_threshold_optimization"] = (
                self.spike_threshold_optimization_
            )
        if hasattr(self, "spike_classification_metrics_"):
            tables["spike_classification_metrics"] = (
                self.spike_classification_metrics_
            )
        if hasattr(self, "spike_probability_calibration_"):
            tables["spike_probability_calibration"] = (
                self.spike_probability_calibration_
            )
        if hasattr(self, "normal_weight_optimization_"):
            tables["normal_weight_optimization"] = self.normal_weight_optimization_
        if hasattr(self, "spike_weight_optimization_"):
            tables["spike_weight_optimization"] = self.spike_weight_optimization_
        if hasattr(self, "predictive_distribution_"):
            tables["predictive_distribution"] = self.predictive_distribution_
        for stage, model in self._all_children().items():
            for name, table in model.get_diagnostic_tables().items():
                tables[f"{stage}_{name}"] = table
        return tables

    def get_feature_importance(self):
        tables = []
        for stage, model in self._all_children().items():
            importance = model.get_feature_importance()
            if importance is not None:
                table = importance.copy()
                table.insert(0, "stage", stage)
                tables.append(table)
        return pd.concat(tables, ignore_index=True) if tables else None

    def move_to_cpu(self):
        for model in self._all_children().values():
            move = getattr(model, "move_to_cpu", None)
            if move is not None:
                move()
        return self

    def save(self, path):
        self.move_to_cpu()
        return super().save(path)

    def _fit_spike_thresholds(self, X, target):
        missing = sorted(
            {column for level in self.spike_group_levels for column in level}
            - set(X.columns)
        )
        if missing:
            raise ValueError(f"Spike hierarchy columns are missing: {missing}")
        positive = target > 0
        global_threshold = max(
            float(np.quantile(target[positive], self.spike_quantile)),
            self.minimum_spike_quantity,
        )
        self.global_spike_threshold_ = global_threshold
        self.spike_threshold_maps_ = []
        rows = [
            {
                "level": "global",
                "group": "__GLOBAL__",
                "positive_rows": int(positive.sum()),
                "threshold": global_threshold,
            }
        ]
        positive_frame = X.loc[positive].copy()
        positive_frame["__target__"] = target[positive]
        for level in self.spike_group_levels:
            mapping = {}
            grouped = positive_frame.groupby(level, observed=True, dropna=False)[
                "__target__"
            ]
            for key, values in grouped:
                if len(values) < self.min_group_positive_rows:
                    continue
                normalized_key = self._normalized_key(key)
                threshold = max(
                    float(
                        np.quantile(values.to_numpy(float), self.spike_quantile)
                    ),
                    self.minimum_spike_quantity,
                )
                mapping[normalized_key] = threshold
                rows.append(
                    {
                        "level": "+".join(level),
                        "group": "|".join(normalized_key),
                        "positive_rows": len(values),
                        "threshold": threshold,
                    }
                )
            self.spike_threshold_maps_.append((level, mapping))
        self.spike_threshold_table_ = pd.DataFrame(rows)

    def _row_spike_thresholds(self, X):
        thresholds = np.full(len(X), self.global_spike_threshold_, dtype=float)
        assigned = np.zeros(len(X), dtype=bool)
        for level, mapping in self.spike_threshold_maps_:
            keys = self._row_keys(X, level)
            for index, key in enumerate(keys):
                if not assigned[index] and key in mapping:
                    thresholds[index] = mapping[key]
                    assigned[index] = True
        return thresholds

    def _spike_labels(self, X, target):
        values = np.asarray(target, dtype=float).reshape(-1)
        return (values > 0) & (values >= self._row_spike_thresholds(X))

    def _fit_regime(
        self,
        regime,
        regressors,
        X_train,
        target,
        train_mask,
        X_valid,
        valid_target,
        valid_mask,
    ):
        has_valid = valid_mask is not None and valid_mask.any()
        for model in regressors.values():
            model.fit(
                X_train.loc[train_mask],
                target[train_mask],
                X_valid.loc[valid_mask] if X_valid is not None and has_valid else None,
                valid_target[valid_mask] if has_valid else None,
            )
        if (
            self.config.get("optimize_regime_weights", True)
            and X_valid is not None
            and has_valid
        ):
            predictions = {
                name: np.clip(model.predict(X_valid.loc[valid_mask]), 0.0, None)
                for name, model in regressors.items()
            }
            weights, table = self._optimize_weights(
                valid_target[valid_mask], predictions
            )
            setattr(self, f"{regime}_weights_", weights)
            setattr(self, f"{regime}_weight_optimization_", table)

    def _occurrence_probability(self, X):
        probability = self.occurrence_classifier.predict_positive_probability(X)
        if probability is None:
            probability = self.occurrence_classifier.predict(X)
        return np.clip(np.asarray(probability, dtype=float).reshape(-1), 0.0, 1.0)

    def _conditional_components(self, X):
        occurrence_probability = self._occurrence_probability(X)
        spike_probability = self.predict_spike_probability(X)
        normal_prediction = self._regime_prediction(
            X, self.normal_regressors, self.normal_weights_
        )
        spike_prediction = self._regime_prediction(
            X, self.spike_regressors, self.spike_weights_
        )
        maximum = float(self.config.get("max_prediction", 20_000.0))
        return (
            occurrence_probability,
            spike_probability,
            np.clip(normal_prediction, 0.0, maximum),
            np.clip(spike_prediction, 0.0, maximum),
        )

    def _fit_predictive_distribution(
        self,
        X_train,
        target,
        train_normal,
        train_spike,
        X_valid=None,
        valid_target=None,
        valid_normal=None,
        valid_spike=None,
    ):
        default_normal = float(self.config.get("normal_log_sigma", 0.65))
        default_spike = float(self.config.get("spike_log_sigma", 1.00))
        minimum = float(self.config.get("minimum_log_sigma", 0.10))
        maximum = float(self.config.get("maximum_log_sigma", 2.50))
        if minimum <= 0 or maximum < minimum:
            raise ValueError("Invalid predictive log-sigma bounds")
        minimum_rows = int(self.config.get("minimum_dispersion_rows", 50))
        frozen = bool(self.config.get("freeze_predictive_dispersion", False))

        rows = []
        for regime, regressors, weights, train_mask, valid_mask, fallback in (
            (
                "normal",
                self.normal_regressors,
                self.normal_weights_,
                train_normal,
                valid_normal,
                default_normal,
            ),
            (
                "spike",
                self.spike_regressors,
                self.spike_weights_,
                train_spike,
                valid_spike,
                default_spike,
            ),
        ):
            train_count = int(np.asarray(train_mask).sum())
            valid_count = (
                0 if valid_mask is None else int(np.asarray(valid_mask).sum())
            )
            if frozen or not self.probabilistic_forecast:
                sigma = float(np.clip(fallback, minimum, maximum))
                source = (
                    "frozen_validation_dispersion"
                    if frozen
                    else "configured_fallback"
                )
                calibration_count = 0
            else:
                use_validation = (
                    X_valid is not None
                    and valid_target is not None
                    and valid_mask is not None
                    and valid_count >= minimum_rows
                )
                calibration_X = X_valid if use_validation else X_train
                calibration_target = valid_target if use_validation else target
                calibration_mask = valid_mask if use_validation else train_mask
                calibration_count = valid_count if use_validation else train_count
                prediction = self._regime_prediction(
                    calibration_X.loc[calibration_mask], regressors, weights
                )
                residual = np.log1p(calibration_target[calibration_mask]) - np.log1p(
                    np.clip(prediction, 0.0, None)
                )
                if calibration_count >= 2:
                    estimated = float(np.sqrt(np.mean(np.square(residual))))
                    sigma = float(np.clip(estimated, minimum, maximum))
                    source = (
                        "validation_log1p_rmse"
                        if use_validation
                        else "train_log1p_rmse"
                    )
                else:
                    sigma = float(np.clip(fallback, minimum, maximum))
                    source = "configured_fallback"
            setattr(self, f"{regime}_log_sigma_", sigma)
            rows.append(
                {
                    "regime": regime,
                    "train_rows": train_count,
                    "validation_rows": valid_count,
                    "calibration_rows": calibration_count,
                    "log_sigma": sigma,
                    "source": source,
                }
            )
        self.predictive_distribution_ = pd.DataFrame(rows)

    def _evaluate_spike_classifier(self, X_valid, valid_positive, valid_spike):
        if (
            X_valid is None
            or valid_positive is None
            or valid_spike is None
            or not valid_positive.any()
        ):
            return
        actual = valid_spike[valid_positive].astype("int8")
        probability = self.predict_spike_probability(X_valid.loc[valid_positive])
        if (
            self.config.get("optimize_spike_threshold", True)
            and np.unique(actual).size == 2
        ):
            step = float(self.config.get("spike_threshold_step", 0.01))
            thresholds = np.arange(
                float(self.config.get("spike_threshold_min", 0.02)),
                float(self.config.get("spike_threshold_max", 0.80)) + step / 2,
                step,
            )
            (
                self.spike_probability_threshold,
                self.spike_threshold_optimization_,
            ) = select_event_threshold(
                actual,
                probability,
                metric=self.config.get("spike_threshold_metric", "f1"),
                thresholds=thresholds,
            )
        predicted = probability >= self.spike_probability_threshold
        metrics = classification_metrics(actual, predicted, probability)
        self.spike_classification_metrics_ = pd.DataFrame(
            [
                {
                    "threshold": self.spike_probability_threshold,
                    "positive_rows": len(actual),
                    "spike_rows": int(actual.sum()),
                    "spike_rate": float(actual.mean()),
                    **metrics,
                }
            ]
        )
        self.spike_probability_calibration_ = calibration_table(actual, probability)

    @staticmethod
    def _regime_prediction(X, regressors, weights):
        result = np.zeros(len(X), dtype=float)
        for name, model in regressors.items():
            result += weights[name] * np.clip(model.predict(X), 0.0, None)
        return result

    def _optimize_weights(self, actual, predictions):
        names = list(predictions)
        matrix = np.column_stack([predictions[name] for name in names])
        step = float(self.config.get("regime_weight_step", 0.05))
        units = round(1.0 / step)
        if not np.isclose(units * step, 1.0):
            raise ValueError("regime_weight_step must divide 1.0")
        rows = []
        for allocation in self._simplex_allocations(units, len(names)):
            weights = np.asarray(allocation, dtype=float) / units
            score = wmape(actual, matrix @ weights)
            rows.append(
                {
                    **{
                        f"weight_{name}": float(weight)
                        for name, weight in zip(names, weights, strict=True)
                    },
                    "wmape": score,
                }
            )
        table = pd.DataFrame(rows).sort_values("wmape", ignore_index=True)
        best = table.iloc[0]
        return (
            {name: float(best[f"weight_{name}"]) for name in names},
            table,
        )

    @classmethod
    def _simplex_allocations(cls, units, dimensions):
        if dimensions == 1:
            yield (units,)
            return
        for first in range(units + 1):
            for remainder in cls._simplex_allocations(units - first, dimensions - 1):
                yield (first, *remainder)

    @staticmethod
    def _normalized_key(key):
        values = key if isinstance(key, tuple) else (key,)
        return tuple("__MISSING__" if pd.isna(value) else str(value) for value in values)

    @classmethod
    def _row_keys(cls, X, level):
        values = X[level].astype("string").fillna("__MISSING__")
        return [tuple(row) for row in values.itertuples(index=False, name=None)]

    def _create_children(self, configs, factory):
        names = {}
        models = {}
        for label, supplied in configs.items():
            child_config = deepcopy(supplied)
            model_name = child_config.pop("model")
            child_config["task"] = "regression"
            self._apply_runtime_overrides(model_name, child_config)
            names[label] = model_name
            models[label] = factory(model_name, child_config)
        return names, models

    @staticmethod
    def _tree_only(configs, regime):
        selected = {
            label: config
            for label, config in configs.items()
            if config.get("model") == "lightgbm"
        }
        if not selected:
            raise ValueError(
                f"tree_only_tuning requires a LightGBM {regime} regressor"
            )
        return selected

    def _apply_runtime_overrides(self, model_name, child_config):
        if model_name == "hierarchical_bayesian_regressor":
            for key in ("advi_iterations", "posterior_draws", "predictive_draws"):
                if key in self.config:
                    child_config[key] = self.config[key]
        if model_name in {"tabnet", "fttransformer"}:
            runtime_fit = self.config.get("fit_params", {})
            for key in ("max_epochs", "patience"):
                if key in runtime_fit:
                    child_config.setdefault("fit_params", {})[key] = runtime_fit[key]

    @staticmethod
    def _initial_weights(models, supplied):
        if supplied:
            missing = sorted(set(models) - set(supplied))
            if missing:
                raise ValueError(f"Initial regime weights are missing: {missing}")
            weights = {name: max(float(supplied[name]), 0.0) for name in models}
            total = sum(weights.values())
            if total <= 0:
                raise ValueError("At least one regime weight must be positive")
            return {name: value / total for name, value in weights.items()}
        equal = 1.0 / len(models)
        return {name: equal for name in models}

    @staticmethod
    def _weight_table(weights):
        return pd.DataFrame(
            [{"regressor": name, "weight": weight} for name, weight in weights.items()]
        )

    @staticmethod
    def _refit_children(models, names):
        result = {}
        for label, model in models.items():
            config = model.get_refit_config()
            config["model"] = names[label]
            result[label] = config
        return result

    def _all_children(self):
        return {
            "occurrence_classifier": self.occurrence_classifier,
            "spike_classifier": self.spike_classifier,
            **{
                f"normal_{name}": model
                for name, model in self.normal_regressors.items()
            },
            **{
                f"spike_{name}": model
                for name, model in self.spike_regressors.items()
            },
        }
