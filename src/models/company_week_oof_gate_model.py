"""Leakage-safe OOF gate for company-week mixture-of-experts forecasts."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import classification_metrics, wmape
from src.models.base_model import BaseModel
from src.training.time_series_cv import ExpandingWindowSplitter


class CompanyWeekOOFExpertGateModel(BaseModel):
    """Route between an adaptive forecast and a learned specialist.

    The classifier target is not a generic spike label.  It is one when a
    specialist forecast produced by a model that did not train on that row beats
    the causal adaptive forecast by the configured margin.  These temporal OOF
    expert forecasts keep the gate target free of in-sample specialist leakage.
    """

    weight_column = "__gate_sample_weight"

    def __init__(self, config=None):
        super().__init__(config)
        from src.models.model_registry import create_model

        self.company_column = self.config.get("company_column", "company_name")
        self.time_column = self.config.get("time_column", "time_index")
        self.normal_point_column = self.config.get(
            "normal_point_column", "adaptive_bottom_up_point"
        )
        self.normal_quantile_columns = {
            float(quantile): column
            for quantile, column in self.config.get(
                "normal_quantile_columns",
                {
                    0.10: "adaptive_bottom_up_p10",
                    0.50: "adaptive_bottom_up_p50",
                    0.90: "adaptive_bottom_up_p90",
                },
            ).items()
        }

        classifier_config = deepcopy(self.config["gate_classifier"])
        self.classifier_name = classifier_config.pop("model")
        classifier_config["task"] = "classification"
        classifier_config["sample_weight_column"] = self.weight_column
        self.classifier_config = classifier_config
        self.classifier_: BaseModel | None = None
        self.constant_gate_probability_: float | None = None

        specialist_config = deepcopy(self.config["specialist"])
        self.specialist_name = specialist_config.pop("model")
        specialist_config["task"] = "regression"
        self.specialist_config = specialist_config
        self.specialist_ = create_model(self.specialist_name, specialist_config)

        self.gate_threshold = float(self.config.get("gate_threshold", 0.70))
        self.gate_power = float(self.config.get("gate_power", 1.0))
        self.gate_max_weight = float(self.config.get("gate_max_weight", 1.0))

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        self._validate_features(X_train)
        target = self._validate_target(y_train, len(X_train))
        oof = self._build_oof_gate_data(X_train, target)
        self.oof_gate_training_ = oof["diagnostics"]

        valid_target = None
        if X_valid is not None and y_valid is not None:
            self._validate_features(X_valid)
            valid_target = self._validate_target(y_valid, len(X_valid))

        self.specialist_.fit(X_train, target, X_valid, valid_target)

        classifier_train_X = self._with_weight(
            X_train.iloc[oof["indices"]], oof["weight"]
        )
        classifier_valid_X = None
        classifier_valid_y = None
        valid_specialist = None
        valid_label = None
        valid_weight = None
        if valid_target is not None:
            valid_specialist = self._specialist_prediction(X_valid)
            valid_label, valid_gain, valid_weight = self._winner_target(
                valid_target,
                self._normal_prediction(X_valid),
                valid_specialist,
            )
            if np.unique(valid_label).size == 2:
                classifier_valid_X = self._with_weight(X_valid, valid_weight)
                classifier_valid_y = valid_label
            self.validation_expert_comparison_ = self._expert_comparison_table(
                X_valid,
                valid_target,
                self._normal_prediction(X_valid),
                valid_specialist,
                valid_gain,
                valid_label,
                valid_weight,
            )

        if np.unique(oof["label"]).size == 2:
            from src.models.model_registry import create_model

            self.classifier_ = create_model(
                self.classifier_name, self.classifier_config
            )
            self.classifier_.fit(
                classifier_train_X,
                oof["label"],
                classifier_valid_X,
                classifier_valid_y,
            )
            self.constant_gate_probability_ = None
        else:
            self.classifier_ = None
            self.constant_gate_probability_ = float(oof["label"].mean())

        if valid_target is not None:
            probability = self.predict_gate_probability(X_valid)
            if np.unique(valid_label).size == 2:
                classification_threshold = float(
                    self.config.get("classification_threshold", 0.50)
                )
                self.gate_classification_metrics_ = pd.DataFrame(
                    [
                        classification_metrics(
                            valid_label,
                            probability >= classification_threshold,
                            probability,
                        )
                    ]
                )
            if self.config.get("optimize_gate", True):
                self._optimize_gate(
                    X_valid,
                    valid_target,
                    probability,
                    specialist=valid_specialist,
                )

        self.model = {
            "gate_classifier": self.classifier_,
            "specialist": self.specialist_,
            "normal_strategy": "causal_adaptive_bottom_up",
            "gate_target": "temporal_oof_expert_winner",
        }
        return self

    def predict(self, X):
        self._validate_features(X)
        normal = self._normal_prediction(X)
        specialist = self._specialist_prediction(X)
        probability = self.predict_gate_probability(X)
        weight = self._gate_weight(probability)
        prediction = (1.0 - weight) * normal + weight * specialist
        prediction = np.clip(
            prediction, 0.0, float(self.config.get("max_prediction", 100_000.0))
        )
        self.last_prediction_components_ = pd.DataFrame(
            {
                self.company_column: X[self.company_column].to_numpy(),
                "adaptive_prediction": normal,
                "specialist_prediction": specialist,
                "specialist_win_probability": probability,
                "specialist_weight": weight,
                "final_prediction": prediction,
            }
        )
        return prediction

    def predict_quantiles(self, X, quantiles=None, samples=None):
        requested = tuple(
            sorted(
                float(value)
                for value in (
                    quantiles
                    if quantiles is not None
                    else self.config.get("prediction_quantiles", (0.10, 0.50, 0.90))
                )
            )
        )
        missing = sorted(set(requested) - set(self.normal_quantile_columns))
        if missing:
            raise ValueError(f"Adaptive quantiles are unavailable for {missing}")
        point = self.predict(X)
        normal = self._normal_prediction(X)
        raw = np.column_stack(
            [
                point
                + pd.to_numeric(
                    X[self.normal_quantile_columns[quantile]], errors="coerce"
                ).to_numpy(float)
                - normal
                for quantile in requested
            ]
        )
        ordered = np.sort(np.clip(raw, 0.0, None), axis=1)
        return {
            quantile: ordered[:, index]
            for index, quantile in enumerate(requested)
        }

    def predict_gate_probability(self, X):
        if self.classifier_ is None:
            if self.constant_gate_probability_ is None:
                raise RuntimeError("OOF expert gate must be fitted first")
            return np.full(len(X), self.constant_gate_probability_, dtype=float)
        probability = self.classifier_.predict_positive_probability(X)
        if probability is None:
            probability = self.classifier_.predict(X)
        return np.clip(np.asarray(probability, dtype=float).reshape(-1), 0.0, 1.0)

    def get_feature_importance(self):
        tables = []
        for stage, model in (
            ("oof_expert_gate", self.classifier_),
            ("specialist", self.specialist_),
        ):
            if model is None:
                continue
            table = model.get_feature_importance()
            if table is None:
                continue
            table = table.copy()
            if "stage" in table:
                table["stage"] = stage + ":" + table["stage"].astype(str)
            else:
                table.insert(0, "stage", stage)
            tables.append(table)
        return pd.concat(tables, ignore_index=True) if tables else None

    def get_diagnostic_tables(self):
        tables = {"oof_gate_training": self.oof_gate_training_}
        for attribute, name in (
            ("validation_expert_comparison_", "expert_comparison"),
            ("gate_classification_metrics_", "gate_classification_metrics"),
            ("gate_optimization_", "gate_optimization"),
            ("last_prediction_components_", "prediction_components"),
        ):
            if hasattr(self, attribute):
                tables[name] = getattr(self, attribute)
        for stage, model in (
            ("gate_classifier", self.classifier_),
            ("specialist", self.specialist_),
        ):
            if model is None:
                continue
            for name, table in model.get_diagnostic_tables().items():
                tables[f"{stage}_{name}"] = table
        return tables

    def get_refit_config(self):
        config = deepcopy(self.config)
        if self.classifier_ is not None:
            classifier = self.classifier_.get_refit_config()
            classifier["model"] = self.classifier_name
            config["gate_classifier"] = classifier
        specialist = self.specialist_.get_refit_config()
        specialist["model"] = self.specialist_name
        config["specialist"] = specialist
        config["gate_threshold"] = float(self.gate_threshold)
        config["gate_power"] = float(self.gate_power)
        config["gate_max_weight"] = float(self.gate_max_weight)
        config["optimize_gate"] = False
        return config

    def save(self, path: str | Path) -> Path:
        move_to_cpu = getattr(self.specialist_, "move_to_cpu", None)
        if move_to_cpu is not None:
            move_to_cpu()
        return super().save(path)

    def _build_oof_gate_data(self, X, target):
        dates = self._synthetic_dates(X)
        settings = deepcopy(self.config.get("internal_oof", {}))
        desired_splits = int(settings.pop("n_splits", 8))
        validation_weeks = int(settings.get("validation_weeks", 4))
        step_weeks = int(settings.get("step_weeks", validation_weeks))
        gap_weeks = int(settings.get("gap_weeks", 1))
        min_train_weeks = int(settings.get("min_train_weeks", 12))
        unique_weeks = dates.nunique()
        feasible_splits = (
            (unique_weeks - min_train_weeks - gap_weeks - validation_weeks)
            // step_weeks
            + 1
        )
        n_splits = min(desired_splits, int(feasible_splits))
        if n_splits < 1:
            raise ValueError(
                "Not enough company weeks to create temporal OOF gate targets"
            )
        splitter = ExpandingWindowSplitter(n_splits=n_splits, **settings)
        folds = splitter.split(dates)

        indices = []
        specialist_predictions = []
        fold_numbers = []
        from src.models.model_registry import create_model

        for fold in folds:
            specialist = create_model(self.specialist_name, self.specialist_config)
            specialist.fit(
                X.iloc[fold.train_indices],
                target[fold.train_indices],
            )
            prediction = np.clip(
                np.asarray(
                    specialist.predict(X.iloc[fold.valid_indices]), dtype=float
                ).reshape(-1),
                0.0,
                None,
            )
            indices.extend(fold.valid_indices.tolist())
            specialist_predictions.extend(prediction.tolist())
            fold_numbers.extend([fold.number] * len(fold.valid_indices))

        indices = np.asarray(indices, dtype=int)
        specialist_predictions = np.asarray(specialist_predictions, dtype=float)
        order = np.argsort(indices)
        indices = indices[order]
        specialist_predictions = specialist_predictions[order]
        fold_numbers = np.asarray(fold_numbers, dtype=int)[order]
        normal = self._normal_prediction(X.iloc[indices])
        actual = target[indices]
        label, gain, weight = self._winner_target(
            actual, normal, specialist_predictions
        )
        diagnostics = self._expert_comparison_table(
            X.iloc[indices],
            actual,
            normal,
            specialist_predictions,
            gain,
            label,
            weight,
        )
        diagnostics.insert(0, "oof_fold", fold_numbers)
        return {
            "indices": indices,
            "label": label,
            "gain": gain,
            "weight": weight,
            "diagnostics": diagnostics,
        }

    def _winner_target(self, actual, normal, specialist):
        normal_error = np.abs(actual - normal)
        specialist_error = np.abs(actual - specialist)
        gain = normal_error - specialist_error
        absolute_margin = float(self.config.get("winner_absolute_margin", 0.0))
        relative_margin = float(self.config.get("winner_relative_margin", 0.02))
        required_gain = absolute_margin + relative_margin * np.maximum(
            normal_error, 1.0
        )
        label = (gain > required_gain).astype("int8")

        magnitude = np.abs(gain)
        positive = magnitude[magnitude > 0]
        scale = float(np.median(positive)) if len(positive) else 1.0
        minimum = float(self.config.get("minimum_regret_weight", 0.25))
        maximum = float(self.config.get("maximum_regret_weight", 10.0))
        weight = np.clip(magnitude / max(scale, 1e-8), minimum, maximum)
        return label, gain, weight

    def _optimize_gate(self, X_valid, target, probability, specialist=None):
        normal = self._normal_prediction(X_valid)
        specialist = (
            self._specialist_prediction(X_valid)
            if specialist is None
            else np.asarray(specialist, dtype=float)
        )
        thresholds = self.config.get(
            "gate_threshold_candidates", (0.50, 0.60, 0.70, 0.80, 0.90)
        )
        powers = self.config.get("gate_power_candidates", (0.0, 1.0, 2.0))
        maximum_weights = self.config.get(
            "gate_max_weight_candidates", (0.0, 0.25, 0.50, 0.75, 1.0)
        )
        rows = []
        for threshold in thresholds:
            for power in powers:
                for maximum_weight in maximum_weights:
                    weight = self._gate_weight(
                        probability,
                        threshold=threshold,
                        power=power,
                        maximum_weight=maximum_weight,
                    )
                    prediction = (1.0 - weight) * normal + weight * specialist
                    rows.append(
                        {
                            "gate_threshold": float(threshold),
                            "gate_power": float(power),
                            "gate_max_weight": float(maximum_weight),
                            "mean_specialist_weight": float(weight.mean()),
                            "wmape": wmape(target, prediction),
                        }
                    )
        table = pd.DataFrame(rows).sort_values(
            ["wmape", "gate_max_weight", "mean_specialist_weight"],
            ignore_index=True,
        )
        baseline_wmape = wmape(target, normal)
        table["adaptive_baseline_wmape"] = baseline_wmape
        table["wmape_improvement"] = baseline_wmape - table["wmape"]
        best = table.iloc[0]
        minimum_improvement = float(
            self.config.get("minimum_gate_wmape_improvement", 0.005)
        )
        if float(best["wmape_improvement"]) < minimum_improvement:
            best = best.copy()
            best["gate_threshold"] = 0.0
            best["gate_power"] = 1.0
            best["gate_max_weight"] = 0.0
            best["mean_specialist_weight"] = 0.0
            best["wmape"] = baseline_wmape
            best["wmape_improvement"] = 0.0
        self.gate_threshold = float(best["gate_threshold"])
        self.gate_power = float(best["gate_power"])
        self.gate_max_weight = float(best["gate_max_weight"])
        table["selected"] = (
            np.isclose(table["gate_threshold"], self.gate_threshold)
            & np.isclose(table["gate_power"], self.gate_power)
            & np.isclose(table["gate_max_weight"], self.gate_max_weight)
        )
        self.gate_optimization_ = table

    def _gate_weight(
        self, probability, threshold=None, power=None, maximum_weight=None
    ):
        threshold = self.gate_threshold if threshold is None else float(threshold)
        power = self.gate_power if power is None else float(power)
        maximum_weight = (
            self.gate_max_weight
            if maximum_weight is None
            else float(maximum_weight)
        )
        probability = np.asarray(probability, dtype=float)
        if not 0.0 <= threshold < 1.0:
            raise ValueError("gate_threshold must be in [0, 1)")
        if power < 0 or not 0.0 <= maximum_weight <= 1.0:
            raise ValueError("Invalid OOF expert gate parameters")
        active = probability >= threshold
        if power == 0:
            scaled = active.astype(float)
        else:
            scaled = np.zeros_like(probability)
            scaled[active] = (
                (probability[active] - threshold) / max(1.0 - threshold, 1e-8)
            ) ** power
        return np.clip(maximum_weight * scaled, 0.0, 1.0)

    def _expert_comparison_table(
        self, X, actual, normal, specialist, gain, label, weight
    ):
        return pd.DataFrame(
            {
                self.company_column: X[self.company_column].to_numpy(),
                self.time_column: X[self.time_column].to_numpy(),
                "actual": actual,
                "adaptive_prediction": normal,
                "specialist_prediction": specialist,
                "adaptive_absolute_error": np.abs(actual - normal),
                "specialist_absolute_error": np.abs(actual - specialist),
                "specialist_absolute_error_gain": gain,
                "specialist_wins": label,
                "regret_sample_weight": weight,
            }
        )

    def _specialist_prediction(self, X):
        return np.clip(
            np.asarray(self.specialist_.predict(X), dtype=float).reshape(-1),
            0.0,
            None,
        )

    def _normal_prediction(self, X):
        values = pd.to_numeric(
            X[self.normal_point_column], errors="coerce"
        ).to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Adaptive normal prediction must be finite and non-negative")
        return values

    def _synthetic_dates(self, X):
        values = pd.to_numeric(X[self.time_column], errors="coerce").to_numpy(float)
        if not np.isfinite(values).all() or not np.allclose(values, np.round(values)):
            raise ValueError("OOF gate time index must contain finite integer weeks")
        origin = pd.Timestamp("2000-01-03")
        return pd.Series(origin + pd.to_timedelta(values.astype(int) * 7, unit="D"))

    def _with_weight(self, X, weight):
        frame = X.copy()
        frame[self.weight_column] = np.asarray(weight, dtype=float)
        return frame

    def _validate_features(self, X):
        required = {
            self.company_column,
            self.time_column,
            self.normal_point_column,
            *self.normal_quantile_columns.values(),
        }
        missing = sorted(required - set(X.columns))
        if missing:
            raise ValueError(f"OOF expert gate is missing features: {missing}")

    @staticmethod
    def _validate_target(y, expected_rows):
        target = np.asarray(y, dtype=float).reshape(-1)
        if len(target) != expected_rows:
            raise ValueError("OOF expert gate target length differs from X")
        if not np.isfinite(target).all() or (target < 0).any():
            raise ValueError("OOF expert gate target must be finite and non-negative")
        return target
