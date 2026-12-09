"""Adaptive company baseline with a probabilistic spike specialist gate."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import classification_metrics, wmape
from src.models.base_model import BaseModel


class CompanyWeekAdaptiveSpikeModel(BaseModel):
    """Blend a causal adaptive baseline with a TabNet spike specialist.

    The normal expert is the eight-week rolling error correction calculated by
    :class:`CompanyWeekDatasetBuilder`.  A deliberately small classifier estimates
    the probability that next-week demand exceeds a company-relative trailing
    median threshold.  Its probability softly gates a regularized TabNet
    correction model.  Gate parameters are chosen by end-to-end validation WMAPE
    and include a zero-weight candidate, so the adaptive baseline is always a
    valid fallback.
    """

    def __init__(self, config=None):
        super().__init__(config)
        from src.models.model_registry import create_model

        self.company_column = self.config.get("company_column", "company_name")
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
        self.spike_reference_column = self.config.get(
            "spike_reference_column", "company_quantity_roll_13w_median"
        )
        self.spike_ratio = float(self.config.get("spike_ratio", 1.50))
        self.minimum_spike_quantity = float(
            self.config.get("minimum_spike_quantity", 0.0)
        )
        if self.spike_ratio <= 1.0:
            raise ValueError("Company spike_ratio must be greater than one")

        classifier_config = deepcopy(self.config["spike_classifier"])
        self.classifier_name = classifier_config.pop("model")
        classifier_config["task"] = "classification"
        self.classifier_config = classifier_config
        self.classifier_: BaseModel | None = None

        specialist_config = deepcopy(self.config["spike_specialist"])
        self.specialist_name = specialist_config.pop("model")
        specialist_config["task"] = "regression"
        self.specialist_config = specialist_config
        self.specialist_ = create_model(self.specialist_name, specialist_config)

        self.gate_threshold = float(self.config.get("gate_threshold", 0.30))
        self.gate_power = float(self.config.get("gate_power", 1.0))
        self.gate_max_weight = float(self.config.get("gate_max_weight", 0.50))
        self.constant_spike_probability_: float | None = None

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        self._validate_features(X_train)
        target = self._validate_target(y_train, len(X_train))
        spike_target = self._spike_labels(X_train, target)
        valid_target = None
        valid_spike = None
        if X_valid is not None and y_valid is not None:
            self._validate_features(X_valid)
            valid_target = self._validate_target(y_valid, len(X_valid))
            valid_spike = self._spike_labels(X_valid, valid_target)

        if np.unique(spike_target).size == 2:
            from src.models.model_registry import create_model

            self.classifier_ = create_model(
                self.classifier_name, self.classifier_config
            )
            classifier_valid_X = None
            classifier_valid_y = None
            if valid_spike is not None and np.unique(valid_spike).size == 2:
                classifier_valid_X = X_valid
                classifier_valid_y = valid_spike
            self.classifier_.fit(
                X_train,
                spike_target,
                classifier_valid_X,
                classifier_valid_y,
            )
            self.constant_spike_probability_ = None
        else:
            self.classifier_ = None
            self.constant_spike_probability_ = float(spike_target.mean())

        self.specialist_.fit(X_train, target, X_valid, valid_target)
        if valid_target is not None:
            valid_probability = self.predict_spike_probability(X_valid)
            if np.unique(valid_spike).size == 2:
                threshold = float(self.config.get("classification_threshold", 0.50))
                self.spike_classification_metrics_ = pd.DataFrame(
                    [
                        classification_metrics(
                            valid_spike,
                            valid_probability >= threshold,
                            valid_probability,
                        )
                    ]
                )
            if self.config.get("optimize_gate", True):
                self._optimize_gate(X_valid, valid_target, valid_probability)

        self.regime_summary_ = pd.DataFrame(
            [
                self._regime_row("train", target, spike_target),
                self._regime_row("validation", valid_target, valid_spike),
            ]
        )
        self.model = {
            "spike_classifier": self.classifier_,
            "spike_specialist": self.specialist_,
            "normal_strategy": "causal_adaptive_bottom_up",
        }
        return self

    def predict(self, X):
        self._validate_features(X)
        normal = self._normal_prediction(X)
        specialist = np.clip(
            np.asarray(self.specialist_.predict(X), dtype=float).reshape(-1),
            0.0,
            None,
        )
        probability = self.predict_spike_probability(X)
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
                "spike_probability": probability,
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
        normal_point = self._normal_prediction(X)
        raw = np.column_stack(
            [
                point
                + pd.to_numeric(
                    X[self.normal_quantile_columns[quantile]], errors="coerce"
                ).to_numpy(float)
                - normal_point
                for quantile in requested
            ]
        )
        ordered = np.sort(np.clip(raw, 0.0, None), axis=1)
        return {
            quantile: ordered[:, index]
            for index, quantile in enumerate(requested)
        }

    def predict_spike_probability(self, X):
        if self.classifier_ is None:
            if self.constant_spike_probability_ is None:
                raise RuntimeError("Adaptive spike model must be fitted first")
            return np.full(len(X), self.constant_spike_probability_, dtype=float)
        probability = self.classifier_.predict_positive_probability(X)
        if probability is None:
            probability = self.classifier_.predict(X)
        return np.clip(np.asarray(probability, dtype=float).reshape(-1), 0.0, 1.0)

    def get_feature_importance(self):
        tables = []
        for stage, model in (
            ("spike_classifier", self.classifier_),
            ("spike_specialist", self.specialist_),
        ):
            if model is None:
                continue
            table = model.get_feature_importance()
            if table is not None:
                table = table.copy()
                if "stage" in table:
                    table["stage"] = stage + ":" + table["stage"].astype(str)
                else:
                    table.insert(0, "stage", stage)
                tables.append(table)
        return pd.concat(tables, ignore_index=True) if tables else None

    def get_diagnostic_tables(self):
        tables = {"regime_summary": self.regime_summary_}
        if hasattr(self, "gate_optimization_"):
            tables["gate_optimization"] = self.gate_optimization_
        if hasattr(self, "spike_classification_metrics_"):
            tables["spike_classification_metrics"] = (
                self.spike_classification_metrics_
            )
        if hasattr(self, "last_prediction_components_"):
            tables["prediction_components"] = self.last_prediction_components_
        for stage, model in (
            ("spike_classifier", self.classifier_),
            ("spike_specialist", self.specialist_),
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
            config["spike_classifier"] = classifier
        specialist = self.specialist_.get_refit_config()
        specialist["model"] = self.specialist_name
        config["spike_specialist"] = specialist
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

    def _optimize_gate(self, X_valid, target, probability):
        normal = self._normal_prediction(X_valid)
        specialist = np.clip(
            np.asarray(self.specialist_.predict(X_valid), dtype=float).reshape(-1),
            0.0,
            None,
        )
        thresholds = self.config.get(
            "gate_threshold_candidates", (0.0, 0.10, 0.20, 0.30, 0.40, 0.50)
        )
        powers = self.config.get("gate_power_candidates", (0.0, 0.5, 1.0, 2.0))
        maximum_weights = self.config.get(
            "gate_max_weight_candidates", (0.0, 0.25, 0.50, 0.75, 1.0)
        )
        rows = []
        for threshold in thresholds:
            for power in powers:
                for maximum_weight in maximum_weights:
                    weight = self._gate_weight(
                        probability,
                        threshold=float(threshold),
                        power=float(power),
                        maximum_weight=float(maximum_weight),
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
        minimum_improvement = float(
            self.config.get("minimum_gate_wmape_improvement", 0.005)
        )
        best = table.iloc[0]
        if float(best["wmape_improvement"]) < minimum_improvement:
            fallback = table.loc[table["gate_max_weight"] == 0.0].iloc[0].copy()
            fallback["gate_threshold"] = 0.0
            fallback["gate_power"] = 1.0
            fallback["gate_max_weight"] = 0.0
            fallback["mean_specialist_weight"] = 0.0
            fallback["wmape"] = baseline_wmape
            fallback["wmape_improvement"] = 0.0
            best = fallback
        self.gate_threshold = float(best["gate_threshold"])
        self.gate_power = float(best["gate_power"])
        self.gate_max_weight = float(best["gate_max_weight"])
        table["selected"] = False
        selected = (
            np.isclose(table["gate_threshold"], self.gate_threshold)
            & np.isclose(table["gate_power"], self.gate_power)
            & np.isclose(table["gate_max_weight"], self.gate_max_weight)
        )
        table.loc[selected, "selected"] = True
        self.gate_optimization_ = table

    def _gate_weight(
        self,
        probability,
        threshold=None,
        power=None,
        maximum_weight=None,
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
            raise ValueError("Invalid spike gate parameters")
        active = probability >= threshold
        if power == 0:
            scaled = active.astype(float)
        else:
            scaled = np.zeros_like(probability)
            scaled[active] = (
                (probability[active] - threshold) / max(1.0 - threshold, 1e-8)
            ) ** power
        return np.clip(maximum_weight * scaled, 0.0, 1.0)

    def _spike_labels(self, X, target):
        reference = pd.to_numeric(
            X[self.spike_reference_column], errors="coerce"
        ).to_numpy(float)
        if not np.isfinite(reference).all() or (reference < 0).any():
            raise ValueError("Company spike reference must be finite and non-negative")
        threshold = np.maximum(
            self.minimum_spike_quantity, self.spike_ratio * reference
        )
        return (target > threshold).astype("int8")

    def _normal_prediction(self, X):
        values = pd.to_numeric(X[self.normal_point_column], errors="coerce").to_numpy(
            float
        )
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Adaptive normal prediction must be finite and non-negative")
        return values

    def _validate_features(self, X):
        required = {
            self.company_column,
            self.normal_point_column,
            self.spike_reference_column,
            *self.normal_quantile_columns.values(),
        }
        missing = sorted(required - set(X.columns))
        if missing:
            raise ValueError(f"Adaptive spike model is missing features: {missing}")

    @staticmethod
    def _validate_target(y, expected_rows):
        target = np.asarray(y, dtype=float).reshape(-1)
        if len(target) != expected_rows:
            raise ValueError("Company adaptive model target length differs from X")
        if not np.isfinite(target).all() or (target < 0).any():
            raise ValueError("Company adaptive target must be finite and non-negative")
        return target

    @staticmethod
    def _regime_row(split, target, spike):
        if target is None or spike is None:
            return {
                "split": split,
                "rows": 0,
                "spike_rows": 0,
                "spike_rate": np.nan,
            }
        return {
            "split": split,
            "rows": len(target),
            "spike_rows": int(np.asarray(spike).sum()),
            "spike_rate": float(np.asarray(spike).mean()),
        }
