"""Stable ensemble of causal company-week correction forecasts."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from src.evaluation.metrics import wmape
from src.models.base_model import BaseModel


class CompanyWeekDynamicEnsembleModel(BaseModel):
    """Select a stable convex blend using only recent training weeks.

    Every component is already a point-in-time forecast.  The model therefore
    learns only convex weights, scoring candidates over temporal training blocks
    with a penalty for unstable block WMAPE.  Validation targets are never used
    to choose the blend.
    """

    def __init__(self, config=None):
        super().__init__(config)
        self.company_column = self.config.get("company_column", "company_name")
        self.time_column = self.config.get("time_column", "time_index")
        self.components = deepcopy_components(self.config.get("components", {}))
        if len(self.components) < 2:
            raise ValueError("Dynamic ensemble requires at least two components")
        self.component_names = list(self.components)
        configured_weights = self.config.get("weights")
        self.weights_ = (
            self._normalize_weights(configured_weights)
            if configured_weights
            else {name: 1.0 / len(self.components) for name in self.components}
        )

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        self._validate_frame(X_train)
        target = np.asarray(y_train, dtype=float).reshape(-1)
        if len(target) != len(X_train):
            raise ValueError("Dynamic ensemble target length differs from X")
        if not np.isfinite(target).all() or (target < 0).any():
            raise ValueError("Dynamic ensemble target must be finite and non-negative")
        if self.config.get("optimize_weights", True):
            self._optimize_weights(X_train, target)
        self.model = {
            "strategy": "recent_temporal_stability_weighted_causal_ensemble",
            "weights": dict(self.weights_),
        }
        return self

    def predict(self, X):
        self._validate_frame(X)
        matrix = self._point_matrix(X)
        weights = np.asarray(
            [self.weights_[name] for name in self.component_names], dtype=float
        )
        return np.clip(matrix @ weights, 0.0, None)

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
        weights = np.asarray(
            [self.weights_[name] for name in self.component_names], dtype=float
        )
        output = {}
        for quantile in requested:
            columns = []
            for name in self.component_names:
                mapping = self.components[name].get("quantile_columns", {})
                column = mapping.get(quantile)
                if column is None:
                    column = mapping.get(str(quantile))
                if column is None:
                    raise ValueError(
                        f"Component {name} has no P{int(100 * quantile)} column"
                    )
                columns.append(
                    pd.to_numeric(X[column], errors="coerce").to_numpy(float)
                )
            matrix = np.column_stack(columns)
            if not np.isfinite(matrix).all():
                raise ValueError("Dynamic ensemble quantiles contain invalid values")
            output[quantile] = np.clip(matrix @ weights, 0.0, None)
        ordered = np.sort(
            np.column_stack([output[quantile] for quantile in requested]), axis=1
        )
        return {
            quantile: ordered[:, index]
            for index, quantile in enumerate(requested)
        }

    def get_feature_importance(self):
        return pd.DataFrame(
            {
                "feature": [
                    self.components[name]["point_column"]
                    for name in self.component_names
                ],
                "importance": [self.weights_[name] for name in self.component_names],
            }
        ).sort_values("importance", ascending=False, ignore_index=True)

    def get_diagnostic_tables(self):
        tables = {
            "dynamic_ensemble_weights": pd.DataFrame(
                [
                    {"component": name, "weight": self.weights_[name]}
                    for name in self.component_names
                ]
            )
        }
        if hasattr(self, "weight_optimization_"):
            tables["dynamic_weight_optimization"] = self.weight_optimization_
        return tables

    def _optimize_weights(self, X, target):
        matrix = self._point_matrix(X)
        time = pd.to_numeric(X[self.time_column], errors="coerce").to_numpy(float)
        if not np.isfinite(time).all():
            raise ValueError("Dynamic ensemble time index contains invalid values")
        unique_weeks = np.sort(np.unique(time))
        selection_weeks = int(self.config.get("selection_weeks", 26))
        selected_weeks = unique_weeks[-selection_weeks:]
        selected = np.isin(time, selected_weeks)
        block_weeks = int(self.config.get("stability_block_weeks", 8))
        blocks = [
            selected_weeks[start : start + block_weeks]
            for start in range(0, len(selected_weeks), block_weeks)
        ]
        blocks = [block for block in blocks if len(block)]
        stability_penalty = float(self.config.get("stability_penalty", 0.15))
        adaptive_name = self.config.get("adaptive_component", "adaptive")
        adaptive_floor = float(self.config.get("adaptive_weight_floor", 0.20))
        if not 0.0 <= adaptive_floor <= 1.0:
            raise ValueError("Adaptive ensemble weight floor must be in [0, 1]")

        rows = []
        for weights in self._candidate_weights():
            mapping = dict(zip(self.component_names, weights, strict=True))
            if mapping.get(adaptive_name, 0.0) + 1e-12 < adaptive_floor:
                continue
            prediction = matrix @ weights
            block_scores = []
            for block in blocks:
                mask = selected & np.isin(time, block)
                block_scores.append(wmape(target[mask], prediction[mask]))
            mean_score = float(np.mean(block_scores))
            std_score = (
                float(np.std(block_scores, ddof=1))
                if len(block_scores) > 1
                else 0.0
            )
            rows.append(
                {
                    **{f"weight_{name}": mapping[name] for name in self.component_names},
                    "recent_wmape": wmape(target[selected], prediction[selected]),
                    "block_wmape_mean": mean_score,
                    "block_wmape_std": std_score,
                    "selection_score": mean_score + stability_penalty * std_score,
                    "adaptive_preference": -mapping.get(adaptive_name, 0.0),
                }
            )
        if not rows:
            raise ValueError("Dynamic ensemble produced no valid weight candidates")
        table = pd.DataFrame(rows).sort_values(
            ["selection_score", "recent_wmape", "adaptive_preference"],
            ignore_index=True,
        )
        best = table.iloc[0]
        self.weights_ = {
            name: float(best[f"weight_{name}"]) for name in self.component_names
        }
        table["selected"] = np.logical_and.reduce(
            [
                np.isclose(table[f"weight_{name}"], self.weights_[name])
                for name in self.component_names
            ]
        )
        self.weight_optimization_ = table.drop(columns="adaptive_preference")

    def _candidate_weights(self):
        step = float(self.config.get("weight_step", 0.10))
        units = round(1.0 / step)
        if step <= 0 or not np.isclose(step * units, 1.0):
            raise ValueError("Dynamic ensemble weight_step must divide one exactly")
        for values in product(range(units + 1), repeat=len(self.components)):
            if sum(values) == units:
                yield np.asarray(values, dtype=float) / units

    def _point_matrix(self, X):
        columns = [
            pd.to_numeric(
                X[self.components[name]["point_column"]], errors="coerce"
            ).to_numpy(float)
            for name in self.component_names
        ]
        matrix = np.column_stack(columns)
        if not np.isfinite(matrix).all() or (matrix < 0).any():
            raise ValueError("Dynamic ensemble point forecasts are invalid")
        return matrix

    def _validate_frame(self, X):
        required = {self.company_column, self.time_column}
        for component in self.components.values():
            required.add(component["point_column"])
            required.update(component.get("quantile_columns", {}).values())
        missing = sorted(required - set(X.columns))
        if missing:
            raise ValueError(f"Dynamic ensemble is missing columns: {missing}")

    def _normalize_weights(self, weights):
        missing = sorted(set(self.component_names) - set(weights))
        if missing:
            raise ValueError(f"Dynamic ensemble weights are missing: {missing}")
        values = np.asarray([weights[name] for name in self.component_names], dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
            raise ValueError("Dynamic ensemble weights must be finite and non-negative")
        values /= values.sum()
        return dict(zip(self.component_names, values, strict=True))


def deepcopy_components(components):
    """Normalize YAML quantile keys without mutating the loaded configuration."""

    output = {}
    for name, component in components.items():
        copied = dict(component)
        copied["quantile_columns"] = {
            float(quantile): column
            for quantile, column in component.get("quantile_columns", {}).items()
        }
        output[str(name)] = copied
    return output
