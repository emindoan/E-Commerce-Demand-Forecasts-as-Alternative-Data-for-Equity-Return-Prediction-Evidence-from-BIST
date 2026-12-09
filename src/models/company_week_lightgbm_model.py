"""Global company-week LightGBM baseline with direct predictive quantiles."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel
from src.models.lightgbm_model import LightGBMModel


class CompanyWeekLightGBMModel(BaseModel):
    """Fit one expected-demand model and P10/P50/P90 quantile models.

    The adapter deliberately uses the same contract as all other project models.
    Future Transformer and Bayesian company-week candidates can therefore consume
    exactly the same dataset and evaluator without changing orchestration code.
    """

    def __init__(self, config=None):
        super().__init__(config)
        self.point_model_: LightGBMModel | None = None
        self.quantile_models_: dict[float, LightGBMModel] = {}

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        self.point_model_ = LightGBMModel(self._child_config("point_model"))
        self.point_model_.fit(X_train, y_train, X_valid, y_valid)

        self.quantile_models_ = {}
        if self.config.get("point_only_tuning", False):
            self.model = self.point_model_.model
            return self
        refit_estimators = self.config.get("quantile_refit_n_estimators", {})
        for quantile in self._quantiles:
            child_config = self._child_config("quantile_model")
            child_config["validation_metric"] = "quantile"
            child_config.setdefault("params", {}).update(
                {"objective": "quantile", "metric": "quantile", "alpha": quantile}
            )
            saved_estimators = refit_estimators.get(str(quantile))
            if saved_estimators:
                child_config["params"]["n_estimators"] = int(saved_estimators)
            model = LightGBMModel(child_config)
            model.fit(X_train, y_train, X_valid, y_valid)
            self.quantile_models_[quantile] = model
        self.model = self.point_model_.model
        return self

    def predict(self, X):
        if self.point_model_ is None:
            raise RuntimeError("CompanyWeekLightGBMModel must be fitted first")
        return np.asarray(self.point_model_.predict(X), dtype=float)

    def predict_quantiles(self, X, quantiles=None, samples=None):
        if not self.quantile_models_:
            if self.config.get("point_only_tuning", False):
                return None
            raise RuntimeError("CompanyWeekLightGBMModel must be fitted first")
        requested = self._quantiles if quantiles is None else tuple(map(float, quantiles))
        missing = sorted(set(requested) - set(self.quantile_models_))
        if missing:
            raise ValueError(f"Quantile models were not fitted for {missing}")
        raw = np.column_stack(
            [self.quantile_models_[quantile].predict(X) for quantile in requested]
        )
        # Independent quantile fits can cross. Sorting preserves the requested
        # marginal values while enforcing a valid ordered interval per row.
        ordered = np.sort(np.clip(raw, 0, None), axis=1)
        return {
            quantile: ordered[:, index]
            for index, quantile in enumerate(sorted(requested))
        }

    def predict_interval(self, X):
        quantiles = self.predict_quantiles(X)
        # During Optuna only the point model is fitted to keep each temporal
        # trial inexpensive.  The generic Trainer may still request an
        # interval, so explicitly report that no interval is available.
        if quantiles is None:
            return None
        lower = quantiles.get(0.10)
        upper = quantiles.get(0.90)
        return None if lower is None or upper is None else (lower, upper)

    def get_feature_importance(self):
        tables = []
        if self.point_model_ is not None:
            table = self.point_model_.get_feature_importance()
            if table is not None:
                table = table.copy()
                table.insert(0, "stage", "expected_demand")
                tables.append(table)
        for quantile, model in self.quantile_models_.items():
            table = model.get_feature_importance()
            if table is not None:
                table = table.copy()
                table.insert(0, "stage", f"p{int(100 * quantile):02d}")
                tables.append(table)
        return pd.concat(tables, ignore_index=True) if tables else None

    def get_diagnostic_tables(self):
        rows = []
        if self.point_model_ is not None:
            rows.append(
                {
                    "stage": "expected_demand",
                    "best_iteration": getattr(
                        self.point_model_.model, "best_iteration_", None
                    ),
                }
            )
        rows.extend(
            {
                "stage": f"p{int(100 * quantile):02d}",
                "best_iteration": getattr(model.model, "best_iteration_", None),
            }
            for quantile, model in self.quantile_models_.items()
        )
        return {"component_iterations": pd.DataFrame(rows)}

    def get_refit_config(self):
        config = deepcopy(self.config)
        if self.point_model_ is not None:
            config["point_model"] = self.point_model_.get_refit_config()
        config["quantile_refit_n_estimators"] = {
            str(quantile): int(
                getattr(model.model, "best_iteration_", 0)
                or model.config.get("params", {}).get("n_estimators", 100)
            )
            for quantile, model in self.quantile_models_.items()
        }
        return config

    @property
    def _quantiles(self) -> tuple[float, ...]:
        values = tuple(
            sorted(
                float(value)
                for value in self.config.get(
                    "prediction_quantiles", (0.10, 0.50, 0.90)
                )
            )
        )
        if values != (0.10, 0.50, 0.90):
            raise ValueError("Company baseline currently requires P10/P50/P90")
        return values

    def _child_config(self, section: str) -> dict:
        common = {
            key: deepcopy(self.config[key])
            for key in (
                "feature_columns",
                "categorical_columns",
                "native_categorical",
            )
            if key in self.config
        }
        child = deepcopy(self.config.get(section, {}))
        common.update(child)
        common.setdefault("task", "regression")
        return common
