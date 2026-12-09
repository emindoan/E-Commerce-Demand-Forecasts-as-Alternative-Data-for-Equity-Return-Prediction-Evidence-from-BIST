"""XGBoost adapter implementing the common model contract."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel
from src.models.tabular_preprocessor import TabularPreprocessor


class XGBoostModel(BaseModel):
    def __init__(self, config=None):
        super().__init__(config)
        self.preprocessor = TabularPreprocessor()

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        try:
            import xgboost as xgb
        except ImportError as exc:  # pragma: no cover - dependency-specific
            raise ImportError(
                "XGBoost is not installed. Install the model dependencies first."
            ) from exc

        task = self.config.get("task", "regression")
        params = dict(self.config.get("params", {}))
        early_stopping_rounds = params.pop("early_stopping_rounds", None)
        has_validation = X_valid is not None and y_valid is not None
        if has_validation and early_stopping_rounds is not None:
            params["early_stopping_rounds"] = int(early_stopping_rounds)
        estimator = xgb.XGBClassifier if task == "classification" else xgb.XGBRegressor
        self.model = estimator(**params)

        configured = list(self.config.get("feature_columns", []))
        self.feature_columns_ = configured or list(X_train.columns)
        X_train_encoded = self.preprocessor.fit_transform(
            self._select_features(X_train)
        )
        fit_kwargs = {"verbose": False}
        if has_validation:
            fit_kwargs["eval_set"] = [
                (self.preprocessor.transform(self._select_features(X_valid)), y_valid)
            ]
        self.model.fit(X_train_encoded, y_train, **fit_kwargs)
        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("XGBoostModel must be fitted before prediction")
        encoded = self.preprocessor.transform(self._select_features(X))
        return np.asarray(self.model.predict(encoded), dtype=float)

    def predict_positive_probability(self, X):
        if self.config.get("task", "regression") != "classification":
            return None
        encoded = self.preprocessor.transform(self._select_features(X))
        return np.asarray(self.model.predict_proba(encoded)[:, 1], dtype=float)

    def get_feature_importance(self):
        if self.model is None or not hasattr(self.model, "feature_importances_"):
            return None
        return pd.DataFrame(
            {
                "feature": self.preprocessor.columns_,
                "importance": self.model.feature_importances_,
            }
        ).sort_values("importance", ascending=False, ignore_index=True)

    def get_refit_config(self):
        config = super().get_refit_config()
        best_iteration = getattr(self.model, "best_iteration", None)
        if best_iteration is not None:
            config.setdefault("params", {})["n_estimators"] = int(best_iteration) + 1
        return config

    def _select_features(self, X):
        columns = getattr(
            self, "feature_columns_", list(self.config.get("feature_columns", []))
        )
        if not columns:
            return X
        missing = sorted(set(columns) - set(X.columns))
        if missing:
            raise ValueError(f"XGBoost is missing configured features: {missing}")
        return X.loc[:, columns]
