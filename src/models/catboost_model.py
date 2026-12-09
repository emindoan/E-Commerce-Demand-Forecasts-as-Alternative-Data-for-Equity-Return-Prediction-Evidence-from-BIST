"""Optional CatBoost adapter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel
from src.models.tabular_preprocessor import TabularPreprocessor


class CatBoostModel(BaseModel):
    def __init__(self, config=None):
        super().__init__(config)
        self.preprocessor = TabularPreprocessor()

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor, Pool
        except ImportError as exc:  # pragma: no cover - dependency-specific
            raise ImportError(
                "CatBoost is not installed. Install the model dependencies first."
            ) from exc

        task = self.config.get("task", "regression")
        params = dict(self.config.get("params", {}))
        params.setdefault("verbose", False)
        estimator = (
            CatBoostClassifier if task == "classification" else CatBoostRegressor
        )
        self.model = estimator(**params)
        configured = list(self.config.get("feature_columns", []))
        weight_column = self.config.get("sample_weight_column")
        self.feature_columns_ = configured or [
            column for column in X_train.columns if column != weight_column
        ]
        train_weight = self._sample_weight(X_train, weight_column)
        valid_weight = self._sample_weight(X_valid, weight_column)
        X_train_encoded = self.preprocessor.fit_transform(
            self._select_features(X_train)
        )
        fit_kwargs = {}
        if train_weight is not None:
            fit_kwargs["sample_weight"] = train_weight
        if X_valid is not None and y_valid is not None:
            valid_encoded = self.preprocessor.transform(
                self._select_features(X_valid)
            )
            fit_kwargs["eval_set"] = (
                Pool(valid_encoded, label=y_valid, weight=valid_weight)
                if valid_weight is not None
                else (valid_encoded, y_valid)
            )
        self.model.fit(X_train_encoded, y_train, **fit_kwargs)
        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("CatBoostModel must be fitted before prediction")
        return np.asarray(
            self.model.predict(
                self.preprocessor.transform(self._select_features(X))
            ),
            dtype=float,
        )

    def predict_positive_probability(self, X):
        if self.config.get("task", "regression") != "classification":
            return None
        return np.asarray(
            self.model.predict_proba(
                self.preprocessor.transform(self._select_features(X))
            )[:, 1],
            dtype=float,
        )

    def get_feature_importance(self):
        if self.model is None:
            return None
        return pd.DataFrame(
            {
                "feature": self.preprocessor.columns_,
                "importance": self.model.get_feature_importance(),
            }
        ).sort_values("importance", ascending=False, ignore_index=True)

    def _select_features(self, X):
        missing = sorted(set(self.feature_columns_) - set(X.columns))
        if missing:
            raise ValueError(f"CatBoost is missing configured features: {missing}")
        return X.loc[:, self.feature_columns_]

    @staticmethod
    def _sample_weight(X, column):
        if X is None or not column:
            return None
        if column not in X:
            raise ValueError(f"CatBoost sample-weight column is missing: {column}")
        weight = pd.to_numeric(X[column], errors="coerce").to_numpy(float)
        if not np.isfinite(weight).all() or (weight <= 0).any():
            raise ValueError("CatBoost sample weights must be finite and positive")
        return weight
