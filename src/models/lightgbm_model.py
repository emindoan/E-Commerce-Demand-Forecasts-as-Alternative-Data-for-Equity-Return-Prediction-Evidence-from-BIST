"""LightGBM adapter implementing the common model contract."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel
from src.models.tabular_preprocessor import TabularPreprocessor


def _wmape_eval_metric(y_true, y_pred):
    """LightGBM-compatible WMAPE used for validation/early stopping."""

    actual = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    denominator = np.abs(actual).sum()
    score = (
        float(np.abs(actual - prediction).sum() / denominator)
        if denominator > 0
        else 0.0
    )
    return "wmape", score, False


class LightGBMModel(BaseModel):
    def __init__(self, config=None):
        super().__init__(config)
        self.preprocessor = TabularPreprocessor(
            categorical_columns=self.config.get("categorical_columns", [])
        )

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        try:
            import lightgbm as lgb
        except ImportError as exc:  # pragma: no cover - dependency-specific
            raise ImportError(
                "LightGBM is not installed. Install the model dependencies first."
            ) from exc

        task = self.config.get("task", "regression")
        params = dict(self.config.get("params", {}))
        validation_metric = self.config.get("validation_metric")
        early_stopping_rounds = int(params.pop("early_stopping_rounds", 100))
        verbosity = int(params.pop("training_log_period", 0))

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
        X_valid_encoded = (
            self.preprocessor.transform(self._select_features(X_valid))
            if X_valid is not None
            else None
        )

        estimator = (
            lgb.LGBMClassifier if task == "classification" else lgb.LGBMRegressor
        )
        self.model = estimator(**params)
        fit_kwargs = {}
        if train_weight is not None:
            fit_kwargs["sample_weight"] = train_weight
        if (
            self.config.get("native_categorical", False)
            and self.preprocessor.categorical_columns_
        ):
            # The preprocessor creates fold-safe integer codes. Marking them as
            # categorical prevents LightGBM from imposing an arbitrary ordinal
            # relationship on company/category identifiers. This is opt-in because
            # temporal validation can favor ordered codes for some model stages.
            fit_kwargs["categorical_feature"] = list(
                self.preprocessor.categorical_columns_
            )
        if X_valid_encoded is not None and y_valid is not None:
            fit_kwargs["eval_set"] = [(X_valid_encoded, y_valid)]
            if valid_weight is not None:
                fit_kwargs["eval_sample_weight"] = [valid_weight]
            if validation_metric == "wmape":
                fit_kwargs["eval_metric"] = _wmape_eval_metric
            elif validation_metric:
                fit_kwargs["eval_metric"] = validation_metric
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(early_stopping_rounds, verbose=False),
                lgb.log_evaluation(verbosity),
            ]
        self.model.fit(X_train_encoded, y_train, **fit_kwargs)
        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("LightGBMModel must be fitted before prediction")
        encoded = self.preprocessor.transform(self._select_features(X))
        if self.config.get("task", "regression") == "classification":
            return self.model.predict(encoded).astype(float)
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
        best_iteration = getattr(self.model, "best_iteration_", None)
        if best_iteration:
            config.setdefault("params", {})["n_estimators"] = int(best_iteration)
        return config

    def _select_features(self, X):
        columns = getattr(
            self, "feature_columns_", list(self.config.get("feature_columns", []))
        )
        if not columns:
            return X
        missing = sorted(set(columns) - set(X.columns))
        if missing:
            raise ValueError(f"LightGBM is missing configured features: {missing}")
        return X.loc[:, columns]

    @staticmethod
    def _sample_weight(X, column):
        if X is None or not column:
            return None
        if column not in X:
            raise ValueError(f"LightGBM sample-weight column is missing: {column}")
        weight = pd.to_numeric(X[column], errors="coerce").to_numpy(float)
        if not np.isfinite(weight).all() or (weight <= 0).any():
            raise ValueError("LightGBM sample weights must be finite and positive")
        return weight
