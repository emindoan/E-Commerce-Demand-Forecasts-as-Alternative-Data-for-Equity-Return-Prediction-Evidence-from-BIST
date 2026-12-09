"""PyTorch TabNet adapter implementing the common model interface."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel
from src.models.tabular_preprocessor import TabularPreprocessor


class TabNetModel(BaseModel):
    def __init__(self, config=None):
        super().__init__(config)
        self.preprocessor = TabularPreprocessor(
            categorical_columns=self.config.get("categorical_columns", [])
        )

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        try:
            import torch
            from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "TabNet requires `pytorch-tabnet`. Install the optional package first."
            ) from exc

        task = self.config.get("task", "regression")
        train_matrix = self._fit_transform(X_train)
        valid_matrix = self._transform(X_valid) if X_valid is not None else None
        params = dict(self.config.get("params", {}))
        optimizer_name = str(params.pop("optimizer", "adam")).lower()
        optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
        if optimizer_name not in optimizers:
            raise ValueError(f"Unsupported TabNet optimizer: {optimizer_name}")
        params["optimizer_fn"] = optimizers[optimizer_name]
        params.setdefault("optimizer_params", {"lr": 0.02})
        params["cat_idxs"] = self.categorical_indices_
        params["cat_dims"] = self.categorical_dimensions_

        estimator = TabNetClassifier if task == "classification" else TabNetRegressor
        self.model = estimator(**params)
        train_target = self._target(y_train, task)
        valid_target = None if y_valid is None else self._target(y_valid, task)
        fit_params = dict(self.config.get("fit_params", {}))
        eval_metric = fit_params.get("eval_metric")
        if isinstance(eval_metric, str):
            fit_params["eval_metric"] = [eval_metric]

        if valid_matrix is not None and valid_target is not None:
            fit_params["eval_set"] = [(valid_matrix, valid_target)]
            fit_params["eval_name"] = ["validation"]
        else:
            fit_params.pop("eval_metric", None)
            fit_params["patience"] = 0
        self.model.fit(train_matrix, train_target, **fit_params)
        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("TabNetModel must be fitted before prediction")
        return np.asarray(self.model.predict(self._transform(X)), dtype=float).reshape(
            -1
        )

    def predict_positive_probability(self, X):
        if self.config.get("task", "regression") != "classification":
            return None
        probability = self.model.predict_proba(self._transform(X))
        return np.asarray(probability[:, 1], dtype=float)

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
        best_epoch = getattr(self.model, "best_epoch", None)
        if best_epoch is not None and best_epoch >= 0:
            config.setdefault("fit_params", {})["max_epochs"] = int(best_epoch) + 1
        config.setdefault("fit_params", {})["patience"] = 0
        return config

    def _fit_transform(self, X):
        configured = list(self.config.get("feature_columns", []))
        self.feature_columns_ = configured or list(X.columns)
        selected = self._select_features(X)
        encoded = self.preprocessor.fit_transform(selected)
        self.categorical_indices_ = [
            encoded.columns.get_loc(column)
            for column in self.preprocessor.categorical_columns_
        ]
        self.categorical_dimensions_ = [
            len(self.preprocessor.category_maps_[column]) + 1
            for column in self.preprocessor.categorical_columns_
        ]
        return self._shift_categoricals(encoded)

    def _transform(self, X):
        selected = self._select_features(X)
        return self._shift_categoricals(self.preprocessor.transform(selected))

    def _select_features(self, X):
        columns = getattr(
            self, "feature_columns_", list(self.config.get("feature_columns", []))
        )
        if not columns:
            return X
        missing = sorted(set(columns) - set(X.columns))
        if missing:
            raise ValueError(f"TabNet is missing configured features: {missing}")
        return X.loc[:, columns]

    def _shift_categoricals(self, encoded):
        shifted = encoded.copy()
        for column in self.preprocessor.categorical_columns_:
            shifted[column] = shifted[column] + 1
        return shifted.to_numpy(dtype="float32")

    @staticmethod
    def _target(y, task):
        values = np.asarray(y)
        if task == "classification":
            return values.astype("int64").reshape(-1)
        return values.astype("float32").reshape(-1, 1)
