"""Leakage-safe baselines that use features already present at forecast time."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel


class NaiveModel(BaseModel):
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        X_valid: pd.DataFrame | None = None,
        y_valid: pd.Series | np.ndarray | None = None,
    ) -> NaiveModel:
        strategy = self.config.get("strategy", "lag_1w")
        allowed = {"lag_1w", "rolling_4w", "mean", "zero"}
        if strategy not in allowed:
            raise ValueError(
                f"Unknown naive strategy '{strategy}'. Choose from {allowed}"
            )
        self.strategy_ = strategy
        self.train_mean_ = float(np.asarray(y_train, dtype=float).mean())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "strategy_"):
            raise RuntimeError("NaiveModel must be fitted before prediction")

        if self.strategy_ == "lag_1w":
            if "lag_qty_1w" not in X:
                raise ValueError("lag_qty_1w is required by the lag_1w baseline")
            prediction = X["lag_qty_1w"].to_numpy(dtype=float)
        elif self.strategy_ == "rolling_4w":
            if "rolling_avg_qty_4w" not in X:
                raise ValueError(
                    "rolling_avg_qty_4w is required by the rolling_4w baseline"
                )
            prediction = X["rolling_avg_qty_4w"].to_numpy(dtype=float)
        elif self.strategy_ == "mean":
            prediction = np.full(len(X), self.train_mean_, dtype=float)
        else:
            prediction = np.zeros(len(X), dtype=float)

        return np.nan_to_num(prediction, nan=0.0, posinf=0.0, neginf=0.0)
