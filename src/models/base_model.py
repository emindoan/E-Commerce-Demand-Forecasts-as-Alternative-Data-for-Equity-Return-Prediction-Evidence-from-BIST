"""Common interface implemented by every forecasting model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


class BaseModel(ABC):
    """Minimal model contract used by the trainer and experiment runner.

    Model-specific details (encoding, early stopping, checkpoints and optional
    probabilities) stay inside the adapter.  The orchestration layer only calls
    :meth:`fit`, :meth:`predict` and :meth:`save`.
    """

    def __init__(self, config: Mapping[str, Any] | None = None):
        self.config: dict[str, Any] = dict(config or {})
        self.model: Any = None

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        X_valid: pd.DataFrame | None = None,
        y_valid: pd.Series | np.ndarray | None = None,
    ) -> BaseModel:
        """Fit the model and return ``self``."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return one numeric forecast per input row."""

    def predict_positive_probability(self, X: pd.DataFrame) -> np.ndarray | None:
        """Return P(quantity > 0) for hurdle classifiers when available."""

        return None

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray] | None:
        """Return lower/upper predictive bounds when supported."""

        return None

    def predict_samples(
        self, X: pd.DataFrame, n_samples: int | None = None
    ) -> np.ndarray | None:
        """Return predictive scenarios with shape ``(n_rows, n_samples)``.

        Point-only adapters can keep the default ``None`` implementation.  Scenario
        samples are intentionally transient: the evaluator stores compact quantiles
        and aggregate reports instead of a potentially very large sample matrix.
        """

        return None

    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: tuple[float, ...] | list[float] | None = None,
        samples: np.ndarray | None = None,
    ) -> dict[float, np.ndarray] | None:
        """Return row-level predictive quantiles derived from model scenarios."""

        requested = tuple(
            float(value)
            for value in (
                quantiles
                if quantiles is not None
                else self.config.get("prediction_quantiles", (0.10, 0.50, 0.90))
            )
        )
        if not requested or any(not 0.0 < value < 1.0 for value in requested):
            raise ValueError("Prediction quantiles must be strictly between 0 and 1")
        scenarios = self.predict_samples(X) if samples is None else samples
        if scenarios is None:
            return None
        scenarios = np.asarray(scenarios, dtype=float)
        if scenarios.ndim != 2 or scenarios.shape[0] != len(X):
            raise ValueError(
                "Predictive samples must have shape (n_rows, n_samples)"
            )
        if scenarios.shape[1] < 2 or not np.isfinite(scenarios).all():
            raise ValueError("Predictive samples must contain at least two finite draws")
        return {
            quantile: np.quantile(scenarios, quantile, axis=1)
            for quantile in requested
        }

    def get_feature_importance(self) -> pd.DataFrame | None:
        """Return ``feature``/``importance`` columns when the model supports it."""

        return None

    def get_diagnostic_tables(self) -> dict[str, pd.DataFrame]:
        """Return optional model-specific diagnostic tables for artifact storage."""

        return {}

    def get_refit_config(self) -> dict[str, Any]:
        """Configuration for refitting on train+validation after model selection."""

        return deepcopy(self.config)

    @property
    def event_threshold(self) -> float | None:
        """Classification threshold used by a hurdle adapter, if applicable."""

        return None

    def save(self, path: str | Path) -> Path:
        """Persist the complete adapter, including preprocessing state."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> BaseModel:
        loaded = joblib.load(path)
        if not isinstance(loaded, BaseModel):
            raise TypeError(f"Artifact at {path} is not a BaseModel adapter")
        return loaded

    @property
    def model_name(self) -> str:
        return str(self.config.get("name", self.__class__.__name__))
