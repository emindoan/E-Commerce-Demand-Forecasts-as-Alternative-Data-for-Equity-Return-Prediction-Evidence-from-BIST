"""Model-agnostic training operations."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel


@dataclass
class TrainingResult:
    model: BaseModel
    prediction: np.ndarray
    probability: np.ndarray | None
    quantile_predictions: dict[float, np.ndarray] | None
    predictive_samples: np.ndarray | None
    interval_lower: np.ndarray | None
    interval_upper: np.ndarray | None
    event_threshold: float | None
    fit_seconds: float
    predict_seconds: float


class Trainer:
    """The trainer deliberately has no registry or model-specific branches."""

    def fit_predict(
        self,
        model: BaseModel,
        X_train: pd.DataFrame,
        y_train,
        X_valid: pd.DataFrame,
        y_valid=None,
    ) -> TrainingResult:
        started = perf_counter()
        model.fit(X_train, y_train, X_valid, y_valid)
        fit_seconds = perf_counter() - started

        started = perf_counter()
        prediction = np.asarray(model.predict(X_valid), dtype=float).reshape(-1)
        probability = model.predict_positive_probability(X_valid)
        if probability is not None:
            probability = np.asarray(probability, dtype=float).reshape(-1)
        predictive_samples = model.predict_samples(X_valid)
        if predictive_samples is not None:
            predictive_samples = np.asarray(predictive_samples, dtype=float)
            if predictive_samples.ndim != 2 or predictive_samples.shape[0] != len(
                X_valid
            ):
                raise ValueError(
                    "Predictive samples must have shape (n_validation_rows, n_samples)"
                )
        quantile_predictions = model.predict_quantiles(
            X_valid, samples=predictive_samples
        )
        if quantile_predictions is not None:
            quantile_predictions = {
                float(quantile): np.asarray(values, dtype=float).reshape(-1)
                for quantile, values in quantile_predictions.items()
            }

        interval = None
        if quantile_predictions is not None:
            lower = quantile_predictions.get(0.10)
            upper = quantile_predictions.get(0.90)
            if lower is not None and upper is not None:
                interval = (lower, upper)
        if interval is None:
            interval = model.predict_interval(X_valid)
        interval_lower = None
        interval_upper = None
        if interval is not None:
            interval_lower = np.asarray(interval[0], dtype=float).reshape(-1)
            interval_upper = np.asarray(interval[1], dtype=float).reshape(-1)
        predict_seconds = perf_counter() - started
        return TrainingResult(
            model=model,
            prediction=prediction,
            probability=probability,
            quantile_predictions=quantile_predictions,
            predictive_samples=predictive_samples,
            interval_lower=interval_lower,
            interval_upper=interval_upper,
            event_threshold=model.event_threshold,
            fit_seconds=fit_seconds,
            predict_seconds=predict_seconds,
        )

    def fit(self, model: BaseModel, X_train: pd.DataFrame, y_train) -> BaseModel:
        return model.fit(X_train, y_train)
