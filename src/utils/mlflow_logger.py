"""Small optional MLflow boundary; local artifacts remain the source of truth."""

from __future__ import annotations

import math
from contextlib import nullcontext


class MLflowLogger:
    def __init__(self, enabled=False, experiment_name="default", tracking_uri=None):
        self.enabled = bool(enabled)
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        self.mlflow = None

    def start_run(self, run_name):
        if not self.enabled:
            return nullcontext()
        try:
            import mlflow
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "MLflow logging is enabled but mlflow is not installed"
            ) from exc
        self.mlflow = mlflow
        if self.tracking_uri:
            mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        return mlflow.start_run(run_name=run_name)

    def log_params(self, params, prefix=""):
        if not self.enabled:
            return
        for key, value in params.items():
            name = f"{prefix}{key}"
            self.mlflow.log_param(name, str(value)[:500])

    def log_metrics(self, metrics, prefix=""):
        if not self.enabled:
            return
        valid = {
            f"{prefix}{key}": float(value)
            for key, value in metrics.items()
            if value is not None
            and isinstance(value, (int, float))
            and math.isfinite(float(value))
        }
        if valid:
            self.mlflow.log_metrics(valid)

    def log_artifacts(self, path):
        if self.enabled:
            self.mlflow.log_artifacts(str(path))
