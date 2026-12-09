"""Separate, leakage-safe time-series return models for each company."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import BayesianRidge, ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.equity_signal.contracts import require_columns, require_unique


class ModelUnavailableError(RuntimeError):
    """Raised when a requested research model cannot honor the data contract."""


@dataclass
class _ModelState:
    model: Any
    fitted_position: int
    train_observations: int
    train_end: pd.Timestamp


class _TorchSequenceRegressor:
    """Small LSTM/TCN regressor for the explicitly ordered lag matrix."""

    def __init__(
        self,
        architecture: str,
        *,
        lookback: int,
        channels: int,
        hidden_size: int = 8,
        dropout: float = 0.2,
        epochs: int = 100,
        patience: int = 12,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-3,
        random_state: int = 17,
    ):
        self.architecture = architecture
        self.lookback = lookback
        self.channels = channels
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.epochs = epochs
        self.patience = patience
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.random_state = random_state

    def fit(self, features: np.ndarray, target: np.ndarray) -> _TorchSequenceRegressor:
        try:
            import torch
            from torch import nn
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ModelUnavailableError("TCN/LSTM requires PyTorch") from exc

        torch.manual_seed(self.random_state)
        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(target, dtype=np.float32).reshape(-1, 1)
        if x.shape[1] != self.lookback * self.channels:
            raise ValueError("Sequence feature layout does not match lookback*channels")
        self.x_mean_ = x.mean(axis=0, keepdims=True)
        self.x_scale_ = x.std(axis=0, keepdims=True)
        self.x_scale_[self.x_scale_ < 1e-7] = 1.0
        self.y_mean_ = float(y.mean())
        self.y_scale_ = float(y.std())
        if self.y_scale_ < 1e-7:
            self.y_scale_ = 1.0
        x = ((x - self.x_mean_) / self.x_scale_).reshape(
            -1, self.lookback, self.channels
        )
        y = (y - self.y_mean_) / self.y_scale_

        class LSTMNetwork(nn.Module):
            def __init__(self, channels: int, hidden: int, dropout: float):
                super().__init__()
                self.recurrent = nn.LSTM(channels, hidden, batch_first=True)
                self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

            def forward(self, values: Any) -> Any:
                sequence, _ = self.recurrent(values)
                return self.head(sequence[:, -1, :])

        class TCNNetwork(nn.Module):
            def __init__(self, channels: int, hidden: int, dropout: float):
                super().__init__()
                self.kernel_size = 2
                self.conv1 = nn.Conv1d(channels, hidden, self.kernel_size, padding=1)
                self.conv2 = nn.Conv1d(hidden, hidden, self.kernel_size, padding=1)
                self.activation = nn.ReLU()
                self.dropout = nn.Dropout(dropout)
                self.head = nn.Linear(hidden, 1)

            def _causal(self, convolution: Any, values: Any) -> Any:
                result = convolution(values)
                return result[..., : values.shape[-1]]

            def forward(self, values: Any) -> Any:
                values = values.transpose(1, 2)
                values = self.dropout(self.activation(self._causal(self.conv1, values)))
                values = self.dropout(self.activation(self._causal(self.conv2, values)))
                return self.head(values[:, :, -1])

        if self.architecture == "lstm":
            network = LSTMNetwork(self.channels, self.hidden_size, self.dropout)
        elif self.architecture == "tcn":
            network = TCNNetwork(self.channels, self.hidden_size, self.dropout)
        else:  # pragma: no cover - factory prevents this
            raise ValueError(f"Unknown sequence architecture: {self.architecture}")

        validation_count = max(1, int(len(x) * 0.2)) if len(x) >= 10 else 0
        split = len(x) - validation_count
        train_x = torch.from_numpy(x[:split])
        train_y = torch.from_numpy(y[:split])
        validation_x = torch.from_numpy(x[split:]) if validation_count else None
        validation_y = torch.from_numpy(y[split:]) if validation_count else None
        optimizer = torch.optim.AdamW(
            network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        loss_function = nn.MSELoss()
        best_loss = np.inf
        best_state = None
        stale = 0
        for _ in range(self.epochs):
            network.train()
            optimizer.zero_grad()
            loss = loss_function(network(train_x), train_y)
            loss.backward()
            optimizer.step()
            network.eval()
            with torch.no_grad():
                validation_loss = (
                    float(loss_function(network(validation_x), validation_y))
                    if validation_count
                    else float(loss)
                )
            if validation_loss < best_loss - 1e-7:
                best_loss = validation_loss
                best_state = {
                    key: value.detach().clone()
                    for key, value in network.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is not None:
            network.load_state_dict(best_state)
        self.network_ = network.eval()
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        import torch

        x = np.asarray(features, dtype=np.float32)
        x = ((x - self.x_mean_) / self.x_scale_).reshape(
            -1, self.lookback, self.channels
        )
        with torch.no_grad():
            prediction = self.network_(torch.from_numpy(x)).numpy().reshape(-1)
        return prediction * self.y_scale_ + self.y_mean_


def build_stock_model_features(
    panel: pd.DataFrame,
    *,
    target_column: str = "idiosyncratic_return",
    demand_features: list[str] | None = None,
    company_column: str = "company_name",
    date_column: str = "week_start_date",
    lookback: int = 4,
    require_regular_weekly_lags: bool = True,
) -> tuple[pd.DataFrame, list[str], int]:
    """Build time-major demand and autoregressive lags without current targets.

    When ``require_regular_weekly_lags`` is true, a shifted observation is kept
    only when it is exactly the requested number of seven-day periods old.  This
    prevents a missing month from being silently treated as a one-week lag.
    """

    demand_features = list(
        demand_features
        or ["forecast_surprise_z", "forecast_surprise_raw", "predicted_demand_growth"]
    )
    require_columns(
        panel,
        [company_column, date_column, target_column, *demand_features],
        "stock-model panel",
    )
    require_unique(panel, [company_column, date_column], "stock-model panel")
    if lookback < 1:
        raise ValueError("lookback must be positive")
    data = panel.copy().sort_values([company_column, date_column], ignore_index=True)
    data[date_column] = pd.to_datetime(data[date_column], errors="raise")
    feature_columns: list[str] = []
    grouped = data.groupby(company_column, observed=True, sort=False)
    # Oldest-to-newest order gives the neural models a true temporal axis.
    for lag in reversed(range(lookback)):
        for source in demand_features:
            name = f"{source}__lag_{lag}"
            data[name] = grouped[source].shift(lag)
            if require_regular_weekly_lags:
                source_date = grouped[date_column].shift(lag)
                expected_date = data[date_column] - pd.Timedelta(days=7 * lag)
                data[name] = data[name].where(source_date.eq(expected_date))
            feature_columns.append(name)
        target_name = f"{target_column}__lag_{lag + 1}"
        data[target_name] = grouped[target_column].shift(lag + 1)
        if require_regular_weekly_lags:
            target_date = grouped[date_column].shift(lag + 1)
            expected_date = data[date_column] - pd.Timedelta(days=7 * (lag + 1))
            data[target_name] = data[target_name].where(target_date.eq(expected_date))
        feature_columns.append(target_name)
    return data, feature_columns, len(demand_features) + 1


def _make_model(
    name: str,
    params: dict[str, Any],
    *,
    lookback: int,
    channels: int,
) -> Any:
    if name == "arx":
        return make_pipeline(
            StandardScaler(), Ridge(alpha=float(params.get("alpha", 1.0)))
        )
    if name == "bayesian_ridge":
        allowed = {
            key: value
            for key, value in params.items()
            if key in {"alpha_1", "alpha_2", "lambda_1", "lambda_2", "tol"}
        }
        return make_pipeline(StandardScaler(), BayesianRidge(**allowed))
    if name == "elastic_net":
        return make_pipeline(
            StandardScaler(),
            ElasticNet(
                alpha=float(params.get("alpha", 0.01)),
                l1_ratio=float(params.get("l1_ratio", 0.2)),
                max_iter=int(params.get("max_iter", 10_000)),
                random_state=int(params.get("random_state", 17)),
            ),
        )
    if name == "pls":
        components = min(int(params.get("n_components", 2)), lookback * channels)
        return make_pipeline(StandardScaler(), PLSRegression(n_components=components))
    if name == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ModelUnavailableError("lightgbm is not installed") from exc
        defaults = {
            "n_estimators": 100,
            "learning_rate": 0.03,
            "max_depth": 3,
            "num_leaves": 7,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "verbosity": -1,
            "n_jobs": 1,
            "random_state": 17,
        }
        defaults.update(params)
        return LGBMRegressor(**defaults)
    if name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ModelUnavailableError("xgboost is not installed") from exc
        defaults = {
            "n_estimators": 100,
            "learning_rate": 0.03,
            "max_depth": 3,
            "min_child_weight": 10,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "objective": "reg:squarederror",
            "n_jobs": 1,
            "random_state": 17,
        }
        defaults.update(params)
        return XGBRegressor(**defaults)
    if name in {"tcn", "lstm"}:
        return _TorchSequenceRegressor(
            name,
            lookback=lookback,
            channels=channels,
            **params,
        )
    if name == "tft":
        raise ModelUnavailableError(
            "TFT is intentionally gated: it requires a multi-series dataset and "
            "substantially more history than five separate 52-week samples"
        )
    if name == "gnn":
        raise ModelUnavailableError(
            "GNN is incompatible with separate per-company estimation because a "
            "cross-company graph necessarily pools information"
        )
    raise ValueError(f"Unknown stock model: {name}")


def walk_forward_stock_models(
    panel: pd.DataFrame,
    *,
    models: list[str] | None = None,
    model_params: dict[str, dict[str, Any]] | None = None,
    target_column: str = "idiosyncratic_return",
    demand_features: list[str] | None = None,
    company_column: str = "company_name",
    date_column: str = "week_start_date",
    signal_timestamp_column: str = "signal_generated_at",
    outcome_available_column: str = "exit_date",
    evaluation_column: str = "_evaluation_row",
    lookback: int = 4,
    min_train_observations: int = 52,
    retrain_every: int = 1,
    fail_fast: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit each requested model independently for each company through time."""

    models = list(models or ["arx", "bayesian_ridge"])
    model_params = model_params or {}
    if min_train_observations < 8:
        raise ValueError("min_train_observations must be at least 8")
    if retrain_every < 1:
        raise ValueError("retrain_every must be positive")
    prepared, feature_columns, channels = build_stock_model_features(
        panel,
        target_column=target_column,
        demand_features=demand_features,
        company_column=company_column,
        date_column=date_column,
        lookback=lookback,
    )
    availability_enforced = {
        signal_timestamp_column,
        outcome_available_column,
    }.issubset(prepared.columns)
    if availability_enforced:
        prepared[signal_timestamp_column] = pd.to_datetime(
            prepared[signal_timestamp_column], errors="raise", utc=True
        )
        available = pd.to_datetime(prepared[outcome_available_column], errors="raise")
        prepared["_model_outcome_available"] = (
            available.dt.tz_localize("UTC")
            if available.dt.tz is None
            else available.dt.tz_convert("UTC")
        )

    predictions: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    for company, group in prepared.groupby(company_column, observed=True, sort=True):
        group = group.sort_values(date_column).reset_index(drop=True)
        states: dict[str, _ModelState] = {}
        failures: dict[str, str] = {}
        prediction_counts = {name: 0 for name in models}
        for position, row in group.iterrows():
            should_predict = (
                bool(row[evaluation_column])
                if evaluation_column in group.columns
                else True
            )
            current_features = row[feature_columns].to_numpy(dtype=float)
            if not should_predict or not np.isfinite(current_features).all():
                continue
            candidates = group.iloc[:position]
            if availability_enforced:
                candidates = candidates.loc[
                    candidates["_model_outcome_available"]
                    < row[signal_timestamp_column]
                ]
            train = candidates.dropna(subset=[target_column, *feature_columns])
            if len(train) < min_train_observations:
                continue
            train_x = train[feature_columns].to_numpy(float)
            train_y = train[target_column].to_numpy(float)
            for name in models:
                if name in failures:
                    continue
                state = states.get(name)
                needs_refit = (
                    state is None or position - state.fitted_position >= retrain_every
                )
                try:
                    if needs_refit:
                        model = _make_model(
                            name,
                            dict(model_params.get(name, {})),
                            lookback=lookback,
                            channels=channels,
                        )
                        model.fit(train_x, train_y)
                        state = _ModelState(
                            model=model,
                            fitted_position=position,
                            train_observations=len(train),
                            train_end=pd.Timestamp(train[date_column].max()),
                        )
                        states[name] = state
                    prediction = float(
                        np.asarray(
                            state.model.predict(current_features.reshape(1, -1))
                        ).reshape(-1)[0]
                    )
                    predictions.append(
                        {
                            company_column: company,
                            date_column: row[date_column],
                            "model": name,
                            "prediction": prediction,
                            "actual_return": float(row[target_column]),
                            "train_observations": state.train_observations,
                            "train_end": state.train_end,
                            "features": ",".join(feature_columns),
                        }
                    )
                    prediction_counts[name] += 1
                except (ModelUnavailableError, ImportError, ValueError) as exc:
                    if fail_fast:
                        raise
                    failures[name] = str(exc)

        for name in models:
            status_rows.append(
                {
                    company_column: company,
                    "model": name,
                    "status": "unavailable" if name in failures else "ok",
                    "message": failures.get(name, ""),
                    "predictions": prediction_counts[name],
                }
            )
    return pd.DataFrame(predictions), pd.DataFrame(status_rows)


def evaluate_stock_model_predictions(
    predictions: pd.DataFrame,
    *,
    company_column: str = "company_name",
) -> pd.DataFrame:
    """Return per-company/model OOT error and directional metrics."""

    if predictions.empty:
        return pd.DataFrame()
    require_columns(
        predictions,
        [company_column, "model", "prediction", "actual_return"],
        "stock-model predictions",
    )
    rows = []
    for (company, model), group in predictions.groupby(
        [company_column, "model"], observed=True, sort=True
    ):
        error = group["prediction"] - group["actual_return"]
        correlation = (
            group[["prediction", "actual_return"]].corr().iloc[0, 1]
            if len(group) >= 3
            else np.nan
        )
        rows.append(
            {
                company_column: company,
                "model": model,
                "observations": len(group),
                "mae": float(error.abs().mean()),
                "rmse": float(np.sqrt(np.mean(np.square(error)))),
                "directional_accuracy": float(
                    (
                        np.sign(group["prediction"]) == np.sign(group["actual_return"])
                    ).mean()
                ),
                "correlation": float(correlation),
            }
        )
    return pd.DataFrame(rows)
