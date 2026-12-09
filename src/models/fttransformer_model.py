"""Self-contained PyTorch FT-Transformer adapter for mixed tabular data."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel

try:  # Imported by the registry only when torch is available.
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:  # pragma: no cover - guarded by the lazy registry
    torch = None
    nn = object
    DataLoader = TensorDataset = None


class _FTTransformerNetwork(nn.Module):
    """One token per feature plus a CLS token, followed by self-attention."""

    def __init__(
        self,
        categorical_dimensions,
        numerical_count,
        token_dimension,
        depth,
        heads,
        dropout,
        feedforward_multiplier,
    ):
        super().__init__()
        self.categorical_embeddings = nn.ModuleList(
            [nn.Embedding(size, token_dimension) for size in categorical_dimensions]
        )
        self.numerical_weight = nn.Parameter(
            torch.empty(numerical_count, token_dimension)
        )
        self.numerical_bias = nn.Parameter(torch.empty(numerical_count, token_dimension))
        self.cls_token = nn.Parameter(torch.empty(1, 1, token_dimension))
        layer = nn.TransformerEncoderLayer(
            d_model=token_dimension,
            nhead=heads,
            dim_feedforward=token_dimension * feedforward_multiplier,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
        self.output = nn.Sequential(
            nn.LayerNorm(token_dimension),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(token_dimension, 1),
        )
        self.log_dispersion = nn.Parameter(torch.tensor(0.0))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.numerical_weight, std=0.02)
        nn.init.zeros_(self.numerical_bias)

    def forward(self, numerical, categorical):
        tokens = []
        if self.numerical_weight.shape[0]:
            tokens.append(
                numerical.unsqueeze(-1) * self.numerical_weight.unsqueeze(0)
                + self.numerical_bias.unsqueeze(0)
            )
        if len(self.categorical_embeddings):
            tokens.append(
                torch.stack(
                    [
                        embedding(categorical[:, index])
                        for index, embedding in enumerate(
                            self.categorical_embeddings
                        )
                    ],
                    dim=1,
                )
            )
        features = torch.cat(tokens, dim=1)
        cls = self.cls_token.expand(len(features), -1, -1)
        encoded = self.transformer(torch.cat([cls, features], dim=1))
        return self.output(encoded[:, 0]).squeeze(-1)


class FTTransformerModel(BaseModel):
    """FT-Transformer supporting binary occurrence or positive-quantity regression."""

    missing_token = "__MISSING__"

    def __init__(self, config=None):
        if torch is None:  # pragma: no cover - guarded by registry
            raise ImportError("FT-Transformer requires PyTorch (`torch`).")
        super().__init__(config)
        self.task = self.config.get("task", "regression")
        if self.task not in {"classification", "regression"}:
            raise ValueError("FTTransformer task must be classification or regression")
        self.response_link = self.config.get("response_link", "exp")
        if self.response_link not in {"exp", "identity"}:
            raise ValueError("FTTransformer response_link must be exp or identity")

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        self._fit_preprocessor(X_train)
        train_numerical, train_categorical = self._transform(X_train)
        train_target = self._prepare_target(y_train)
        valid_data = None
        if X_valid is not None and y_valid is not None:
            valid_numerical, valid_categorical = self._transform(X_valid)
            valid_data = (
                valid_numerical,
                valid_categorical,
                self._prepare_target(y_valid),
            )

        seed = int(self.config.get("random_seed", 42))
        np.random.seed(seed)
        torch.manual_seed(seed)
        params = self.config.get("params", {})
        token_dimension = int(params.get("token_dimension", 32))
        heads = int(params.get("heads", 8))
        if token_dimension % heads:
            raise ValueError("FT-Transformer token_dimension must be divisible by heads")
        self.model = _FTTransformerNetwork(
            categorical_dimensions=[
                len(self.category_maps_[column]) + 1
                for column in self.categorical_columns_
            ],
            numerical_count=len(self.numerical_columns_),
            token_dimension=token_dimension,
            depth=int(params.get("depth", 3)),
            heads=heads,
            dropout=float(params.get("dropout", 0.15)),
            feedforward_multiplier=int(params.get("feedforward_multiplier", 4)),
        )
        self.device_ = self._resolve_device()
        self.model.to(self.device_)

        target_tensor = torch.from_numpy(train_target)
        train_dataset = TensorDataset(
            torch.from_numpy(train_numerical),
            torch.from_numpy(train_categorical),
            target_tensor,
        )
        fit_params = self.config.get("fit_params", {})
        batch_size = int(fit_params.get("batch_size", 1024))
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=int(fit_params.get("num_workers", 0)),
            drop_last=False,
        )
        valid_loader = self._loader(valid_data, batch_size) if valid_data else None
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(params.get("learning_rate", 0.001)),
            weight_decay=float(params.get("weight_decay", 0.0001)),
        )
        loss_function = self._loss_function(train_target)
        max_epochs = int(fit_params.get("max_epochs", fit_params.get("epochs", 50)))
        patience = int(fit_params.get("patience", 8)) if valid_loader else 0
        minimum_delta = float(fit_params.get("minimum_delta", 1e-5))
        gradient_clip = float(fit_params.get("gradient_clip", 1.0))
        best_loss = np.inf
        best_state = None
        stale_epochs = 0
        history = []

        for epoch in range(max_epochs):
            train_loss = self._train_epoch(
                train_loader, optimizer, loss_function, gradient_clip
            )
            valid_loss = (
                self._evaluate_metric(valid_loader, loss_function)
                if valid_loader
                else train_loss
            )
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "validation_selection_metric": valid_loss,
                    "selection_metric_name": self.config.get(
                        "early_stopping_metric",
                        "log_loss" if self.task == "classification" else "wmape",
                    ),
                }
            )
            if valid_loss < best_loss - minimum_delta:
                best_loss = valid_loss
                best_state = deepcopy(self.model.state_dict())
                self.best_epoch_ = epoch + 1
                stale_epochs = 0
            else:
                stale_epochs += 1
            if patience and stale_epochs >= patience:
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.training_history_ = pd.DataFrame(history)
        return self

    def predict(self, X):
        raw = self._predict_raw(X)
        if self.task == "classification":
            return (self._sigmoid(raw) >= 0.5).astype(float)
        return self._quantity_from_raw(raw)

    def predict_positive_probability(self, X):
        if self.task != "classification":
            return None
        return self._sigmoid(self._predict_raw(X))

    def get_refit_config(self):
        config = super().get_refit_config()
        if hasattr(self, "best_epoch_"):
            config.setdefault("fit_params", {})["max_epochs"] = self.best_epoch_
        config.setdefault("fit_params", {})["patience"] = 0
        return config

    def get_diagnostic_tables(self):
        if not hasattr(self, "training_history_"):
            return {}
        return {"training_history": self.training_history_}

    def save(self, path: str | Path) -> Path:
        self.move_to_cpu()
        return super().save(path)

    def move_to_cpu(self):
        """Make the artifact portable and safe to load on machines without MPS/CUDA."""

        if self.model is not None:
            self.model.to("cpu")
            self.device_ = torch.device("cpu")
        return self

    def _fit_preprocessor(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FT-Transformer requires a pandas DataFrame")
        configured_features = list(self.config.get("feature_columns", []))
        self.feature_columns_ = configured_features or list(X.columns)
        missing = sorted(set(self.feature_columns_) - set(X.columns))
        if missing:
            raise ValueError(f"FT-Transformer is missing configured features: {missing}")
        self.categorical_columns_ = list(
            self.config.get("categorical_columns", [])
        )
        missing_categories = sorted(
            set(self.categorical_columns_) - set(self.feature_columns_)
        )
        if missing_categories:
            raise ValueError(
                "FT-Transformer categorical columns are not features: "
                f"{missing_categories}"
            )
        configured_numerical = list(self.config.get("numerical_columns", []))
        self.numerical_columns_ = configured_numerical or [
            column
            for column in self.feature_columns_
            if column not in self.categorical_columns_
        ]
        overlap = set(self.numerical_columns_) & set(self.categorical_columns_)
        if overlap:
            raise ValueError(f"FT-Transformer columns have duplicate roles: {overlap}")
        uncovered = set(self.feature_columns_) - set(self.numerical_columns_) - set(
            self.categorical_columns_
        )
        if uncovered:
            raise ValueError(f"FT-Transformer features have no assigned role: {uncovered}")
        if not self.feature_columns_:
            raise ValueError("FT-Transformer requires at least one feature")
        self.log1p_columns_ = set(self.config.get("log1p_columns", []))
        invalid_log_columns = sorted(
            self.log1p_columns_ - set(self.numerical_columns_)
        )
        if invalid_log_columns:
            raise ValueError(
                "FT-Transformer log1p columns must be numerical features: "
                f"{invalid_log_columns}"
            )

        self.category_maps_ = {}
        for column in self.categorical_columns_:
            values = self._categorical_values(X[column])
            self.category_maps_[column] = {
                value: index + 1
                for index, value in enumerate(sorted(values.unique()))
            }
        self.numeric_fill_values_ = {}
        self.numeric_means_ = {}
        self.numeric_scales_ = {}
        for column in self.numerical_columns_:
            values = self._model_numeric_values(X[column], column)
            median = values.median()
            fill = float(median) if pd.notna(median) else 0.0
            filled = values.fillna(fill)
            scale = float(filled.std(ddof=0))
            self.numeric_fill_values_[column] = fill
            self.numeric_means_[column] = float(filled.mean())
            self.numeric_scales_[column] = scale if scale > 1e-8 else 1.0

    def _transform(self, X):
        missing = sorted(set(self.feature_columns_) - set(X.columns))
        if missing:
            raise ValueError(f"FT-Transformer prediction features are missing: {missing}")
        numerical = np.empty((len(X), len(self.numerical_columns_)), dtype="float32")
        for index, column in enumerate(self.numerical_columns_):
            values = self._model_numeric_values(X[column], column).fillna(
                self.numeric_fill_values_[column]
            )
            numerical[:, index] = (
                (values.to_numpy(float) - self.numeric_means_[column])
                / self.numeric_scales_[column]
            ).astype("float32")
        categorical = np.empty(
            (len(X), len(self.categorical_columns_)), dtype="int64"
        )
        for index, column in enumerate(self.categorical_columns_):
            categorical[:, index] = (
                self._categorical_values(X[column])
                .map(self.category_maps_[column])
                .fillna(0)
                .to_numpy("int64")
            )
        return numerical, categorical

    def _prepare_target(self, y):
        target = np.asarray(y, dtype="float32").reshape(-1)
        if not np.isfinite(target).all():
            raise ValueError("FT-Transformer target must be finite")
        if self.task == "classification":
            unique = set(np.unique(target))
            if not unique <= {0.0, 1.0}:
                raise ValueError("Classification target must contain only 0 and 1")
            return target
        if self.response_link == "exp" and (target < 0).any():
            raise ValueError("Quantity target must be non-negative")
        return target.astype("float32")

    def _loss_function(self, target):
        if self.task == "classification":
            positives = float(target.sum())
            negatives = float(len(target) - positives)
            weight = negatives / positives if positives > 0 else 1.0
            return nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor(
                    weight, dtype=torch.float32, device=self.device_
                )
            )
        loss_name = self.config.get("loss", "zero_truncated_negative_binomial")
        supported = {
            "zero_truncated_negative_binomial",
            "negative_binomial",
            "tweedie",
            "gamma",
            "mae",
            "huber",
        }
        if loss_name not in supported:
            raise ValueError(
                f"Unsupported FT-Transformer regression loss: {loss_name}"
            )
        if self.response_link == "identity" and loss_name not in {"mae", "huber"}:
            raise ValueError(
                "FT-Transformer identity response_link supports mae or huber loss"
            )
        if loss_name == "zero_truncated_negative_binomial" and (target <= 0).any():
            raise ValueError(
                "Zero-truncated Negative Binomial requires strictly positive "
                "targets; use it inside the hurdle quantity stage"
            )

        initial_dispersion = float(
            self.config.get("negative_binomial_dispersion", 1.0)
        )
        with torch.no_grad():
            self.model.log_dispersion.fill_(np.log(max(initial_dispersion, 1e-4)))
        if not self.config.get("learn_dispersion", True):
            self.model.log_dispersion.requires_grad_(False)

        def regression_loss(raw_prediction, actual):
            mean = (
                raw_prediction
                if self.response_link == "identity"
                else torch.exp(torch.clamp(raw_prediction, min=-12.0, max=12.0))
            )
            if loss_name in {
                "negative_binomial",
                "zero_truncated_negative_binomial",
            }:
                dispersion = torch.exp(self.model.log_dispersion).clamp(
                    min=1e-4, max=1e4
                )
                log_probability = (
                    torch.lgamma(actual + dispersion)
                    - torch.lgamma(dispersion)
                    - torch.lgamma(actual + 1.0)
                    + dispersion
                    * (torch.log(dispersion) - torch.log(dispersion + mean))
                    + actual * (torch.log(mean) - torch.log(dispersion + mean))
                )
                if loss_name == "zero_truncated_negative_binomial":
                    log_probability_zero = dispersion * (
                        torch.log(dispersion) - torch.log(dispersion + mean)
                    )
                    log_positive_probability = torch.log(
                        -torch.expm1(log_probability_zero).clamp(max=-1e-8)
                    )
                    log_probability = log_probability - log_positive_probability
                return -log_probability.mean()
            if loss_name == "gamma":
                shape = torch.exp(self.model.log_dispersion).clamp(
                    min=1e-4, max=1e4
                )
                distribution = torch.distributions.Gamma(
                    concentration=shape, rate=shape / mean
                )
                return -distribution.log_prob(actual.clamp_min(1e-6)).mean()
            if loss_name == "tweedie":
                power = float(self.config.get("tweedie_variance_power", 1.5))
                if not 1.0 < power < 2.0:
                    raise ValueError("Tweedie variance power must be between 1 and 2")
                terms = (
                    -(actual * mean.pow(1.0 - power)) / (1.0 - power)
                    + mean.pow(2.0 - power) / (2.0 - power)
                )
                return terms.mean()
            if loss_name == "mae":
                return nn.functional.l1_loss(mean, actual)
            return nn.functional.smooth_l1_loss(
                mean,
                actual,
                beta=float(self.config.get("huber_beta", 1.0)),
            )

        return regression_loss

    def _loader(self, data, batch_size):
        numerical, categorical, target = data
        return DataLoader(
            TensorDataset(
                torch.from_numpy(numerical),
                torch.from_numpy(categorical),
                torch.from_numpy(target),
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )

    def _train_epoch(self, loader, optimizer, loss_function, gradient_clip):
        self.model.train()
        total_loss = 0.0
        total_rows = 0
        for numerical, categorical, target in loader:
            numerical = numerical.to(self.device_)
            categorical = categorical.to(self.device_)
            target = target.to(self.device_)
            optimizer.zero_grad(set_to_none=True)
            prediction = self.model(numerical, categorical)
            loss = loss_function(prediction, target)
            loss.backward()
            if gradient_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(target)
            total_rows += len(target)
        return total_loss / max(total_rows, 1)

    def _evaluate_metric(self, loader, loss_function):
        self.model.eval()
        metric = self.config.get(
            "early_stopping_metric",
            "log_loss" if self.task == "classification" else "wmape",
        )
        total_loss = 0.0
        total_rows = 0
        actual_values = []
        prediction_values = []
        with torch.no_grad():
            for numerical, categorical, target in loader:
                numerical = numerical.to(self.device_)
                categorical = categorical.to(self.device_)
                target = target.to(self.device_)
                raw_prediction = self.model(numerical, categorical)
                loss = loss_function(raw_prediction, target)
                total_loss += float(loss.detach().cpu()) * len(target)
                total_rows += len(target)
                if self.task == "regression" and metric in {"wmape", "mae"}:
                    actual_values.append(target.detach().cpu().numpy())
                    prediction_values.append(
                        self._quantity_from_raw(raw_prediction.detach().cpu().numpy())
                    )
        if self.task == "regression" and metric in {"wmape", "mae"}:
            actual = np.concatenate(actual_values)
            prediction = np.concatenate(prediction_values)
            if metric == "mae":
                return float(np.abs(actual - prediction).mean())
            denominator = np.abs(actual).sum()
            return float(np.abs(actual - prediction).sum() / max(denominator, 1e-12))
        return total_loss / max(total_rows, 1)

    def _predict_raw(self, X):
        if self.model is None:
            raise RuntimeError("FTTransformerModel must be fitted before prediction")
        numerical, categorical = self._transform(X)
        batch_size = int(
            self.config.get("fit_params", {}).get("prediction_batch_size", 4096)
        )
        loader = self._loader(
            (numerical, categorical, np.zeros(len(X), dtype="float32")), batch_size
        )
        self.model.eval()
        predictions = []
        with torch.no_grad():
            for numerical_batch, categorical_batch, _ in loader:
                predictions.append(
                    self.model(
                        numerical_batch.to(self.device_),
                        categorical_batch.to(self.device_),
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
        return np.concatenate(predictions) if predictions else np.array([], dtype=float)

    def _resolve_device(self):
        requested = str(self.config.get("device", "auto")).lower()
        if requested == "auto":
            if torch.cuda.is_available():
                requested = "cuda"
            elif (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
                and not self._loss_requires_cpu_on_mps()
            ):
                requested = "mps"
            else:
                requested = "cpu"
        if requested == "mps" and self._loss_requires_cpu_on_mps():
            requested = "cpu"
        return torch.device(requested)

    def _loss_requires_cpu_on_mps(self):
        """MPS does not currently implement lgamma used by count likelihoods."""

        return self.task == "regression" and self.config.get(
            "loss", "zero_truncated_negative_binomial"
        ) in {
            "negative_binomial",
            "zero_truncated_negative_binomial",
            "gamma",
        }

    def _quantity_from_raw(self, raw):
        # Artifacts trained before ``response_link`` was introduced do not have
        # the instance attribute because pickle bypasses ``__init__``. Their
        # historical behavior was the exponential link.
        response_link = getattr(
            self, "response_link", self.config.get("response_link", "exp")
        )
        if response_link == "identity":
            return np.clip(
                np.asarray(raw, dtype=float),
                float(self.config.get("min_prediction", -np.inf)),
                float(self.config.get("max_prediction", np.inf)),
            )
        base_mean = np.exp(np.clip(np.asarray(raw, dtype=float), -12.0, 12.0))
        if (
            self.config.get("loss", "zero_truncated_negative_binomial")
            == "zero_truncated_negative_binomial"
        ):
            dispersion = float(
                torch.exp(self.model.log_dispersion.detach().cpu()).clamp(
                    min=1e-4, max=1e4
                )
            )
            probability_zero = (dispersion / (dispersion + base_mean)) ** dispersion
            base_mean = base_mean / np.maximum(1.0 - probability_zero, 1e-8)
        return np.clip(
            base_mean, 0.0, float(self.config.get("max_prediction", 10_000.0))
        )

    @classmethod
    def _categorical_values(cls, series):
        return series.astype("string").fillna(cls.missing_token)

    @staticmethod
    def _numeric_values(series):
        return pd.to_numeric(series, errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )

    def _model_numeric_values(self, series, column):
        values = self._numeric_values(series)
        if column in self.log1p_columns_:
            values = np.log1p(values.clip(lower=0.0))
        return values

    @staticmethod
    def _sigmoid(values):
        return 1.0 / (1.0 + np.exp(-np.clip(values, -35.0, 35.0)))
