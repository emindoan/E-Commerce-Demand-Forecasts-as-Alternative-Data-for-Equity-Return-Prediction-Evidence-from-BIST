"""Baseline-anchored neural correction models for company-week demand."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel


class CompanyWeekNeuralCorrectionModel(BaseModel):
    """Learn a bounded log-ratio correction around the bottom-up forecast.

    The Stage-2 training set is deliberately small because only genuine Stage-1
    out-of-fold forecasts may be used.  Predicting the full company quantity with
    a neural model would therefore be unnecessarily unstable.  This adapter asks
    TabNet or FT-Transformer to predict only

        log((actual + offset) / (bottom_up + offset))

    and shrinks that correction back toward the leakage-safe bottom-up anchor.
    """

    def __init__(self, config=None):
        super().__init__(config)
        backbone = deepcopy(self.config.get("backbone", {}))
        if "model" not in backbone:
            raise ValueError("Company neural correction requires backbone.model")
        self.backbone_name = str(backbone.pop("model"))
        if self.backbone_name not in {"tabnet", "fttransformer"}:
            raise ValueError("Company neural backbone must be tabnet or fttransformer")
        backbone["task"] = "regression"
        self.backbone_config = backbone
        self.anchor_column = self.config.get("anchor_column", "bottom_up_point")
        self.company_column = self.config.get("company_column", "company_name")
        self.offset = float(self.config.get("correction_offset", 1.0))
        model_params = self.config.get("params", {})
        self.correction_strength = float(
            model_params.get(
                "correction_strength", self.config.get("correction_strength", 0.25)
            )
        )
        self.log_ratio_clip = float(self.config.get("log_ratio_clip", 1.25))
        if self.offset <= 0:
            raise ValueError("correction_offset must be positive")
        if not 0.0 <= self.correction_strength <= 1.0:
            raise ValueError("correction_strength must be between 0 and 1")
        if self.log_ratio_clip <= 0:
            raise ValueError("log_ratio_clip must be positive")
        self.backbone_: BaseModel | None = None
        self.residual_calibration_ = deepcopy(
            self.config.get("residual_calibration")
        )

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        self._validate_features(X_train)
        target = self._validate_target(y_train, len(X_train))
        correction_target = self._correction_target(X_train, target)

        from src.models.model_registry import create_model

        self.backbone_ = create_model(self.backbone_name, self.backbone_config)
        valid_target = None
        if X_valid is not None and y_valid is not None:
            self._validate_features(X_valid)
            valid_actual = self._validate_target(y_valid, len(X_valid))
            valid_target = self._correction_target(X_valid, valid_actual)
        self.backbone_.fit(X_train, correction_target, X_valid, valid_target)
        self.model = self.backbone_.model

        if X_valid is not None and y_valid is not None:
            valid_prediction = self.predict(X_valid)
            self.residual_calibration_ = self._fit_residual_calibration(
                X_valid, valid_actual - valid_prediction
            )
        return self

    def predict(self, X):
        if self.backbone_ is None:
            raise RuntimeError("Company neural correction must be fitted first")
        self._validate_features(X)
        raw_correction = np.asarray(self.backbone_.predict(X), dtype=float).reshape(-1)
        correction = np.clip(raw_correction, -self.log_ratio_clip, self.log_ratio_clip)
        anchor = self._anchor(X)
        corrected = (anchor + self.offset) * np.exp(correction) - self.offset
        prediction = anchor + self.correction_strength * (corrected - anchor)
        return np.clip(
            prediction, 0.0, float(self.config.get("max_prediction", 100_000.0))
        )

    def predict_quantiles(self, X, quantiles=None, samples=None):
        if self.config.get("point_only_tuning", False):
            return None
        if not self.residual_calibration_:
            return None
        requested = tuple(
            sorted(
                float(value)
                for value in (
                    quantiles
                    if quantiles is not None
                    else self.config.get("prediction_quantiles", (0.10, 0.50, 0.90))
                )
            )
        )
        supported = {0.10, 0.50, 0.90}
        if set(requested) - supported:
            raise ValueError("Company correction calibration supports P10/P50/P90")
        point = self.predict(X)
        result = {
            quantile: np.clip(
                point + self._calibration_offset(X, quantile), 0.0, None
            )
            for quantile in requested
        }
        ordered = np.sort(np.column_stack([result[q] for q in requested]), axis=1)
        return {quantile: ordered[:, index] for index, quantile in enumerate(requested)}

    def get_feature_importance(self):
        if self.backbone_ is None:
            return None
        table = self.backbone_.get_feature_importance()
        if table is None:
            return None
        result = table.copy()
        result.insert(0, "stage", f"{self.backbone_name}_log_ratio_correction")
        return result

    def get_diagnostic_tables(self):
        tables = {}
        if self.backbone_ is not None:
            tables.update(
                {
                    f"backbone_{name}": table
                    for name, table in self.backbone_.get_diagnostic_tables().items()
                }
            )
        if self.residual_calibration_:
            rows = []
            for company, offsets in self.residual_calibration_["company"].items():
                rows.append(
                    {
                        "company_name": company,
                        **{f"residual_p{int(float(q) * 100):02d}": value for q, value in offsets.items()},
                    }
                )
            tables["residual_calibration"] = pd.DataFrame(rows)
        return tables

    def get_refit_config(self):
        config = deepcopy(self.config)
        if self.backbone_ is not None:
            child = self.backbone_.get_refit_config()
            child["model"] = self.backbone_name
            config["backbone"] = child
        if self.residual_calibration_:
            config["residual_calibration"] = deepcopy(self.residual_calibration_)
        return config

    def save(self, path: str | Path) -> Path:
        if self.backbone_ is not None:
            move_to_cpu = getattr(self.backbone_, "move_to_cpu", None)
            if move_to_cpu is not None:
                move_to_cpu()
        return super().save(path)

    def _correction_target(self, X, target):
        anchor = self._anchor(X)
        ratio = (target + self.offset) / (anchor + self.offset)
        return np.clip(np.log(ratio), -self.log_ratio_clip, self.log_ratio_clip)

    def _anchor(self, X):
        anchor = pd.to_numeric(X[self.anchor_column], errors="coerce").to_numpy(float)
        if not np.isfinite(anchor).all() or (anchor < 0).any():
            raise ValueError("Company bottom-up anchor must be finite and non-negative")
        return anchor

    def _validate_features(self, X):
        required = {self.anchor_column, self.company_column}
        missing = sorted(required - set(X.columns))
        if missing:
            raise ValueError(f"Company neural correction is missing features: {missing}")

    @staticmethod
    def _validate_target(y, expected_rows):
        target = np.asarray(y, dtype=float).reshape(-1)
        if len(target) != expected_rows:
            raise ValueError("Company features and target have different row counts")
        if not np.isfinite(target).all() or (target < 0).any():
            raise ValueError("Company target must be finite and non-negative")
        return target

    def _fit_residual_calibration(self, X, residual):
        quantiles = (0.10, 0.50, 0.90)
        residual = np.asarray(residual, dtype=float)
        global_offsets = {
            str(q): float(np.quantile(residual, q)) for q in quantiles
        }
        prior = float(self.config.get("calibration_prior_strength", 26.0))
        companies = X[self.company_column].astype("string").fillna("__MISSING__")
        company_offsets = {}
        for company in sorted(companies.unique()):
            values = residual[companies.to_numpy() == company]
            weight = len(values) / (len(values) + prior)
            company_offsets[str(company)] = {
                str(q): float(
                    weight * np.quantile(values, q)
                    + (1.0 - weight) * global_offsets[str(q)]
                )
                for q in quantiles
            }
        return {"global": global_offsets, "company": company_offsets}

    def _calibration_offset(self, X, quantile):
        key = str(float(quantile))
        global_value = float(self.residual_calibration_["global"][key])
        companies = X[self.company_column].astype("string").fillna("__MISSING__")
        return np.asarray(
            [
                self.residual_calibration_["company"]
                .get(str(company), {})
                .get(key, global_value)
                for company in companies
            ],
            dtype=float,
        )
