"""Bottom-up company-week benchmark with residual-calibrated quantiles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel


class CompanyWeekBottomUpModel(BaseModel):
    """Use the aggregated Stage-1 expected demand as the company benchmark.

    Point predictions are deliberately not learned or rescaled.  Predictive
    quantiles are calibrated from historical company-level OOF residuals with
    shrinkage toward the global residual distribution.
    """

    def __init__(self, config=None):
        super().__init__(config)
        self.prediction_column = self.config.get(
            "prediction_column", "bottom_up_point"
        )
        self.company_column = self.config.get("company_column", "company_name")
        self.direct_quantile_columns = {
            float(quantile): column
            for quantile, column in self.config.get(
                "direct_quantile_columns", {}
            ).items()
        }
        self.prior_strength = float(self.config.get("prior_strength", 26.0))
        self.global_residual_quantiles_: dict[float, float] = {}
        self.company_residual_quantiles_: dict[str, dict[float, float]] = {}
        self.company_rows_: dict[str, int] = {}

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        self._validate_frame(X_train)
        actual = np.asarray(y_train, dtype=float).reshape(-1)
        base = pd.to_numeric(
            X_train[self.prediction_column], errors="coerce"
        ).to_numpy(float)
        if len(actual) != len(base) or not np.isfinite(base).all():
            raise ValueError("Bottom-up calibration inputs are invalid")
        residual = actual - base
        self.global_residual_quantiles_ = {
            quantile: float(np.quantile(residual, quantile))
            for quantile in self._quantiles
        }
        companies = X_train[self.company_column].astype("string").fillna("__MISSING__")
        self.company_residual_quantiles_ = {}
        self.company_rows_ = {}
        for company in companies.unique():
            values = residual[companies.to_numpy() == company]
            self.company_rows_[str(company)] = len(values)
            self.company_residual_quantiles_[str(company)] = {
                quantile: float(np.quantile(values, quantile))
                for quantile in self._quantiles
            }
        self.model = {"strategy": "bottom_up_with_residual_quantiles"}
        return self

    def predict(self, X):
        self._validate_frame(X)
        values = pd.to_numeric(X[self.prediction_column], errors="coerce").to_numpy(
            float
        )
        if not np.isfinite(values).all():
            raise ValueError("Bottom-up point predictions contain invalid values")
        return np.clip(values, 0, None)

    def predict_quantiles(self, X, quantiles=None, samples=None):
        requested = self._quantiles if quantiles is None else tuple(map(float, quantiles))
        missing = sorted(set(requested) - set(self._quantiles))
        if missing:
            raise ValueError(f"Residual quantiles were not fitted for {missing}")
        direct_quantile_columns = self._direct_quantile_columns
        if direct_quantile_columns:
            unavailable = sorted(set(requested) - set(direct_quantile_columns))
            if unavailable:
                raise ValueError(f"Direct quantile columns are unavailable for {unavailable}")
            raw = np.column_stack(
                [
                    pd.to_numeric(
                        X[direct_quantile_columns[quantile]], errors="coerce"
                    ).to_numpy(float)
                    for quantile in requested
                ]
            )
            if not np.isfinite(raw).all():
                raise ValueError("Direct company quantiles contain invalid values")
            ordered = np.sort(np.clip(raw, 0.0, None), axis=1)
            return {
                quantile: ordered[:, index]
                for index, quantile in enumerate(requested)
            }
        if not self.global_residual_quantiles_:
            raise RuntimeError("CompanyWeekBottomUpModel must be fitted first")
        base = self.predict(X)
        companies = X[self.company_column].astype("string").fillna("__MISSING__")
        output = {quantile: np.empty(len(X), dtype=float) for quantile in requested}
        for index, company in enumerate(companies):
            key = str(company)
            rows = self.company_rows_.get(key, 0)
            weight = rows / (rows + self.prior_strength) if rows else 0.0
            company_values = self.company_residual_quantiles_.get(key, {})
            for quantile in requested:
                residual = (
                    weight * company_values.get(
                        quantile, self.global_residual_quantiles_[quantile]
                    )
                    + (1.0 - weight) * self.global_residual_quantiles_[quantile]
                )
                output[quantile][index] = max(0.0, base[index] + residual)
        return output

    def predict_interval(self, X):
        quantiles = self.predict_quantiles(X)
        return quantiles[0.10], quantiles[0.90]

    def get_feature_importance(self):
        return pd.DataFrame(
            {"feature": [self.prediction_column], "importance": [1.0]}
        )

    def get_diagnostic_tables(self):
        rows = []
        for company, quantiles in self.company_residual_quantiles_.items():
            rows.append(
                {
                    "company_name": company,
                    "n_weeks": self.company_rows_[company],
                    **{
                        f"residual_p{int(100 * quantile):02d}": value
                        for quantile, value in quantiles.items()
                    },
                }
            )
        return {"residual_calibration": pd.DataFrame(rows)}

    @property
    def _quantiles(self) -> tuple[float, ...]:
        values = tuple(
            sorted(
                float(value)
                for value in self.config.get(
                    "prediction_quantiles", (0.10, 0.50, 0.90)
                )
            )
        )
        if values != (0.10, 0.50, 0.90):
            raise ValueError("Company baseline currently requires P10/P50/P90")
        return values

    def _validate_frame(self, X):
        required = {
            self.prediction_column,
            self.company_column,
            *self._direct_quantile_columns.values(),
        }
        missing = sorted(required - set(X.columns))
        if missing:
            raise ValueError(f"Company bottom-up model is missing columns: {missing}")

    @property
    def _direct_quantile_columns(self) -> dict[float, str]:
        # Backward compatibility for artifacts saved before direct online
        # quantile columns were added to the baseline adapter.
        configured = getattr(self, "direct_quantile_columns", None)
        if configured is not None:
            return configured
        return {
            float(quantile): str(column)
            for quantile, column in self.config.get(
                "direct_quantile_columns", {}
            ).items()
        }
