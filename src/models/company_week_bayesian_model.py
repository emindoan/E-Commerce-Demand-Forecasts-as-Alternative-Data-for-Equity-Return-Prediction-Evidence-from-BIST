"""Robust hierarchical Bayesian correction for company-week demand."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel


class CompanyWeekBayesianModel(BaseModel):
    """Partial-pooling model for the log error of the bottom-up forecast.

    At company-week grain there is no SKU or buy-category row left.  The valid
    hierarchy is therefore global -> company.  A robust Student-t likelihood
    limits the influence of promotion spikes and regime breaks while retaining
    posterior scenarios for P10/P50/P90.
    """

    def __init__(self, config=None):
        super().__init__(config)
        self.company_column = self.config.get("company_column", "company_name")
        self.anchor_column = self.config.get("anchor_column", "bottom_up_point")
        self.fixed_effects = list(self.config.get("fixed_effects", []))
        self.log1p_columns = set(self.config.get("log1p_columns", []))
        self.offset = float(self.config.get("correction_offset", 1.0))
        self.correction_strength = float(
            self.config.get("correction_strength", 0.35)
        )
        self.log_ratio_clip = float(self.config.get("log_ratio_clip", 1.25))
        if not self.fixed_effects:
            raise ValueError("Company BHM requires at least one fixed effect")
        if not self.log1p_columns <= set(self.fixed_effects):
            raise ValueError("BHM log1p_columns must be included in fixed_effects")
        if self.offset <= 0 or self.log_ratio_clip <= 0:
            raise ValueError("BHM correction offset and clip must be positive")
        if not 0.0 <= self.correction_strength <= 1.0:
            raise ValueError("BHM correction_strength must be between 0 and 1")
        self.residual_calibration_ = deepcopy(
            self.config.get("residual_calibration")
        )

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        self._validate_features(X_train)
        target = self._validate_target(y_train, len(X_train))
        design = self._fit_design(X_train)
        self.company_map_ = self._mapping(X_train[self.company_column])
        company_index = self._company_indices(X_train)
        response = self._correction_target(X_train, target)

        try:
            import pymc as pm
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("Company BHM requires PyMC (`pymc`).") from exc

        coords = {
            "feature": self.fixed_effects,
            "company": np.arange(len(self.company_map_)),
        }
        seed = int(self.config.get("random_seed", 42))
        with pm.Model(coords=coords):
            alpha = pm.Normal(
                "alpha", 0.0, float(self.config.get("intercept_prior_scale", 0.35))
            )
            beta = pm.Normal(
                "beta",
                0.0,
                float(self.config.get("fixed_effect_prior_scale", 0.25)),
                dims="feature",
            )
            company_scale = pm.HalfNormal(
                "company_scale",
                float(self.config.get("company_prior_scale", 0.30)),
            )
            company_z = pm.Normal("company_z", 0.0, 1.0, dims="company")
            observation_scale = pm.HalfNormal(
                "observation_scale",
                float(self.config.get("observation_prior_scale", 0.40)),
            )
            degrees_freedom = pm.Exponential(
                "degrees_freedom_minus_two",
                1.0 / float(self.config.get("degrees_freedom_prior_mean", 10.0)),
            ) + 2.0
            mu = (
                alpha
                + pm.math.dot(design, beta)
                + company_scale * company_z[company_index]
            )
            pm.StudentT(
                "observed",
                nu=degrees_freedom,
                mu=mu,
                sigma=observation_scale,
                observed=response,
            )
            approximation = pm.fit(
                n=int(self.config.get("advi_iterations", 5000)),
                method="advi",
                obj_optimizer=pm.adam(
                    learning_rate=float(self.config.get("learning_rate", 0.01))
                ),
                random_seed=seed,
                progressbar=bool(self.config.get("progressbar", True)),
            )
            posterior = approximation.sample(
                draws=int(self.config.get("posterior_draws", 300)),
                random_seed=seed,
                return_inferencedata=True,
            ).posterior

        self.alpha_draws_ = self._scalar_draws(posterior, "alpha")
        self.beta_draws_ = self._vector_draws(posterior, "beta", "feature")
        company_z_draws = self._vector_draws(posterior, "company_z", "company")
        company_scale_draws = self._scalar_draws(posterior, "company_scale")
        self.company_effect_draws_ = company_z_draws * company_scale_draws[:, None]
        self.observation_scale_draws_ = self._scalar_draws(
            posterior, "observation_scale"
        )
        self.degrees_freedom_draws_ = (
            self._scalar_draws(posterior, "degrees_freedom_minus_two") + 2.0
        )
        self.model = {
            "posterior_draws": len(self.alpha_draws_),
            "companies": len(self.company_map_),
        }
        if (
            self.config.get("optimize_correction_strength", True)
            and X_valid is not None
            and y_valid is not None
        ):
            self._optimize_correction_strength(X_valid, y_valid)
        if X_valid is not None and y_valid is not None:
            valid_actual = self._validate_target(y_valid, len(X_valid))
            self.residual_calibration_ = self._fit_residual_calibration(
                X_valid, valid_actual - self.predict(X_valid)
            )
        return self

    def predict(self, X):
        self._check_fitted()
        design = self._design(X)
        company_index = self._company_indices(X)
        eta = np.full(len(X), self.alpha_draws_.mean(), dtype=float)
        eta += design @ self.beta_draws_.mean(axis=0)
        company_means = self.company_effect_draws_.mean(axis=0)
        known = company_index >= 0
        eta[known] += company_means[company_index[known]]
        return self._quantity_from_log_ratio(X, eta)

    def predict_samples(self, X, n_samples=None):
        self._check_fitted()
        design = self._design(X)
        company_index = self._company_indices(X)
        draws = int(n_samples or self.config.get("predictive_draws", 200))
        if draws < 2:
            raise ValueError("Company BHM predictive_draws must be at least two")
        rng = np.random.default_rng(int(self.config.get("random_seed", 42)) + 991)
        selected = rng.integers(0, len(self.alpha_draws_), size=draws)
        eta = (
            self.alpha_draws_[selected][None, :]
            + design @ self.beta_draws_[selected].T
        )
        known = company_index >= 0
        if known.any():
            eta[known] += self.company_effect_draws_[
                selected[:, None], company_index[known][None, :]
            ].T
        residual = rng.standard_t(
            self.degrees_freedom_draws_[selected][None, :],
            size=(len(X), draws),
        ) * self.observation_scale_draws_[selected][None, :]
        return self._quantity_from_log_ratio(X, eta + residual)

    def predict_quantiles(self, X, quantiles=None, samples=None):
        if not self.residual_calibration_:
            return super().predict_quantiles(X, quantiles=quantiles, samples=samples)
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
        if set(requested) - {0.10, 0.50, 0.90}:
            raise ValueError("Company BHM calibration supports P10/P50/P90")
        point = self.predict(X)
        output = {
            quantile: np.clip(
                point + self._calibration_offset(X, quantile), 0.0, None
            )
            for quantile in requested
        }
        ordered = np.sort(np.column_stack([output[q] for q in requested]), axis=1)
        return {quantile: ordered[:, index] for index, quantile in enumerate(requested)}

    def get_feature_importance(self):
        self._check_fitted()
        means = self.beta_draws_.mean(axis=0)
        return pd.DataFrame(
            {
                "feature": self.fixed_effects,
                "coefficient": means,
                "posterior_sd": self.beta_draws_.std(axis=0, ddof=1),
                "importance": np.abs(means),
            }
        ).sort_values("importance", ascending=False, ignore_index=True)

    def get_diagnostic_tables(self):
        if not hasattr(self, "company_effect_draws_"):
            return {}
        reverse_map = {index: company for company, index in self.company_map_.items()}
        effects = self.company_effect_draws_
        tables = {
            "company_effects": pd.DataFrame(
                {
                    "company_name": [reverse_map[index] for index in range(effects.shape[1])],
                    "effect_mean": effects.mean(axis=0),
                    "effect_sd": effects.std(axis=0, ddof=1),
                }
            ),
            "posterior_summary": pd.DataFrame(
                [
                    {
                        "posterior_draws": len(self.alpha_draws_),
                        "observation_scale_mean": self.observation_scale_draws_.mean(),
                        "degrees_freedom_mean": self.degrees_freedom_draws_.mean(),
                    }
                ]
            ),
        }
        if hasattr(self, "correction_strength_optimization_"):
            tables["correction_strength_optimization"] = (
                self.correction_strength_optimization_
            )
        if self.residual_calibration_:
            tables["residual_calibration"] = pd.DataFrame(
                [
                    {
                        "company_name": company,
                        **{
                            f"residual_p{int(float(q) * 100):02d}": value
                            for q, value in offsets.items()
                        },
                    }
                    for company, offsets in self.residual_calibration_[
                        "company"
                    ].items()
                ]
            )
        return tables

    def get_refit_config(self):
        config = deepcopy(self.config)
        config["correction_strength"] = float(self.correction_strength)
        config["optimize_correction_strength"] = False
        if self.residual_calibration_:
            config["residual_calibration"] = deepcopy(self.residual_calibration_)
        return config

    def _fit_design(self, X):
        raw = self._raw_design(X)
        self.fill_values_ = np.nanmedian(raw, axis=0)
        self.fill_values_ = np.where(np.isfinite(self.fill_values_), self.fill_values_, 0.0)
        filled = np.where(np.isfinite(raw), raw, self.fill_values_)
        self.means_ = filled.mean(axis=0)
        self.scales_ = filled.std(axis=0)
        self.scales_ = np.where(self.scales_ > 1e-8, self.scales_, 1.0)
        return ((filled - self.means_) / self.scales_).astype("float32")

    def _design(self, X):
        self._validate_features(X)
        raw = self._raw_design(X)
        filled = np.where(np.isfinite(raw), raw, self.fill_values_)
        return ((filled - self.means_) / self.scales_).astype("float32")

    def _raw_design(self, X):
        columns = []
        for column in self.fixed_effects:
            values = pd.to_numeric(X[column], errors="coerce").to_numpy(float)
            if column in self.log1p_columns:
                values = np.log1p(np.clip(values, 0.0, None))
            columns.append(values)
        return np.column_stack(columns)

    def _correction_target(self, X, target):
        ratio = (target + self.offset) / (self._anchor(X) + self.offset)
        return np.clip(np.log(ratio), -self.log_ratio_clip, self.log_ratio_clip)

    def _quantity_from_log_ratio(self, X, log_ratio):
        anchor = self._anchor(X)
        values = np.clip(log_ratio, -self.log_ratio_clip, self.log_ratio_clip)
        if values.ndim == 2:
            anchor = anchor[:, None]
        corrected = (anchor + self.offset) * np.exp(values) - self.offset
        prediction = anchor + self.correction_strength * (corrected - anchor)
        return np.clip(
            prediction, 0.0, float(self.config.get("max_prediction", 100_000.0))
        )

    def _optimize_correction_strength(self, X_valid, y_valid):
        actual = self._validate_target(y_valid, len(X_valid))
        original = self.correction_strength
        step = float(self.config.get("correction_strength_step", 0.05))
        maximum = float(self.config.get("correction_strength_max", 0.60))
        if step <= 0 or maximum < 0 or maximum > 1:
            raise ValueError("Invalid BHM correction-strength search range")
        rows = []
        for strength in np.arange(0.0, maximum + step / 2.0, step):
            self.correction_strength = float(min(strength, maximum))
            prediction = self.predict(X_valid)
            denominator = max(float(np.abs(actual).sum()), 1e-12)
            rows.append(
                {
                    "correction_strength": self.correction_strength,
                    "wmape": float(np.abs(actual - prediction).sum() / denominator),
                }
            )
        table = pd.DataFrame(rows).sort_values(
            ["wmape", "correction_strength"], ignore_index=True
        )
        self.correction_strength_optimization_ = table
        self.correction_strength = float(table.iloc[0]["correction_strength"])
        if not np.isfinite(self.correction_strength):
            self.correction_strength = original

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

    def _anchor(self, X):
        anchor = pd.to_numeric(X[self.anchor_column], errors="coerce").to_numpy(float)
        if not np.isfinite(anchor).all() or (anchor < 0).any():
            raise ValueError("Company bottom-up anchor must be finite and non-negative")
        return anchor

    def _validate_features(self, X):
        required = {self.company_column, self.anchor_column, *self.fixed_effects}
        missing = sorted(required - set(X.columns))
        if missing:
            raise ValueError(f"Company BHM is missing configured features: {missing}")

    @staticmethod
    def _validate_target(y, expected_rows):
        target = np.asarray(y, dtype=float).reshape(-1)
        if len(target) != expected_rows:
            raise ValueError("Company BHM features and target have different lengths")
        if not np.isfinite(target).all() or (target < 0).any():
            raise ValueError("Company BHM target must be finite and non-negative")
        return target

    def _company_indices(self, X):
        return (
            X[self.company_column]
            .astype("string")
            .fillna("__MISSING__")
            .map(self.company_map_)
            .fillna(-1)
            .to_numpy("int32")
        )

    @staticmethod
    def _mapping(series):
        values = series.astype("string").fillna("__MISSING__")
        return {value: index for index, value in enumerate(sorted(values.unique()))}

    @staticmethod
    def _scalar_draws(posterior, variable):
        return np.asarray(
            posterior[variable].stack(sample=("chain", "draw")).values,
            dtype=float,
        ).reshape(-1)

    @staticmethod
    def _vector_draws(posterior, variable, dimension):
        return np.asarray(
            posterior[variable]
            .stack(sample=("chain", "draw"))
            .transpose("sample", dimension)
            .values,
            dtype=float,
        )

    def _check_fitted(self):
        if not hasattr(self, "alpha_draws_"):
            raise RuntimeError("CompanyWeekBayesianModel must be fitted first")
