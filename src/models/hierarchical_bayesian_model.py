"""Cross-classified hierarchical Bayesian hurdle model.

The occurrence and positive-quantity stages share the same global, company,
buy-category and SKU structure. PyMC is imported lazily so other models do not
require the Bayesian dependency stack.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from src.evaluation.calibration import select_event_threshold
from src.models.base_model import BaseModel


class HierarchicalBayesianModel(BaseModel):
    """Mini-batch ADVI hurdle model with crossed hierarchy effects."""

    def __init__(self, config=None):
        super().__init__(config)
        self.company_column = self.config.get("company_column", "company_name")
        self.buycat_column = self.config.get("buycat_column", "buycat_name")
        self.sku_column = self.config.get("sku_column", "sku")
        self.date_column = self.config.get("date_column", "week_start_date")
        self.fixed_effects = list(self.config.get("fixed_effects", []))
        self.threshold = float(self.config.get("threshold", 0.5))
        self.prediction_mode = self.config.get("prediction_mode", "expected_value")
        if self.prediction_mode not in {"hard_threshold", "expected_value"}:
            raise ValueError(
                "prediction_mode must be 'hard_threshold' or 'expected_value'"
            )

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        self._validate_columns(X_train)
        target = np.asarray(y_train, dtype=float).reshape(-1)
        if len(X_train) != len(target):
            raise ValueError("X_train and y_train must have the same number of rows")
        if not np.isfinite(target).all() or (target < 0).any():
            raise ValueError("Bayesian hurdle target must be finite and non-negative")

        design = self._fit_design(X_train)
        self._fit_group_maps(X_train)
        group_indices = self._group_indices(X_train)
        occurrence_target = (target > 0).astype("int8")
        self.occurrence_summary_ = self._fit_stage(
            design,
            group_indices,
            occurrence_target,
            family="bernoulli",
            seed_offset=0,
        )

        positive_mask = target > 0
        if not positive_mask.any():
            raise ValueError(
                "Positive-demand stage requires at least one positive target"
            )
        self.positive_summary_ = self._fit_stage(
            design[positive_mask],
            tuple(indices[positive_mask] for indices in group_indices),
            target[positive_mask],
            family=self.config.get("positive_likelihood", "lognormal"),
            seed_offset=1,
        )

        if (
            self.config.get("optimize_threshold", True)
            and X_valid is not None
            and y_valid is not None
        ):
            valid_event = (np.asarray(y_valid, dtype=float) > 0).astype(int)
            if np.unique(valid_event).size == 2:
                step = float(self.config.get("threshold_step", 0.01))
                thresholds = np.arange(
                    float(self.config.get("threshold_min", 0.05)),
                    float(self.config.get("threshold_max", 0.95)) + step / 2,
                    step,
                )
                self.threshold, self.threshold_optimization_ = select_event_threshold(
                    y_valid,
                    self.predict_positive_probability(X_valid),
                    metric=self.config.get("threshold_metric", "f1"),
                    thresholds=thresholds,
                )

        self.model = {
            "occurrence": self.occurrence_summary_,
            "positive_quantity": self.positive_summary_,
        }
        return self

    def predict(self, X):
        probability = self.predict_positive_probability(X)
        conditional_quantity = self._conditional_quantity(X)
        if self.prediction_mode == "expected_value":
            return probability * conditional_quantity
        return np.where(probability >= self.threshold, conditional_quantity, 0.0)

    def predict_positive_probability(self, X):
        eta = self._linear_predictor(X, self.occurrence_summary_)
        return 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))

    def predict_interval(self, X):
        """Approximate posterior predictive interval from mean-field ADVI draws."""

        draws = int(self.config.get("predictive_draws", 100))
        batch_size = int(self.config.get("prediction_batch_size", 4096))
        lower_quantile = float(self.config.get("interval_lower_quantile", 0.05))
        upper_quantile = float(self.config.get("interval_upper_quantile", 0.95))
        rng = np.random.default_rng(int(self.config.get("random_seed", 42)) + 10_000)
        design = self._design(X)
        group_indices = self._group_indices(X)
        lower = np.empty(len(X), dtype=float)
        upper = np.empty(len(X), dtype=float)

        for start in range(0, len(X), batch_size):
            stop = min(start + batch_size, len(X))
            indices = slice(start, stop)
            batch_groups = tuple(group[indices] for group in group_indices)
            occurrence_eta = self._sample_linear_predictor(
                design[indices], batch_groups, self.occurrence_summary_, draws, rng
            )
            positive_eta = self._sample_linear_predictor(
                design[indices], batch_groups, self.positive_summary_, draws, rng
            )
            probability = 1.0 / (1.0 + np.exp(-np.clip(occurrence_eta, -35, 35)))
            occurrence = rng.random(probability.shape) < probability
            likelihood = self.config.get("positive_likelihood", "lognormal")
            mean = np.exp(np.clip(positive_eta, -20, 20))
            if likelihood == "lognormal":
                sigma = float(self.positive_summary_["likelihood_sigma_mean"])
                quantity = rng.lognormal(
                    mean=np.clip(positive_eta, -20, 20), sigma=sigma
                )
            elif likelihood in {
                "negative_binomial",
                "zero_truncated_negative_binomial",
            }:
                alpha = float(self.positive_summary_["likelihood_alpha_mean"])
                probability = alpha / (alpha + mean)
                if likelihood == "zero_truncated_negative_binomial":
                    from scipy.stats import nbinom

                    probability_zero = probability**alpha
                    conditional_quantile = probability_zero + (
                        1.0 - probability_zero
                    ) * rng.random(probability.shape)
                    quantity = nbinom.ppf(
                        conditional_quantile, alpha, probability
                    )
                else:
                    quantity = rng.negative_binomial(alpha, probability)
            elif likelihood == "gamma":
                alpha = float(self.positive_summary_["likelihood_alpha_mean"])
                quantity = rng.gamma(alpha, mean / alpha)
            else:
                raise ValueError(f"Unsupported positive likelihood: {likelihood}")
            samples = np.where(occurrence, quantity, 0.0)
            samples = np.clip(
                samples, 0, float(self.config.get("max_prediction", 10_000.0))
            )
            lower[indices] = np.quantile(samples, lower_quantile, axis=1)
            upper[indices] = np.quantile(samples, upper_quantile, axis=1)
        return lower, upper

    def _conditional_quantity(self, X):
        eta = self._linear_predictor(X, self.positive_summary_)
        likelihood = self.config.get("positive_likelihood", "lognormal")
        if likelihood == "lognormal":
            sigma = float(self.positive_summary_["likelihood_sigma_mean"])
            prediction = np.exp(np.clip(eta + 0.5 * sigma**2, -20, 20))
        elif likelihood in {
            "negative_binomial",
            "zero_truncated_negative_binomial",
            "gamma",
        }:
            prediction = np.exp(np.clip(eta, -20, 20))
            if likelihood == "zero_truncated_negative_binomial":
                alpha = float(self.positive_summary_["likelihood_alpha_mean"])
                probability_zero = (alpha / (alpha + prediction)) ** alpha
                prediction = prediction / np.maximum(1.0 - probability_zero, 1e-8)
        else:
            raise ValueError(f"Unsupported positive likelihood: {likelihood}")
        return np.clip(
            prediction,
            0,
            float(self.config.get("max_prediction", 10_000.0)),
        )

    def _fit_stage(
        self,
        design,
        group_indices,
        target,
        family,
        seed_offset,
    ):
        try:
            import pymc as pm
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "Hierarchical Bayesian model requires PyMC. Install `pymc` and "
                "`arviz` before running this adapter."
            ) from exc

        supported_families = {
            "bernoulli",
            "lognormal",
            "negative_binomial",
            "zero_truncated_negative_binomial",
            "gamma",
        }
        if family not in supported_families:
            raise ValueError(f"Unsupported Bayesian stage family: {family}")

        company_idx, buycat_idx, sku_idx = group_indices
        minibatch_target = np.asarray(
            target,
            dtype=(
                "int32"
                if family
                in {
                    "bernoulli",
                    "negative_binomial",
                    "zero_truncated_negative_binomial",
                }
                else "float64"
            ),
        )
        batch_size = min(int(self.config.get("batch_size", 4096)), len(target))
        seed = int(self.config.get("random_seed", 42)) + seed_offset
        coords = {
            "feature": self.design_columns_,
            "company": np.arange(len(self.company_map_)),
            "buycat": np.arange(len(self.buycat_map_)),
            "sku": np.arange(len(self.sku_map_)),
        }

        with pm.Model(coords=coords):
            x_mb, company_mb, buycat_mb, sku_mb, target_mb = pm.Minibatch(
                design.astype("float32"),
                company_idx.astype("int32"),
                buycat_idx.astype("int32"),
                sku_idx.astype("int32"),
                minibatch_target,
                batch_size=batch_size,
            )
            alpha = pm.Normal("alpha", 0.0, 1.5)
            beta = pm.Normal(
                "beta",
                0.0,
                float(self.config.get("fixed_effect_prior_scale", 0.5)),
                dims="feature",
            )
            company_scale = pm.HalfNormal("company_scale", 1.0)
            buycat_scale = pm.HalfNormal("buycat_scale", 1.0)
            sku_scale = pm.HalfNormal("sku_scale", 1.0)
            company_z = pm.Normal("company_z", 0.0, 1.0, dims="company")
            buycat_z = pm.Normal("buycat_z", 0.0, 1.0, dims="buycat")
            sku_z = pm.Normal("sku_z", 0.0, 1.0, dims="sku")
            eta = (
                alpha
                + pm.math.dot(x_mb, beta)
                + company_scale * company_z[company_mb]
                + buycat_scale * buycat_z[buycat_mb]
                + sku_scale * sku_z[sku_mb]
            )

            if family == "bernoulli":
                pm.Bernoulli(
                    "observed",
                    logit_p=eta,
                    observed=target_mb,
                    total_size=len(target),
                )
            elif family == "lognormal":
                likelihood_sigma = pm.HalfNormal("likelihood_sigma", 1.0)
                pm.LogNormal(
                    "observed",
                    mu=eta,
                    sigma=likelihood_sigma,
                    observed=target_mb,
                    total_size=len(target),
                )
            elif family in {
                "negative_binomial",
                "zero_truncated_negative_binomial",
            }:
                likelihood_alpha = pm.HalfNormal(
                    "likelihood_alpha",
                    float(self.config.get("negative_binomial_alpha_scale", 2.0)),
                )
                mean = pm.math.exp(pm.math.clip(eta, -12.0, 12.0))
                distribution = pm.NegativeBinomial.dist(
                    mu=mean, alpha=likelihood_alpha
                )
                if family == "zero_truncated_negative_binomial":
                    pm.Truncated(
                        "observed",
                        distribution,
                        lower=1,
                        observed=target_mb,
                        total_size=len(target),
                    )
                else:
                    pm.NegativeBinomial(
                        "observed",
                        mu=mean,
                        alpha=likelihood_alpha,
                        observed=target_mb,
                        total_size=len(target),
                    )
            else:
                likelihood_alpha = pm.HalfNormal(
                    "likelihood_alpha",
                    float(self.config.get("gamma_shape_scale", 2.0)),
                )
                mean = pm.math.exp(pm.math.clip(eta, -12.0, 12.0))
                pm.Gamma(
                    "observed",
                    alpha=likelihood_alpha,
                    beta=likelihood_alpha / mean,
                    observed=target_mb,
                    total_size=len(target),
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
                draws=int(self.config.get("posterior_draws", 100)),
                random_seed=seed,
                return_inferencedata=True,
            ).posterior

        summary = {
            "family": family,
            "alpha_mean": float(posterior["alpha"].mean().values),
            "alpha_sd": float(posterior["alpha"].std().values),
            "beta_mean": self._posterior_mean(posterior, "beta"),
            "beta_sd": self._posterior_sd(posterior, "beta"),
            "company_effect_mean": self._effect_mean(
                posterior, "company_z", "company_scale"
            ),
            "company_effect_sd": self._effect_sd(
                posterior, "company_z", "company_scale"
            ),
            "buycat_effect_mean": self._effect_mean(
                posterior, "buycat_z", "buycat_scale"
            ),
            "buycat_effect_sd": self._effect_sd(posterior, "buycat_z", "buycat_scale"),
            "sku_effect_mean": self._effect_mean(posterior, "sku_z", "sku_scale"),
            "sku_effect_sd": self._effect_sd(posterior, "sku_z", "sku_scale"),
            "company_scale_mean": float(posterior["company_scale"].mean().values),
            "buycat_scale_mean": float(posterior["buycat_scale"].mean().values),
            "sku_scale_mean": float(posterior["sku_scale"].mean().values),
        }
        for group_name, indices in zip(
            ("company", "buycat", "sku"), group_indices, strict=True
        ):
            observed = np.unique(indices)
            unobserved = np.ones(len(summary[f"{group_name}_effect_mean"]), dtype=bool)
            unobserved[observed] = False
            summary[f"{group_name}_effect_mean"][unobserved] = 0.0
            summary[f"{group_name}_effect_sd"][unobserved] = summary[
                f"{group_name}_scale_mean"
            ]
        if family == "lognormal":
            summary["likelihood_sigma_mean"] = float(
                posterior["likelihood_sigma"].mean().values
            )
        elif family in {
            "negative_binomial",
            "zero_truncated_negative_binomial",
            "gamma",
        }:
            summary["likelihood_alpha_mean"] = float(
                posterior["likelihood_alpha"].mean().values
            )
        return summary

    def _fit_design(self, X):
        raw, columns = self._raw_design(X)
        self.design_columns_ = columns
        self.design_fill_values_ = np.nanmedian(raw, axis=0)
        self.design_fill_values_ = np.where(
            np.isfinite(self.design_fill_values_), self.design_fill_values_, 0.0
        )
        filled = np.where(np.isfinite(raw), raw, self.design_fill_values_)
        self.design_means_ = filled.mean(axis=0)
        self.design_scales_ = filled.std(axis=0)
        self.design_scales_ = np.where(
            self.design_scales_ > 1e-8, self.design_scales_, 1.0
        )
        return ((filled - self.design_means_) / self.design_scales_).astype("float32")

    def _design(self, X):
        raw, columns = self._raw_design(X)
        if columns != self.design_columns_:
            raise ValueError("Bayesian design columns differ from fitted columns")
        filled = np.where(np.isfinite(raw), raw, self.design_fill_values_)
        return ((filled - self.design_means_) / self.design_scales_).astype("float32")

    def _raw_design(self, X):
        values = []
        for column in self.fixed_effects:
            values.append(pd.to_numeric(X[column], errors="coerce").to_numpy(float))
        dates = pd.to_datetime(X[self.date_column], errors="raise")
        if not hasattr(self, "date_origin_"):
            self.date_origin_ = dates.min()
        elapsed_weeks = (dates - self.date_origin_).dt.days.to_numpy(float) / 7.0
        angle = 2.0 * np.pi * elapsed_weeks / 52.1775
        values.extend([elapsed_weeks, np.sin(angle), np.cos(angle)])
        columns = [*self.fixed_effects, "time_trend", "annual_sin", "annual_cos"]
        return np.column_stack(values).astype(float), columns

    def _fit_group_maps(self, X):
        self.company_map_ = self._mapping(X[self.company_column])
        self.buycat_map_ = self._mapping(X[self.buycat_column])
        self.sku_map_ = self._mapping(X[self.sku_column])

    def _group_indices(self, X):
        return (
            self._mapped_indices(X[self.company_column], self.company_map_),
            self._mapped_indices(X[self.buycat_column], self.buycat_map_),
            self._mapped_indices(X[self.sku_column], self.sku_map_),
        )

    def _linear_predictor(self, X, summary):
        self._validate_columns(X)
        design = self._design(X)
        company_idx, buycat_idx, sku_idx = self._group_indices(X)
        eta = np.full(len(X), summary["alpha_mean"], dtype=float)
        eta += design @ summary["beta_mean"]
        eta += self._known_effect(company_idx, summary["company_effect_mean"])
        eta += self._known_effect(buycat_idx, summary["buycat_effect_mean"])
        eta += self._known_effect(sku_idx, summary["sku_effect_mean"])
        return eta

    def _sample_linear_predictor(self, design, group_indices, summary, draws, rng):
        alpha = rng.normal(summary["alpha_mean"], summary["alpha_sd"], size=draws)
        beta = rng.normal(
            summary["beta_mean"][:, None],
            summary["beta_sd"][:, None],
            size=(len(self.design_columns_), draws),
        )
        eta = design @ beta + alpha[None, :]
        for group_name, indices in zip(
            ("company", "buycat", "sku"), group_indices, strict=True
        ):
            eta += self._sample_group_effects(
                indices,
                summary[f"{group_name}_effect_mean"],
                summary[f"{group_name}_effect_sd"],
                summary[f"{group_name}_scale_mean"],
                draws,
                rng,
            )
        return eta

    @staticmethod
    def _sample_group_effects(indices, means, sds, unseen_scale, draws, rng):
        result = np.empty((len(indices), draws), dtype=float)
        known = indices >= 0
        if known.any():
            unique, inverse = np.unique(indices[known], return_inverse=True)
            group_draws = rng.normal(
                means[unique, None], sds[unique, None], size=(len(unique), draws)
            )
            result[known] = group_draws[inverse]
        if (~known).any():
            result[~known] = rng.normal(0.0, unseen_scale, size=((~known).sum(), draws))
        return result

    def _validate_columns(self, X):
        required = {
            self.company_column,
            self.buycat_column,
            self.sku_column,
            self.date_column,
            *self.fixed_effects,
        }
        missing = sorted(required - set(X.columns))
        if missing:
            raise ValueError(f"Bayesian model is missing required columns: {missing}")

    @staticmethod
    def _mapping(series):
        values = series.astype("string").fillna("__MISSING__")
        return {value: index for index, value in enumerate(sorted(values.unique()))}

    @staticmethod
    def _mapped_indices(series, mapping):
        return (
            series.astype("string")
            .fillna("__MISSING__")
            .map(mapping)
            .fillna(-1)
            .to_numpy("int32")
        )

    @staticmethod
    def _known_effect(indices, effects):
        result = np.zeros(len(indices), dtype=float)
        known = indices >= 0
        result[known] = effects[indices[known]]
        return result

    @staticmethod
    def _posterior_mean(posterior, variable):
        return np.asarray(
            posterior[variable].mean(dim=("chain", "draw")).values, dtype=float
        )

    @staticmethod
    def _posterior_sd(posterior, variable):
        return np.asarray(
            posterior[variable].std(dim=("chain", "draw")).values, dtype=float
        )

    @classmethod
    def _effect_mean(cls, posterior, z_name, scale_name):
        draws = posterior[z_name] * posterior[scale_name]
        return np.asarray(draws.mean(dim=("chain", "draw")).values, dtype=float)

    @classmethod
    def _effect_sd(cls, posterior, z_name, scale_name):
        draws = posterior[z_name] * posterior[scale_name]
        return np.asarray(draws.std(dim=("chain", "draw")).values, dtype=float)

    @property
    def event_threshold(self):
        return self.threshold

    def get_refit_config(self):
        config = deepcopy(self.config)
        config["threshold"] = float(self.threshold)
        config["optimize_threshold"] = False
        return config

    def get_diagnostic_tables(self):
        if hasattr(self, "threshold_optimization_"):
            return {"threshold_optimization": self.threshold_optimization_}
        return {}

    def get_feature_importance(self):
        if not hasattr(self, "occurrence_summary_"):
            return None
        tables = []
        for stage, summary in (
            ("occurrence", self.occurrence_summary_),
            ("positive_quantity", self.positive_summary_),
        ):
            table = pd.DataFrame(
                {
                    "stage": stage,
                    "feature": self.design_columns_,
                    "coefficient": summary["beta_mean"],
                    "posterior_sd": summary["beta_sd"],
                    "importance": np.abs(summary["beta_mean"]),
                }
            )
            tables.append(table)
        return pd.concat(tables, ignore_index=True).sort_values(
            "importance", ascending=False, ignore_index=True
        )
