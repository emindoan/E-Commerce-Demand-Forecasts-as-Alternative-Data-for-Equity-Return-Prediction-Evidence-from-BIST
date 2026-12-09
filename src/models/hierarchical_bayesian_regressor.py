"""Positive-demand-only hierarchical Bayesian regression adapter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.hierarchical_bayesian_model import HierarchicalBayesianModel


class HierarchicalBayesianRegressor(HierarchicalBayesianModel):
    """Lognormal quantity model with global/company/buy-category/SKU effects."""

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        self._validate_columns(X_train)
        target = np.asarray(y_train, dtype=float).reshape(-1)
        if len(X_train) != len(target):
            raise ValueError("X_train and y_train must have the same number of rows")
        if not np.isfinite(target).all() or (target <= 0).any():
            raise ValueError(
                "HierarchicalBayesianRegressor requires finite, strictly positive "
                "targets from a hurdle quantity stage"
            )
        design = self._fit_design(X_train)
        self._fit_group_maps(X_train)
        self.positive_summary_ = self._fit_stage(
            design,
            self._group_indices(X_train),
            target,
            family=self.config.get("positive_likelihood", "lognormal"),
            seed_offset=1,
        )
        self.model = {"positive_quantity": self.positive_summary_}
        return self

    def predict(self, X):
        return self._conditional_quantity(X)

    def predict_positive_probability(self, X):
        return None

    def predict_interval(self, X):
        return None

    @property
    def event_threshold(self):
        return None

    def get_refit_config(self):
        return dict(self.config)

    def get_diagnostic_tables(self):
        return {}

    def get_feature_importance(self):
        if not hasattr(self, "positive_summary_"):
            return None
        summary = self.positive_summary_
        return pd.DataFrame(
            {
                "feature": self.design_columns_,
                "coefficient": summary["beta_mean"],
                "posterior_sd": summary["beta_sd"],
                "importance": np.abs(summary["beta_mean"]),
            }
        ).sort_values("importance", ascending=False, ignore_index=True)
