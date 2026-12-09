import numpy as np
import pandas as pd

from src.models.hierarchical_bayesian_model import HierarchicalBayesianModel


def test_bayesian_prediction_falls_back_for_unseen_groups():
    model = HierarchicalBayesianModel(
        {
            "fixed_effects": ["lag"],
            "prediction_mode": "expected_value",
            "positive_likelihood": "lognormal",
        }
    )
    train = pd.DataFrame(
        {
            "sku": ["s1", "s2"],
            "company_name": ["c1", "c2"],
            "buycat_name": ["b1", "b2"],
            "week_start_date": pd.to_datetime(["2023-01-02", "2023-01-09"]),
            "lag": [0.0, 2.0],
        }
    )
    model._fit_design(train)
    model._fit_group_maps(train)
    zeros = np.zeros(len(model.design_columns_))
    model.occurrence_summary_ = {
        "alpha_mean": 0.0,
        "beta_mean": zeros,
        "company_effect_mean": np.zeros(2),
        "buycat_effect_mean": np.zeros(2),
        "sku_effect_mean": np.zeros(2),
    }
    model.positive_summary_ = {
        "alpha_mean": 0.0,
        "beta_mean": zeros,
        "company_effect_mean": np.zeros(2),
        "buycat_effect_mean": np.zeros(2),
        "sku_effect_mean": np.zeros(2),
        "likelihood_sigma_mean": 0.0,
    }
    unseen = train.iloc[[0]].copy()
    unseen[["sku", "company_name", "buycat_name"]] = [
        "new_sku",
        "new_company",
        "new_buycat",
    ]

    prediction = model.predict(unseen)

    assert prediction[0] == 0.5
