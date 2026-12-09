from copy import deepcopy

import pytest

from src.analysis.p95_lightgbm_only_pipeline import (
    P95_CONTRACT_KEYS,
    build_lightgbm_only_comparison_config,
    compose_lightgbm_only_model_config,
    validate_lightgbm_only_contract,
)


def _base_p95():
    config = {
        "prediction_mode": "hard_threshold",
        "spike_quantile": 0.95,
        "minimum_spike_quantity": 10,
        "min_group_positive_rows": 100,
        "spike_group_levels": [["company_name", "buycat_name"], ["buycat_name"]],
        "spike_probability_threshold": 0.5,
        "optimize_spike_threshold": True,
        "spike_threshold_metric": "f1",
        "spike_threshold_min": 0.02,
        "spike_threshold_max": 0.8,
        "spike_threshold_step": 0.01,
        "optimize_regime_weights": True,
        "normal_weights": {"lightgbm": 0.9, "other": 0.1},
        "spike_weights": {"lightgbm": 0.75, "other": 0.25},
        "occurrence_classifier": {
            "model": "tabnet",
            "feature_columns": ["x", "company_name"],
            "categorical_columns": ["company_name"],
            "params": {"n_d": 8},
        },
        "spike_classifier": {
            "model": "lightgbm",
            "params": {"learning_rate": 0.03},
        },
        "normal_regressors": {
            "lightgbm": {
                "model": "lightgbm",
                "params": {
                    "objective": "tweedie",
                    "learning_rate": 0.03,
                },
            },
            "other": {"model": "other"},
        },
        "spike_regressors": {
            "lightgbm": {
                "model": "lightgbm",
                "params": {
                    "objective": "tweedie",
                    "learning_rate": 0.03,
                },
            },
            "other": {"model": "other"},
        },
        "search_space": {
            "spike_classifier.params.learning_rate": {"type": "float"},
            "normal_regressors.lightgbm.params.learning_rate": {"type": "float"},
            "spike_regressors.lightgbm.params.learning_rate": {"type": "float"},
            "occurrence_classifier.params.n_d": {"type": "int"},
        },
    }
    return config


def _occurrence_source():
    return {
        "classifier": {
            "model": "lightgbm",
            "params": {
                "objective": "binary",
                "learning_rate": 0.02,
            },
        },
        "search_space": {
            "classifier.params.learning_rate": {"type": "float"},
            "regressor.params.learning_rate": {"type": "float"},
        },
    }


def test_composition_uses_only_lightgbm_and_preserves_dynamic_p95():
    base = _base_p95()
    result = compose_lightgbm_only_model_config(
        base,
        _occurrence_source(),
        {"classifier.params.learning_rate": 0.041},
        {
            "spike_classifier.params.learning_rate": 0.021,
            "normal_regressors.lightgbm.params.learning_rate": 0.031,
            "spike_regressors.lightgbm.params.learning_rate": 0.025,
            "occurrence_classifier.params.n_d": 32,
        },
    )

    assert result["occurrence_classifier"]["model"] == "lightgbm"
    assert result["occurrence_classifier"]["params"]["learning_rate"] == 0.041
    assert result["spike_classifier"]["params"]["learning_rate"] == 0.021
    assert set(result["normal_regressors"]) == {"lightgbm"}
    assert set(result["spike_regressors"]) == {"lightgbm"}
    assert result["normal_weights"] == {"lightgbm": 1.0}
    assert result["spike_weights"] == {"lightgbm": 1.0}
    assert "occurrence_classifier.params.learning_rate" in result["search_space"]
    assert "occurrence_classifier.params.n_d" not in result["search_space"]
    for key in P95_CONTRACT_KEYS:
        assert result[key] == base[key]


def test_contract_rejects_dynamic_p95_drift():
    base = _base_p95()
    result = compose_lightgbm_only_model_config(
        base, _occurrence_source(), {}, {}
    )
    changed = deepcopy(result)
    changed["spike_quantile"] = 0.90

    with pytest.raises(ValueError, match="Dynamic-P95 contract changed"):
        validate_lightgbm_only_contract(changed, base)


def test_comparison_config_injects_new_candidate(tmp_path):
    template = {
        "stage1_candidates": {"p95_spike_v2": {}, "lightgbm_hurdle": {}},
        "comparison": {"reference": "x", "challenger": "y"},
    }
    artifact = tmp_path / "artifact"
    result = build_lightgbm_only_comparison_config(
        template, artifact, tmp_path / "output", evaluate_test=True
    )

    candidate = result["stage1_candidates"]["p95_lightgbm_only"]
    assert candidate["artifact_root"] == str(artifact.resolve())
    assert result["comparison"]["reference"] == "p95_spike_v2"
    assert result["comparison"]["challenger"] == "p95_lightgbm_only"
    assert result["evaluate_test"] is True
