import numpy as np
import pandas as pd
import pytest

from src.analysis.stage1_stage2_adaptive_comparison import (
    Stage1Stage2AdaptiveComparison,
    bootstrap_verdict,
    paired_moving_block_bootstrap,
)


def test_paired_bootstrap_finds_consistently_better_challenger():
    weeks = pd.date_range("2025-01-06", periods=24, freq="7D")
    dates = np.repeat(weeks, 3)
    actual = np.tile(np.array([100.0, 200.0, 300.0]), len(weeks))
    reference = actual * 0.70
    challenger = actual * 0.90

    result = paired_moving_block_bootstrap(
        actual,
        reference,
        challenger,
        dates,
        iterations=500,
        block_weeks=4,
        random_seed=7,
    )

    assert result["delta_wmape"] > 0
    assert result["delta_ci_lower"] > 0
    assert result["probability_challenger_better"] == 1.0
    assert bootstrap_verdict(
        result["delta_ci_lower"], result["delta_ci_upper"]
    ) == "challenger"


def test_bootstrap_verdict_is_inconclusive_when_interval_crosses_zero():
    assert bootstrap_verdict(-0.01, 0.02) == "inconclusive"
    assert bootstrap_verdict(0.001, 0.02) == "challenger"
    assert bootstrap_verdict(-0.02, -0.001) == "reference"


def test_decision_can_keep_validation_primary_when_test_is_evaluated(tmp_path):
    comparison = Stage1Stage2AdaptiveComparison(
        {
            "stage1_candidates": {"reference": {}, "challenger": {}},
            "comparison": {
                "reference": "reference",
                "challenger": "challenger",
                "primary_split": "validation",
            },
            "raw_data": {"train": "unused"},
            "evaluate_test": True,
        },
        project_root=tmp_path,
    )
    bootstrap = pd.DataFrame(
        [
            {
                "comparison_type": "between_stage1_sources_after_adaptive",
                "split": "validation",
                "delta_wmape": 0.01,
                "delta_ci_lower": 0.001,
                "delta_ci_upper": 0.02,
                "probability_challenger_better": 0.99,
            },
            {
                "comparison_type": "between_stage1_sources_after_adaptive",
                "split": "test",
                "delta_wmape": -0.01,
                "delta_ci_lower": -0.02,
                "delta_ci_upper": -0.001,
                "probability_challenger_better": 0.01,
            },
        ]
    )

    decision = comparison._decision(pd.DataFrame(), bootstrap)

    assert decision["primary_split"] == "validation"
    assert decision["winner"] == "challenger"


def _comparison_for_normalization(tmp_path):
    return Stage1Stage2AdaptiveComparison(
        {
            "stage1_candidates": {"reference": {}, "challenger": {}},
            "comparison": {
                "reference": "reference",
                "challenger": "challenger",
            },
            "raw_data": {"train": "unused"},
        },
        project_root=tmp_path,
    )


def test_metadata_free_oof_identity_is_recovered_only_after_exact_audit(tmp_path):
    comparison = _comparison_for_normalization(tmp_path)
    raw = pd.DataFrame(
        {
            "week_start_date": pd.to_datetime(
                ["2025-01-06", "2025-01-13", "2025-01-06"]
            ),
            "sku": ["B", "B", "A"],
            "company_name": ["C2", "C2", "C1"],
            "buycat_name": ["K2", "K2", "K1"],
            "target_next_week_qty": [10.0, 12.0, 20.0],
        }
    )
    source = tmp_path / "source.parquet"
    pd.DataFrame(
        {
            "week_start_date": raw["week_start_date"],
            "actual": raw["target_next_week_qty"],
            "prediction": [9.0, 11.0, 19.0],
        }
    ).to_parquet(source, index=False)

    destination = tmp_path / "normalized.parquet"
    comparison._normalize_prediction_file(source, raw, destination)
    result = pd.read_parquet(destination)

    assert set(result["sku"]) == {"A", "B"}
    assert set(result["company_name"]) == {"C1", "C2"}
    assert result[["sku", "week_start_date"]].duplicated().sum() == 0


def test_metadata_free_oof_identity_recovery_rejects_target_mismatch(tmp_path):
    comparison = _comparison_for_normalization(tmp_path)
    raw = pd.DataFrame(
        {
            "week_start_date": pd.to_datetime(["2025-01-06"]),
            "sku": ["A"],
            "company_name": ["C1"],
            "buycat_name": ["K1"],
            "target_next_week_qty": [20.0],
        }
    )
    source = tmp_path / "unsafe.parquet"
    pd.DataFrame(
        {
            "week_start_date": pd.to_datetime(["2025-01-06"]),
            "actual": [21.0],
            "prediction": [19.0],
        }
    ).to_parquet(source, index=False)

    with pytest.raises(ValueError, match="cannot be safely aligned"):
        comparison._normalize_prediction_file(
            source, raw, tmp_path / "must_not_exist.parquet"
        )
