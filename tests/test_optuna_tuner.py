import pytest

from src.training.optuna_tuner import stable_fold_score


def test_stable_fold_score_penalizes_temporal_variance_when_minimizing():
    selection, mean, std = stable_fold_score(
        [0.70, 0.80], penalty=0.20, direction="minimize"
    )

    assert mean == pytest.approx(0.75)
    assert std > 0
    assert selection == pytest.approx(mean + 0.20 * std)


def test_stable_fold_score_has_no_variance_penalty_for_one_fold():
    selection, mean, std = stable_fold_score([0.72], penalty=0.20)

    assert selection == pytest.approx(0.72)
    assert mean == pytest.approx(0.72)
    assert std == 0.0
