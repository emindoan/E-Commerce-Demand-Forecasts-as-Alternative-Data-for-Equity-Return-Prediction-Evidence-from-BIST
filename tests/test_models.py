import numpy as np
import pandas as pd
import pytest

from src.models.base_model import BaseModel
from src.models.model_registry import create_model, model_status


def test_registry_is_lazy_and_naive_model_is_persistable(tmp_path):
    status = {row["model"]: row for row in model_status()}
    assert status["naive"]["available"] is True
    assert "tft" in status

    model = create_model("naive", {"strategy": "lag_1w"})
    frame = pd.DataFrame({"lag_qty_1w": [0.0, 2.0, 4.0]})
    model.fit(frame, [1.0, 2.0, 3.0])
    path = model.save(tmp_path / "naive.joblib")
    loaded = BaseModel.load(path)

    assert loaded.predict(frame).tolist() == [0.0, 2.0, 4.0]


def test_xgboost_disables_early_stopping_when_refitting_without_validation():
    pytest.importorskip("xgboost")
    frame = pd.DataFrame(
        {
            "feature": list(range(30)),
            "category": ["a", "b", "c"] * 10,
        }
    )
    target = pd.Series([float(index % 5) for index in range(30)])
    model = create_model(
        "xgboost",
        {
            "task": "regression",
            "params": {
                "objective": "reg:squarederror",
                "n_estimators": 5,
                "max_depth": 2,
                "early_stopping_rounds": 2,
                "n_jobs": 1,
            },
        },
    )

    model.fit(frame, target)

    assert len(model.predict(frame)) == len(frame)


def test_lightgbm_uses_configured_native_categorical_features():
    pytest.importorskip("lightgbm")
    frame = pd.DataFrame(
        {
            "numeric": np.arange(30, dtype=float),
            "category": ["a", "b", "c"] * 10,
        }
    )
    target = pd.Series([float(index % 4) for index in range(30)])
    model = create_model(
        "lightgbm",
        {
            "task": "regression",
            "categorical_columns": ["category"],
            "native_categorical": True,
            "params": {
                "objective": "tweedie",
                "n_estimators": 5,
                "num_leaves": 7,
                "min_child_samples": 2,
                "n_jobs": 1,
                "verbosity": -1,
            },
        },
    )

    model.fit(frame, target)

    assert model.preprocessor.categorical_columns_ == ["category"]
    assert model.model.booster_.pandas_categorical is not None
    assert len(model.predict(frame)) == len(frame)


def test_fttransformer_keeps_regression_target_on_raw_quantity_scale():
    pytest.importorskip("torch")
    model = create_model("fttransformer", {"task": "regression"})

    prepared = model._prepare_target(np.array([1.0, 10.0, 100.0]))

    assert prepared.tolist() == [1.0, 10.0, 100.0]
