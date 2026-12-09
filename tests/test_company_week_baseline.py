import numpy as np
import pandas as pd
import pytest

from src.features.company_week_dataset import CompanyWeekDatasetBuilder
from src.models.company_week_dynamic_ensemble_model import (
    CompanyWeekDynamicEnsembleModel,
)
from src.models.company_week_oof_gate_model import CompanyWeekOOFExpertGateModel
from src.models.model_registry import create_model


def _raw_panel(start, weeks):
    rows = []
    for week, date in enumerate(pd.date_range(start, periods=weeks, freq="W-MON")):
        for company in ("A", "B"):
            for sku_number in (1, 2):
                quantity = float(week + sku_number)
                rows.append(
                    {
                        "sku": f"{company}_{sku_number}",
                        "week_start_date": date,
                        "company_name": company,
                        "buycat_name": "food" if sku_number == 1 else "other",
                        "target_next_week_qty": quantity + 1,
                        "total_quantity": quantity,
                        "total_revenue": quantity * 10,
                        "sku_age_weeks": week + 1,
                        "fe_never_sold": int(week == 0),
                        "fe_next_week_campaign_count": int(sku_number == 1),
                    }
                )
    return pd.DataFrame(rows)


def _predictions(raw):
    return pd.DataFrame(
        {
            "sku": raw["sku"],
            "week_start_date": raw["week_start_date"],
            "company_name": raw["company_name"],
            "buycat_name": raw["buycat_name"],
            "actual": raw["target_next_week_qty"],
            "prediction": raw["target_next_week_qty"] * 0.9,
            "prediction_p10": raw["target_next_week_qty"] * 0.7,
            "prediction_p50": raw["target_next_week_qty"] * 0.9,
            "prediction_p90": raw["target_next_week_qty"] * 1.2,
            "positive_probability": 0.8,
        }
    )


def test_company_builder_uses_oof_artifacts_and_keeps_test_separate(tmp_path):
    raw_dir = tmp_path / "raw"
    stage1 = tmp_path / "stage1"
    raw_dir.mkdir()
    (stage1 / "cv" / "fold_01").mkdir(parents=True)
    (stage1 / "validation").mkdir()
    (stage1 / "test").mkdir()

    splits = {
        "train": _raw_panel("2022-01-03", 8),
        "valid": _raw_panel("2022-03-07", 3),
        "test": _raw_panel("2022-04-04", 3),
    }
    for split, frame in splits.items():
        frame.to_parquet(raw_dir / f"{split}.parquet", index=False)
    _predictions(splits["train"]).to_parquet(
        stage1 / "cv" / "fold_01" / "fold_01_predictions.parquet", index=False
    )
    _predictions(splits["valid"]).to_parquet(
        stage1 / "validation" / "validation_predictions.parquet", index=False
    )
    _predictions(splits["test"]).to_parquet(
        stage1 / "test" / "test_predictions.parquet", index=False
    )

    builder = CompanyWeekDatasetBuilder(
        {
            "stage1_artifacts": {
                "root": str(stage1),
                "train_oof_glob": "cv/fold_*/fold_*_predictions.parquet",
                "validation": "validation/validation_predictions.parquet",
                "test": "test/test_predictions.parquet",
            },
            "raw_data": {
                "train": str(raw_dir / "train.parquet"),
                "valid": str(raw_dir / "valid.parquet"),
                "test": str(raw_dir / "test.parquet"),
            },
            "output_dir": str(tmp_path / "prepared"),
        },
        project_root=tmp_path,
    )
    paths = builder.build()

    train = pd.read_parquet(paths["train"])
    valid = pd.read_parquet(paths["valid"])
    test = pd.read_parquet(paths["test"])
    assert len(train) == 16
    assert len(valid) == 6
    assert len(test) == 6
    assert train.week_start_date.max() < valid.week_start_date.min()
    assert valid.week_start_date.max() < test.week_start_date.min()
    assert np.allclose(train.bottom_up_point, train.target_next_week_qty * 0.9)
    assert (train.target_week_start == train.week_start_date + pd.Timedelta(days=7)).all()
    assert "current_top1_sku_share" in builder.feature_columns_
    assert "adaptive_bottom_up_point" in builder.feature_columns_
    assert "ewma_bottom_up_point" in builder.feature_columns_
    assert "kalman_bottom_up_point" in builder.feature_columns_
    assert "company_forecast_log_error_roll_8w_median" in builder.feature_columns_
    assert "target_next_week_qty" not in builder.feature_columns_


def test_company_week_lightgbm_returns_ordered_quantiles():
    pytest.importorskip("lightgbm")
    frame = pd.DataFrame(
        {
            "company_name": ["A", "B"] * 40,
            "bottom_up_point": np.linspace(1, 80, 80),
            "current_quantity_sum": np.linspace(2, 81, 80),
        }
    )
    target = frame.bottom_up_point * 1.1 + 2
    config = {
        "categorical_columns": ["company_name"],
        "native_categorical": True,
        "prediction_quantiles": [0.1, 0.5, 0.9],
        "point_model": {
            "params": {
                "objective": "tweedie",
                "n_estimators": 10,
                "num_leaves": 7,
                "min_child_samples": 3,
                "n_jobs": 1,
                "verbosity": -1,
            }
        },
        "quantile_model": {
            "params": {
                "n_estimators": 10,
                "num_leaves": 7,
                "min_child_samples": 3,
                "n_jobs": 1,
                "verbosity": -1,
            }
        },
    }
    model = create_model("company_week_lightgbm", config)
    model.fit(frame.iloc[:60], target.iloc[:60], frame.iloc[60:], target.iloc[60:])
    quantiles = model.predict_quantiles(frame.iloc[60:])

    assert len(model.predict(frame.iloc[60:])) == 20
    assert np.all(quantiles[0.1] <= quantiles[0.5])
    assert np.all(quantiles[0.5] <= quantiles[0.9])


def test_company_bottom_up_preserves_point_forecast_and_calibrates_quantiles():
    frame = pd.DataFrame(
        {
            "company_name": ["A"] * 5 + ["B"] * 5,
            "bottom_up_point": np.arange(10, 20, dtype=float),
        }
    )
    target = frame.bottom_up_point + np.array([-2, -1, 0, 1, 2] * 2)
    model = create_model(
        "company_week_bottom_up",
        {"prediction_quantiles": [0.1, 0.5, 0.9], "prior_strength": 5},
    )
    model.fit(frame, target)
    point = model.predict(frame)
    quantiles = model.predict_quantiles(frame)

    assert np.allclose(point, frame.bottom_up_point)
    assert np.all(quantiles[0.1] <= quantiles[0.5])
    assert np.all(quantiles[0.5] <= quantiles[0.9])


def test_adaptive_company_features_use_only_strictly_prior_targets():
    builder = CompanyWeekDatasetBuilder({}, project_root=".")
    dates = pd.date_range("2023-01-02", periods=9, freq="W-MON")
    frame = pd.DataFrame(
        {
            "company_name": "A",
            "week_start_date": dates,
            "target_next_week_qty": np.arange(100.0, 109.0),
            "bottom_up_point": np.full(9, 90.0),
            "bottom_up_p10_sum": np.full(9, 70.0),
            "bottom_up_p50_sum": np.full(9, 90.0),
            "bottom_up_p90_sum": np.full(9, 120.0),
        }
    )
    datasets = {
        "train": frame.iloc[:3].copy(),
        "valid": frame.iloc[3:6].copy(),
        "test": frame.iloc[6:].copy(),
    }
    original = builder._add_adaptive_forecast_features(datasets)

    changed = {name: split.copy() for name, split in datasets.items()}
    changed["valid"].iloc[0, changed["valid"].columns.get_loc(
        "target_next_week_qty"
    )] = 10_000.0
    perturbed = builder._add_adaptive_forecast_features(changed)
    adaptive_columns = [
        "adaptive_correction_factor_8w",
        "adaptive_bottom_up_point",
        "adaptive_bottom_up_p10",
        "adaptive_bottom_up_p50",
        "adaptive_bottom_up_p90",
        "company_forecast_log_error_lag_1w",
        "ewma_correction_factor",
        "ewma_bottom_up_point",
        "ewma_bottom_up_p10",
        "ewma_bottom_up_p50",
        "ewma_bottom_up_p90",
        "kalman_correction_factor",
        "kalman_bottom_up_point",
        "kalman_bottom_up_p10",
        "kalman_bottom_up_p50",
        "kalman_bottom_up_p90",
    ]

    # The altered row is unchanged because its own target is not a feature.
    assert np.allclose(
        original["valid"].iloc[0][adaptive_columns].astype(float),
        perturbed["valid"].iloc[0][adaptive_columns].astype(float),
    )
    # A later row reacts after that target has become observable. The robust
    # eight-week median point may resist one outlier, but the one-week error lag
    # must reflect it.
    assert not np.isclose(
        original["valid"].iloc[1].company_forecast_log_error_lag_1w,
        perturbed["valid"].iloc[1].company_forecast_log_error_lag_1w,
    )
    assert not np.isclose(
        original["valid"].iloc[1].ewma_bottom_up_point,
        perturbed["valid"].iloc[1].ewma_bottom_up_point,
    )
    assert not np.isclose(
        original["valid"].iloc[1].kalman_bottom_up_point,
        perturbed["valid"].iloc[1].kalman_bottom_up_point,
    )


def test_oof_gate_learns_only_from_temporally_held_out_expert_predictions():
    pytest.importorskip("lightgbm")
    weeks = 30
    frame = pd.DataFrame(
        {
            "company_name": [company for week in range(weeks) for company in ("A", "B")],
            "time_index": [week for week in range(weeks) for _ in range(2)],
            "bottom_up_point": [100.0 + week for week in range(weeks) for _ in range(2)],
            "signal": [float(week % 2) for week in range(weeks) for _ in range(2)],
        }
    )
    bottom_up = frame["bottom_up_point"].to_numpy(float)
    specialist_week = frame["time_index"].to_numpy() % 2 == 1
    target = bottom_up + np.where(specialist_week, 20.0, -20.0)
    frame["adaptive_bottom_up_point"] = np.where(
        specialist_week, bottom_up - 30.0, target
    )
    frame["adaptive_bottom_up_p10"] = np.clip(
        frame["adaptive_bottom_up_point"] - 10.0, 0.0, None
    )
    frame["adaptive_bottom_up_p50"] = frame["adaptive_bottom_up_point"]
    frame["adaptive_bottom_up_p90"] = frame["adaptive_bottom_up_point"] + 10.0

    model = CompanyWeekOOFExpertGateModel(
        {
            "internal_oof": {
                "n_splits": 3,
                "validation_weeks": 4,
                "step_weeks": 4,
                "gap_weeks": 1,
                "min_train_weeks": 12,
            },
            "gate_classifier": {
                "model": "lightgbm",
                "feature_columns": ["company_name", "signal"],
                "categorical_columns": ["company_name"],
                "native_categorical": True,
                "params": {
                    "objective": "binary",
                    "n_estimators": 20,
                    "num_leaves": 3,
                    "min_child_samples": 2,
                    "n_jobs": 1,
                    "verbosity": -1,
                },
            },
            "specialist": {
                "model": "company_week_bottom_up",
                "prediction_quantiles": [0.1, 0.5, 0.9],
            },
            "optimize_gate": False,
        }
    )
    model.fit(frame, target)

    diagnostics = model.get_diagnostic_tables()["oof_gate_training"]
    assert len(diagnostics) == 24
    assert diagnostics["specialist_wins"].nunique() == 2
    assert diagnostics["regret_sample_weight"].gt(0).all()
    assert diagnostics.groupby("oof_fold")["time_index"].nunique().eq(4).all()
    assert np.isfinite(model.predict(frame)).all()


def test_dynamic_ensemble_selects_weights_from_training_and_orders_quantiles():
    weeks = 30
    frame = pd.DataFrame(
        {
            "company_name": ["A", "B"] * weeks,
            "time_index": np.repeat(np.arange(weeks), 2),
        }
    )
    target = 100.0 + frame["time_index"].to_numpy(float)
    for name, offset in (("adaptive", 3.0), ("ewma", 8.0), ("kalman", -5.0)):
        point = target + offset
        frame[f"{name}_point"] = point
        frame[f"{name}_p10"] = point - 10.0
        frame[f"{name}_p50"] = point
        frame[f"{name}_p90"] = point + 10.0
    components = {
        name: {
            "point_column": f"{name}_point",
            "quantile_columns": {
                0.1: f"{name}_p10",
                0.5: f"{name}_p50",
                0.9: f"{name}_p90",
            },
        }
        for name in ("adaptive", "ewma", "kalman")
    }
    model = CompanyWeekDynamicEnsembleModel(
        {
            "components": components,
            "selection_weeks": 20,
            "stability_block_weeks": 5,
            "weight_step": 0.1,
            "adaptive_weight_floor": 0.2,
        }
    )
    model.fit(frame, target)
    prediction = model.predict(frame)
    quantiles = model.predict_quantiles(frame)

    assert np.isclose(sum(model.weights_.values()), 1.0)
    assert model.weights_["adaptive"] >= 0.2
    assert np.isfinite(prediction).all()
    assert np.all(quantiles[0.1] <= quantiles[0.5])
    assert np.all(quantiles[0.5] <= quantiles[0.9])
