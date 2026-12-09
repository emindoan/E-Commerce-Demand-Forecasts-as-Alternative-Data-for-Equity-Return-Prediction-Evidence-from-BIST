import numpy as np
import pandas as pd

from src.training.experiment_runner import ExperimentRunner, apply_candidate_params


def _panel(start, weeks, skus=("a", "b")):
    dates = pd.date_range(start, periods=weeks, freq="W-MON")
    rows = []
    for week_number, date in enumerate(dates):
        for sku_number, sku in enumerate(skus):
            quantity = float((week_number + sku_number) % 5)
            rows.append(
                {
                    "sku": sku,
                    "week_start_date": date,
                    "lag_qty_1w": quantity,
                    "numeric_feature": np.log1p(quantity),
                    "target_next_week_qty": float((week_number + sku_number + 1) % 5),
                }
            )
    return pd.DataFrame(rows)


def test_nested_optuna_parameters_are_applied_to_hurdle_stages():
    config = {
        "classifier": {"params": {"num_leaves": 31}},
        "regressor": {"params": {"num_leaves": 31}},
    }

    apply_candidate_params(
        config,
        {
            "classifier.params.num_leaves": 63,
            "regressor.params.learning_rate": 0.02,
        },
    )

    assert config["classifier"]["params"]["num_leaves"] == 63
    assert config["regressor"]["params"]["learning_rate"] == 0.02


def test_relative_optuna_sqlite_storage_is_resolved_under_project(tmp_path):
    runner = ExperimentRunner.__new__(ExperimentRunner)
    runner.project_root = tmp_path

    storage = runner._optuna_storage("sqlite:///outputs/optuna/study.db")

    assert storage == f"sqlite:///{tmp_path / 'outputs/optuna/study.db'}"
    assert (tmp_path / "outputs/optuna").is_dir()


def test_naive_experiment_runs_end_to_end(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train = _panel("2022-01-03", 40)
    valid = _panel("2022-10-10", 4)
    test = _panel("2022-11-07", 4)
    train.to_parquet(data_dir / "train.parquet", index=False)
    valid.to_parquet(data_dir / "valid.parquet", index=False)
    test.to_parquet(data_dir / "test.parquet", index=False)

    config = {
        "experiment_name": "test",
        "run_name": "naive_smoke",
        "models": ["naive"],
        "output_root": str(tmp_path / "outputs"),
        "data_config": {
            "paths": {
                "train": str(data_dir / "train.parquet"),
                "valid": str(data_dir / "valid.parquet"),
                "test": str(data_dir / "test.parquet"),
            },
            "target": {"regression": "target_next_week_qty"},
            "date_column": "week_start_date",
            "keys": ["sku", "week_start_date"],
        },
        "evaluation_config": {
            "group_columns": ["sku"],
            "date_column": "week_start_date",
            "save_predictions": False,
            "save_plots": False,
        },
        "optuna_config": {"enabled": False},
        "model_configs": {
            "naive": {
                "name": "naive",
                "task": "regression",
                "strategy": "lag_1w",
                "search_space": {},
            }
        },
        "cv": {
            "n_splits": 2,
            "validation_weeks": 4,
            "step_weeks": 4,
            "gap_weeks": 1,
            "min_train_weeks": 20,
        },
        "optuna": False,
        "mlflow": False,
        "save_fold_models": True,
        "save_predictions": False,
        "save_plots": False,
        "evaluate_test": False,
        "fail_fast": True,
    }

    runner = ExperimentRunner(config, project_root=tmp_path)
    summary, leaderboard_path = runner.run()

    assert summary.loc[0, "status"] == "completed"
    assert leaderboard_path.exists()
    model_dir = runner.store.model_dir("naive")
    assert (model_dir / "cv_fold_metrics.csv").exists()
    assert (model_dir / "validation_model.joblib").exists()
    assert (model_dir / "final_model.joblib").exists()
