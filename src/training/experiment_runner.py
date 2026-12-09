"""End-to-end orchestration for comparable forecasting experiments."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.evaluator import Evaluator
from src.evaluation.reports import write_json
from src.models.model_registry import create_model
from src.training.artifacts import ExperimentStore
from src.training.optuna_tuner import OptunaTimeSeriesTuner
from src.training.time_series_cv import ExpandingWindowSplitter
from src.training.trainer import Trainer
from src.utils.config import ConfigLoader
from src.utils.mlflow_logger import MLflowLogger


def apply_candidate_params(config, candidate_params):
    """Apply flat or dot-delimited Optuna parameters to a model config."""

    for parameter, value in candidate_params.items():
        if "." not in parameter:
            config.setdefault("params", {})[parameter] = value
            continue
        destination = config
        path = parameter.split(".")
        for part in path[:-1]:
            destination = destination.setdefault(part, {})
        destination[path[-1]] = value
    return config


def apply_model_overrides(config, overrides):
    """Apply dot-delimited CLI overrides at the model-config root."""

    for parameter, value in overrides.items():
        if "." not in parameter:
            config[parameter] = value
            continue
        destination = config
        path = parameter.split(".")
        for part in path[:-1]:
            destination = destination.setdefault(part, {})
        destination[path[-1]] = value
    return config


class ExperimentRunner:
    """Run tuning, temporal CV, holdout validation and optional final testing."""

    def __init__(self, config: dict[str, Any], project_root: str | Path = "."):
        self.config = deepcopy(config)
        self.project_root = Path(project_root).resolve()
        self.data_config = self._load_referenced_config(
            self.config.get("data_config", "configs/data.yaml")
        )
        self.evaluation_config = self._load_referenced_config(
            self.config.get("evaluation_config", "configs/evaluation.yaml")
        )
        self.optuna_config = self._load_referenced_config(
            self.config.get("optuna_config", "configs/optuna.yaml")
        )
        self.store = ExperimentStore(
            self._resolve(self.config.get("output_root", "outputs")),
            self.config.get("experiment_name", "demand_forecasting"),
            self.config.get("run_name", "run"),
            leaderboard_filename=self.config.get(
                "leaderboard_filename", "leaderboard.csv"
            ),
        )
        self.splitter = ExpandingWindowSplitter(**self.config.get("cv", {}))
        self.trainer = Trainer()
        self.mlflow = MLflowLogger(
            enabled=self.config.get("mlflow", False),
            experiment_name=self.config.get("experiment_name", "demand_forecasting"),
            tracking_uri=self.config.get("mlflow_tracking_uri", "sqlite:///mlflow.db"),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentRunner:
        config_path = Path(path).resolve()
        return cls(
            ConfigLoader.load(config_path), project_root=config_path.parent.parent
        )

    def run(self) -> tuple[pd.DataFrame, Path]:
        train, valid, test = self._load_datasets()
        target = self.data_config["target"]["regression"]
        date_column = self.data_config.get("date_column", "week_start_date")
        excluded = set(self.data_config.get("keys", [])) | {target}
        excluded.update(self.data_config.get("feature_exclude", []))
        requested_features = self.data_config.get("feature_include")
        if requested_features:
            missing_features = sorted(set(requested_features) - set(train.columns))
            if missing_features:
                raise ValueError(
                    f"Configured feature columns are missing from train: {missing_features}"
                )
            feature_columns = list(requested_features)
        else:
            feature_columns = [
                column for column in train.columns if column not in excluded
            ]
        if not feature_columns:
            raise ValueError("No training features remain after exclusions")

        cv_folds = self.splitter.split(train[date_column])
        self.splitter.summary(cv_folds).to_csv(
            self.store.run_root / "cv_calendar.csv", index=False
        )
        write_json(self.config, self.store.run_root / "experiment_config.json")
        write_json(
            {
                "target": target,
                "date_column": date_column,
                "feature_columns": feature_columns,
                "train_rows": len(train),
                "validation_rows": len(valid),
                "test_rows": len(test),
            },
            self.store.run_root / "data_manifest.json",
        )

        model_names = self.config.get("models") or [self.config.get("model", "naive")]
        leaderboard_rows = []
        for model_name in model_names:
            try:
                row = self._run_model(
                    model_name,
                    train,
                    valid,
                    test,
                    feature_columns,
                    target,
                    date_column,
                    cv_folds,
                )
            except Exception as exc:
                model_dir = self.store.model_dir(model_name)
                write_json(
                    {"type": type(exc).__name__, "message": str(exc)},
                    model_dir / "failure.json",
                )
                row = {
                    "experiment_id": self.store.experiment_id,
                    "experiment": self.config.get("experiment_name"),
                    "model": model_name,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                if self.config.get("fail_fast", False):
                    raise
            leaderboard_rows.append(row)

        leaderboard_path = self.store.update_leaderboard(leaderboard_rows)
        run_table = pd.DataFrame(leaderboard_rows)
        run_table.to_csv(self.store.run_root / "run_summary.csv", index=False)
        return run_table, leaderboard_path

    def _run_model(
        self,
        model_name,
        train,
        valid,
        test,
        feature_columns,
        target,
        date_column,
        cv_folds,
    ) -> dict[str, Any]:
        started = perf_counter()
        model_dir = self.store.model_dir(model_name)
        model_config = self._model_config(model_name)
        write_json(model_config, model_dir / "model_config.json")

        tuning_model_config = deepcopy(model_config)
        model_tuning_overrides = self.config.get("optuna_model_overrides", {}).get(
            model_name, {}
        )
        apply_model_overrides(tuning_model_config, model_tuning_overrides)

        def model_builder(candidate_params=None, override_config=None):
            config = deepcopy(override_config or model_config)
            config["name"] = model_name
            config.setdefault("task", "regression")
            if candidate_params:
                apply_candidate_params(config, candidate_params)
            return create_model(model_name, config)

        optuna_enabled = bool(
            self.config.get("optuna", self.optuna_config.get("enabled", False))
        )
        search_space = model_config.get("search_space", {})
        optuna_settings = {
            **self.optuna_config,
            **self.config.get("optuna_overrides", {}),
        }
        best_params: dict[str, Any] = {}
        optuna_best_value = float("nan")
        best_params_path = self.config.get("best_params_path")
        if best_params_path:
            source = self._resolve(best_params_path)
            best_params = json.loads(source.read_text(encoding="utf-8"))
            if not isinstance(best_params, dict):
                raise TypeError(
                    f"Best-parameters artifact must be a JSON object: {source}"
                )
        elif optuna_enabled and search_space:
            tuning_splitter = ExpandingWindowSplitter(
                **{
                    **self.config.get("cv", {}),
                    **self.config.get("optuna_cv", {}),
                }
            )
            tuning_folds = tuning_splitter.split(train[date_column])
            tuning_dir = model_dir / "optuna"
            tuning_dir.mkdir(parents=True, exist_ok=True)
            tuning_splitter.summary(tuning_folds).to_csv(
                tuning_dir / "tuning_cv_calendar.csv", index=False
            )
            write_json(
                tuning_model_config,
                tuning_dir / "tuning_model_config.json",
            )
            tuner = OptunaTimeSeriesTuner(
                splitter=tuning_splitter,
                metric=optuna_settings.get("objective_metric", "wmape"),
                direction=optuna_settings.get("direction", "minimize"),
                n_trials=optuna_settings.get("n_trials", 30),
                timeout=optuna_settings.get("timeout_seconds", 3600),
                seed=self.config.get("random_seed", 42),
                n_jobs=optuna_settings.get("n_jobs", 1),
                stability_penalty=optuna_settings.get("stability_penalty", 0.0),
                storage=self._optuna_storage(optuna_settings.get("storage")),
                study_name=optuna_settings.get("study_name"),
                load_if_exists=optuna_settings.get("load_if_exists", True),
            )
            best_params = tuner.tune(
                lambda candidate: model_builder(
                    candidate, override_config=tuning_model_config
                ),
                search_space,
                train[feature_columns],
                train[target],
                train[date_column],
                tuning_dir,
            )
            optuna_best_value = tuner.best_value_
        write_json(best_params, model_dir / "best_params.json")

        if self.config.get("tune_only", False):
            return {
                "experiment_id": self.store.experiment_id,
                "experiment": self.config.get("experiment_name"),
                "run_name": self.config.get("run_name"),
                "model": model_name,
                "task": model_config.get("task", "regression"),
                "phase": "tuning_only",
                "status": "completed",
                "optuna_best_value": optuna_best_value,
                "runtime_seconds": perf_counter() - started,
            }

        evaluator_options = self._evaluator_options()
        fold_evaluator_options = deepcopy(evaluator_options)
        fold_evaluator_options.update(
            group_columns=(
                evaluator_options.get("group_columns", ())
                if self.config.get("full_fold_reports", False)
                else ()
            ),
            probabilistic_group_columns=(
                evaluator_options.get("probabilistic_group_columns", ())
                if self.config.get("full_fold_reports", False)
                else ()
            ),
            save_predictions=self.config.get("save_fold_predictions", False),
            save_plots=self.config.get("save_fold_plots", False),
        )
        fold_evaluator = Evaluator(**fold_evaluator_options)
        fold_rows = []
        with self.mlflow.start_run(f"{self.store.experiment_id}_{model_name}"):
            self.mlflow.log_params(model_config.get("params", {}), prefix="fixed_")
            self.mlflow.log_params(best_params, prefix="best_")
            for fold in cv_folds:
                fold_dir = model_dir / "cv" / f"fold_{fold.number:02d}"
                result = self.trainer.fit_predict(
                    model_builder(best_params),
                    train.iloc[fold.train_indices][feature_columns],
                    train.iloc[fold.train_indices][target],
                    train.iloc[fold.valid_indices][feature_columns],
                    train.iloc[fold.valid_indices][target],
                )
                prediction = self._postprocess(result.prediction)
                metrics = fold_evaluator.evaluate(
                    train.iloc[fold.valid_indices][target],
                    prediction,
                    train.iloc[fold.valid_indices],
                    model_name,
                    fold_dir,
                    f"fold_{fold.number:02d}",
                    probability=result.probability,
                    probability_threshold=result.event_threshold,
                    interval_lower=result.interval_lower,
                    interval_upper=result.interval_upper,
                    quantile_predictions=self._postprocess_quantiles(
                        result.quantile_predictions
                    ),
                    predictive_samples=result.predictive_samples,
                    feature_importance=result.model.get_feature_importance(),
                )
                fold_row = {
                    "fold": fold.number,
                    "train_start": fold.train_start,
                    "train_end": fold.train_end,
                    "validation_start": fold.valid_start,
                    "validation_end": fold.valid_end,
                    "train_rows": len(fold.train_indices),
                    "validation_rows": len(fold.valid_indices),
                    "fit_seconds": result.fit_seconds,
                    "predict_seconds": result.predict_seconds,
                    **metrics,
                }
                fold_rows.append(fold_row)
                self.mlflow.log_metrics(metrics, prefix=f"fold_{fold.number}_")
                result.predictive_samples = None
                if self.config.get("save_fold_models", True):
                    result.model.save(fold_dir / "model.joblib")
                self._save_model_diagnostics(result.model, fold_dir)

            fold_table = pd.DataFrame(fold_rows)
            fold_table.to_csv(model_dir / "cv_fold_metrics.csv", index=False)
            numeric_metrics = fold_table.select_dtypes(include="number").drop(
                columns=["fold", "train_rows", "validation_rows"], errors="ignore"
            )
            cv_summary = {
                **{
                    f"cv_{column}_mean": float(numeric_metrics[column].mean())
                    for column in numeric_metrics
                },
                **{
                    f"cv_{column}_std": float(numeric_metrics[column].std(ddof=1))
                    for column in numeric_metrics
                },
            }
            write_json(cv_summary, model_dir / "cv_summary.json")

            validation_result = self.trainer.fit_predict(
                model_builder(best_params),
                train[feature_columns],
                train[target],
                valid[feature_columns],
                valid[target],
            )
            validation_prediction = self._postprocess(validation_result.prediction)
            final_evaluator = Evaluator(**evaluator_options)
            validation_metrics = final_evaluator.evaluate(
                valid[target],
                validation_prediction,
                valid,
                model_name,
                model_dir / "validation",
                "validation",
                probability=validation_result.probability,
                probability_threshold=validation_result.event_threshold,
                interval_lower=validation_result.interval_lower,
                interval_upper=validation_result.interval_upper,
                quantile_predictions=self._postprocess_quantiles(
                    validation_result.quantile_predictions
                ),
                predictive_samples=validation_result.predictive_samples,
                feature_importance=validation_result.model.get_feature_importance(),
            )
            validation_result.model.save(model_dir / "validation_model.joblib")
            self._save_model_diagnostics(
                validation_result.model, model_dir / "validation"
            )
            validation_result.predictive_samples = None
            self.mlflow.log_metrics(validation_metrics, prefix="validation_")

            combined = pd.concat([train, valid], ignore_index=True)
            refit_config = validation_result.model.get_refit_config()
            final_model = model_builder(best_params, override_config=refit_config)
            self.trainer.fit(final_model, combined[feature_columns], combined[target])
            final_model.save(model_dir / "final_model.joblib")
            self._save_model_diagnostics(final_model, model_dir)

            test_metrics: dict[str, float] = {}
            if self.config.get("evaluate_test", False):
                test_features = test[feature_columns]
                test_prediction = self._postprocess(
                    final_model.predict(test_features)
                )
                test_probability = final_model.predict_positive_probability(
                    test_features
                )
                test_samples = final_model.predict_samples(test_features)
                test_quantiles = self._postprocess_quantiles(
                    final_model.predict_quantiles(
                        test_features, samples=test_samples
                    )
                )
                test_interval = None
                if test_quantiles is not None:
                    lower = test_quantiles.get(0.10)
                    upper = test_quantiles.get(0.90)
                    if lower is not None and upper is not None:
                        test_interval = (lower, upper)
                if test_interval is None:
                    test_interval = final_model.predict_interval(test_features)
                test_metrics = final_evaluator.evaluate(
                    test[target],
                    test_prediction,
                    test,
                    model_name,
                    model_dir / "test",
                    "test",
                    probability=test_probability,
                    probability_threshold=final_model.event_threshold,
                    interval_lower=None if test_interval is None else test_interval[0],
                    interval_upper=None if test_interval is None else test_interval[1],
                    quantile_predictions=test_quantiles,
                    predictive_samples=test_samples,
                    feature_importance=final_model.get_feature_importance(),
                )
                self._save_model_diagnostics(final_model, model_dir / "test")
                self.mlflow.log_metrics(test_metrics, prefix="test_")

            self.mlflow.log_artifacts(model_dir)

        row = {
            "experiment_id": self.store.experiment_id,
            "experiment": self.config.get("experiment_name"),
            "run_name": self.config.get("run_name"),
            "model": model_name,
            "task": model_config.get("task", "regression"),
            "classifier": model_config.get("classifier", {}).get("model"),
            "regressor": model_config.get("regressor", {}).get("model")
            or ",".join(
                child.get("model", label)
                for label, child in model_config.get("regressors", {}).items()
            )
            or model_name,
            "status": "completed",
            "optuna_best_value": optuna_best_value,
            "runtime_seconds": perf_counter() - started,
            **cv_summary,
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
            **{f"test_{key}": value for key, value in test_metrics.items()},
        }
        write_json(row, model_dir / "result_summary.json")
        return row

    def _load_datasets(self):
        paths = self.data_config["paths"]
        target = self.data_config["target"]["regression"]
        date_column = self.data_config.get("date_column", "week_start_date")
        requested_features = self.data_config.get("feature_include")
        parquet_columns = None
        if requested_features:
            parquet_columns = list(
                dict.fromkeys(
                    [
                        *self.data_config.get("keys", []),
                        date_column,
                        *requested_features,
                        target,
                    ]
                )
            )
        train = pd.read_parquet(
            self._resolve(paths["train"]), columns=parquet_columns
        )
        valid = pd.read_parquet(
            self._resolve(paths["valid"]), columns=parquet_columns
        )
        test = pd.read_parquet(
            self._resolve(paths["test"]), columns=parquet_columns
        )

        required = {target, date_column, *self.data_config.get("keys", [])}
        for split_name, frame in (("train", train), ("valid", valid), ("test", test)):
            missing = sorted(required - set(frame.columns))
            if missing:
                raise ValueError(f"{split_name} is missing required columns: {missing}")
            frame[date_column] = pd.to_datetime(frame[date_column], errors="raise")
            if frame[target].isna().any():
                raise ValueError(f"{split_name} target contains null values")
            if (frame[target] < 0).any():
                raise ValueError(f"{split_name} target contains negative quantities")

        if not train[date_column].max() < valid[date_column].min():
            raise ValueError("Train and validation date ranges overlap")
        if not valid[date_column].max() < test[date_column].min():
            raise ValueError("Validation and test date ranges overlap")
        feature_schema = set(train.columns) - {target}
        for split_name, frame in (("valid", valid), ("test", test)):
            if set(frame.columns) - {target} != feature_schema:
                raise ValueError(f"{split_name} feature schema differs from train")
        return train, valid, test

    def _model_config(self, model_name):
        configured = self.config.get("model_configs", {}).get(
            model_name, f"configs/models/{model_name}.yaml"
        )
        config = self._load_referenced_config(configured)
        apply_model_overrides(config, deepcopy(self.config.get("model_overrides", {})))
        config.setdefault("name", model_name)
        config.setdefault("task", "regression")
        return config

    def _evaluator_options(self):
        supported = {
            "group_columns",
            "date_column",
            "quantiles",
            "event_probability_threshold",
            "quantity_positive_threshold",
            "min_group_rows",
            "probabilistic_group_columns",
            "probabilistic_aggregation_levels",
            "metadata_columns",
            "save_predictions",
            "save_plots",
        }
        options = {
            key: value
            for key, value in self.evaluation_config.items()
            if key in supported
        }
        options["save_predictions"] = self.config.get(
            "save_predictions", options.get("save_predictions", True)
        )
        options["save_plots"] = self.config.get(
            "save_plots", options.get("save_plots", True)
        )
        return options

    def _postprocess(self, prediction):
        values = np.asarray(prediction, dtype=float).reshape(-1)
        if self.config.get("clip_negative_predictions", True):
            values = np.clip(values, 0, None)
        return values

    def _postprocess_quantiles(self, predictions):
        if predictions is None:
            return None
        return {
            float(quantile): self._postprocess(values)
            for quantile, values in predictions.items()
        }

    @staticmethod
    def _save_model_diagnostics(model, output_dir):
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        for name, table in model.get_diagnostic_tables().items():
            table.to_csv(destination / f"{name}.csv", index=False)

    def _load_referenced_config(self, path_or_config):
        if isinstance(path_or_config, dict):
            return deepcopy(path_or_config)
        return ConfigLoader.load(self._resolve(path_or_config))

    def _resolve(self, path):
        candidate = Path(path)
        return candidate if candidate.is_absolute() else self.project_root / candidate

    def _optuna_storage(self, storage):
        if not storage or not str(storage).startswith("sqlite:///"):
            return storage
        database = Path(str(storage).removeprefix("sqlite:///"))
        database = database if database.is_absolute() else self._resolve(database)
        database.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{database}"
