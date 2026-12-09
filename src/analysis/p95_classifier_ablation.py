"""Isolated occurrence/spike classifier ablation for the frozen P95 v2 model.

The original experiments are read-only. Candidate classifiers are trained under
the same temporal protocol, while the expensive normal/spike quantity experts
remain frozen. Every derived artifact is written to a dedicated analysis run.
"""

from __future__ import annotations

import gc
import json
import platform
import warnings
from copy import deepcopy
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from src.analysis.stage1_stage2_adaptive_comparison import (
    dataframe_to_markdown,
    paired_moving_block_bootstrap,
)
from src.evaluation.calibration import select_event_threshold
from src.evaluation.metrics import classification_metrics, regression_metrics
from src.features.company_week_dataset import CompanyWeekDatasetBuilder
from src.models.model_registry import create_model
from src.utils.config import ConfigLoader


CLASSIFICATION_METRICS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "brier_score",
    "log_loss",
)


class HierarchicalP95SpikeLabeler:
    """Causal P95 labeler matching ``SpikeUpliftHurdleModel`` semantics."""

    def __init__(
        self,
        *,
        quantile: float = 0.95,
        minimum_quantity: float = 10.0,
        minimum_positive_rows: int = 100,
        group_levels: list[list[str]] | None = None,
    ):
        self.quantile = float(quantile)
        self.minimum_quantity = float(minimum_quantity)
        self.minimum_positive_rows = int(minimum_positive_rows)
        self.group_levels = group_levels or [
            ["company_name", "buycat_name"],
            ["buycat_name"],
            ["company_name"],
        ]

    def fit(self, frame: pd.DataFrame, target) -> "HierarchicalP95SpikeLabeler":
        values = np.asarray(target, dtype=float).reshape(-1)
        if len(frame) != len(values):
            raise ValueError("Spike label frame and target lengths differ")
        positive = values > 0
        if not positive.any():
            raise ValueError("Spike labeler requires positive target rows")
        self.global_threshold_ = max(
            float(np.quantile(values[positive], self.quantile)),
            self.minimum_quantity,
        )
        positive_frame = frame.loc[positive].copy()
        positive_frame["__target__"] = values[positive]
        self.maps_: list[tuple[list[str], dict[tuple[str, ...], float]]] = []
        rows = [
            {
                "level": "global",
                "group": "__GLOBAL__",
                "positive_rows": int(positive.sum()),
                "threshold": self.global_threshold_,
            }
        ]
        for level in self.group_levels:
            mapping: dict[tuple[str, ...], float] = {}
            grouped = positive_frame.groupby(level, observed=True, dropna=False)[
                "__target__"
            ]
            for key, group_values in grouped:
                if len(group_values) < self.minimum_positive_rows:
                    continue
                normalized = self._normalize_key(key)
                threshold = max(
                    float(np.quantile(group_values.to_numpy(float), self.quantile)),
                    self.minimum_quantity,
                )
                mapping[normalized] = threshold
                rows.append(
                    {
                        "level": "+".join(level),
                        "group": "|".join(normalized),
                        "positive_rows": len(group_values),
                        "threshold": threshold,
                    }
                )
            self.maps_.append((level, mapping))
        self.threshold_table_ = pd.DataFrame(rows)
        return self

    def thresholds(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "maps_"):
            raise RuntimeError("Spike labeler must be fitted first")
        thresholds = np.full(len(frame), self.global_threshold_, dtype=float)
        assigned = np.zeros(len(frame), dtype=bool)
        for level, mapping in self.maps_:
            keys = self._row_keys(frame, level)
            for index, key in enumerate(keys):
                if not assigned[index] and key in mapping:
                    thresholds[index] = mapping[key]
                    assigned[index] = True
        return thresholds

    def labels(self, frame: pd.DataFrame, target) -> np.ndarray:
        values = np.asarray(target, dtype=float).reshape(-1)
        return ((values > 0) & (values >= self.thresholds(frame))).astype("int8")

    @staticmethod
    def _normalize_key(key) -> tuple[str, ...]:
        values = key if isinstance(key, tuple) else (key,)
        return tuple("__MISSING__" if pd.isna(value) else str(value) for value in values)

    @classmethod
    def _row_keys(
        cls, frame: pd.DataFrame, level: list[str]
    ) -> list[tuple[str, ...]]:
        return [
            cls._normalize_key(values)
            for values in frame[level].itertuples(index=False, name=None)
        ]


class SafeFrozenLightGBMPredictor:
    """Reload a pickled LightGBM booster through its stable text format."""

    def __init__(self, wrapper):
        import lightgbm as lgb

        self.wrapper = wrapper
        best_iteration = getattr(wrapper.model, "best_iteration_", None)
        model_text = wrapper.model.booster_.model_to_string(
            num_iteration=(
                int(best_iteration)
                if best_iteration is not None and int(best_iteration) > 0
                else None
            )
        )
        self.booster = lgb.Booster(model_str=model_text)

    def predict(self, frame: pd.DataFrame, batch_size: int = 50_000) -> np.ndarray:
        output = []
        for start in range(0, len(frame), batch_size):
            piece = frame.iloc[start : start + batch_size]
            encoded = self.wrapper.preprocessor.transform(
                self.wrapper._select_features(piece)
            )
            output.append(np.asarray(self.booster.predict(encoded), dtype=float))
        return np.concatenate(output)


def probability_classification_metrics(
    labels, probability, threshold: float
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int).reshape(-1)
    probability = np.clip(np.asarray(probability, dtype=float).reshape(-1), 0.0, 1.0)
    predicted = (probability >= threshold).astype("int8")
    result = classification_metrics(labels, predicted, probability)
    result["brier_score"] = float(brier_score_loss(labels, probability))
    result["log_loss"] = float(
        log_loss(labels, np.clip(probability, 1e-7, 1.0 - 1e-7), labels=[0, 1])
    )
    return result


def combine_p95_point_forecast(
    occurrence_probability,
    spike_probability,
    normal_quantity,
    spike_quantity,
    occurrence_threshold: float,
    maximum_prediction: float = 20_000.0,
) -> np.ndarray:
    occurrence = np.clip(np.asarray(occurrence_probability, dtype=float), 0.0, 1.0)
    spike = np.clip(np.asarray(spike_probability, dtype=float), 0.0, 1.0)
    normal = np.asarray(normal_quantity, dtype=float)
    spike_amount = np.asarray(spike_quantity, dtype=float)
    lengths = {len(occurrence), len(spike), len(normal), len(spike_amount)}
    if len(lengths) != 1:
        raise ValueError("P95 point components must have equal lengths")
    conditional = (1.0 - spike) * normal + spike * spike_amount
    conditional = np.clip(conditional, 0.0, maximum_prediction)
    return np.where(occurrence >= occurrence_threshold, conditional, 0.0)


class P95ClassifierAblation:
    """Run classifier CV and frozen-quantity end-to-end combinations."""

    def __init__(self, config: dict[str, Any], project_root: str | Path = "."):
        self.config = deepcopy(config)
        self.project_root = Path(project_root).resolve()
        self.target = str(self.config.get("target", "target_next_week_qty"))
        self.date_column = str(self.config.get("date_column", "week_start_date"))
        self.sku_column = str(self.config.get("sku_column", "sku"))
        self.company_column = str(self.config.get("company_column", "company_name"))
        self.evaluate_test = bool(self.config.get("evaluate_test", False))
        self.source_root = self._resolve(self.config["source_artifact_root"])

    def run(self) -> Path:
        started = perf_counter()
        output = self._create_output_dir()
        print(f"[ablation] output={output}", flush=True)
        data = self._load_data()
        frozen_validation, frozen_final = self._load_frozen_models()
        candidate_configs = self._resolved_candidate_configs(frozen_validation)
        self._write_json(candidate_configs, output / "resolved_candidate_configs.json")

        labelers, label_audit = self._prepare_labelers(
            data, frozen_validation, frozen_final
        )
        label_audit.to_csv(output / "spike_label_audit.csv", index=False)
        if not label_audit["passed"].all():
            raise RuntimeError("P95 spike label audit failed")
        # Do not keep legacy pickled LightGBM boosters alive while fitting new
        # LightGBM 4.7 estimators. They are reloaded after all candidate fits.
        del frozen_validation, frozen_final
        gc.collect()

        cv_rows = self._run_classifier_cv(
            data, candidate_configs, output / "classifier_cv"
        )
        cv_table = pd.DataFrame(cv_rows)
        cv_table.to_csv(output / "classifier_cv_fold_metrics.csv", index=False)
        cv_summary = self._classifier_cv_summary(cv_table)
        cv_summary.to_csv(output / "classifier_cv_summary.csv", index=False)

        final_rows, candidate_probabilities = self._run_validation_and_refit(
            data,
            labelers,
            candidate_configs,
            output / "classifier_final",
        )
        final_table = pd.DataFrame(final_rows)
        frozen_validation, frozen_final = self._load_frozen_models()

        frozen_components: dict[str, dict[str, np.ndarray]] = {}
        source_audit_rows = []
        for split, model in (
            ("validation", frozen_validation),
            ("test", frozen_final),
        ):
            if split == "test" and not self.evaluate_test:
                continue
            frame = data["valid" if split == "validation" else "test"]
            print(f"[ablation] frozen quantity components: {split}", flush=True)
            components = self._frozen_components(model, frame)
            frozen_components[split] = components
            source_prediction = self._source_prediction(split, frame)
            audit = self._audit_source_reconstruction(
                split, frame, source_prediction, components
            )
            source_audit_rows.append(audit)
            if not audit["passed"]:
                raise RuntimeError(
                    f"Frozen P95 source reconstruction failed for {split}: {audit}"
                )
            frozen_labels = (
                (frame[self.target].to_numpy(float) > 0).astype("int8")
                if split == "validation"
                else (frame[self.target].to_numpy(float) > 0).astype("int8")
            )
            final_rows.append(
                self._classifier_metric_row(
                    task="occurrence",
                    candidate="original_frozen",
                    split=split,
                    fold=None,
                    labels=frozen_labels,
                    probability=components["occurrence_probability"],
                    threshold=float(model.threshold),
                    fit_seconds=0.0,
                    predict_seconds=np.nan,
                )
            )
            positive = frame[self.target].to_numpy(float) > 0
            spike_labels = labelers[
                "validation" if split == "validation" else "test"
            ].labels(frame, frame[self.target].to_numpy(float))[positive]
            final_rows.append(
                self._classifier_metric_row(
                    task="spike",
                    candidate="original_frozen",
                    split=split,
                    fold=None,
                    labels=spike_labels,
                    probability=components["spike_probability"][positive],
                    threshold=float(model.spike_probability_threshold),
                    fit_seconds=0.0,
                    predict_seconds=np.nan,
                )
            )
        final_table = pd.DataFrame(final_rows)
        final_table.to_csv(
            output / "classifier_validation_test_metrics.csv", index=False
        )
        source_audit = pd.DataFrame(source_audit_rows)
        source_audit.to_csv(output / "source_reconstruction_audit.csv", index=False)

        combination_rows, prediction_paths = self._build_stage1_combinations(
            data,
            frozen_components,
            candidate_probabilities,
            output / "stage1_combinations",
        )
        combinations = pd.DataFrame(combination_rows)
        combinations.to_csv(output / "stage1_combination_metrics.csv", index=False)

        stage2_rows, company_frames = self._run_stage2_combinations(
            prediction_paths, output / "stage2_company_week"
        )
        stage2 = pd.DataFrame(stage2_rows)
        stage2.to_csv(output / "stage2_combination_metrics.csv", index=False)
        component_effects = self._component_effects(stage2)
        component_effects.to_csv(output / "component_effects.csv", index=False)

        bootstrap = self._bootstrap_best(stage2, company_frames)
        bootstrap.to_csv(output / "paired_bootstrap.csv", index=False)
        decision = self._decision(cv_summary, stage2, bootstrap)
        self._write_json(decision, output / "selection_decision.json")
        self._make_plots(output, cv_summary, stage2)
        self._write_report(
            output,
            cv_summary,
            final_table,
            stage2,
            component_effects,
            bootstrap,
            decision,
        )
        self._write_metadata(output, started, data, decision)
        (output.parent / "LATEST.txt").write_text(str(output) + "\n", encoding="utf-8")
        print(f"[ablation] complete={output}", flush=True)
        return output

    def _load_data(self) -> dict[str, pd.DataFrame]:
        output = {}
        for split, supplied in self.config["data"].items():
            frame = pd.read_parquet(self._resolve(supplied))
            frame[self.date_column] = pd.to_datetime(frame[self.date_column])
            output[split] = frame
        return output

    def _load_frozen_models(self):
        with warnings.catch_warnings():
            warnings.simplefilter("default")
            validation = joblib.load(self.source_root / "validation_model.joblib")
            final = joblib.load(self.source_root / "final_model.joblib")
        return validation, final

    def _resolved_candidate_configs(self, frozen_validation) -> dict[str, Any]:
        occurrence_features = list(
            frozen_validation.occurrence_classifier.config["feature_columns"]
        )
        occurrence_categoricals = list(
            frozen_validation.occurrence_classifier.config.get(
                "categorical_columns", []
            )
        )
        spike_features = list(frozen_validation.spike_classifier.config["feature_columns"])
        spike_categoricals = list(
            frozen_validation.spike_classifier.config.get("categorical_columns", [])
        )

        lightgbm_hurdle = ConfigLoader.load(
            self._resolve(self.config["candidate_sources"]["lightgbm_config"])
        )
        xgboost_hurdle = ConfigLoader.load(
            self._resolve(self.config["candidate_sources"]["xgboost_config"])
        )
        lightgbm_config = deepcopy(lightgbm_hurdle["classifier"])
        xgboost_config = deepcopy(xgboost_hurdle["classifier"])
        self._apply_best_params(
            lightgbm_config,
            self._resolve(self.config["candidate_sources"]["lightgbm_best_params"]),
            "classifier.",
        )
        self._apply_best_params(
            xgboost_config,
            self._resolve(self.config["candidate_sources"]["xgboost_best_params"]),
            "classifier.",
        )

        occurrence_lgb = deepcopy(lightgbm_config)
        occurrence_lgb["feature_columns"] = occurrence_features
        occurrence_lgb["categorical_columns"] = occurrence_categoricals
        occurrence_lgb["params"]["n_jobs"] = 1
        occurrence_xgb = deepcopy(xgboost_config)
        occurrence_xgb["feature_columns"] = occurrence_features
        occurrence_xgb["params"]["n_jobs"] = 1

        spike_lgb = deepcopy(frozen_validation.spike_classifier.config)
        spike_lgb["params"]["n_jobs"] = 1
        spike_xgb = deepcopy(xgboost_config)
        spike_xgb["feature_columns"] = spike_features
        spike_xgb["params"]["scale_pos_weight"] = 1.0
        spike_xgb["params"]["random_state"] = 143
        spike_xgb["params"]["eval_metric"] = "aucpr"
        spike_xgb["params"]["n_jobs"] = 1

        spike_catboost = {
            "task": "classification",
            "feature_columns": spike_features,
            "params": {
                "loss_function": "Logloss",
                "eval_metric": "AUC",
                "iterations": 600,
                "learning_rate": 0.03,
                "depth": 6,
                "l2_leaf_reg": 5.0,
                "random_seed": 144,
                "thread_count": 1,
                "verbose": False,
                "allow_writing_files": False,
                "od_type": "Iter",
                "od_wait": 75,
            },
        }
        spike_tabnet = deepcopy(frozen_validation.occurrence_classifier.config)
        spike_tabnet["feature_columns"] = spike_features
        spike_tabnet["categorical_columns"] = spike_categoricals
        spike_tabnet["params"]["seed"] = 145
        spike_tabnet["fit_params"].pop("weights", None)

        return {
            "occurrence": {
                "lightgbm": {"model": "lightgbm", "config": occurrence_lgb},
                "xgboost": {"model": "xgboost", "config": occurrence_xgb},
                "tabnet": {
                    "model": "tabnet",
                    "config": deepcopy(frozen_validation.occurrence_classifier.config),
                },
            },
            "spike": {
                "lightgbm": {"model": "lightgbm", "config": spike_lgb},
                "xgboost": {"model": "xgboost", "config": spike_xgb},
                "catboost": {"model": "catboost", "config": spike_catboost},
                "tabnet": {"model": "tabnet", "config": spike_tabnet},
            },
        }

    def _prepare_labelers(self, data, frozen_validation, frozen_final):
        settings = {
            "quantile": float(frozen_validation.spike_quantile),
            "minimum_quantity": float(frozen_validation.minimum_spike_quantity),
            "minimum_positive_rows": int(frozen_validation.min_group_positive_rows),
            "group_levels": deepcopy(frozen_validation.spike_group_levels),
        }
        validation = HierarchicalP95SpikeLabeler(**settings).fit(
            data["train"], data["train"][self.target]
        )
        combined = pd.concat([data["train"], data["valid"]], ignore_index=True)
        test = HierarchicalP95SpikeLabeler(**settings).fit(
            combined, combined[self.target]
        )
        rows = []
        for split, frame, labeler, model in (
            ("validation", data["valid"], validation, frozen_validation),
            ("test", data["test"], test, frozen_final),
        ):
            recreated = labeler.thresholds(frame)
            frozen = model._row_spike_thresholds(frame)
            difference = float(np.max(np.abs(recreated - frozen)))
            rows.append(
                {
                    "split": split,
                    "rows": len(frame),
                    "maximum_threshold_difference": difference,
                    "passed": difference <= 1e-12,
                }
            )
        return {"validation": validation, "test": test}, pd.DataFrame(rows)

    def _run_classifier_cv(self, data, candidate_configs, destination: Path):
        destination.mkdir(parents=True, exist_ok=True)
        calendar = pd.read_csv(self._resolve(self.config["cv_calendar"]))
        train = data["train"]
        dates = train[self.date_column]
        rows = []
        for task, candidate, specification in self._candidate_schedule(
            candidate_configs
        ):
                candidate_dir = destination / task / candidate
                saved_oof = candidate_dir / "oof_predictions.parquet"
                if saved_oof.exists():
                    print(
                        f"[ablation] resume CV task={task} model={candidate}",
                        flush=True,
                    )
                    rows.extend(
                        self._resume_cv_metrics(
                            task, candidate, saved_oof, candidate_dir, calendar
                        )
                    )
                    continue
                prediction_tables = []
                for calendar_row in calendar.itertuples(index=False):
                    fold = int(calendar_row.fold)
                    train_mask = (dates >= pd.Timestamp(calendar_row.train_start)) & (
                        dates <= pd.Timestamp(calendar_row.train_end)
                    )
                    valid_mask = (
                        dates >= pd.Timestamp(calendar_row.validation_start)
                    ) & (dates <= pd.Timestamp(calendar_row.validation_end))
                    train_frame = train.loc[train_mask]
                    valid_frame = train.loc[valid_mask]
                    if task == "occurrence":
                        fit_train = train_frame
                        fit_valid = valid_frame
                        train_labels = (fit_train[self.target] > 0).astype("int8")
                        valid_labels = (fit_valid[self.target] > 0).astype("int8")
                    else:
                        labeler = self._new_labeler().fit(
                            train_frame, train_frame[self.target]
                        )
                        train_positive = train_frame[self.target].to_numpy(float) > 0
                        valid_positive = valid_frame[self.target].to_numpy(float) > 0
                        all_train_labels = labeler.labels(
                            train_frame, train_frame[self.target]
                        )
                        all_valid_labels = labeler.labels(
                            valid_frame, valid_frame[self.target]
                        )
                        fit_train = train_frame.loc[train_positive]
                        fit_valid = valid_frame.loc[valid_positive]
                        train_labels = all_train_labels[train_positive]
                        valid_labels = all_valid_labels[valid_positive]
                    print(
                        f"[ablation] CV task={task} model={candidate} fold={fold}",
                        flush=True,
                    )
                    model = create_model(
                        specification["model"], deepcopy(specification["config"])
                    )
                    fit_started = perf_counter()
                    model.fit(
                        fit_train,
                        train_labels,
                        fit_valid,
                        valid_labels,
                    )
                    fit_seconds = perf_counter() - fit_started
                    predict_started = perf_counter()
                    probability = np.clip(
                        model.predict_positive_probability(fit_valid), 0.0, 1.0
                    )
                    predict_seconds = perf_counter() - predict_started
                    threshold, threshold_table = self._select_threshold(
                        task, valid_labels, probability
                    )
                    fold_dir = destination / task / candidate / f"fold_{fold:02d}"
                    fold_dir.mkdir(parents=True, exist_ok=True)
                    model.save(fold_dir / "model.joblib")
                    threshold_table.to_csv(
                        fold_dir / "threshold_optimization.csv", index=False
                    )
                    row = self._classifier_metric_row(
                        task=task,
                        candidate=candidate,
                        split="cv",
                        fold=fold,
                        labels=valid_labels,
                        probability=probability,
                        threshold=threshold,
                        fit_seconds=fit_seconds,
                        predict_seconds=predict_seconds,
                    )
                    row.update(
                        {
                            "train_start": calendar_row.train_start,
                            "train_end": calendar_row.train_end,
                            "validation_start": calendar_row.validation_start,
                            "validation_end": calendar_row.validation_end,
                        }
                    )
                    rows.append(row)
                    self._write_json(row, fold_dir / "fold_metrics.json")
                    prediction_tables.append(
                        pd.DataFrame(
                            {
                                "fold": fold,
                                self.date_column: fit_valid[self.date_column].to_numpy(),
                                "label": np.asarray(valid_labels, dtype="int8"),
                                "probability": probability,
                                "predicted": (probability >= threshold).astype("int8"),
                            }
                        )
                    )
                    del model
                    gc.collect()
                candidate_dir.mkdir(parents=True, exist_ok=True)
                pd.concat(prediction_tables, ignore_index=True).to_parquet(
                    saved_oof, index=False
                )
        return rows

    def _run_validation_and_refit(
        self, data, labelers, candidate_configs, destination: Path
    ):
        destination.mkdir(parents=True, exist_ok=True)
        rows = []
        probabilities: dict[str, dict[str, dict[str, Any]]] = {
            "validation": {"occurrence": {}, "spike": {}},
            "test": {"occurrence": {}, "spike": {}},
        }
        train = data["train"]
        valid = data["valid"]
        test = data["test"]
        for task, candidate, specification in self._candidate_schedule(
            candidate_configs
        ):
            if task == "occurrence":
                fit_train = train
                fit_valid = valid
                train_labels = (train[self.target] > 0).astype("int8")
                valid_labels = (valid[self.target] > 0).astype("int8")
                combined = pd.concat([train, valid], ignore_index=True)
                combined_labels = (combined[self.target] > 0).astype("int8")
                test_eval = test
                test_labels = (test[self.target] > 0).astype("int8")
            else:
                train_positive = train[self.target].to_numpy(float) > 0
                valid_positive = valid[self.target].to_numpy(float) > 0
                fit_train = train.loc[train_positive]
                fit_valid = valid.loc[valid_positive]
                train_labels = labelers["validation"].labels(
                    train, train[self.target]
                )[train_positive]
                valid_labels = labelers["validation"].labels(
                    valid, valid[self.target]
                )[valid_positive]
                combined_all = pd.concat([train, valid], ignore_index=True)
                combined_positive = combined_all[self.target].to_numpy(float) > 0
                combined = combined_all.loc[combined_positive]
                combined_labels = labelers["test"].labels(
                    combined_all, combined_all[self.target]
                )[combined_positive]
                test_positive = test[self.target].to_numpy(float) > 0
                test_eval = test.loc[test_positive]
                test_labels = labelers["test"].labels(
                    test, test[self.target]
                )[test_positive]

            print(
                f"[ablation] validation/refit task={task} model={candidate}",
                flush=True,
            )
            model = create_model(
                specification["model"], deepcopy(specification["config"])
            )
            fit_started = perf_counter()
            model.fit(fit_train, train_labels, fit_valid, valid_labels)
            fit_seconds = perf_counter() - fit_started
            predict_started = perf_counter()
            valid_forecast_probability = np.clip(
                model.predict_positive_probability(valid), 0.0, 1.0
            )
            valid_probability = (
                valid_forecast_probability
                if task == "occurrence"
                else valid_forecast_probability[valid_positive]
            )
            valid_predict_seconds = perf_counter() - predict_started
            threshold, threshold_table = self._select_threshold(
                task, valid_labels, valid_probability
            )
            model_dir = destination / task / candidate
            model_dir.mkdir(parents=True, exist_ok=True)
            model.save(model_dir / "validation_model.joblib")
            threshold_table.to_csv(
                model_dir / "threshold_optimization.csv", index=False
            )
            rows.append(
                self._classifier_metric_row(
                    task=task,
                    candidate=candidate,
                    split="validation",
                    fold=None,
                    labels=valid_labels,
                    probability=valid_probability,
                    threshold=threshold,
                    fit_seconds=fit_seconds,
                    predict_seconds=valid_predict_seconds,
                )
            )
            probabilities["validation"][task][candidate] = {
                "probability": valid_probability,
                "forecast_probability": valid_forecast_probability,
                "threshold": threshold,
            }
            pd.DataFrame(
                {
                    self.date_column: fit_valid[self.date_column].to_numpy(),
                    "label": np.asarray(valid_labels, dtype="int8"),
                    "probability": valid_probability,
                    "predicted": (valid_probability >= threshold).astype("int8"),
                }
            ).to_parquet(model_dir / "validation_predictions.parquet", index=False)

            refit_config = model.get_refit_config()
            if specification["model"] == "catboost":
                refit_config.get("params", {}).pop("od_type", None)
                refit_config.get("params", {}).pop("od_wait", None)
            refit = create_model(specification["model"], refit_config)
            refit_started = perf_counter()
            refit.fit(combined, combined_labels)
            refit_seconds = perf_counter() - refit_started
            refit.save(model_dir / "final_model.joblib")
            if self.evaluate_test:
                test_predict_started = perf_counter()
                test_forecast_probability = np.clip(
                    refit.predict_positive_probability(test), 0.0, 1.0
                )
                test_probability = (
                    test_forecast_probability
                    if task == "occurrence"
                    else test_forecast_probability[test_positive]
                )
                test_predict_seconds = perf_counter() - test_predict_started
                rows.append(
                    self._classifier_metric_row(
                        task=task,
                        candidate=candidate,
                        split="test",
                        fold=None,
                        labels=test_labels,
                        probability=test_probability,
                        threshold=threshold,
                        fit_seconds=refit_seconds,
                        predict_seconds=test_predict_seconds,
                    )
                )
                probabilities["test"][task][candidate] = {
                    "probability": test_probability,
                    "forecast_probability": test_forecast_probability,
                    "threshold": threshold,
                    "positive_mask": (
                        None
                        if task == "occurrence"
                        else test[self.target].to_numpy(float) > 0
                    ),
                }
                pd.DataFrame(
                    {
                        self.date_column: test_eval[self.date_column].to_numpy(),
                        "label": np.asarray(test_labels, dtype="int8"),
                        "probability": test_probability,
                        "predicted": (test_probability >= threshold).astype("int8"),
                    }
                ).to_parquet(model_dir / "test_predictions.parquet", index=False)
            del model, refit
            gc.collect()
        return rows, probabilities

    @staticmethod
    def _candidate_schedule(candidate_configs):
        """Fit all tree models before importing/training TabNet networks."""

        order = [
            ("occurrence", "lightgbm"),
            ("occurrence", "xgboost"),
            ("spike", "lightgbm"),
            ("spike", "xgboost"),
            ("spike", "catboost"),
            ("occurrence", "tabnet"),
            ("spike", "tabnet"),
        ]
        return [
            (task, candidate, candidate_configs[task][candidate])
            for task, candidate in order
        ]

    def _resume_cv_metrics(
        self, task, candidate, oof_path: Path, candidate_dir: Path, calendar
    ):
        predictions = pd.read_parquet(oof_path)
        rows = []
        for calendar_row in calendar.itertuples(index=False):
            fold = int(calendar_row.fold)
            fold_dir = candidate_dir / f"fold_{fold:02d}"
            saved_metrics = fold_dir / "fold_metrics.json"
            if saved_metrics.exists():
                rows.append(json.loads(saved_metrics.read_text(encoding="utf-8")))
                continue
            subset = predictions.loc[predictions["fold"].astype(int) == fold]
            threshold_table = pd.read_csv(
                fold_dir / "threshold_optimization.csv"
            )
            threshold = float(
                threshold_table.loc[
                    threshold_table["selection_score"].idxmax(), "threshold"
                ]
            )
            row = self._classifier_metric_row(
                task=task,
                candidate=candidate,
                split="cv",
                fold=fold,
                labels=subset["label"],
                probability=subset["probability"],
                threshold=threshold,
                fit_seconds=np.nan,
                predict_seconds=np.nan,
            )
            row.update(
                {
                    "train_start": calendar_row.train_start,
                    "train_end": calendar_row.train_end,
                    "validation_start": calendar_row.validation_start,
                    "validation_end": calendar_row.validation_end,
                }
            )
            self._write_json(row, saved_metrics)
            rows.append(row)
        return rows

    def _frozen_components(self, model, frame: pd.DataFrame):
        occurrence = self._batched_model_probability(model.occurrence_classifier, frame)
        spike_probability = SafeFrozenLightGBMPredictor(model.spike_classifier).predict(
            frame
        )
        normal_lgb = SafeFrozenLightGBMPredictor(
            model.normal_regressors["lightgbm"]
        ).predict(frame)
        spike_lgb = SafeFrozenLightGBMPredictor(
            model.spike_regressors["lightgbm"]
        ).predict(frame)
        ft = model.spike_regressors["fttransformer"]
        if not hasattr(ft, "response_link"):
            ft.response_link = ft.config.get("response_link", "exp")
        spike_ft = self._batched_model_prediction(ft, frame)
        normal = np.zeros(len(frame), dtype=float)
        for name, weight in model.normal_weights_.items():
            if float(weight) == 0.0:
                continue
            if name != "lightgbm":
                raise ValueError(f"Unsupported nonzero frozen normal expert: {name}")
            normal += float(weight) * normal_lgb
        spike = np.zeros(len(frame), dtype=float)
        for name, weight in model.spike_weights_.items():
            if name == "lightgbm":
                spike += float(weight) * spike_lgb
            elif name == "fttransformer":
                spike += float(weight) * spike_ft
            elif float(weight) != 0.0:
                raise ValueError(f"Unsupported frozen spike expert: {name}")
        maximum = float(model.config.get("max_prediction", 20_000.0))
        normal = np.clip(normal, 0.0, maximum)
        spike = np.clip(spike, 0.0, maximum)
        point = combine_p95_point_forecast(
            occurrence,
            spike_probability,
            normal,
            spike,
            float(model.threshold),
            maximum,
        )
        return {
            "occurrence_probability": occurrence,
            "spike_probability": spike_probability,
            "normal_quantity": normal,
            "spike_quantity": spike,
            "point": point,
            "occurrence_threshold": float(model.threshold),
            "spike_threshold": float(model.spike_probability_threshold),
        }

    def _source_prediction(self, split: str, raw: pd.DataFrame) -> pd.DataFrame:
        path = self.source_root / split / f"{split}_predictions.parquet"
        prediction = pd.read_parquet(path).copy()
        prediction[self.date_column] = pd.to_datetime(prediction[self.date_column])
        if len(prediction) != len(raw):
            raise ValueError(f"Source {split} prediction row count differs")
        if not np.array_equal(
            prediction[self.date_column].to_numpy(), raw[self.date_column].to_numpy()
        ):
            raise ValueError(f"Source {split} prediction order differs")
        if not np.allclose(prediction["actual"], raw[self.target]):
            raise ValueError(f"Source {split} targets differ")
        for column in (self.sku_column, self.company_column, "buycat_name"):
            if column not in prediction:
                prediction[column] = raw[column].to_numpy()
        return prediction

    def _audit_source_reconstruction(self, split, raw, source, components):
        recreated = components["point"]
        saved = source["prediction"].to_numpy(float)
        difference = np.abs(recreated - saved)
        tolerance = float(self.config.get("source_reconstruction_tolerance", 1e-6))
        return {
            "split": split,
            "rows": len(raw),
            "saved_wmape": regression_metrics(raw[self.target], saved)["wmape"],
            "recreated_wmape": regression_metrics(raw[self.target], recreated)["wmape"],
            "maximum_absolute_prediction_difference": float(difference.max()),
            "mean_absolute_prediction_difference": float(difference.mean()),
            "tolerance": tolerance,
            "passed": bool(float(difference.max()) <= tolerance),
        }

    def _build_stage1_combinations(
        self, data, components, probabilities, destination: Path
    ):
        destination.mkdir(parents=True, exist_ok=True)
        rows = []
        paths: dict[str, dict[str, Path]] = {}
        occurrence_candidates = list(probabilities["validation"]["occurrence"])
        spike_candidates = list(probabilities["validation"]["spike"])
        combinations = [
            (occurrence, spike)
            for occurrence in occurrence_candidates
            for spike in spike_candidates
        ]
        combinations.append(("original", "frozen"))
        for occurrence, spike in combinations:
            label = (
                "original_frozen"
                if occurrence == "original"
                else f"occ_{occurrence}__spike_{spike}"
            )
            paths[label] = {}
            for split in ("validation", "test"):
                if split == "test" and not self.evaluate_test:
                    continue
                raw = data["valid" if split == "validation" else "test"]
                base = components[split]
                if label == "original_frozen":
                    point = base["point"]
                    occurrence_probability = base["occurrence_probability"]
                    spike_probability = base["spike_probability"]
                    occurrence_threshold = base["occurrence_threshold"]
                else:
                    occurrence_payload = probabilities[split]["occurrence"][occurrence]
                    spike_payload = probabilities[split]["spike"][spike]
                    occurrence_probability = occurrence_payload[
                        "forecast_probability"
                    ]
                    # Spike classifiers are fitted only on positive rows but score
                    # every row at forecast time for the soft regime mixture.
                    spike_probability = spike_payload["forecast_probability"]
                    occurrence_threshold = float(occurrence_payload["threshold"])
                    point = combine_p95_point_forecast(
                        occurrence_probability,
                        spike_probability,
                        base["normal_quantity"],
                        base["spike_quantity"],
                        occurrence_threshold,
                        float(self.config.get("maximum_prediction", 20_000.0)),
                    )
                metric = {
                    "combination": label,
                    "occurrence_classifier": occurrence,
                    "spike_classifier": spike,
                    "split": split,
                    "rows": len(raw),
                    "occurrence_threshold": occurrence_threshold,
                    **regression_metrics(raw[self.target], point),
                }
                rows.append(metric)
                source = self._source_prediction(split, raw)
                source["prediction"] = point
                source["positive_probability"] = occurrence_probability
                source["spike_probability"] = spike_probability
                split_dir = destination / label
                split_dir.mkdir(parents=True, exist_ok=True)
                path = split_dir / f"{split}_predictions.parquet"
                source.to_parquet(path, index=False)
                paths[label][split] = path
                gc.collect()
        return rows, paths

    def _run_stage2_combinations(self, prediction_paths, destination: Path):
        rows = []
        frames = {}
        source_oof = str(self.source_root / "cv" / "fold_*" / "fold_*_predictions.parquet")
        for label, paths in prediction_paths.items():
            print(f"[ablation] Stage-2 combination={label}", flush=True)
            settings = {
                "stage1_artifacts": {
                    "root": str(self.project_root),
                    "train_oof_glob": source_oof,
                    "validation": str(paths["validation"]),
                    "test": str(paths.get("test", paths["validation"])),
                },
                "raw_data": {
                    key: str(self._resolve(value))
                    for key, value in self.config["data"].items()
                },
                "output_dir": str(destination / label),
                "date_column": self.date_column,
                "sku_column": self.sku_column,
                "company_column": self.company_column,
                "target": self.target,
                **deepcopy(self.config.get("adaptive", {})),
            }
            built = CompanyWeekDatasetBuilder(
                settings, project_root=self.project_root
            ).build()
            frames[label] = {}
            for split in ("validation", "test"):
                if split == "test" and not self.evaluate_test:
                    continue
                frame = pd.read_parquet(
                    built["valid" if split == "validation" else "test"]
                )
                frames[label][split] = frame
                occurrence, spike = self._combination_parts(label)
                for forecast, column in (
                    ("bottom_up", "bottom_up_point"),
                    ("adaptive", "adaptive_bottom_up_point"),
                ):
                    rows.append(
                        {
                            "combination": label,
                            "occurrence_classifier": occurrence,
                            "spike_classifier": spike,
                            "split": split,
                            "forecast": forecast,
                            "rows": len(frame),
                            **regression_metrics(frame[self.target], frame[column]),
                        }
                    )
        return rows, frames

    def _component_effects(self, stage2: pd.DataFrame) -> pd.DataFrame:
        candidates = stage2.loc[
            (stage2["combination"] != "original_frozen")
            & (stage2["forecast"] == "adaptive")
        ]
        rows = []
        for split in candidates["split"].unique():
            subset = candidates.loc[candidates["split"] == split]
            for task, column in (
                ("occurrence", "occurrence_classifier"),
                ("spike", "spike_classifier"),
            ):
                for candidate, group in subset.groupby(column, sort=True):
                    rows.append(
                        {
                            "split": split,
                            "task": task,
                            "candidate": candidate,
                            "mean_adaptive_wmape_across_other_classifier": group[
                                "wmape"
                            ].mean(),
                            "std_adaptive_wmape_across_other_classifier": group[
                                "wmape"
                            ].std(ddof=1),
                            "combinations": len(group),
                        }
                    )
        return pd.DataFrame(rows)

    def _bootstrap_best(self, stage2, company_frames):
        valid = stage2.loc[
            (stage2["split"] == "validation")
            & (stage2["forecast"] == "adaptive")
            & (stage2["combination"] != "original_frozen")
        ]
        best = str(valid.sort_values("wmape").iloc[0]["combination"])
        rows = []
        for index, split in enumerate(
            ["validation"] + (["test"] if self.evaluate_test else [])
        ):
            reference = company_frames["original_frozen"][split]
            challenger = company_frames[best][split]
            keys = [self.company_column, self.date_column]
            aligned = reference[
                [*keys, self.target, "adaptive_bottom_up_point"]
            ].rename(
                columns={
                    self.target: "actual",
                    "adaptive_bottom_up_point": "reference_prediction",
                }
            ).merge(
                challenger[[*keys, self.target, "adaptive_bottom_up_point"]].rename(
                    columns={
                        self.target: "challenger_actual",
                        "adaptive_bottom_up_point": "challenger_prediction",
                    }
                ),
                on=keys,
                validate="one_to_one",
            )
            if not np.allclose(aligned["actual"], aligned["challenger_actual"]):
                raise ValueError("Company targets differ during bootstrap")
            result = paired_moving_block_bootstrap(
                aligned["actual"],
                aligned["reference_prediction"],
                aligned["challenger_prediction"],
                aligned[self.date_column],
                iterations=int(self.config.get("bootstrap_iterations", 5000)),
                block_weeks=int(self.config.get("bootstrap_block_weeks", 4)),
                random_seed=int(self.config.get("random_seed", 42)) + index,
            )
            rows.append(
                {
                    "split": split,
                    "reference": "original_frozen",
                    "challenger": best,
                    **result,
                }
            )
        return pd.DataFrame(rows)

    def _decision(self, cv_summary, stage2, bootstrap):
        validation = stage2.loc[
            (stage2["split"] == "validation")
            & (stage2["forecast"] == "adaptive")
        ].sort_values("wmape")
        best = validation.loc[
            validation["combination"] != "original_frozen"
        ].iloc[0]
        original = validation.loc[
            validation["combination"] == "original_frozen"
        ].iloc[0]
        paired = bootstrap.loc[bootstrap["split"] == "validation"].iloc[0]
        occurrence_cv = cv_summary.loc[cv_summary["task"] == "occurrence"].sort_values(
            ["pr_auc_mean", "f1_mean"], ascending=False
        )
        spike_cv = cv_summary.loc[cv_summary["task"] == "spike"].sort_values(
            ["pr_auc_mean", "f1_mean"], ascending=False
        )
        return {
            "selection_split": "validation",
            "best_end_to_end_combination": str(best["combination"]),
            "best_validation_company_adaptive_wmape": float(best["wmape"]),
            "original_validation_company_adaptive_wmape": float(original["wmape"]),
            "validation_absolute_gain_vs_original": float(
                original["wmape"] - best["wmape"]
            ),
            "validation_gain_ci_lower": float(paired["delta_ci_lower"]),
            "validation_gain_ci_upper": float(paired["delta_ci_upper"]),
            "probability_best_beats_original": float(
                paired["probability_challenger_better"]
            ),
            "best_occurrence_by_cv_pr_auc": str(
                occurrence_cv.iloc[0]["candidate"]
            ),
            "best_spike_by_cv_pr_auc": str(spike_cv.iloc[0]["candidate"]),
            "test_is_descriptive_only": self.evaluate_test,
            "protocol_limitation": (
                "Quantity experts and Stage-2 OOF history are frozen from P95 v2; "
                "a full retrain is required before production replacement."
            ),
        }

    def _classifier_cv_summary(self, table: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for (task, candidate), group in table.groupby(
            ["task", "candidate"], sort=True
        ):
            row = {
                "task": task,
                "candidate": candidate,
                "folds": len(group),
                # A resumed run can reconstruct metrics from saved predictions,
                # but it cannot recover timing that was not persisted before an
                # interrupted process.  Keep that timing missing instead of
                # reporting a misleading zero-second fit.
                "fit_seconds_total": group["fit_seconds"].sum(min_count=1),
            }
            for metric in CLASSIFICATION_METRICS:
                row[f"{metric}_mean"] = group[metric].mean()
                row[f"{metric}_std"] = group[metric].std(ddof=1)
            rows.append(row)
        result = pd.DataFrame(rows)
        result["pr_auc_rank_within_task"] = result.groupby("task")[
            "pr_auc_mean"
        ].rank(method="min", ascending=False)
        return result.sort_values(
            ["task", "pr_auc_rank_within_task"], ignore_index=True
        )

    def _classifier_metric_row(
        self,
        *,
        task,
        candidate,
        split,
        fold,
        labels,
        probability,
        threshold,
        fit_seconds,
        predict_seconds,
    ):
        return {
            "task": task,
            "candidate": candidate,
            "split": split,
            "fold": fold,
            "rows": len(labels),
            "positive_rate": float(np.mean(labels)),
            "threshold": float(threshold),
            "fit_seconds": float(fit_seconds),
            "predict_seconds": float(predict_seconds),
            **probability_classification_metrics(labels, probability, threshold),
        }

    def _select_threshold(self, task, labels, probability):
        if task == "occurrence":
            thresholds = np.arange(0.05, 0.9501, 0.01)
        else:
            thresholds = np.arange(0.02, 0.8001, 0.01)
        return select_event_threshold(labels, probability, "f1", thresholds)

    def _new_labeler(self):
        settings = self.config.get("spike_label", {})
        return HierarchicalP95SpikeLabeler(
            quantile=float(settings.get("quantile", 0.95)),
            minimum_quantity=float(settings.get("minimum_quantity", 10.0)),
            minimum_positive_rows=int(
                settings.get("minimum_positive_rows", 100)
            ),
            group_levels=deepcopy(
                settings.get(
                    "group_levels",
                    [
                        ["company_name", "buycat_name"],
                        ["buycat_name"],
                        ["company_name"],
                    ],
                )
            ),
        )

    @staticmethod
    def _batched_model_probability(model, frame, batch_size=50_000):
        output = []
        for start in range(0, len(frame), batch_size):
            output.append(
                np.asarray(
                    model.predict_positive_probability(
                        frame.iloc[start : start + batch_size]
                    ),
                    dtype=float,
                )
            )
        return np.clip(np.concatenate(output), 0.0, 1.0)

    @staticmethod
    def _batched_model_prediction(model, frame, batch_size=50_000):
        output = []
        for start in range(0, len(frame), batch_size):
            output.append(
                np.asarray(
                    model.predict(frame.iloc[start : start + batch_size]), dtype=float
                )
            )
        return np.concatenate(output)

    @staticmethod
    def _apply_best_params(config, path: Path, prefix: str):
        params = json.loads(path.read_text(encoding="utf-8"))
        for name, value in params.items():
            if not name.startswith(prefix):
                continue
            keys = name[len(prefix) :].split(".")
            cursor = config
            for key in keys[:-1]:
                cursor = cursor.setdefault(key, {})
            cursor[keys[-1]] = value

    @staticmethod
    def _combination_parts(label):
        if label == "original_frozen":
            return "original", "frozen"
        occurrence, spike = label.split("__")
        return occurrence.removeprefix("occ_"), spike.removeprefix("spike_")

    def _make_plots(self, output, cv_summary, stage2):
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return
        for task in ("occurrence", "spike"):
            subset = cv_summary.loc[cv_summary["task"] == task]
            figure, axis = plt.subplots(figsize=(8, 4.5))
            positions = np.arange(len(subset))
            axis.bar(
                positions - 0.18,
                subset["f1_mean"],
                width=0.36,
                yerr=subset["f1_std"],
                label="F1",
            )
            axis.bar(
                positions + 0.18,
                subset["pr_auc_mean"],
                width=0.36,
                yerr=subset["pr_auc_std"],
                label="PR-AUC",
            )
            axis.set_xticks(positions, subset["candidate"])
            axis.set_ylim(0.0, 1.0)
            axis.set_title(f"{task.title()} classifier temporal CV")
            axis.legend()
            axis.grid(axis="y", alpha=0.25)
            figure.tight_layout()
            figure.savefig(output / f"{task}_classifier_cv.png", dpi=180)
            plt.close(figure)

        validation = stage2.loc[
            (stage2["split"] == "validation")
            & (stage2["forecast"] == "adaptive")
            & (stage2["combination"] != "original_frozen")
        ]
        pivot = validation.pivot(
            index="occurrence_classifier", columns="spike_classifier", values="wmape"
        )
        figure, axis = plt.subplots(figsize=(8, 5))
        image = axis.imshow(pivot.to_numpy(), cmap="viridis_r", aspect="auto")
        axis.set_xticks(np.arange(len(pivot.columns)), pivot.columns)
        axis.set_yticks(np.arange(len(pivot.index)), pivot.index)
        for row in range(len(pivot.index)):
            for column in range(len(pivot.columns)):
                axis.text(
                    column,
                    row,
                    f"{pivot.iloc[row, column]:.4f}",
                    ha="center",
                    va="center",
                    color="white",
                )
        axis.set_xlabel("Spike classifier")
        axis.set_ylabel("Occurrence classifier")
        axis.set_title("Validation company Adaptive WMAPE")
        figure.colorbar(image, ax=axis, label="WMAPE")
        figure.tight_layout()
        figure.savefig(output / "combination_validation_wmape_heatmap.png", dpi=180)
        plt.close(figure)

    def _write_report(
        self,
        output,
        cv_summary,
        final_metrics,
        stage2,
        component_effects,
        bootstrap,
        decision,
    ):
        cv_display = cv_summary[
            [
                "task",
                "candidate",
                "f1_mean",
                "f1_std",
                "roc_auc_mean",
                "pr_auc_mean",
                "brier_score_mean",
                "fit_seconds_total",
            ]
        ]
        final_display = final_metrics[
            final_metrics["split"].isin(
                ["validation"] + (["test"] if self.evaluate_test else [])
            )
        ][
            [
                "task",
                "candidate",
                "split",
                "threshold",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
                "brier_score",
            ]
        ]
        end_to_end = stage2.loc[stage2["forecast"] == "adaptive"].sort_values(
            ["split", "wmape"]
        )[
            [
                "combination",
                "occurrence_classifier",
                "spike_classifier",
                "split",
                "wmape",
                "smape",
                "mae",
                "normalized_bias",
            ]
        ]
        lines = [
            "# P95 v2 Classifier Ablation Report",
            "",
            "## Protocol",
            "",
            "Occurrence candidates: TabNet, LightGBM, XGBoost. Spike candidates: "
            "LightGBM, XGBoost, CatBoost, TabNet. Classifiers use the same task-specific "
            "features and four expanding temporal folds. The P95 quantity experts are "
            "frozen, so the 12-way comparison changes only classifier probabilities.",
            "",
            "The original P95 point forecast is reconstructed and audited before any "
            "ablation metric is accepted. Validation selects the combination; test is "
            "descriptive and is not reused for tuning.",
            "",
            "## Temporal CV classifier metrics",
            "",
            dataframe_to_markdown(cv_display),
            "",
            "## Validation and locked-test classifier metrics",
            "",
            dataframe_to_markdown(final_display),
            "",
            "## End-to-end company Adaptive WMAPE",
            "",
            dataframe_to_markdown(end_to_end),
            "",
            "## Average component effects",
            "",
            dataframe_to_markdown(component_effects),
            "",
            "## Paired moving-block bootstrap: selected combination vs original",
            "",
            dataframe_to_markdown(bootstrap),
            "",
            "## Decision",
            "",
            f"- Best validation combination: **{decision['best_end_to_end_combination']}**",
            (
                "- Validation company Adaptive WMAPE: "
                f"**{decision['best_validation_company_adaptive_wmape']:.6f}**"
            ),
            (
                "- Original frozen P95 WMAPE: "
                f"**{decision['original_validation_company_adaptive_wmape']:.6f}**"
            ),
            (
                "- Paired 95% CI for gain over original: "
                f"**[{decision['validation_gain_ci_lower']:.6f}, "
                f"{decision['validation_gain_ci_upper']:.6f}]**"
            ),
            (
                "- Best occurrence classifier by temporal-CV PR-AUC: "
                f"**{decision['best_occurrence_by_cv_pr_auc']}**"
            ),
            (
                "- Best spike classifier by temporal-CV PR-AUC: "
                f"**{decision['best_spike_by_cv_pr_auc']}**"
            ),
            "",
            "## Limitation",
            "",
            decision["protocol_limitation"],
            "",
            "This plug-in ablation is the correct economical screen. A winning replacement "
            "must still be confirmed by a full P95 retrain with candidate-specific OOF "
            "predictions before production use.",
            "",
        ]
        (output / "classifier_ablation_report.md").write_text(
            "\n".join(lines), encoding="utf-8"
        )

    def _write_metadata(self, output, started, data, decision):
        manifest = {
            "run_id": output.name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": perf_counter() - started,
            "source_artifact_root": str(self.source_root),
            "source_files_modified": False,
            "test_evaluated": self.evaluate_test,
            "rows": {key: len(value) for key, value in data.items()},
            "decision": decision,
        }
        environment = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                package: self._package_version(package)
                for package in (
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "lightgbm",
                    "xgboost",
                    "catboost",
                    "pytorch-tabnet",
                    "torch",
                )
            },
        }
        self._write_json(self.config, output / "analysis_config.json")
        self._write_json(manifest, output / "analysis_manifest.json")
        self._write_json(environment, output / "environment.json")

    @staticmethod
    def _package_version(package):
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return None

    def _create_output_dir(self):
        resume = self.config.get("resume_run")
        if resume:
            output = self._resolve(resume)
            if not output.exists():
                raise FileNotFoundError(f"Resume run does not exist: {output}")
            return output
        root = self._resolve(
            self.config.get(
                "output_root", "outputs/thesis_analysis/p95_classifier_ablation"
            )
        )
        output = root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output.mkdir(parents=True, exist_ok=False)
        return output

    def _resolve(self, path: str | Path):
        path = Path(path)
        return path if path.is_absolute() else self.project_root / path

    @staticmethod
    def _write_json(payload, path):
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
