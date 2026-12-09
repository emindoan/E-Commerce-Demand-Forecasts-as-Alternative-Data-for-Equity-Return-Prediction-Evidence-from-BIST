"""Sensitivity and component-ablation analysis for the adaptive company model.

This module deliberately sits outside :mod:`src.training.experiment_runner`.  It
reuses the same prepared company-week data, temporal folds and model adapters,
but writes thesis-specific comparison tables and figures to a separate output
tree.  The production experiment configuration is never mutated.
"""

from __future__ import annotations

import json
import platform
import tempfile
from collections.abc import Callable
from copy import deepcopy
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.evaluation.metrics import classification_metrics, regression_metrics
from src.features.company_week_dataset import CompanyWeekDatasetBuilder
from src.models.model_registry import create_model
from src.training.experiment_runner import apply_candidate_params
from src.training.time_series_cv import ExpandingWindowSplitter
from src.utils.config import ConfigLoader

METRIC_COLUMNS = (
    "wmape",
    "smape",
    "mae",
    "rmse",
    "rmsle",
    "normalized_bias",
)


class CompanyWeekAdaptiveAnalysis:
    """Run reproducible spike-ratio sensitivity and model ablations."""

    def __init__(self, config: dict[str, Any], project_root: str | Path = "."):
        self.config = deepcopy(config)
        self.project_root = Path(project_root).resolve()
        self.source_config_path = self._resolve(
            self.config.get(
                "source_experiment_config",
                "configs/experiment_company_week_adaptive_spike.yaml",
            )
        )
        self.source_config = ConfigLoader.load(self.source_config_path)
        self.target = str(
            self.source_config.get("company_dataset", {}).get(
                "target", "target_next_week_qty"
            )
        )
        self.date_column = str(
            self.source_config.get("company_dataset", {}).get(
                "date_column", "week_start_date"
            )
        )
        self.company_column = str(
            self.source_config.get("company_dataset", {}).get(
                "company_column", "company_name"
            )
        )
        self._prediction_tables: list[pd.DataFrame] = []

    @classmethod
    def from_yaml(cls, path: str | Path) -> CompanyWeekAdaptiveAnalysis:
        config_path = Path(path).resolve()
        return cls(
            ConfigLoader.load(config_path), project_root=config_path.parent.parent
        )

    def run(self) -> Path:
        """Execute the requested analyses and return the timestamped directory."""

        output_dir = self._create_output_dir()
        train, valid, test, feature_columns = self._load_data()
        folds = ExpandingWindowSplitter(**self.source_config.get("cv", {})).split(
            train[self.date_column]
        )
        ExpandingWindowSplitter.summary(folds).to_csv(
            output_dir / "cv_calendar.csv", index=False
        )

        analysis_manifest = {
            "run_id": output_dir.name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_experiment_config": str(self.source_config_path),
            "target": self.target,
            "date_column": self.date_column,
            "company_column": self.company_column,
            "feature_columns": feature_columns,
            "rows": {
                "train": len(train),
                "validation": len(valid),
                "test": len(test),
            },
            "test_evaluated": bool(self.config.get("evaluate_test", False)),
            "protocol_note": (
                "CV and validation follow the existing project protocol: model-level "
                "early stopping/gate selection may use the supplied fold validation "
                "partition. Test is excluded unless explicitly enabled."
            ),
        }
        self._write_json(self.config, output_dir / "analysis_config.json")
        self._write_json(analysis_manifest, output_dir / "analysis_manifest.json")
        self._write_json(self._environment(), output_dir / "environment.json")

        sensitivity_rows, full_rows = self._run_sensitivity(
            train, valid, test, feature_columns, folds
        )
        sensitivity_table = pd.DataFrame(sensitivity_rows)
        sensitivity_table.to_csv(
            output_dir / "sensitivity_fold_metrics.csv", index=False
        )
        sensitivity_summary = summarize_runs(sensitivity_table, "spike_ratio")
        sensitivity_summary.to_csv(output_dir / "sensitivity_summary.csv", index=False)

        ablation_rows = self._run_ablations(
            train, valid, test, feature_columns, folds, full_rows
        )
        ablation_table = pd.DataFrame(ablation_rows)
        ablation_table.to_csv(output_dir / "ablation_fold_metrics.csv", index=False)
        ablation_summary = summarize_runs(ablation_table, "variant")
        ablation_summary = add_reference_deltas(
            ablation_summary,
            key_column="variant",
            reference="full_system",
        )
        ablation_summary.to_csv(output_dir / "ablation_summary.csv", index=False)

        if self._prediction_tables:
            predictions = pd.concat(self._prediction_tables, ignore_index=True)
            predictions.to_parquet(
                output_dir / "row_level_predictions.parquet", index=False
            )

        self._make_plots(output_dir, sensitivity_summary, ablation_summary)
        self._write_report(output_dir, sensitivity_summary, ablation_summary)
        latest = output_dir.parent / "LATEST.txt"
        latest.write_text(str(output_dir) + "\n", encoding="utf-8")
        return output_dir

    def _run_sensitivity(self, train, valid, test, features, folds):
        settings = self.config.get("sensitivity", {})
        ratios = [
            float(value) for value in settings.get("spike_ratios", (1.2, 1.5, 2.0))
        ]
        if not ratios or any(value <= 1.0 for value in ratios):
            raise ValueError("Every spike-ratio candidate must be greater than one")
        model_config = self._adaptive_model_config()
        optimize_gate = bool(
            settings.get("optimize_gate", model_config.get("optimize_gate", True))
        )
        rows: list[dict[str, Any]] = []
        full_rows: list[dict[str, Any]] = []
        reference_ratio = float(settings.get("reference_ratio", 1.5))

        for ratio in ratios:
            candidate = deepcopy(model_config)
            candidate["spike_ratio"] = ratio
            candidate["optimize_gate"] = optimize_gate
            factory = model_factory("company_week_adaptive_spike", candidate)
            ratio_rows = self._evaluate_factory(
                factory,
                label=f"spike_ratio_{ratio:.2f}",
                train=train,
                valid=valid,
                test=test,
                features=features,
                folds=folds,
                analysis="sensitivity",
                spike_ratio=ratio,
            )
            rows.extend(ratio_rows)
            if np.isclose(ratio, reference_ratio):
                full_rows = [dict(row) for row in ratio_rows]

        if not full_rows:
            candidate = deepcopy(model_config)
            candidate["spike_ratio"] = reference_ratio
            candidate["optimize_gate"] = optimize_gate
            factory = model_factory("company_week_adaptive_spike", candidate)
            full_rows = self._evaluate_factory(
                factory,
                label=f"spike_ratio_{reference_ratio:.2f}",
                train=train,
                valid=valid,
                test=test,
                features=features,
                folds=folds,
                analysis="sensitivity_reference",
                spike_ratio=reference_ratio,
                save_predictions=False,
            )
        return rows, full_rows

    def _run_ablations(self, train, valid, test, features, folds, full_rows):
        rows: list[dict[str, Any]] = []
        for source in full_rows:
            row = dict(source)
            row["analysis"] = "ablation"
            row["variant"] = "full_system"
            row.pop("spike_ratio", None)
            rows.append(row)

        rows.extend(
            self._evaluate_baseline(
                train, valid, test, folds, column="adaptive_bottom_up_point"
            )
        )

        lightgbm_config = self._load_config(
            self.config.get("ablation", {}).get(
                "lightgbm_config", "configs/models/company_week_lightgbm.yaml"
            )
        )
        if self.config.get("ablation", {}).get("lightgbm_point_only", True):
            lightgbm_config["point_only_tuning"] = True
        lightgbm_best_params = self.config.get("ablation", {}).get(
            "lightgbm_best_params", {}
        )
        apply_candidate_params(lightgbm_config, lightgbm_best_params)
        if self.config.get("single_thread", True):
            lightgbm_config.setdefault("point_model", {}).setdefault("params", {})[
                "n_jobs"
            ] = 1
        lightgbm_factory = model_factory("company_week_lightgbm", lightgbm_config)
        rows.extend(
            self._evaluate_factory(
                lightgbm_factory,
                label="lightgbm_only",
                train=train,
                valid=valid,
                test=test,
                features=features,
                folds=folds,
                analysis="ablation",
                variant="lightgbm_only",
            )
        )

        adaptive_config = self._adaptive_model_config()
        tabnet_config = deepcopy(adaptive_config["spike_specialist"])
        tabnet_name = str(tabnet_config.pop("model"))
        tabnet_factory = model_factory(tabnet_name, tabnet_config)
        rows.extend(
            self._evaluate_factory(
                tabnet_factory,
                label="tabnet_only",
                train=train,
                valid=valid,
                test=test,
                features=features,
                folds=folds,
                analysis="ablation",
                variant="tabnet_only",
            )
        )
        return rows

    def _evaluate_factory(
        self,
        factory: Callable[[], Any],
        label: str,
        train: pd.DataFrame,
        valid: pd.DataFrame,
        test: pd.DataFrame,
        features: list[str],
        folds,
        analysis: str,
        spike_ratio: float | None = None,
        variant: str | None = None,
        save_predictions: bool = True,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for fold in folds:
            fold_train = train.iloc[fold.train_indices]
            fold_valid = train.iloc[fold.valid_indices]
            row, predictions = self._fit_and_score(
                factory,
                fold_train,
                fold_valid,
                features,
                split="cv",
                fold=fold.number,
                label=label,
                analysis=analysis,
                spike_ratio=spike_ratio,
                variant=variant,
            )
            rows.append(row)
            if save_predictions:
                self._prediction_tables.append(predictions)

        row, predictions = self._fit_and_score(
            factory,
            train,
            valid,
            features,
            split="validation",
            fold=0,
            label=label,
            analysis=analysis,
            spike_ratio=spike_ratio,
            variant=variant,
        )
        rows.append(row)
        if save_predictions:
            self._prediction_tables.append(predictions)

        if self.config.get("evaluate_test", False):
            combined = pd.concat([train, valid], ignore_index=True)
            row, predictions = self._fit_and_score(
                factory,
                combined,
                test,
                features,
                split="test",
                fold=0,
                label=label,
                analysis=analysis,
                spike_ratio=spike_ratio,
                variant=variant,
            )
            rows.append(row)
            if save_predictions:
                self._prediction_tables.append(predictions)
        return rows

    def _fit_and_score(
        self,
        factory,
        train,
        evaluation,
        features,
        split,
        fold,
        label,
        analysis,
        spike_ratio,
        variant,
    ):
        started = perf_counter()
        model = factory()
        model.fit(
            train[features],
            train[self.target],
            evaluation[features],
            evaluation[self.target],
        )
        fit_seconds = perf_counter() - started
        started = perf_counter()
        prediction = np.clip(
            np.asarray(model.predict(evaluation[features]), dtype=float).reshape(-1),
            0.0,
            None,
        )
        predict_seconds = perf_counter() - started
        row: dict[str, Any] = {
            "analysis": analysis,
            "label": label,
            "split": split,
            "fold": fold,
            "train_rows": len(train),
            "evaluation_rows": len(evaluation),
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds,
            "model_size_mb": self._serialized_size_mb(model),
            **regression_metrics(evaluation[self.target], prediction),
        }
        if spike_ratio is not None:
            row["spike_ratio"] = spike_ratio
            row.update(self._spike_metrics(model, evaluation, prediction, spike_ratio))
        if variant is not None:
            row["variant"] = variant

        predictions = self._prediction_frame(
            evaluation,
            prediction,
            analysis=analysis,
            label=label,
            split=split,
            fold=fold,
            model=model,
            spike_ratio=spike_ratio,
            variant=variant,
        )
        return row, predictions

    def _evaluate_baseline(self, train, valid, test, folds, column):
        rows = []
        for fold in folds:
            evaluation = train.iloc[fold.valid_indices]
            rows.append(
                self._score_baseline(
                    evaluation,
                    column,
                    split="cv",
                    fold=fold.number,
                    train_rows=len(fold.train_indices),
                )
            )
        rows.append(
            self._score_baseline(
                valid, column, split="validation", fold=0, train_rows=len(train)
            )
        )
        if self.config.get("evaluate_test", False):
            rows.append(
                self._score_baseline(
                    test,
                    column,
                    split="test",
                    fold=0,
                    train_rows=len(train) + len(valid),
                )
            )
        return rows

    def _score_baseline(self, evaluation, column, split, fold, train_rows):
        started = perf_counter()
        prediction = np.clip(
            pd.to_numeric(evaluation[column], errors="raise").to_numpy(float),
            0.0,
            None,
        )
        predict_seconds = perf_counter() - started
        self._prediction_tables.append(
            self._prediction_frame(
                evaluation,
                prediction,
                analysis="ablation",
                label="adaptive_baseline",
                split=split,
                fold=fold,
                variant="adaptive_baseline",
            )
        )
        return {
            "analysis": "ablation",
            "label": "adaptive_baseline",
            "variant": "adaptive_baseline",
            "split": split,
            "fold": fold,
            "train_rows": train_rows,
            "evaluation_rows": len(evaluation),
            "fit_seconds": 0.0,
            "predict_seconds": predict_seconds,
            "model_size_mb": 0.0,
            **regression_metrics(evaluation[self.target], prediction),
        }

    def _spike_metrics(self, model, evaluation, prediction, ratio):
        actual = pd.to_numeric(evaluation[self.target], errors="raise").to_numpy(float)
        reference_column = getattr(
            model, "spike_reference_column", "company_quantity_roll_13w_median"
        )
        minimum = float(getattr(model, "minimum_spike_quantity", 0.0))
        labels = spike_labels(evaluation[reference_column], actual, ratio, minimum)
        probability = np.asarray(
            model.predict_spike_probability(evaluation), dtype=float
        ).reshape(-1)
        threshold = float(
            getattr(model, "config", {}).get("classification_threshold", 0.50)
        )
        classified = probability >= threshold
        metrics = classification_metrics(labels, classified, probability)
        true_negative = int(np.logical_and(labels == 0, ~classified).sum())
        actual_negative = int((labels == 0).sum())
        specificity = (
            true_negative / actual_negative if actual_negative else float("nan")
        )
        components = getattr(model, "last_prediction_components_", None)
        mean_weight = (
            float(components["specialist_weight"].mean())
            if components is not None
            else float("nan")
        )
        return {
            "spike_rows": int(labels.sum()),
            "spike_rate": float(labels.mean()),
            "classifier_sensitivity": metrics["recall"],
            "classifier_specificity": specificity,
            "classifier_precision": metrics["precision"],
            "classifier_f1": metrics["f1"],
            "classifier_roc_auc": metrics["roc_auc"],
            "classifier_pr_auc": metrics["pr_auc"],
            "mean_spike_probability": float(probability.mean()),
            "mean_specialist_weight": mean_weight,
            "gate_threshold": float(getattr(model, "gate_threshold", float("nan"))),
            "gate_power": float(getattr(model, "gate_power", float("nan"))),
            "gate_max_weight": float(getattr(model, "gate_max_weight", float("nan"))),
        }

    def _prediction_frame(
        self,
        evaluation,
        prediction,
        analysis,
        label,
        split,
        fold,
        model=None,
        spike_ratio=None,
        variant=None,
    ):
        frame = pd.DataFrame(
            {
                "analysis": analysis,
                "label": label,
                "variant": variant,
                "spike_ratio": spike_ratio,
                "split": split,
                "fold": fold,
                self.company_column: evaluation[self.company_column].to_numpy(),
                self.date_column: evaluation[self.date_column].to_numpy(),
                "actual": evaluation[self.target].to_numpy(float),
                "prediction": prediction,
            }
        )
        components = getattr(model, "last_prediction_components_", None)
        if components is not None:
            for column in (
                "adaptive_prediction",
                "specialist_prediction",
                "spike_probability",
                "specialist_weight",
            ):
                frame[column] = components[column].to_numpy(float)
        return frame

    def _adaptive_model_config(self):
        configured = self.source_config.get("model_configs", {}).get(
            "company_week_adaptive_spike",
            "configs/models/company_week_adaptive_spike.yaml",
        )
        config = self._load_config(configured)
        if self.config.get("single_thread", True):
            config.setdefault("spike_classifier", {}).setdefault("params", {})[
                "n_jobs"
            ] = 1
        return config

    def _load_data(self):
        dataset_settings = self.source_config["company_dataset"]
        destination = self._resolve(dataset_settings["output_dir"])
        paths = {
            split: destination / f"{split}_company_week.parquet"
            for split in ("train", "valid", "test")
        }
        if self.config.get("rebuild_dataset", False) or not all(
            path.exists() for path in paths.values()
        ):
            builder = CompanyWeekDatasetBuilder(
                dataset_settings, project_root=self.project_root
            )
            paths = builder.build()
            feature_columns = builder.feature_columns_
        else:
            manifest_path = destination / "manifest.json"
            if not manifest_path.exists():
                raise FileNotFoundError(
                    f"Prepared dataset manifest does not exist: {manifest_path}"
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            feature_columns = list(manifest["feature_columns"])
        train = pd.read_parquet(paths["train"])
        valid = pd.read_parquet(paths["valid"])
        test = pd.read_parquet(paths["test"])
        required = {
            self.target,
            self.date_column,
            self.company_column,
            *feature_columns,
        }
        for name, frame in (("train", train), ("valid", valid), ("test", test)):
            missing = sorted(required - set(frame.columns))
            if missing:
                raise ValueError(f"{name} data is missing columns: {missing}")
            frame[self.date_column] = pd.to_datetime(
                frame[self.date_column], errors="raise"
            )
        return train, valid, test, feature_columns

    def _make_plots(self, output_dir, sensitivity, ablation):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight"})
        ordered = sensitivity.sort_values("spike_ratio")
        figure, axis = plt.subplots(figsize=(8.0, 4.8))
        axis.errorbar(
            ordered["spike_ratio"],
            ordered["cv_wmape_mean"],
            yerr=ordered["cv_wmape_std"].fillna(0.0),
            marker="o",
            capsize=4,
            label="Temporal CV mean ± SD",
        )
        axis.plot(
            ordered["spike_ratio"],
            ordered["validation_wmape"],
            marker="s",
            label="2024 validation",
        )
        axis.set(xlabel="Spike multiplier", ylabel="WMAPE (lower is better)")
        axis.set_title("Spike-threshold sensitivity: end-to-end forecast error")
        axis.grid(alpha=0.25)
        axis.legend()
        figure.savefig(output_dir / "sensitivity_wmape.png")
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(8.0, 4.8))
        for column, label in (
            ("cv_classifier_sensitivity_mean", "Sensitivity / recall"),
            ("cv_classifier_precision_mean", "Precision"),
            ("cv_classifier_f1_mean", "F1"),
        ):
            if column in ordered:
                axis.plot(
                    ordered["spike_ratio"], ordered[column], marker="o", label=label
                )
        axis.set(
            xlabel="Spike multiplier",
            ylabel="Temporal CV classification metric",
            ylim=(0.0, 1.05),
        )
        axis.set_title("Spike classifier sensitivity to event definition")
        axis.grid(alpha=0.25)
        axis.legend()
        figure.savefig(output_dir / "sensitivity_classification.png")
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(8.0, 4.8))
        axis.plot(
            ordered["spike_ratio"],
            ordered["cv_spike_rate_mean"],
            marker="o",
            label="Temporal CV event rate",
        )
        axis.plot(
            ordered["spike_ratio"],
            ordered["validation_spike_rate"],
            marker="s",
            label="2024 validation event rate",
        )
        axis.set(
            xlabel="Spike multiplier",
            ylabel="Fraction labelled as spike",
            ylim=(0.0, None),
        )
        axis.set_title("Spike prevalence under alternative event definitions")
        axis.grid(alpha=0.25)
        axis.legend()
        figure.savefig(output_dir / "sensitivity_spike_prevalence.png")
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(8.0, 4.8))
        x = np.arange(len(ablation))
        width = 0.38
        axis.bar(x - width / 2, ablation["cv_wmape_mean"], width, label="Temporal CV")
        axis.bar(
            x + width / 2, ablation["validation_wmape"], width, label="2024 validation"
        )
        axis.set_xticks(x, ablation["variant"], rotation=20, ha="right")
        axis.set_ylabel("WMAPE (lower is better)")
        axis.set_title("Component ablation")
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
        figure.savefig(output_dir / "ablation_wmape.png")
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(8.0, 4.8))
        axis.scatter(
            ablation["validation_total_seconds"],
            ablation["validation_wmape"],
            s=80,
        )
        for _, row in ablation.iterrows():
            axis.annotate(
                row["variant"],
                (row["validation_total_seconds"], row["validation_wmape"]),
                xytext=(5, 5),
                textcoords="offset points",
            )
        axis.set(
            xlabel="Validation run fit + prediction time (seconds)",
            ylabel="Validation WMAPE (lower is better)",
        )
        axis.set_title("Accuracy–computation trade-off")
        axis.grid(alpha=0.25)
        figure.savefig(output_dir / "ablation_cost_performance.png")
        plt.close(figure)

    def _write_report(self, output_dir, sensitivity, ablation):
        best_cv = sensitivity.loc[sensitivity["cv_wmape_mean"].idxmin()]
        reference = ablation.loc[ablation["variant"] == "full_system"].iloc[0]
        lightgbm = ablation.loc[ablation["variant"] == "lightgbm_only"].iloc[0]
        adaptive = ablation.loc[ablation["variant"] == "adaptive_baseline"].iloc[0]
        lowest_ratio = sensitivity.sort_values("spike_ratio").iloc[0]
        highest_ratio = sensitivity.sort_values("spike_ratio").iloc[-1]
        baseline_gain = adaptive["validation_wmape"] - reference["validation_wmape"]
        validation_range = (
            sensitivity["validation_wmape"].max()
            - sensitivity["validation_wmape"].min()
        )
        lines = [
            "# Adaptive Model Sensitivity and Ablation Analysis",
            "",
            "This report is generated from identical company-week data and temporal folds.",
            "The test period is excluded unless `evaluate_test` was explicitly enabled.",
            "",
            "## Spike-ratio sensitivity",
            "",
            (
                f"The lowest mean temporal-CV WMAPE in the evaluated grid is "
                f"{best_cv['cv_wmape_mean']:.4f} at ratio "
                f"{best_cv['spike_ratio']:.2f}. This is a sensitivity result, not "
                "permission to retune the threshold on the test period."
            ),
            (
                f"Across temporal CV, increasing the multiplier from "
                f"{lowest_ratio['spike_ratio']:.2f} to "
                f"{highest_ratio['spike_ratio']:.2f} reduces the mean labelled "
                f"spike rate from {lowest_ratio['cv_spike_rate_mean']:.3f} to "
                f"{highest_ratio['cv_spike_rate_mean']:.3f}; mean classifier "
                f"sensitivity changes from "
                f"{lowest_ratio['cv_classifier_sensitivity_mean']:.3f} to "
                f"{highest_ratio['cv_classifier_sensitivity_mean']:.3f}."
            ),
            (
                "Validation WMAPE is invariant across the ratio grid because the "
                "optimized validation gate selects zero specialist weight."
                if validation_range < 1e-12
                else f"Validation WMAPE spans {validation_range:.4f} across the grid."
            ),
            "",
            markdown_table(
                sensitivity,
                [
                    "spike_ratio",
                    "cv_wmape_mean",
                    "cv_wmape_std",
                    "validation_wmape",
                    "cv_spike_rate_mean",
                    "cv_classifier_sensitivity_mean",
                    "cv_classifier_precision_mean",
                    "cv_classifier_f1_mean",
                ],
            ),
            "",
            "## Component ablation and computational cost",
            "",
            (
                f"Against standalone LightGBM, the full system changes validation "
                f"WMAPE from {lightgbm['validation_wmape']:.4f} to "
                f"{reference['validation_wmape']:.4f} "
                f"(delta {lightgbm['validation_wmape'] - reference['validation_wmape']:+.4f} "
                "in favor of the full system when positive)."
            ),
            (
                f"Against the adaptive baseline, the full system's validation "
                f"WMAPE gain is {baseline_gain:+.4f}. Its validation fit + prediction "
                f"time is {reference['validation_total_seconds']:.4f} seconds versus "
                f"{adaptive['validation_total_seconds']:.4f} seconds for the "
                "precomputed adaptive baseline."
            ),
            "",
            markdown_table(
                ablation,
                [
                    "variant",
                    "cv_wmape_mean",
                    "cv_wmape_std",
                    "validation_wmape",
                    "validation_total_seconds",
                    "validation_model_size_mb",
                    "validation_wmape_increase_vs_full",
                ],
            ),
            "",
            "## Interpretation cautions",
            "",
            "- WMAPE is lower-is-better; `validation_wmape_increase_vs_full` above zero favors the full system.",
            "- Runtime is wall-clock time on the environment recorded in `environment.json` and should be reported with the hardware/software context.",
            "- `lightgbm_only` is a direct company-week quantity regressor; the LightGBM inside the full system is instead a spike classifier.",
            "- The LightGBM ablation uses the validation-only temporal Optuna parameters recorded in the analysis config; no test metric is used for parameter selection.",
            "- Runtime is incremental Stage-2 cost. Shared Stage-1 forecasting and company-week dataset construction are excluded from every variant.",
            "- The original model may optimize the soft gate on the supplied validation partition. The untouched test period should only be evaluated after analysis choices are frozen.",
            "",
        ]
        (output_dir / "analysis_report.md").write_text(
            "\n".join(lines), encoding="utf-8"
        )

    def _serialized_size_mb(self, model) -> float:
        with tempfile.TemporaryDirectory(prefix="adaptive-analysis-") as directory:
            path = Path(directory) / "model.joblib"
            joblib.dump(model, path)
            size = sum(
                item.stat().st_size
                for item in Path(directory).rglob("*")
                if item.is_file()
            )
        return float(size / (1024**2))

    def _create_output_dir(self):
        root = self._resolve(
            self.config.get(
                "output_root", "outputs/thesis_analysis/company_week_adaptive"
            )
        )
        root.mkdir(parents=True, exist_ok=True)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = root / run_id
        output.mkdir(parents=False, exist_ok=False)
        return output

    def _load_config(self, path_or_config):
        if isinstance(path_or_config, dict):
            return deepcopy(path_or_config)
        return ConfigLoader.load(self._resolve(path_or_config))

    def _resolve(self, path):
        candidate = Path(path)
        return candidate if candidate.is_absolute() else self.project_root / candidate

    @staticmethod
    def _write_json(payload, path):
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

    @staticmethod
    def _environment():
        packages = {}
        for package in (
            "numpy",
            "pandas",
            "scikit-learn",
            "lightgbm",
            "torch",
            "pytorch-tabnet",
        ):
            try:
                packages[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                packages[package] = None
        return {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "packages": packages,
        }


def spike_labels(reference, target, ratio, minimum_quantity=0.0) -> np.ndarray:
    """Return company-relative spike labels for a candidate multiplier."""

    reference_values = np.asarray(reference, dtype=float).reshape(-1)
    target_values = np.asarray(target, dtype=float).reshape(-1)
    if len(reference_values) != len(target_values):
        raise ValueError("Spike reference and target lengths differ")
    threshold = np.maximum(float(minimum_quantity), float(ratio) * reference_values)
    return (target_values > threshold).astype("int8")


def summarize_runs(table: pd.DataFrame, key_column: str) -> pd.DataFrame:
    """Summarize repeated temporal folds and the fixed validation holdout."""

    if table.empty:
        raise ValueError("Cannot summarize an empty analysis table")
    rows = []
    for key, group in table.groupby(key_column, dropna=False, sort=True):
        cv = group.loc[group["split"] == "cv"]
        validation = group.loc[group["split"] == "validation"]
        row: dict[str, Any] = {key_column: key}
        for metric in METRIC_COLUMNS:
            row[f"cv_{metric}_mean"] = float(cv[metric].mean())
            row[f"cv_{metric}_std"] = float(cv[metric].std(ddof=1))
            row[f"validation_{metric}"] = (
                float(validation[metric].iloc[0]) if len(validation) else float("nan")
            )
        for metric in (
            "spike_rate",
            "classifier_sensitivity",
            "classifier_specificity",
            "classifier_precision",
            "classifier_f1",
            "classifier_roc_auc",
            "classifier_pr_auc",
            "mean_spike_probability",
            "mean_specialist_weight",
        ):
            if metric not in group:
                continue
            row[f"cv_{metric}_mean"] = float(cv[metric].mean())
            row[f"cv_{metric}_std"] = float(cv[metric].std(ddof=1))
            row[f"validation_{metric}"] = (
                float(validation[metric].iloc[0]) if len(validation) else float("nan")
            )
        row["cv_fit_seconds_mean"] = float(cv["fit_seconds"].mean())
        row["cv_predict_seconds_mean"] = float(cv["predict_seconds"].mean())
        row["validation_fit_seconds"] = (
            float(validation["fit_seconds"].iloc[0])
            if len(validation)
            else float("nan")
        )
        row["validation_predict_seconds"] = (
            float(validation["predict_seconds"].iloc[0])
            if len(validation)
            else float("nan")
        )
        row["validation_total_seconds"] = (
            row["validation_fit_seconds"] + row["validation_predict_seconds"]
        )
        row["validation_model_size_mb"] = (
            float(validation["model_size_mb"].iloc[0])
            if len(validation)
            else float("nan")
        )
        rows.append(row)
    return pd.DataFrame(rows)


def add_reference_deltas(table, key_column, reference):
    """Add lower-is-better WMAPE and runtime deltas against a reference row."""

    result = table.copy()
    matches = result.loc[result[key_column] == reference]
    if len(matches) != 1:
        raise ValueError(f"Expected one reference row for {reference!r}")
    baseline = matches.iloc[0]
    result["validation_wmape_increase_vs_full"] = (
        result["validation_wmape"] - baseline["validation_wmape"]
    )
    result["cv_wmape_increase_vs_full"] = (
        result["cv_wmape_mean"] - baseline["cv_wmape_mean"]
    )
    reference_runtime = float(baseline["validation_total_seconds"])
    result["validation_runtime_ratio_vs_full"] = (
        result["validation_total_seconds"] / reference_runtime
        if reference_runtime > 0
        else np.nan
    )
    return result


def model_factory(name: str, config: dict[str, Any]) -> Callable[[], Any]:
    """Return a fresh adapter factory while keeping the template immutable."""

    template = deepcopy(config)

    def factory():
        return create_model(name, deepcopy(template))

    return factory


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    """Create a compact Markdown table without an optional tabulate dependency."""

    available = [column for column in columns if column in frame]
    header = "| " + " | ".join(available) + " |"
    separator = "| " + " | ".join("---" for _ in available) + " |"
    rows = [header, separator]
    for _, record in frame[available].iterrows():
        values = []
        for value in record:
            if isinstance(value, (float, np.floating)):
                values.append("NA" if not np.isfinite(value) else f"{value:.4f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)
