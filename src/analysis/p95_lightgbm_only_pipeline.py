"""Isolated training and Adaptive-Baseline evaluation for a LightGBM-only P95.

The pipeline composes the existing P95 model contract without modifying it:

1. LightGBM occurrence classifier (sale / no sale),
2. LightGBM spike classifier with the original hierarchical dynamic-P95 labels,
3. separate LightGBM Tweedie experts for normal and spike quantities.

All training and comparison artifacts are written below a new timestamped root.
"""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.evaluation.metrics import classification_metrics, regression_metrics
from src.evaluation.reports import write_json
from src.utils.config import ConfigLoader


P95_CONTRACT_KEYS = (
    "prediction_mode",
    "spike_quantile",
    "minimum_spike_quantity",
    "min_group_positive_rows",
    "spike_group_levels",
    "spike_probability_threshold",
    "optimize_spike_threshold",
    "spike_threshold_metric",
    "spike_threshold_min",
    "spike_threshold_max",
    "spike_threshold_step",
)

P95_LIGHTGBM_PARAMETER_PREFIXES = (
    "spike_classifier.",
    "normal_regressors.lightgbm.",
    "spike_regressors.lightgbm.",
)


def _set_existing_path(config: dict[str, Any], path: str, value: Any) -> None:
    """Set a dot-delimited path, rejecting stale parameter artifacts."""

    parts = path.split(".")
    destination: Any = config
    for part in parts[:-1]:
        if not isinstance(destination, dict) or part not in destination:
            raise KeyError(f"Parameter path is absent from model config: {path}")
        destination = destination[part]
    if not isinstance(destination, dict) or parts[-1] not in destination:
        raise KeyError(f"Parameter path is absent from model config: {path}")
    destination[parts[-1]] = value


def _apply_prefixed_parameters(
    config: dict[str, Any],
    parameters: dict[str, Any],
    prefixes: tuple[str, ...],
) -> None:
    for path, value in parameters.items():
        if path.startswith(prefixes):
            _set_existing_path(config, path, value)


def compose_lightgbm_only_model_config(
    base_p95: dict[str, Any],
    occurrence_source: dict[str, Any],
    occurrence_best_params: dict[str, Any],
    p95_best_params: dict[str, Any],
) -> dict[str, Any]:
    """Create a four-LightGBM model while preserving the dynamic-P95 contract."""

    model = deepcopy(base_p95)
    original_occurrence = deepcopy(model["occurrence_classifier"])
    occurrence = deepcopy(occurrence_source["classifier"])
    for key in ("feature_columns", "categorical_columns"):
        occurrence[key] = deepcopy(original_occurrence[key])
    occurrence["native_categorical"] = False
    occurrence_parameters = {
        path.removeprefix("classifier."): value
        for path, value in occurrence_best_params.items()
        if path.startswith("classifier.")
    }
    _apply_prefixed_parameters(occurrence, occurrence_parameters, ("params.",))
    model["occurrence_classifier"] = occurrence

    model["normal_regressors"] = {
        "lightgbm": deepcopy(model["normal_regressors"]["lightgbm"])
    }
    model["spike_regressors"] = {
        "lightgbm": deepcopy(model["spike_regressors"]["lightgbm"])
    }
    model["normal_weights"] = {"lightgbm": 1.0}
    model["spike_weights"] = {"lightgbm": 1.0}
    model["optimize_regime_weights"] = False
    model["tree_only_tuning"] = False

    _apply_prefixed_parameters(
        model, p95_best_params, P95_LIGHTGBM_PARAMETER_PREFIXES
    )

    occurrence_search = {
        f"occurrence_classifier.{path.removeprefix('classifier.')}": deepcopy(value)
        for path, value in occurrence_source.get("search_space", {}).items()
        if path.startswith("classifier.")
    }
    p95_search = {
        path: deepcopy(value)
        for path, value in base_p95.get("search_space", {}).items()
        if path.startswith(P95_LIGHTGBM_PARAMETER_PREFIXES)
    }
    model["search_space"] = {**occurrence_search, **p95_search}

    validate_lightgbm_only_contract(model, base_p95)
    return model


def validate_lightgbm_only_contract(
    model: dict[str, Any], base_p95: dict[str, Any]
) -> None:
    """Fail before training if the requested architecture or P95 rule drifted."""

    for key in P95_CONTRACT_KEYS:
        if model.get(key) != base_p95.get(key):
            raise ValueError(f"Dynamic-P95 contract changed at: {key}")

    if model["occurrence_classifier"].get("model") != "lightgbm":
        raise ValueError("Occurrence classifier must be LightGBM")
    if model["spike_classifier"].get("model") != "lightgbm":
        raise ValueError("Spike classifier must be LightGBM")

    for regime in ("normal", "spike"):
        regressors = model[f"{regime}_regressors"]
        if set(regressors) != {"lightgbm"}:
            raise ValueError(f"{regime.title()} regime must contain only LightGBM")
        regressor = regressors["lightgbm"]
        if regressor.get("model") != "lightgbm":
            raise ValueError(f"{regime.title()} quantity expert must be LightGBM")
        if regressor.get("params", {}).get("objective") != "tweedie":
            raise ValueError(f"{regime.title()} LightGBM objective must be Tweedie")
        if model[f"{regime}_weights"] != {"lightgbm": 1.0}:
            raise ValueError(f"{regime.title()} LightGBM weight must be one")

    if model.get("optimize_regime_weights") is not False:
        raise ValueError("Regime-weight optimization must be disabled")


def build_lightgbm_only_comparison_config(
    template: dict[str, Any],
    artifact_root: str | Path,
    output_root: str | Path,
    evaluate_test: bool,
) -> dict[str, Any]:
    """Inject the newly trained candidate into a read-only comparison template."""

    config = deepcopy(template)
    config["output_root"] = str(output_root)
    config["evaluate_test"] = bool(evaluate_test)
    config.setdefault("stage1_candidates", {})["p95_lightgbm_only"] = {
        "artifact_root": str(Path(artifact_root).resolve()),
        "cv_metrics": "cv_fold_metrics.csv",
        "result_summary": "result_summary.json",
        "oof_mode": "existing_predictions",
        "train_oof_glob": "cv/fold_*/fold_*_predictions.parquet",
        "validation": "validation/validation_predictions.parquet",
        "test": "test/test_predictions.parquet",
    }
    config.setdefault("comparison", {}).update(
        {
            "reference": "p95_spike_v2",
            "challenger": "p95_lightgbm_only",
        }
    )
    return config


class P95LightGBMOnlyPipeline:
    """Train, diagnose, and compare the isolated LightGBM-only P95 challenger."""

    def __init__(self, config: dict[str, Any], project_root: str | Path = "."):
        self.config = deepcopy(config)
        self.project_root = Path(project_root).resolve()
        self.evaluate_test = bool(self.config.get("evaluate_test", False))

    def resolved_model_config(self) -> dict[str, Any]:
        composition = self.config["model_composition"]
        base = self._load_config(composition["base_p95_model_config"])
        occurrence = self._load_config(composition["occurrence_model_config"])
        occurrence_params = self._load_json(
            composition["occurrence_best_params"]
        )
        p95_params = self._load_json(composition["p95_stage_best_params"])
        return compose_lightgbm_only_model_config(
            base, occurrence, occurrence_params, p95_params
        )

    def validate(self) -> dict[str, Any]:
        model = self.resolved_model_config()
        base = self._load_config(
            self.config["model_composition"]["base_p95_model_config"]
        )
        validate_lightgbm_only_contract(model, base)
        data = self._load_config(
            self.config.get("data_config", "configs/data_spike_uplift.yaml")
        )
        available = set(data.get("feature_include", []))
        contracts = {
            "occurrence_classifier": model["occurrence_classifier"],
            "spike_classifier": model["spike_classifier"],
            "normal_quantity_tweedie": model["normal_regressors"]["lightgbm"],
            "spike_quantity_tweedie": model["spike_regressors"]["lightgbm"],
        }
        for stage, specification in contracts.items():
            missing = sorted(
                set(specification.get("feature_columns", [])) - available
            )
            if missing:
                raise ValueError(
                    f"{stage} features are absent from the data contract: {missing}"
                )
        return model

    def run(
        self,
        artifact_root: str | Path | None = None,
        run_adaptive: bool = True,
    ) -> Path:
        output = self._create_output_dir()
        resolved = self.validate()
        write_json(resolved, output / "resolved_lightgbm_only_model_config.json")
        write_json(
            self._composition_manifest(resolved), output / "composition_manifest.json"
        )

        training_run_root: Path | None = None
        if artifact_root is None:
            artifact, training_run_root = self._run_training(output, resolved)
        else:
            artifact = self._resolve(artifact_root)
            self._validate_artifact_root(artifact, require_test=self.evaluate_test)

        component_metrics = self._component_metrics(artifact)
        component_metrics.to_csv(output / "component_metrics.csv", index=False)

        comparison_output: Path | None = None
        if run_adaptive:
            if not self.evaluate_test:
                raise ValueError(
                    "Adaptive comparison requires --evaluate-test because the "
                    "comparison contract audits both validation and test artifacts"
                )
            comparison_output = self._run_adaptive_comparison(output, artifact)

        self._write_report(
            output, artifact, component_metrics, comparison_output
        )
        manifest = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "pipeline_output": str(output),
            "training_run_root": (
                None if training_run_root is None else str(training_run_root)
            ),
            "model_artifact_root": str(artifact),
            "adaptive_comparison_output": (
                None if comparison_output is None else str(comparison_output)
            ),
            "test_evaluated": self.evaluate_test,
            "source_files_modified": False,
        }
        write_json(manifest, output / "pipeline_manifest.json")
        (output.parent / "LATEST.txt").write_text(
            str(output) + "\n", encoding="utf-8"
        )
        return output

    def _run_training(
        self, output: Path, resolved_model: dict[str, Any]
    ) -> tuple[Path, Path]:
        # Import lazily so --validate-only does not initialize plotting/training
        # backends or create caches.
        from src.training.experiment_runner import ExperimentRunner

        experiment = deepcopy(self.config)
        experiment.pop("model_composition", None)
        experiment.pop("adaptive_comparison_config", None)
        experiment["output_root"] = str(output / "training")
        experiment["evaluate_test"] = self.evaluate_test
        experiment["models"] = ["spike_uplift_hurdle"]
        experiment["model_configs"] = {
            "spike_uplift_hurdle": resolved_model
        }
        runner = ExperimentRunner(experiment, project_root=self.project_root)
        summary, _ = runner.run()
        if summary.empty or not (summary["status"] == "completed").all():
            raise RuntimeError("LightGBM-only P95 training did not complete")
        artifact = runner.store.run_root / "spike_uplift_hurdle"
        self._validate_artifact_root(artifact, require_test=self.evaluate_test)
        return artifact, runner.store.run_root

    def _run_adaptive_comparison(
        self, output: Path, artifact: Path
    ) -> Path:
        template = self._load_config(self.config["adaptive_comparison_config"])
        self._resolve_comparison_sources(template)
        comparison_config = build_lightgbm_only_comparison_config(
            template,
            artifact,
            output / "adaptive_comparison",
            self.evaluate_test,
        )
        resolved_path = write_json(
            comparison_config, output / "resolved_adaptive_comparison_config.json"
        )
        # Legacy frozen LightGBM boosters are evaluated in a fresh interpreter.
        # This avoids mixing them in-memory with the just-trained LightGBM run.
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.stage1_stage2_adaptive_comparison_main",
                "--config",
                str(resolved_path),
                "--evaluate-test",
            ],
            cwd=self.project_root,
            check=True,
        )
        latest = Path(comparison_config["output_root"]) / "LATEST.txt"
        if not latest.exists():
            raise FileNotFoundError("Adaptive comparison did not publish LATEST.txt")
        comparison_output = Path(latest.read_text(encoding="utf-8").strip())
        if not comparison_output.exists():
            raise FileNotFoundError(
                f"Adaptive comparison output is missing: {comparison_output}"
            )
        return comparison_output

    def _resolve_comparison_sources(self, template: dict[str, Any]) -> None:
        template["raw_data"] = {
            key: str(self._resolve(value))
            for key, value in template["raw_data"].items()
        }
        for specification in template.get("stage1_candidates", {}).values():
            for key in ("artifact_root", "data_manifest", "cv_calendar"):
                if key in specification:
                    specification[key] = str(self._resolve(specification[key]))

    def _component_metrics(self, artifact: Path) -> pd.DataFrame:
        data_config = self._load_config(
            self.config.get("data_config", "configs/data_spike_uplift.yaml")
        )
        target_name = data_config["target"]["regression"]
        rows: list[dict[str, Any]] = []
        splits = [("validation", "valid", "validation_model.joblib")]
        if self.evaluate_test:
            splits.append(("test", "test", "final_model.joblib"))
        for split, data_key, model_name in splits:
            frame = pd.read_parquet(self._resolve(data_config["paths"][data_key]))
            target = frame[target_name].to_numpy(float)
            with warnings.catch_warnings():
                warnings.simplefilter("default")
                model = joblib.load(artifact / model_name)

            occurrence_actual = (target > 0).astype("int8")
            occurrence_probability = np.clip(
                model.predict_positive_probability(frame), 0.0, 1.0
            )
            rows.append(
                self._classification_row(
                    split,
                    "occurrence_classifier",
                    occurrence_actual,
                    occurrence_probability,
                    float(model.threshold),
                )
            )

            positive = target > 0
            spike_all = model._spike_labels(frame, target)
            spike_actual = spike_all[positive].astype("int8")
            spike_probability = np.clip(
                model.predict_spike_probability(frame.loc[positive]), 0.0, 1.0
            )
            rows.append(
                self._classification_row(
                    split,
                    "spike_classifier",
                    spike_actual,
                    spike_probability,
                    float(model.spike_probability_threshold),
                )
            )

            for regime, mask in (
                ("normal_quantity_tweedie", positive & ~spike_all),
                ("spike_quantity_tweedie", positive & spike_all),
            ):
                key = "normal" if regime.startswith("normal") else "spike"
                prediction = np.clip(
                    getattr(model, f"{key}_regressors")["lightgbm"].predict(
                        frame.loc[mask]
                    ),
                    0.0,
                    None,
                )
                rows.append(
                    {
                        "split": split,
                        "stage": regime,
                        "metric_type": "regression",
                        "rows": int(mask.sum()),
                        "positive_rate": np.nan,
                        "threshold": np.nan,
                        **regression_metrics(target[mask], prediction),
                    }
                )
        return pd.DataFrame(rows)

    @staticmethod
    def _classification_row(split, stage, actual, probability, threshold):
        return {
            "split": split,
            "stage": stage,
            "metric_type": "classification",
            "rows": len(actual),
            "positive_rate": float(np.mean(actual)),
            "threshold": threshold,
            **classification_metrics(
                actual, probability >= threshold, probability
            ),
        }

    def _write_report(
        self,
        output: Path,
        artifact: Path,
        component_metrics: pd.DataFrame,
        comparison_output: Path | None,
    ) -> None:
        columns = [
            "split",
            "stage",
            "rows",
            "threshold",
            "f1",
            "roc_auc",
            "pr_auc",
            "wmape",
            "normalized_bias",
        ]
        component_display = component_metrics.reindex(columns=columns)
        lines = [
            "# LightGBM-only Dynamic-P95 Pipeline",
            "",
            "## Architecture",
            "",
            "- Sale/no-sale: LightGBM classifier.",
            "- Spike/normal: LightGBM classifier with the unchanged hierarchical P95 rule.",
            "- Quantity: separate LightGBM Tweedie experts for normal and spike regimes.",
            "- Spike mixing remains probabilistic; the occurrence hurdle remains hard-thresholded.",
            "",
            f"Model artifacts: `{artifact}`",
            "",
            "## Component metrics",
            "",
            self._markdown_table(component_display),
        ]
        if comparison_output is not None:
            summary = pd.read_csv(comparison_output / "comparison_summary.csv")
            selected_columns = [
                "candidate",
                "stage1_validation_wmape",
                "stage1_test_wmape",
                "stage2_validation_adaptive_wmape",
                "stage2_test_adaptive_wmape",
                "stage2_validation_rank",
                "stage2_test_rank",
            ]
            lines.extend(
                [
                    "",
                    "## End-to-end comparison",
                    "",
                    "Validation is the selection split; test is descriptive only.",
                    "",
                    self._markdown_table(summary.reindex(columns=selected_columns)),
                    "",
                    f"Full Adaptive comparison: `{comparison_output}`",
                ]
            )
        lines.extend(
            [
                "",
                "## Interpretation rule",
                "",
                "A production replacement requires lower validation WMAPE, consistent locked-test behavior, and a paired bootstrap interval that does not contradict the claimed gain.",
                "",
            ]
        )
        (output / "pipeline_report.md").write_text(
            "\n".join(lines), encoding="utf-8"
        )

    def _composition_manifest(self, resolved: dict[str, Any]) -> dict[str, Any]:
        composition = self.config["model_composition"]
        return {
            "architecture": {
                "occurrence_classifier": "lightgbm",
                "spike_classifier": "lightgbm",
                "normal_quantity": "lightgbm_tweedie",
                "spike_quantity": "lightgbm_tweedie",
            },
            "dynamic_p95_contract": {
                key: deepcopy(resolved.get(key)) for key in P95_CONTRACT_KEYS
            },
            "configuration_sources": {
                key: str(self._resolve(value))
                for key, value in composition.items()
            },
            "source_files_modified": False,
        }

    @staticmethod
    def _markdown_table(frame: pd.DataFrame) -> str:
        def render(value):
            if pd.isna(value):
                return "NA"
            if isinstance(value, (float, np.floating)):
                return f"{float(value):.6f}"
            return str(value)

        headers = [str(column) for column in frame.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        for row in frame.itertuples(index=False, name=None):
            lines.append("| " + " | ".join(render(value) for value in row) + " |")
        return "\n".join(lines)

    def _validate_artifact_root(self, root: Path, require_test: bool) -> None:
        required = [
            "cv_fold_metrics.csv",
            "result_summary.json",
            "validation_model.joblib",
            "validation/validation_predictions.parquet",
            "final_model.joblib",
        ]
        if require_test:
            required.append("test/test_predictions.parquet")
        missing = [name for name in required if not (root / name).exists()]
        if missing:
            raise FileNotFoundError(
                f"LightGBM-only artifact root is incomplete: {missing}"
            )

    def _create_output_dir(self) -> Path:
        root = self._resolve(
            self.config.get(
                "output_root", "outputs/thesis_analysis/p95_lightgbm_only"
            )
        )
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = root / run_id
        output.mkdir(parents=True, exist_ok=False)
        return output

    def _load_config(self, supplied: str | Path) -> dict[str, Any]:
        return ConfigLoader.load(self._resolve(supplied))

    def _load_json(self, supplied: str | Path) -> dict[str, Any]:
        payload = json.loads(self._resolve(supplied).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError(f"Parameter artifact must be a JSON object: {supplied}")
        return payload

    def _resolve(self, supplied: str | Path) -> Path:
        candidate = Path(supplied)
        return candidate if candidate.is_absolute() else self.project_root / candidate
