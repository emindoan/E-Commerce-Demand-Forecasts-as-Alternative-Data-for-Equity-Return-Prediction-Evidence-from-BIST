"""Build a reproducible weighted ensemble from completed model artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.evaluation.calibration import select_event_threshold
from src.evaluation.evaluator import Evaluator
from src.evaluation.metrics import regression_metrics, wmape
from src.evaluation.reports import write_json
from src.models.base_model import BaseModel
from src.utils.config import ConfigLoader


class ArtifactEnsembleRunner:
    """Optimize and evaluate a convex blend of saved model predictions."""

    def __init__(self, config, project_root="."):
        self.config = dict(config)
        self.project_root = Path(project_root).resolve()
        self.keys = list(self.config.get("keys", ["sku", "week_start_date"]))
        self.target = self.config.get("target", "target_next_week_qty")
        self.date_column = self.config.get("date_column", "week_start_date")
        self.components = dict(self.config["components"])
        if len(self.components) < 2:
            raise ValueError("Artifact ensemble requires at least two components")
        run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_name = self.config.get("run_name", "weighted_ensemble")
        self.output_dir = self._resolve(
            self.config.get("output_root", "outputs/ensembles")
        ) / f"{run_stamp}_{run_name}"
        self.output_dir.mkdir(parents=True, exist_ok=False)

    def run(self, evaluate_test=False):
        calibration_frames = {
            name: self._load_prediction_files(spec["calibration_predictions"])
            for name, spec in self.components.items()
        }
        aligned = self._align_frames(calibration_frames)
        actual = aligned["actual"].to_numpy(float)
        component_predictions = {
            name: aligned[f"prediction_{name}"].to_numpy(float)
            for name in self.components
        }
        self.weights_, self.weight_search_ = self._optimize_weights(
            actual, component_predictions
        )
        ensemble_prediction = self._blend(component_predictions, self.weights_)
        ensemble_probability = self._blend_probabilities(aligned, self.weights_)
        self.event_threshold_ = float(
            self.config.get("event_probability_threshold", 0.5)
        )
        if ensemble_probability is not None:
            self.event_threshold_, self.threshold_search_ = select_event_threshold(
                actual,
                ensemble_probability,
                metric=self.config.get("threshold_metric", "f1"),
            )

        self._save_calibration_artifacts(
            aligned,
            actual,
            component_predictions,
            ensemble_prediction,
            ensemble_probability,
        )
        test_metrics = None
        if evaluate_test:
            test_metrics = self._evaluate_test()
        return self.validation_metrics_, test_metrics, self.output_dir

    def _save_calibration_artifacts(
        self,
        aligned,
        actual,
        component_predictions,
        ensemble_prediction,
        ensemble_probability,
    ):
        write_json(self.config, self.output_dir / "ensemble_config.json")
        pd.DataFrame(
            [
                {"component": name, "weight": weight}
                for name, weight in self.weights_.items()
            ]
        ).to_csv(self.output_dir / "ensemble_weights.csv", index=False)
        self.weight_search_.to_csv(
            self.output_dir / "weight_optimization.csv", index=False
        )
        if hasattr(self, "threshold_search_"):
            self.threshold_search_.to_csv(
                self.output_dir / "threshold_optimization.csv", index=False
            )
        component_rows = []
        for name, prediction in component_predictions.items():
            component_rows.append(
                {"component": name, **regression_metrics(actual, prediction)}
            )
        pd.DataFrame(component_rows).to_csv(
            self.output_dir / "component_metrics.csv", index=False
        )
        evaluator = self._evaluator()
        self.validation_metrics_ = evaluator.evaluate(
            actual,
            ensemble_prediction,
            aligned,
            self.config.get("ensemble_name", "weighted_artifact_ensemble"),
            self.output_dir / "validation",
            self.config.get("calibration_label", "validation"),
            probability=ensemble_probability,
            probability_threshold=self.event_threshold_,
        )
        write_json(
            {
                "weights": self.weights_,
                "event_threshold": self.event_threshold_,
                "validation_metrics": self.validation_metrics_,
            },
            self.output_dir / "result_summary.json",
        )
        self._update_leaderboard(self.validation_metrics_)

    def _evaluate_test(self):
        frames = {
            name: self._predict_component_test(name, spec)
            for name, spec in self.components.items()
        }
        aligned = self._align_frames(frames)
        actual = aligned["actual"].to_numpy(float)
        predictions = {
            name: aligned[f"prediction_{name}"].to_numpy(float)
            for name in self.components
        }
        prediction = self._blend(predictions, self.weights_)
        probability = self._blend_probabilities(aligned, self.weights_)
        metrics = self._evaluator().evaluate(
            actual,
            prediction,
            aligned,
            self.config.get("ensemble_name", "weighted_artifact_ensemble"),
            self.output_dir / "test",
            "test",
            probability=probability,
            probability_threshold=self.event_threshold_,
        )
        summary_path = self.output_dir / "result_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["test_metrics"] = metrics
        write_json(summary, summary_path)
        return metrics

    def _predict_component_test(self, name, spec):
        model_dir = self._resolve(spec["model_dir"])
        model = joblib.load(model_dir / "final_model.joblib")
        if not isinstance(model, BaseModel):
            raise TypeError(f"{name} final artifact is not a BaseModel")
        manifest_path = model_dir.parent / "data_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        data_config = ConfigLoader.load(self._resolve(spec["data_config"]))
        test = pd.read_parquet(self._resolve(data_config["paths"]["test"]))
        test[self.date_column] = pd.to_datetime(test[self.date_column])
        features = manifest["feature_columns"]
        missing = sorted(set(features) - set(test.columns))
        if missing:
            raise ValueError(f"{name} test data is missing model features: {missing}")
        result = test[self.keys].copy()
        for column in self._metadata_columns(test):
            if column not in result:
                result[column] = test[column].to_numpy()
        result["actual"] = test[self.target].to_numpy(float)
        result["prediction"] = np.clip(model.predict(test[features]), 0.0, None)
        probability = model.predict_positive_probability(test[features])
        if probability is not None:
            result["positive_probability"] = probability
        return result

    def _load_prediction_files(self, paths):
        supplied = [paths] if isinstance(paths, str) else list(paths)
        if not supplied:
            raise ValueError("At least one calibration prediction file is required")
        frames = []
        for path in supplied:
            frame = pd.read_parquet(self._resolve(path))
            frame[self.date_column] = pd.to_datetime(frame[self.date_column])
            required = {*self.keys, "actual", "prediction"}
            missing = sorted(required - set(frame.columns))
            if missing:
                raise ValueError(f"Prediction artifact {path} is missing: {missing}")
            frames.append(frame)
        combined = pd.concat(frames, ignore_index=True)
        if combined.duplicated(self.keys).any():
            raise ValueError("Calibration prediction keys are not unique")
        return combined

    def _align_frames(self, frames):
        reference_name = self.config.get("reference_component", next(iter(frames)))
        if reference_name not in frames:
            raise ValueError(f"Unknown reference component: {reference_name}")
        reference = frames[reference_name].copy()
        keep = [*self.keys, *self._metadata_columns(reference), "actual"]
        aligned = reference[list(dict.fromkeys(keep))].copy()
        for name, frame in frames.items():
            columns = [*self.keys, "actual", "prediction"]
            if "positive_probability" in frame:
                columns.append("positive_probability")
            renamed = frame[columns].rename(
                columns={
                    "actual": f"actual_{name}",
                    "prediction": f"prediction_{name}",
                    "positive_probability": f"probability_{name}",
                }
            )
            aligned = aligned.merge(
                renamed, on=self.keys, how="inner", validate="one_to_one"
            )
            if not np.array_equal(
                aligned["actual"].to_numpy(),
                aligned[f"actual_{name}"].to_numpy(),
            ):
                raise ValueError(f"Actual quantities differ for component {name}")
            aligned.drop(columns=f"actual_{name}", inplace=True)
        expected_rows = len(reference)
        if len(aligned) != expected_rows:
            raise ValueError(
                f"Only {len(aligned):,}/{expected_rows:,} reference rows align "
                "across components"
            )
        return aligned

    def _optimize_weights(self, actual, predictions):
        names = list(predictions)
        matrix = np.column_stack([predictions[name] for name in names])
        step = float(self.config.get("weight_step", 0.02))
        units = round(1.0 / step)
        if not np.isclose(units * step, 1.0):
            raise ValueError("weight_step must divide 1.0 exactly")
        rows = []
        for allocation in self._simplex_allocations(units, len(names)):
            weights = np.asarray(allocation, dtype=float) / units
            score = wmape(actual, matrix @ weights)
            rows.append(
                {
                    **{
                        f"weight_{name}": float(weight)
                        for name, weight in zip(names, weights, strict=True)
                    },
                    "wmape": score,
                }
            )
        table = pd.DataFrame(rows).sort_values("wmape", ignore_index=True)
        best = table.iloc[0]
        weights = {name: float(best[f"weight_{name}"]) for name in names}
        return weights, table

    @classmethod
    def _simplex_allocations(cls, units, dimensions):
        if dimensions == 1:
            yield (units,)
            return
        for first in range(units + 1):
            for remainder in cls._simplex_allocations(units - first, dimensions - 1):
                yield (first, *remainder)

    @staticmethod
    def _blend(predictions, weights):
        result = np.zeros(len(next(iter(predictions.values()))), dtype=float)
        for name, prediction in predictions.items():
            result += weights[name] * np.asarray(prediction, dtype=float)
        return np.clip(result, 0.0, None)

    def _blend_probabilities(self, aligned, weights):
        if not all(f"probability_{name}" in aligned for name in self.components):
            return None
        probabilities = {
            name: aligned[f"probability_{name}"].to_numpy(float)
            for name in self.components
        }
        return np.clip(self._blend(probabilities, weights), 0.0, 1.0)

    def _evaluator(self):
        config = ConfigLoader.load(
            self._resolve(self.config.get("evaluation_config", "configs/evaluation.yaml"))
        )
        supported = {
            "group_columns",
            "date_column",
            "quantiles",
            "event_probability_threshold",
            "quantity_positive_threshold",
            "min_group_rows",
            "save_predictions",
            "save_plots",
        }
        return Evaluator(**{key: value for key, value in config.items() if key in supported})

    def _metadata_columns(self, frame):
        configured = ConfigLoader.load(
            self._resolve(self.config.get("evaluation_config", "configs/evaluation.yaml"))
        ).get("group_columns", [])
        return [
            column
            for column in [self.date_column, *configured]
            if column in frame.columns and column not in self.keys
        ]

    def _update_leaderboard(self, metrics):
        path = self._resolve(
            self.config.get("leaderboard_path", "outputs/ensemble_leaderboard.csv")
        )
        row = pd.DataFrame(
            [
                {
                    "run_id": self.output_dir.name,
                    "ensemble": self.config.get(
                        "ensemble_name", "weighted_artifact_ensemble"
                    ),
                    **{f"validation_{key}": value for key, value in metrics.items()},
                    **{f"weight_{key}": value for key, value in self.weights_.items()},
                }
            ]
        )
        if path.exists():
            row = pd.concat([pd.read_csv(path), row], ignore_index=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        row.to_csv(path, index=False)

    def _resolve(self, path):
        candidate = Path(path)
        return candidate if candidate.is_absolute() else self.project_root / candidate
