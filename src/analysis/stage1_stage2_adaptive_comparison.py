"""Isolated end-to-end comparison of Stage-1 sources under Adaptive Stage-2.

The production experiment files are read-only inputs.  Missing temporal OOF
predictions may be reconstructed from already-fitted fold models, and every
derived artifact is written below a dedicated thesis-analysis output directory.
"""

from __future__ import annotations

import glob
import json
import math
import platform
from copy import deepcopy
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.evaluation.metrics import regression_metrics, wmape
from src.evaluation.probabilistic import probabilistic_metrics
from src.features.company_week_dataset import CompanyWeekDatasetBuilder
from src.training.time_series_cv import ExpandingWindowSplitter


REGRESSION_METRICS = (
    "wmape",
    "smape",
    "mae",
    "rmse",
    "rmsle",
    "normalized_bias",
)


class Stage1Stage2AdaptiveComparison:
    """Compare frozen Stage-1 candidates with an identical Adaptive Stage-2."""

    def __init__(self, config: dict[str, Any], project_root: str | Path = "."):
        self.config = deepcopy(config)
        self.project_root = Path(project_root).resolve()
        self.date_column = str(self.config.get("date_column", "week_start_date"))
        self.sku_column = str(self.config.get("sku_column", "sku"))
        self.company_column = str(self.config.get("company_column", "company_name"))
        self.buycat_column = str(self.config.get("buycat_column", "buycat_name"))
        self.target = str(self.config.get("target", "target_next_week_qty"))
        self.evaluate_test = bool(self.config.get("evaluate_test", False))
        self._validate_config()

    def run(self) -> Path:
        output_dir = self._create_output_dir()
        raw = self._load_raw_data()
        candidate_payloads: dict[str, dict[str, Any]] = {}
        audit_rows: list[dict[str, Any]] = []
        stage1_rows: list[dict[str, Any]] = []
        metric_rows: list[dict[str, Any]] = []
        fold_rows: list[dict[str, Any]] = []
        prediction_rows: list[pd.DataFrame] = []

        for candidate, specification in self.config["stage1_candidates"].items():
            standardized_root = output_dir / "standardized_stage1" / candidate
            paths, source_audit = self._prepare_stage1_candidate(
                candidate,
                specification,
                raw,
                standardized_root,
            )
            audit_rows.extend(source_audit)
            stage1_metrics = self._stage1_metrics(candidate, paths)
            stage1_rows.extend(stage1_metrics)

            company_paths = self._build_company_dataset(
                candidate, paths, output_dir / "company_week_datasets" / candidate
            )
            company_frames = {
                split: pd.read_parquet(path)
                for split, path in company_paths.items()
            }
            rows, cv_rows = self._company_metrics(candidate, company_frames)
            metric_rows.extend(rows)
            fold_rows.extend(cv_rows)
            prediction_rows.extend(
                self._company_prediction_tables(candidate, company_frames)
            )
            candidate_payloads[candidate] = {
                "specification": deepcopy(specification),
                "stage1_paths": {key: str(value) for key, value in paths.items()},
                "company_paths": {
                    key: str(value) for key, value in company_paths.items()
                },
                "company_frames": company_frames,
                "source_summary": self._source_result_summary(specification),
            }

        source_audit = pd.DataFrame(audit_rows)
        source_audit.to_csv(output_dir / "source_oof_audit.csv", index=False)
        self._require_successful_audit(source_audit)

        stage1_table = pd.DataFrame(stage1_rows)
        stage1_table.to_csv(output_dir / "stage1_sku_metrics.csv", index=False)
        metrics_table = pd.DataFrame(metric_rows)
        metrics_table.to_csv(output_dir / "stage2_metrics_by_split.csv", index=False)
        fold_table = pd.DataFrame(fold_rows)
        fold_table.to_csv(output_dir / "stage2_cv_fold_metrics.csv", index=False)

        predictions = pd.concat(prediction_rows, ignore_index=True)
        predictions.to_parquet(
            output_dir / "company_week_predictions.parquet", index=False
        )

        summary = self._comparison_summary(
            candidate_payloads, stage1_table, metrics_table, fold_table
        )
        summary.to_csv(output_dir / "comparison_summary.csv", index=False)

        bootstrap, weekly = self._paired_comparisons(candidate_payloads)
        bootstrap.to_csv(output_dir / "paired_bootstrap.csv", index=False)
        weekly.to_csv(output_dir / "weekly_comparison.csv", index=False)
        decision = self._decision(summary, bootstrap)
        self._write_json(decision, output_dir / "decision.json")

        self._make_plots(output_dir, metrics_table, weekly)
        self._write_report(output_dir, summary, bootstrap, decision)
        self._write_metadata(output_dir, candidate_payloads, raw)
        (output_dir.parent / "LATEST.txt").write_text(
            str(output_dir) + "\n", encoding="utf-8"
        )
        return output_dir

    def _validate_config(self) -> None:
        candidates = self.config.get("stage1_candidates", {})
        if len(candidates) < 2:
            raise ValueError("At least two Stage-1 candidates are required")
        comparison = self.config.get("comparison", {})
        reference = comparison.get("reference")
        challenger = comparison.get("challenger")
        if reference not in candidates or challenger not in candidates:
            raise ValueError("Comparison reference and challenger must be candidates")
        if reference == challenger:
            raise ValueError("Comparison candidates must be different")
        if not self.config.get("raw_data"):
            raise ValueError("raw_data paths are required")

    def _load_raw_data(self) -> dict[str, pd.DataFrame]:
        output = {}
        for split, supplied in self.config["raw_data"].items():
            frame = pd.read_parquet(self._resolve(supplied))
            frame[self.date_column] = pd.to_datetime(
                frame[self.date_column], errors="raise"
            )
            keys = [self.sku_column, self.date_column]
            if frame.duplicated(keys).any():
                raise ValueError(f"Raw {split} data contains duplicate SKU-week keys")
            output[split] = frame
        return output

    def _prepare_stage1_candidate(
        self,
        candidate: str,
        specification: dict[str, Any],
        raw: dict[str, pd.DataFrame],
        destination: Path,
    ) -> tuple[dict[str, Path], list[dict[str, Any]]]:
        destination.mkdir(parents=True, exist_ok=True)
        train_destination = destination / "train"
        train_destination.mkdir(parents=True, exist_ok=True)
        mode = specification.get("oof_mode", "existing_predictions")
        if mode == "regenerate_from_fold_models":
            train_paths, audit = self._regenerate_oof(
                candidate, specification, raw["train"], train_destination
            )
        elif mode == "existing_predictions":
            train_paths, audit = self._normalize_existing_oof(
                candidate, specification, raw["train"], train_destination
            )
        else:
            raise ValueError(f"Unsupported OOF mode for {candidate}: {mode}")

        artifact_root = self._resolve(specification["artifact_root"])
        validation = self._normalize_prediction_file(
            artifact_root / specification["validation"],
            raw["valid"],
            destination / "validation_predictions.parquet",
        )
        test = self._normalize_prediction_file(
            artifact_root / specification["test"],
            raw["test"],
            destination / "test_predictions.parquet",
        )
        return {
            "root": destination,
            "train_glob": train_destination / "fold_*_predictions.parquet",
            "validation": validation,
            "test": test,
            "train_files": train_paths,
        }, audit

    def _regenerate_oof(
        self,
        candidate: str,
        specification: dict[str, Any],
        raw_train: pd.DataFrame,
        destination: Path,
    ) -> tuple[list[Path], list[dict[str, Any]]]:
        artifact_root = self._resolve(specification["artifact_root"])
        manifest = json.loads(
            self._resolve(specification["data_manifest"]).read_text(encoding="utf-8")
        )
        calendar = pd.read_csv(self._resolve(specification["cv_calendar"]))
        recorded = pd.read_csv(artifact_root / specification["cv_metrics"])
        feature_columns = list(manifest["feature_columns"])
        missing = sorted(set(feature_columns) - set(raw_train.columns))
        if missing:
            raise ValueError(f"{candidate} OOF regeneration is missing: {missing}")

        paths: list[Path] = []
        audit: list[dict[str, Any]] = []
        dates = raw_train[self.date_column]
        tolerance = float(self.config.get("oof_wmape_tolerance", 1e-10))
        for row in calendar.itertuples(index=False):
            fold = int(row.fold)
            mask = (dates >= pd.Timestamp(row.validation_start)) & (
                dates <= pd.Timestamp(row.validation_end)
            )
            fold_frame = raw_train.loc[mask].copy()
            model_path = artifact_root / specification["fold_model_pattern"].format(
                fold=fold
            )
            model = joblib.load(model_path)
            prediction = np.clip(
                np.asarray(model.predict(fold_frame[feature_columns]), dtype=float),
                0.0,
                None,
            )
            output = self._base_prediction_frame(fold_frame, prediction)
            probability = model.predict_positive_probability(fold_frame[feature_columns])
            if probability is not None:
                output["positive_probability"] = np.clip(
                    np.asarray(probability, dtype=float), 0.0, 1.0
                )
            path = destination / f"fold_{fold:02d}_predictions.parquet"
            output.to_parquet(path, index=False)
            paths.append(path)

            recreated = wmape(output["actual"], output["prediction"])
            saved_row = recorded.loc[recorded["fold"].astype(int) == fold]
            if len(saved_row) != 1:
                raise ValueError(f"Recorded fold metric is unavailable: {candidate}/{fold}")
            saved = float(saved_row.iloc[0]["wmape"])
            audit.append(
                {
                    "candidate": candidate,
                    "fold": fold,
                    "mode": "regenerated_from_frozen_model",
                    "rows": len(output),
                    "recorded_wmape": saved,
                    "recreated_wmape": recreated,
                    "absolute_difference": abs(saved - recreated),
                    "passed": bool(abs(saved - recreated) <= tolerance),
                    "source_model": str(model_path),
                    "prediction_artifact": str(path),
                }
            )
        return paths, audit

    def _normalize_existing_oof(
        self,
        candidate: str,
        specification: dict[str, Any],
        raw_train: pd.DataFrame,
        destination: Path,
    ) -> tuple[list[Path], list[dict[str, Any]]]:
        artifact_root = self._resolve(specification["artifact_root"])
        sources = sorted(glob.glob(str(artifact_root / specification["train_oof_glob"])))
        if not sources:
            raise FileNotFoundError(f"No OOF predictions found for {candidate}")
        recorded = pd.read_csv(artifact_root / specification["cv_metrics"])
        tolerance = float(self.config.get("oof_wmape_tolerance", 1e-10))
        paths: list[Path] = []
        audit: list[dict[str, Any]] = []
        for fold, supplied in enumerate(sources, start=1):
            path = self._normalize_prediction_file(
                Path(supplied),
                raw_train,
                destination / f"fold_{fold:02d}_predictions.parquet",
            )
            frame = pd.read_parquet(path)
            recreated = wmape(frame["actual"], frame["prediction"])
            saved_row = recorded.loc[recorded["fold"].astype(int) == fold]
            if len(saved_row) != 1:
                raise ValueError(f"Recorded fold metric is unavailable: {candidate}/{fold}")
            saved = float(saved_row.iloc[0]["wmape"])
            audit.append(
                {
                    "candidate": candidate,
                    "fold": fold,
                    "mode": "copied_existing_oof",
                    "rows": len(frame),
                    "recorded_wmape": saved,
                    "recreated_wmape": recreated,
                    "absolute_difference": abs(saved - recreated),
                    "passed": bool(abs(saved - recreated) <= tolerance),
                    "source_model": "",
                    "prediction_artifact": str(path),
                }
            )
            paths.append(path)
        return paths, audit

    def _normalize_prediction_file(
        self, source: Path, raw: pd.DataFrame, destination: Path
    ) -> Path:
        prediction = pd.read_parquet(source).copy()
        prediction[self.date_column] = pd.to_datetime(
            prediction[self.date_column], errors="raise"
        )
        required = {self.date_column, "actual", "prediction"}
        missing = sorted(required - set(prediction.columns))
        if missing:
            raise ValueError(f"Prediction artifact {source} is missing: {missing}")

        # Older fold artifacts omitted metadata when full_fold_reports=false.
        # Restore SKU identity only after proving positional alignment with the
        # preserved date and target arrays; otherwise fail instead of guessing.
        if self.sku_column not in prediction:
            fold_dates = prediction[self.date_column].drop_duplicates()
            raw_rows = raw.loc[raw[self.date_column].isin(fold_dates)].copy()
            same_length = len(raw_rows) == len(prediction)
            same_dates = same_length and np.array_equal(
                raw_rows[self.date_column].to_numpy(),
                prediction[self.date_column].to_numpy(),
            )
            same_targets = same_length and np.allclose(
                raw_rows[self.target].to_numpy(float),
                prediction["actual"].to_numpy(float),
                equal_nan=True,
            )
            if not (same_dates and same_targets):
                raise ValueError(
                    "Metadata-free prediction rows cannot be safely aligned "
                    f"with raw data: {source}"
                )
            prediction.insert(
                1, self.sku_column, raw_rows[self.sku_column].to_numpy()
            )

        keys = [self.sku_column, self.date_column]
        if prediction.duplicated(keys).any():
            raise ValueError(f"Prediction artifact has duplicate keys: {source}")

        identity = raw[
            [
                *keys,
                self.company_column,
                self.buycat_column,
                self.target,
            ]
        ].rename(
            columns={
                self.company_column: "__raw_company",
                self.buycat_column: "__raw_buycat",
                self.target: "__raw_target",
            }
        )
        merged = prediction.merge(identity, on=keys, how="left", validate="one_to_one")
        if len(merged) != len(prediction) or merged["__raw_target"].isna().any():
            raise ValueError(f"Prediction keys do not match raw data: {source}")
        if not np.allclose(
            merged["actual"].to_numpy(float), merged["__raw_target"].to_numpy(float)
        ):
            raise ValueError(f"Prediction targets differ from raw data: {source}")

        for column, raw_column in (
            (self.company_column, "__raw_company"),
            (self.buycat_column, "__raw_buycat"),
        ):
            if column in merged:
                supplied = merged[column].astype("string").fillna("__MISSING__")
                expected = merged[raw_column].astype("string").fillna("__MISSING__")
                if not supplied.equals(expected):
                    raise ValueError(f"Prediction identity differs from raw data: {source}")
            else:
                merged[column] = merged[raw_column]
        merged.drop(
            columns=["__raw_company", "__raw_buycat", "__raw_target"], inplace=True
        )
        merged.sort_values(keys, inplace=True, ignore_index=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(destination, index=False)
        return destination

    def _base_prediction_frame(
        self, raw: pd.DataFrame, prediction: np.ndarray
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {
                self.date_column: raw[self.date_column].to_numpy(),
                self.sku_column: raw[self.sku_column].to_numpy(),
                self.company_column: raw[self.company_column].to_numpy(),
                self.buycat_column: raw[self.buycat_column].to_numpy(),
                "actual": raw[self.target].to_numpy(float),
                "prediction": prediction,
            }
        )

    def _build_company_dataset(
        self, candidate: str, paths: dict[str, Any], destination: Path
    ) -> dict[str, Path]:
        settings = {
            "stage1_artifacts": {
                "root": str(paths["root"]),
                "train_oof_glob": "train/fold_*_predictions.parquet",
                "validation": "validation_predictions.parquet",
                "test": "test_predictions.parquet",
            },
            "raw_data": {
                key: str(self._resolve(value))
                for key, value in self.config["raw_data"].items()
            },
            "output_dir": str(destination),
            "date_column": self.date_column,
            "sku_column": self.sku_column,
            "company_column": self.company_column,
            "target": self.target,
            **deepcopy(self.config.get("adaptive", {})),
        }
        builder = CompanyWeekDatasetBuilder(settings, project_root=self.project_root)
        return builder.build()

    def _stage1_metrics(
        self, candidate: str, paths: dict[str, Any]
    ) -> list[dict[str, Any]]:
        inputs = {
            "train_oof": pd.concat(
                [pd.read_parquet(path) for path in paths["train_files"]],
                ignore_index=True,
            ),
            "validation": pd.read_parquet(paths["validation"]),
            "test": pd.read_parquet(paths["test"]),
        }
        return [
            {
                "candidate": candidate,
                "split": split,
                "rows": len(frame),
                **regression_metrics(frame["actual"], frame["prediction"]),
            }
            for split, frame in inputs.items()
            if split != "test" or self.evaluate_test
        ]

    def _company_metrics(
        self, candidate: str, frames: dict[str, pd.DataFrame]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        for split in ("validation", "test"):
            if split == "test" and not self.evaluate_test:
                continue
            frame = frames["valid" if split == "validation" else "test"]
            for forecast, column in (
                ("bottom_up", "bottom_up_point"),
                ("adaptive", "adaptive_bottom_up_point"),
            ):
                result = {
                    "candidate": candidate,
                    "split": split,
                    "forecast": forecast,
                    "rows": len(frame),
                    **regression_metrics(frame[self.target], frame[column]),
                }
                if forecast == "adaptive":
                    result.update(
                        probabilistic_metrics(
                            frame[self.target],
                            {
                                0.10: frame["adaptive_bottom_up_p10"],
                                0.50: frame["adaptive_bottom_up_p50"],
                                0.90: frame["adaptive_bottom_up_p90"],
                            },
                        )
                    )
                rows.append(result)

        folds = ExpandingWindowSplitter(**self.config.get("stage2_cv", {})).split(
            frames["train"][self.date_column]
        )
        cv_rows: list[dict[str, Any]] = []
        for fold in folds:
            fold_frame = frames["train"].iloc[fold.valid_indices]
            for forecast, column in (
                ("bottom_up", "bottom_up_point"),
                ("adaptive", "adaptive_bottom_up_point"),
            ):
                cv_rows.append(
                    {
                        "candidate": candidate,
                        "fold": fold.number,
                        "forecast": forecast,
                        "validation_start": fold.valid_start,
                        "validation_end": fold.valid_end,
                        "rows": len(fold_frame),
                        **regression_metrics(fold_frame[self.target], fold_frame[column]),
                    }
                )
        return rows, cv_rows

    def _company_prediction_tables(
        self, candidate: str, frames: dict[str, pd.DataFrame]
    ) -> list[pd.DataFrame]:
        output = []
        for split, key in (("train_oof", "train"), ("validation", "valid"), ("test", "test")):
            if split == "test" and not self.evaluate_test:
                continue
            frame = frames[key]
            table = frame[
                [
                    self.company_column,
                    self.date_column,
                    self.target,
                    "bottom_up_point",
                    "adaptive_bottom_up_point",
                    "adaptive_bottom_up_p10",
                    "adaptive_bottom_up_p50",
                    "adaptive_bottom_up_p90",
                    "adaptive_correction_factor_8w",
                ]
            ].copy()
            table.insert(0, "split", split)
            table.insert(0, "candidate", candidate)
            output.append(table)
        return output

    def _comparison_summary(
        self,
        payloads: dict[str, dict[str, Any]],
        stage1: pd.DataFrame,
        stage2: pd.DataFrame,
        folds: pd.DataFrame,
    ) -> pd.DataFrame:
        rows = []
        for candidate, payload in payloads.items():
            source = payload["source_summary"]
            row: dict[str, Any] = {
                "candidate": candidate,
                "stage1_source_cv_wmape_mean": source.get("cv_wmape_mean", np.nan),
                "stage1_source_cv_wmape_std": source.get("cv_wmape_std", np.nan),
                "stage1_source_runtime_seconds": source.get("runtime_seconds", np.nan),
            }
            for split in ("train_oof", "validation", "test"):
                match = stage1.loc[
                    (stage1["candidate"] == candidate) & (stage1["split"] == split)
                ]
                if len(match):
                    row[f"stage1_{split}_wmape"] = float(match.iloc[0]["wmape"])
            candidate_folds = folds.loc[
                (folds["candidate"] == candidate)
                & (folds["forecast"] == "adaptive")
            ]
            row["stage2_adaptive_cv_wmape_mean"] = candidate_folds["wmape"].mean()
            row["stage2_adaptive_cv_wmape_std"] = candidate_folds["wmape"].std(ddof=1)
            for split in ("validation", "test"):
                for forecast in ("bottom_up", "adaptive"):
                    match = stage2.loc[
                        (stage2["candidate"] == candidate)
                        & (stage2["split"] == split)
                        & (stage2["forecast"] == forecast)
                    ]
                    if not len(match):
                        continue
                    metric = match.iloc[0]
                    prefix = f"stage2_{split}_{forecast}"
                    for name in REGRESSION_METRICS:
                        row[f"{prefix}_{name}"] = float(metric[name])
                    if forecast == "adaptive":
                        for name in (
                            "p50_wmape",
                            "prediction_interval_80_coverage",
                            "normalized_wis_80",
                        ):
                            row[f"{prefix}_{name}"] = float(metric[name])
                bottom = row.get(f"stage2_{split}_bottom_up_wmape")
                adaptive = row.get(f"stage2_{split}_adaptive_wmape")
                if bottom is not None and adaptive is not None:
                    row[f"stage2_{split}_adaptive_absolute_gain"] = bottom - adaptive
                    row[f"stage2_{split}_adaptive_relative_gain"] = (
                        (bottom - adaptive) / bottom if bottom else np.nan
                    )
            rows.append(row)
        result = pd.DataFrame(rows)
        result["stage2_validation_rank"] = result[
            "stage2_validation_adaptive_wmape"
        ].rank(method="min")
        if "stage2_test_adaptive_wmape" in result:
            result["stage2_test_rank"] = result[
                "stage2_test_adaptive_wmape"
            ].rank(method="min")
        return result.sort_values("stage2_validation_rank", ignore_index=True)

    def _paired_comparisons(
        self, payloads: dict[str, dict[str, Any]]
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        settings = self.config.get("comparison", {})
        reference = str(settings["reference"])
        challenger = str(settings["challenger"])
        iterations = int(settings.get("bootstrap_iterations", 5000))
        block_weeks = int(settings.get("block_weeks", 4))
        seed = int(settings.get("random_seed", 42))
        splits = ["validation"] + (["test"] if self.evaluate_test else [])
        rows: list[dict[str, Any]] = []
        weekly_rows: list[pd.DataFrame] = []

        for split_index, split in enumerate(splits):
            key = "valid" if split == "validation" else "test"
            reference_frame = payloads[reference]["company_frames"][key]
            challenger_frame = payloads[challenger]["company_frames"][key]
            aligned = self._align_company_frames(
                reference_frame, challenger_frame, reference, challenger
            )
            paired = paired_moving_block_bootstrap(
                aligned["actual"],
                aligned["reference_prediction"],
                aligned["challenger_prediction"],
                aligned[self.date_column],
                iterations=iterations,
                block_weeks=block_weeks,
                random_seed=seed + split_index,
            )
            rows.append(
                {
                    "comparison_type": "between_stage1_sources_after_adaptive",
                    "split": split,
                    "reference": reference,
                    "challenger": challenger,
                    **paired,
                }
            )
            weekly_rows.append(
                self._weekly_comparison(aligned, split, reference, challenger)
            )

            for candidate_index, candidate in enumerate((reference, challenger)):
                frame = payloads[candidate]["company_frames"][key]
                within = paired_moving_block_bootstrap(
                    frame[self.target],
                    frame["bottom_up_point"],
                    frame["adaptive_bottom_up_point"],
                    frame[self.date_column],
                    iterations=iterations,
                    block_weeks=block_weeks,
                    random_seed=seed + 100 + split_index * 10 + candidate_index,
                )
                rows.append(
                    {
                        "comparison_type": "within_source_adaptive_gain",
                        "split": split,
                        "reference": f"{candidate}:bottom_up",
                        "challenger": f"{candidate}:adaptive",
                        **within,
                    }
                )
        return pd.DataFrame(rows), pd.concat(weekly_rows, ignore_index=True)

    def _align_company_frames(
        self,
        reference_frame: pd.DataFrame,
        challenger_frame: pd.DataFrame,
        reference: str,
        challenger: str,
    ) -> pd.DataFrame:
        keys = [self.company_column, self.date_column]
        left = reference_frame[
            [*keys, self.target, "adaptive_bottom_up_point"]
        ].rename(
            columns={
                self.target: "actual",
                "adaptive_bottom_up_point": "reference_prediction",
            }
        )
        right = challenger_frame[
            [*keys, self.target, "adaptive_bottom_up_point"]
        ].rename(
            columns={
                self.target: "challenger_actual",
                "adaptive_bottom_up_point": "challenger_prediction",
            }
        )
        aligned = left.merge(right, on=keys, how="inner", validate="one_to_one")
        if len(aligned) != len(left) or len(aligned) != len(right):
            raise ValueError(f"Company-week keys differ: {reference} vs {challenger}")
        if not np.allclose(aligned["actual"], aligned["challenger_actual"]):
            raise ValueError(f"Company-week targets differ: {reference} vs {challenger}")
        return aligned.drop(columns="challenger_actual")

    def _weekly_comparison(
        self,
        aligned: pd.DataFrame,
        split: str,
        reference: str,
        challenger: str,
    ) -> pd.DataFrame:
        rows = []
        for date, group in aligned.groupby(self.date_column, sort=True):
            reference_wmape = wmape(group["actual"], group["reference_prediction"])
            challenger_wmape = wmape(group["actual"], group["challenger_prediction"])
            rows.append(
                {
                    "split": split,
                    self.date_column: date,
                    "reference": reference,
                    "challenger": challenger,
                    "reference_wmape": reference_wmape,
                    "challenger_wmape": challenger_wmape,
                    "wmape_delta_reference_minus_challenger": (
                        reference_wmape - challenger_wmape
                    ),
                }
            )
        return pd.DataFrame(rows)

    def _decision(
        self, summary: pd.DataFrame, bootstrap: pd.DataFrame
    ) -> dict[str, Any]:
        settings = self.config["comparison"]
        primary_split = str(
            settings.get(
                "primary_split",
                "test" if self.evaluate_test else "validation",
            )
        )
        if primary_split not in {"validation", "test"}:
            raise ValueError("comparison.primary_split must be validation or test")
        if primary_split == "test" and not self.evaluate_test:
            raise ValueError("Test cannot be primary when test evaluation is disabled")
        pair = bootstrap.loc[
            (bootstrap["comparison_type"] == "between_stage1_sources_after_adaptive")
            & (bootstrap["split"] == primary_split)
        ].iloc[0]
        reference = str(settings["reference"])
        challenger = str(settings["challenger"])
        verdict = bootstrap_verdict(
            float(pair["delta_ci_lower"]), float(pair["delta_ci_upper"])
        )
        if verdict == "challenger":
            winner = challenger
        elif verdict == "reference":
            winner = reference
        else:
            winner = "inconclusive"
        return {
            "primary_split": primary_split,
            "reference": reference,
            "challenger": challenger,
            "delta_definition": "WMAPE(reference) - WMAPE(challenger)",
            "delta_wmape": float(pair["delta_wmape"]),
            "delta_ci_lower": float(pair["delta_ci_lower"]),
            "delta_ci_upper": float(pair["delta_ci_upper"]),
            "probability_challenger_better": float(
                pair["probability_challenger_better"]
            ),
            "bootstrap_verdict": verdict,
            "winner": winner,
            "selection_warning": (
                "Test is a descriptive final-period comparison and must not be used "
                "for additional tuning after this decision."
                if self.evaluate_test
                else "Test was not evaluated."
            ),
        }

    def _source_result_summary(self, specification: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve(specification["artifact_root"]) / specification.get(
            "result_summary", "result_summary.json"
        )
        return json.loads(path.read_text(encoding="utf-8"))

    def _require_successful_audit(self, audit: pd.DataFrame) -> None:
        if audit.empty or not audit["passed"].all():
            failures = audit.loc[~audit["passed"]] if len(audit) else audit
            raise RuntimeError(
                "OOF prediction audit failed:\n" + failures.to_string(index=False)
            )

    def _write_metadata(
        self,
        output_dir: Path,
        payloads: dict[str, dict[str, Any]],
        raw: dict[str, pd.DataFrame],
    ) -> None:
        manifest = {
            "run_id": output_dir.name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "test_evaluated": self.evaluate_test,
            "protocol": "frozen_stage1_sources_plus_identical_causal_adaptive_stage2",
            "rows": {key: len(value) for key, value in raw.items()},
            "stage1_sources": {
                candidate: {
                    "artifact_root": str(
                        self._resolve(payload["specification"]["artifact_root"])
                    ),
                    "oof_mode": payload["specification"].get("oof_mode"),
                    "source_files_are_modified": False,
                }
                for candidate, payload in payloads.items()
            },
            "output_isolation": str(output_dir),
        }
        self._write_json(self.config, output_dir / "analysis_config.json")
        self._write_json(manifest, output_dir / "analysis_manifest.json")
        self._write_json(self._environment(), output_dir / "environment.json")

    def _write_report(
        self,
        output_dir: Path,
        summary: pd.DataFrame,
        bootstrap: pd.DataFrame,
        decision: dict[str, Any],
    ) -> None:
        candidates = summary["candidate"].tolist()
        selected = summary[
            [
                "candidate",
                "stage1_source_cv_wmape_mean",
                "stage1_validation_wmape",
                *(
                    ["stage1_test_wmape"]
                    if "stage1_test_wmape" in summary
                    else []
                ),
                "stage2_validation_bottom_up_wmape",
                "stage2_validation_adaptive_wmape",
                *(
                    ["stage2_test_adaptive_wmape"]
                    if "stage2_test_adaptive_wmape" in summary
                    else []
                ),
                "stage2_validation_adaptive_relative_gain",
                *(
                    ["stage2_test_adaptive_relative_gain"]
                    if "stage2_test_adaptive_relative_gain" in summary
                    else []
                ),
            ]
        ]
        between = bootstrap.loc[
            bootstrap["comparison_type"]
            == "between_stage1_sources_after_adaptive"
        ][
            [
                "split",
                "reference",
                "challenger",
                "reference_wmape",
                "challenger_wmape",
                "delta_wmape",
                "delta_ci_lower",
                "delta_ci_upper",
                "probability_challenger_better",
                "two_sided_p_value",
            ]
        ]
        lines = [
            "# Stage-1 → Adaptive Stage-2 End-to-End Comparison",
            "",
            "All source models are frozen. Existing production code/configuration "
            "is read-only; derived artifacts live only in this output directory.",
            "",
            "## Candidates",
            "",
            *[f"- `{candidate}`" for candidate in candidates],
            "",
            "## Main metrics",
            "",
            dataframe_to_markdown(selected),
            "",
            "## Paired moving-block bootstrap",
            "",
            "Delta is `WMAPE(reference) - WMAPE(challenger)`; positive values favor "
            "the challenger. Weeks are resampled in temporal blocks and all companies "
            "within a sampled week remain paired.",
            "",
            dataframe_to_markdown(between),
            "",
            "## Decision",
            "",
            f"- Primary split: **{decision['primary_split']}**",
            f"- Point delta: **{decision['delta_wmape']:.6f}**",
            (
                "- 95% moving-block bootstrap CI: "
                f"**[{decision['delta_ci_lower']:.6f}, "
                f"{decision['delta_ci_upper']:.6f}]**"
            ),
            (
                "- Probability challenger is better: "
                f"**{decision['probability_challenger_better']:.2%}**"
            ),
            f"- Bootstrap verdict: **{decision['bootstrap_verdict']}**",
            f"- Winner: **{decision['winner']}**",
            "",
            "A confidence interval crossing zero means the available weeks do not "
            "support a doubt-free winner even if point WMAPE differs.",
            "",
            "## Reproducibility artifacts",
            "",
            "- `comparison_summary.csv`",
            "- `stage1_sku_metrics.csv`",
            "- `stage2_metrics_by_split.csv`",
            "- `stage2_cv_fold_metrics.csv`",
            "- `paired_bootstrap.csv`",
            "- `weekly_comparison.csv`",
            "- `source_oof_audit.csv`",
            "- `company_week_predictions.parquet`",
            "- `decision.json`",
            "- `analysis_manifest.json`",
            "",
        ]
        (output_dir / "comparison_report.md").write_text(
            "\n".join(lines), encoding="utf-8"
        )

    def _make_plots(
        self, output_dir: Path, metrics: pd.DataFrame, weekly: pd.DataFrame
    ) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return
        point = metrics.loc[metrics["forecast"].isin(["bottom_up", "adaptive"])].copy()
        splits = ["validation"] + (["test"] if self.evaluate_test else [])
        point = point.loc[point["split"].isin(splits)]
        labels = [
            f"{row.candidate}\n{row.split}\n{row.forecast}"
            for row in point.itertuples()
        ]
        figure, axis = plt.subplots(figsize=(max(10, len(point) * 1.25), 5))
        axis.bar(np.arange(len(point)), point["wmape"].to_numpy(float))
        axis.set_xticks(np.arange(len(point)), labels, rotation=30, ha="right")
        axis.set_ylabel("WMAPE (lower is better)")
        axis.set_title("Stage-1 source × Stage-2 forecast comparison")
        axis.grid(axis="y", alpha=0.25)
        figure.tight_layout()
        figure.savefig(output_dir / "stage2_wmape_comparison.png", dpi=180)
        plt.close(figure)

        figure, axes = plt.subplots(len(splits), 1, figsize=(11, 3.5 * len(splits)))
        axes = np.atleast_1d(axes)
        for axis, split in zip(axes, splits, strict=True):
            subset = weekly.loc[weekly["split"] == split]
            axis.axhline(0.0, color="black", linewidth=1)
            axis.plot(
                subset[self.date_column],
                subset["wmape_delta_reference_minus_challenger"],
                marker="o",
                markersize=3,
            )
            axis.set_title(f"Weekly paired WMAPE delta — {split}")
            axis.set_ylabel("reference - challenger")
            axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(output_dir / "weekly_paired_wmape_delta.png", dpi=180)
        plt.close(figure)

    def _create_output_dir(self) -> Path:
        root = self._resolve(
            self.config.get(
                "output_root",
                "outputs/thesis_analysis/stage1_stage2_adaptive_comparison",
            )
        )
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = root / run_id
        output.mkdir(parents=True, exist_ok=False)
        return output

    def _environment(self) -> dict[str, Any]:
        packages = {}
        for package in ("numpy", "pandas", "scikit-learn", "lightgbm", "pyarrow"):
            try:
                packages[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                packages[package] = None
        return {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": packages,
        }

    def _resolve(self, path: str | Path) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else self.project_root / candidate

    @staticmethod
    def _write_json(payload: Any, path: Path) -> None:
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )


def paired_moving_block_bootstrap(
    actual,
    reference_prediction,
    challenger_prediction,
    dates,
    *,
    iterations: int = 5000,
    block_weeks: int = 4,
    random_seed: int = 42,
) -> dict[str, float]:
    """Paired moving-block bootstrap for a WMAPE difference.

    The returned delta is WMAPE(reference) - WMAPE(challenger), so positive
    values favor the challenger.
    """

    actual = np.asarray(actual, dtype=float).reshape(-1)
    reference = np.asarray(reference_prediction, dtype=float).reshape(-1)
    challenger = np.asarray(challenger_prediction, dtype=float).reshape(-1)
    dates = pd.to_datetime(pd.Series(dates), errors="raise").to_numpy()
    if not (len(actual) == len(reference) == len(challenger) == len(dates)):
        raise ValueError("Paired bootstrap inputs must have equal lengths")
    if iterations < 100 or block_weeks < 1:
        raise ValueError("Bootstrap requires >=100 iterations and positive block size")
    unique_dates = np.sort(np.unique(dates))
    if len(unique_dates) < block_weeks:
        raise ValueError("block_weeks cannot exceed the available unique weeks")

    indices_by_date = {
        date: np.flatnonzero(dates == date) for date in unique_dates
    }
    rng = np.random.default_rng(random_seed)
    blocks_needed = math.ceil(len(unique_dates) / block_weeks)
    deltas = np.empty(iterations, dtype=float)
    for iteration in range(iterations):
        starts = rng.integers(0, len(unique_dates), size=blocks_needed)
        sampled_dates = []
        for start in starts:
            sampled_dates.extend(
                unique_dates[(start + np.arange(block_weeks)) % len(unique_dates)]
            )
        sampled_dates = sampled_dates[: len(unique_dates)]
        sampled_indices = np.concatenate(
            [indices_by_date[date] for date in sampled_dates]
        )
        deltas[iteration] = wmape(
            actual[sampled_indices], reference[sampled_indices]
        ) - wmape(actual[sampled_indices], challenger[sampled_indices])

    point_reference = wmape(actual, reference)
    point_challenger = wmape(actual, challenger)
    probability = float(np.mean(deltas > 0.0))
    p_value = min(1.0, 2.0 * min(probability, 1.0 - probability))
    return {
        "reference_wmape": point_reference,
        "challenger_wmape": point_challenger,
        "delta_wmape": point_reference - point_challenger,
        "delta_ci_lower": float(np.quantile(deltas, 0.025)),
        "delta_ci_upper": float(np.quantile(deltas, 0.975)),
        "probability_challenger_better": probability,
        "two_sided_p_value": p_value,
        "bootstrap_iterations": int(iterations),
        "block_weeks": int(block_weeks),
    }


def bootstrap_verdict(ci_lower: float, ci_upper: float) -> str:
    """Map a WMAPE-delta interval to a conservative winner label."""

    if ci_lower > 0.0:
        return "challenger"
    if ci_upper < 0.0:
        return "reference"
    return "inconclusive"


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    """Small dependency-free Markdown table formatter."""

    display = frame.copy()
    for column in display.select_dtypes(include=["number"]).columns:
        display[column] = display[column].map(
            lambda value: "—" if pd.isna(value) else f"{float(value):.6f}"
        )
    display = display.fillna("—").astype(str)
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join("---" for _ in display.columns) + " |"
    rows = [
        "| " + " | ".join(row) + " |"
        for row in display.to_numpy(dtype=str).tolist()
    ]
    return "\n".join([header, separator, *rows])
