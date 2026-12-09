# ruff: noqa: I001
"""Extend the Stage-2 company panel and apply frozen company-week models."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
import yaml

from src.features.company_week_dataset import CompanyWeekDatasetBuilder
from src.inference.frozen_oot_runner import _constrain_native_threads, sha256


TARGET = "target_next_week_qty"


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _safe_column(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def _predict(model: Any, frame: pd.DataFrame, batch_size: int) -> np.ndarray:
    pieces = []
    for start in range(0, len(frame), batch_size):
        stop = min(start + batch_size, len(frame))
        values = np.asarray(model.predict(frame.iloc[start:stop]), dtype=float).reshape(-1)
        if len(values) != stop - start or not np.isfinite(values).all():
            raise ValueError("Frozen company model returned invalid predictions")
        pieces.append(np.clip(values, 0.0, None))
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=float)


def build_company_oot_panel(
    settings: dict[str, Any],
    project_root: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build OOT company features with only strictly prior forecast errors."""

    root = Path(project_root).resolve()
    dataset_config = dict(settings["company_dataset"])
    builder = CompanyWeekDatasetBuilder(dataset_config, project_root=root)
    historical_raw = {
        split: builder._load_raw(path)
        for split, path in dataset_config["raw_data"].items()
    }
    oot_raw = builder._load_raw(settings["inputs"]["processed_oot"])
    history = builder._company_history(
        pd.concat([*historical_raw.values(), oot_raw], ignore_index=True)
    )

    stage1 = pd.read_parquet(_resolve(root, settings["inputs"]["stage1_predictions"]))
    prediction_column = settings["inputs"]["stage1_prediction_column"]
    required = {"sku", "company_name", "week_start_date", "buycat_name", prediction_column}
    missing = sorted(required - set(stage1.columns))
    if missing:
        raise ValueError(f"Stage-1 OOT predictions are missing columns: {missing}")
    stage1["week_start_date"] = pd.to_datetime(stage1["week_start_date"], errors="raise")
    target_lookup = oot_raw[["sku", "week_start_date", TARGET]].copy()
    predictions = stage1.merge(
        target_lookup,
        on=["sku", "week_start_date"],
        how="left",
        validate="one_to_one",
        sort=False,
    ).rename(columns={prediction_column: "prediction", TARGET: "actual"})
    if predictions["actual"].isna().any():
        raise ValueError("OOT outcomes could not be isolated and joined after Stage-1 inference")
    oot_company = builder._aggregate_split(predictions, oot_raw, history)

    panel_root = _resolve(root, settings["inputs"]["historical_company_panels"])
    datasets = {
        split: pd.read_parquet(panel_root / f"{split}_company_week.parquet")
        for split in ("train", "valid", "test")
    }
    datasets["oot"] = oot_company
    extended = builder._add_adaptive_forecast_features(
        datasets, split_order=("train", "valid", "test", "oot")
    )["oot"]
    outcomes = extended[["company_name", "week_start_date", TARGET]].copy()
    features = extended.drop(columns=[TARGET])
    if TARGET in features:
        raise AssertionError("Company target isolation failed")
    return features, outcomes


def run_company_oot_inference(
    config_path: str | Path,
    output_dir: str | Path,
    project_root: str | Path = ".",
    selected_models: list[str] | None = None,
) -> Path:
    root = Path(project_root).resolve()
    config_file = _resolve(root, config_path)
    settings = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    features, outcomes = build_company_oot_panel(settings, root)
    output = _resolve(root, output_dir)
    output.mkdir(parents=True, exist_ok=False)
    feature_path = output / "company_oot_features.parquet"
    outcome_path = output / "company_oot_outcomes.parquet"
    features.to_parquet(feature_path, index=False)
    outcomes.to_parquet(outcome_path, index=False)

    predictions = features[["company_name", "week_start_date", "target_week_start"]].copy()
    registry_rows = []
    configured = settings["models"]
    names = selected_models or list(configured)
    unknown = sorted(set(names) - set(configured))
    if unknown:
        raise KeyError(f"Unknown company OOT models: {unknown}")
    for label in names:
        specification = configured[label]
        artifact = _resolve(root, specification["artifact"])
        manifest = _resolve(root, specification["data_manifest"])
        contract = json.loads(manifest.read_text(encoding="utf-8"))["feature_columns"]
        if TARGET in contract:
            raise ValueError(f"Target appears in company feature contract for {label}")
        missing = sorted(set(contract) - set(features.columns))
        if missing:
            raise ValueError(f"{label} is missing company OOT features: {missing}")
        model = joblib.load(artifact)
        _constrain_native_threads(model)
        started = time.perf_counter()
        column = f"prediction__{_safe_column(label)}"
        predictions[column] = _predict(
            model,
            features[contract],
            int(settings.get("batch_size", 4096)),
        )
        registry_rows.append(
            {
                "model": label,
                "prediction_column": column,
                "artifact": str(artifact.relative_to(root)),
                "artifact_sha256": sha256(artifact),
                "feature_count": len(contract),
                "prediction_seconds": time.perf_counter() - started,
                "research_role": specification.get("research_role", "post_hoc"),
            }
        )
    prediction_path = output / "company_oot_predictions.parquet"
    predictions.to_parquet(prediction_path, index=False)
    pd.DataFrame(registry_rows).to_csv(output / "company_model_registry.csv", index=False)
    (output / "company_inference_manifest.json").write_text(
        json.dumps(
            {
                "research_status": settings.get("research_status", "post_hoc_descriptive"),
                "config_sha256": sha256(config_file),
                "stage1_predictions_sha256": sha256(
                    _resolve(root, settings["inputs"]["stage1_predictions"])
                ),
                "company_feature_sha256": sha256(feature_path),
                "company_outcome_sha256": sha256(outcome_path),
                "company_prediction_sha256": sha256(prediction_path),
                "target_passed_to_any_company_model": False,
                "model_fit_called": False,
                "strictly_lagged_online_error_features": True,
                "models": names,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return prediction_path
