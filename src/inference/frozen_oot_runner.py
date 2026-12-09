# ruff: noqa: I001
"""Target-isolated inference for frozen demand-model artifacts.

The runner deliberately separates predictors from future outcomes before any
model object is loaded.  It is suitable for applying already-fitted Stage-1
models to a newly appended out-of-time split; it never calls ``fit`` and never
uses the OOT target for feature construction or prediction.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

# Several composite artifacts contain multiple native LightGBM boosters. On
# macOS, unpickling them with unconstrained OpenMP/Accelerate thread pools can
# segfault inside LightGBM.__setstate__. Set conservative defaults before NumPy,
# LightGBM, or Torch is imported; explicit user settings still take precedence.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
import yaml


IDENTITY = ("sku", "company_name", "week_start_date")
TARGET = "target_next_week_qty"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _safe_column(label: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    if not value:
        raise ValueError(f"Model label cannot be converted to a column: {label!r}")
    return value


def load_registry(path: str | Path, project_root: str | Path = ".") -> dict[str, Any]:
    root = Path(project_root).resolve()
    registry_path = _resolve(root, path)
    settings = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or not isinstance(settings.get("models"), dict):
        raise TypeError("OOT registry must contain a 'models' mapping")
    settings["_registry_path"] = registry_path
    settings["_project_root"] = root
    return settings


def build_compatible_feature_frame(
    processed_path: str | Path,
    raw_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return target-free predictors and a separately held outcome table.

    The sealed processed OOT contract covers the current models.  Two older
    frozen families additionally require calendar fields and the exact legacy
    ``sales_probability_last_12w`` feature.  Those fields are either copied
    from the raw feature matrix or deterministically reconstructed using the
    formula verified against all historical processed splits.
    """

    processed_path = Path(processed_path)
    raw_path = Path(raw_path)
    frame = pd.read_parquet(processed_path)
    frame["week_start_date"] = pd.to_datetime(
        frame["week_start_date"], errors="raise"
    )
    required = {*IDENTITY, TARGET, "active_weeks_last_12w"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Processed OOT data is missing columns: {missing}")
    if frame.duplicated(list(IDENTITY)).any():
        raise ValueError("Processed OOT data has duplicate identity rows")

    raw_columns = [
        *IDENTITY,
        "month_no",
        "quarter_no",
        "is_month_start",
        "is_month_end",
        "next_week_has_avantaj_camp",
        "next_week_has_flash_sale_camp",
        "next_week_has_mega_camp",
        "weighted_weekly_price",
    ]
    raw = pd.read_parquet(raw_path, columns=raw_columns)
    raw["week_start_date"] = pd.to_datetime(raw["week_start_date"], errors="raise")
    if raw.duplicated(list(IDENTITY)).any():
        raise ValueError("Raw OOT data has duplicate identity rows")
    frame = frame.merge(
        raw,
        on=list(IDENTITY),
        how="left",
        validate="one_to_one",
        suffixes=("", "_raw"),
        sort=False,
    )
    for column in raw_columns:
        if column in IDENTITY:
            continue
        raw_column = f"{column}_raw"
        if raw_column in frame:
            frame[column] = frame[column].fillna(frame.pop(raw_column))
    required_legacy = [
        column
        for column in raw_columns
        if column not in {*IDENTITY, "weighted_weekly_price"}
    ]
    if frame[required_legacy].isna().any().any():
        raise ValueError("Legacy calendar fields could not be joined to every OOT row")

    frame["sales_probability_last_12w"] = (
        pd.to_numeric(frame["active_weeks_last_12w"], errors="raise") / 12.0
    ).clip(0.0, 1.0)
    frame["year"] = frame["week_start_date"].dt.year.astype("int16")

    outcomes = frame[[*IDENTITY, TARGET]].copy()
    predictors = frame.drop(columns=[TARGET])
    if TARGET in predictors:
        raise AssertionError("Target isolation failed")
    return predictors, outcomes


def _feature_columns(manifest_path: Path) -> list[str]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    columns = payload.get("feature_columns")
    if not isinstance(columns, list) or not columns:
        raise ValueError(f"Data manifest has no feature_columns: {manifest_path}")
    if TARGET in columns:
        raise ValueError(f"Target appears in model feature contract: {manifest_path}")
    return [str(column) for column in columns]


def _predict_batches(
    model: Any,
    predictors: pd.DataFrame,
    batch_size: int,
) -> np.ndarray:
    pieces: list[np.ndarray] = []
    for start in range(0, len(predictors), batch_size):
        stop = min(start + batch_size, len(predictors))
        values = np.asarray(
            model.predict(predictors.iloc[start:stop]), dtype=float
        ).reshape(-1)
        if len(values) != stop - start or not np.isfinite(values).all():
            raise ValueError("Frozen model produced invalid point predictions")
        pieces.append(np.clip(values, 0.0, None))
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=float)


def _constrain_native_threads(model: Any) -> None:
    """Force persisted native estimators to honor the inference thread limit."""

    seen: set[int] = set()

    def visit(value: Any) -> None:
        if id(value) in seen:
            return
        seen.add(id(value))
        module = type(value).__module__
        if module in {"lightgbm.sklearn", "xgboost.sklearn"} and hasattr(
            value, "set_params"
        ):
            value.set_params(n_jobs=1)
        if isinstance(value, dict):
            for child in value.values():
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)
        elif hasattr(value, "__dict__"):
            for child in vars(value).values():
                visit(child)

    visit(model)


def run_frozen_oot_inference(
    registry_path: str | Path,
    output_dir: str | Path,
    project_root: str | Path = ".",
    selected_models: list[str] | None = None,
    max_rows: int | None = None,
) -> Path:
    """Apply selected frozen models and write target-free prediction artifacts."""

    settings = load_registry(registry_path, project_root=project_root)
    root: Path = settings["_project_root"]
    registry_file: Path = settings["_registry_path"]
    processed = _resolve(root, settings["inputs"]["processed_oot"])
    raw = _resolve(root, settings["inputs"]["raw_oot"])
    predictors, outcomes = build_compatible_feature_frame(processed, raw)
    # Outcomes are intentionally discarded before any model artifact is loaded.
    del outcomes
    if max_rows is not None:
        if max_rows < 1:
            raise ValueError("max_rows must be positive")
        predictors = predictors.iloc[:max_rows].copy()
    gc.collect()

    output = _resolve(root, output_dir)
    output.mkdir(parents=True, exist_ok=False)
    context_columns = [
        column
        for column in (
            *IDENTITY,
            "buycat_name",
            "brand",
            "total_quantity",
            "total_revenue",
            "weighted_weekly_price",
        )
        if column in predictors
    ]
    predictions = predictors[context_columns].copy()
    batch_size = int(settings.get("batch_size", 100_000))
    model_rows: list[dict[str, Any]] = []
    configured = settings["models"]
    names = selected_models or list(configured)
    unknown = sorted(set(names) - set(configured))
    if unknown:
        raise KeyError(f"Unknown OOT models: {unknown}")

    for label in names:
        specification = configured[label]
        artifact = _resolve(root, specification["artifact"])
        manifest = _resolve(root, specification["data_manifest"])
        expected_hash = specification.get("sha256")
        observed_hash = sha256(artifact)
        if expected_hash and observed_hash != expected_hash:
            raise ValueError(f"Frozen artifact digest mismatch for {label}")
        features = _feature_columns(manifest)
        missing = sorted(set(features) - set(predictors.columns))
        if missing:
            raise ValueError(f"{label} is missing OOT features: {missing}")
        model_input = predictors.loc[:, features]
        if TARGET in model_input:
            raise AssertionError(f"Target leaked into model input for {label}")
        print(f"Loading frozen model: {label}", flush=True)
        model = joblib.load(artifact)
        _constrain_native_threads(model)
        print(f"Predicting {len(model_input):,} rows: {label}", flush=True)
        started = time.perf_counter()
        prediction = _predict_batches(model, model_input, batch_size)
        column = f"prediction__{_safe_column(label)}"
        if column in predictions:
            raise ValueError(f"Duplicate output model column: {column}")
        predictions[column] = prediction
        model_rows.append(
            {
                "model": label,
                "prediction_column": column,
                "research_role": specification.get("research_role", "post_hoc"),
                "artifact": str(artifact.relative_to(root)),
                "artifact_sha256": observed_hash,
                "data_manifest": str(manifest.relative_to(root)),
                "feature_count": len(features),
                "rows": len(prediction),
                "prediction_seconds": time.perf_counter() - started,
            }
        )
        print(f"Completed frozen model: {label}", flush=True)
        del model, model_input
        gc.collect()

    prediction_path = output / "oot_sku_predictions.parquet"
    predictions.to_parquet(prediction_path, index=False)
    pd.DataFrame(model_rows).to_csv(output / "model_registry.csv", index=False)
    audit = {
        "purpose": "target-isolated frozen-model OOT inference",
        "research_status": settings.get("research_status", "post_hoc_descriptive"),
        "registry": str(registry_file.relative_to(root)),
        "registry_sha256": sha256(registry_file),
        "processed_oot_sha256": sha256(processed),
        "raw_oot_sha256": sha256(raw),
        "target_passed_to_any_model": False,
        "model_fit_called": False,
        "rows": len(predictions),
        "models": names,
        "max_rows": max_rows,
        "prediction_sha256": sha256(prediction_path),
    }
    (output / "inference_manifest.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    return prediction_path
