#!/usr/bin/env python3
"""Run a post-hoc Google TabFM hurdle/spike challenger and MinT reconciliation.

The frozen chronology is train (2020--2023), model selection (2024), and the
post-hoc holdout diagnostic (2025). TabFM is an in-context learner: ``fit``
selects and encodes historical context rows but does not update backbone weights.
MinT is evaluated only in 2025, using 2024 TabFM residuals for its covariance.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
TARGET = "target_next_week_qty"
KEYS = ["sku", "company_name", "week_start_date"]
SPLIT_LABELS = {
    "valid": "2024 model-selection period",
    "test": "2025 frozen-configuration holdout diagnostic",
}
CURRENT_CHAMPION_PATHS = {
    "valid": ROOT
    / "outputs/experiments/demand_forecasting/20260731T141347625576Z_probabilistic_p95_spike_uplift_stage_features_v2/spike_uplift_hurdle/validation/validation_predictions.parquet",
    "test": ROOT
    / "outputs/experiments/demand_forecasting/20260731T141347625576Z_probabilistic_p95_spike_uplift_stage_features_v2/spike_uplift_hurdle/test/test_predictions.parquet",
}


@dataclass
class SpikeThresholdModel:
    global_threshold: float
    maps: list[tuple[list[str], dict[tuple[Any, ...], float]]]
    table: pd.DataFrame

    def thresholds(self, frame: pd.DataFrame) -> np.ndarray:
        values = np.full(len(frame), self.global_threshold, dtype=float)
        # Broad levels are applied first, then the most specific reliable level.
        for columns, mapping in reversed(self.maps):
            keys = _row_keys(frame, columns)
            mapped = np.asarray([mapping.get(key, np.nan) for key in keys], dtype=float)
            available = np.isfinite(mapped)
            values[available] = mapped[available]
        return values


def _row_keys(frame: pd.DataFrame, columns: list[str]) -> list[tuple[Any, ...]]:
    return [tuple(row) for row in frame[columns].itertuples(index=False, name=None)]


def fit_spike_thresholds(
    frame: pd.DataFrame,
    target: np.ndarray,
    *,
    quantile: float,
    minimum_quantity: float,
    min_group_rows: int,
    group_levels: list[list[str]],
) -> SpikeThresholdModel:
    target = np.asarray(target, dtype=float)
    positive = target > 0
    if not positive.any():
        raise ValueError("Spike thresholds require positive historical demand")
    global_threshold = max(float(np.quantile(target[positive], quantile)), minimum_quantity)
    rows: list[dict[str, Any]] = [
        {
            "level": "global",
            "key": "__all__",
            "positive_rows": int(positive.sum()),
            "threshold": global_threshold,
        }
    ]
    maps: list[tuple[list[str], dict[tuple[Any, ...], float]]] = []
    work = frame.loc[positive].copy()
    work["_target"] = target[positive]
    for columns in group_levels:
        mapping: dict[tuple[Any, ...], float] = {}
        for key, group in work.groupby(columns, observed=True, sort=False, dropna=False):
            if len(group) < min_group_rows:
                continue
            normalized = key if isinstance(key, tuple) else (key,)
            threshold = max(float(group["_target"].quantile(quantile)), minimum_quantity)
            mapping[normalized] = threshold
            rows.append(
                {
                    "level": "+".join(columns),
                    "key": "|".join(str(value) for value in normalized),
                    "positive_rows": int(len(group)),
                    "threshold": threshold,
                }
            )
        maps.append((list(columns), mapping))
    return SpikeThresholdModel(global_threshold, maps, pd.DataFrame(rows))


def spike_labels(
    frame: pd.DataFrame, target: np.ndarray, model: SpikeThresholdModel
) -> np.ndarray:
    target = np.asarray(target, dtype=float)
    return (target > 0) & (target >= model.thresholds(frame))


def select_probability_threshold(
    actual: np.ndarray, probability: np.ndarray, grid: list[float]
) -> tuple[float, pd.DataFrame]:
    actual = np.asarray(actual, dtype=bool)
    probability = np.asarray(probability, dtype=float)
    if len(actual) == 0 or actual.all() or (~actual).all():
        return 0.5, pd.DataFrame(
            [{"threshold": 0.5, "f1": np.nan, "selected": True}]
        )
    rows = []
    for threshold in grid:
        rows.append(
            {
                "threshold": float(threshold),
                "f1": float(f1_score(actual, probability >= threshold)),
            }
        )
    table = pd.DataFrame(rows)
    best = table.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]
    selected = float(best["threshold"])
    table["selected"] = np.isclose(table["threshold"], selected)
    return selected, table


def _even_context_indices(
    frame: pd.DataFrame,
    strata: pd.Series,
    max_rows: int,
    seed: int,
) -> np.ndarray:
    if len(frame) <= max_rows:
        return frame.index.to_numpy()
    rng = np.random.default_rng(seed)
    labels = strata.astype("string").fillna("__missing__")
    groups = [indices.to_numpy() for _, indices in labels.groupby(labels, sort=True).groups.items()]
    per_group = max(1, int(np.ceil(max_rows / len(groups))))
    selected: list[int] = []
    for indices in groups:
        take = min(per_group, len(indices))
        selected.extend(rng.choice(indices, size=take, replace=False).tolist())
    selected = list(dict.fromkeys(selected))
    if len(selected) > max_rows:
        selected = rng.choice(np.asarray(selected), size=max_rows, replace=False).tolist()
    elif len(selected) < max_rows:
        remaining = np.setdiff1d(frame.index.to_numpy(), np.asarray(selected), assume_unique=False)
        take = min(max_rows - len(selected), len(remaining))
        selected.extend(rng.choice(remaining, size=take, replace=False).tolist())
    return np.asarray(selected, dtype=int)


def classification_context(
    frame: pd.DataFrame, labels: np.ndarray, max_rows: int, seed: int
) -> pd.DataFrame:
    labels = np.asarray(labels, dtype=int)
    year = pd.to_datetime(frame["week_start_date"]).dt.year.astype(str)
    strata = (
        frame["company_name"].astype("string")
        + "|"
        + year
        + "|"
        + pd.Series(labels, index=frame.index).astype(str)
    )
    indices = _even_context_indices(frame, strata, max_rows, seed)
    output = frame.loc[indices].copy()
    output["_stage_target"] = labels[indices]
    return output.sort_values("week_start_date").reset_index(drop=True)


def regression_context(
    frame: pd.DataFrame, target: np.ndarray, max_rows: int, seed: int
) -> pd.DataFrame:
    target = np.asarray(target, dtype=float)
    if len(frame) < 2:
        raise ValueError("A TabFM regression context needs at least two rows")
    try:
        target_bin = pd.qcut(np.log1p(target), q=4, duplicates="drop").astype(str)
    except ValueError:
        target_bin = pd.Series("single", index=frame.index)
    year = pd.to_datetime(frame["week_start_date"]).dt.year.astype(str)
    strata = frame["company_name"].astype("string") + "|" + year + "|" + pd.Series(
        target_bin, index=frame.index
    ).astype("string")
    indices = _even_context_indices(frame, strata, max_rows, seed)
    output = frame.loc[indices].copy()
    positions = frame.index.get_indexer(indices)
    output["_stage_target"] = target[positions]
    return output.sort_values("week_start_date").reset_index(drop=True)


def prepare_features(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    features = list(config["features"])
    categorical = set(config["categorical_features"])
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise ValueError(f"Configured TabFM features are missing: {missing}")
    output = frame[features].copy()
    for column in features:
        if column in categorical:
            output[column] = output[column].astype("string").fillna("__missing__")
        else:
            output[column] = pd.to_numeric(output[column], errors="coerce")
            output[column] = output[column].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return output


def predict_in_batches(
    estimator: Any,
    frame: pd.DataFrame,
    batch_size: int,
    proba: bool,
    progress_label: str = "",
) -> np.ndarray:
    pieces = []
    starts = list(range(0, len(frame), batch_size))
    for batch_number, start in enumerate(starts, start=1):
        stop = min(start + batch_size, len(frame))
        batch = frame.iloc[start:stop]
        values = estimator.predict_proba(batch)[:, 1] if proba else estimator.predict(batch)
        pieces.append(np.asarray(values, dtype=float).reshape(-1))
        if progress_label and (
            batch_number == 1
            or batch_number == len(starts)
            or batch_number % 10 == 0
        ):
            print(
                f"[{progress_label}] {stop:,}/{len(frame):,} rows "
                f"({batch_number}/{len(starts)} batches)",
                flush=True,
            )
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=float)


def save_estimator_state(estimator: Any, path: Path) -> None:
    state = dict(estimator.__dict__)
    state.pop("model", None)
    state.pop("context_caches_", None)
    state.pop("_context_n_members_", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(state, path, compress=3)


def load_backbone(checkpoint: Path, model_type: str, device: str, dtype_name: str):
    import torch
    from tabfm import tabfm_v1_0_0_pytorch

    dtype = {"bfloat16": torch.bfloat16, "float32": None}[dtype_name]
    return tabfm_v1_0_0_pytorch.load(
        model_type=model_type,
        checkpoint_path=str(checkpoint),
        device=device,
        dtype=dtype,
        use_cache=False,
    )


def new_classifier(backbone: Any, tabfm_config: dict[str, Any], seed: int):
    from tabfm import TabFMClassifier

    return TabFMClassifier(
        model=backbone,
        n_estimators=int(tabfm_config["n_estimators"]),
        max_num_rows=None,
        batch_size=1,
        random_state=seed,
        cache_context=bool(tabfm_config["cache_context"]),
        maybe_quantize_kv_cache=bool(tabfm_config["maybe_quantize_kv_cache"]),
        keep_cache_on_device=True,
    )


def new_regressor(backbone: Any, tabfm_config: dict[str, Any], seed: int):
    from tabfm import TabFMRegressor

    return TabFMRegressor(
        model=backbone,
        n_estimators=int(tabfm_config["n_estimators"]),
        max_num_rows=None,
        batch_size=1,
        random_state=seed,
        cache_context=bool(tabfm_config["cache_context"]),
        maybe_quantize_kv_cache=bool(tabfm_config["maybe_quantize_kv_cache"]),
        keep_cache_on_device=True,
    )


def load_split(path: Path, config: dict[str, Any]) -> pd.DataFrame:
    columns = list(dict.fromkeys([*KEYS, *config["features"], TARGET]))
    frame = pd.read_parquet(path, columns=columns)
    frame["week_start_date"] = pd.to_datetime(frame["week_start_date"], errors="raise")
    frame = frame.sort_values(["week_start_date", "company_name", "sku"]).reset_index(drop=True)
    if frame[TARGET].isna().any() or (frame[TARGET] < 0).any():
        raise ValueError(f"Invalid target values in {path}")
    return frame


def limit_to_complete_weeks(frame: pd.DataFrame, approximate_rows: int) -> pd.DataFrame:
    """Keep whole forecast weeks for economical smoke/benchmark runs."""

    if approximate_rows <= 0 or len(frame) <= approximate_rows:
        return frame.copy()
    counts = frame.groupby("week_start_date", observed=True, sort=True).size()
    cumulative = counts.cumsum()
    eligible = cumulative.index[cumulative <= approximate_rows]
    dates = eligible if len(eligible) else cumulative.index[:1]
    return frame.loc[frame["week_start_date"].isin(dates)].copy().reset_index(drop=True)


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wmape(actual: np.ndarray, prediction: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    denominator = np.abs(actual).sum()
    return float(np.abs(actual - prediction).sum() / denominator) if denominator > 0 else np.nan


def normalized_bias(actual: np.ndarray, prediction: np.ndarray) -> float:
    denominator = np.abs(actual).sum()
    return float((prediction - actual).sum() / denominator) if denominator > 0 else np.nan


def binary_metrics(actual: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float]:
    actual = np.asarray(actual, dtype=bool)
    probability = np.asarray(probability, dtype=float)
    return {
        "roc_auc": float(roc_auc_score(actual, probability)) if actual.any() and (~actual).any() else np.nan,
        "pr_auc": float(average_precision_score(actual, probability)) if actual.any() else np.nan,
        "f1": float(f1_score(actual, probability >= threshold)) if actual.any() else np.nan,
    }


def metric_row(period: str, level: str, method: str, actual: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    return {
        "period": period,
        "level": level,
        "method": method,
        "rows": int(len(actual)),
        "wmape": wmape(actual, prediction),
        "mae": float(np.mean(np.abs(actual - prediction))),
        "normalized_bias": normalized_bias(actual, prediction),
    }


def seasonal_naive(frame: pd.DataFrame, history: pd.DataFrame) -> np.ndarray:
    reference = history[["sku", "week_start_date", TARGET]].copy()
    reference["week_start_date"] += pd.Timedelta(weeks=52)
    reference = reference.rename(columns={TARGET: "seasonal_naive"})
    joined = frame[["sku", "week_start_date"]].merge(
        reference, on=["sku", "week_start_date"], how="left", sort=False, validate="many_to_one"
    )
    return joined["seasonal_naive"].fillna(0.0).to_numpy(float)


def aggregate_company(predictions: pd.DataFrame, prediction_columns: list[str]) -> pd.DataFrame:
    aggregations: dict[str, tuple[str, str]] = {"actual": ("actual", "sum")}
    aggregations.update({column: (column, "sum") for column in prediction_columns})
    return predictions.groupby(
        ["company_name", "week_start_date"], observed=True, sort=True
    ).agg(**aggregations).reset_index()


def total_seasonal_naive(dates: pd.DatetimeIndex, history: pd.DataFrame) -> np.ndarray:
    totals = history.groupby("week_start_date", observed=True)[TARGET].sum().sort_index()
    lag_dates = dates - pd.Timedelta(weeks=52)
    if not lag_dates.isin(totals.index).all():
        missing = lag_dates[~lag_dates.isin(totals.index)]
        raise ValueError(f"Missing total lag-52 history: {list(missing[:3])}")
    return totals.reindex(lag_dates).to_numpy(float)


def mint_reconcile(
    validation_company: pd.DataFrame,
    test_company: pd.DataFrame,
    train_valid_history: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    from hierarchicalforecast.methods import MinTrace

    companies = sorted(test_company["company_name"].unique())
    valid_dates = pd.DatetimeIndex(sorted(validation_company["week_start_date"].unique()))
    test_dates = pd.DatetimeIndex(sorted(test_company["week_start_date"].unique()))
    valid_actual = validation_company.pivot(
        index="week_start_date", columns="company_name", values="actual"
    ).loc[valid_dates, companies]
    valid_base = validation_company.pivot(
        index="week_start_date", columns="company_name", values="tabfm_hurdle_spike"
    ).loc[valid_dates, companies]
    test_base = test_company.pivot(
        index="week_start_date", columns="company_name", values="tabfm_hurdle_spike"
    ).loc[test_dates, companies]
    # Each lag-52 observation predates its forecast origin by a full year, so
    # validation-period rows are valid history for later validation origins.
    valid_total_base = total_seasonal_naive(valid_dates, train_valid_history)
    test_total_base = total_seasonal_naive(test_dates, train_valid_history)
    y_insample = np.vstack(
        [valid_actual.sum(axis=1).to_numpy(float), valid_actual.to_numpy(float).T]
    )
    yhat_insample = np.vstack([valid_total_base, valid_base.to_numpy(float).T])
    yhat_test = np.vstack([test_total_base, test_base.to_numpy(float).T])
    summing = np.vstack([np.ones(len(companies)), np.eye(len(companies))])
    reconciliation_method = "mint_shrink" if len(valid_dates) >= 3 else "ols"
    reconciler = MinTrace(method=reconciliation_method, nonnegative=False)
    started = time.perf_counter()
    reconciled = reconciler.fit_predict(
        S=summing,
        y_hat=yhat_test,
        y_insample=y_insample,
        y_hat_insample=yhat_insample,
    )["mean"]
    runtime = time.perf_counter() - started
    coherence_error = float(np.max(np.abs(reconciled[0] - reconciled[1:].sum(axis=0))))
    rows = []
    for date_index, date in enumerate(test_dates):
        for company_index, company in enumerate(companies):
            rows.append(
                {
                    "company_name": company,
                    "week_start_date": date,
                    "actual": float(
                        test_company.loc[
                            (test_company["company_name"] == company)
                            & (test_company["week_start_date"] == date),
                            "actual",
                        ].iloc[0]
                    ),
                    "tabfm_hurdle_spike": float(test_base.loc[date, company]),
                    "tabfm_mint_shrink": float(reconciled[company_index + 1, date_index]),
                    "mint_reconciled_total": float(reconciled[0, date_index]),
                    "total_seasonal_naive_base": float(test_total_base[date_index]),
                }
            )
    diagnostics = {
        "method": reconciliation_method,
        "runtime_seconds": runtime,
        "covariance_weeks": int(len(valid_dates)),
        "max_coherence_error": coherence_error,
        "negative_company_forecasts": int((reconciled[1:] < 0).sum()),
    }
    return pd.DataFrame(rows), diagnostics


def run(config: dict[str, Any], output: Path, max_evaluation_rows: int | None = None) -> None:
    output.mkdir(parents=True, exist_ok=False)
    paths = {key: ROOT / value for key, value in config["paths"].items() if key in {"train", "valid", "test", "checkpoint"}}
    checkpoint = paths["checkpoint"]
    if not (checkpoint / "classification").exists() or not (checkpoint / "regression").exists():
        raise FileNotFoundError(f"Incomplete TabFM checkpoint: {checkpoint}")
    tabfm_config = config["tabfm"]
    hurdle_config = config["hurdle"]
    seed = int(config["random_seed"])
    max_context = int(tabfm_config["max_context_rows"])
    batch_size = int(tabfm_config["inference_batch_size"])

    train = load_split(paths["train"], config)
    valid_full = load_split(paths["valid"], config)
    test_full = load_split(paths["test"], config)
    valid = valid_full
    test = test_full
    if max_evaluation_rows:
        valid = limit_to_complete_weeks(valid, max_evaluation_rows)
        test = limit_to_complete_weeks(test, max_evaluation_rows)
    histories = {
        "valid": train,
        "test": pd.concat([train, valid_full], ignore_index=True),
    }
    evaluations = {"valid": valid, "test": test}
    contexts: list[pd.DataFrame] = []
    stage_runtime_rows: list[dict[str, Any]] = []
    probability_results: dict[str, dict[str, np.ndarray]] = {}
    threshold_models: dict[str, SpikeThresholdModel] = {}

    print("Loading TabFM classification backbone", flush=True)
    classification_backbone = load_backbone(
        checkpoint, "classification", tabfm_config["device"], tabfm_config["dtype"]
    )
    selected_occurrence_threshold = 0.5
    selected_spike_threshold = 0.5
    for period_index, split in enumerate(("valid", "test")):
        history = histories[split]
        evaluation = evaluations[split]
        history_y = history[TARGET].to_numpy(float)
        spike_model = fit_spike_thresholds(
            history,
            history_y,
            quantile=float(hurdle_config["spike_quantile"]),
            minimum_quantity=float(hurdle_config["minimum_spike_quantity"]),
            min_group_rows=int(hurdle_config["min_group_positive_rows"]),
            group_levels=[list(level) for level in hurdle_config["spike_group_levels"]],
        )
        threshold_models[split] = spike_model
        spike_model.table.assign(period=SPLIT_LABELS[split]).to_csv(
            output / f"{split}_spike_quantity_thresholds.csv", index=False
        )
        occurrence_labels = (history_y > 0).astype(int)
        occ_context = classification_context(history, occurrence_labels, max_context, seed + period_index)
        positive_history = history.loc[history_y > 0].copy().reset_index(drop=True)
        positive_spike = spike_labels(
            positive_history,
            positive_history[TARGET].to_numpy(float),
            spike_model,
        ).astype(int)
        spike_context = classification_context(
            positive_history, positive_spike, max_context, seed + 10 + period_index
        )
        for name, context in (("occurrence", occ_context), ("spike", spike_context)):
            context_columns = list(
                dict.fromkeys([*KEYS, *config["features"], "_stage_target"])
            )
            saved = context[context_columns].copy()
            saved["stage"] = name
            saved["forecast_period"] = split
            contexts.append(saved)

        occ_estimator = new_classifier(classification_backbone, tabfm_config, seed + period_index)
        started = time.perf_counter()
        occ_estimator.fit(
            prepare_features(occ_context, config), occ_context["_stage_target"].to_numpy(int)
        )
        occ_fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        occurrence_probability = predict_in_batches(
            occ_estimator,
            prepare_features(evaluation, config),
            batch_size,
            proba=True,
            progress_label=f"{split}:occurrence",
        )
        occ_predict_seconds = time.perf_counter() - started
        save_estimator_state(occ_estimator, output / "model" / f"{split}_occurrence_state.joblib")
        del occ_estimator
        gc.collect()

        if split == "valid":
            selected_occurrence_threshold, occurrence_grid = select_probability_threshold(
                evaluation[TARGET].to_numpy(float) > 0,
                occurrence_probability,
                [float(value) for value in hurdle_config["occurrence_threshold_grid"]],
            )
            occurrence_grid.to_csv(output / "occurrence_threshold_selection.csv", index=False)
        active = occurrence_probability >= selected_occurrence_threshold
        spike_scope = active.copy()
        if split == "valid":
            spike_scope |= evaluation[TARGET].to_numpy(float) > 0
        spike_probability = np.zeros(len(evaluation), dtype=float)
        spike_estimator = new_classifier(classification_backbone, tabfm_config, seed + 20 + period_index)
        started = time.perf_counter()
        spike_estimator.fit(
            prepare_features(spike_context, config), spike_context["_stage_target"].to_numpy(int)
        )
        spike_fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        spike_probability[spike_scope] = predict_in_batches(
            spike_estimator,
            prepare_features(evaluation.loc[spike_scope], config),
            batch_size,
            proba=True,
            progress_label=f"{split}:spike-classifier",
        )
        spike_predict_seconds = time.perf_counter() - started
        save_estimator_state(spike_estimator, output / "model" / f"{split}_spike_state.joblib")
        del spike_estimator
        gc.collect()
        if split == "valid":
            actual_positive = evaluation[TARGET].to_numpy(float) > 0
            actual_spike = spike_labels(
                evaluation,
                evaluation[TARGET].to_numpy(float),
                spike_model,
            )
            selected_spike_threshold, spike_grid = select_probability_threshold(
                actual_spike[actual_positive],
                spike_probability[actual_positive],
                [float(value) for value in hurdle_config["spike_threshold_grid"]],
            )
            spike_grid.to_csv(output / "spike_probability_threshold_selection.csv", index=False)
        probability_results[split] = {
            "occurrence_probability": occurrence_probability,
            "spike_probability": spike_probability,
        }
        np.savez_compressed(
            output / f"{split}_classification_probabilities.npz",
            occurrence_probability=occurrence_probability,
            spike_probability=spike_probability,
        )
        stage_runtime_rows.extend(
            [
                {"period": SPLIT_LABELS[split], "stage": "occurrence", "fit_seconds": occ_fit_seconds, "predict_seconds": occ_predict_seconds, "predicted_rows": len(evaluation)},
                {"period": SPLIT_LABELS[split], "stage": "spike_classifier", "fit_seconds": spike_fit_seconds, "predict_seconds": spike_predict_seconds, "predicted_rows": int(spike_scope.sum())},
            ]
        )
    del classification_backbone
    gc.collect()

    print("Loading TabFM regression backbone", flush=True)
    regression_backbone = load_backbone(
        checkpoint, "regression", tabfm_config["device"], tabfm_config["dtype"]
    )
    prediction_frames: dict[str, pd.DataFrame] = {}
    classification_rows: list[dict[str, Any]] = []
    for period_index, split in enumerate(("valid", "test")):
        history = histories[split]
        evaluation = evaluations[split]
        spike_model = threshold_models[split]
        history_y = history[TARGET].to_numpy(float)
        history_spike = spike_labels(history, history_y, spike_model)
        normal_history = history.loc[(history_y > 0) & ~history_spike].copy().reset_index(drop=True)
        spike_history = history.loc[(history_y > 0) & history_spike].copy().reset_index(drop=True)
        normal_context = regression_context(
            normal_history,
            np.log1p(normal_history[TARGET].to_numpy(float)),
            max_context,
            seed + 30 + period_index,
        )
        spike_context = regression_context(
            spike_history,
            np.log1p(spike_history[TARGET].to_numpy(float)),
            max_context,
            seed + 40 + period_index,
        )
        for name, context in (("normal_quantity_log1p", normal_context), ("spike_quantity_log1p", spike_context)):
            context_columns = list(
                dict.fromkeys([*KEYS, *config["features"], "_stage_target"])
            )
            saved = context[context_columns].copy()
            saved["stage"] = name
            saved["forecast_period"] = split
            contexts.append(saved)

        probabilities = probability_results[split]
        active = probabilities["occurrence_probability"] >= selected_occurrence_threshold
        predicted_spike = active & (
            probabilities["spike_probability"] >= selected_spike_threshold
        )
        predicted_normal = active & ~predicted_spike
        prediction = np.zeros(len(evaluation), dtype=float)
        normal_quantity = np.full(len(evaluation), np.nan, dtype=float)
        spike_quantity = np.full(len(evaluation), np.nan, dtype=float)

        normal_estimator = new_regressor(regression_backbone, tabfm_config, seed + 50 + period_index)
        started = time.perf_counter()
        normal_estimator.fit(
            prepare_features(normal_context, config),
            normal_context["_stage_target"].to_numpy(np.float32),
        )
        normal_fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        normal_log = predict_in_batches(
            normal_estimator,
            prepare_features(evaluation.loc[predicted_normal], config),
            batch_size,
            proba=False,
            progress_label=f"{split}:normal-quantity",
        )
        normal_quantity[predicted_normal] = np.clip(np.expm1(normal_log), 0.0, None)
        prediction[predicted_normal] = normal_quantity[predicted_normal]
        normal_predict_seconds = time.perf_counter() - started
        save_estimator_state(normal_estimator, output / "model" / f"{split}_normal_quantity_state.joblib")
        del normal_estimator
        gc.collect()

        spike_estimator = new_regressor(regression_backbone, tabfm_config, seed + 60 + period_index)
        started = time.perf_counter()
        spike_estimator.fit(
            prepare_features(spike_context, config),
            spike_context["_stage_target"].to_numpy(np.float32),
        )
        spike_fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        spike_log = predict_in_batches(
            spike_estimator,
            prepare_features(evaluation.loc[predicted_spike], config),
            batch_size,
            proba=False,
            progress_label=f"{split}:spike-quantity",
        )
        spike_quantity[predicted_spike] = np.clip(np.expm1(spike_log), 0.0, None)
        prediction[predicted_spike] = spike_quantity[predicted_spike]
        spike_predict_seconds = time.perf_counter() - started
        save_estimator_state(spike_estimator, output / "model" / f"{split}_spike_quantity_state.joblib")
        del spike_estimator
        gc.collect()

        frame = evaluation[KEYS].copy()
        frame["actual"] = evaluation[TARGET].to_numpy(float)
        frame["occurrence_probability"] = probabilities["occurrence_probability"]
        frame["spike_probability"] = probabilities["spike_probability"]
        frame["predicted_positive"] = active
        frame["predicted_spike"] = predicted_spike
        frame["normal_quantity_prediction"] = normal_quantity
        frame["spike_quantity_prediction"] = spike_quantity
        frame["tabfm_hurdle_spike"] = prediction
        prediction_frames[split] = frame
        frame.to_parquet(output / f"{split}_tabfm_sku_predictions.parquet", index=False)

        actual_positive = frame["actual"].to_numpy(float) > 0
        actual_spike = spike_labels(evaluation, frame["actual"].to_numpy(float), spike_model)
        occurrence_metrics = binary_metrics(
            actual_positive, frame["occurrence_probability"].to_numpy(float), selected_occurrence_threshold
        )
        spike_metrics = binary_metrics(
            actual_spike[actual_positive],
            frame.loc[actual_positive, "spike_probability"].to_numpy(float),
            selected_spike_threshold,
        )
        classification_rows.extend(
            [
                {"period": SPLIT_LABELS[split], "stage": "occurrence", "rows": len(frame), "positive_rate": float(actual_positive.mean()), "threshold": selected_occurrence_threshold, **occurrence_metrics},
                {"period": SPLIT_LABELS[split], "stage": "spike_given_positive", "rows": int(actual_positive.sum()), "positive_rate": float(actual_spike[actual_positive].mean()), "threshold": selected_spike_threshold, **spike_metrics},
            ]
        )
        stage_runtime_rows.extend(
            [
                {"period": SPLIT_LABELS[split], "stage": "normal_quantity", "fit_seconds": normal_fit_seconds, "predict_seconds": normal_predict_seconds, "predicted_rows": int(predicted_normal.sum())},
                {"period": SPLIT_LABELS[split], "stage": "spike_quantity", "fit_seconds": spike_fit_seconds, "predict_seconds": spike_predict_seconds, "predicted_rows": int(predicted_spike.sum())},
            ]
        )
    del regression_backbone
    gc.collect()

    context_table = pd.concat(contexts, ignore_index=True)
    context_table.to_parquet(output / "model" / "tabfm_icl_contexts.parquet", index=False)
    pd.DataFrame(classification_rows).to_csv(output / "classification_metrics.csv", index=False)
    pd.DataFrame(stage_runtime_rows).to_csv(output / "stage_runtime.csv", index=False)
    (output / "selected_probability_thresholds.json").write_text(
        json.dumps(
            {"occurrence": selected_occurrence_threshold, "spike_given_positive": selected_spike_threshold},
            indent=2,
        ),
        encoding="utf-8",
    )

    metric_rows: list[dict[str, Any]] = []
    company_frames: dict[str, pd.DataFrame] = {}
    for split in ("valid", "test"):
        evaluation = evaluations[split]
        predictions = prediction_frames[split]
        predictions["seasonal_naive_lag52"] = seasonal_naive(evaluation, histories[split])
        predictions["naive_lag1"] = np.clip(evaluation["lag_qty_1w"].to_numpy(float), 0.0, None)
        champion = pd.read_parquet(
            CURRENT_CHAMPION_PATHS[split], columns=[*KEYS, "prediction"]
        ).rename(columns={"prediction": "dynamic_p95_hybrid"})
        predictions = predictions.merge(champion, on=KEYS, how="left", validate="one_to_one")
        if predictions["dynamic_p95_hybrid"].isna().any():
            raise ValueError(f"Champion prediction coverage is incomplete for {split}")
        predictions.to_parquet(output / f"{split}_all_sku_predictions.parquet", index=False)
        methods = [
            "naive_lag1",
            "seasonal_naive_lag52",
            "dynamic_p95_hybrid",
            "tabfm_hurdle_spike",
        ]
        for method in methods:
            metric_rows.append(
                metric_row(
                    SPLIT_LABELS[split],
                    "sku-week",
                    method,
                    predictions["actual"].to_numpy(float),
                    predictions[method].to_numpy(float),
                )
            )
        company = aggregate_company(predictions, methods)
        company_frames[split] = company
        company.to_parquet(output / f"{split}_company_week_predictions.parquet", index=False)
        for method in methods:
            metric_rows.append(
                metric_row(
                    SPLIT_LABELS[split],
                    "company-week",
                    method,
                    company["actual"].to_numpy(float),
                    company[method].to_numpy(float),
                )
            )
            weekly = company.groupby("week_start_date", observed=True)[["actual", method]].sum()
            metric_rows.append(
                metric_row(
                    SPLIT_LABELS[split],
                    "total-week",
                    method,
                    weekly["actual"].to_numpy(float),
                    weekly[method].to_numpy(float),
                )
            )

    mint_predictions, mint_diagnostics = mint_reconcile(
        company_frames["valid"], company_frames["test"], histories["test"]
    )
    mint_predictions.to_parquet(output / "test_tabfm_mint_company_week_predictions.parquet", index=False)
    metric_rows.append(
        metric_row(
            SPLIT_LABELS["test"],
            "company-week",
            "tabfm_mint_shrink",
            mint_predictions["actual"].to_numpy(float),
            mint_predictions["tabfm_mint_shrink"].to_numpy(float),
        )
    )
    mint_weekly = mint_predictions.groupby("week_start_date", observed=True).agg(
        actual=("actual", "sum"), prediction=("mint_reconciled_total", "first")
    )
    metric_rows.append(
        metric_row(
            SPLIT_LABELS["test"],
            "total-week",
            "tabfm_mint_shrink",
            mint_weekly["actual"].to_numpy(float),
            mint_weekly["prediction"].to_numpy(float),
        )
    )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output / "model_comparison_metrics.csv", index=False)

    config_snapshot = output / "run_config.yaml"
    config_snapshot.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    weight_files = sorted(checkpoint.glob("*/*model*.safetensors"))
    manifest = {
        "run_name": config["run_name"],
        "research_status": config["research_status"],
        "chronology": {"train": "2020-2023", "model_selection": "2024", "holdout_diagnostic": "2025"},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "tabfm_version": __import__("tabfm").__version__,
        "tabfm_source_commit": tabfm_config["source_commit"],
        "checkpoint_id": tabfm_config["checkpoint_id"],
        "checkpoint_path": str(checkpoint.relative_to(ROOT)),
        "checkpoint_files": [
            {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": checksum(path)}
            for path in weight_files
        ],
        "model_formula": "I(occurrence_probability >= threshold) * [normal or spike log1p quantity expert]",
        "spike_definition": f"point-in-time group P{int(100 * float(hurdle_config['spike_quantile']))} with minimum quantity {hurdle_config['minimum_spike_quantity']}",
        "mint_information_boundary": "2025 MinT covariance uses 2024 TabFM company/total residuals only",
        "mint": mint_diagnostics,
        "max_evaluation_rows": max_evaluation_rows,
        "warning": "Post-hoc challenger; 2025 is not a pristine confirmatory test for the wider thesis model search.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary = {
        "selected_probability_thresholds": {"occurrence": selected_occurrence_threshold, "spike": selected_spike_threshold},
        "metrics": metrics.to_dict(orient="records"),
        "classification_metrics": classification_rows,
        "mint": mint_diagnostics,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False))
    print(json.dumps({"thresholds": summary["selected_probability_thresholds"], "mint": mint_diagnostics}, indent=2))
    print(output)


def postprocess_saved(config: dict[str, Any], output: Path) -> None:
    """Finish metrics/MinT from completed TabFM inference artifacts."""

    required = [
        output / "valid_all_sku_predictions.parquet",
        output / "test_all_sku_predictions.parquet",
        output / "valid_company_week_predictions.parquet",
        output / "test_company_week_predictions.parquet",
        output / "classification_metrics.csv",
        output / "stage_runtime.csv",
        output / "selected_probability_thresholds.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Saved inference artifacts are incomplete: {missing}")

    metrics_rows: list[dict[str, Any]] = []
    methods = [
        "naive_lag1",
        "seasonal_naive_lag52",
        "dynamic_p95_hybrid",
        "tabfm_hurdle_spike",
    ]
    company_frames: dict[str, pd.DataFrame] = {}
    for split in ("valid", "test"):
        sku = pd.read_parquet(output / f"{split}_all_sku_predictions.parquet")
        company = pd.read_parquet(output / f"{split}_company_week_predictions.parquet")
        company_frames[split] = company
        for method in methods:
            metrics_rows.append(
                metric_row(
                    SPLIT_LABELS[split],
                    "sku-week",
                    method,
                    sku["actual"].to_numpy(float),
                    sku[method].to_numpy(float),
                )
            )
            metrics_rows.append(
                metric_row(
                    SPLIT_LABELS[split],
                    "company-week",
                    method,
                    company["actual"].to_numpy(float),
                    company[method].to_numpy(float),
                )
            )
            weekly = company.groupby("week_start_date", observed=True)[["actual", method]].sum()
            metrics_rows.append(
                metric_row(
                    SPLIT_LABELS[split],
                    "total-week",
                    method,
                    weekly["actual"].to_numpy(float),
                    weekly[method].to_numpy(float),
                )
            )

    history_columns = ["week_start_date", TARGET]
    history = pd.concat(
        [
            pd.read_parquet(ROOT / config["paths"][split], columns=history_columns)
            for split in ("train", "valid")
        ],
        ignore_index=True,
    )
    history["week_start_date"] = pd.to_datetime(history["week_start_date"])
    mint_predictions, mint_diagnostics = mint_reconcile(
        company_frames["valid"], company_frames["test"], history
    )
    mint_predictions.to_parquet(
        output / "test_tabfm_mint_company_week_predictions.parquet", index=False
    )
    metrics_rows.append(
        metric_row(
            SPLIT_LABELS["test"],
            "company-week",
            "tabfm_mint_shrink",
            mint_predictions["actual"].to_numpy(float),
            mint_predictions["tabfm_mint_shrink"].to_numpy(float),
        )
    )
    mint_weekly = mint_predictions.groupby("week_start_date", observed=True).agg(
        actual=("actual", "sum"), prediction=("mint_reconciled_total", "first")
    )
    metrics_rows.append(
        metric_row(
            SPLIT_LABELS["test"],
            "total-week",
            "tabfm_mint_shrink",
            mint_weekly["actual"].to_numpy(float),
            mint_weekly["prediction"].to_numpy(float),
        )
    )
    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(output / "model_comparison_metrics.csv", index=False)

    tabfm_config = config["tabfm"]
    hurdle_config = config["hurdle"]
    checkpoint = ROOT / config["paths"]["checkpoint"]
    weight_files = sorted(checkpoint.glob("*/*model*.safetensors"))
    thresholds = json.loads(
        (output / "selected_probability_thresholds.json").read_text(encoding="utf-8")
    )
    classification_rows = pd.read_csv(output / "classification_metrics.csv").to_dict(
        orient="records"
    )
    (output / "run_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    manifest = {
        "run_name": config["run_name"],
        "research_status": config["research_status"],
        "chronology": {
            "train": "2020-2023",
            "model_selection": "2024",
            "holdout_diagnostic": "2025",
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "tabfm_version": __import__("tabfm").__version__,
        "tabfm_source_commit": tabfm_config["source_commit"],
        "checkpoint_id": tabfm_config["checkpoint_id"],
        "checkpoint_path": str(checkpoint.relative_to(ROOT)),
        "checkpoint_files": [
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": checksum(path),
            }
            for path in weight_files
        ],
        "model_formula": "I(occurrence_probability >= threshold) * [normal or spike log1p quantity expert]",
        "spike_definition": f"point-in-time group P{int(100 * float(hurdle_config['spike_quantile']))} with minimum quantity {hurdle_config['minimum_spike_quantity']}",
        "mint_information_boundary": "2025 MinT covariance uses 2024 TabFM company/total residuals only",
        "mint": mint_diagnostics,
        "postprocessed_from_saved_inference": True,
        "warning": "Post-hoc challenger; 2025 is not a pristine confirmatory test for the wider thesis model search.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary = {
        "selected_probability_thresholds": thresholds,
        "metrics": metrics.to_dict(orient="records"),
        "classification_metrics": classification_rows,
        "mint": mint_diagnostics,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False))
    print(json.dumps({"thresholds": thresholds, "mint": mint_diagnostics}, indent=2))
    print(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/tabfm_mint_hurdle_spike.yaml"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-evaluation-rows", type=int)
    parser.add_argument("--postprocess-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output = args.output_dir or ROOT / config["paths"]["output"]
    if args.postprocess_only:
        postprocess_saved(config, output.resolve())
    else:
        run(config, output.resolve(), max_evaluation_rows=args.max_evaluation_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
