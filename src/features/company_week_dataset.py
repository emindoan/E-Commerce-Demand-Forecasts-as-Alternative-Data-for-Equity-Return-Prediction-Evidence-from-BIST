"""Leakage-safe company-week dataset built from Stage-1 forecast artifacts."""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class CompanyWeekDatasetBuilder:
    """Aggregate row forecasts and point-in-time features to company-week rows.

    Training data must be based on temporal out-of-fold Stage-1 predictions.  The
    validation and test artifacts must likewise be genuine out-of-sample
    predictions.  This allows a Stage-2 calibration model to use the Stage-1
    forecasts without learning from in-sample residuals.
    """

    default_raw_columns = (
        "total_quantity",
        "total_revenue",
        "buycat_name",
        "sku_age_weeks",
        "fe_never_sold",
        "fe_next_week_campaign_count",
    )

    def __init__(self, config: dict[str, Any], project_root: str | Path = "."):
        self.config = dict(config)
        self.project_root = Path(project_root).resolve()
        self.date_column = self.config.get("date_column", "week_start_date")
        self.sku_column = self.config.get("sku_column", "sku")
        self.company_column = self.config.get("company_column", "company_name")
        self.target = self.config.get("target", "target_next_week_qty")
        self.raw_columns = tuple(
            self.config.get("raw_feature_columns", self.default_raw_columns)
        )
        self.feature_columns_: list[str] = []

    def build(self) -> dict[str, Path]:
        destination = self._resolve(
            self.config.get("output_dir", "outputs/company_week_datasets/baseline")
        )
        destination.mkdir(parents=True, exist_ok=True)

        raw_frames = {
            split: self._load_raw(path)
            for split, path in self.config["raw_data"].items()
        }
        history = self._company_history(pd.concat(raw_frames.values(), ignore_index=True))

        prediction_frames = {
            "train": self._load_prediction_glob(
                self._stage1_path("train_oof_glob"), raw_frames["train"]
            ),
            "valid": self._load_prediction_file(self._stage1_path("validation")),
            "test": self._load_prediction_file(self._stage1_path("test")),
        }

        datasets: dict[str, pd.DataFrame] = {}
        for split in ("train", "valid", "test"):
            frame = self._aggregate_split(
                prediction_frames[split], raw_frames[split], history
            )
            datasets[split] = frame

        datasets = self._add_adaptive_forecast_features(datasets)
        self._validate_temporal_boundaries(datasets)
        key_columns = {self.company_column, self.date_column, "target_week_start"}
        self.feature_columns_ = [
            column
            for column in datasets["train"].columns
            if column not in key_columns | {self.target}
        ]
        # Company identity is a model feature even though it is also an entity key.
        self.feature_columns_.insert(0, self.company_column)

        paths = {}
        for split, frame in datasets.items():
            path = destination / f"{split}_company_week.parquet"
            frame.to_parquet(path, index=False)
            paths[split] = path

        manifest = {
            "stage1_artifacts": self.config["stage1_artifacts"],
            "raw_data": self.config["raw_data"],
            "date_column": self.date_column,
            "target_week_column": "target_week_start",
            "company_column": self.company_column,
            "target": self.target,
            "feature_columns": self.feature_columns_,
            "evaluation_protocol": "weekly_walk_forward",
            "adaptive_forecast": {
                "point_error_window_weeks": int(
                    self.config.get("adaptive_error_window_weeks", 8)
                ),
                "interval_error_window_weeks": int(
                    self.config.get("adaptive_interval_window_weeks", 26)
                ),
                "uses_current_or_future_target": False,
                "requires_previous_realized_company_demand": True,
            },
            "dynamic_challengers": {
                "ewma_error_alpha": float(
                    self.config.get("ewma_error_alpha", 0.25)
                ),
                "dynamic_error_clip": float(
                    self.config.get("dynamic_error_clip", 0.75)
                ),
                "kalman_process_variance": float(
                    self.config.get("kalman_process_variance", 0.01)
                ),
                "kalman_observation_variance": float(
                    self.config.get("kalman_observation_variance", 0.16)
                ),
                "kalman_initial_variance": float(
                    self.config.get("kalman_initial_variance", 0.25)
                ),
                "uses_current_or_future_target": False,
                "requires_previous_realized_company_demand": True,
            },
            "rows": {split: len(frame) for split, frame in datasets.items()},
            "date_ranges": {
                split: {
                    "start": str(frame[self.date_column].min().date()),
                    "end": str(frame[self.date_column].max().date()),
                }
                for split, frame in datasets.items()
            },
        }
        (destination / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return paths

    def _load_raw(self, configured_path: str | Path) -> pd.DataFrame:
        path = self._resolve(configured_path)
        columns = list(
            dict.fromkeys(
                [
                    self.sku_column,
                    self.date_column,
                    self.company_column,
                    self.target,
                    *self.raw_columns,
                ]
            )
        )
        frame = pd.read_parquet(path, columns=columns)
        frame[self.date_column] = pd.to_datetime(frame[self.date_column], errors="raise")
        keys = [self.sku_column, self.date_column]
        if frame.duplicated(keys).any():
            raise ValueError(f"Raw data contains duplicate keys: {path}")
        return frame

    def _load_prediction_glob(
        self, pattern: Path, raw_reference: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        files = [Path(path) for path in sorted(glob.glob(str(pattern)))]
        if not files:
            raise FileNotFoundError(f"No Stage-1 OOF prediction files match {pattern}")
        frames = [
            self._load_prediction_file(path, raw_reference=raw_reference)
            for path in files
        ]
        combined = pd.concat(frames, ignore_index=True)
        self._validate_prediction_keys(combined, str(pattern))
        return combined

    def _load_prediction_file(
        self, path: Path, raw_reference: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"Stage-1 prediction artifact does not exist: {path}")
        frame = pd.read_parquet(path)
        required = {self.date_column, "actual", "prediction"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{path} is missing Stage-1 columns: {missing}")
        frame[self.date_column] = pd.to_datetime(frame[self.date_column], errors="raise")
        identity = {self.sku_column, self.company_column, "buycat_name"}
        missing_identity = identity - set(frame.columns)
        if missing_identity:
            if raw_reference is None:
                raise ValueError(
                    f"{path} is missing Stage-1 identity columns: "
                    f"{sorted(missing_identity)}"
                )
            frame = self._restore_prediction_identity(frame, raw_reference, path)
        self._validate_prediction_keys(frame, str(path))
        return frame

    def _restore_prediction_identity(
        self, predictions: pd.DataFrame, raw: pd.DataFrame, source: Path
    ) -> pd.DataFrame:
        """Restore fold identities when compact prediction files saved only dates.

        ExperimentRunner preserves validation-row order.  We still verify both the
        complete date sequence and actual target before accepting this positional
        reconstruction, so a changed/raw dataset cannot silently attach bad keys.
        """

        dates = predictions[self.date_column].drop_duplicates()
        reference = raw[raw[self.date_column].isin(dates)].copy()
        if len(reference) != len(predictions):
            raise ValueError(
                f"Cannot restore Stage-1 identities for {source}: row counts differ"
            )
        if not np.array_equal(
            reference[self.date_column].to_numpy(),
            predictions[self.date_column].to_numpy(),
        ):
            raise ValueError(
                f"Cannot restore Stage-1 identities for {source}: row order differs"
            )
        if not np.allclose(
            reference[self.target].to_numpy(float),
            predictions["actual"].to_numpy(float),
        ):
            raise ValueError(
                f"Cannot restore Stage-1 identities for {source}: targets differ"
            )
        restored = predictions.copy()
        for column in (self.sku_column, self.company_column, "buycat_name"):
            restored[column] = reference[column].to_numpy()
        return restored

    def _validate_prediction_keys(self, frame: pd.DataFrame, source: str) -> None:
        keys = [self.sku_column, self.date_column]
        if frame.duplicated(keys).any():
            raise ValueError(f"Stage-1 predictions contain duplicate keys: {source}")

    def _aggregate_split(
        self,
        predictions: pd.DataFrame,
        raw: pd.DataFrame,
        history: pd.DataFrame,
    ) -> pd.DataFrame:
        keys = [self.sku_column, self.date_column]
        raw_payload = raw.drop(columns=[self.company_column], errors="ignore")
        merged = predictions.merge(
            raw_payload,
            on=keys,
            how="left",
            validate="one_to_one",
            suffixes=("", "_raw"),
        )
        if merged[self.target].isna().any():
            raise ValueError("Stage-1 rows could not all be matched to processed data")
        if not np.allclose(
            merged["actual"].to_numpy(float),
            merged[self.target].to_numpy(float),
        ):
            raise ValueError("Stage-1 actual values differ from the processed target")

        point = pd.to_numeric(merged["prediction"], errors="coerce").clip(lower=0)
        merged["_point"] = point
        for label, fallback in (("p10", point), ("p50", point), ("p90", point)):
            column = f"prediction_{label}"
            merged[f"_{label}"] = (
                pd.to_numeric(merged[column], errors="coerce").clip(lower=0)
                if column in merged
                else fallback
            )
        if "positive_probability" in merged:
            merged["_positive_probability"] = pd.to_numeric(
                merged["positive_probability"], errors="coerce"
            ).clip(0, 1)
        elif "predicted_positive" in merged:
            merged["_positive_probability"] = pd.to_numeric(
                merged["predicted_positive"], errors="coerce"
            ).clip(0, 1)
        else:
            merged["_positive_probability"] = (point > 0).astype(float)

        merged["_predicted_active"] = (point > 0).astype(int)
        merged["_current_active"] = (merged["total_quantity"] > 0).astype(int)
        merged["_campaign_sku"] = (
            merged["fe_next_week_campaign_count"] > 0
        ).astype(int)
        merged["_new_sku"] = (merged["sku_age_weeks"] <= 4).astype(int)

        group_keys = [self.company_column, self.date_column]
        aggregate = (
            merged.groupby(group_keys, observed=True, sort=True)
            .agg(
                target_next_week_qty=("actual", "sum"),
                bottom_up_point=("_point", "sum"),
                bottom_up_p10_sum=("_p10", "sum"),
                bottom_up_p50_sum=("_p50", "sum"),
                bottom_up_p90_sum=("_p90", "sum"),
                bottom_up_positive_probability_sum=("_positive_probability", "sum"),
                bottom_up_positive_probability_mean=("_positive_probability", "mean"),
                bottom_up_predicted_active_skus=("_predicted_active", "sum"),
                forecast_sku_count=(self.sku_column, "nunique"),
                forecast_buycat_count=("buycat_name", "nunique"),
            )
            .reset_index()
        )

        concentration = self._concentration_features(merged, group_keys)
        aggregate = aggregate.merge(
            concentration, on=group_keys, how="left", validate="one_to_one"
        )
        aggregate = aggregate.merge(
            history, on=group_keys, how="left", validate="one_to_one"
        )
        aggregate["target_week_start"] = aggregate[self.date_column] + pd.Timedelta(
            days=7
        )
        target_week = aggregate["target_week_start"].dt.isocalendar()
        aggregate["target_week_of_year"] = target_week.week.astype(int)
        aggregate["target_month"] = aggregate["target_week_start"].dt.month
        aggregate["target_quarter"] = aggregate["target_week_start"].dt.quarter
        angle = 2 * np.pi * aggregate["target_week_of_year"] / 52.0
        aggregate["target_week_sin"] = np.sin(angle)
        aggregate["target_week_cos"] = np.cos(angle)
        aggregate["bottom_up_relative_interval_width"] = (
            aggregate["bottom_up_p90_sum"] - aggregate["bottom_up_p10_sum"]
        ).clip(lower=0) / (aggregate["bottom_up_point"] + 1.0)
        aggregate["bottom_up_vs_company_roll13_log"] = np.log1p(
            aggregate["bottom_up_point"].clip(lower=0)
        ) - np.log1p(aggregate["company_quantity_roll_13w_median"].clip(lower=0))
        aggregate["current_vs_company_roll13_log"] = np.log1p(
            aggregate["current_quantity_sum"].clip(lower=0)
        ) - np.log1p(aggregate["company_quantity_roll_13w_median"].clip(lower=0))
        aggregate["company_campaign_sku_share"] = (
            aggregate["current_campaign_sku_count"]
            / aggregate["current_sku_count"].clip(lower=1)
        )
        aggregate["company_active_sku_deviation_4w"] = (
            aggregate["current_active_sku_count"]
            - aggregate["company_active_sku_roll_4w_mean"]
        )

        if aggregate.isna().any().any():
            # History lags are expected to be missing for short-history companies;
            # model preprocessing imputes them fold-safely. Identity and target may
            # never be missing.
            required = [self.company_column, self.date_column, self.target]
            if aggregate[required].isna().any().any():
                raise ValueError("Company-week identity or target contains nulls")
        return aggregate.sort_values(group_keys, ignore_index=True)

    def _concentration_features(
        self, merged: pd.DataFrame, group_keys: list[str]
    ) -> pd.DataFrame:
        rows = []
        for keys, group in merged.groupby(group_keys, observed=True, sort=True):
            point = group["_point"].to_numpy(float)
            current = pd.to_numeric(group["total_quantity"], errors="coerce").fillna(0).to_numpy(float)
            buycat = group.groupby("buycat_name", observed=True)["_point"].sum().to_numpy(float)
            rows.append(
                {
                    self.company_column: keys[0],
                    self.date_column: keys[1],
                    "bottom_up_top1_sku_share": self._top_share(point, 1),
                    "bottom_up_top5_sku_share": self._top_share(point, 5),
                    "current_top1_sku_share": self._top_share(current, 1),
                    "current_top5_sku_share": self._top_share(current, 5),
                    "bottom_up_top_buycat_share": self._top_share(buycat, 1),
                    "bottom_up_buycat_entropy": self._entropy(buycat),
                }
            )
        return pd.DataFrame(rows)

    def _company_history(self, raw: pd.DataFrame) -> pd.DataFrame:
        raw = raw.copy()
        raw["_current_active"] = (raw["total_quantity"] > 0).astype(int)
        raw["_campaign_sku"] = (raw["fe_next_week_campaign_count"] > 0).astype(int)
        raw["_new_sku"] = (raw["sku_age_weeks"] <= 4).astype(int)
        raw["_never_sold"] = pd.to_numeric(
            raw["fe_never_sold"], errors="coerce"
        ).fillna(0)
        group_keys = [self.company_column, self.date_column]
        history = (
            raw.groupby(group_keys, observed=True, sort=True)
            .agg(
                current_quantity_sum=("total_quantity", "sum"),
                current_revenue_sum=("total_revenue", "sum"),
                current_sku_count=(self.sku_column, "nunique"),
                current_active_sku_count=("_current_active", "sum"),
                current_buycat_count=("buycat_name", "nunique"),
                current_campaign_sku_count=("_campaign_sku", "sum"),
                current_campaign_count=("fe_next_week_campaign_count", "sum"),
                current_new_sku_count=("_new_sku", "sum"),
                current_never_sold_count=("_never_sold", "sum"),
            )
            .reset_index()
        )
        history = history.sort_values(group_keys, ignore_index=True)
        start = history[self.date_column].min()
        history["time_index"] = (
            (history[self.date_column] - start).dt.days // 7
        ).astype(int)

        pieces = []
        for _, group in history.groupby(self.company_column, observed=True, sort=False):
            group = group.sort_values(self.date_column).copy()
            quantity = group["current_quantity_sum"]
            revenue = group["current_revenue_sum"]
            for lag in (1, 4, 13, 52):
                group[f"company_quantity_lag_{lag}w"] = quantity.shift(lag)
            for window in (4, 13, 26, 52):
                rolling = quantity.rolling(window, min_periods=1)
                group[f"company_quantity_roll_{window}w_mean"] = rolling.mean()
                group[f"company_quantity_roll_{window}w_median"] = rolling.median()
                group[f"company_quantity_roll_{window}w_std"] = rolling.std(ddof=0)
                if window in {26, 52}:
                    group[f"company_quantity_roll_{window}w_p90"] = rolling.quantile(
                        0.90
                    )
            group["company_quantity_roll_13w_cv"] = (
                group["company_quantity_roll_13w_std"]
                / group["company_quantity_roll_13w_mean"].clip(lower=1.0)
            )
            group["company_revenue_roll_4w_mean"] = revenue.rolling(
                4, min_periods=1
            ).mean()
            group["company_active_sku_roll_4w_mean"] = group[
                "current_active_sku_count"
            ].rolling(4, min_periods=1).mean()
            lag_52 = group["company_quantity_lag_52w"]
            group["company_quantity_yoy_log_ratio"] = np.log1p(quantity) - np.log1p(
                lag_52
            )
            pieces.append(group)
        return pd.concat(pieces, ignore_index=True)

    def _add_adaptive_forecast_features(
        self,
        datasets: dict[str, pd.DataFrame],
        split_order: tuple[str, ...] = ("train", "valid", "test"),
    ) -> dict[str, pd.DataFrame]:
        """Add strictly lagged online forecast-error corrections.

        For a row dated week ``t`` the target is week ``t+1``.  Its adaptive
        correction uses forecast errors from rows strictly before ``t`` only,
        whose target weeks are already observed when the new forecast is issued.
        Validation and test are therefore evaluated as weekly walk-forward
        forecasts, never as an unrealistic all-at-once batch.
        """

        point_window = int(self.config.get("adaptive_error_window_weeks", 8))
        interval_window = int(
            self.config.get("adaptive_interval_window_weeks", 26)
        )
        minimum_factor = float(self.config.get("adaptive_factor_min", 0.65))
        maximum_factor = float(self.config.get("adaptive_factor_max", 1.45))
        ewma_alpha = float(self.config.get("ewma_error_alpha", 0.25))
        robust_error_clip = float(self.config.get("dynamic_error_clip", 0.75))
        kalman_process_variance = float(
            self.config.get("kalman_process_variance", 0.01)
        )
        kalman_observation_variance = float(
            self.config.get("kalman_observation_variance", 0.16)
        )
        kalman_initial_variance = float(
            self.config.get("kalman_initial_variance", 0.25)
        )
        if point_window < 1 or interval_window < 2:
            raise ValueError("Adaptive forecast windows are invalid")
        if not 0 < minimum_factor <= 1 <= maximum_factor:
            raise ValueError("Adaptive forecast factor bounds must contain one")
        if not 0.0 < ewma_alpha <= 1.0 or robust_error_clip <= 0:
            raise ValueError("EWMA challenger parameters are invalid")
        if min(
            kalman_process_variance,
            kalman_observation_variance,
            kalman_initial_variance,
        ) <= 0:
            raise ValueError("Kalman challenger variances must be positive")

        if not split_order or set(split_order) != set(datasets):
            raise ValueError("Adaptive split order must name every dataset exactly once")
        pieces = []
        for order, split in enumerate(split_order):
            piece = datasets[split].copy()
            piece["_adaptive_split"] = split
            piece["_adaptive_split_order"] = order
            piece["_adaptive_row_order"] = np.arange(len(piece))
            pieces.append(piece)
        combined = pd.concat(pieces, ignore_index=True).sort_values(
            [self.company_column, self.date_column], ignore_index=True
        )

        output = []
        for _, group in combined.groupby(
            self.company_column, observed=True, sort=False
        ):
            group = group.sort_values(self.date_column).copy()
            actual = pd.to_numeric(group[self.target], errors="coerce").to_numpy(
                float
            )
            bottom_up = pd.to_numeric(
                group["bottom_up_point"], errors="coerce"
            ).to_numpy(float)
            if not np.isfinite(actual).all() or not np.isfinite(bottom_up).all():
                raise ValueError("Adaptive forecast inputs must be finite")

            raw_log_error = np.log((actual + 1.0) / (bottom_up + 1.0))
            factor = np.ones(len(group), dtype=float)
            adaptive = np.empty(len(group), dtype=float)
            adaptive_p10 = np.empty(len(group), dtype=float)
            adaptive_p50 = np.empty(len(group), dtype=float)
            adaptive_p90 = np.empty(len(group), dtype=float)
            ewma_factor = np.ones(len(group), dtype=float)
            ewma_point = np.empty(len(group), dtype=float)
            ewma_p10 = np.empty(len(group), dtype=float)
            ewma_p50 = np.empty(len(group), dtype=float)
            ewma_p90 = np.empty(len(group), dtype=float)
            kalman_factor = np.ones(len(group), dtype=float)
            kalman_point = np.empty(len(group), dtype=float)
            kalman_p10 = np.empty(len(group), dtype=float)
            kalman_p50 = np.empty(len(group), dtype=float)
            kalman_p90 = np.empty(len(group), dtype=float)
            kalman_gain = np.empty(len(group), dtype=float)
            kalman_state_sd = np.empty(len(group), dtype=float)
            error_lag = np.zeros(len(group), dtype=float)
            error_median_4w = np.zeros(len(group), dtype=float)
            error_median_8w = np.zeros(len(group), dtype=float)
            error_median_13w = np.zeros(len(group), dtype=float)
            error_std_8w = np.zeros(len(group), dtype=float)
            history_weeks = np.arange(len(group), dtype=int)
            adaptive_error_history: list[float] = []
            ewma_error_history: list[float] = []
            kalman_error_history: list[float] = []
            ewma_state = 0.0
            kalman_state = 0.0
            kalman_variance = kalman_initial_variance

            p10_fallback = group["bottom_up_p10_sum"].to_numpy(float)
            p50_fallback = group["bottom_up_p50_sum"].to_numpy(float)
            p90_fallback = group["bottom_up_p90_sum"].to_numpy(float)

            def interval_values(
                point,
                residuals,
                row_index,
                p10_values=p10_fallback,
                p50_values=p50_fallback,
                p90_values=p90_fallback,
            ):
                residual_history = np.asarray(
                    residuals[-interval_window:], dtype=float
                )
                if len(residual_history) >= 4:
                    quantiles = np.quantile(
                        residual_history, (0.10, 0.50, 0.90)
                    )
                    values = (point + 1.0) * np.exp(quantiles) - 1.0
                    return np.sort(np.clip(values, 0.0, None))
                return np.sort(
                    np.clip(
                        (
                            p10_values[row_index],
                            p50_values[row_index],
                            p90_values[row_index],
                        ),
                        0.0,
                        None,
                    )
                )

            for index in range(len(group)):
                past_raw = raw_log_error[:index]
                if len(past_raw):
                    error_lag[index] = past_raw[-1]
                    error_median_4w[index] = np.median(past_raw[-4:])
                    error_median_8w[index] = np.median(past_raw[-8:])
                    error_median_13w[index] = np.median(past_raw[-13:])
                    error_std_8w[index] = np.std(past_raw[-8:], ddof=0)
                    factor[index] = np.clip(
                        np.exp(np.median(past_raw[-point_window:])),
                        minimum_factor,
                        maximum_factor,
                    )
                adaptive[index] = max(
                    0.0, (bottom_up[index] + 1.0) * factor[index] - 1.0
                )
                adaptive_p10[index], adaptive_p50[index], adaptive_p90[index] = (
                    interval_values(
                        adaptive[index], adaptive_error_history, index
                    )
                )

                ewma_factor[index] = np.clip(
                    np.exp(ewma_state), minimum_factor, maximum_factor
                )
                ewma_point[index] = max(
                    0.0,
                    (bottom_up[index] + 1.0) * ewma_factor[index] - 1.0,
                )
                ewma_p10[index], ewma_p50[index], ewma_p90[index] = interval_values(
                    ewma_point[index], ewma_error_history, index
                )

                predicted_variance = kalman_variance + kalman_process_variance
                kalman_gain[index] = predicted_variance / (
                    predicted_variance + kalman_observation_variance
                )
                kalman_state_sd[index] = np.sqrt(predicted_variance)
                kalman_factor[index] = np.clip(
                    np.exp(kalman_state), minimum_factor, maximum_factor
                )
                kalman_point[index] = max(
                    0.0,
                    (bottom_up[index] + 1.0) * kalman_factor[index] - 1.0,
                )
                kalman_p10[index], kalman_p50[index], kalman_p90[index] = (
                    interval_values(
                        kalman_point[index], kalman_error_history, index
                    )
                )

                adaptive_error_history.append(
                    float(np.log((actual[index] + 1.0) / (adaptive[index] + 1.0)))
                )
                ewma_error_history.append(
                    float(
                        np.log(
                            (actual[index] + 1.0) / (ewma_point[index] + 1.0)
                        )
                    )
                )
                kalman_error_history.append(
                    float(
                        np.log(
                            (actual[index] + 1.0) / (kalman_point[index] + 1.0)
                        )
                    )
                )

                ewma_innovation = np.clip(
                    raw_log_error[index] - ewma_state,
                    -robust_error_clip,
                    robust_error_clip,
                )
                ewma_state += ewma_alpha * ewma_innovation
                kalman_innovation = np.clip(
                    raw_log_error[index] - kalman_state,
                    -robust_error_clip,
                    robust_error_clip,
                )
                kalman_state += kalman_gain[index] * kalman_innovation
                kalman_variance = (1.0 - kalman_gain[index]) * predicted_variance

            group["company_forecast_log_error_lag_1w"] = error_lag
            group["company_forecast_log_error_roll_4w_median"] = error_median_4w
            group["company_forecast_log_error_roll_8w_median"] = error_median_8w
            group["company_forecast_log_error_roll_13w_median"] = error_median_13w
            group["company_forecast_log_error_roll_8w_std"] = error_std_8w
            group["adaptive_history_weeks"] = history_weeks
            group["adaptive_correction_factor_8w"] = factor
            group["adaptive_bottom_up_point"] = adaptive
            group["adaptive_bottom_up_p10"] = adaptive_p10
            group["adaptive_bottom_up_p50"] = adaptive_p50
            group["adaptive_bottom_up_p90"] = adaptive_p90
            group["ewma_correction_factor"] = ewma_factor
            group["ewma_bottom_up_point"] = ewma_point
            group["ewma_bottom_up_p10"] = ewma_p10
            group["ewma_bottom_up_p50"] = ewma_p50
            group["ewma_bottom_up_p90"] = ewma_p90
            group["kalman_correction_factor"] = kalman_factor
            group["kalman_state_sd"] = kalman_state_sd
            group["kalman_gain"] = kalman_gain
            group["kalman_bottom_up_point"] = kalman_point
            group["kalman_bottom_up_p10"] = kalman_p10
            group["kalman_bottom_up_p50"] = kalman_p50
            group["kalman_bottom_up_p90"] = kalman_p90
            output.append(group)

        combined = pd.concat(output, ignore_index=True)
        result = {}
        for split in split_order:
            frame = combined.loc[combined["_adaptive_split"] == split].sort_values(
                "_adaptive_row_order"
            )
            result[split] = frame.drop(
                columns=[
                    "_adaptive_split",
                    "_adaptive_split_order",
                    "_adaptive_row_order",
                ]
            ).reset_index(drop=True)
        return result

    def _stage1_path(self, name: str) -> Path:
        settings = self.config["stage1_artifacts"]
        root = self._resolve(settings.get("root", "."))
        return root / settings[name]

    def _validate_temporal_boundaries(
        self, datasets: dict[str, pd.DataFrame]
    ) -> None:
        train_end = datasets["train"][self.date_column].max()
        valid_start = datasets["valid"][self.date_column].min()
        valid_end = datasets["valid"][self.date_column].max()
        test_start = datasets["test"][self.date_column].min()
        if not train_end < valid_start:
            raise ValueError("Company train and validation periods overlap")
        if not valid_end < test_start:
            raise ValueError("Company validation and test periods overlap")

    @staticmethod
    def _top_share(values: np.ndarray, count: int) -> float:
        values = np.clip(np.nan_to_num(values, nan=0.0), 0, None)
        denominator = values.sum()
        if denominator <= 0:
            return 0.0
        return float(np.sort(values)[-count:].sum() / denominator)

    @staticmethod
    def _entropy(values: np.ndarray) -> float:
        values = np.clip(np.nan_to_num(values, nan=0.0), 0, None)
        denominator = values.sum()
        if denominator <= 0:
            return 0.0
        probability = values[values > 0] / denominator
        return float(-(probability * np.log(probability)).sum())

    def _resolve(self, path: str | Path) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else self.project_root / candidate
