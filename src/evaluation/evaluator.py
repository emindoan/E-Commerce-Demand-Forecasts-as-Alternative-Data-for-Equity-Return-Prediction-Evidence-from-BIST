"""Model-independent evaluation and report generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import classification_metrics, regression_metrics
from src.evaluation.plots import (
    plot_actual_prediction,
    plot_confusion,
    plot_feature_importance,
    plot_prediction_distribution,
    plot_residuals,
    plot_roc_pr,
)
from src.evaluation.probabilistic import (
    aggregate_predictive_scenarios,
    probabilistic_metrics,
    quantile_label,
)
from src.evaluation.reports import write_json, write_markdown_summary
from src.evaluation.segmentation import grouped_metrics, segment_metrics


class Evaluator:
    """Create consistent metrics and artifacts for any model adapter."""

    def __init__(
        self,
        group_columns=("sku", "brand", "mainCategoryId", "h3_desc"),
        date_column="week_start_date",
        quantiles=(0.95, 0.99),
        event_probability_threshold=0.5,
        quantity_positive_threshold=0.5,
        min_group_rows=1,
        probabilistic_group_columns=("company_name", "buycat_name"),
        probabilistic_aggregation_levels=("horizon", "week", "month"),
        metadata_columns=(),
        save_predictions=True,
        save_plots=True,
    ):
        self.group_columns = tuple(group_columns)
        self.date_column = date_column
        self.quantiles = tuple(quantiles)
        self.event_probability_threshold = float(event_probability_threshold)
        self.quantity_positive_threshold = float(quantity_positive_threshold)
        self.min_group_rows = int(min_group_rows)
        self.probabilistic_group_columns = tuple(probabilistic_group_columns)
        self.probabilistic_aggregation_levels = tuple(
            probabilistic_aggregation_levels
        )
        self.metadata_columns = tuple(metadata_columns)
        self.save_predictions = bool(save_predictions)
        self.save_plots = bool(save_plots)

    def evaluate(
        self,
        y_true,
        prediction,
        dataframe: pd.DataFrame | None,
        model_name: str,
        output_dir: str | Path,
        split_name: str,
        probability=None,
        probability_threshold=None,
        interval_lower=None,
        interval_upper=None,
        quantile_predictions: dict[float, np.ndarray] | None = None,
        predictive_samples=None,
        feature_importance: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        actual = np.asarray(y_true, dtype=float).reshape(-1)
        predicted = np.asarray(prediction, dtype=float).reshape(-1)
        if actual.size != predicted.size:
            raise ValueError("Actual and prediction arrays must have the same length")
        if not np.isfinite(predicted).all():
            raise ValueError("Predictions contain NaN or infinite values")

        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        prefix = split_name.lower().replace(" ", "_")
        metadata = (
            dataframe.reset_index(drop=True)
            if dataframe is not None
            else pd.DataFrame(index=range(len(actual)))
        )

        actual_event = (actual > 0).astype(int)
        if probability is not None:
            score = np.asarray(probability, dtype=float).reshape(-1)
            if score.size != actual.size:
                raise ValueError(
                    "Probability and actual arrays must have the same length"
                )
            threshold = (
                self.event_probability_threshold
                if probability_threshold is None
                else float(probability_threshold)
            )
            predicted_event = (score >= threshold).astype(int)
        else:
            score = predicted
            predicted_event = (predicted >= self.quantity_positive_threshold).astype(
                int
            )

        metrics = regression_metrics(actual, predicted)
        metrics.update(classification_metrics(actual_event, predicted_event, score))
        if probability is not None:
            metrics["event_threshold"] = float(threshold)
        metrics["actual_zero_rate"] = float((actual == 0).mean())
        metrics["predicted_zero_rate"] = float((predicted_event == 0).mean())

        quantile_values = None
        if quantile_predictions is not None:
            quantile_values = {
                float(quantile): np.asarray(values, dtype=float).reshape(-1)
                for quantile, values in quantile_predictions.items()
            }
            metrics.update(probabilistic_metrics(actual, quantile_values))
            if interval_lower is None and 0.10 in quantile_values:
                interval_lower = quantile_values[0.10]
            if interval_upper is None and 0.90 in quantile_values:
                interval_upper = quantile_values[0.90]

        lower = (
            None if interval_lower is None else np.asarray(interval_lower, dtype=float)
        )
        upper = (
            None if interval_upper is None else np.asarray(interval_upper, dtype=float)
        )
        if lower is not None or upper is not None:
            if (
                lower is None
                or upper is None
                or len(lower) != len(actual)
                or len(upper) != len(actual)
            ):
                raise ValueError(
                    "Both predictive interval bounds must match actual length"
                )
            if not np.isfinite(lower).all() or not np.isfinite(upper).all():
                raise ValueError("Predictive intervals contain NaN or infinite values")
            metrics["interval_coverage"] = float(
                ((actual >= lower) & (actual <= upper)).mean()
            )
            metrics["interval_mean_width"] = float((upper - lower).mean())
            metrics["interval_below_rate"] = float((actual < lower).mean())
            metrics["interval_above_rate"] = float((actual > upper).mean())

        actual_positive_mask = actual > 0
        if actual_positive_mask.any():
            metrics.update(
                {
                    f"actual_positive_{key}": value
                    for key, value in regression_metrics(
                        actual[actual_positive_mask], predicted[actual_positive_mask]
                    ).items()
                }
            )

        artifact_paths: list[Path] = []
        samples = None
        if predictive_samples is not None:
            samples = np.asarray(predictive_samples, dtype=float)
            if samples.ndim != 2 or samples.shape[0] != len(actual):
                raise ValueError(
                    "Predictive samples must have shape (n_rows, n_samples)"
                )
            if samples.shape[1] < 2 or not np.isfinite(samples).all():
                raise ValueError(
                    "Predictive samples must contain at least two finite draws"
                )
            for group_column in self.probabilistic_group_columns:
                for level in self.probabilistic_aggregation_levels:
                    table, summary = aggregate_predictive_scenarios(
                        metadata,
                        actual,
                        predicted,
                        samples,
                        group_column,
                        self.date_column,
                        level,
                    )
                    if table.empty:
                        continue
                    path = (
                        destination
                        / f"{prefix}_{group_column}_{level}_probabilistic_metrics.csv"
                    )
                    table.to_csv(path, index=False)
                    artifact_paths.append(path)
                    metric_prefix = f"{group_column}_{level}_"
                    metrics.update(
                        {f"{metric_prefix}{key}": value for key, value in summary.items()}
                    )

        metric_path = destination / f"{prefix}_metrics.json"
        write_json(metrics, metric_path)
        artifact_paths.append(metric_path)
        pd.DataFrame([metrics]).to_csv(
            destination / f"{prefix}_metrics.csv", index=False
        )
        artifact_paths.append(destination / f"{prefix}_metrics.csv")

        segment_table = segment_metrics(actual, predicted, self.quantiles)
        segment_path = destination / f"{prefix}_segment_metrics.csv"
        segment_table.to_csv(segment_path, index=False)
        artifact_paths.append(segment_path)

        for group_column in self.group_columns:
            table = grouped_metrics(
                metadata,
                actual,
                predicted,
                group_column,
                min_rows=self.min_group_rows,
            )
            if not table.empty:
                path = destination / f"{prefix}_{group_column}_metrics.csv"
                table.to_csv(path, index=False)
                artifact_paths.append(path)

        if self.save_predictions:
            metadata_columns = list(
                dict.fromkeys(
                    [
                        column
                        for column in (
                            self.date_column,
                            *self.group_columns,
                            *self.probabilistic_group_columns,
                            *self.metadata_columns,
                        )
                        if column in metadata.columns
                    ]
                )
            )
            prediction_table = metadata[metadata_columns].copy()
            prediction_table["actual"] = actual
            prediction_table["prediction"] = predicted
            prediction_table["residual"] = actual - predicted
            prediction_table["absolute_error"] = np.abs(actual - predicted)
            prediction_table["actual_positive"] = actual_event
            prediction_table["predicted_positive"] = predicted_event
            if probability is not None:
                prediction_table["positive_probability"] = score
            if quantile_values is not None:
                for quantile in sorted(quantile_values):
                    prediction_table[f"prediction_{quantile_label(quantile)}"] = (
                        quantile_values[quantile]
                    )
            if lower is not None and upper is not None:
                prediction_table["prediction_lower"] = lower
                prediction_table["prediction_upper"] = upper
            path = destination / f"{prefix}_predictions.parquet"
            prediction_table.to_parquet(path, index=False)
            artifact_paths.append(path)

        if feature_importance is not None and not feature_importance.empty:
            path = destination / f"{prefix}_feature_importance.csv"
            feature_importance.to_csv(path, index=False)
            artifact_paths.append(path)

        if self.save_plots:
            dates = metadata.get(self.date_column, None)
            artifact_paths.extend(
                [
                    plot_actual_prediction(
                        actual,
                        predicted,
                        destination / f"{prefix}_actual_vs_prediction.png",
                        dates=dates,
                    ),
                    plot_residuals(
                        actual, predicted, destination / f"{prefix}_residuals.png"
                    ),
                    plot_prediction_distribution(
                        actual,
                        predicted,
                        destination / f"{prefix}_prediction_distribution.png",
                    ),
                    plot_confusion(
                        actual_event,
                        predicted_event,
                        destination / f"{prefix}_confusion_matrix.png",
                    ),
                ]
            )
            artifact_paths.extend(
                plot_roc_pr(
                    actual_event,
                    score,
                    destination / f"{prefix}_roc_curve.png",
                    destination / f"{prefix}_precision_recall_curve.png",
                )
            )
            if feature_importance is not None and not feature_importance.empty:
                artifact_paths.append(
                    plot_feature_importance(
                        feature_importance,
                        destination / f"{prefix}_feature_importance.png",
                    )
                )

        summary_path = destination / f"{prefix}_evaluation.md"
        write_markdown_summary(
            model_name,
            split_name,
            metrics,
            [path.name for path in artifact_paths],
            summary_path,
        )
        return metrics
