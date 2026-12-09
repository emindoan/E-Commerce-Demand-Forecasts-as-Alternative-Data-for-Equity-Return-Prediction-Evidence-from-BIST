"""Optuna optimization over expanding-window validation folds."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import regression_metrics
from src.evaluation.reports import write_json
from src.training.time_series_cv import ExpandingWindowSplitter
from src.training.trainer import Trainer

OPTIMIZATION_METRICS = {"wmape", "smape", "mae", "rmse", "rmsle"}


def stable_fold_score(scores, penalty=0.0, direction="minimize"):
    """Combine temporal-fold mean with a penalty for unstable fold performance."""

    values = np.asarray(scores, dtype=float)
    if values.size == 0:
        raise ValueError("At least one fold score is required")
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if values.size > 1 else 0.0
    signed_penalty = float(penalty) * std
    selection = mean + signed_penalty if direction == "minimize" else mean - signed_penalty
    return selection, mean, std


def sample_search_space(
    trial, search_space: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    sampled = {}
    for name, specification in search_space.items():
        kind = specification["type"]
        if kind == "int":
            sampled[name] = trial.suggest_int(
                name,
                int(specification["low"]),
                int(specification["high"]),
                step=int(specification.get("step", 1)),
                log=bool(specification.get("log", False)),
            )
        elif kind == "float":
            sampled[name] = trial.suggest_float(
                name,
                float(specification["low"]),
                float(specification["high"]),
                step=specification.get("step"),
                log=bool(specification.get("log", False)),
            )
        elif kind == "categorical":
            sampled[name] = trial.suggest_categorical(name, specification["choices"])
        else:
            raise ValueError(
                f"Unsupported Optuna search-space type '{kind}' for {name}"
            )
    return sampled


class OptunaTimeSeriesTuner:
    def __init__(
        self,
        splitter: ExpandingWindowSplitter,
        metric="wmape",
        direction="minimize",
        n_trials=30,
        timeout=3600,
        seed=42,
        n_jobs=1,
        stability_penalty=0.0,
        storage=None,
        study_name=None,
        load_if_exists=True,
    ):
        self.splitter = splitter
        if metric not in OPTIMIZATION_METRICS:
            raise ValueError(
                f"Optuna metric must be one of {sorted(OPTIMIZATION_METRICS)}; "
                f"received '{metric}'"
            )
        self.metric = metric
        self.direction = direction
        self.n_trials = int(n_trials)
        self.timeout = None if timeout is None else int(timeout)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.stability_penalty = float(stability_penalty)
        if self.stability_penalty < 0:
            raise ValueError("stability_penalty cannot be negative")
        self.storage = storage
        self.study_name = study_name
        self.load_if_exists = bool(load_if_exists)

    def tune(
        self,
        model_builder: Callable[[dict[str, Any]], Any],
        search_space: dict[str, dict[str, Any]],
        X: pd.DataFrame,
        y,
        dates,
        output_dir: str | Path,
    ) -> dict[str, Any]:
        if not search_space:
            return {}
        try:
            import optuna
        except ImportError as exc:  # pragma: no cover - dependency-specific
            raise ImportError(
                "Optuna is enabled but not installed. Run `pip install optuna` "
                "or install requirements-models.txt."
            ) from exc

        folds = self.splitter.split(dates)
        target = np.asarray(y, dtype=float)
        trainer = Trainer()
        sampler = optuna.samplers.TPESampler(seed=self.seed)
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=max(3, self.n_trials // 10)
        )
        study = optuna.create_study(
            direction=self.direction,
            sampler=sampler,
            pruner=pruner,
            storage=self.storage,
            study_name=self.study_name,
            load_if_exists=self.load_if_exists,
        )

        def objective(trial):
            candidate = sample_search_space(trial, search_space)
            fold_scores = []
            for fold in folds:
                model = model_builder(candidate)
                result = trainer.fit_predict(
                    model,
                    X.iloc[fold.train_indices],
                    target[fold.train_indices],
                    X.iloc[fold.valid_indices],
                    target[fold.valid_indices],
                )
                prediction = np.clip(result.prediction, 0, None)
                score = regression_metrics(target[fold.valid_indices], prediction)[
                    self.metric
                ]
                fold_scores.append(score)
                interim, _, _ = stable_fold_score(
                    fold_scores,
                    self.stability_penalty,
                    self.direction,
                )
                trial.report(interim, step=fold.number)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            selection, fold_mean, fold_std = stable_fold_score(
                fold_scores,
                self.stability_penalty,
                self.direction,
            )
            trial.set_user_attr("fold_scores", fold_scores)
            trial.set_user_attr("fold_mean", fold_mean)
            trial.set_user_attr("fold_std", fold_std)
            trial.set_user_attr("stability_penalty", self.stability_penalty)
            return selection

        # Failed trials must not consume the requested trial budget.  This is
        # especially important when resuming a persistent study after fixing a
        # model error: a study containing only failed trials still needs to run.
        counted_trials = sum(
            trial.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
            for trial in study.trials
        )
        remaining_trials = max(0, self.n_trials - counted_trials)
        if remaining_trials:
            study.optimize(
                objective,
                n_trials=remaining_trials,
                timeout=self.timeout,
                n_jobs=self.n_jobs,
                gc_after_trial=True,
                show_progress_bar=False,
            )
        complete_trials = [
            trial
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
        ]
        if not complete_trials:
            raise RuntimeError(
                "Optuna did not complete a trial, so no best parameters are "
                "available. Check the failed trial traceback in the console or "
                "optuna_trials.csv."
            )
        self.best_value_ = float(study.best_value)
        self.study_ = study
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        study.trials_dataframe().to_csv(destination / "optuna_trials.csv", index=False)
        write_json(study.best_params, destination / "best_params.json")
        write_json(
            {
                "best_value": study.best_value,
                "metric": self.metric,
                "direction": self.direction,
                "stability_penalty": self.stability_penalty,
                "study_name": self.study_name,
                "storage": self.storage,
                "requested_total_trials": self.n_trials,
                "completed_trials": len(complete_trials),
                "pruned_trials": sum(
                    trial.state == optuna.trial.TrialState.PRUNED
                    for trial in study.trials
                ),
                "failed_trials": sum(
                    trial.state == optuna.trial.TrialState.FAIL
                    for trial in study.trials
                ),
            },
            destination / "optuna_summary.json",
        )
        return dict(study.best_params)
