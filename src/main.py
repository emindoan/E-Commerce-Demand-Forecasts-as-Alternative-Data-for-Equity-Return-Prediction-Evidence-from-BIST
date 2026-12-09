"""Command-line entry point for model experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.models.model_registry import model_status
from src.utils.config import ConfigLoader


def build_parser():
    parser = argparse.ArgumentParser(description="Run demand-forecasting experiments")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument(
        "--models", nargs="+", help="Override models from the YAML file"
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate the untouched test period after model selection",
    )
    parser.add_argument("--no-optuna", action="store_true")
    parser.add_argument(
        "--tune-only",
        action="store_true",
        help="Run/resume Optuna and save best parameters without final model fits",
    )
    parser.add_argument(
        "--n-trials", type=int, help="Override Optuna trial count from the YAML file"
    )
    parser.add_argument(
        "--timeout-seconds", type=int, help="Override the Optuna timeout"
    )
    parser.add_argument(
        "--best-params",
        help="Reuse a saved best_params.json and skip a new Optuna study",
    )
    parser.add_argument(
        "--cv-splits", type=int, help="Override the number of temporal CV folds"
    )
    parser.add_argument(
        "--advi-iterations",
        type=int,
        help="Override Bayesian ADVI iterations for a smoke or full run",
    )
    parser.add_argument(
        "--posterior-draws", type=int, help="Override Bayesian posterior draws"
    )
    parser.add_argument(
        "--predictive-draws",
        type=int,
        help="Override Bayesian/composite predictive scenario count",
    )
    parser.add_argument(
        "--max-epochs", type=int, help="Override neural-model maximum epochs per stage"
    )
    parser.add_argument(
        "--patience", type=int, help="Override neural-model early-stopping patience"
    )
    parser.add_argument("--list-models", action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.tune_only and args.evaluate_test:
        parser.error("--tune-only and --evaluate-test cannot be used together")
    if args.list_models:
        print(pd.DataFrame(model_status()).to_string(index=False))
        return 0

    config_path = Path(args.config).resolve()
    config = ConfigLoader.load(config_path)
    if args.models:
        config["models"] = args.models
    if args.evaluate_test:
        config["evaluate_test"] = True
    if args.no_optuna:
        config["optuna"] = False
    if args.tune_only:
        config["tune_only"] = True
    optuna_overrides = {}
    if args.n_trials is not None:
        optuna_overrides["n_trials"] = args.n_trials
    if args.timeout_seconds is not None:
        optuna_overrides["timeout_seconds"] = args.timeout_seconds
    if optuna_overrides:
        config["optuna_overrides"] = optuna_overrides
    if args.best_params:
        config["best_params_path"] = args.best_params
    if args.cv_splits is not None:
        config.setdefault("cv", {})["n_splits"] = args.cv_splits
    model_overrides = {}
    if args.advi_iterations is not None:
        model_overrides["advi_iterations"] = args.advi_iterations
        model_overrides["regressors.bhm.advi_iterations"] = args.advi_iterations
    if args.posterior_draws is not None:
        model_overrides["posterior_draws"] = args.posterior_draws
        model_overrides["regressors.bhm.posterior_draws"] = args.posterior_draws
    if args.predictive_draws is not None:
        model_overrides["predictive_draws"] = args.predictive_draws
        model_overrides["regressors.bhm.predictive_draws"] = args.predictive_draws
    if args.max_epochs is not None:
        model_overrides.update(
            {
                "fit_params.max_epochs": args.max_epochs,
                "classifier.fit_params.max_epochs": args.max_epochs,
                "regressor.fit_params.max_epochs": args.max_epochs,
                "regressors.fttransformer.fit_params.max_epochs": args.max_epochs,
            }
        )
    if args.patience is not None:
        model_overrides.update(
            {
                "fit_params.patience": args.patience,
                "classifier.fit_params.patience": args.patience,
                "regressor.fit_params.patience": args.patience,
                "regressors.fttransformer.fit_params.patience": args.patience,
            }
        )
    if model_overrides:
        config["model_overrides"] = model_overrides

    from src.training.experiment_runner import ExperimentRunner

    runner = ExperimentRunner(config, project_root=config_path.parent.parent)
    summary, leaderboard_path = runner.run()
    print(summary.to_string(index=False))
    print(f"\nLeaderboard: {leaderboard_path}")
    print(f"Run artifacts: {runner.store.run_root}")
    return 0 if (summary["status"] == "completed").all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
