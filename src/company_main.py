"""Command-line entry point for Stage-2 company-week demand experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.features.company_week_dataset import CompanyWeekDatasetBuilder
from src.utils.config import ConfigLoader


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build leakage-safe company-week data and run demand models"
    )
    parser.add_argument(
        "--config", default="configs/experiment_company_week_baseline.yaml"
    )
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--no-optuna", action="store_true")
    parser.add_argument("--n-trials", type=int)
    parser.add_argument("--timeout-seconds", type=int)
    parser.add_argument("--best-params")
    parser.add_argument("--cv-splits", type=int)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    config_path = Path(args.config).resolve()
    project_root = config_path.parent.parent
    config = ConfigLoader.load(config_path)

    builder = CompanyWeekDatasetBuilder(
        config["company_dataset"], project_root=project_root
    )
    paths = builder.build()
    config["data_config"] = {
        "paths": {key: str(path) for key, path in paths.items()},
        "target": {"regression": builder.target},
        "date_column": builder.date_column,
        "keys": [
            builder.company_column,
            builder.date_column,
            "target_week_start",
        ],
        "feature_include": builder.feature_columns_,
        "categorical": [builder.company_column],
    }
    if args.models:
        config["models"] = args.models
    if args.evaluate_test:
        config["evaluate_test"] = True
    if args.no_optuna:
        config["optuna"] = False
    if args.n_trials is not None:
        config.setdefault("optuna_overrides", {})["n_trials"] = args.n_trials
    if args.timeout_seconds is not None:
        config.setdefault("optuna_overrides", {})[
            "timeout_seconds"
        ] = args.timeout_seconds
    if args.best_params:
        config["best_params_path"] = args.best_params
    if args.cv_splits is not None:
        config.setdefault("cv", {})["n_splits"] = args.cv_splits

    from src.training.experiment_runner import ExperimentRunner

    runner = ExperimentRunner(config, project_root=project_root)
    summary, leaderboard_path = runner.run()
    print(summary.to_string(index=False))
    print("\nPrepared company-week datasets:")
    for split, path in paths.items():
        print(f"  {split}: {path}")
    print(f"\nLeaderboard: {leaderboard_path}")
    print(f"Run artifacts: {runner.store.run_root}")
    return 0 if (summary["status"] == "completed").all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
