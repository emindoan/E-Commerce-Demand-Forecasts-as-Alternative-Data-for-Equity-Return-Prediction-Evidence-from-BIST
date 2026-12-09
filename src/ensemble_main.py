"""Command-line entry point for artifact-based model ensembles."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.training.artifact_ensemble_runner import ArtifactEnsembleRunner
from src.utils.config import ConfigLoader


def main(argv=None):
    parser = argparse.ArgumentParser(description="Blend completed model artifacts")
    parser.add_argument("--config", default="configs/ensemble_artifacts.yaml")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Load final models and evaluate the untouched test period",
    )
    args = parser.parse_args(argv)
    config_path = Path(args.config).resolve()
    runner = ArtifactEnsembleRunner(
        ConfigLoader.load(config_path), project_root=config_path.parent.parent
    )
    validation, test, output_dir = runner.run(evaluate_test=args.evaluate_test)
    print("Validation metrics:")
    for name, value in validation.items():
        print(f"  {name}: {value}")
    if test is not None:
        print("Test metrics:")
        for name, value in test.items():
            print(f"  {name}: {value}")
    print(f"Artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
