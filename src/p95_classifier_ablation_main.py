"""CLI for the isolated P95 v2 classifier ablation."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.analysis.p95_classifier_ablation import P95ClassifierAblation
from src.utils.config import ConfigLoader


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run P95 classifier ablations")
    parser.add_argument(
        "--config", default="configs/analysis_p95_classifier_ablation.yaml"
    )
    parser.add_argument("--output-root")
    parser.add_argument("--resume-run")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args(argv)
    config_path = Path(args.config).resolve()
    config = ConfigLoader.load(config_path)
    if args.output_root:
        config["output_root"] = args.output_root
    if args.resume_run:
        config["resume_run"] = args.resume_run
    if args.evaluate_test:
        config["evaluate_test"] = True
    output = P95ClassifierAblation(
        config, project_root=config_path.parent.parent
    ).run()
    print(f"Ablation artifacts: {output}")
    print(f"Report: {output / 'classifier_ablation_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
