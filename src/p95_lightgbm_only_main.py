"""CLI for the isolated LightGBM-only dynamic-P95 pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.analysis.p95_lightgbm_only_pipeline import P95LightGBMOnlyPipeline
from src.utils.config import ConfigLoader


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and compare a LightGBM-only dynamic-P95 challenger"
    )
    parser.add_argument(
        "--config", default="configs/experiment_p95_lightgbm_only.yaml"
    )
    parser.add_argument("--output-root")
    parser.add_argument("--artifact-root", help="Skip training and compare this run")
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--skip-adaptive", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    config_path = Path(args.config).resolve()
    config = ConfigLoader.load(config_path)
    if args.output_root:
        config["output_root"] = args.output_root
    if args.evaluate_test:
        config["evaluate_test"] = True
    pipeline = P95LightGBMOnlyPipeline(
        config, project_root=config_path.parent.parent
    )
    if args.validate_only:
        resolved = pipeline.validate()
        summary = {
            "occurrence_classifier": resolved["occurrence_classifier"]["model"],
            "spike_classifier": resolved["spike_classifier"]["model"],
            "normal_regressors": list(resolved["normal_regressors"]),
            "spike_regressors": list(resolved["spike_regressors"]),
            "spike_quantile": resolved["spike_quantile"],
            "spike_group_levels": resolved["spike_group_levels"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    output = pipeline.run(
        artifact_root=args.artifact_root,
        run_adaptive=not args.skip_adaptive,
    )
    print(f"Pipeline artifacts: {output}")
    print(f"Report: {output / 'pipeline_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
