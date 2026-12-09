"""CLI for the isolated Stage-1 × Adaptive Stage-2 comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.analysis.stage1_stage2_adaptive_comparison import (
    Stage1Stage2AdaptiveComparison,
)
from src.utils.config import ConfigLoader


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare frozen Stage-1 models under identical Adaptive Stage-2"
    )
    parser.add_argument(
        "--config",
        default="configs/analysis_stage1_stage2_adaptive_comparison.yaml",
    )
    parser.add_argument("--output-root")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate the frozen comparison once on the final test period",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    config_path = Path(args.config).resolve()
    config = ConfigLoader.load(config_path)
    if args.output_root:
        config["output_root"] = args.output_root
    if args.evaluate_test:
        config["evaluate_test"] = True
    comparison = Stage1Stage2AdaptiveComparison(
        config, project_root=config_path.parent.parent
    )
    output = comparison.run()
    print(f"Comparison artifacts: {output}")
    print(f"Report: {output / 'comparison_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
