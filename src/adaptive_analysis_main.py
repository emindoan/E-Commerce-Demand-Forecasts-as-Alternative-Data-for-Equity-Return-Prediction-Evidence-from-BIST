"""CLI for thesis-specific adaptive-model sensitivity and ablation analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.analysis.company_week_adaptive_analysis import CompanyWeekAdaptiveAnalysis
from src.utils.config import ConfigLoader


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run company-week adaptive sensitivity and ablation analyses"
    )
    parser.add_argument(
        "--config",
        default="configs/analysis_company_week_adaptive.yaml",
    )
    parser.add_argument(
        "--ratios",
        nargs="+",
        type=float,
        help="Override spike-ratio sensitivity candidates",
    )
    parser.add_argument("--output-root")
    parser.add_argument("--rebuild-dataset", action="store_true")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Explicitly include the test period after analysis choices are frozen",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    config_path = Path(args.config).resolve()
    config = ConfigLoader.load(config_path)
    if args.ratios:
        config.setdefault("sensitivity", {})["spike_ratios"] = args.ratios
    if args.output_root:
        config["output_root"] = args.output_root
    if args.rebuild_dataset:
        config["rebuild_dataset"] = True
    if args.evaluate_test:
        config["evaluate_test"] = True

    analysis = CompanyWeekAdaptiveAnalysis(
        config, project_root=config_path.parent.parent
    )
    output_dir = analysis.run()
    print(f"Analysis artifacts: {output_dir}")
    print(f"Report: {output_dir / 'analysis_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
