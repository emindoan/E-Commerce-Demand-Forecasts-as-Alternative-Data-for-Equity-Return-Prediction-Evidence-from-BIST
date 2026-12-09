"""CLI for target-isolated inference on the appended OOT split."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.inference.frozen_oot_runner import run_frozen_oot_inference


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/oot_frozen_models.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--models", nargs="+")
    parser.add_argument(
        "--max-rows",
        type=int,
        help="Schema/inference smoke test only; omit for the complete OOT split",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = Path(args.config).resolve()
    output = run_frozen_oot_inference(
        config,
        args.output_dir,
        project_root=config.parent.parent,
        selected_models=args.models,
        max_rows=args.max_rows,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
