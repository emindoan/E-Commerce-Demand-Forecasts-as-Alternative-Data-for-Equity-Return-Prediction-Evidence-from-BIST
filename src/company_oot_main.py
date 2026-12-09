"""CLI for extending the company-week panel and frozen Stage-2 inference."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.inference.company_oot_runner import run_company_oot_inference


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/oot_company_models.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args(argv)
    config = Path(args.config).resolve()
    output = run_company_oot_inference(
        config,
        args.output_dir,
        project_root=config.parent.parent,
        selected_models=args.models,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
