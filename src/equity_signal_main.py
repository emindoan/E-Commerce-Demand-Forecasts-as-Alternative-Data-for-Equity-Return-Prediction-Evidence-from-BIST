"""CLI for the demand-forecast-to-equity-signal research pipeline."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.equity_signal.pipeline import EquitySignalPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/equity_signal.yaml")
    parser.add_argument(
        "--output-dir",
        help="Override paths.output_dir; must not already exist",
    )
    parser.add_argument(
        "--log-file",
        help="Log path (default: <output-dir>.log next to the result directory)",
    )
    parser.add_argument(
        "--stock-models",
        nargs="+",
        choices=[
            "arx",
            "bayesian_ridge",
            "elastic_net",
            "pls",
            "lightgbm",
            "xgboost",
            "tcn",
            "lstm",
            "tft",
            "gnn",
        ],
        help="Enable and run these separate per-company return models",
    )
    parser.add_argument("--enable-residualization", action="store_true")
    parser.add_argument("--enable-threshold-strategy", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser


def _configure_logging(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    logger = logging.getLogger("equity_signal")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pipeline = EquitySignalPipeline.from_yaml(Path(args.config))
    if args.output_dir:
        pipeline.config["paths"]["output_dir"] = args.output_dir
    if args.enable_residualization:
        pipeline.config.setdefault("residualization", {})["enabled"] = True
        pipeline.config.setdefault("research", {})["return_column"] = (
            "idiosyncratic_return"
        )
    if args.stock_models:
        pipeline.config.setdefault("stock_models", {}).update(
            {"enabled": True, "models": args.stock_models}
        )
    if args.enable_threshold_strategy:
        pipeline.config.setdefault("threshold_strategy", {})["enabled"] = True

    output = Path(pipeline.config["paths"]["output_dir"])
    log_path = (
        Path(args.log_file) if args.log_file else output.parent / f"{output.name}.log"
    )
    logger = _configure_logging(log_path)
    logger.info("Config: %s", Path(args.config).resolve())
    logger.info("Output directory: %s", output)
    logger.info("Run log: %s", log_path)
    try:
        if args.validate_only:
            result = pipeline.validate_inputs()
            logger.info("Input validation passed: %s", result)
        else:
            requested = pipeline.config.get("stock_models", {}).get("models", [])
            logger.info("Requested stock models: %s", requested)
            result = pipeline.run()
            logger.info("Run completed: %s", result)
        print(result)
        return 0
    except Exception:
        logger.exception("Run failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
