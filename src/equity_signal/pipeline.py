"""End-to-end orchestration from SKU forecasts to a net long-short backtest."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.equity_signal.aggregation import aggregate_sku_forecasts
from src.equity_signal.contracts import (
    DataContractError,
    read_table,
    require_columns,
    require_unique,
    validate_point_in_time,
)
from src.equity_signal.market import align_forward_returns
from src.equity_signal.portfolio import (
    backtest_long_short,
    backtest_threshold_hedge,
    construct_rank_weights,
    construct_threshold_positions,
)
from src.equity_signal.residualization import rolling_residualize_returns
from src.equity_signal.signals import construct_demand_signals
from src.equity_signal.statistics import (
    factor_alpha_regression,
    fama_macbeth_regression,
    quantile_return_sorts,
    summarize_information_coefficients,
    weekly_information_coefficients,
)
from src.equity_signal.stock_models import (
    evaluate_stock_model_predictions,
    walk_forward_stock_models,
)

LOGGER = logging.getLogger("equity_signal.pipeline")


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class EquitySignalPipeline:
    def __init__(self, config: dict[str, Any], project_root: str | Path = "."):
        self.config = config
        self.root = Path(project_root).resolve()

    @classmethod
    def from_yaml(cls, path: str | Path) -> EquitySignalPipeline:
        config_path = Path(path).resolve()
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        pipeline = cls(config, project_root=config_path.parent.parent)
        pipeline.config["_config_path"] = str(config_path)
        return pipeline

    def validate_inputs(self) -> dict[str, Any]:
        paths = self.config["paths"]
        residual_enabled = bool(
            self.config.get("residualization", {}).get("enabled", False)
        )
        stock_models_enabled = bool(
            self.config.get("stock_models", {}).get("enabled", False)
        )
        threshold_enabled = bool(
            self.config.get("threshold_strategy", {}).get("enabled", False)
        )
        if (residual_enabled or threshold_enabled) and not paths.get(
            "systematic_returns"
        ):
            raise DataContractError(
                "Residualization/threshold strategy requires "
                "paths.systematic_returns; Yahoo equity bars alone are insufficient"
            )
        if stock_models_enabled and not residual_enabled:
            target = self.config.get("stock_models", {}).get(
                "target_column", "idiosyncratic_return"
            )
            if target == "idiosyncratic_return":
                raise DataContractError(
                    "idiosyncratic-return stock models require residualization.enabled"
                )
        resolved = {
            name: _resolve(self.root, value)
            for name, value in paths.items()
            if value and name != "output_dir"
        }
        missing = [str(path) for path in resolved.values() if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Pipeline inputs do not exist: {missing}")
        forecasts = read_table(resolved["sku_forecasts"])
        forecast_config = self.config["forecast"]
        require_columns(
            forecasts,
            [
                forecast_config["prediction_column"],
                forecast_config["baseline_prediction_column"],
                "sku",
                "company_name",
                "week_start_date",
                "total_quantity",
                "total_revenue",
            ],
            "SKU forecast input",
        )
        require_unique(forecasts, ["sku", "week_start_date"], "SKU forecast input")
        forecast_weeks = forecasts["week_start_date"].nunique()
        if stock_models_enabled and not paths.get("signal_history_company"):
            stock_config = self.config.get("stock_models", {})
            minimum = int(stock_config.get("min_train_observations", 52)) + int(
                stock_config.get("lookback", 4)
            )
            if forecast_weeks < minimum:
                raise DataContractError(
                    f"Stock models require at least {minimum} company-signal weeks; "
                    f"only {forecast_weeks} are present and signal_history_company is null"
                )
        master = read_table(resolved["security_master"])
        prices = read_table(resolved["market_prices"])
        require_columns(
            master,
            [
                "company_name",
                "ticker",
                "sector",
                "exchange_timezone",
                "market_open_time",
                "effective_from",
                "effective_to",
            ],
            "security master",
        )
        if master[["company_name", "ticker", "sector"]].isna().any().any() or (
            master[["company_name", "ticker", "sector"]]
            .astype(str)
            .apply(lambda column: column.str.strip().eq(""))
            .any()
            .any()
        ):
            raise DataContractError(
                "Security master contains blank company, ticker, or sector values"
            )
        returns_config = self.config.get("returns", {})
        require_columns(
            prices,
            [
                "ticker",
                returns_config.get("price_date_column", "trade_date"),
                returns_config.get("open_column", "open_adjusted"),
                returns_config.get("close_column", "close_adjusted"),
            ],
            "market prices",
        )
        systematic_path = resolved.get("systematic_returns")
        if systematic_path is not None:
            systematic = read_table(systematic_path)
            residual = self.config.get("residualization", {})
            require_columns(
                systematic,
                [
                    "company_name",
                    "week_start_date",
                    residual.get("market_return_column", "market_return"),
                    residual.get("sector_return_column", "sector_return"),
                ],
                "systematic returns",
            )
            if threshold_enabled:
                threshold = self.config.get("threshold_strategy", {}).get(
                    "positions", {}
                )
                require_columns(
                    systematic,
                    [
                        threshold.get("futures_return_column", "bist30_futures_return"),
                        threshold.get("risk_free_column", "risk_free_return"),
                    ],
                    "systematic returns for threshold strategy",
                )
            require_unique(
                systematic,
                ["company_name", "week_start_date"],
                "systematic returns",
            )
        return {
            "forecast_rows": len(forecasts),
            "forecast_companies": forecasts["company_name"].nunique(),
            "forecast_weeks": forecasts["week_start_date"].nunique(),
            "security_master_rows": len(master),
            "price_rows": len(prices),
        }

    def run(self) -> Path:
        self.validate_inputs()
        paths = self.config["paths"]
        output = _resolve(self.root, paths["output_dir"])
        output.mkdir(parents=True, exist_ok=False)
        LOGGER.info("Started equity-signal pipeline")
        forecast_path = _resolve(self.root, paths["sku_forecasts"])
        master_path = _resolve(self.root, paths["security_master"])
        prices_path = _resolve(self.root, paths["market_prices"])
        forecasts = read_table(forecast_path)
        forecast_config = self.config["forecast"]
        company = aggregate_sku_forecasts(
            forecasts,
            prediction_column=forecast_config["prediction_column"],
            baseline_prediction_column=forecast_config["baseline_prediction_column"],
            **self.config.get("aggregation", {}),
        )
        company.to_parquet(output / "01_company_forecasts.parquet", index=False)
        LOGGER.info("Aggregated %d company-forecast rows", len(company))

        signal_input = company.assign(_evaluation_row=True)
        history_path = paths.get("signal_history_company")
        if history_path:
            history = read_table(_resolve(self.root, history_path))
            if (
                pd.to_datetime(history["week_start_date"]).max()
                >= pd.to_datetime(company["week_start_date"]).min()
            ):
                raise DataContractError(
                    "Signal-normalization history must end before the evaluation split"
                )
            history = history.assign(_evaluation_row=False)
            signal_input = pd.concat([history, signal_input], ignore_index=True)
        all_signals = construct_demand_signals(
            signal_input, **self.config.get("signals", {})
        )
        signals = all_signals.loc[all_signals["_evaluation_row"]].drop(
            columns="_evaluation_row"
        )
        signals.to_parquet(output / "02_demand_signals.parquet", index=False)
        LOGGER.info("Constructed %d evaluation signal rows", len(signals))
        master = read_table(master_path)
        prices = read_table(prices_path)
        aligned_all = align_forward_returns(
            all_signals,
            prices,
            master,
            **self.config.get("returns", {}),
        )
        if aligned_all.empty:
            raise ValueError("No signal rows have a complete executable return window")

        controls = self._load_controls(aligned_all)
        if controls is not None:
            aligned_all = controls
        aligned_all = self._residualize(aligned_all)
        aligned = aligned_all.loc[aligned_all["_evaluation_row"]].drop(
            columns="_evaluation_row"
        )
        aligned.to_parquet(output / "03_aligned_signal_returns.parquet", index=False)
        LOGGER.info("Aligned %d executable stock-return rows", len(aligned))

        research = self.config.get("research", {})
        signal_column = research.get("signal_column", "forecast_surprise_raw_rank")
        return_column = research.get("return_column", "forward_return")
        require_columns(aligned, [signal_column, return_column], "aligned panel")
        ic = weekly_information_coefficients(
            aligned,
            signal_column,
            return_column=return_column,
            min_companies=int(research.get("min_companies_for_ic", 3)),
        )
        ic.to_csv(output / "04_weekly_information_coefficients.csv", index=False)
        summarize_information_coefficients(
            ic, hac_lags=int(research.get("hac_lags", 4))
        ).to_csv(output / "05_ic_summary.csv", index=False)

        quantile_returns, spread = quantile_return_sorts(
            aligned,
            signal_column,
            return_column=return_column,
            requested_quantiles=int(research.get("quantiles", 5)),
        )
        quantile_returns.to_csv(output / "06_quantile_returns.csv", index=False)
        spread.to_csv(output / "07_quantile_spread.csv", index=False)

        controls_columns = list(research.get("control_columns", []))
        sector_column = research.get("fama_macbeth_sector_column")
        coefficients, fm_summary = fama_macbeth_regression(
            aligned,
            signal_column,
            controls_columns,
            return_column=return_column,
            sector_column=sector_column,
            hac_lags=int(research.get("hac_lags", 4)),
        )
        coefficients.to_csv(
            output / "08_fama_macbeth_weekly_coefficients.csv", index=False
        )
        fm_summary.to_csv(output / "09_fama_macbeth_summary.csv", index=False)

        portfolio_config = self.config.get("portfolio", {})
        weights = construct_rank_weights(
            aligned,
            signal_column,
            sector_neutral=bool(portfolio_config.get("sector_neutral", False)),
            position_cap=float(portfolio_config.get("position_cap", 0.5)),
        )
        if weights.empty:
            raise ValueError("Portfolio construction produced no investable dates")
        weights.to_parquet(output / "10_portfolio_weights.parquet", index=False)
        portfolio_returns, portfolio_metrics = backtest_long_short(
            weights,
            return_column=return_column,
            transaction_cost_bps=float(
                portfolio_config.get("transaction_cost_bps", 15.0)
            ),
            annual_borrow_bps=float(portfolio_config.get("annual_borrow_bps", 300.0)),
            holding_sessions=int(
                self.config.get("returns", {}).get("holding_sessions", 5)
            ),
        )
        portfolio_returns.to_csv(output / "11_portfolio_returns.csv", index=False)
        portfolio_metrics.to_csv(output / "12_portfolio_metrics.csv", index=False)
        self._factor_test(portfolio_returns, output)
        stock_model_summary = self._run_stock_models(aligned_all, output)
        threshold_summary = self._run_threshold_strategy(aligned, output)
        signal_ablation_summary = self._run_signal_ablation(
            aligned, return_column, output
        )
        LOGGER.info("Stock-model summary: %s", stock_model_summary)
        LOGGER.info("Threshold-strategy summary: %s", threshold_summary)

        manifest = {
            "config": self.config.get("_config_path"),
            "inputs": {
                "sku_forecasts": {
                    "path": str(forecast_path),
                    "sha256": _sha256(forecast_path),
                },
                "security_master": {
                    "path": str(master_path),
                    "sha256": _sha256(master_path),
                },
                "market_prices": {
                    "path": str(prices_path),
                    "sha256": _sha256(prices_path),
                },
            },
            "signal_column": signal_column,
            "return_column": return_column,
            "forecast_rows": len(forecasts),
            "company_signal_rows": len(signals),
            "aligned_rows": len(aligned),
            "companies": int(aligned["company_name"].nunique()),
            "weeks": int(aligned["week_start_date"].nunique()),
            "oot_forecast_target_used_as_model_feature": False,
            "stock_models": stock_model_summary,
            "threshold_strategy": threshold_summary,
            "signal_ablation": signal_ablation_summary,
            "warning": "Additional 2026 model comparisons are post-hoc unless separately pre-registered.",
        }
        systematic_path = paths.get("systematic_returns")
        if systematic_path:
            resolved_systematic = _resolve(self.root, systematic_path)
            manifest["inputs"]["systematic_returns"] = {
                "path": str(resolved_systematic),
                "sha256": _sha256(resolved_systematic),
            }
        (output / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        LOGGER.info("Saved run manifest and research artifacts to %s", output)
        return output

    def _load_controls(self, aligned: pd.DataFrame) -> pd.DataFrame | None:
        path = self.config["paths"].get("controls")
        if not path:
            return None
        controls = read_table(_resolve(self.root, path))
        required = ["company_name", "week_start_date", "available_at"]
        require_columns(controls, required, "controls")
        require_unique(controls, ["company_name", "week_start_date"], "controls")
        controls["week_start_date"] = pd.to_datetime(
            controls["week_start_date"], errors="raise"
        )
        merged = aligned.merge(
            controls,
            on=["company_name", "week_start_date"],
            how="left",
            validate="one_to_one",
        )
        validate_point_in_time(
            merged, "available_at", "signal_generated_at", "controls"
        )
        return merged

    def _residualize(self, aligned: pd.DataFrame) -> pd.DataFrame:
        config = self.config.get("residualization", {})
        if not bool(config.get("enabled", False)):
            return aligned
        path = self.config["paths"].get("systematic_returns")
        if not path:
            raise DataContractError(
                "residualization.enabled requires paths.systematic_returns"
            )
        systematic = read_table(_resolve(self.root, path))
        require_unique(
            systematic,
            ["company_name", "week_start_date"],
            "systematic returns",
        )
        systematic["week_start_date"] = pd.to_datetime(
            systematic["week_start_date"], errors="raise"
        )
        overlap = sorted(
            set(systematic.columns)
            .intersection(aligned.columns)
            .difference({"company_name", "week_start_date"})
        )
        if overlap:
            raise DataContractError(
                f"Systematic-return columns already exist in aligned panel: {overlap}"
            )
        merged = aligned.merge(
            systematic,
            on=["company_name", "week_start_date"],
            how="left",
            validate="one_to_one",
        )
        required = [
            config.get("market_return_column", "market_return"),
            config.get("sector_return_column", "sector_return"),
        ]
        if merged[required].isna().any().any():
            missing = int(merged[required].isna().any(axis=1).sum())
            raise DataContractError(
                f"Systematic returns are missing for {missing} aligned rows"
            )
        arguments = {key: value for key, value in config.items() if key != "enabled"}
        return rolling_residualize_returns(merged, **arguments)

    def _run_stock_models(
        self, aligned_all: pd.DataFrame, output: Path
    ) -> dict[str, Any]:
        config = self.config.get("stock_models", {})
        if not bool(config.get("enabled", False)):
            return {"enabled": False}
        target = config.get("target_column", "idiosyncratic_return")
        require_columns(aligned_all, [target], "stock-model panel")
        arguments = {
            key: value for key, value in config.items() if key not in {"enabled"}
        }
        predictions, statuses = walk_forward_stock_models(aligned_all, **arguments)
        predictions.to_parquet(
            output / "14_stock_model_predictions.parquet", index=False
        )
        evaluate_stock_model_predictions(predictions).to_csv(
            output / "15_stock_model_metrics.csv", index=False
        )
        statuses.to_csv(output / "16_stock_model_status.csv", index=False)
        return {
            "enabled": True,
            "prediction_rows": len(predictions),
            "models_requested": list(config.get("models", [])),
            "unavailable_company_models": int(statuses["status"].ne("ok").sum())
            if not statuses.empty
            else 0,
        }

    def _run_threshold_strategy(
        self, aligned: pd.DataFrame, output: Path
    ) -> dict[str, Any]:
        config = self.config.get("threshold_strategy", {})
        if not bool(config.get("enabled", False)):
            return {"enabled": False}
        positions_config = dict(config.get("positions", {}))
        backtest_config = dict(config.get("backtest", {}))
        positions = construct_threshold_positions(aligned, **positions_config)
        returns, metrics = backtest_threshold_hedge(
            positions,
            holding_sessions=int(
                backtest_config.pop(
                    "holding_sessions",
                    self.config.get("returns", {}).get("holding_sessions", 5),
                )
            ),
            **backtest_config,
        )
        positions.to_parquet(output / "17_threshold_positions.parquet", index=False)
        returns.to_csv(output / "18_threshold_hedged_returns.csv", index=False)
        metrics.to_csv(output / "19_threshold_hedged_metrics.csv", index=False)
        return {
            "enabled": True,
            "weeks": len(returns),
            "trade_weeks": int(returns["active_names"].gt(0).sum()),
        }

    def _run_signal_ablation(
        self,
        aligned: pd.DataFrame,
        return_column: str,
        output: Path,
    ) -> dict[str, Any]:
        research = self.config.get("research", {})
        columns = list(
            research.get(
                "ablation_signal_columns",
                [
                    "forecast_surprise_raw_rank",
                    "forecast_surprise_z_rank",
                    "predicted_demand_growth_rank",
                    "forecast_revision_rank",
                ],
            )
        )
        rows: list[dict[str, Any]] = []
        for column in columns:
            if column not in aligned:
                rows.append({"signal": column, "status": "missing_column"})
                continue
            ic = weekly_information_coefficients(
                aligned,
                column,
                return_column=return_column,
                min_companies=int(research.get("min_companies_for_ic", 3)),
            )
            if ic.empty:
                rows.append(
                    {
                        "signal": column,
                        "status": "insufficient_nonmissing_cross_sections",
                        "nonmissing_rows": int(aligned[column].notna().sum()),
                    }
                )
                continue
            summary = summarize_information_coefficients(
                ic, hac_lags=int(research.get("hac_lags", 4))
            )
            for metric in summary.to_dict("records"):
                rows.append(
                    {
                        "signal": column,
                        "status": "ok",
                        "nonmissing_rows": int(aligned[column].notna().sum()),
                        **metric,
                    }
                )
        table = pd.DataFrame(rows)
        table.to_csv(output / "20_signal_ablation_ic_summary.csv", index=False)
        return {
            "signals_requested": columns,
            "signals_evaluated": int(table["status"].eq("ok").groupby(table["signal"]).any().sum()),
            "artifact": "20_signal_ablation_ic_summary.csv",
        }

    def _factor_test(self, portfolio_returns: pd.DataFrame, output: Path) -> None:
        path = self.config["paths"].get("factor_returns")
        factors = list(self.config.get("research", {}).get("factor_columns", []))
        if not path or not factors:
            return
        factor_data = read_table(_resolve(self.root, path))
        factor_data["entry_date"] = pd.to_datetime(
            factor_data["entry_date"], errors="raise"
        )
        factor_alpha_regression(
            portfolio_returns,
            factor_data,
            factors,
            hac_lags=int(self.config.get("research", {}).get("hac_lags", 4)),
        ).to_csv(output / "13_factor_alpha.csv", index=False)
