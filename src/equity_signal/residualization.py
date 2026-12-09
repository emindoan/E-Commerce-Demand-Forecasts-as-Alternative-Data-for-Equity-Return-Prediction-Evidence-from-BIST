"""Strictly lagged market/sector residualization for weekly stock returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.equity_signal.contracts import (
    DataContractError,
    require_columns,
    require_unique,
)


def _ridge_ols(
    outcome: np.ndarray,
    regressors: np.ndarray,
    ridge: float,
) -> np.ndarray:
    """Fit an intercept plus lightly regularized slopes."""

    design = np.column_stack([np.ones(len(outcome)), regressors])
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 0.0
    return np.linalg.pinv(design.T @ design + penalty) @ design.T @ outcome


def rolling_residualize_returns(
    panel: pd.DataFrame,
    *,
    company_column: str = "company_name",
    date_column: str = "week_start_date",
    stock_return_column: str = "forward_return",
    market_return_column: str = "market_return",
    sector_return_column: str = "sector_return",
    hedge_return_column: str = "bist30_futures_return",
    signal_timestamp_column: str = "signal_generated_at",
    outcome_available_column: str = "exit_date",
    window: int = 104,
    min_history: int = 52,
    method: str = "orthogonalized_sector",
    ridge: float = 1e-8,
) -> pd.DataFrame:
    """Create a point-in-time idiosyncratic return target.

    Each row's betas use only observations whose outcome was available before
    that row's signal timestamp. ``orthogonalized_sector`` first removes the
    sector index's market component, avoiding the market exposure being counted
    once through BIST100 and again through the sector index.
    """

    required = [
        company_column,
        date_column,
        stock_return_column,
        market_return_column,
        sector_return_column,
    ]
    require_columns(panel, required, "systematic-return panel")
    require_unique(panel, [company_column, date_column], "systematic-return panel")
    if method not in {"joint", "orthogonalized_sector"}:
        raise ValueError("method must be 'joint' or 'orthogonalized_sector'")
    if min_history < 3 or window < min_history:
        raise ValueError("Residualization requires window >= min_history >= 3")
    if ridge < 0:
        raise ValueError("ridge must be nonnegative")

    data = panel.copy()
    data[date_column] = pd.to_datetime(data[date_column], errors="raise")
    for column in (stock_return_column, market_return_column, sector_return_column):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if hedge_return_column in data:
        data[hedge_return_column] = pd.to_numeric(
            data[hedge_return_column], errors="coerce"
        )

    enforce_availability = {
        signal_timestamp_column,
        outcome_available_column,
    }.issubset(data.columns)
    if enforce_availability:
        data[signal_timestamp_column] = pd.to_datetime(
            data[signal_timestamp_column], errors="raise", utc=True
        )
        outcome_available = pd.to_datetime(
            data[outcome_available_column], errors="raise"
        )
        if outcome_available.dt.tz is None:
            outcome_available = outcome_available.dt.tz_localize("UTC")
        else:
            outcome_available = outcome_available.dt.tz_convert("UTC")
        data["_outcome_available_utc"] = outcome_available

    output_groups: list[pd.DataFrame] = []
    for _, group in data.groupby(company_column, observed=True, sort=False):
        group = group.sort_values(date_column).copy()
        market_beta = np.full(len(group), np.nan)
        sector_beta = np.full(len(group), np.nan)
        sector_market_beta = np.full(len(group), np.nan)
        sector_specific_return = np.full(len(group), np.nan)
        hedge_beta = np.full(len(group), np.nan)
        observations = np.zeros(len(group), dtype=int)

        for position in range(len(group)):
            if enforce_availability:
                current_signal = group.iloc[position][signal_timestamp_column]
                prior_rows = group.iloc[:position]
                eligible = prior_rows.loc[
                    prior_rows["_outcome_available_utc"] < current_signal
                ]
            else:
                eligible = group.iloc[:position]
            history = eligible.tail(window).dropna(
                subset=[
                    stock_return_column,
                    market_return_column,
                    sector_return_column,
                ]
            )
            observations[position] = len(history)
            if len(history) < min_history:
                continue

            stock = history[stock_return_column].to_numpy(float)
            market = history[market_return_column].to_numpy(float)
            sector = history[sector_return_column].to_numpy(float)
            current_market = float(group.iloc[position][market_return_column])
            current_sector = float(group.iloc[position][sector_return_column])
            if not np.isfinite(current_market) or not np.isfinite(current_sector):
                continue

            if method == "orthogonalized_sector":
                sector_fit = _ridge_ols(sector, market[:, None], ridge)
                sector_residual = sector - (sector_fit[0] + sector_fit[1] * market)
                current_sector_specific = current_sector - (
                    sector_fit[0] + sector_fit[1] * current_market
                )
                stock_fit = _ridge_ols(
                    stock,
                    np.column_stack([market, sector_residual]),
                    ridge,
                )
                sector_market_beta[position] = sector_fit[1]
            else:
                current_sector_specific = current_sector
                stock_fit = _ridge_ols(stock, np.column_stack([market, sector]), ridge)

            market_beta[position] = stock_fit[1]
            sector_beta[position] = stock_fit[2]
            sector_specific_return[position] = current_sector_specific

            if hedge_return_column in group:
                hedge_history = eligible.tail(window).dropna(
                    subset=[stock_return_column, hedge_return_column]
                )
                if len(hedge_history) >= min_history:
                    hedge_fit = _ridge_ols(
                        hedge_history[stock_return_column].to_numpy(float),
                        hedge_history[[hedge_return_column]].to_numpy(float),
                        ridge,
                    )
                    hedge_beta[position] = hedge_fit[1]

        group["beta_market"] = market_beta
        group["beta_sector"] = sector_beta
        group["sector_market_beta"] = sector_market_beta
        group["sector_specific_return"] = sector_specific_return
        group["beta_bist30_futures"] = hedge_beta
        group["beta_observations"] = observations
        group["systematic_return"] = (
            group["beta_market"] * group[market_return_column]
            + group["beta_sector"] * group["sector_specific_return"]
        )
        group["idiosyncratic_return"] = (
            group[stock_return_column] - group["systematic_return"]
        )
        output_groups.append(group)

    if not output_groups:
        raise DataContractError("Residualization received an empty panel")
    output = pd.concat(output_groups, ignore_index=True)
    return output.drop(columns=["_outcome_available_utc"], errors="ignore").sort_values(
        [date_column, company_column], ignore_index=True
    )
