"""Transparent portfolio construction and friction accounting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.equity_signal.contracts import (
    DataContractError,
    require_columns,
    require_unique,
)


def construct_rank_weights(
    panel: pd.DataFrame,
    signal_column: str,
    *,
    date_column: str = "week_start_date",
    ticker_column: str = "ticker",
    sector_column: str = "sector",
    sector_neutral: bool = False,
    position_cap: float = 0.25,
) -> pd.DataFrame:
    required = [date_column, ticker_column, signal_column]
    if sector_neutral:
        required.append(sector_column)
    require_columns(panel, required, "portfolio panel")
    if not 0 < position_cap <= 0.5:
        raise ValueError("position_cap must be in (0, 0.5]")
    rows = []
    for date, group in panel.groupby(date_column, observed=True, sort=True):
        sample = group.dropna(subset=[signal_column]).copy()
        if len(sample) < 3 or sample[signal_column].nunique() < 2:
            continue
        score = sample[signal_column].rank(method="average", pct=True) - 0.5
        if sector_neutral:
            counts = sample.groupby(sector_column, observed=True)[
                ticker_column
            ].transform("count")
            if (counts < 2).any():
                raise DataContractError(
                    "Strict sector neutrality is unidentified with singleton sectors"
                )
            score = score - score.groupby(
                sample[sector_column], observed=True
            ).transform("mean")
        positive = score.clip(lower=0)
        negative = -score.clip(upper=0)
        if positive.sum() <= 0 or negative.sum() <= 0:
            continue
        weights = 0.5 * positive / positive.sum() - 0.5 * negative / negative.sum()
        weights = weights.clip(-position_cap, position_cap)
        # Recenter after caps and restore equal long/short gross exposure.
        weights -= weights.mean()
        long = weights.clip(lower=0)
        short = -weights.clip(upper=0)
        if long.sum() <= 0 or short.sum() <= 0:
            continue
        weights = 0.5 * long / long.sum() - 0.5 * short / short.sum()
        sample["weight"] = weights.to_numpy()
        sample["gross_exposure"] = np.abs(sample["weight"]).sum()
        sample["net_exposure"] = sample["weight"].sum()
        rows.append(sample)
    if not rows:
        return pd.DataFrame()
    output = pd.concat(rows, ignore_index=True)
    require_unique(output, [date_column, ticker_column], "portfolio weights")
    return output


def backtest_long_short(
    weighted_panel: pd.DataFrame,
    *,
    date_column: str = "week_start_date",
    ticker_column: str = "ticker",
    return_column: str = "forward_return",
    transaction_cost_bps: float = 15.0,
    annual_borrow_bps: float = 300.0,
    holding_sessions: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_columns(
        weighted_panel,
        [
            date_column,
            ticker_column,
            "weight",
            return_column,
            "entry_date",
            "exit_date",
        ],
        "weighted return panel",
    )
    previous: dict[str, float] = {}
    rows = []
    for date, group in weighted_panel.groupby(date_column, observed=True, sort=True):
        current = dict(
            zip(
                group[ticker_column].astype(str),
                group["weight"].astype(float),
                strict=True,
            )
        )
        tickers = set(previous) | set(current)
        turnover = 0.5 * sum(
            abs(current.get(ticker, 0.0) - previous.get(ticker, 0.0))
            for ticker in tickers
        )
        gross_return = float((group["weight"] * group[return_column]).sum())
        transaction_cost = turnover * transaction_cost_bps / 10_000.0
        short_gross = float(-group["weight"].clip(upper=0).sum())
        borrow_cost = (
            short_gross * annual_borrow_bps / 10_000.0 * holding_sessions / 252.0
        )
        rows.append(
            {
                date_column: date,
                "entry_date": group["entry_date"].min(),
                "exit_date": group["exit_date"].max(),
                "gross_return": gross_return,
                "turnover": turnover,
                "transaction_cost": transaction_cost,
                "borrow_cost": borrow_cost,
                "net_return": gross_return - transaction_cost - borrow_cost,
                "names": len(group),
            }
        )
        previous = current
    returns = pd.DataFrame(rows)
    if returns.empty:
        return returns, pd.DataFrame()
    wealth = (1.0 + returns["net_return"]).cumprod()
    # Initial capital is an economically meaningful peak. Without the lower
    # bound of one, a loss in the first evaluated week is incorrectly reported
    # as zero drawdown.
    drawdown = wealth / wealth.cummax().clip(lower=1.0) - 1.0
    periods_per_year = 252.0 / holding_sessions
    volatility = returns["net_return"].std(ddof=1)
    metrics = pd.DataFrame(
        [
            {
                "periods": len(returns),
                "annualized_return_arithmetic": returns["net_return"].mean()
                * periods_per_year,
                "annualized_volatility": volatility * np.sqrt(periods_per_year),
                "sharpe": returns["net_return"].mean()
                / volatility
                * np.sqrt(periods_per_year)
                if volatility > 0
                else np.nan,
                "maximum_drawdown": float(drawdown.min()),
                "hit_rate": float((returns["net_return"] > 0).mean()),
                "average_turnover": float(returns["turnover"].mean()),
                "total_transaction_cost": float(returns["transaction_cost"].sum()),
                "total_borrow_cost": float(returns["borrow_cost"].sum()),
            }
        ]
    )
    returns["wealth"] = wealth
    returns["drawdown"] = drawdown
    return returns, metrics


def construct_binary_long_cash_positions(
    panel: pd.DataFrame,
    signal_column: str,
    *,
    threshold: float = 0.0,
    date_column: str = "week_start_date",
    ticker_column: str = "ticker",
) -> pd.DataFrame:
    """Map a strictly positive signal into fixed-slot long or cash positions.

    Every security receives one equal capital slot each week. An active slot is
    invested in the stock and an inactive slot remains in cash, so the number of
    selected names cannot mechanically increase the strategy's leverage.
    """

    require_columns(
        panel,
        [date_column, ticker_column, signal_column],
        "binary long/cash panel",
    )
    require_unique(panel, [date_column, ticker_column], "binary long/cash panel")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")

    data = panel.copy().sort_values([date_column, ticker_column], ignore_index=True)
    signal = pd.to_numeric(data[signal_column], errors="coerce")
    if not np.isfinite(signal).all():
        raise DataContractError(
            f"{signal_column} must be finite for every binary-strategy row"
        )
    universe_names = data.groupby(date_column, observed=True)[ticker_column].transform(
        "size"
    )
    data["long_signal"] = signal.gt(threshold)
    data["universe_names"] = universe_names.astype(int)
    data["stock_weight"] = np.where(
        data["long_signal"], 1.0 / universe_names, 0.0
    )
    invested = data.groupby(date_column, observed=True)["stock_weight"].transform(
        "sum"
    )
    data["cash_weight"] = (1.0 - invested).clip(lower=0.0, upper=1.0)
    return data


def backtest_binary_long_cash(
    positions: pd.DataFrame,
    *,
    date_column: str = "week_start_date",
    ticker_column: str = "ticker",
    stock_return_column: str = "forward_return",
    market_return_column: str = "market_return",
    risk_free_column: str = "risk_free_return",
    transaction_cost_bps: float = 15.0,
    holding_sessions: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest fixed-slot binary stock positions with cash opportunity cost."""

    required = [
        date_column,
        ticker_column,
        "long_signal",
        "stock_weight",
        "cash_weight",
        stock_return_column,
        market_return_column,
        risk_free_column,
        "entry_date",
        "exit_date",
    ]
    require_columns(positions, required, "binary long/cash positions")
    require_unique(positions, [date_column, ticker_column], "binary long/cash positions")
    if transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps must be nonnegative")
    if holding_sessions <= 0:
        raise ValueError("holding_sessions must be positive")

    data = positions.copy().sort_values([date_column, ticker_column], ignore_index=True)
    numeric_columns = [
        "stock_weight",
        "cash_weight",
        stock_return_column,
        market_return_column,
        risk_free_column,
    ]
    numeric = data[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(float)).all():
        raise DataContractError("Binary long/cash return inputs must all be finite")
    data[numeric_columns] = numeric

    for column in ("cash_weight", market_return_column, risk_free_column):
        counts = data.groupby(date_column, observed=True)[column].nunique(dropna=False)
        if (counts > 1).any():
            bad_dates = counts[counts > 1].index.astype(str).tolist()[:5]
            raise DataContractError(
                f"{column} must have one value per date; conflicts on {bad_dates}"
            )

    previous_stock: dict[str, float] = {}
    previous_cash = 1.0
    rows = []
    for date, group in data.groupby(date_column, observed=True, sort=True):
        current_stock = dict(
            zip(
                group[ticker_column].astype(str),
                group["stock_weight"].astype(float),
                strict=True,
            )
        )
        current_cash = float(group["cash_weight"].iloc[0])
        tickers = set(previous_stock) | set(current_stock)
        turnover = 0.5 * (
            sum(
                abs(current_stock.get(ticker, 0.0) - previous_stock.get(ticker, 0.0))
                for ticker in tickers
            )
            + abs(current_cash - previous_cash)
        )
        stock_return = float(
            (group["stock_weight"] * group[stock_return_column]).sum()
        )
        risk_free_return = float(group[risk_free_column].iloc[0])
        market_return = float(group[market_return_column].iloc[0])
        cash_return = current_cash * risk_free_return
        transaction_cost = turnover * transaction_cost_bps / 10_000.0
        gross_return = stock_return + cash_return
        net_return = gross_return - transaction_cost
        rows.append(
            {
                date_column: date,
                "entry_date": group["entry_date"].min(),
                "exit_date": group["exit_date"].max(),
                "universe_names": len(group),
                "active_names": int(group["long_signal"].sum()),
                "stock_weight": float(group["stock_weight"].sum()),
                "cash_weight": current_cash,
                "stock_return_contribution": stock_return,
                "cash_return_contribution": cash_return,
                "gross_return": gross_return,
                "turnover": turnover,
                "transaction_cost": transaction_cost,
                "net_return": net_return,
                "cash_benchmark_return": risk_free_return,
                "market_return": market_return,
                "excess_over_cash": net_return - risk_free_return,
                "market_excess_return": market_return - risk_free_return,
            }
        )
        previous_stock = current_stock
        previous_cash = current_cash

    returns = pd.DataFrame(rows)
    if returns.empty:
        return returns, pd.DataFrame()

    returns["wealth"] = (1.0 + returns["net_return"]).cumprod()
    returns["cash_wealth"] = (1.0 + returns["cash_benchmark_return"]).cumprod()
    returns["drawdown"] = (
        returns["wealth"] / returns["wealth"].cummax().clip(lower=1.0) - 1.0
    )

    periods_per_year = 252.0 / holding_sessions
    excess_volatility = returns["excess_over_cash"].std(ddof=1)
    stock_excess = data[stock_return_column] - data[risk_free_column]
    active = data["long_signal"].astype(bool)
    active_excess = stock_excess.loc[active]
    inactive_excess = stock_excess.loc[~active]
    metrics = pd.DataFrame(
        [
            {
                "periods": len(returns),
                "company_observations": len(data),
                "active_company_observations": int(active.sum()),
                "active_company_rate": float(active.mean()),
                "trade_week_rate": float(returns["active_names"].gt(0).mean()),
                "average_active_names": float(returns["active_names"].mean()),
                "annualized_return_arithmetic": float(
                    returns["net_return"].mean() * periods_per_year
                ),
                "annualized_cash_return_arithmetic": float(
                    returns["cash_benchmark_return"].mean() * periods_per_year
                ),
                "annualized_excess_over_cash": float(
                    returns["excess_over_cash"].mean() * periods_per_year
                ),
                "annualized_excess_volatility": float(
                    excess_volatility * np.sqrt(periods_per_year)
                ),
                "information_ratio_vs_cash": float(
                    returns["excess_over_cash"].mean()
                    / excess_volatility
                    * np.sqrt(periods_per_year)
                )
                if excess_volatility > 0
                else np.nan,
                "maximum_drawdown": float(returns["drawdown"].min()),
                "positive_return_week_rate": float(returns["net_return"].gt(0).mean()),
                "cash_outperformance_rate": float(
                    returns["excess_over_cash"].gt(0).mean()
                ),
                "active_signal_positive_return_rate": float(
                    data.loc[active, stock_return_column].gt(0).mean()
                )
                if active.any()
                else np.nan,
                "active_signal_cash_outperformance_rate": float(active_excess.gt(0).mean())
                if active.any()
                else np.nan,
                "conditional_excess_return_spread": float(
                    active_excess.mean() - inactive_excess.mean()
                )
                if active.any() and (~active).any()
                else np.nan,
                "average_turnover": float(returns["turnover"].mean()),
                "total_transaction_cost": float(returns["transaction_cost"].sum()),
            }
        ]
    )
    return returns, metrics


def construct_threshold_positions(
    panel: pd.DataFrame,
    *,
    signal_column: str = "forecast_surprise_z",
    threshold: float = 1.5,
    entry_mode: str = "above",
    date_column: str = "week_start_date",
    company_column: str = "company_name",
    ticker_column: str = "ticker",
    hedge_beta_column: str = "beta_bist30_futures",
    futures_return_column: str = "bist30_futures_return",
    risk_free_column: str = "risk_free_return",
) -> pd.DataFrame:
    """Create equal-weight long positions and a beta-notional futures hedge.

    ``above`` holds a name for every week its signal is at or above the hurdle.
    ``crossing`` trades only the first week in which it moves through the hurdle.
    The output retains inactive rows so cash-only weeks remain in the backtest.
    """

    required = [
        date_column,
        company_column,
        ticker_column,
        signal_column,
        hedge_beta_column,
        futures_return_column,
        risk_free_column,
    ]
    require_columns(panel, required, "threshold portfolio panel")
    require_unique(panel, [date_column, ticker_column], "threshold portfolio panel")
    if entry_mode not in {"above", "crossing"}:
        raise ValueError("entry_mode must be 'above' or 'crossing'")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")

    data = panel.copy().sort_values([company_column, date_column], ignore_index=True)
    current = pd.to_numeric(data[signal_column], errors="coerce")
    if entry_mode == "crossing":
        previous = data.groupby(company_column, observed=True)[signal_column].shift(1)
        active = current.ge(threshold) & pd.to_numeric(previous, errors="coerce").lt(
            threshold
        )
    else:
        active = current.ge(threshold)
    # A hedge cannot be executed safely until its strictly lagged beta exists.
    active &= pd.to_numeric(data[hedge_beta_column], errors="coerce").notna()
    data["long_signal"] = active
    active_count = active.groupby(data[date_column], observed=True).transform("sum")
    data["stock_weight"] = np.where(active, 1.0 / active_count.clip(lower=1), 0.0)
    data["futures_weight_by_stock"] = (
        -data["stock_weight"] * pd.to_numeric(data[hedge_beta_column], errors="coerce")
    ).fillna(0.0)
    invested = data.groupby(date_column, observed=True)["stock_weight"].transform("sum")
    data["cash_weight"] = (1.0 - invested).clip(lower=0.0, upper=1.0)

    for column in (futures_return_column, risk_free_column):
        counts = data.groupby(date_column, observed=True)[column].nunique(dropna=False)
        if (counts > 1).any():
            bad_dates = counts[counts > 1].index.astype(str).tolist()[:5]
            raise DataContractError(
                f"{column} must have one value per date; conflicts on {bad_dates}"
            )
    return data.sort_values([date_column, company_column], ignore_index=True)


def backtest_threshold_hedge(
    positions: pd.DataFrame,
    *,
    date_column: str = "week_start_date",
    ticker_column: str = "ticker",
    stock_return_column: str = "forward_return",
    futures_return_column: str = "bist30_futures_return",
    risk_free_column: str = "risk_free_return",
    stock_transaction_cost_bps: float = 15.0,
    futures_transaction_cost_bps: float = 3.0,
    holding_sessions: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest cash shares plus a BIST30-futures beta hedge by notional."""

    require_columns(
        positions,
        [
            date_column,
            ticker_column,
            "stock_weight",
            "futures_weight_by_stock",
            "cash_weight",
            stock_return_column,
            futures_return_column,
            risk_free_column,
            "entry_date",
            "exit_date",
        ],
        "threshold positions",
    )
    if stock_transaction_cost_bps < 0 or futures_transaction_cost_bps < 0:
        raise ValueError("Transaction costs must be nonnegative")
    previous_stock: dict[str, float] = {}
    previous_cash = 1.0
    previous_futures = 0.0
    rows = []
    for date, group in positions.groupby(date_column, observed=True, sort=True):
        current_stock = dict(
            zip(
                group[ticker_column].astype(str),
                group["stock_weight"].astype(float),
                strict=True,
            )
        )
        current_cash = float(group["cash_weight"].iloc[0])
        current_futures = float(group["futures_weight_by_stock"].sum())
        tickers = set(previous_stock) | set(current_stock)
        stock_turnover = 0.5 * (
            sum(
                abs(current_stock.get(ticker, 0.0) - previous_stock.get(ticker, 0.0))
                for ticker in tickers
            )
            + abs(current_cash - previous_cash)
        )
        futures_turnover = abs(current_futures - previous_futures)
        stock_return = float((group["stock_weight"] * group[stock_return_column]).sum())
        futures_return = float(group[futures_return_column].iloc[0])
        cash_return_rate = float(group[risk_free_column].iloc[0])
        hedge_return = current_futures * futures_return
        cash_return = current_cash * cash_return_rate
        stock_cost = stock_turnover * stock_transaction_cost_bps / 10_000.0
        futures_cost = futures_turnover * futures_transaction_cost_bps / 10_000.0
        gross_return = stock_return + hedge_return + cash_return
        rows.append(
            {
                date_column: date,
                "entry_date": group["entry_date"].min(),
                "exit_date": group["exit_date"].max(),
                "active_names": int((group["stock_weight"] > 0).sum()),
                "stock_weight": float(group["stock_weight"].sum()),
                "cash_weight": current_cash,
                "futures_weight": current_futures,
                "stock_return_contribution": stock_return,
                "futures_return_contribution": hedge_return,
                "cash_return_contribution": cash_return,
                "gross_return": gross_return,
                "stock_turnover": stock_turnover,
                "futures_turnover": futures_turnover,
                "stock_transaction_cost": stock_cost,
                "futures_transaction_cost": futures_cost,
                "net_return": gross_return - stock_cost - futures_cost,
                "cash_benchmark_return": cash_return_rate,
            }
        )
        previous_stock = current_stock
        previous_cash = current_cash
        previous_futures = current_futures

    returns = pd.DataFrame(rows)
    if returns.empty:
        return returns, pd.DataFrame()
    returns["excess_over_cash"] = (
        returns["net_return"] - returns["cash_benchmark_return"]
    )
    returns["wealth"] = (1.0 + returns["net_return"]).cumprod()
    returns["cash_wealth"] = (1.0 + returns["cash_benchmark_return"]).cumprod()
    returns["drawdown"] = (
        returns["wealth"] / returns["wealth"].cummax().clip(lower=1.0) - 1.0
    )
    periods_per_year = 252.0 / holding_sessions
    volatility = returns["net_return"].std(ddof=1)
    excess_volatility = returns["excess_over_cash"].std(ddof=1)
    metrics = pd.DataFrame(
        [
            {
                "periods": len(returns),
                "annualized_return_arithmetic": returns["net_return"].mean()
                * periods_per_year,
                "annualized_excess_over_cash": returns["excess_over_cash"].mean()
                * periods_per_year,
                "annualized_volatility": volatility * np.sqrt(periods_per_year),
                "sharpe_zero_rate": returns["net_return"].mean()
                / volatility
                * np.sqrt(periods_per_year)
                if volatility > 0
                else np.nan,
                "information_ratio_vs_cash": returns["excess_over_cash"].mean()
                / excess_volatility
                * np.sqrt(periods_per_year)
                if excess_volatility > 0
                else np.nan,
                "maximum_drawdown": float(returns["drawdown"].min()),
                "hit_rate": float((returns["net_return"] > 0).mean()),
                "cash_outperformance_rate": float(
                    (returns["excess_over_cash"] > 0).mean()
                ),
                "trade_week_rate": float((returns["active_names"] > 0).mean()),
                "average_stock_turnover": float(returns["stock_turnover"].mean()),
                "average_futures_turnover": float(returns["futures_turnover"].mean()),
                "total_transaction_cost": float(
                    returns[["stock_transaction_cost", "futures_transaction_cost"]]
                    .sum()
                    .sum()
                ),
            }
        ]
    )
    return returns, metrics


def add_futures_contract_counts(
    weekly_returns: pd.DataFrame,
    *,
    portfolio_value_try: float,
    futures_price_column: str,
    contract_multiplier: float,
) -> pd.DataFrame:
    """Translate hedge notional into rounded contracts for execution analysis.

    The multiplier is deliberately an input because Borsa Istanbul may amend
    contract specifications. Margin and expiry rolling remain broker-specific.
    """

    require_columns(
        weekly_returns,
        ["futures_weight", futures_price_column],
        "weekly hedge returns",
    )
    if portfolio_value_try <= 0 or contract_multiplier <= 0:
        raise ValueError("portfolio_value_try and contract_multiplier must be positive")
    output = weekly_returns.copy()
    contract_notional = (
        pd.to_numeric(output[futures_price_column], errors="raise")
        * contract_multiplier
    )
    output["target_futures_notional_try"] = (
        output["futures_weight"] * portfolio_value_try
    )
    output["futures_contracts"] = np.rint(
        output["target_futures_notional_try"] / contract_notional
    ).astype(int)
    output["implemented_futures_notional_try"] = (
        output["futures_contracts"] * contract_notional
    )
    output["futures_rounding_error_try"] = (
        output["implemented_futures_notional_try"]
        - output["target_futures_notional_try"]
    )
    return output
