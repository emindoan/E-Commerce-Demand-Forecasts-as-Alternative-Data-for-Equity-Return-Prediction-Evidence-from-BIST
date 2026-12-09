"""Executable return targets aligned to signal availability timestamps."""

from __future__ import annotations

from datetime import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.equity_signal.contracts import (
    DataContractError,
    as_utc,
    require_columns,
    require_unique,
)


def _effective_security_join(
    signals: pd.DataFrame,
    security_master: pd.DataFrame,
    company_column: str,
    signal_date_column: str,
) -> pd.DataFrame:
    required = [
        company_column,
        "ticker",
        "sector",
        "exchange_timezone",
        "market_open_time",
        "effective_from",
        "effective_to",
    ]
    require_columns(security_master, required, "security master")
    master = security_master.copy()
    master["effective_from"] = pd.to_datetime(master["effective_from"], errors="raise")
    master["effective_to"] = pd.to_datetime(master["effective_to"], errors="coerce")
    candidates = signals.merge(master, on=company_column, how="left", sort=False)
    signal_dates = pd.to_datetime(candidates[signal_date_column]).dt.tz_localize(None)
    eligible = (signal_dates >= candidates["effective_from"]) & (
        candidates["effective_to"].isna()
        | (signal_dates <= candidates["effective_to"])
    )
    candidates = candidates.loc[eligible].copy()
    key = [company_column, signal_date_column]
    require_unique(candidates, key, "effective security mapping")
    if len(candidates) != len(signals):
        raise DataContractError("Not every signal has exactly one effective security mapping")
    return candidates


def align_forward_returns(
    signals: pd.DataFrame,
    prices: pd.DataFrame,
    security_master: pd.DataFrame,
    *,
    company_column: str = "company_name",
    date_column: str = "week_start_date",
    signal_timestamp_column: str = "signal_generated_at",
    price_date_column: str = "trade_date",
    open_column: str = "open_adjusted",
    close_column: str = "close_adjusted",
    holding_sessions: int = 5,
    execution_buffer_minutes: int = 5,
) -> pd.DataFrame:
    """Align each signal with first executable open and a future session close."""

    if holding_sessions < 1:
        raise ValueError("holding_sessions must be positive")
    require_columns(
        signals,
        [company_column, date_column, signal_timestamp_column],
        "signals",
    )
    require_columns(
        prices,
        ["ticker", price_date_column, open_column, close_column],
        "prices",
    )
    data = signals.copy()
    data[signal_timestamp_column] = as_utc(
        data[signal_timestamp_column], signal_timestamp_column
    )
    data = _effective_security_join(data, security_master, company_column, date_column)

    bars = prices.copy()
    bars[price_date_column] = pd.to_datetime(
        bars[price_date_column], errors="raise"
    ).dt.normalize()
    require_unique(bars, ["ticker", price_date_column], "prices")
    for column in (open_column, close_column):
        bars[column] = pd.to_numeric(bars[column], errors="coerce")
    if bars[[open_column, close_column]].isna().any().any():
        raise DataContractError("Adjusted price columns must be finite")

    bar_groups = {
        ticker: group.sort_values(price_date_column).reset_index(drop=True)
        for ticker, group in bars.groupby("ticker", observed=True)
    }
    rows = []
    # ``iterrows`` preserves internal contract columns such as
    # ``_evaluation_row``; namedtuple iteration silently renames leading-underscore
    # columns and would lose the OOT/history boundary.
    for _, row in data.iterrows():
        values = row.to_dict()
        ticker = str(values["ticker"])
        if ticker not in bar_groups:
            raise DataContractError(f"No market prices found for {ticker}")
        timezone = ZoneInfo(str(values["exchange_timezone"]))
        try:
            hour, minute = map(int, str(values["market_open_time"]).split(":"))
            open_time = time(hour=hour, minute=minute)
        except Exception as exc:
            raise DataContractError(
                f"Invalid market_open_time for {ticker}: {values['market_open_time']}"
            ) from exc
        signal_utc = pd.Timestamp(values[signal_timestamp_column])
        signal_local = signal_utc.tz_convert(timezone)
        earliest = signal_local + pd.Timedelta(minutes=execution_buffer_minutes)
        candidate_date = earliest.tz_localize(None).normalize()
        if earliest.time() > open_time:
            candidate_date += pd.Timedelta(days=1)

        ticker_bars = bar_groups[ticker]
        eligible = np.flatnonzero(
            ticker_bars[price_date_column].to_numpy() >= candidate_date.to_datetime64()
        )
        if not len(eligible):
            continue
        entry_index = int(eligible[0])
        exit_index = entry_index + holding_sessions - 1
        if exit_index >= len(ticker_bars):
            continue
        entry = ticker_bars.iloc[entry_index]
        exit_row = ticker_bars.iloc[exit_index]
        entry_price = float(entry[open_column])
        exit_price = float(exit_row[close_column])
        if entry_price <= 0 or exit_price <= 0:
            raise DataContractError(f"Nonpositive adjusted price for {ticker}")
        values.update(
            {
                "entry_date": entry[price_date_column],
                "exit_date": exit_row[price_date_column],
                "entry_open": entry_price,
                "exit_close": exit_price,
                "forward_return": exit_price / entry_price - 1.0,
                "holding_sessions": holding_sessions,
            }
        )
        rows.append(values)
    return pd.DataFrame(rows)
