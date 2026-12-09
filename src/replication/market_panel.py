"""Construct the thesis close-to-close target from dated daily prices."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_close_return_panel(
    origins: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    market_ticker: str = "XU100",
) -> pd.DataFrame:
    """Use first and fifth sessions strictly after each forecast safe date.

    The price input must have corporate-action-adjusted issuer closes and a
    comparable market index close. Prior-return features use only observations
    on or before the safe date; the future market return is an outcome only.
    """
    needed_origin = {"company_name", "ticker", "week_start_date", "safe_date"}
    needed_price = {"ticker", "trade_date", "close_adjusted"}
    if needed_origin.difference(origins) or needed_price.difference(prices):
        raise ValueError("Origin or daily-price columns are incomplete")
    frame = origins.copy()
    bars = prices.copy()
    frame["week_start_date"] = pd.to_datetime(frame.week_start_date, errors="raise").dt.normalize()
    frame["safe_date"] = pd.to_datetime(frame.safe_date, errors="raise").dt.normalize()
    if frame.safe_date.lt(frame.week_start_date).any():
        raise ValueError("Forecast safe dates must follow their operating origins")
    bars["trade_date"] = pd.to_datetime(bars.trade_date, errors="raise").dt.normalize()
    bars["close_adjusted"] = pd.to_numeric(bars.close_adjusted, errors="raise")
    if frame.duplicated(["company_name", "week_start_date"]).any():
        raise ValueError("Duplicate issuer-week origins")
    if bars.duplicated(["ticker", "trade_date"]).any() or not bars.close_adjusted.gt(0).all():
        raise ValueError("Daily prices need unique ticker-dates and positive closes")
    lookup = {
        ticker: part.sort_values("trade_date").reset_index(drop=True)
        for ticker, part in bars.groupby("ticker", observed=True)
    }
    if market_ticker not in lookup:
        raise ValueError("Market index prices are missing")
    market = lookup[market_ticker].set_index("trade_date").close_adjusted
    rows = []
    for row in frame.itertuples(index=False):
        if row.ticker not in lookup:
            raise ValueError(f"Daily issuer prices are missing for {row.ticker}")
        issuer = lookup[row.ticker]
        prior = issuer.loc[issuer.trade_date.le(row.safe_date)].tail(21)
        prior_market = lookup[market_ticker].loc[
            lookup[market_ticker].trade_date.le(row.safe_date)
        ].tail(21)
        if len(prior) < 21 or len(prior_market) < 21:
            raise ValueError(f"Twenty prior daily returns are unavailable for {row.ticker}")
        later = issuer.loc[issuer.trade_date.gt(row.safe_date)].head(5)
        if len(later) < 5 or not later.trade_date.isin(market.index).all():
            continue
        price = later.close_adjusted.to_numpy(float)
        market_price = market.loc[later.trade_date].to_numpy(float)
        issuer_return = float(price[4] / price[0] - 1)
        market_return = float(market_price[4] / market_price[0] - 1)
        beta = np.nan
        beta_history = issuer.loc[issuer.trade_date.le(row.safe_date)].tail(121)
        if len(beta_history) == 121 and beta_history.trade_date.isin(market.index).all():
            stock_daily = beta_history.close_adjusted.pct_change().dropna().to_numpy(float)
            index_daily = market.loc[beta_history.trade_date].pct_change().dropna().to_numpy(float)
            centered_index = index_daily - index_daily.mean()
            denominator = float(centered_index @ centered_index)
            if denominator > 0:
                beta = float((stock_daily - stock_daily.mean()) @ centered_index / denominator)
        values = row._asdict()
        values.update({
            "trade_entry_date": later.trade_date.iloc[0],
            "trade_exit_date": later.trade_date.iloc[4],
            "is_raw_close_return": issuer_return,
            "is_adjusted_close_return": issuer_return - market_return,
            "market_forward_return": market_return,
            "rolling_beta_prior_120": beta,
            "rolling_beta_excess_close_return": issuer_return - beta * market_return,
            "stock_ret_5d_prior": float(prior.close_adjusted.iloc[-1] / prior.close_adjusted.iloc[-6] - 1),
            "stock_ret_20d_prior": float(prior.close_adjusted.iloc[-1] / prior.close_adjusted.iloc[-21] - 1),
            "market_ret_5d_prior": float(prior_market.close_adjusted.iloc[-1] / prior_market.close_adjusted.iloc[-6] - 1),
            "market_ret_20d_prior": float(prior_market.close_adjusted.iloc[-1] / prior_market.close_adjusted.iloc[-21] - 1),
        })
        prior_daily = prior.close_adjusted.pct_change().dropna().to_numpy(float)[::-1]
        days = np.arange(1, 21) / 20
        for degree in range(3):
            values[f"almon_{degree}"] = float(np.dot(prior_daily, days**degree))
        if "tlref_window_return" in values:
            values["tlref_excess_close_return"] = issuer_return - float(values["tlref_window_return"])
        rows.append(values)
    return pd.DataFrame(rows)
