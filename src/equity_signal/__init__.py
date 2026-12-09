"""Leakage-safe demand-forecast to equity-signal research pipeline."""

from src.equity_signal.aggregation import aggregate_sku_forecasts
from src.equity_signal.market import align_forward_returns
from src.equity_signal.residualization import rolling_residualize_returns
from src.equity_signal.signals import construct_demand_signals
from src.equity_signal.stock_models import walk_forward_stock_models

__all__ = [
    "aggregate_sku_forecasts",
    "align_forward_returns",
    "construct_demand_signals",
    "rolling_residualize_returns",
    "walk_forward_stock_models",
]
