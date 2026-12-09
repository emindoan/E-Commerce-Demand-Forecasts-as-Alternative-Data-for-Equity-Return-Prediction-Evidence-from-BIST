"""Temporal checks for the public replication entry points."""

import numpy as np
import pandas as pd
import pytest

from src.replication.company_signals import build_company_signals
from src.replication.stock_models import (
    ACTIVITY,
    MACRO,
    P95,
    PUBLIC,
    evaluate_stock_panel,
)


def test_company_correction_waits_for_matured_errors():
    frame = pd.DataFrame({
        "sku": ["sku-1"] * 3,
        "company_name": ["issuer"] * 3,
        "week_start_date": pd.date_range("2025-01-06", periods=3, freq="7D"),
        "prediction": [1.0] * 3,
        "lag_qty_1w": [1.0] * 3,
        "weighted_weekly_price": [10.0] * 3,
        "total_quantity": [2.0, 3.0, 4.0],
        "total_revenue": [20.0, 30.0, 40.0],
    })
    result = build_company_signals(frame, correction_window=1)
    assert result.adaptive_factor.tolist() == [1.0, 1.0, 1.45]


def test_stock_predictions_do_not_use_test_targets():
    rows = []
    for year in (2025, 2026):
        for issuer in ("a", "b"):
            for week, date in enumerate(pd.date_range(f"{year}-01-06", periods=12, freq="7D")):
                row = {"company_name": issuer, "week_start_date": date,
                       "is_adjusted_close_return": (week - 5) / 100 + (issuer == "b") / 100}
                row.update({name: (week + 1) / 20 for name in PUBLIC + MACRO + ACTIVITY})
                row[P95] = (week - 4) / 10
                rows.append(row)
    panel = pd.DataFrame(rows)
    _, first = evaluate_stock_panel(panel)
    changed = panel.copy()
    changed.loc[changed.week_start_date.dt.year.eq(2026), "is_adjusted_close_return"] += 1.0
    _, second = evaluate_stock_panel(changed)
    np.testing.assert_allclose(first.prediction, second.prediction)


def test_future_consensus_is_rejected():
    dates = pd.to_datetime(["2025-01-06", "2026-01-05"])
    panel = pd.DataFrame({
        "company_name": ["a", "a"],
        "week_start_date": dates,
        "safe_date": dates,
        "as_of_date": dates + pd.Timedelta(days=1),
        "log_bloomberg_sales_consensus": [1.0, 1.0],
        "is_adjusted_close_return": [0.01, -0.01],
    })
    for column in PUBLIC + MACRO + ACTIVITY + [P95]:
        panel[column] = 0.1
    with pytest.raises(ValueError, match="later than"):
        evaluate_stock_panel(panel)
