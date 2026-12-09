import numpy as np
import pandas as pd

from src.equity_signal.broker_consensus import (
    aggregate_independent_broker_median,
    sales_surprise,
)


def test_median_excludes_printed_consensus_and_separates_basis():
    rows = []
    for institution, value, kind, basis in [
        ("A", 100.0, "broker_own_estimate", "basis_1"),
        ("B", 120.0, "broker_own_estimate", "basis_1"),
        ("A_report_consensus", 999.0, "published_consensus", "basis_1"),
        ("C", 500.0, "broker_own_estimate", "basis_2"),
    ]:
        rows.append(
            {
                "ticker": "AAA",
                "report_year": 2025,
                "report_quarter": 3,
                "metric": "sales",
                "accounting_basis": basis,
                "unit": "mn_TRY",
                "institution": institution,
                "estimate_kind": kind,
                "estimate_value": value,
                "source_published_at": "2025-10-20T12:00:00+03:00",
            }
        )
    result = aggregate_independent_broker_median(pd.DataFrame(rows))
    first = result.loc[result["accounting_basis"].eq("basis_1")].iloc[0]
    second = result.loc[result["accounting_basis"].eq("basis_2")].iloc[0]
    assert first["consensus_median"] == 110.0
    assert first["broker_count"] == 2
    assert first["consensus_tier"] == "two_broker_median_proxy"
    assert bool(first["meets_minimum_brokers"])
    assert second["broker_count"] == 1
    assert not bool(second["meets_minimum_brokers"])


def test_sales_surprise_uses_absolute_denominator_and_guards_zero():
    actual = pd.Series([120.0, -80.0, 1.0])
    expected = pd.Series([100.0, -100.0, 0.0])
    result = sales_surprise(actual, expected)
    assert np.isclose(result.iloc[0], 0.2)
    assert np.isclose(result.iloc[1], 0.2)
    assert np.isnan(result.iloc[2])
