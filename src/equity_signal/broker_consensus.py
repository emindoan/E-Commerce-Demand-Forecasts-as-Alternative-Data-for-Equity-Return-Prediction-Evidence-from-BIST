"""Conservative aggregation helpers for public broker estimates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.equity_signal.contracts import require_columns


CONSENSUS_KEYS = [
    "ticker",
    "report_year",
    "report_quarter",
    "metric",
    "accounting_basis",
    "unit",
]


def aggregate_independent_broker_median(
    estimates: pd.DataFrame,
    *,
    min_brokers: int = 2,
) -> pd.DataFrame:
    """Take a median only within a comparable firm-period-metric cell.

    A printed third-party consensus is deliberately not an eligible constituent:
    ``estimate_kind`` must equal ``broker_own_estimate``.  The returned tier makes
    clear that two brokers form a proxy rather than a broad market consensus.
    """

    required = [
        *CONSENSUS_KEYS,
        "institution",
        "estimate_kind",
        "estimate_value",
        "source_published_at",
    ]
    require_columns(estimates, required, "public broker estimates")
    if min_brokers < 2:
        raise ValueError("min_brokers must be at least two")

    data = estimates.loc[
        estimates["estimate_kind"].eq("broker_own_estimate")
    ].copy()
    data["estimate_value"] = pd.to_numeric(data["estimate_value"], errors="coerce")
    data["source_published_at"] = pd.to_datetime(
        data["source_published_at"], errors="raise", utc=True
    )
    data = data.dropna(subset=["estimate_value"])
    duplicates = data.duplicated([*CONSENSUS_KEYS, "institution"], keep=False)
    if duplicates.any():
        cells = data.loc[duplicates, [*CONSENSUS_KEYS, "institution"]]
        raise ValueError(f"Duplicate institution estimates in cells: {cells.to_dict('records')}")

    grouped = data.groupby(CONSENSUS_KEYS, observed=True, sort=True)
    output = grouped.agg(
        consensus_median=("estimate_value", "median"),
        broker_count=("institution", "nunique"),
        earliest_source_at=("source_published_at", "min"),
        latest_source_at=("source_published_at", "max"),
    ).reset_index()
    institutions = grouped["institution"].agg(
        lambda values: "|".join(sorted(set(values.astype(str))))
    ).rename("institutions")
    output = output.merge(institutions.reset_index(), on=CONSENSUS_KEYS, validate="one_to_one")
    output["consensus_tier"] = np.select(
        [output["broker_count"].ge(3), output["broker_count"].eq(2)],
        ["independent_broker_median_n_ge_3", "two_broker_median_proxy"],
        default="single_broker_not_consensus",
    )
    output["meets_minimum_brokers"] = output["broker_count"].ge(min_brokers)
    return output


def sales_surprise(actual: pd.Series, consensus: pd.Series) -> pd.Series:
    """Compute (actual-consensus)/abs(consensus), guarding zero denominators."""

    actual_values = pd.to_numeric(actual, errors="coerce")
    consensus_values = pd.to_numeric(consensus, errors="coerce")
    result = pd.Series(np.nan, index=actual.index, dtype=float)
    valid = actual_values.notna() & consensus_values.notna() & consensus_values.ne(0)
    result.loc[valid] = (
        actual_values.loc[valid] - consensus_values.loc[valid]
    ) / consensus_values.loc[valid].abs()
    return result
