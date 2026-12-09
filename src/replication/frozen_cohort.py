"""Join archived forecasts to later weeks without changing the archived rows."""

from __future__ import annotations

import pandas as pd

KEYS = ["company_name", "sku", "week_start_date"]


def combine_frozen_forecasts(
    archived: pd.DataFrame,
    extension: pd.DataFrame,
    *,
    last_archived_week: str | pd.Timestamp,
    expected_archived_weeks: int | None = None,
    expected_extension_weeks: int | None = None,
) -> pd.DataFrame:
    """Keep original forecast values for all archived weeks and append later rows.

    Both inputs must already contain the same prediction and origin-time feature
    columns. The extension's overlapping dates are discarded in their entirety.
    This function never reads outcomes or refits a model.
    """
    boundary = pd.Timestamp(last_archived_week).normalize()
    required = {*KEYS, "prediction", "lag_qty_1w", "weighted_weekly_price",
                "total_revenue", "total_quantity"}
    for label, frame in (("archived", archived), ("extension", extension)):
        missing = required.difference(frame)
        if missing:
            raise ValueError(f"{label} forecasts are missing {sorted(missing)}")
    old = archived.copy()
    new = extension.copy()
    for frame in (old, new):
        frame["week_start_date"] = pd.to_datetime(frame.week_start_date, errors="raise").dt.normalize()
        if frame.duplicated(KEYS).any():
            raise ValueError("Forecasts contain duplicate SKU-week keys")
    if old.week_start_date.gt(boundary).any() or old.week_start_date.max() != boundary:
        raise ValueError("Archived forecasts do not end at the declared boundary")
    new = new.loc[new.week_start_date.gt(boundary)].copy()
    if new.empty or new.week_start_date.min() != boundary + pd.Timedelta(days=7):
        raise ValueError("Extension must begin in the following calendar week")
    if expected_archived_weeks is not None and old.week_start_date.nunique() != expected_archived_weeks:
        raise ValueError("Archived week count differs from the expected cohort")
    if expected_extension_weeks is not None and new.week_start_date.nunique() != expected_extension_weeks:
        raise ValueError("Extension week count differs from the expected cohort")
    columns = [*KEYS, "prediction", "lag_qty_1w", "weighted_weekly_price",
               "total_revenue", "total_quantity"]
    if "target_next_week_qty" in old and "target_next_week_qty" in new:
        columns.append("target_next_week_qty")
    old = old[columns].copy()
    new = new[columns].copy()
    old["forecast_source"] = "archived"
    new["forecast_source"] = "extension"
    combined = pd.concat([old, new[old.columns]], ignore_index=True)
    if combined.duplicated(KEYS).any():
        raise ValueError("Combined forecasts contain duplicate SKU-week keys")
    return combined.sort_values(KEYS, ignore_index=True)
