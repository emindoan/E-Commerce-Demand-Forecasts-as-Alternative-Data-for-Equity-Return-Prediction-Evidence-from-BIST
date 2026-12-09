"""Shared data contracts and table-loading helpers."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd


class DataContractError(ValueError):
    """Raised when a point-in-time research table violates its contract."""


def read_table(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    suffix = source.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(source)
    if suffix == ".csv":
        return pd.read_csv(source)
    raise ValueError(f"Unsupported table format: {source}")


def require_columns(
    frame: pd.DataFrame,
    columns: Iterable[str],
    label: str,
) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise DataContractError(f"{label} is missing columns: {missing}")


def require_unique(frame: pd.DataFrame, keys: Iterable[str], label: str) -> None:
    key_list = list(keys)
    if frame.duplicated(key_list).any():
        examples = frame.loc[frame.duplicated(key_list, keep=False), key_list].head(5)
        raise DataContractError(
            f"{label} has duplicate keys {key_list}: {examples.to_dict('records')}"
        )


def as_utc(series: pd.Series, label: str) -> pd.Series:
    values = pd.to_datetime(series, errors="raise", utc=True)
    if values.isna().any():
        raise DataContractError(f"{label} contains missing timestamps")
    return values


def validate_point_in_time(
    frame: pd.DataFrame,
    available_column: str,
    signal_column: str,
    label: str,
) -> None:
    require_columns(frame, [available_column, signal_column], label)
    available = as_utc(frame[available_column], f"{label}.{available_column}")
    signal = as_utc(frame[signal_column], f"{label}.{signal_column}")
    bad = available > signal
    if bad.any():
        raise DataContractError(
            f"{label} contains {int(bad.sum())} rows unavailable at signal time"
        )
