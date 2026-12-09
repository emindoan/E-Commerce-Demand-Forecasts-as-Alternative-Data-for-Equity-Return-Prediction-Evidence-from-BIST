"""Expanding-window date splits with a gap and label embargo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    number: int
    train_indices: np.ndarray
    test_indices: np.ndarray
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def expanding_walk_forward_folds(
    dates: pd.Series,
    *,
    min_train_periods: int,
    test_periods: int,
    step_periods: int | None = None,
    gap_periods: int = 0,
    embargo_periods: int = 0,
) -> list[WalkForwardFold]:
    values = pd.to_datetime(dates, errors="raise")
    unique = pd.Index(sorted(values.unique()))
    if min_train_periods < 2 or test_periods < 1:
        raise ValueError("Walk-forward window sizes are invalid")
    step = step_periods or test_periods
    folds = []
    start = min_train_periods + gap_periods + embargo_periods
    number = 1
    while start < len(unique):
        stop = min(start + test_periods, len(unique))
        train_stop = start - gap_periods - embargo_periods
        if train_stop < min_train_periods:
            start += step
            continue
        train_dates = unique[:train_stop]
        test_dates = unique[start:stop]
        folds.append(
            WalkForwardFold(
                number=number,
                train_indices=np.flatnonzero(values.isin(train_dates)),
                test_indices=np.flatnonzero(values.isin(test_dates)),
                train_end=pd.Timestamp(train_dates[-1]),
                test_start=pd.Timestamp(test_dates[0]),
                test_end=pd.Timestamp(test_dates[-1]),
            )
        )
        number += 1
        start += step
    if not folds:
        raise ValueError("Not enough dates for one walk-forward fold")
    return folds
