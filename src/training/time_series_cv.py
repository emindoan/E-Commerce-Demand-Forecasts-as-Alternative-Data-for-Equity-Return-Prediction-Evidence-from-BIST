"""Expanding-window cross-validation for weekly panel data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TimeFold:
    number: int
    train_indices: np.ndarray
    valid_indices: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp


class ExpandingWindowSplitter:
    """Split unique weeks, never individual panel rows.

    ``gap_weeks=1`` purges the week immediately before validation.  This is a
    conservative guard for a row at week *t* whose label belongs to *t+1*.
    """

    def __init__(
        self,
        n_splits=4,
        validation_weeks=13,
        gap_weeks=1,
        min_train_weeks=52,
        step_weeks=None,
        max_train_weeks=None,
    ):
        self.n_splits = int(n_splits)
        self.validation_weeks = int(validation_weeks)
        self.gap_weeks = int(gap_weeks)
        self.min_train_weeks = int(min_train_weeks)
        self.step_weeks = int(step_weeks or validation_weeks)
        self.max_train_weeks = None if max_train_weeks is None else int(max_train_weeks)
        for name in (
            "n_splits",
            "validation_weeks",
            "min_train_weeks",
            "step_weeks",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.gap_weeks < 0:
            raise ValueError("gap_weeks cannot be negative")

    def split(self, dates) -> list[TimeFold]:
        date_values = pd.Series(pd.to_datetime(dates, errors="raise")).reset_index(
            drop=True
        )
        if date_values.isna().any():
            raise ValueError("Cross-validation dates cannot contain null values")
        unique_dates = pd.DatetimeIndex(date_values.drop_duplicates().sort_values())

        first_valid_position = (
            len(unique_dates)
            - self.validation_weeks
            - (self.n_splits - 1) * self.step_weeks
        )
        if first_valid_position - self.gap_weeks < self.min_train_weeks:
            required = (
                self.min_train_weeks
                + self.gap_weeks
                + self.validation_weeks
                + (self.n_splits - 1) * self.step_weeks
            )
            raise ValueError(
                f"Not enough unique weeks for CV: found {len(unique_dates)}, "
                f"need at least {required}"
            )

        folds = []
        date_array = date_values.to_numpy()
        for fold_index in range(self.n_splits):
            valid_start_position = first_valid_position + fold_index * self.step_weeks
            valid_end_position = valid_start_position + self.validation_weeks
            train_end_position = valid_start_position - self.gap_weeks
            train_start_position = 0
            if self.max_train_weeks is not None:
                train_start_position = max(0, train_end_position - self.max_train_weeks)

            train_dates = unique_dates[train_start_position:train_end_position]
            valid_dates = unique_dates[valid_start_position:valid_end_position]
            train_mask = np.isin(date_array, train_dates.to_numpy())
            valid_mask = np.isin(date_array, valid_dates.to_numpy())
            train_indices = np.flatnonzero(train_mask)
            valid_indices = np.flatnonzero(valid_mask)
            if train_indices.size == 0 or valid_indices.size == 0:
                raise RuntimeError("Generated an empty time-series fold")

            folds.append(
                TimeFold(
                    number=fold_index + 1,
                    train_indices=train_indices,
                    valid_indices=valid_indices,
                    train_start=train_dates.min(),
                    train_end=train_dates.max(),
                    valid_start=valid_dates.min(),
                    valid_end=valid_dates.max(),
                )
            )
        return folds

    @staticmethod
    def summary(folds: list[TimeFold]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "fold": fold.number,
                    "train_start": fold.train_start,
                    "train_end": fold.train_end,
                    "validation_start": fold.valid_start,
                    "validation_end": fold.valid_end,
                    "train_rows": len(fold.train_indices),
                    "validation_rows": len(fold.valid_indices),
                }
                for fold in folds
            ]
        )
