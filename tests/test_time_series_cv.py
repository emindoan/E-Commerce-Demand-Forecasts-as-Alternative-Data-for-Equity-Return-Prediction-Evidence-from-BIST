import pandas as pd

from src.training.time_series_cv import ExpandingWindowSplitter


def test_expanding_window_split_is_temporal_and_keeps_weeks_together():
    weeks = pd.date_range("2022-01-03", periods=40, freq="W-MON")
    dates = pd.Series(weeks.repeat(3))
    splitter = ExpandingWindowSplitter(
        n_splits=3,
        validation_weeks=4,
        step_weeks=4,
        gap_weeks=1,
        min_train_weeks=20,
    )

    folds = splitter.split(dates)

    assert len(folds) == 3
    previous_train_size = 0
    for fold in folds:
        train_dates = set(dates.iloc[fold.train_indices])
        valid_dates = set(dates.iloc[fold.valid_indices])
        assert train_dates.isdisjoint(valid_dates)
        assert max(train_dates) < min(valid_dates)
        assert (min(valid_dates) - max(train_dates)).days == 14
        assert len(fold.train_indices) > previous_train_size
        previous_train_size = len(fold.train_indices)
