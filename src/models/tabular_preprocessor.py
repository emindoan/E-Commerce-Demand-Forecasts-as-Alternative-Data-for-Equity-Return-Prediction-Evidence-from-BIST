"""Fold-safe preprocessing for tabular model adapters."""

from __future__ import annotations

import numpy as np
import pandas as pd


class TabularPreprocessor:
    """Encode categoricals and impute numeric values using training rows only."""

    missing_token = "__MISSING__"

    def __init__(self, categorical_columns=None) -> None:
        self.explicit_categorical_columns = set(categorical_columns or [])
        self.columns_: list[str] = []
        self.categorical_columns_: list[str] = []
        self.numeric_fill_values_: dict[str, float] = {}
        self.category_maps_: dict[str, dict[str, int]] = {}

    def fit(self, X: pd.DataFrame) -> TabularPreprocessor:
        frame = self._require_frame(X)
        self.columns_ = frame.columns.tolist()
        missing_explicit = sorted(
            self.explicit_categorical_columns - set(self.columns_)
        )
        if missing_explicit:
            raise ValueError(
                f"Configured categorical columns are missing: {missing_explicit}"
            )
        self.categorical_columns_ = [
            column
            for column in self.columns_
            if column in self.explicit_categorical_columns
            or isinstance(frame[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(frame[column])
            or pd.api.types.is_string_dtype(frame[column])
        ]

        for column in self.columns_:
            if column in self.categorical_columns_:
                values = self._categorical_values(frame[column])
                categories = sorted(values.drop_duplicates().tolist())
                self.category_maps_[column] = {
                    category: index for index, category in enumerate(categories)
                }
            else:
                values = pd.to_numeric(frame[column], errors="coerce").replace(
                    [np.inf, -np.inf], np.nan
                )
                median = values.median()
                self.numeric_fill_values_[column] = (
                    float(median) if pd.notna(median) else 0.0
                )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.columns_:
            raise RuntimeError("TabularPreprocessor must be fitted before transform")
        frame = self._require_frame(X)
        missing = sorted(set(self.columns_) - set(frame.columns))
        if missing:
            raise ValueError(f"Prediction data is missing feature columns: {missing}")

        encoded = pd.DataFrame(index=frame.index)
        for column in self.columns_:
            if column in self.categorical_columns_:
                values = self._categorical_values(frame[column])
                encoded[column] = (
                    values.map(self.category_maps_[column]).fillna(-1).astype("int32")
                )
            else:
                encoded[column] = (
                    pd.to_numeric(frame[column], errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                    .fillna(self.numeric_fill_values_[column])
                    .astype("float32")
                )
        return encoded

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)

    @classmethod
    def _categorical_values(cls, series: pd.Series) -> pd.Series:
        return series.astype("string").fillna(cls.missing_token)

    @staticmethod
    def _require_frame(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Model adapters require a pandas DataFrame")
        return X
