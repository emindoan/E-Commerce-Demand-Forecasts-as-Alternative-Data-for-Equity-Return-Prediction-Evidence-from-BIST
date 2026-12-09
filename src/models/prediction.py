from dataclasses import dataclass

import pandas as pd


@dataclass
class PredictionResult:
    actual: pd.Series

    prediction: pd.Series

    probability: pd.Series | None = None

    residual: pd.Series | None = None

    metadata: pd.DataFrame | None = None
