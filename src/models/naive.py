"""Simple reference baseline models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import BaseModel


class NaiveLastWeekModel(BaseModel):
    """Persistence baseline: predict t+h using the current price at origin t.

    For h=7, origin t is the exact same weekday one week prior to t+7.
    """

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> NaiveLastWeekModel:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["ffill_mid_price"].to_numpy(dtype=np.float64)


class NaiveMovingAverageModel(BaseModel):
    """Rolling average baseline using a precomputed causal mean column."""

    def __init__(self, window_col: str = "price_mean_28d") -> None:
        self.window_col = window_col

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> NaiveMovingAverageModel:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        base = X["ffill_mid_price"].to_numpy(dtype=np.float64)
        ma = X[self.window_col].to_numpy(dtype=np.float64)
        return np.where(np.isfinite(ma) & (ma > 0), ma, base)
