"""Base model interface and factory for tokyo-market-eval."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


class BaseModel(ABC):
    """Common interface for all baseline and ML forecasting models."""

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> BaseModel:
        """Fit model on training fold features and targets."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate point forecasts (yen/kg) for X."""

    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    ) -> dict[float, np.ndarray]:
        """Generate quantile forecasts (default: replicate point forecast)."""
        pt = np.asarray(self.predict(X), dtype=np.float64)
        return {float(q): pt.copy() for q in quantiles}

    def predict_components(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return optional per-submodel point predictions (yen/kg) for audit diagnostics."""
        return {}


def create_model(model_config: dict[str, Any]) -> BaseModel:
    """Instantiate a forecasting model from config dict."""
    model_type = str(model_config.get("type", "naive_last_week")).lower()
    if model_type in {"naive", "naive_last_week", "persistence"}:
        from src.models.naive import NaiveLastWeekModel

        return NaiveLastWeekModel()
    if model_type in {"naive_ma", "naive_moving_average"}:
        from src.models.naive import NaiveMovingAverageModel

        col = str(model_config.get("window_col", "price_mean_28d"))
        return NaiveMovingAverageModel(window_col=col)
    if model_type == "lgbm":
        from src.models.lgbm import LGBMPriceModel

        return LGBMPriceModel(model_config)
    if model_type == "category_split_ensemble":
        from src.models.ensemble import CategorySplitEnsembleModel

        return CategorySplitEnsembleModel(model_config)
    if model_type == "category_split_tri_ensemble":
        from src.models.catboost_ensemble import CategorySplitTriEnsembleModel

        return CategorySplitTriEnsembleModel(model_config)
    if model_type == "autogluon":
        from src.models.autogluon_model import AutoGluonPriceModel

        return AutoGluonPriceModel(model_config)
    raise ValueError(f"Unknown model type: {model_type!r}")
