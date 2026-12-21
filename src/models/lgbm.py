"""LightGBM forecasting model with log-ratio target and quantile heads."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.base import BaseModel

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression_l1",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_estimators": 350,
    "random_state": 42,
    "n_jobs": 4,
    "verbosity": -1,
}


class LGBMPriceModel(BaseModel):
    """LightGBM regressor supporting log-ratio targets and quantile forecasts."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = dict(config or {})
        self.target_mode = str(cfg.get("target_mode", "log_ratio"))
        self.weight_mode = str(cfg.get("weight_mode", "volume"))
        self.log_clip = float(cfg.get("log_clip", 2.0))
        self.quantiles = tuple(float(q) for q in cfg.get("quantiles", [0.1, 0.5, 0.9]))
        self.fit_quantiles = bool(cfg.get("fit_quantiles", True))
        self.params = dict(DEFAULT_LGBM_PARAMS)
        self.params.update(cfg.get("params", {}))
        self.categorical_cols = list(cfg.get("categorical_cols", ["category_code", "item_code"]))

        self._point_model: lgb.LGBMRegressor | None = None
        self._quantile_models: dict[float, lgb.LGBMRegressor] = {}
        self._feature_cols: list[str] = []

    def _prepare_weights(self, sample_weight: np.ndarray | None) -> np.ndarray | None:
        if sample_weight is None or self.weight_mode == "none":
            return None
        w = np.asarray(sample_weight, dtype=np.float64)
        w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
        if self.weight_mode == "volume":
            return np.log1p(w)
        if self.weight_mode == "volume_raw":
            return w / np.mean(w)
        return None

    def _transform_target(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        yt = np.asarray(y, dtype=np.float64)
        if self.target_mode == "direct":
            return yt
        base = X["ffill_mid_price"].to_numpy(dtype=np.float64)
        base_safe = np.where(np.isfinite(base) & (base > 0), base, 1.0)
        ratio = np.clip(yt / base_safe, np.exp(-self.log_clip), np.exp(self.log_clip))
        return np.log(ratio)

    def _inverse_transform(self, X: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
        pr = np.asarray(pred, dtype=np.float64)
        if self.target_mode == "direct":
            return np.clip(pr, 1.0, None)
        base = X["ffill_mid_price"].to_numpy(dtype=np.float64)
        return np.clip(base * np.exp(np.clip(pr, -self.log_clip, self.log_clip)), 1.0, None)

    def _select_cat_features(self, X: pd.DataFrame) -> list[str]:
        return [c for c in self.categorical_cols if c in X.columns]

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> LGBMPriceModel:
        self._feature_cols = list(X.columns)
        X_fit = X.copy()
        cat_cols = self._select_cat_features(X_fit)
        for c in cat_cols:
            X_fit[c] = X_fit[c].astype(int)

        y_tr = self._transform_target(X_fit, y)
        w_tr = self._prepare_weights(sample_weight)

        self._point_model = lgb.LGBMRegressor(**self.params)
        self._point_model.fit(
            X_fit,
            y_tr,
            sample_weight=w_tr,
            categorical_feature=cat_cols or "auto",
        )

        self._quantile_models = {}
        if self.fit_quantiles:
            for q in self.quantiles:
                q_params = dict(self.params)
                q_params["objective"] = "quantile"
                q_params["alpha"] = q
                qm = lgb.LGBMRegressor(**q_params)
                qm.fit(
                    X_fit,
                    y_tr,
                    sample_weight=w_tr,
                    categorical_feature=cat_cols or "auto",
                )
                self._quantile_models[q] = qm

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._point_model is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        X_pred = X[self._feature_cols].copy()
        for c in self._select_cat_features(X_pred):
            X_pred[c] = X_pred[c].astype(int)
        raw = self._point_model.predict(X_pred)
        return self._inverse_transform(X_pred, raw)

    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    ) -> dict[float, np.ndarray]:
        if not self._quantile_models:
            return super().predict_quantiles(X, quantiles=quantiles)
        X_pred = X[self._feature_cols].copy()
        for c in self._select_cat_features(X_pred):
            X_pred[c] = X_pred[c].astype(int)

        preds: dict[float, np.ndarray] = {}
        for q in quantiles:
            qf = float(q)
            if qf in self._quantile_models:
                raw = self._quantile_models[qf].predict(X_pred)
                preds[qf] = self._inverse_transform(X_pred, raw)
            else:
                preds[qf] = self.predict(X_pred)

        # Enforce non-crossing quantiles cleanly
        sorted_qs = sorted(preds.keys())
        if len(sorted_qs) > 1:
            stacked = np.vstack([preds[q] for q in sorted_qs])
            stacked = np.sort(stacked, axis=0)
            for idx, q in enumerate(sorted_qs):
                preds[q] = stacked[idx]
        return preds
