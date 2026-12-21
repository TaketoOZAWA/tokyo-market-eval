"""Category-split turnover-weighted LightGBM + Ridge ensemble model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.base import BaseModel

DEFAULT_ENSEMBLE_LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression_l1",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "max_depth": 5,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.6,
    "reg_alpha": 2.0,
    "reg_lambda": 15.0,
    "n_estimators": 220,
    "random_state": 42,
    "n_jobs": 4,
    "verbosity": -1,
}

DEFAULT_SMALL_CATEGORY_PARAMS: dict[str, Any] = {
    "num_leaves": 11,
    "min_child_samples": 40,
    "n_estimators": 120,
    "reg_lambda": 25.0,
}


@dataclass
class _CategoryArtifacts:
    lgbm_model: lgb.LGBMRegressor
    ridge_pipe: Pipeline
    valid_num_cols: list[str]
    quantile_models: dict[float, lgb.LGBMRegressor]


class CategorySplitEnsembleModel(BaseModel):
    """Per-category ensemble blending regularized LightGBM and Ridge in log-return space.

    Trains separate models for each `category_code` using turnover-aligned weights
    (`quantity_kg * ffill_mid_price`) clipped for stability, then shrinks the blended
    log-return prediction toward persistence (0.0).
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = dict(config or {})
        self.lgbm_weight = float(cfg.get("lgbm_weight", 0.7))
        self.shrinkage = float(cfg.get("shrinkage", 0.80))
        self.ridge_alpha = float(cfg.get("ridge_alpha", 500.0))
        self.log_clip = float(cfg.get("log_clip", 2.0))
        self.weight_clip_min = float(cfg.get("weight_clip_min", 0.05))
        self.weight_clip_max = float(cfg.get("weight_clip_max", 10.0))
        self.min_category_samples = int(cfg.get("min_category_samples", 50))
        self.small_category_threshold = int(cfg.get("small_category_threshold", 2000))
        self.fit_quantiles = bool(cfg.get("fit_quantiles", True))
        self.quantiles = tuple(float(q) for q in cfg.get("quantiles", [0.1, 0.5, 0.9]))
        self.categorical_cols = list(cfg.get("categorical_cols", ["category_code", "item_code"]))

        self.params = dict(DEFAULT_ENSEMBLE_LGBM_PARAMS)
        self.params.update(cfg.get("params", {}))

        self.small_category_params = dict(DEFAULT_SMALL_CATEGORY_PARAMS)
        self.small_category_params.update(cfg.get("small_category_params", {}))

        self._feature_cols: list[str] = []
        self._num_cols: list[str] = []
        self._artifacts: dict[int, _CategoryArtifacts] = {}

    def _compute_turnover_weights(
        self,
        X: pd.DataFrame,
        sample_weight: np.ndarray | None,
    ) -> np.ndarray:
        n = len(X)
        base = X["ffill_mid_price"].to_numpy(dtype=np.float64)
        base_safe = np.where(np.isfinite(base) & (base > 0), base, 1.0)
        if sample_weight is None:
            qty = np.ones(n, dtype=np.float64)
        else:
            qty = np.asarray(sample_weight, dtype=np.float64)
            qty = np.where(np.isfinite(qty) & (qty > 0), qty, 1.0)
        turn = qty * base_safe
        mean_turn = float(np.mean(turn))
        if mean_turn <= 0.0 or not np.isfinite(mean_turn):
            return np.ones(n, dtype=np.float64)
        return np.clip(turn / mean_turn, self.weight_clip_min, self.weight_clip_max)

    def _to_log_return(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        yt = np.asarray(y, dtype=np.float64)
        base = X["ffill_mid_price"].to_numpy(dtype=np.float64)
        base_safe = np.where(np.isfinite(base) & (base > 0), base, 1.0)
        ratio = np.clip(yt / base_safe, np.exp(-self.log_clip), np.exp(self.log_clip))
        return np.log(ratio)

    def _to_price(self, base: np.ndarray, log_ret: np.ndarray) -> np.ndarray:
        return np.clip(base * np.exp(np.clip(log_ret, -self.log_clip, self.log_clip)), 1.0, None)

    def _select_cat_features(self, X: pd.DataFrame) -> list[str]:
        return [c for c in self.categorical_cols if c in X.columns]

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> CategorySplitEnsembleModel:
        self._feature_cols = list(X.columns)
        cat_cols = self._select_cat_features(X)
        self._num_cols = [c for c in self._feature_cols if c not in cat_cols]

        X_fit = X.copy()
        for c in cat_cols:
            X_fit[c] = X_fit[c].astype(int)

        y_log = self._to_log_return(X_fit, y)
        turn_w = self._compute_turnover_weights(X_fit, sample_weight)
        cat_values = X_fit["category_code"].to_numpy(dtype=np.int64)

        self._artifacts = {}
        for cc in np.unique(cat_values):
            mask = cat_values == cc
            n_sub = int(mask.sum())
            if n_sub < self.min_category_samples:
                continue

            X_sub = X_fit.loc[mask]
            y_sub = y_log[mask]
            w_sub = turn_w[mask]
            w_mean = float(np.mean(w_sub))
            if w_mean > 0.0 and np.isfinite(w_mean):
                w_sub = w_sub / w_mean

            lgb_params = dict(self.params)
            if n_sub < self.small_category_threshold:
                lgb_params.update(self.small_category_params)

            lgbm_model = lgb.LGBMRegressor(**lgb_params)
            lgbm_model.fit(
                X_sub,
                y_sub,
                sample_weight=w_sub,
                categorical_feature=cat_cols or "auto",
            )

            valid_num_cols = [
                c
                for c in self._num_cols
                if np.isfinite(X_sub[c].to_numpy(dtype=np.float64)).any()
            ]
            ridge_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=self.ridge_alpha)),
                ]
            )
            ridge_pipe.fit(X_sub[valid_num_cols], y_sub, ridge__sample_weight=w_sub)

            q_models: dict[float, lgb.LGBMRegressor] = {}
            if self.fit_quantiles:
                for q in self.quantiles:
                    q_params = dict(lgb_params)
                    q_params["objective"] = "quantile"
                    q_params["alpha"] = q
                    qm = lgb.LGBMRegressor(**q_params)
                    qm.fit(
                        X_sub,
                        y_sub,
                        sample_weight=w_sub,
                        categorical_feature=cat_cols or "auto",
                    )
                    q_models[q] = qm

            self._artifacts[int(cc)] = _CategoryArtifacts(
                lgbm_model=lgbm_model,
                ridge_pipe=ridge_pipe,
                valid_num_cols=valid_num_cols,
                quantile_models=q_models,
            )

        return self

    def _predict_log_return(self, X_pred: pd.DataFrame) -> np.ndarray:
        n = len(X_pred)
        r_point = np.zeros(n, dtype=np.float64)
        cat_values = X_pred["category_code"].to_numpy(dtype=np.int64)

        for cc in np.unique(cat_values):
            art = self._artifacts.get(int(cc))
            if art is None:
                continue
            mask = cat_values == cc
            X_sub = X_pred.loc[mask]
            r_lgbm = art.lgbm_model.predict(X_sub)
            r_ridge = art.ridge_pipe.predict(X_sub[art.valid_num_cols])
            r_blend = self.lgbm_weight * r_lgbm + (1.0 - self.lgbm_weight) * r_ridge
            r_point[mask] = self.shrinkage * r_blend

        return r_point

    def _prepare_pred_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        X_pred = X[self._feature_cols].copy()
        for c in self._select_cat_features(X_pred):
            X_pred[c] = X_pred[c].astype(int)
        return X_pred

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_pred = self._prepare_pred_frame(X)
        base = X_pred["ffill_mid_price"].to_numpy(dtype=np.float64)
        r_point = self._predict_log_return(X_pred)
        return self._to_price(base, r_point)

    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    ) -> dict[float, np.ndarray]:
        if not self.fit_quantiles:
            return super().predict_quantiles(X, quantiles=quantiles)

        X_pred = self._prepare_pred_frame(X)
        base = X_pred["ffill_mid_price"].to_numpy(dtype=np.float64)
        r_point = self._predict_log_return(X_pred)
        cat_values = X_pred["category_code"].to_numpy(dtype=np.int64)

        req_qs = [float(q) for q in quantiles]
        r_qs: dict[float, np.ndarray] = {q: r_point.copy() for q in req_qs}

        for cc in np.unique(cat_values):
            art = self._artifacts.get(int(cc))
            if art is None or not art.quantile_models:
                continue
            mask = cat_values == cc
            X_sub = X_pred.loc[mask]
            raw_q50 = art.quantile_models[0.5].predict(X_sub) if 0.5 in art.quantile_models else None

            for q in req_qs:
                qm = art.quantile_models.get(q)
                if qm is None:
                    continue
                raw_q = qm.predict(X_sub)
                if raw_q50 is not None:
                    r_qs[q][mask] = r_point[mask] + (raw_q - raw_q50)
                else:
                    r_qs[q][mask] = self.shrinkage * raw_q

        preds = {q: self._to_price(base, r_qs[q]) for q in req_qs}
        sorted_qs = sorted(preds.keys())
        if len(sorted_qs) > 1:
            stacked = np.vstack([preds[q] for q in sorted_qs])
            stacked = np.sort(stacked, axis=0)
            for idx, q in enumerate(sorted_qs):
                preds[q] = stacked[idx]
        return preds
