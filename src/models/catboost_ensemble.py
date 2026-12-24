"""Category-split 3-way ensemble blending LightGBM, CatBoost, and Ridge."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.models._common import (
    compute_dynamic_shrinkage,
    compute_turnover_weights,
    enforce_non_crossing_quantiles,
    fit_item_volatility_scales,
    lookup_item_scales,
    normalize_weights,
    to_log_return,
    to_price,
)
from src.models._tri_helpers import (
    DEFAULT_CATBOOST_PARAMS,
    DEFAULT_SMALL_CATBOOST_PARAMS,
    TriCategoryArtifacts,
    fit_category_artifacts,
    resolve_category_overrides,
)
from src.models.base import BaseModel
from src.models.ensemble import DEFAULT_ENSEMBLE_LGBM_PARAMS, DEFAULT_SMALL_CATEGORY_PARAMS

__all__ = [
    "CategorySplitTriEnsembleModel",
    "DEFAULT_CATBOOST_PARAMS",
    "DEFAULT_SMALL_CATBOOST_PARAMS",
]


class CategorySplitTriEnsembleModel(BaseModel):
    """Per-category ensemble blending LightGBM, CatBoost (Huber), and Ridge."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = dict(config or {})
        self.lgbm_weight = float(cfg.get("lgbm_weight", 0.35))
        self.catboost_weight = float(cfg.get("catboost_weight", 0.35))
        self.ridge_weight = float(cfg.get("ridge_weight", 0.30))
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
        self.volatility_scaling = bool(cfg.get("volatility_scaling", False))
        self.volatility_scale_mode = str(cfg.get("volatility_scale_mode", "mad"))
        self.volatility_floor = float(cfg.get("volatility_floor", 0.005))
        self.z_clip = float(cfg.get("z_clip", 6.0))
        self.dynamic_shrinkage = bool(cfg.get("dynamic_shrinkage", False))
        self.shrinkage_noise_scale = float(cfg.get("shrinkage_noise_scale", 0.02))
        self.per_category_turnover_weights = bool(cfg.get("per_category_turnover_weights", False))
        self.category_overrides = resolve_category_overrides(cfg.get("category_overrides"))

        self.lgbm_params = dict(DEFAULT_ENSEMBLE_LGBM_PARAMS)
        self.lgbm_params.update(cfg.get("lgbm_params", {}))
        self.small_lgbm_params = dict(DEFAULT_SMALL_CATEGORY_PARAMS)
        self.small_lgbm_params.update(cfg.get("small_lgbm_params", {}))

        self.catboost_params = dict(DEFAULT_CATBOOST_PARAMS)
        self.catboost_params.update(cfg.get("catboost_params", {}))
        self.small_catboost_params = dict(DEFAULT_SMALL_CATBOOST_PARAMS)
        self.small_catboost_params.update(cfg.get("small_catboost_params", {}))

        self._feature_cols: list[str] = []
        self._num_cols: list[str] = []
        self._item_scale_map: dict[int, float] = {}
        self._default_scale: float = 1.0
        self._artifacts: dict[int, TriCategoryArtifacts] = {}

    def _select_cat_features(self, X: pd.DataFrame) -> list[str]:
        return [c for c in self.categorical_cols if c in X.columns]

    def _prepare_frame(self, X: pd.DataFrame, *, select_cols: bool) -> pd.DataFrame:
        out = X[self._feature_cols].copy() if select_cols else X.copy()
        for c in self._select_cat_features(out):
            out[c] = out[c].astype(int)
        return out

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> CategorySplitTriEnsembleModel:
        self._feature_cols = list(X.columns)
        cat_cols = self._select_cat_features(X)
        self._num_cols = [c for c in self._feature_cols if c not in cat_cols]

        X_fit = self._prepare_frame(X, select_cols=False)
        y_log = to_log_return(X_fit, y, log_clip=self.log_clip)
        global_turn_w = (
            None
            if self.per_category_turnover_weights
            else compute_turnover_weights(
                X_fit, sample_weight, clip_min=self.weight_clip_min, clip_max=self.weight_clip_max
            )
        )
        if self.volatility_scaling or self.dynamic_shrinkage:
            self._item_scale_map, self._default_scale = fit_item_volatility_scales(
                X_fit, y_log, mode=self.volatility_scale_mode, floor=self.volatility_floor
            )
        if self.volatility_scaling:
            sig_tr = lookup_item_scales(X_fit, self._item_scale_map, self._default_scale)
            target_tr = np.clip(y_log / sig_tr, -self.z_clip, self.z_clip)
        else:
            sig_tr = None
            target_tr = y_log
        cat_values = X_fit["category_code"].to_numpy(dtype=np.int64)
        raw_sw = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

        self._artifacts = {}
        for cc in np.unique(cat_values):
            mask = cat_values == cc
            if int(mask.sum()) < self.min_category_samples:
                continue
            X_sub = X_fit.loc[mask]
            y_sub = target_tr[mask]
            if self.per_category_turnover_weights:
                sw_sub = None if raw_sw is None else raw_sw[mask]
                turn_sub = compute_turnover_weights(
                    X_sub, sw_sub, clip_min=self.weight_clip_min, clip_max=self.weight_clip_max
                )
            else:
                turn_sub = global_turn_w[mask]
            w_sub = normalize_weights(turn_sub * sig_tr[mask] if sig_tr is not None else turn_sub)
            self._artifacts[int(cc)] = fit_category_artifacts(
                X_sub,
                y_sub,
                w_sub,
                feature_cols=self._feature_cols,
                cat_cols=cat_cols,
                lgbm_params=self.lgbm_params,
                small_lgbm_params=self.small_lgbm_params,
                catboost_params=self.catboost_params,
                small_catboost_params=self.small_catboost_params,
                lgbm_weight=self.lgbm_weight,
                catboost_weight=self.catboost_weight,
                ridge_weight=self.ridge_weight,
                ridge_alpha=self.ridge_alpha,
                small_category_threshold=self.small_category_threshold,
                fit_quantiles=self.fit_quantiles,
                quantiles=self.quantiles,
                override=self.category_overrides.get(int(cc)),
            )

        return self

    def _scale_vector(self, X_pred: pd.DataFrame) -> np.ndarray:
        if self.volatility_scaling:
            return lookup_item_scales(X_pred, self._item_scale_map, self._default_scale)
        return np.ones(len(X_pred), dtype=np.float64)

    def _shrinkage_vector(self, X_pred: pd.DataFrame) -> np.ndarray:
        if self.dynamic_shrinkage:
            scales = lookup_item_scales(X_pred, self._item_scale_map, self._default_scale)
            return compute_dynamic_shrinkage(
                scales, max_shrinkage=self.shrinkage, noise_scale=self.shrinkage_noise_scale
            )
        return np.full(len(X_pred), self.shrinkage, dtype=np.float64)

    def _predict_log_return(self, X_pred: pd.DataFrame) -> np.ndarray:
        r_point = np.zeros(len(X_pred), dtype=np.float64)
        cat_values = X_pred["category_code"].to_numpy(dtype=np.int64)
        sig_vec = self._scale_vector(X_pred)
        shrink_vec = self._shrinkage_vector(X_pred)

        for cc in np.unique(cat_values):
            art = self._artifacts.get(int(cc))
            if art is None:
                continue
            mask = cat_values == cc
            X_sub = X_pred.loc[mask, art.feature_cols]
            raw_blend = art.lgbm_weight * art.lgbm_model.predict(X_sub) + art.catboost_weight * art.catboost_model.predict(X_sub)
            if art.ridge_pipe is not None and art.ridge_weight > 0.0:
                raw_blend = raw_blend + art.ridge_weight * art.ridge_pipe.predict(X_sub[art.valid_num_cols])
            r_point[mask] = shrink_vec[mask] * sig_vec[mask] * raw_blend
        return r_point

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_pred = self._prepare_frame(X, select_cols=True)
        base = X_pred["ffill_mid_price"].to_numpy(dtype=np.float64)
        return to_price(base, self._predict_log_return(X_pred), log_clip=self.log_clip)

    def predict_components(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        X_pred = self._prepare_frame(X, select_cols=True)
        base = X_pred["ffill_mid_price"].to_numpy(dtype=np.float64)
        sig_vec = self._scale_vector(X_pred)
        shrink_vec = self._shrinkage_vector(X_pred)
        cat_values = X_pred["category_code"].to_numpy(dtype=np.int64)
        r_lgbm = np.zeros(len(X_pred), dtype=np.float64)
        r_cb = np.zeros(len(X_pred), dtype=np.float64)
        r_ridge = np.full(len(X_pred), np.nan, dtype=np.float64)
        has_ridge = False
        for cc in np.unique(cat_values):
            art = self._artifacts.get(int(cc))
            if art is None:
                continue
            mask = cat_values == cc
            X_sub = X_pred.loc[mask, art.feature_cols]
            mult = shrink_vec[mask] * sig_vec[mask]
            r_lgbm[mask] = mult * art.lgbm_model.predict(X_sub)
            r_cb[mask] = mult * art.catboost_model.predict(X_sub)
            if art.ridge_pipe is not None:
                has_ridge = True
                r_ridge[mask] = mult * art.ridge_pipe.predict(X_sub[art.valid_num_cols])
        components: dict[str, np.ndarray] = {
            "lgbm": to_price(base, r_lgbm, log_clip=self.log_clip),
            "catboost": to_price(base, r_cb, log_clip=self.log_clip),
        }
        if has_ridge:
            ridge_price = np.full(len(X_pred), np.nan, dtype=np.float64)
            finite = np.isfinite(r_ridge)
            if finite.any():
                ridge_price[finite] = to_price(base[finite], r_ridge[finite], log_clip=self.log_clip)
            components["ridge"] = ridge_price
        return components

    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    ) -> dict[float, np.ndarray]:
        if not self.fit_quantiles:
            return super().predict_quantiles(X, quantiles=quantiles)

        X_pred = self._prepare_frame(X, select_cols=True)
        base = X_pred["ffill_mid_price"].to_numpy(dtype=np.float64)
        r_point = self._predict_log_return(X_pred)
        sig_vec = self._scale_vector(X_pred)
        shrink_vec = self._shrinkage_vector(X_pred)
        cat_values = X_pred["category_code"].to_numpy(dtype=np.int64)

        req_qs = [float(q) for q in quantiles]
        r_qs: dict[float, np.ndarray] = {q: r_point.copy() for q in req_qs}

        for cc in np.unique(cat_values):
            art = self._artifacts.get(int(cc))
            if art is None or not art.quantile_models:
                continue
            mask = cat_values == cc
            X_sub = X_pred.loc[mask, art.feature_cols]
            raw_q50 = art.quantile_models[0.5].predict(X_sub) if 0.5 in art.quantile_models else None
            for q in req_qs:
                qm = art.quantile_models.get(q)
                if qm is None:
                    continue
                raw_q = qm.predict(X_sub)
                if raw_q50 is not None:
                    r_qs[q][mask] = r_point[mask] + sig_vec[mask] * (raw_q - raw_q50)
                else:
                    r_qs[q][mask] = shrink_vec[mask] * sig_vec[mask] * raw_q

        preds = {q: to_price(base, r_qs[q], log_clip=self.log_clip) for q in req_qs}
        return enforce_non_crossing_quantiles(preds)
