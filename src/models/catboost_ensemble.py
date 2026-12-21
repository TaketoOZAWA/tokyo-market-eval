"""Category-split 3-way ensemble blending LightGBM, CatBoost, and Ridge."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models._common import (
    compute_dynamic_shrinkage,
    compute_turnover_weights,
    enforce_non_crossing_quantiles,
    fit_item_volatility_scales,
    lookup_item_scales,
    normalize_weights,
    to_log_return,
    to_price,
    valid_numeric_columns,
)
from src.models.base import BaseModel
from src.models.ensemble import DEFAULT_ENSEMBLE_LGBM_PARAMS, DEFAULT_SMALL_CATEGORY_PARAMS

DEFAULT_CATBOOST_PARAMS: dict[str, Any] = {
    "loss_function": "Huber:delta=0.15",
    "iterations": 300,
    "learning_rate": 0.035,
    "depth": 5,
    "l2_leaf_reg": 15.0,
    "one_hot_max_size": 32,
    "subsample": 0.8,
    "rsm": 0.65,
    "random_seed": 42,
    "thread_count": 4,
    "allow_writing_files": False,
    "verbose": False,
}

DEFAULT_SMALL_CATBOOST_PARAMS: dict[str, Any] = {
    "iterations": 150,
    "depth": 4,
    "l2_leaf_reg": 25.0,
}


@dataclass
class _TriCategoryArtifacts:
    lgbm_model: lgb.LGBMRegressor
    catboost_model: CatBoostRegressor
    ridge_pipe: Pipeline
    valid_num_cols: list[str]
    quantile_models: dict[float, lgb.LGBMRegressor]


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
        self._artifacts: dict[int, _TriCategoryArtifacts] = {}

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
        turn_w = compute_turnover_weights(
            X_fit, sample_weight, clip_min=self.weight_clip_min, clip_max=self.weight_clip_max
        )
        if self.volatility_scaling or self.dynamic_shrinkage:
            self._item_scale_map, self._default_scale = fit_item_volatility_scales(
                X_fit, y_log, mode=self.volatility_scale_mode, floor=self.volatility_floor
            )
        if self.volatility_scaling:
            sig_tr = lookup_item_scales(X_fit, self._item_scale_map, self._default_scale)
            target_tr = np.clip(y_log / sig_tr, -self.z_clip, self.z_clip)
            weight_tr = turn_w * sig_tr
        else:
            target_tr = y_log
            weight_tr = turn_w
        cat_values = X_fit["category_code"].to_numpy(dtype=np.int64)

        self._artifacts = {}
        for cc in np.unique(cat_values):
            mask = cat_values == cc
            n_sub = int(mask.sum())
            if n_sub < self.min_category_samples:
                continue

            X_sub = X_fit.loc[mask]
            y_sub = target_tr[mask]
            w_sub = normalize_weights(weight_tr[mask])

            lgb_p = dict(self.lgbm_params)
            cb_p = dict(self.catboost_params)
            if n_sub < self.small_category_threshold:
                lgb_p.update(self.small_lgbm_params)
                cb_p.update(self.small_catboost_params)
            # Never write catboost_info/ artifacts into the repository
            cb_p["allow_writing_files"] = False
            cb_p["verbose"] = False

            lgbm_model = lgb.LGBMRegressor(**lgb_p)
            lgbm_model.fit(X_sub, y_sub, sample_weight=w_sub, categorical_feature=cat_cols or "auto")

            cb_model = CatBoostRegressor(**cb_p)
            cb_model.fit(X_sub, y_sub, sample_weight=w_sub, cat_features=cat_cols or None)

            num_cols = valid_numeric_columns(X_sub, self._num_cols)
            ridge_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=self.ridge_alpha)),
                ]
            )
            ridge_pipe.fit(X_sub[num_cols], y_sub, ridge__sample_weight=w_sub)

            q_models: dict[float, lgb.LGBMRegressor] = {}
            if self.fit_quantiles:
                for q in self.quantiles:
                    q_params = dict(lgb_p, objective="quantile", alpha=q)
                    qm = lgb.LGBMRegressor(**q_params)
                    qm.fit(X_sub, y_sub, sample_weight=w_sub, categorical_feature=cat_cols or "auto")
                    q_models[q] = qm

            self._artifacts[int(cc)] = _TriCategoryArtifacts(
                lgbm_model=lgbm_model,
                catboost_model=cb_model,
                ridge_pipe=ridge_pipe,
                valid_num_cols=num_cols,
                quantile_models=q_models,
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
        w_sum = self.lgbm_weight + self.catboost_weight + self.ridge_weight
        wl, wc, wr = self.lgbm_weight / w_sum, self.catboost_weight / w_sum, self.ridge_weight / w_sum
        sig_vec = self._scale_vector(X_pred)
        shrink_vec = self._shrinkage_vector(X_pred)

        for cc in np.unique(cat_values):
            art = self._artifacts.get(int(cc))
            if art is None:
                continue
            mask = cat_values == cc
            X_sub = X_pred.loc[mask]
            raw_blend = (
                wl * art.lgbm_model.predict(X_sub)
                + wc * art.catboost_model.predict(X_sub)
                + wr * art.ridge_pipe.predict(X_sub[art.valid_num_cols])
            )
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
        r_ridge = np.zeros(len(X_pred), dtype=np.float64)
        for cc in np.unique(cat_values):
            art = self._artifacts.get(int(cc))
            if art is None:
                continue
            mask = cat_values == cc
            X_sub = X_pred.loc[mask]
            mult = shrink_vec[mask] * sig_vec[mask]
            r_lgbm[mask] = mult * art.lgbm_model.predict(X_sub)
            r_cb[mask] = mult * art.catboost_model.predict(X_sub)
            r_ridge[mask] = mult * art.ridge_pipe.predict(X_sub[art.valid_num_cols])
        return {
            "lgbm": to_price(base, r_lgbm, log_clip=self.log_clip),
            "catboost": to_price(base, r_cb, log_clip=self.log_clip),
            "ridge": to_price(base, r_ridge, log_clip=self.log_clip),
        }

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
            X_sub = X_pred.loc[mask]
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
