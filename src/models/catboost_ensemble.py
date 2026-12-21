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
    compute_turnover_weights,
    enforce_non_crossing_quantiles,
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
        cat_values = X_fit["category_code"].to_numpy(dtype=np.int64)

        self._artifacts = {}
        for cc in np.unique(cat_values):
            mask = cat_values == cc
            n_sub = int(mask.sum())
            if n_sub < self.min_category_samples:
                continue

            X_sub = X_fit.loc[mask]
            y_sub = y_log[mask]
            w_sub = normalize_weights(turn_w[mask])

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

    def _predict_log_return(self, X_pred: pd.DataFrame) -> np.ndarray:
        r_point = np.zeros(len(X_pred), dtype=np.float64)
        cat_values = X_pred["category_code"].to_numpy(dtype=np.int64)
        w_sum = self.lgbm_weight + self.catboost_weight + self.ridge_weight
        wl = self.lgbm_weight / w_sum
        wc = self.catboost_weight / w_sum
        wr = self.ridge_weight / w_sum

        for cc in np.unique(cat_values):
            art = self._artifacts.get(int(cc))
            if art is None:
                continue
            mask = cat_values == cc
            X_sub = X_pred.loc[mask]
            r_lgbm = art.lgbm_model.predict(X_sub)
            r_cb = art.catboost_model.predict(X_sub)
            r_ridge = art.ridge_pipe.predict(X_sub[art.valid_num_cols])
            r_point[mask] = self.shrinkage * (wl * r_lgbm + wc * r_cb + wr * r_ridge)
        return r_point

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_pred = self._prepare_frame(X, select_cols=True)
        base = X_pred["ffill_mid_price"].to_numpy(dtype=np.float64)
        return to_price(base, self._predict_log_return(X_pred), log_clip=self.log_clip)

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
                r_qs[q][mask] = (
                    r_point[mask] + (raw_q - raw_q50) if raw_q50 is not None else self.shrinkage * raw_q
                )

        preds = {q: to_price(base, r_qs[q], log_clip=self.log_clip) for q in req_qs}
        return enforce_non_crossing_quantiles(preds)
