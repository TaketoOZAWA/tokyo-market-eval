"""Shared artifact definitions and per-category fitting helpers for tri-ensemble."""

from __future__ import annotations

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

from src.models._common import valid_numeric_columns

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
class TriCategoryArtifacts:
    """Fitted sub-models and feature metadata for one category."""

    lgbm_model: lgb.LGBMRegressor
    catboost_model: CatBoostRegressor
    ridge_pipe: Pipeline | None
    feature_cols: list[str]
    valid_num_cols: list[str]
    lgbm_weight: float
    catboost_weight: float
    ridge_weight: float
    quantile_models: dict[float, lgb.LGBMRegressor]


def fit_category_artifacts(
    X_sub: pd.DataFrame,
    y_sub: np.ndarray,
    w_sub: np.ndarray,
    *,
    feature_cols: list[str],
    cat_cols: list[str],
    lgbm_params: dict[str, Any],
    small_lgbm_params: dict[str, Any],
    catboost_params: dict[str, Any],
    small_catboost_params: dict[str, Any],
    lgbm_weight: float,
    catboost_weight: float,
    ridge_weight: float,
    ridge_alpha: float,
    small_category_threshold: int,
    fit_quantiles: bool,
    quantiles: tuple[float, ...],
) -> TriCategoryArtifacts:
    """Fit LightGBM, CatBoost, Ridge, and optional quantile models for one category."""
    n_sub = len(X_sub)
    num_cols_all = [c for c in feature_cols if c not in cat_cols]
    X_sel = X_sub[feature_cols]

    lgb_p = dict(lgbm_params)
    cb_p = dict(catboost_params)
    if n_sub < small_category_threshold:
        lgb_p.update(small_lgbm_params)
        cb_p.update(small_catboost_params)
    # Never write catboost_info/ artifacts into the repository
    cb_p["allow_writing_files"] = False
    cb_p["verbose"] = False

    lgbm_model = lgb.LGBMRegressor(**lgb_p)
    lgbm_model.fit(X_sel, y_sub, sample_weight=w_sub, categorical_feature=cat_cols or "auto")

    cb_model = CatBoostRegressor(**cb_p)
    cb_model.fit(X_sel, y_sub, sample_weight=w_sub, cat_features=cat_cols or None)

    num_cols = valid_numeric_columns(X_sel, num_cols_all)
    ridge_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=ridge_alpha)),
        ]
    )
    ridge_pipe.fit(X_sel[num_cols], y_sub, ridge__sample_weight=w_sub)

    q_models: dict[float, lgb.LGBMRegressor] = {}
    if fit_quantiles:
        for q in quantiles:
            q_params = dict(lgb_p, objective="quantile", alpha=q)
            qm = lgb.LGBMRegressor(**q_params)
            qm.fit(X_sel, y_sub, sample_weight=w_sub, categorical_feature=cat_cols or "auto")
            q_models[q] = qm

    w_sum = lgbm_weight + catboost_weight + ridge_weight
    wl, wc, wr = lgbm_weight / w_sum, catboost_weight / w_sum, ridge_weight / w_sum

    return TriCategoryArtifacts(
        lgbm_model=lgbm_model,
        catboost_model=cb_model,
        ridge_pipe=ridge_pipe,
        feature_cols=list(feature_cols),
        valid_num_cols=num_cols,
        lgbm_weight=wl,
        catboost_weight=wc,
        ridge_weight=wr,
        quantile_models=q_models,
    )
