"""Shared artifact definitions and per-category fitting helpers for tri-ensemble."""

from __future__ import annotations

from collections.abc import Mapping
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

from src.features.price_calendar import CATEGORY_CODE_MAP
from src.models._common import valid_numeric_columns

PROTECTED_CORE_COLS = frozenset({"category_code", "item_code", "ffill_mid_price"})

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


def resolve_category_overrides(
    raw_overrides: Mapping[Any, Any] | None,
) -> dict[int, dict[str, Any]]:
    """Normalize category_overrides keys (name or int/numeric str) to category_code ints."""
    if not raw_overrides:
        return {}
    resolved: dict[int, dict[str, Any]] = {}
    for raw_key, raw_val in raw_overrides.items():
        if isinstance(raw_key, bool):
            raise ValueError(f"Invalid category_overrides key: {raw_key!r}")
        if isinstance(raw_key, int):
            code = raw_key
        else:
            key_str = str(raw_key).strip()
            if key_str in CATEGORY_CODE_MAP:
                code = CATEGORY_CODE_MAP[key_str]
            elif key_str.isdigit():
                code = int(key_str)
            else:
                raise ValueError(
                    f"Unknown category name in category_overrides: {raw_key!r}. "
                    f"Expected one of {sorted(CATEGORY_CODE_MAP)} or an integer category_code."
                )
        resolved[code] = dict(raw_val or {})
    return resolved


def select_category_features(
    feature_cols: list[str],
    override: Mapping[str, Any] | None,
) -> list[str]:
    """Drop excluded features/prefixes for a category while preserving core columns."""
    if not override:
        return list(feature_cols)
    drop_prefixes = tuple(str(p) for p in override.get("drop_feature_prefixes", ()))
    drop_exact = {str(c) for c in override.get("drop_features", ())}
    selected = [
        c
        for c in feature_cols
        if c in PROTECTED_CORE_COLS
        or (c not in drop_exact and not (drop_prefixes and c.startswith(drop_prefixes)))
    ]
    return selected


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
    override: Mapping[str, Any] | None = None,
) -> TriCategoryArtifacts:
    """Fit LightGBM, CatBoost, optional Ridge, and optional quantile models for one category."""
    ov = override or {}
    cat_feat_cols = select_category_features(feature_cols, ov)
    eff_cat_cols = [c for c in cat_cols if c in cat_feat_cols]
    num_cols_all = [c for c in cat_feat_cols if c not in eff_cat_cols]
    X_sel = X_sub[cat_feat_cols]
    n_sub = len(X_sub)

    lgb_p = dict(lgbm_params)
    lgb_p.update(ov.get("lgbm_params", {}))
    small_lgb_p = dict(small_lgbm_params)
    small_lgb_p.update(ov.get("small_lgbm_params", {}))

    cb_p = dict(catboost_params)
    cb_p.update(ov.get("catboost_params", {}))
    small_cb_p = dict(small_catboost_params)
    small_cb_p.update(ov.get("small_catboost_params", {}))

    if n_sub < small_category_threshold:
        lgb_p.update(small_lgb_p)
        cb_p.update(small_cb_p)
    # Never write catboost_info/ artifacts into the repository
    cb_p["allow_writing_files"] = False
    cb_p["verbose"] = False

    eff_lgbm_w = float(ov.get("lgbm_weight", lgbm_weight))
    eff_cb_w = float(ov.get("catboost_weight", catboost_weight))
    eff_ridge_w = float(ov.get("ridge_weight", ridge_weight))
    eff_ridge_alpha = float(ov.get("ridge_alpha", ridge_alpha))

    lgbm_model = lgb.LGBMRegressor(**lgb_p)
    lgbm_model.fit(X_sel, y_sub, sample_weight=w_sub, categorical_feature=eff_cat_cols or "auto")

    cb_model = CatBoostRegressor(**cb_p)
    cb_model.fit(X_sel, y_sub, sample_weight=w_sub, cat_features=eff_cat_cols or None)

    num_cols = valid_numeric_columns(X_sel, num_cols_all)
    ridge_pipe: Pipeline | None = None
    if eff_ridge_w > 0.0 and num_cols:
        ridge_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=eff_ridge_alpha)),
            ]
        )
        ridge_pipe.fit(X_sel[num_cols], y_sub, ridge__sample_weight=w_sub)
    else:
        eff_ridge_w = 0.0

    q_models: dict[float, lgb.LGBMRegressor] = {}
    if fit_quantiles:
        for q in quantiles:
            q_params = dict(lgb_p, objective="quantile", alpha=q)
            qm = lgb.LGBMRegressor(**q_params)
            qm.fit(X_sel, y_sub, sample_weight=w_sub, categorical_feature=eff_cat_cols or "auto")
            q_models[q] = qm

    w_sum = eff_lgbm_w + eff_cb_w + eff_ridge_w
    if w_sum <= 0.0:
        raise ValueError("Ensemble weights must sum to a positive value.")
    wl, wc, wr = eff_lgbm_w / w_sum, eff_cb_w / w_sum, eff_ridge_w / w_sum

    return TriCategoryArtifacts(
        lgbm_model=lgbm_model,
        catboost_model=cb_model,
        ridge_pipe=ridge_pipe,
        feature_cols=cat_feat_cols,
        valid_num_cols=num_cols,
        lgbm_weight=wl,
        catboost_weight=wc,
        ridge_weight=wr,
        quantile_models=q_models,
    )
