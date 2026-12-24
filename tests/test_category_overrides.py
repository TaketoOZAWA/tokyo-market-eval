"""Unit tests for canonical category codes, category_overrides, and per-category weights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.price_calendar import CATEGORY_CODE_MAP, build_price_calendar_features
from src.models._tri_helpers import resolve_category_overrides, select_category_features
from src.models.catboost_ensemble import CategorySplitTriEnsembleModel


def _make_panel(categories: list[str]) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=5, freq="D")
    rows = []
    for cat in categories:
        for d in dates:
            rows.append(
                {
                    "category": cat,
                    "item": "だいこん" if cat == "fresh" else "まだい",
                    "date": d,
                    "is_market_open": True,
                    "observed_mid_price": 200.0,
                    "observed_high_price": 220.0,
                    "observed_low_price": 180.0,
                    "observed_quantity_kg": 1000.0,
                    "ffill_mid_price": 200.0,
                    "ffill_high_price": 220.0,
                    "ffill_low_price": 180.0,
                    "ffill_quantity_kg": 1000.0,
                    "days_since_last_trade": 0,
                    "n_markets": 5,
                    "n_origins": 2,
                }
            )
    return pd.DataFrame(rows)


def _make_weather_model_data(seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_cat = 140
    cat_codes = np.concatenate([np.zeros(n_cat, dtype=int), np.ones(n_cat, dtype=int)])
    item_codes = np.concatenate([rng.integers(0, 3, size=n_cat), rng.integers(3, 6, size=n_cat)])
    base_price = np.where(cat_codes == 0, 2000.0, 200.0) + rng.normal(0, 10.0, size=2 * n_cat)
    w_temp = rng.normal(15.0, 5.0, size=2 * n_cat)
    p_ret = rng.normal(0.0, 0.05, size=2 * n_cat)
    X = pd.DataFrame(
        {
            "category_code": cat_codes,
            "item_code": item_codes,
            "ffill_mid_price": base_price,
            "price_ret_7d": p_ret,
            "w_temp_mean_7d": w_temp,
            "w_precip_sum_7d": np.abs(rng.normal(10.0, 5.0, size=2 * n_cat)),
        }
    )
    log_ret = np.where(cat_codes == 1, 0.015 * (w_temp - 15.0) - 0.5 * p_ret, -0.3 * p_ret)
    log_ret += rng.normal(0, 0.01, size=2 * n_cat)
    y = base_price * np.exp(log_ret)
    qty = np.where(cat_codes == 0, 20000.0, 1000.0)
    return X, y, qty


def test_canonical_category_code_map_single_category() -> None:
    fresh_feats, _ = build_price_calendar_features(_make_panel(["fresh"]), horizon=7)
    fish_feats, _ = build_price_calendar_features(_make_panel(["fish"]), horizon=7)
    both_feats, _ = build_price_calendar_features(_make_panel(["fish", "fresh"]), horizon=7)

    assert set(fresh_feats["category_code"].unique()) == {CATEGORY_CODE_MAP["fresh"]} == {1}
    assert set(fish_feats["category_code"].unique()) == {CATEGORY_CODE_MAP["fish"]} == {0}
    assert both_feats.groupby("category")["category_code"].first().to_dict() == {"fish": 0, "fresh": 1}


def test_resolve_overrides_and_protect_core_cols() -> None:
    ov = resolve_category_overrides({"fish": {"drop_feature_prefixes": ["w_"]}, "fresh": {"x": 1}})
    assert set(ov.keys()) == {0, 1}
    with pytest.raises(ValueError, match="Unknown category name"):
        resolve_category_overrides({"meat": {}})

    cols = ["category_code", "item_code", "ffill_mid_price", "price_ret_7d", "w_temp_mean_7d"]
    kept = select_category_features(
        cols, {"drop_feature_prefixes": ["w_"], "drop_features": ["ffill_mid_price", "item_code"]}
    )
    assert kept == ["category_code", "item_code", "ffill_mid_price", "price_ret_7d"]


def test_ridge_weight_zero_skips_ridge_fit_and_components() -> None:
    X, y, w = _make_weather_model_data()
    model = CategorySplitTriEnsembleModel(
        {
            "lgbm_weight": 0.5,
            "catboost_weight": 0.5,
            "ridge_weight": 0.0,
            "lgbm_params": {"n_estimators": 20, "min_child_samples": 10},
            "small_lgbm_params": {"n_estimators": 15, "min_child_samples": 10},
            "catboost_params": {"iterations": 20, "depth": 3},
            "small_catboost_params": {"iterations": 15, "depth": 3},
        }
    ).fit(X, y, sample_weight=w)

    assert model._artifacts[0].ridge_pipe is None
    assert model._artifacts[1].ridge_pipe is None

    pred = model.predict(X)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0)
    comps = model.predict_components(X)
    assert set(comps.keys()) == {"lgbm", "catboost"}
    q_preds = model.predict_quantiles(X, quantiles=(0.1, 0.5, 0.9))
    assert np.all(q_preds[0.1] <= q_preds[0.5]) and np.all(q_preds[0.5] <= q_preds[0.9])


def test_category_overrides_drop_fish_weather_and_tune_fresh_ohe() -> None:
    X, y, w = _make_weather_model_data()
    model = CategorySplitTriEnsembleModel(
        {
            "lgbm_weight": 0.5,
            "catboost_weight": 0.5,
            "ridge_weight": 0.0,
            "lgbm_params": {"n_estimators": 25, "min_child_samples": 10, "random_state": 42},
            "small_lgbm_params": {"n_estimators": 20, "min_child_samples": 10},
            "catboost_params": {"iterations": 25, "depth": 3, "one_hot_max_size": 32, "random_seed": 42},
            "small_catboost_params": {"iterations": 20, "depth": 3},
            "category_overrides": {
                "fish": {"drop_feature_prefixes": ["w_"]},
                "fresh": {"catboost_params": {"one_hot_max_size": 128}},
            },
        }
    ).fit(X, y, sample_weight=w)

    assert "w_temp_mean_7d" not in model._artifacts[0].feature_cols
    assert "w_precip_sum_7d" not in model._artifacts[0].feature_cols
    assert "w_temp_mean_7d" in model._artifacts[1].feature_cols
    assert model._artifacts[0].catboost_model.get_param("one_hot_max_size") == 32
    assert model._artifacts[1].catboost_model.get_param("one_hot_max_size") == 128

    base_pred = model.predict(X)
    X_pert = X.copy()
    X_pert["w_temp_mean_7d"] = X_pert["w_temp_mean_7d"] + 50.0
    X_pert["w_precip_sum_7d"] = X_pert["w_precip_sum_7d"] + 500.0
    pert_pred = model.predict(X_pert)

    fish_mask = X["category_code"].to_numpy() == 0
    fresh_mask = X["category_code"].to_numpy() == 1
    np.testing.assert_array_equal(base_pred[fish_mask], pert_pred[fish_mask])
    assert not np.allclose(base_pred[fresh_mask], pert_pred[fresh_mask])


def test_per_category_turnover_weights_avoids_cross_category_clipping() -> None:
    X, y, w = _make_weather_model_data()
    base_cfg = {
        "lgbm_weight": 0.5,
        "catboost_weight": 0.5,
        "ridge_weight": 0.0,
        "lgbm_params": {"n_estimators": 20, "min_child_samples": 10, "random_state": 42},
        "small_lgbm_params": {"n_estimators": 15, "min_child_samples": 10},
        "catboost_params": {"iterations": 20, "depth": 3, "random_seed": 42},
        "small_catboost_params": {"iterations": 15, "depth": 3},
    }
    m_global_1 = CategorySplitTriEnsembleModel(dict(base_cfg, per_category_turnover_weights=False)).fit(X, y, sample_weight=w)
    m_global_2 = CategorySplitTriEnsembleModel(dict(base_cfg)).fit(X, y, sample_weight=w)
    np.testing.assert_allclose(m_global_1.predict(X), m_global_2.predict(X))

    m_per_cat = CategorySplitTriEnsembleModel(dict(base_cfg, per_category_turnover_weights=True)).fit(X, y, sample_weight=w)
    p_per_cat = m_per_cat.predict(X)
    assert np.all(np.isfinite(p_per_cat)) and np.all(p_per_cat > 0)
    # Also verify partial Ridge override returns NaN for ridge-disabled category rows
    m_partial = CategorySplitTriEnsembleModel(
        dict(base_cfg, ridge_weight=0.2, category_overrides={"fish": {"ridge_weight": 0.0}})
    ).fit(X, y, sample_weight=w)
    comps = m_partial.predict_components(X)
    assert "ridge" in comps
    assert np.all(np.isnan(comps["ridge"][X["category_code"].to_numpy() == 0]))
    assert np.all(np.isfinite(comps["ridge"][X["category_code"].to_numpy() == 1]))
