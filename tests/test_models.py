"""Unit tests for forecasting models."""

from __future__ import annotations

import builtins
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import create_model
from src.models._common import compute_dynamic_shrinkage, fit_item_volatility_scales
from src.models.autogluon_model import AutoGluonPriceModel
from src.models.catboost_ensemble import CategorySplitTriEnsembleModel
from src.models.ensemble import CategorySplitEnsembleModel


def _make_model_data(
    n_cat0: int = 120,
    n_cat1: int = 120,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_cat0 + n_cat1
    cat_codes = np.concatenate([np.zeros(n_cat0, dtype=int), np.ones(n_cat1, dtype=int)])
    item_codes = np.concatenate(
        [rng.integers(0, 3, size=n_cat0), rng.integers(3, 5, size=n_cat1)]
    )
    base_price = np.where(cat_codes == 0, 200.0, 1500.0) + rng.normal(0, 10.0, size=n)
    feat_a = rng.normal(0, 1, size=n)
    feat_b = rng.normal(0, 1, size=n)
    X = pd.DataFrame(
        {
            "category_code": cat_codes,
            "item_code": item_codes,
            "ffill_mid_price": base_price,
            "price_ret_7d": feat_a * 0.05,
            "price_ratio_to_28d_mean": 1.0 + feat_b * 0.05,
            "all_nan_col": np.full(n, np.nan),
        }
    )
    log_ret = np.where(cat_codes == 0, 0.08 * feat_a - 0.04 * feat_b, 0.01 * feat_a)
    log_ret += rng.normal(0, 0.02, size=n)
    y = base_price * np.exp(log_ret)
    weights = np.where(cat_codes == 0, 10000.0, 500.0)
    return X, y, weights


def test_category_split_ensemble_fit_predict_and_quantiles() -> None:
    X, y, w = _make_model_data(n_cat0=120, n_cat1=120)
    model = create_model(
        {
            "type": "category_split_ensemble",
            "params": {"n_estimators": 30, "min_child_samples": 10},
            "small_category_params": {"n_estimators": 20, "min_child_samples": 10},
        }
    )
    assert isinstance(model, CategorySplitEnsembleModel)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y, sample_weight=w)
    imputer_warns = [wm for wm in caught if "Skipping features without any observed values" in str(wm.message)]
    assert not imputer_warns

    pred = model.predict(X)
    assert pred.shape == (len(X),)
    assert np.all(np.isfinite(pred))
    assert np.all(pred > 0)

    q_preds = model.predict_quantiles(X, quantiles=(0.1, 0.5, 0.9))
    assert set(q_preds.keys()) == {0.1, 0.5, 0.9}
    assert np.all(q_preds[0.1] <= q_preds[0.5])
    assert np.all(q_preds[0.5] <= q_preds[0.9])


def test_category_split_ensemble_small_category_fallback() -> None:
    X, y, w = _make_model_data(n_cat0=120, n_cat1=10)
    model = CategorySplitEnsembleModel(
        {
            "min_category_samples": 50,
            "params": {"n_estimators": 20, "min_child_samples": 10},
        }
    )
    model.fit(X, y, sample_weight=w)
    pred = model.predict(X)
    cat1_mask = X["category_code"].to_numpy() == 1
    np.testing.assert_allclose(pred[cat1_mask], X.loc[cat1_mask, "ffill_mid_price"].to_numpy())


def test_category_split_ensemble_determinism() -> None:
    X, y, w = _make_model_data(n_cat0=100, n_cat1=100)
    cfg = {
        "params": {"n_estimators": 25, "min_child_samples": 10, "random_state": 42},
        "small_category_params": {"n_estimators": 15, "min_child_samples": 10},
    }
    m1 = CategorySplitEnsembleModel(cfg).fit(X, y, sample_weight=w)
    m2 = CategorySplitEnsembleModel(cfg).fit(X, y, sample_weight=w)
    np.testing.assert_allclose(m1.predict(X), m2.predict(X))
    q1 = m1.predict_quantiles(X)
    q2 = m2.predict_quantiles(X)
    for q in (0.1, 0.5, 0.9):
        np.testing.assert_allclose(q1[q], q2[q])


def test_tri_ensemble_fit_predict_quantiles_and_no_artifacts() -> None:
    X, y, w = _make_model_data(n_cat0=120, n_cat1=120)
    model = create_model(
        {
            "type": "category_split_tri_ensemble",
            "lgbm_params": {"n_estimators": 25, "min_child_samples": 10},
            "small_lgbm_params": {"n_estimators": 15, "min_child_samples": 10},
            "catboost_params": {"iterations": 25, "depth": 3},
            "small_catboost_params": {"iterations": 15, "depth": 3},
        }
    )
    assert isinstance(model, CategorySplitTriEnsembleModel)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y, sample_weight=w)
    imputer_warns = [wm for wm in caught if "Skipping features without any observed values" in str(wm.message)]
    assert not imputer_warns
    assert not Path("catboost_info").exists()

    pred = model.predict(X)
    assert pred.shape == (len(X),)
    assert np.all(np.isfinite(pred))
    assert np.all(pred > 0)

    q_preds = model.predict_quantiles(X, quantiles=(0.1, 0.5, 0.9))
    assert set(q_preds.keys()) == {0.1, 0.5, 0.9}
    assert np.all(q_preds[0.1] <= q_preds[0.5])
    assert np.all(q_preds[0.5] <= q_preds[0.9])


def test_tri_ensemble_fallback_and_determinism() -> None:
    X_fb, y_fb, w_fb = _make_model_data(n_cat0=120, n_cat1=10)
    cfg = {
        "min_category_samples": 50,
        "lgbm_params": {"n_estimators": 20, "min_child_samples": 10, "random_state": 42},
        "small_lgbm_params": {"n_estimators": 15, "min_child_samples": 10},
        "catboost_params": {"iterations": 20, "depth": 3, "random_seed": 42},
        "small_catboost_params": {"iterations": 15, "depth": 3},
    }
    m_fb = CategorySplitTriEnsembleModel(cfg).fit(X_fb, y_fb, sample_weight=w_fb)
    pred_fb = m_fb.predict(X_fb)
    cat1_mask = X_fb["category_code"].to_numpy() == 1
    np.testing.assert_allclose(pred_fb[cat1_mask], X_fb.loc[cat1_mask, "ffill_mid_price"].to_numpy())

    X, y, w = _make_model_data(n_cat0=100, n_cat1=100)
    m1 = CategorySplitTriEnsembleModel(cfg).fit(X, y, sample_weight=w)
    m2 = CategorySplitTriEnsembleModel(cfg).fit(X, y, sample_weight=w)
    np.testing.assert_allclose(m1.predict(X), m2.predict(X))


def test_volatility_scales_and_dynamic_shrinkage_helpers() -> None:
    X = pd.DataFrame({"item_code": [0] * 20 + [1] * 20})
    y_log = np.concatenate([np.full(20, 0.008), np.full(20, 0.15)])
    scale_map, default_s = fit_item_volatility_scales(X, y_log, mode="mad")
    assert scale_map[0] < scale_map[1]
    assert default_s > scale_map[0]

    lam = compute_dynamic_shrinkage(
        np.array([scale_map[0], scale_map[1]]),
        max_shrinkage=0.85,
        noise_scale=0.02,
    )
    assert 0.0 < lam[0] < lam[1] <= 0.85
    assert lam[0] < 0.20
    assert lam[1] > 0.80


def test_tri_ensemble_volatility_scaling_and_dynamic_shrinkage() -> None:
    X, y, w = _make_model_data(n_cat0=150, n_cat1=150)
    # Make category 1 much lower volatility than category 0
    base = X["ffill_mid_price"].to_numpy()
    cat1_mask = X["category_code"].to_numpy() == 1
    y = np.where(cat1_mask, base * np.exp(0.005 * np.sin(np.arange(len(y)))), y)

    cfg = {
        "volatility_scaling": True,
        "volatility_scale_mode": "mad",
        "dynamic_shrinkage": True,
        "shrinkage": 0.85,
        "shrinkage_noise_scale": 0.02,
        "lgbm_params": {"n_estimators": 25, "min_child_samples": 10, "random_state": 42},
        "small_lgbm_params": {"n_estimators": 15, "min_child_samples": 10},
        "catboost_params": {
            "loss_function": "Huber:delta=1.0",
            "iterations": 25,
            "depth": 3,
            "random_seed": 42,
        },
        "small_catboost_params": {"iterations": 15, "depth": 3},
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m1 = CategorySplitTriEnsembleModel(cfg).fit(X, y, sample_weight=w)
    assert not [wm for wm in caught if "Skipping features without any observed values" in str(wm.message)]
    assert not Path("catboost_info").exists()

    p1 = m1.predict(X)
    assert np.all(np.isfinite(p1)) and np.all(p1 > 0)
    q1 = m1.predict_quantiles(X, quantiles=(0.1, 0.5, 0.9))
    assert np.all(q1[0.1] <= q1[0.5]) and np.all(q1[0.5] <= q1[0.9])

    rel_width = (q1[0.9] - q1[0.1]) / base
    assert float(np.mean(rel_width[cat1_mask])) < float(np.mean(rel_width[~cat1_mask]))

    m2 = CategorySplitTriEnsembleModel(cfg).fit(X, y, sample_weight=w)
    np.testing.assert_allclose(p1, m2.predict(X))


def test_autogluon_adapter_factory_split_and_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = create_model({"type": "autogluon", "val_fraction": 0.15, "embargo_fraction": 0.05})
    assert isinstance(model, AutoGluonPriceModel)

    df = pd.DataFrame({"x": np.arange(100)})
    tr, val, emb = model._chronological_split(df)
    assert len(tr) + emb + len(val) == 100
    assert emb == 5 and len(val) == 15
    assert tr.index.max() < val.index.min()

    real_import = builtins.__import__

    def _block_autogluon(name: str, *args, **kwargs):
        if name.startswith("autogluon"):
            raise ImportError("mocked missing autogluon")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_autogluon)
    X, y, _ = _make_model_data(n_cat0=40, n_cat1=40)
    with pytest.raises(ImportError, match="automl"):
        model.fit(X, y)
