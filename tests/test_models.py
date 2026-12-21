"""Unit tests for forecasting models."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.models import create_model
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

    # Category 1 had < 50 training rows so it must fall back to persistence (ffill_mid_price)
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
