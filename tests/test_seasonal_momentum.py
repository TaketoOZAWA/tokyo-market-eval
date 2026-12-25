"""Unit and causality tests for P2 seasonal and short-momentum features."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from eval.leak_check import check_feature_causality_perturbation
from src.audit.provenance import summarize_horizon_trace
from src.features.base import build_features
from src.features.price_calendar import build_price_calendar_features


def _make_long_panel(n_days: int = 420, start: str = "2024-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.date_range(start, periods=n_days, freq="D")
    rows = []
    for cat, item, base in (("fresh", "だいこん", 150.0), ("fish", "まだい", 1200.0)):
        prices = np.clip(base + np.cumsum(rng.normal(0.0, base * 0.015, size=n_days)), base * 0.4, base * 2.5)
        last_open_p = prices[0]
        stale = 0
        for i, d in enumerate(dates):
            is_open = d.day_of_week != 6
            if is_open:
                last_open_p = float(prices[i])
                stale = 0
            else:
                stale += 1
            rows.append(
                {
                    "category": cat,
                    "item": item,
                    "date": d,
                    "is_market_open": is_open,
                    "observed_mid_price": last_open_p if is_open else np.nan,
                    "observed_high_price": last_open_p * 1.1 if is_open else np.nan,
                    "observed_low_price": last_open_p * 0.9 if is_open else np.nan,
                    "observed_quantity_kg": 5000.0 if is_open else np.nan,
                    "ffill_mid_price": last_open_p,
                    "ffill_high_price": last_open_p * 1.1,
                    "ffill_low_price": last_open_p * 0.9,
                    "ffill_quantity_kg": 5000.0,
                    "days_since_last_trade": stale,
                    "n_markets": 5 if is_open else 0,
                    "n_origins": 2 if is_open else 0,
                }
            )
    return pd.DataFrame(rows)


def test_default_flags_keep_exact_legacy_feature_columns() -> None:
    panel = _make_long_panel(n_days=40)
    _, cols_default = build_price_calendar_features(panel, horizon=7)
    _, cols_base = build_features(panel, None, None, {"use_weather": False}, horizon=7)
    assert cols_default == cols_base
    for new_col in (
        "price_yoy_fwd_log_ret",
        "is_pre_new_year",
        "is_post_new_year",
        "price_log_ret_1d",
        "price_log_ret_3d",
        "price_ema2_log_gap",
        "open_sma5_25_log_ratio",
    ):
        assert new_col not in cols_default


def test_yoy_seasonal_features_dormancy_mask_and_boundaries() -> None:
    panel = _make_long_panel(n_days=400, start="2024-01-01")
    # Set deterministic prices on fresh item: idx 0 -> 100, idx 7 -> 110
    fresh_mask = panel["category"] == "fresh"
    fresh_idx = panel.index[fresh_mask]
    panel.loc[fresh_idx, "ffill_mid_price"] = 100.0
    panel.loc[fresh_idx, "days_since_last_trade"] = 0
    panel.loc[fresh_idx[7], "ffill_mid_price"] = 110.0

    # Mark idx 10 as dormant (25 days) so idx 374 (shift 364 = 10) must be masked NaN
    panel.loc[fresh_idx[10], "days_since_last_trade"] = 25

    feats, cols = build_price_calendar_features(
        panel, horizon=7, use_yoy_seasonal_features=True, yoy_dormancy_days=21
    )
    assert {"price_yoy_fwd_log_ret", "is_pre_new_year", "is_post_new_year"}.issubset(cols)

    f_fresh = feats.loc[feats["category"] == "fresh"].reset_index(drop=True)
    assert np.isnan(f_fresh.loc[363, "price_yoy_fwd_log_ret"])
    assert f_fresh.loc[364, "price_yoy_fwd_log_ret"] == pytest.approx(np.log(110.0 / 100.0))
    assert np.isnan(f_fresh.loc[374, "price_yoy_fwd_log_ret"])  # s_start=25 >= 21
    assert np.isnan(f_fresh.loc[367, "price_yoy_fwd_log_ret"])  # s_end=25 >= 21

    # Check New-Year split boundaries for target_date = date + 7d
    t_dt = pd.to_datetime(f_fresh["date"]) + np.timedelta64(7, "D")
    pre_dates = t_dt[f_fresh["is_pre_new_year"] == 1]
    post_dates = t_dt[f_fresh["is_post_new_year"] == 1]
    assert ((pre_dates.dt.month == 12) & (pre_dates.dt.day >= 20) & (pre_dates.dt.day <= 30)).all()
    assert ((post_dates.dt.month == 1) & (post_dates.dt.day >= 5) & (post_dates.dt.day <= 12)).all()
    assert not ((f_fresh["is_pre_new_year"] == 1) & (f_fresh["is_post_new_year"] == 1)).any()

    # Safety: horizon >= 364 leaves price_yoy_fwd_log_ret strictly NaN
    feats_long_h, _ = build_price_calendar_features(
        panel, horizon=364, use_yoy_seasonal_features=True
    )
    assert feats_long_h["price_yoy_fwd_log_ret"].isna().all()


def test_short_momentum_and_open_day_sma_across_closed_days() -> None:
    dates = pd.date_range("2025-01-01", periods=6, freq="D")
    # Closed on day 3 (2025-01-04)
    is_open = [True, True, True, False, True, True]
    prices = [100.0, 110.0, 121.0, 121.0, 133.1, 140.0]
    df = pd.DataFrame(
        {
            "category": ["fresh"] * 6,
            "item": ["キャベツ"] * 6,
            "date": dates,
            "is_market_open": is_open,
            "ffill_mid_price": prices,
            "ffill_high_price": [p * 1.1 for p in prices],
            "ffill_low_price": [p * 0.9 for p in prices],
            "ffill_quantity_kg": [1000.0] * 6,
            "days_since_last_trade": [0, 0, 0, 1, 0, 0],
            "n_markets": [5, 5, 5, 0, 5, 5],
            "n_origins": [2, 2, 2, 0, 2, 2],
        }
    )
    feats, cols = build_price_calendar_features(df, horizon=7, use_short_momentum_features=True)
    assert {"price_log_ret_1d", "price_log_ret_3d", "price_ema2_log_gap", "open_sma5_25_log_ratio"}.issubset(cols)
    assert feats.loc[1, "price_log_ret_1d"] == pytest.approx(np.log(110.0 / 100.0))
    assert feats.loc[3, "price_log_ret_1d"] == pytest.approx(0.0)
    assert feats.loc[4, "price_log_ret_3d"] == pytest.approx(np.log(133.1 / 110.0))
    # Closed day inherits previous open-day SMA ratio without shifting by closed duplicate
    assert feats.loc[3, "open_sma5_25_log_ratio"] == pytest.approx(feats.loc[2, "open_sma5_25_log_ratio"])
    # EMA-2 at day 1: ema0=100, ema1=(2/3)*110+(1/3)*100 = 106.6667
    expected_ema1 = (2.0 / 3.0) * 110.0 + (1.0 / 3.0) * 100.0
    assert feats.loc[1, "price_ema2_log_gap"] == pytest.approx(np.log(110.0 / expected_ema1))


def test_clip_price_ratios_bounds_extremes() -> None:
    panel = _make_long_panel(n_days=400, start="2024-01-01")
    fresh_idx = panel.index[panel["category"] == "fresh"]
    panel.loc[fresh_idx[50], ["ffill_mid_price", "ffill_high_price", "ffill_low_price"]] = [100.0, 80.0, 120.0]  # negative spread
    panel.loc[fresh_idx[380], "ffill_mid_price"] = 5000.0  # huge jump

    feats, _ = build_price_calendar_features(panel, horizon=7, clip_price_ratios=True)
    assert feats["price_spread_ratio"].dropna().between(0.0, 5.0).all()
    for col in ("price_ret_7d", "price_ret_14d", "price_ret_28d"):
        assert feats[col].dropna().between(-0.95, 5.0).all()
    assert feats["price_yoy_ratio"].dropna().between(0.1, 10.0).all()


def test_p2_features_pass_causality_perturbation_and_warmup_filter() -> None:
    panel = _make_long_panel(n_days=420, start="2024-01-01")
    fcfg = {
        "use_weather": False,
        "use_yoy_seasonal_features": True,
        "use_short_momentum_features": True,
        "clip_price_ratios": True,
    }
    ok, info = check_feature_causality_perturbation(
        panel, None, None, build_features, fcfg, horizon=7, cutoff_date="2025-01-20"
    )
    assert ok, f"Causality perturbation failed: {info}"

    # Verify provenance warmup exemption matches price_lag_364d / price_yoy_ratio
    feat_cols = ["price_yoy_fwd_log_ret", "price_ema2_log_gap"]
    train_df = pd.DataFrame(
        {
            "origin_date": pd.date_range("2025-01-01", periods=10, freq="D"),
            "target_date": pd.date_range("2025-01-08", periods=10, freq="D"),
            "price_yoy_fwd_log_ret": [None] * 3 + [0.05] * 7,
            "price_ema2_log_gap": [None] * 3 + [0.01] * 7,
        }
    )
    latest_df = pd.DataFrame({"price_yoy_fwd_log_ret": [None], "price_ema2_log_gap": [0.01]})
    pred_df = pd.DataFrame({"pred_price": [100.0], "q10": [90.0], "q50": [100.0], "q90": [110.0]})
    trace = summarize_horizon_trace(
        7, feat_cols, train_df, latest_df, pred_df,
        feature_sec=0.1, fit_sec=0.2, predict_sec=0.05, as_of=date(2025, 1, 20), model_type="lgbm",
    )
    assert trace["high_nan_features"] == ["price_ema2_log_gap"]
    assert trace["latest_nan_features"] == ["price_yoy_fwd_log_ret"]
