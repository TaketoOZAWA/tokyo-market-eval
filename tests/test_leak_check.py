"""Unit tests for automated look-ahead bias detection."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from eval.leak_check import (
    check_feature_causality_perturbation,
    check_fold_embargo,
    check_forbidden_columns,
    run_all_leak_checks,
)
from eval.split import WalkForwardFold, generate_walk_forward_folds
from src.features import build_features


def _make_synthetic_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=120, freq="D")
    panel_rows = []
    origin_rows = []
    for item, base_p in (("だいこん", 150.0), ("キャベツ", 180.0)):
        prices = base_p + np.cumsum(rng.normal(0, 2.0, size=len(dates)))
        prices = np.clip(prices, 50.0, 500.0)
        for i, d in enumerate(dates):
            is_open = d.day_of_week != 6  # Sundays closed
            obs_p = float(prices[i]) if is_open else np.nan
            obs_q = float(10000 + rng.normal(0, 500)) if is_open else np.nan
            panel_rows.append(
                {
                    "category": "fresh",
                    "item": item,
                    "date": d,
                    "is_market_open": is_open,
                    "observed_mid_price": obs_p,
                    "observed_high_price": obs_p * 1.1 if is_open else np.nan,
                    "observed_low_price": obs_p * 0.9 if is_open else np.nan,
                    "observed_quantity_kg": obs_q,
                    "n_markets": 5 if is_open else 0,
                    "n_origins": 2 if is_open else 0,
                }
            )
            if is_open:
                origin_rows.append(
                    {"category": "fresh", "item": item, "date": d, "origin": "千葉", "n_rows": 4}
                )
                origin_rows.append(
                    {"category": "fresh", "item": item, "date": d, "origin": "東京", "n_rows": 1}
                )

    panel_df = pd.DataFrame(panel_rows)
    for col, src in (
        ("ffill_mid_price", "observed_mid_price"),
        ("ffill_high_price", "observed_high_price"),
        ("ffill_low_price", "observed_low_price"),
        ("ffill_quantity_kg", "observed_quantity_kg"),
    ):
        panel_df[col] = panel_df.groupby(["category", "item"])[src].ffill()
    panel_df["days_since_last_trade"] = (
        panel_df.groupby(["category", "item"])["is_market_open"]
        .transform(lambda s: (~s).cumsum() - (~s).cumsum().where(s).ffill().fillna(0))
        .astype(int)
    )

    weather_rows = []
    for origin, temp_offset in (("千葉", 1.0), ("東京", 0.0)):
        for d in dates:
            weather_rows.append(
                {
                    "origin": origin,
                    "date": d,
                    "temp_max": 18.0 + temp_offset + float(rng.normal(0, 2.0)),
                    "temp_min": 8.0 + temp_offset + float(rng.normal(0, 2.0)),
                    "temp_mean": 13.0 + temp_offset + float(rng.normal(0, 2.0)),
                    "precip_sum": float(max(0.0, rng.normal(2.0, 5.0))),
                    "sunshine_sec": float(max(0.0, rng.normal(20000, 5000))),
                    "wind_max": float(max(1.0, rng.normal(12.0, 4.0))),
                }
            )
    weather_df = pd.DataFrame(weather_rows)
    origins_df = pd.DataFrame(origin_rows)
    return panel_df, weather_df, origins_df


def test_build_features_passes_all_leak_checks_with_and_without_weather() -> None:
    panel_df, weather_df, origins_df = _make_synthetic_data()
    cutoff = date(2023, 3, 15)
    horizon = 7

    for use_weather in (False, True):
        cfg = {"use_weather": use_weather, "weather_origin_window_days": 28}
        feats, feat_cols = build_features(panel_df, weather_df, origins_df, cfg, horizon)
        sup = feats[["category", "item", "date"]].copy()
        sup["origin_date"] = pd.to_datetime(sup["date"])
        sup["target_date"] = sup["origin_date"] + np.timedelta64(horizon, "D")
        sup["target_price"] = 150.0
        folds = generate_walk_forward_folds(
            date(2023, 1, 1),
            date(2023, 4, 20),
            horizon=horizon,
            min_train_days=60,
            test_window_days=14,
            step_days=14,
        )
        res = run_all_leak_checks(
            panel_df=panel_df,
            weather_df=weather_df,
            origins_df=origins_df,
            feature_fn=build_features,
            feature_config=cfg,
            feature_cols=feat_cols,
            supervised_df=sup,
            folds=folds,
            horizon=horizon,
            cutoff_date=cutoff,
        )
        assert res.passed, f"Unexpected leak check failure (use_weather={use_weather}): {res.errors}"


def test_perturbation_check_catches_leaky_features() -> None:
    panel_df, weather_df, origins_df = _make_synthetic_data()

    def leaky_shift_fn(p, w, o, cfg, h):
        feats, cols = build_features(p, w, o, cfg, h)
        feats["evil_future_price"] = feats.groupby(["category", "item"])["ffill_mid_price"].shift(-1)
        feats["evil_global_mean"] = feats["ffill_mid_price"].mean()
        return feats, cols + ["evil_future_price", "evil_global_mean"]

    ok, info = check_feature_causality_perturbation(
        panel_df,
        weather_df,
        origins_df,
        leaky_shift_fn,
        {"use_weather": True},
        horizon=7,
        cutoff_date=date(2023, 3, 15),
    )
    assert not ok
    assert "evil_future_price" in info["failing_columns"]
    assert "evil_global_mean" in info["failing_columns"]


def test_forbidden_and_embargo_checks_catch_violations() -> None:
    ok, info = check_forbidden_columns(["ffill_mid_price", "target_price"])
    assert not ok
    assert "target_price" in info["forbidden_found"]

    # Construct a fold violating horizon embargo (train_max_origin + 7 > test_start)
    bad_fold = WalkForwardFold(
        fold_id=0,
        train_start=date(2023, 1, 1),
        train_max_origin=date(2023, 3, 10),
        test_start=date(2023, 3, 12),
        test_end=date(2023, 3, 25),
        horizon=7,
    )
    dates = pd.date_range("2023-01-01", "2023-03-25", freq="D")
    sup = pd.DataFrame(
        {
            "category": "fresh",
            "item": "だいこん",
            "origin_date": dates,
            "target_date": dates + np.timedelta64(7, "D"),
            "target_price": 150.0,
        }
    )
    ok, info = check_fold_embargo([bad_fold], sup)
    assert not ok
    assert any("violates embargo" in v for v in info["violations"])
