"""Regression tests for closed-day n_markets / n_origins Train/Serve Skew."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
import yaml

from src.features.price_calendar import build_price_calendar_features
from src.ingest.fetch_market import (
    build_normalized_tables,
    normalize_price_csv,
    normalize_quantity_csv,
)
from src.predict import generate_forecasts


def test_price_calendar_causally_ffills_market_and_origin_counts() -> None:
    # Day 0: closed before first open -> 0.0
    # Day 1: open with n_markets=9, n_origins=6
    # Day 2: closed with raw 0, 0 -> must forward-fill to 9, 6
    # Day 3: open with legitimate n_origins=0 -> must keep 0 (not overwritten)
    # Day 4: closed after day 3 -> must forward-fill to 8, 0
    # Day 5: future row mutated later -> must never affect days 0..4
    base_df = pd.DataFrame(
        [
            {"category": "fresh", "item": "はくさい", "date": "2026-12-20", "is_market_open": False, "ffill_mid_price": np.nan, "ffill_high_price": np.nan, "ffill_low_price": np.nan, "ffill_quantity_kg": np.nan, "days_since_last_trade": np.nan, "n_markets": 0, "n_origins": 0},
            {"category": "fresh", "item": "はくさい", "date": "2026-12-21", "is_market_open": True, "ffill_mid_price": 100.0, "ffill_high_price": 110.0, "ffill_low_price": 90.0, "ffill_quantity_kg": 1000.0, "days_since_last_trade": 0, "n_markets": 9, "n_origins": 6},
            {"category": "fresh", "item": "はくさい", "date": "2026-12-22", "is_market_open": False, "ffill_mid_price": 100.0, "ffill_high_price": 110.0, "ffill_low_price": 90.0, "ffill_quantity_kg": 1000.0, "days_since_last_trade": 1, "n_markets": 0, "n_origins": 0},
            {"category": "fresh", "item": "はくさい", "date": "2026-12-23", "is_market_open": True, "ffill_mid_price": 102.0, "ffill_high_price": 112.0, "ffill_low_price": 92.0, "ffill_quantity_kg": 1100.0, "days_since_last_trade": 0, "n_markets": 8, "n_origins": 0},
            {"category": "fresh", "item": "はくさい", "date": "2026-12-24", "is_market_open": False, "ffill_mid_price": 102.0, "ffill_high_price": 112.0, "ffill_low_price": 92.0, "ffill_quantity_kg": 1100.0, "days_since_last_trade": 1, "n_markets": 0, "n_origins": 0},
            {"category": "fresh", "item": "はくさい", "date": "2026-12-25", "is_market_open": True, "ffill_mid_price": 105.0, "ffill_high_price": 115.0, "ffill_low_price": 95.0, "ffill_quantity_kg": 1200.0, "days_since_last_trade": 0, "n_markets": 7, "n_origins": 4},
        ]
    )

    feats, feat_cols = build_price_calendar_features(base_df, horizon=7)
    assert "is_market_open" not in feat_cols
    np.testing.assert_allclose(feats["n_markets"].to_numpy(), [0.0, 9.0, 9.0, 8.0, 8.0, 7.0])
    np.testing.assert_allclose(feats["n_origins"].to_numpy(), [0.0, 6.0, 6.0, 0.0, 0.0, 4.0])

    # Perturb future row (2026-12-25) and confirm strict causality on 2026-12-20..24
    mut_df = base_df.copy()
    mut_df.loc[5, ["is_market_open", "n_markets", "n_origins"]] = [False, 99, 88]
    feats_mut, _ = build_price_calendar_features(mut_df, horizon=7)
    np.testing.assert_allclose(feats["n_markets"].to_numpy()[:5], feats_mut["n_markets"].to_numpy()[:5])
    np.testing.assert_allclose(feats["n_origins"].to_numpy()[:5], feats_mut["n_origins"].to_numpy()[:5])


def test_market_panel_persists_causal_ffill_counts(tmp_path: Path) -> None:
    price_csv = tmp_path / "fresh_price.csv"
    price_csv.write_text(
        "\ufeff分類,市場,青果市場ID,日付,種別,品名,販売方法,品種,産地,単位,高値(円),中値(円),安値(円)\n"
        "青果,豊洲,Sei_K1,2024-04-01,野菜,だいこん,相対,,千葉,10,1900,1600,1400\n"
        "青果,豊洲,Sei_K1,2024-04-01,野菜,だいこん,相対,,茨城,10,1850,1550,1350\n"
        "青果,大田,Sei_K2,2024-04-01,野菜,だいこん,相対,,神奈川,10,2000,1700,1500\n"
        "青果,豊洲,Sei_K1,2024-04-03,野菜,だいこん,相対,,千葉,10,2100,1800,1600\n",
        encoding="utf-8",
    )
    qty_csv = tmp_path / "fresh_qty.csv"
    qty_csv.write_text(
        "\ufeff分類,市場,青果市場ID,日付,種別,品名,販売方法,卸売数量(kg)\n"
        "青果,豊洲,Sei_K1,2024-04-01,野菜,だいこん,相対,1000\n"
        "青果,大田,Sei_K2,2024-04-01,野菜,だいこん,相対,800\n"
        "青果,豊洲,Sei_K1,2024-04-03,野菜,だいこん,相対,1200\n",
        encoding="utf-8",
    )

    conn = duckdb.connect(":memory:")
    try:
        normalize_price_csv(conn, price_csv, "fresh")
        normalize_quantity_csv(conn, qty_csv, "fresh")
        build_normalized_tables(conn)

        rows = conn.execute(
            """
            SELECT date, is_market_open, n_markets, n_origins, ffill_n_markets, ffill_n_origins
            FROM market_daily_panel
            WHERE category = 'fresh' AND item = 'だいこん'
            ORDER BY date
            """
        ).fetchall()
        assert rows == [
            (date(2024, 4, 1), True, 2, 3, 2, 3),
            (date(2024, 4, 2), False, 0, 0, 2, 3),
            (date(2024, 4, 3), True, 1, 1, 1, 1),
        ]
    finally:
        conn.close()


def test_closed_day_tri_ensemble_forecast_avoids_downward_skew(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_days = 120
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    # Make final day (day 119) a closed day while day 118 is open
    panel_rows = []
    for item, base_p in (("はくさい", 100.0), ("キャベツ", 120.0)):
        prices = np.clip(base_p + np.cumsum(rng.normal(0, 1.5, size=n_days)), 60.0, 250.0)
        for i, d in enumerate(dates):
            is_open = (d.day_of_week != 6) and (i < n_days - 1)
            obs_p = float(prices[i]) if is_open else np.nan
            obs_q = float(10000.0 + rng.normal(0, 400.0)) if is_open else np.nan
            panel_rows.append(
                {
                    "category": "fresh",
                    "item": item,
                    "date": d.date(),
                    "is_market_open": is_open,
                    "observed_mid_price": obs_p,
                    "observed_high_price": obs_p * 1.15 if is_open else np.nan,
                    "observed_low_price": obs_p * 0.85 if is_open else np.nan,
                    "observed_quantity_kg": obs_q,
                    "n_markets": 9 if is_open else 0,
                    "n_origins": 6 if is_open else 0,
                }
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

    feats, _ = build_price_calendar_features(panel_df, horizon=7)
    last_open_d = dates[-2]
    closed_d = dates[-1]
    for item in ("はくさい", "キャベツ"):
        sub = feats.loc[feats["item"] == item].set_index("date")
        assert sub.loc[closed_d, "n_markets"] == sub.loc[last_open_d, "n_markets"] == 9.0
        assert sub.loc[closed_d, "n_origins"] == sub.loc[last_open_d, "n_origins"] == 6.0

    db_path = tmp_path / "market.duckdb"
    conn = duckdb.connect(str(db_path))
    try:
        conn.register("_panel", panel_df)
        conn.execute("CREATE TABLE market_daily_panel AS SELECT * FROM _panel")
    finally:
        conn.close()

    cfg_path = tmp_path / "tri.yaml"
    cfg = {
        "run_id": "test-tri-skew",
        "db_path": str(db_path),
        "horizons": [7],
        "data": {"items": ["はくさい", "キャベツ"]},
        "features": {"use_weather": False},
        "model": {
            "type": "category_split_tri_ensemble",
            "lgbm_weight": 0.35,
            "catboost_weight": 0.35,
            "ridge_weight": 0.30,
            "ridge_alpha": 100.0,
            "lgbm_params": {"n_estimators": 20, "min_child_samples": 10, "random_state": 42, "verbosity": -1},
            "catboost_params": {"iterations": 20, "depth": 4, "random_seed": 42, "allow_writing_files": False, "verbose": False},
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    p_open = generate_forecasts(cfg_path, db_path=db_path, as_of=last_open_d.date(), horizons=[7])
    p_closed = generate_forecasts(cfg_path, db_path=db_path, as_of=closed_d.date(), horizons=[7])
    merged = p_open[["item", "pred_price"]].merge(
        p_closed[["item", "pred_price"]], on="item", suffixes=("_open", "_closed")
    )
    rel_diff = merged["pred_price_closed"] / merged["pred_price_open"] - 1.0
    # Without causal ffill on n_markets=9/n_origins=6, StandardScaler+Ridge would spike massively
    assert (rel_diff.abs() < 0.015).all(), f"Unexpected closed-day skew: {rel_diff.tolist()}"
    assert pytest.approx(0.0, abs=0.015) == float(rel_diff.mean())
