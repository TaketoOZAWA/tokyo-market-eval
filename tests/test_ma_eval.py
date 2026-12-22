"""Offline unit tests for causal moving-average baseline and trend-regime audit metrics."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.audit.cli import main as audit_main
from src.audit.ma_eval import (
    build_ma_evaluation,
    classify_trend_regime,
    compute_causal_ma_lookup,
)
from src.audit.store import append_forecast_log, extract_origin_contexts


def _build_panel() -> pd.DataFrame:
    dates = pd.date_range("2026-09-01", "2026-10-10", freq="D")
    rows = []
    # Uptrend item (price climbs from 100 -> 160), closed every Sunday
    for i, d in enumerate(dates):
        is_open = d.day_of_week != 6
        p = 100.0 + i * 1.5 if is_open else np.nan
        rows.append({
            "category": "fresh", "item": "キャベツ", "date": d,
            "is_market_open": is_open, "observed_mid_price": p,
            "observed_quantity_kg": 1000.0 if is_open else np.nan,
        })
    # Downtrend item (price drops from 200 -> 120)
    for i, d in enumerate(dates):
        is_open = d.day_of_week != 6
        p = 200.0 - i * 2.0 if is_open else np.nan
        rows.append({
            "category": "fresh", "item": "レタス", "date": d,
            "is_market_open": is_open, "observed_mid_price": p,
            "observed_quantity_kg": 800.0 if is_open else np.nan,
        })
    # Flat range item (constant 150)
    for d in dates:
        is_open = d.day_of_week != 6
        rows.append({
            "category": "fresh", "item": "だいこん", "date": d,
            "is_market_open": is_open, "observed_mid_price": 150.0 if is_open else np.nan,
            "observed_quantity_kg": 500.0 if is_open else np.nan,
        })
    return pd.DataFrame(rows)


def test_compute_causal_ma_lookup_is_point_in_time_and_skips_closed_days() -> None:
    panel = _build_panel()
    cutoff = date(2026, 10, 5)
    before = compute_causal_ma_lookup(panel)

    perturbed = panel.copy()
    perturbed.loc[pd.to_datetime(perturbed["date"]).dt.date > cutoff, "observed_mid_price"] = 99999.0
    after = compute_causal_ma_lookup(perturbed)

    for key, val in before.items():
        if key[2] <= cutoff:
            assert after[key] == val

    # Closed Sunday (2026-10-04) must carry Saturday's open_sma_5t unchanged
    sat = before[("fresh", "キャベツ", date(2026, 10, 3))]
    sun = before[("fresh", "キャベツ", date(2026, 10, 4))]
    assert sun["open_sma_5t"] == sat["open_sma_5t"]
    assert sun["open_sma_25t"] == sat["open_sma_25t"]
    assert sat["open_sma_5t"] is not None and sat["open_sma_25t"] is not None
    assert sat["open_sma_5t"] > sat["open_sma_25t"]


def test_classify_trend_regime() -> None:
    assert classify_trend_regime(110.0, 100.0) == "uptrend"
    assert classify_trend_regime(101.0, 100.0) == "range"
    assert classify_trend_regime(90.0, 100.0) == "downtrend"
    assert classify_trend_regime(None, 100.0) == "unknown"
    assert classify_trend_regime(100.0, 0.0) == "unknown"


def test_build_ma_evaluation_and_cli_rendering(tmp_path: Path) -> None:
    panel = _build_panel()
    evaluated = [
        {
            "status": "evaluated", "category": "fresh", "item": "キャベツ",
            "origin_date": "2026-10-05", "horizon_days": 1,
            "current_price": 151.0, "pred_price": 153.0, "actual_price": 152.5,
            "actual_qty_kg": 1000.0,
        },
        {
            "status": "evaluated", "category": "fresh", "item": "レタス",
            "origin_date": "2026-10-05", "horizon_days": 1,
            "current_price": 132.0, "pred_price": 127.0, "actual_price": 126.0,
            "actual_qty_kg": 800.0,
        },
        {
            "status": "evaluated", "category": "fresh", "item": "だいこん",
            "origin_date": "2026-10-05", "horizon_days": 1,
            "current_price": 150.0, "pred_price": 150.0, "actual_price": 150.0,
            "actual_qty_kg": 500.0,
        },
    ]
    res = build_ma_evaluation(evaluated, panel)
    assert res["best_ma_label"] == "cal_ema_2d"
    assert res["regime_pair"] == "open_sma_5t/open_sma_25t"
    h1 = res["by_horizon"]["1"]
    assert h1["n"] == 3
    assert h1["dir_acc"] == pytest.approx(1.0)
    assert h1["dir_acc_move_3pct"] == pytest.approx(1.0)
    assert h1["above_ma5t_acc"] == pytest.approx(1.0)
    assert h1["above_ma25t_acc"] == pytest.approx(1.0)
    assert h1["model_wmape"] < h1["best_ma_wmape"]
    assert set(res["by_trend_regime"].keys()) == {"uptrend", "range", "downtrend"}

    # End-to-end audit CLI renders MA evaluation section in MD & JSON
    db_path = tmp_path / "market.duckdb"
    conn = duckdb.connect(str(db_path))
    try:
        conn.register("_p", panel)
        conn.execute("CREATE TABLE market_daily_panel AS SELECT * FROM _p")
    finally:
        conn.close()

    fc_df = pd.DataFrame([
        {
            "run_id": "exp-007", "origin_date": "2026-10-05", "horizon_days": 1,
            "target_date": "2026-10-06", "category": "fresh", "item": "キャベツ",
            "current_price": 151.0, "pred_price": 153.0, "q10": 145.0, "q50": 153.0, "q90": 160.0,
            "expected_change_pct": 1.32, "days_since_last_trade": 0,
        }
    ])
    log_path = tmp_path / "forecasts" / "history.jsonl"
    ctx = extract_origin_contexts(panel, None, None, fc_df)
    append_forecast_log(log_path, fc_df, config_path=tmp_path / "cfg.yaml", contexts=ctx)
    out_json = tmp_path / "audit.json"
    out_md = tmp_path / "audit.md"
    audit_main(["--db", str(db_path), "--log-path", str(log_path), "--out-json", str(out_json), "--out-md", str(out_md)])

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert "ma_evaluation" in loaded
    assert loaded["ma_evaluation"]["by_horizon"]["1"]["n"] == 1
    md = out_md.read_text(encoding="utf-8")
    assert "移動平均観点での評価" in md
    assert "Best MA (EMA2d)" in md
    assert "uptrend" in md
