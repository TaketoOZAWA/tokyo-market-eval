"""Offline unit tests for forecast ledger logging, post-hoc scoring, and root-cause attribution."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.audit.cli import main as audit_main
from src.audit.diagnose import evaluate_forecast_records
from src.audit.store import append_forecast_log, extract_origin_contexts, load_forecast_log
from src.audit.summary import build_audit_summary
from src.models.catboost_ensemble import CategorySplitTriEnsembleModel


def _make_sample_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range("2026-10-01", "2026-10-20", freq="D")
    panel_rows = []
    origin_rows = []
    weather_rows = []

    for item in ("きゅうり", "トマト", "なす", "だいこん", "キャベツ"):
        for d in dates:
            is_open = d.date() != date(2026, 10, 18)
            qty = 1000.0 if is_open else np.nan
            price = 100.0 if is_open else np.nan
            if item == "きゅうり" and d.date() == date(2026, 10, 17):
                qty = 500.0
                price = 150.0
            if item == "トマト" and d.date() == date(2026, 10, 17):
                price = 140.0
            if item == "なす" and d.date() == date(2026, 10, 17):
                price = 135.0
            if item == "だいこん" and d.date() == date(2026, 10, 17):
                price = 130.0
            panel_rows.append(
                {
                    "category": "fresh",
                    "item": item,
                    "date": d,
                    "is_market_open": is_open,
                    "observed_mid_price": price,
                    "observed_quantity_kg": qty,
                }
            )
            if is_open:
                if item == "トマト":
                    orig_name = "高知" if d.date() <= date(2026, 10, 10) else "高知"
                elif item == "なす":
                    orig_name = "千葉" if d.date() <= date(2026, 10, 10) else "熊本"
                else:
                    orig_name = "千葉"
                origin_rows.append(
                    {"category": "fresh", "item": item, "date": d, "origin": orig_name, "n_rows": 10}
                )

    for origin in ("千葉", "高知", "熊本"):
        for d in dates:
            temp = 20.0
            precip = 1.0
            if origin == "高知" and d.date() > date(2026, 10, 10):
                temp = 12.0  # -8C weather shock
                precip = 12.0
            weather_rows.append(
                {
                    "origin": origin,
                    "date": d,
                    "temp_mean": temp,
                    "precip_sum": precip,
                    "sunshine_sec": 18000.0,
                }
            )

    return pd.DataFrame(panel_rows), pd.DataFrame(weather_rows), pd.DataFrame(origin_rows)


def _make_forecast_row(
    item: str,
    target_date: str,
    *,
    origin_date: str = "2026-10-10",
    pred_price: float = 100.0,
    q10: float = 90.0,
    q50: float = 100.0,
    q90: float = 110.0,
    run_id: str = "exp-007",
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "origin_date": origin_date,
        "horizon_days": (date.fromisoformat(target_date) - date.fromisoformat(origin_date)).days,
        "target_date": target_date,
        "category": "fresh",
        "item": item,
        "current_price": 100.0,
        "pred_price": pred_price,
        "q10": q10,
        "q50": q50,
        "q90": q90,
        "expected_change_pct": round((pred_price / 100.0 - 1.0) * 100.0, 2),
        "days_since_last_trade": 0,
    }


def test_tri_ensemble_predict_components() -> None:
    rng = np.random.default_rng(0)
    n = 120
    X = pd.DataFrame(
        {
            "category_code": np.zeros(n, dtype=int),
            "item_code": rng.integers(0, 2, size=n),
            "ffill_mid_price": rng.uniform(80.0, 200.0, size=n),
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
        }
    )
    y = X["ffill_mid_price"].to_numpy() * np.exp(0.05 * X["f1"].to_numpy() + rng.normal(0, 0.02, size=n))
    model = CategorySplitTriEnsembleModel(
        {
            "fit_quantiles": False,
            "min_category_samples": 20,
            "lgbm_params": {"n_estimators": 10, "min_child_samples": 5},
            "catboost_params": {"iterations": 15, "depth": 3},
        }
    )
    model.fit(X, y)
    comps = model.predict_components(X.iloc[:5])
    assert set(comps.keys()) == {"lgbm", "catboost", "ridge"}
    for arr in comps.values():
        assert arr.shape == (5,)
        assert np.all(np.isfinite(arr)) and np.all(arr > 0)


def test_extract_origin_contexts_point_in_time_invariant() -> None:
    panel_df, weather_df, origins_df = _make_sample_tables()
    fc_df = pd.DataFrame([_make_forecast_row("きゅうり", "2026-10-17")])
    before = extract_origin_contexts(panel_df, weather_df, origins_df, fc_df)

    # Perturb everything strictly after origin_date
    p_pert = panel_df.copy()
    p_pert.loc[p_pert["date"] > pd.Timestamp("2026-10-10"), "observed_quantity_kg"] = 999999.0
    p_pert.loc[p_pert["date"] > pd.Timestamp("2026-10-10"), "observed_mid_price"] = 9999.0
    w_pert = weather_df.copy()
    w_pert.loc[w_pert["date"] > pd.Timestamp("2026-10-10"), "temp_mean"] = -50.0
    o_pert = origins_df.copy()
    o_pert.loc[o_pert["date"] > pd.Timestamp("2026-10-10"), "n_rows"] = 9999

    after = extract_origin_contexts(p_pert, w_pert, o_pert, fc_df)
    assert before == after
    ctx = before[("2026-10-10", "fresh", "きゅうり")]
    assert ctx["qty_mean_28d"] == pytest.approx(1000.0)
    assert ctx["top_origins"] == {"千葉": 1.0}


def test_append_and_load_forecast_log_dedupes(tmp_path: Path) -> None:
    panel_df, weather_df, origins_df = _make_sample_tables()
    log_path = tmp_path / "forecasts" / "history.jsonl"
    df1 = pd.DataFrame([_make_forecast_row("きゅうり", "2026-10-17", pred_price=101.0)])
    df2 = pd.DataFrame([_make_forecast_row("きゅうり", "2026-10-17", pred_price=105.0)])
    ctx = extract_origin_contexts(panel_df, weather_df, origins_df, df1)
    append_forecast_log(log_path, df1, config_path=tmp_path / "cfg.yaml", contexts=ctx)
    append_forecast_log(log_path, df2, config_path=tmp_path / "cfg.yaml", contexts=ctx)

    all_rows = load_forecast_log(log_path, dedupe=False)
    deduped = load_forecast_log(log_path, dedupe=True)
    assert len(all_rows) == 2
    assert len(deduped) == 1
    assert deduped[0]["pred_price"] == pytest.approx(105.0)


def test_evaluate_records_causes_and_cli_outputs(tmp_path: Path) -> None:
    panel_df, weather_df, origins_df = _make_sample_tables()
    fc_df = pd.DataFrame(
        [
            _make_forecast_row("きゅうり", "2026-10-17"),  # supply_shock
            _make_forecast_row("トマト", "2026-10-17"),    # weather_shock
            _make_forecast_row("なす", "2026-10-17"),      # origin_shift
            _make_forecast_row("だいこん", "2026-10-17"),  # model_bias
            _make_forecast_row("キャベツ", "2026-10-18"),  # market_closed
            _make_forecast_row("キャベツ", "2026-10-25"),  # pending (> db_max_date 2026-10-20)
        ]
    )
    ctx = extract_origin_contexts(panel_df, weather_df, origins_df, fc_df)
    log_path = tmp_path / "forecasts" / "history.jsonl"
    comp_map = {
        ("2026-10-10", 7, "fresh", "だいこん"): {"lgbm": 128.0, "catboost": 100.0, "ridge": 99.0},
    }
    append_forecast_log(log_path, fc_df, config_path=tmp_path / "cfg.yaml", contexts=ctx, components_by_key=comp_map)

    records = load_forecast_log(log_path)
    evaluated = evaluate_forecast_records(
        records, panel_df, weather_df, origins_df, db_max_date=date(2026, 10, 20), error_threshold=0.15
    )
    by_key = {(r["item"], r["target_date"]): r for r in evaluated}
    assert by_key[("きゅうり", "2026-10-17")]["primary_cause"] == "supply_shock"
    assert by_key[("トマト", "2026-10-17")]["primary_cause"] == "weather_shock"
    assert by_key[("なす", "2026-10-17")]["primary_cause"] == "origin_shift"
    assert by_key[("だいこん", "2026-10-17")]["primary_cause"] == "model_bias"
    assert by_key[("キャベツ", "2026-10-18")]["status"] == "market_closed"
    assert by_key[("キャベツ", "2026-10-25")]["status"] == "pending"

    summary = build_audit_summary(evaluated, db_max_date=date(2026, 10, 20), error_threshold=0.15)
    assert summary["counts"]["n_evaluated"] == 4
    assert summary["counts"]["n_market_closed"] == 1
    assert summary["counts"]["n_pending"] == 1
    assert summary["by_horizon"]["7"]["component_wmape"]["lgbm"] is not None
    assert summary["recommendations"]

    # End-to-end CLI execution against a temp DuckDB
    db_path = tmp_path / "market.duckdb"
    conn = duckdb.connect(str(db_path))
    try:
        conn.register("_p", panel_df)
        conn.register("_w", weather_df)
        conn.register("_o", origins_df)
        conn.execute("CREATE TABLE market_daily_panel AS SELECT * FROM _p")
        conn.execute("CREATE TABLE weather_daily AS SELECT * FROM _w")
        conn.execute("CREATE TABLE item_daily_origins AS SELECT * FROM _o")
    finally:
        conn.close()

    out_json = tmp_path / "audit.json"
    out_md = tmp_path / "audit.md"
    audit_main(
        ["--db", str(db_path), "--log-path", str(log_path), "--out-json", str(out_json), "--out-md", str(out_md)]
    )
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["counts"]["n_evaluated"] == 4
    md = out_md.read_text(encoding="utf-8")
    assert "ライブ予測監査レポート" in md
    assert "supply_shock" in md
    assert "weather_shock" in md
    assert "origin_shift" in md
    assert "model_bias" in md
