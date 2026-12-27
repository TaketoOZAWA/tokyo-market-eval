"""Offline unit tests for DuckDB forecast ledger, migration, archiving, and indexed audit."""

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
from src.audit.ledger_db import compact_ledger, migrate_legacy_jsonl_if_needed
from src.audit.store import (
    append_forecast_log,
    append_run_log,
    extract_origin_contexts,
    load_forecast_log,
    load_run_logs,
)
from tests.test_audit import _make_forecast_row, _make_sample_tables


def _sample_run(forecast_id: str, as_of: str, *, status: str = "success", run_id: str = "exp-009") -> dict:
    return {
        "schema_version": 1,
        "forecast_id": forecast_id,
        "run_id": run_id,
        "status": status,
        "started_at": f"{as_of}T09:00:00+09:00",
        "duration_sec": 1.0,
        "as_of": as_of,
        "code": {"git_sha": "abc1234", "git_dirty": False, "dirty_files": [], "config_sha256": "deadbeef" * 8},
        "data_snapshot": {"data_fingerprint": "f" * 64, "weather_lag_days": 1, "causality_checks": {"panel_max_le_as_of": True}},
        "horizons": {},
        "warnings": [],
        "failed_stage": None if status == "success" else "forecast",
        "error": None if status == "success" else {"type": "RuntimeError", "message": "boom"},
    }


def _write_temp_market_db(db_path: Path, panel_df: pd.DataFrame, weather_df: pd.DataFrame, origins_df: pd.DataFrame) -> None:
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


def test_duckdb_append_dedupe_and_sql_filters(tmp_path: Path) -> None:
    panel_df, weather_df, origins_df = _make_sample_tables()
    ledger = tmp_path / "forecasts" / "ledger.duckdb"

    df1 = pd.DataFrame([
        _make_forecast_row("きゅうり", "2026-10-12", origin_date="2026-10-05", pred_price=95.0, run_id="exp-008"),
        _make_forecast_row("トマト", "2026-10-17", origin_date="2026-10-10", pred_price=101.0, run_id="exp-009"),
        _make_forecast_row("なす", "2026-10-24", origin_date="2026-10-10", pred_price=102.0, run_id="exp-009"),
    ])
    df2 = pd.DataFrame([
        _make_forecast_row("トマト", "2026-10-17", origin_date="2026-10-10", pred_price=111.0, run_id="exp-009"),
    ])
    ctx = extract_origin_contexts(panel_df, weather_df, origins_df, pd.concat([df1, df2], ignore_index=True))
    comp_map = {("2026-10-10", 7, "fresh", "トマト"): {"lgbm": 110.0, "ridge": 112.0}}
    append_forecast_log(ledger, df1, config_path=tmp_path / "c.yaml", contexts=ctx, forecast_id="fid-1")
    append_forecast_log(ledger, df2, config_path=tmp_path / "c.yaml", contexts=ctx, components_by_key=comp_map, forecast_id="fid-2")

    assert len(load_forecast_log(ledger, dedupe=False)) == 4
    deduped = load_forecast_log(ledger, dedupe=True)
    assert len(deduped) == 3
    tomato = next(r for r in deduped if r["item"] == "トマト")
    assert tomato["pred_price"] == pytest.approx(111.0)
    assert tomato["components"] == {"lgbm": 110.0, "ridge": 112.0}

    assert len(load_forecast_log(ledger, run_id="exp-009")) == 2
    assert len(load_forecast_log(ledger, horizon=14)) == 1
    assert len(load_forecast_log(ledger, since=date(2026, 10, 10))) == 2
    assert len(load_forecast_log(ledger, until=date(2026, 10, 6))) == 1

    append_run_log(ledger, _sample_run("fid-1", "2026-10-05", run_id="exp-008"))
    append_run_log(ledger, _sample_run("fid-2", "2026-10-10", run_id="exp-009"))
    assert len(load_run_logs(ledger)) == 2
    assert len(load_run_logs(ledger, run_id="exp-009")) == 1
    assert len(load_run_logs(ledger, since=date(2026, 10, 8))) == 1
    assert len(load_run_logs(ledger, until=date(2026, 10, 8))) == 1


def test_legacy_jsonl_auto_migration_and_idempotency(tmp_path: Path) -> None:
    panel_df, weather_df, origins_df = _make_sample_tables()
    fc_dir = tmp_path / "forecasts"
    hist_jsonl = fc_dir / "history.jsonl"
    runs_jsonl = fc_dir / "runs.jsonl"
    ledger = fc_dir / "ledger.duckdb"

    df = pd.DataFrame([_make_forecast_row("きゅうり", "2026-10-17", origin_date="2026-10-10", pred_price=104.0)])
    ctx = extract_origin_contexts(panel_df, weather_df, origins_df, df)
    append_forecast_log(hist_jsonl, df, config_path=tmp_path / "cfg.yaml", contexts=ctx, forecast_id="leg-1")
    append_run_log(runs_jsonl, _sample_run("leg-1", "2026-10-10"))

    # Trigger auto-migration via load_forecast_log
    rows = load_forecast_log(ledger)
    assert len(rows) == 1
    assert rows[0]["forecast_id"] == "leg-1"
    assert rows[0]["pred_price"] == pytest.approx(104.0)
    assert len(load_run_logs(ledger)) == 1
    assert not hist_jsonl.exists() and (fc_dir / "history.jsonl.migrated").exists()
    assert not runs_jsonl.exists() and (fc_dir / "runs.jsonl.migrated").exists()

    # Re-calling migration is a no-op
    assert migrate_legacy_jsonl_if_needed(ledger) == {"forecasts": 0, "runs": 0}


def test_compact_ledger_dedupes_and_archives_yearly_parquet(tmp_path: Path) -> None:
    panel_df, weather_df, origins_df = _make_sample_tables()
    ledger = tmp_path / "forecasts" / "ledger.duckdb"
    ctx = extract_origin_contexts(panel_df, weather_df, origins_df, pd.DataFrame())

    old_2025 = pd.DataFrame([
        _make_forecast_row("きゅうり", "2025-11-17", origin_date="2025-11-10", pred_price=90.0),
    ])
    old_2025_dup = pd.DataFrame([
        _make_forecast_row("きゅうり", "2025-11-17", origin_date="2025-11-10", pred_price=99.0),
    ])
    recent_2026 = pd.DataFrame([
        _make_forecast_row("トマト", "2026-10-17", origin_date="2026-10-10", pred_price=120.0),
    ])
    append_forecast_log(ledger, old_2025, config_path=tmp_path / "c.yaml", contexts=ctx, forecast_id="f-old-1")
    append_forecast_log(ledger, old_2025_dup, config_path=tmp_path / "c.yaml", contexts=ctx, forecast_id="f-old-2")
    append_forecast_log(ledger, recent_2026, config_path=tmp_path / "c.yaml", contexts=ctx, forecast_id="f-new-1")

    append_run_log(ledger, _sample_run("f-old-1", "2025-11-10"))
    append_run_log(ledger, _sample_run("f-old-1", "2025-11-10"))  # duplicate forecast_id
    append_run_log(ledger, _sample_run("f-new-1", "2026-10-10"))

    stats = compact_ledger(ledger, deduplicate=True, retain_days=180, ref_date=date(2026, 10, 20))
    assert stats == {
        "forecasts_before": 3,
        "forecasts_after": 1,
        "forecasts_archived": 1,
        "runs_before": 3,
        "runs_after": 1,
        "runs_archived": 1,
    }
    assert len(load_forecast_log(ledger, dedupe=False)) == 1
    assert len(load_run_logs(ledger)) == 1

    f_pq = tmp_path / "forecasts" / "archive" / "forecast_history_2025.parquet"
    r_pq = tmp_path / "forecasts" / "archive" / "process_runs_2025.parquet"
    assert f_pq.exists() and r_pq.exists()

    arch_df = pd.read_parquet(f_pq)
    assert len(arch_df) == 1
    assert float(arch_df["pred_price"].iloc[0]) == pytest.approx(99.0)

    # Idempotent second compaction with another old row merges cleanly into existing parquet
    stats2 = compact_ledger(ledger, deduplicate=True, retain_days=180, ref_date=date(2026, 10, 20))
    assert stats2["forecasts_archived"] == 0
    assert len(pd.read_parquet(f_pq)) == 1


def test_audit_cli_date_filters_compact_and_failed_only_duckdb(tmp_path: Path) -> None:
    panel_df, weather_df, origins_df = _make_sample_tables()
    db_path = tmp_path / "market.duckdb"
    _write_temp_market_db(db_path, panel_df, weather_df, origins_df)
    ledger = tmp_path / "forecasts" / "ledger.duckdb"

    df = pd.DataFrame([
        _make_forecast_row("きゅうり", "2026-10-10", origin_date="2026-10-03", pred_price=100.0),
        _make_forecast_row("トマト", "2026-10-17", origin_date="2026-10-10", pred_price=100.0),
    ])
    ctx = extract_origin_contexts(panel_df, weather_df, origins_df, df)
    append_forecast_log(ledger, df, config_path=tmp_path / "c.yaml", contexts=ctx, forecast_id="fid-cli")
    append_run_log(ledger, _sample_run("fid-cli", "2026-10-10"))

    out_json = tmp_path / "audit_days.json"
    out_md = tmp_path / "audit_days.md"
    audit_main([
        "--db", str(db_path), "--days", "12", "--compact", "--retain-days", "14",
        "--out-json", str(out_json), "--out-md", str(out_md),
    ])
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["counts"]["n_evaluated"] == 1
    assert (tmp_path / "forecasts" / "archive" / "forecast_history_2026.parquet").exists()

    # Failed-runs-only DuckDB ledger still audits cleanly with missing market DB
    fail_ledger = tmp_path / "fail" / "ledger.duckdb"
    append_run_log(fail_ledger, _sample_run("fid-fail", "2026-10-10", status="failed"))
    fail_json = tmp_path / "fail" / "audit.json"
    fail_md = tmp_path / "fail" / "audit.md"
    audit_main([
        "--db", str(tmp_path / "missing.duckdb"), "--log-path", str(fail_ledger),
        "--out-json", str(fail_json), "--out-md", str(fail_md),
    ])
    fail_summary = json.loads(fail_json.read_text(encoding="utf-8"))
    assert fail_summary["process_audit"]["counts"]["n_failed"] == 1


def test_indexed_context_and_evaluate_parity() -> None:
    panel_df, weather_df, origins_df = _make_sample_tables()
    fc_df = pd.DataFrame([
        _make_forecast_row("きゅうり", "2026-10-17"),
        _make_forecast_row("トマト", "2026-10-17"),
        _make_forecast_row("なす", "2026-10-17"),
        _make_forecast_row("だいこん", "2026-10-17"),
    ])
    ctx = extract_origin_contexts(panel_df, weather_df, origins_df, fc_df)
    assert ctx[("2026-10-10", "fresh", "トマト")]["top_origins"] == {"高知": 1.0}
    assert ctx[("2026-10-10", "fresh", "トマト")]["weather_7d"] == {
        "temp_mean": 20.0, "precip_sum": 7.0, "sunshine_sec": 18000.0,
    }
    records = [{**r, "origin_context": ctx[("2026-10-10", r["category"], r["item"])]} for r in fc_df.to_dict(orient="records")]
    evaluated = evaluate_forecast_records(
        records, panel_df, weather_df, origins_df, db_max_date=date(2026, 10, 20), error_threshold=0.15
    )
    by_item = {r["item"]: r for r in evaluated}
    assert by_item["きゅうり"]["primary_cause"] == "supply_shock"
    assert by_item["トマト"]["primary_cause"] == "weather_shock"
    assert by_item["なす"]["primary_cause"] == "origin_shift"
    assert by_item["だいこん"]["primary_cause"] == "model_bias"
    assert np.isfinite(by_item["トマト"]["evidence"]["temp_delta_c"])
