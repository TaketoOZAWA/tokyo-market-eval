"""Offline unit tests for process/code provenance logging and audit checks."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.audit.cli import main as audit_main
from src.audit.process_audit import audit_process_runs
from src.audit.provenance import collect_code_provenance, load_run_logs, summarize_horizon_trace
from src.predict import main as predict_main
from tests.test_predict import _build_synthetic_db, _write_cfg


def _sample_run(
    forecast_id: str,
    *,
    status: str = "success",
    git_sha: str = "aaa1111",
    git_dirty: bool = False,
    eval_sha: str = "evalhash1",
    src_models_sha: str = "m1",
    config_sha: str = "cfg11111",
    feat_sha: str = "feat1",
    data_fp: str = "data1",
    as_of: str = "2026-10-10",
    high_nan: list[str] | None = None,
    causality_ok: bool = True,
) -> dict:
    return {
        "schema_version": 1,
        "forecast_id": forecast_id,
        "run_id": "exp-007",
        "status": status,
        "started_at": "2026-10-10T09:00:00+09:00",
        "duration_sec": 1.25,
        "as_of": as_of,
        "code": {
            "git_sha": git_sha,
            "git_branch": "main",
            "git_dirty": git_dirty,
            "dirty_files": ["src/models/foo.py"] if git_dirty else [],
            "protected_eval_sha256": eval_sha,
            "src_fingerprint": {"ingest": "i1", "features": "f1", "models": src_models_sha, "audit": "a1", "predict": "p1"},
            "config_sha256": config_sha,
        },
        "data_snapshot": {
            "data_fingerprint": data_fp,
            "weather_lag_days": 2,
            "causality_checks": {
                "panel_max_le_as_of": causality_ok,
                "weather_max_le_as_of": True,
                "origins_max_le_as_of": True,
            },
        },
        "horizons": {
            "7": {
                "horizon_days": 7,
                "feature_cols_sha256": feat_sha,
                "high_nan_features": high_nan or [],
                "train_targets_le_as_of": causality_ok,
                "non_crossing_quantiles": True,
                "all_finite_positive": True,
            }
        },
        "warnings": ["dirty_worktree"] if git_dirty else [],
        "failed_stage": "forecast" if status != "success" else None,
        "error": {"type": "RuntimeError", "message": "boom"} if status != "success" else None,
    }


def test_collect_code_provenance_contains_hashes_and_versions(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("run_id: test-cfg\n", encoding="utf-8")
    prov = collect_code_provenance(cfg, config={"run_id": "test-cfg", "horizons": [7]})
    assert prov["git_sha"]
    assert len(prov["protected_eval_sha256"]) == 64
    assert set(prov["src_fingerprint"].keys()) == {"ingest", "features", "models", "audit", "predict"}
    assert len(prov["config_sha256"]) == 64
    assert prov["config_snapshot"]["run_id"] == "test-cfg"
    assert "duckdb" in prov["package_versions"]
    assert "lightgbm" in prov["package_versions"]


def test_predict_success_and_failure_recorded_in_runs_jsonl(tmp_path: Path) -> None:
    db_path = _build_synthetic_db(tmp_path / "market.duckdb")
    cfg_path = _write_cfg(tmp_path / "cfg.yaml", db_path)
    out_csv = tmp_path / "out.csv"

    predict_main(["--config", str(cfg_path), "--db", str(db_path), "--out", str(out_csv)])
    ledger = tmp_path / "forecasts" / "history.jsonl"
    runs_path = tmp_path / "forecasts" / "runs.jsonl"
    assert ledger.exists() and runs_path.exists()

    h_rows = [json.loads(ln) for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
    r_rows = load_run_logs(runs_path)
    assert len(r_rows) == 1
    assert r_rows[0]["status"] == "success"
    assert r_rows[0]["forecast_id"] == h_rows[0]["forecast_id"]
    assert all(r_rows[0]["data_snapshot"]["causality_checks"].values())
    assert r_rows[0]["horizons"]["7"]["feature_cols_sha256"]
    assert r_rows[0]["horizons"]["7"]["non_crossing_quantiles"] is True

    # Failed run (missing DB) still appends failure audit record
    missing_db = tmp_path / "missing.duckdb"
    fail_log = tmp_path / "fail_dir" / "history.jsonl"
    with pytest.raises(SystemExit) as exc:
        predict_main(["--config", str(cfg_path), "--db", str(missing_db), "--log-path", str(fail_log)])
    assert exc.value.code == 1
    fail_runs = load_run_logs(tmp_path / "fail_dir" / "runs.jsonl")
    assert len(fail_runs) == 1
    assert fail_runs[0]["status"] == "failed"
    assert fail_runs[0]["error"]["type"] == "FileNotFoundError"
    assert not fail_log.exists()

    # Audit CLI works even when ONLY failed runs.jsonl exists (no history.jsonl)
    out_json = tmp_path / "fail_dir" / "audit.json"
    out_md = tmp_path / "fail_dir" / "audit.md"
    audit_main([
        "--db", str(missing_db),
        "--log-path", str(fail_log),
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ])
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["process_audit"]["counts"]["n_failed"] == 1
    md = out_md.read_text(encoding="utf-8")
    assert "プロセス・コード監査" in md
    assert "失敗実行一覧" in md


def test_audit_process_runs_detects_integrity_drift_and_versions() -> None:
    runs = [
        _sample_run("f1", git_sha="aaa1111", eval_sha="cur_eval", src_models_sha="m1", config_sha="cfg11111", feat_sha="ft1", data_fp="d1"),
        _sample_run(
            "f2", git_sha="bbb2222", git_dirty=True, eval_sha="TAMPERED",
            src_models_sha="m2", config_sha="cfg22222", feat_sha="ft2", data_fp="d2",
            high_nan=["feat_x"], causality_ok=False,
        ),
        _sample_run("f3", status="failed", git_sha="bbb2222", eval_sha="cur_eval"),
    ]
    evaluated = [
        {"status": "evaluated", "forecast_id": "f1", "git_sha": "aaa1111", "actual_price": 100.0, "pred_price": 110.0, "current_price": 120.0, "actual_qty_kg": 100.0, "in_interval": True},
        {"status": "evaluated", "forecast_id": "f2", "git_sha": "bbb2222", "actual_price": 100.0, "pred_price": 105.0, "current_price": 120.0, "actual_qty_kg": 100.0, "in_interval": False},
    ]
    pa = audit_process_runs(runs, evaluated, current_eval_sha256="cur_eval")
    assert pa["eval_integrity_ok"] is False
    assert pa["mismatched_eval_runs"] == ["f2"]
    assert pa["counts"]["n_runs"] == 3
    assert pa["counts"]["n_success"] == 2
    assert pa["counts"]["n_failed"] == 1
    assert pa["counts"]["n_dirty_runs"] == 1
    assert pa["counts"]["n_causality_failures"] == 1
    assert pa["counts"]["n_high_nan_runs"] == 1
    assert len(pa["drift_events"]) == 1
    ev = pa["drift_events"][0]
    assert ev["changed_src_layers"] == ["models"]
    assert ev["config_changed"] is True
    assert ev["feature_schema_changed"] is True
    assert ev["data_backfill_detected"] is True
    by_ver = {r["git_sha"]: r for r in pa["by_code_version"]}
    assert by_ver["aaa1111"]["wmape"] == pytest.approx(0.10)
    assert by_ver["bbb2222"]["wmape"] == pytest.approx(0.05)
    assert len(pa["process_recommendations"]) >= 4


def test_audit_cli_renders_process_section_when_pending_only(tmp_path: Path) -> None:
    db_path = _build_synthetic_db(tmp_path / "market.duckdb")
    cfg_path = _write_cfg(tmp_path / "cfg.yaml", db_path)
    predict_main(["--config", str(cfg_path), "--db", str(db_path), "--out", str(tmp_path / "out.csv")])

    out_json = tmp_path / "audit.json"
    out_md = tmp_path / "audit.md"
    audit_main(["--db", str(db_path), "--out-json", str(out_json), "--out-md", str(out_md)])
    md = out_md.read_text(encoding="utf-8")
    assert "プロセス・コード監査" in md
    assert "評価基盤" not in md or "保護領域" in md
    assert "採点可能な開市日実績がまだ揃っていません" in md
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["process_audit"]["eval_integrity_ok"] is True
    assert data["process_audit"]["counts"]["n_success"] == 1


def test_summarize_horizon_trace_filters_expected_warmup_nans() -> None:
    feat_cols = ["price_lag_364d", "price_yoy_ratio", "w_temp_mean_7d"]
    n = 10
    train_df = pd.DataFrame({
        "origin_date": pd.date_range("2026-01-01", periods=n, freq="D"),
        "target_date": pd.date_range("2026-01-08", periods=n, freq="D"),
        "price_lag_364d": [None] * 3 + [100.0] * 7,
        "price_yoy_ratio": [None] * 3 + [1.0] * 7,
        "w_temp_mean_7d": [None] * 3 + [12.0] * 7,
    })
    latest_df = pd.DataFrame({
        "price_lag_364d": [None],
        "price_yoy_ratio": [1.0],
        "w_temp_mean_7d": [12.0],
    })
    pred_df = pd.DataFrame({"pred_price": [100.0], "q10": [90.0], "q50": [100.0], "q90": [110.0]})
    trace = summarize_horizon_trace(
        7, feat_cols, train_df, latest_df, pred_df,
        feature_sec=0.1, fit_sec=0.2, predict_sec=0.05, as_of=date(2026, 1, 20), model_type="lgbm",
    )
    assert trace["high_nan_features"] == ["w_temp_mean_7d"]
    assert trace["latest_nan_features"] == ["price_lag_364d"]

