"""Audit process/code provenance logs, integrity, drift, and versioned accuracy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from eval.metrics import wmape
from src.audit.provenance import compute_eval_sha256
from src.audit.store import _round_or_none


def _has_causality_failure(run: Mapping[str, Any]) -> bool:
    ds = run.get("data_snapshot") or {}
    checks = ds.get("causality_checks") or {}
    if checks and not all(bool(v) for v in checks.values()):
        return True
    for h_trace in (run.get("horizons") or {}).values():
        if not h_trace.get("train_targets_le_as_of", True):
            return True
        if not h_trace.get("non_crossing_quantiles", True):
            return True
        if not h_trace.get("all_finite_positive", True):
            return True
    return False


def _detect_drift_events(success_runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for prev, curr in zip(success_runs, success_runs[1:], strict=False):
        p_code, c_code = prev.get("code") or {}, curr.get("code") or {}
        p_fp, c_fp = p_code.get("src_fingerprint") or {}, c_code.get("src_fingerprint") or {}
        changed_layers = sorted(k for k in set(p_fp) | set(c_fp) if p_fp.get(k) != c_fp.get(k))
        cfg_changed = p_code.get("config_sha256") != c_code.get("config_sha256")

        p_h, c_h = prev.get("horizons") or {}, curr.get("horizons") or {}
        feat_changed = any(
            (p_h.get(h) or {}).get("feature_cols_sha256") != (c_h.get(h) or {}).get("feature_cols_sha256")
            for h in set(p_h) | set(c_h)
        )
        p_ds, c_ds = prev.get("data_snapshot") or {}, curr.get("data_snapshot") or {}
        backfill = bool(
            prev.get("as_of")
            and prev.get("as_of") == curr.get("as_of")
            and p_ds.get("data_fingerprint") != c_ds.get("data_fingerprint")
        )
        if changed_layers or cfg_changed or feat_changed or backfill:
            events.append({
                "from_forecast_id": prev.get("forecast_id"),
                "to_forecast_id": curr.get("forecast_id"),
                "from_git_sha": p_code.get("git_sha"),
                "to_git_sha": c_code.get("git_sha"),
                "changed_src_layers": changed_layers,
                "config_changed": cfg_changed,
                "feature_schema_changed": feat_changed,
                "data_backfill_detected": backfill,
            })
    return events


def _score_by_code_version(
    runs: Sequence[Mapping[str, Any]], evaluated_records: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    run_map = {str(r.get("forecast_id", "")): r for r in runs}
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for rec in evaluated_records:
        if rec.get("status") != "evaluated":
            continue
        rinfo = run_map.get(str(rec.get("forecast_id", "")))
        code = (rinfo.get("code") or {}) if rinfo else {}
        sha = str(code.get("git_sha") or rec.get("git_sha") or "unknown")
        cfg_short = str(code.get("config_sha256") or "unknown")[:8]
        groups.setdefault((sha, cfg_short), []).append(rec)

    out: list[dict[str, Any]] = []
    for (sha, cfg_short), rows in sorted(groups.items()):
        yt = np.array([float(r["actual_price"]) for r in rows], dtype=np.float64)
        yp = np.array([float(r["pred_price"]) for r in rows], dtype=np.float64)
        yn = np.array([float(r["current_price"]) for r in rows], dtype=np.float64)
        w_raw = np.array([float(r["actual_qty_kg"]) if r.get("actual_qty_kg") else 1.0 for r in rows], dtype=np.float64)
        w = np.where(np.isfinite(w_raw) & (w_raw > 0), w_raw, 1.0)
        wm, nw = wmape(yt, yp, w), wmape(yt, yn, w)
        vs_n = ((wm - nw) / nw * 100.0) if (np.isfinite(wm) and np.isfinite(nw) and nw > 0) else None
        out.append({
            "git_sha": sha,
            "config_sha8": cfg_short,
            "n": len(rows),
            "wmape": _round_or_none(wm, 4),
            "naive_wmape": _round_or_none(nw, 4),
            "vs_naive_pct": _round_or_none(vs_n, 2),
            "coverage_80": _round_or_none(float(np.mean([bool(r["in_interval"]) for r in rows])), 4),
        })
    return out


def _summarize_latest(run: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if run is None:
        return None
    code = run.get("code") or {}
    ds = run.get("data_snapshot") or {}
    return {
        "forecast_id": run.get("forecast_id"),
        "status": run.get("status"),
        "started_at": run.get("started_at"),
        "duration_sec": run.get("duration_sec"),
        "git_sha": code.get("git_sha"),
        "git_dirty": bool(code.get("git_dirty")),
        "dirty_files": list(code.get("dirty_files") or []),
        "config_sha8": str(code.get("config_sha256") or "unknown")[:8],
        "data_fingerprint8": str(ds.get("data_fingerprint") or "unknown")[:8],
        "weather_lag_days": ds.get("weather_lag_days"),
        "warnings": list(run.get("warnings") or []),
        "failed_stage": run.get("failed_stage"),
        "error": run.get("error"),
    }


def audit_process_runs(
    runs: Sequence[Mapping[str, Any]],
    evaluated_records: Sequence[Mapping[str, Any]] = (),
    *,
    current_eval_sha256: str | None = None,
) -> dict[str, Any]:
    """Evaluate process integrity, code/config/feature drift, and versioned accuracy."""
    cur_eval = current_eval_sha256 or compute_eval_sha256()
    success_runs = [r for r in runs if r.get("status") == "success"]
    failed_runs = [r for r in runs if r.get("status") != "success"]
    dirty_runs = [r for r in runs if (r.get("code") or {}).get("git_dirty")]
    causality_failures = [r for r in runs if _has_causality_failure(r)]
    high_nan_runs = [
        r for r in runs if any((h or {}).get("high_nan_features") for h in (r.get("horizons") or {}).values())
    ]
    mismatched_eval = [
        str(r.get("forecast_id"))
        for r in runs
        if (r.get("code") or {}).get("protected_eval_sha256") not in (None, cur_eval)
    ]
    drift_events = _detect_drift_events(success_runs)
    by_code_version = _score_by_code_version(runs, evaluated_records)
    latest = runs[-1] if runs else None

    recs: list[str] = []
    if failed_runs:
        lf = failed_runs[-1]
        err = lf.get("error") or {}
        recs.append(f"失敗実行が {len(failed_runs)} 件ある（最新: stage=`{lf.get('failed_stage')}`, {err.get('type')}: {err.get('message')}）。")
    if mismatched_eval:
        recs.append(f"保護領域 eval/ のハッシュ不一致が {len(mismatched_eval)} 件検出された。評価基盤の整合性を確認する。")
    if causality_failures:
        recs.append(f"因果性または出力整合性チェック違反が {len(causality_failures)} 件検出された。特徴量・分割処理を直ちに監査する。")
    if latest and (latest.get("code") or {}).get("git_dirty"):
        files = ", ".join((latest.get("code") or {}).get("dirty_files") or [])
        recs.append(f"最新実行は未コミット変更あり（git_dirty=true: {files}）で再現性に懸念がある。コミット後に再実行する。")
    if latest and any((h or {}).get("latest_nan_features") for h in (latest.get("horizons") or {}).values()):
        recs.append("最新実行の推論時点特徴量に欠損（latest_nan_features）がある。直近データ欠損または結合漏れを確認する。")
    if latest and any((h or {}).get("high_nan_features") for h in (latest.get("horizons") or {}).values()):
        recs.append("最新実行で欠損率20%超の特徴量が検出された。データ取得・結合パイプラインを確認する。")
    if latest and ((latest.get("data_snapshot") or {}).get("weather_lag_days") or 0) > 5:
        lag = (latest.get("data_snapshot") or {}).get("weather_lag_days")
        recs.append(f"最新実行で気象データのラグが {lag} 日ある。fetch_weather の実行状況・レート制限を確認する。")
    if drift_events:
        last_d = drift_events[-1]
        recs.append(f"直近で変更ドリフトを検知した（src層: {last_d['changed_src_layers']}, config変更: {last_d['config_changed']}, 特徴量変更: {last_d['feature_schema_changed']}）。コード版別スコアで回帰を確認する。")

    return {
        "counts": {
            "n_runs": len(runs),
            "n_success": len(success_runs),
            "n_failed": len(failed_runs),
            "n_dirty_runs": len(dirty_runs),
            "n_causality_failures": len(causality_failures),
            "n_high_nan_runs": len(high_nan_runs),
        },
        "current_eval_sha8": cur_eval[:8],
        "eval_integrity_ok": len(mismatched_eval) == 0,
        "mismatched_eval_runs": mismatched_eval,
        "latest_run": _summarize_latest(latest),
        "drift_events": drift_events,
        "failed_runs": [
            {
                "forecast_id": r.get("forecast_id"),
                "started_at": r.get("started_at"),
                "failed_stage": r.get("failed_stage"),
                "error": r.get("error"),
            }
            for r in failed_runs[-10:]
        ],
        "by_code_version": by_code_version,
        "process_recommendations": recs,
    }
