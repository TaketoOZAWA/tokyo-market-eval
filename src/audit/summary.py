"""Aggregate scored forecast records into metrics, causes, and action hints."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

import numpy as np

from eval.metrics import mae, mean_pinball_loss, rmse, wmape
from src.audit.store import _round_or_none


def _score_group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    yt = np.array([float(r["actual_price"]) for r in rows], dtype=np.float64)
    yp = np.array([float(r["pred_price"]) for r in rows], dtype=np.float64)
    yn = np.array([float(r["current_price"]) for r in rows], dtype=np.float64)
    w_raw = np.array([float(r["actual_qty_kg"]) if r.get("actual_qty_kg") else 1.0 for r in rows], dtype=np.float64)
    w = np.where(np.isfinite(w_raw) & (w_raw > 0), w_raw, 1.0)
    qs = {
        0.1: [float(r["q10"]) for r in rows],
        0.5: [float(r["q50"]) for r in rows],
        0.9: [float(r["q90"]) for r in rows],
    }
    wm, nw = wmape(yt, yp, w), wmape(yt, yn, w)
    vs_n = ((wm - nw) / nw * 100.0) if (np.isfinite(wm) and np.isfinite(nw) and nw > 0) else None
    comp_names = sorted({k for r in rows for k in (r.get("components") or {})})
    comp_wmape: dict[str, float | None] = {}
    for name in comp_names:
        c_rows = [r for r in rows if name in (r.get("components") or {})]
        if c_rows:
            cyt = np.array([float(r["actual_price"]) for r in c_rows], dtype=np.float64)
            cyp = np.array([float(r["components"][name]) for r in c_rows], dtype=np.float64)
            cw = np.array([float(r["actual_qty_kg"]) if r.get("actual_qty_kg") else 1.0 for r in c_rows], dtype=np.float64)
            cw = np.where(np.isfinite(cw) & (cw > 0), cw, 1.0)
            comp_wmape[name] = _round_or_none(wmape(cyt, cyp, cw), 4)
    return {
        "n": len(rows),
        "wmape": _round_or_none(wm, 4),
        "wmape_unweighted": _round_or_none(wmape(yt, yp, None), 4),
        "naive_wmape": _round_or_none(nw, 4),
        "vs_naive_pct": _round_or_none(vs_n, 2),
        "rmse": _round_or_none(rmse(yt, yp), 2),
        "mae": _round_or_none(mae(yt, yp), 2),
        "pinball_loss": _round_or_none(mean_pinball_loss(yt, qs), 2),
        "coverage_80": _round_or_none(float(np.mean([bool(r["in_interval"]) for r in rows])), 4),
        "mean_signed_pct_error": _round_or_none(float(np.mean([float(r["signed_pct_error"]) for r in rows])), 4),
        "beat_naive_rate": _round_or_none(float(np.mean([bool(r["beat_naive"]) for r in rows])), 4),
        "component_wmape": comp_wmape,
    }


def _build_recommendations(
    by_horizon: Mapping[str, dict[str, Any]],
    by_item: Sequence[dict[str, Any]],
    cause_counts: Mapping[str, int],
    n_flagged: int,
) -> list[str]:
    recs: list[str] = []
    if n_flagged > 0 and cause_counts.get("model_bias", 0) / n_flagged >= 0.4:
        recs.append("外生要因を伴わない model_bias が要注意ミスの4割以上を占めている。特徴量・正則化・重みの再点検を優先する。")
    if cause_counts.get("supply_shock", 0) > 0:
        recs.append("入荷量急変（supply_shock）に起因するズレが発生している。入荷予測やボラティリティ区間の拡張を検討する。")
    for h, st in by_horizon.items():
        cov, bias, wm = st.get("coverage_80"), st.get("mean_signed_pct_error"), st.get("wmape")
        if cov is not None and cov < 0.65:
            recs.append(f"+{h}d の80%区間カバー率が {cov * 100:.1f}% と狭い。分位点モデルの幅校正（スケール補正）を検討する。")
        elif cov is not None and cov > 0.95:
            recs.append(f"+{h}d の80%区間カバー率が {cov * 100:.1f}% と広すぎる。分位点予測の正則化調整を検討する。")
        if bias is not None and abs(bias) >= 0.05:
            direction = "過大" if bias > 0 else "過小"
            recs.append(f"+{h}d で平均 {bias * 100:+.1f}% の{direction}バイアスがある。ドリフトまたは直近レジーム変化を確認する。")
        for cname, cwm in (st.get("component_wmape") or {}).items():
            if wm is not None and cwm is not None and cwm + 0.005 < wm:
                recs.append(
                    f"+{h}d では構成モデル `{cname}`（wMAPE {cwm * 100:.2f}%）がブレンド（{wm * 100:.2f}%）を上回っている。重み見直し候補である。"
                )
    losers = [f"{r['item']}" for r in by_item if (r.get("vs_naive_pct") or 0.0) > 0.0][:5]
    if losers:
        recs.append(f"対ナイーブ劣後の品目: {', '.join(losers)}。品目別の縮小係数・外れ値耐性を重点監査する。")
    return recs or ["現時点で重大な構造的ズレは検出されていない。次回DB更新後も継続して蓄積・監視する。"]


def build_audit_summary(
    evaluated_records: Sequence[Mapping[str, Any]],
    *,
    db_max_date: date,
    error_threshold: float = 0.15,
) -> dict[str, Any]:
    """Aggregate evaluated records into horizon/item metrics, causes, and recommendations."""
    evaluated = [r for r in evaluated_records if r.get("status") == "evaluated"]
    pending = [r for r in evaluated_records if r.get("status") == "pending"]
    closed = [r for r in evaluated_records if r.get("status") == "market_closed"]
    flagged = [r for r in evaluated if r.get("flagged")]
    by_horizon = {
        str(h): _score_group([r for r in evaluated if int(r["horizon_days"]) == h])
        for h in sorted({int(r["horizon_days"]) for r in evaluated})
    }
    by_item: list[dict[str, Any]] = []
    for cat, item in sorted({(str(r["category"]), str(r["item"])) for r in evaluated}):
        rows = [r for r in evaluated if str(r["category"]) == cat and str(r["item"]) == item]
        st = _score_group(rows)
        fc = Counter(str(r["primary_cause"]) for r in rows if r.get("flagged"))
        by_item.append({
            "category": cat, "item": item, "n": st["n"], "wmape": st["wmape"],
            "naive_wmape": st["naive_wmape"], "vs_naive_pct": st["vs_naive_pct"],
            "mean_signed_pct_error": st["mean_signed_pct_error"], "coverage_80": st["coverage_80"],
            "dominant_cause": fc.most_common(1)[0][0] if fc else "ok",
        })
    by_item.sort(key=lambda r: (r["wmape"] is None, -(r["wmape"] or 0.0)))
    cause_counts = dict(Counter(str(r["primary_cause"]) for r in flagged).most_common())
    top_misses = sorted(flagged, key=lambda r: float(r.get("ape", 0.0)), reverse=True)[:15]
    return {
        "db_max_date": db_max_date.isoformat(),
        "error_threshold": error_threshold,
        "counts": {
            "n_total": len(evaluated_records), "n_evaluated": len(evaluated),
            "n_pending": len(pending), "n_market_closed": len(closed), "n_flagged": len(flagged),
        },
        "by_horizon": by_horizon,
        "by_item": by_item,
        "cause_counts": cause_counts,
        "top_misses": [dict(r) for r in top_misses],
        "recommendations": _build_recommendations(by_horizon, by_item, cause_counts, len(flagged)),
    }
