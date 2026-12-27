"""Markdown report renderer for live forecast and process auditing."""

from __future__ import annotations

from typing import Any


def _fmt_pct(val: float | None, *, signed: bool = False) -> str:
    if val is None:
        return "—"
    return f"{val * 100:+.2f}%" if signed else f"{val * 100:.2f}%"


def _fmt_num(val: float | None, digits: int = 1) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _fmt_evidence(ev: dict[str, Any]) -> str:
    parts: list[str] = []
    if ev.get("qty_change_pct") is not None:
        parts.append(f"入荷比 {ev['qty_change_pct'] * 100:+.0f}%")
    if ev.get("temp_delta_c") is not None:
        parts.append(f"気温差 {ev['temp_delta_c']:+.1f}℃")
    if ev.get("precip_total_mm") is not None:
        parts.append(f"降水 {ev['precip_total_mm']:.0f}mm")
    if ev.get("origin_tv_dist") is not None and ev["origin_tv_dist"] >= 0.2:
        parts.append(f"産地TV {ev['origin_tv_dist']:.2f}")
    return ", ".join(parts) if parts else "—"


def _render_process_section(pa: dict[str, Any]) -> list[str]:
    pc = pa["counts"]
    eval_ok = "OK" if pa["eval_integrity_ok"] else f"MISMATCH ({len(pa['mismatched_eval_runs'])}件)"
    lines = [
        "## プロセス・コード監査",
        "",
        f"- **実行件数:** 合計 {pc['n_runs']} / 成功 {pc['n_success']} / 失敗 {pc['n_failed']} / "
        f"dirty実行 {pc['n_dirty_runs']} / 因果・整合違反 {pc['n_causality_failures']} / 高欠損実行 {pc['n_high_nan_runs']}",
        f"- **保護領域 `eval/` 整合性:** `{eval_ok}`（現行 SHA8: `{pa['current_eval_sha8']}`）",
    ]
    lr = pa.get("latest_run")
    if lr:
        warns = ", ".join(f"`{w}`" for w in lr["warnings"]) if lr["warnings"] else "なし"
        lines.append(
            f"- **最新実行:** `{lr['forecast_id']}` (`{lr['status']}`, git=`{lr['git_sha']}`, dirty=`{lr['git_dirty']}`, "
            f"cfg=`{lr['config_sha8']}`, data=`{lr['data_fingerprint8']}`, 所要 {_fmt_num(lr['duration_sec'], 2)}s, 警告: {warns})"
        )
    if pa.get("drift_events"):
        lines.extend(["", "| 変更前 → 変更後 | 変更 `src/` 層 | config | feature | backfill |", "|---|---|---|---|---|"])
        for ev in pa["drift_events"][-10:]:
            layers = ", ".join(f"`{x}`" for x in ev["changed_src_layers"]) or "—"
            lines.append(
                f"| `{ev['from_git_sha']}` → `{ev['to_git_sha']}` | {layers} | "
                f"`{ev['config_changed']}` | `{ev['feature_schema_changed']}` | `{ev['data_backfill_detected']}` |"
            )
    if pa.get("by_code_version"):
        lines.extend(["", "| `git_sha` | `config` | N | wMAPE | 対Naive | 80%カバー率 |", "|---|---|---:|---:|---:|---:|"])
        for r in pa["by_code_version"]:
            vs_n = f"{r['vs_naive_pct']:+.2f}%" if r["vs_naive_pct"] is not None else "—"
            lines.append(
                f"| `{r['git_sha']}` | `{r['config_sha8']}` | {r['n']} | {_fmt_pct(r['wmape'])} | {vs_n} | {_fmt_pct(r['coverage_80'])} |"
            )
    if pa.get("failed_runs"):
        lines.extend(["", "### 失敗実行一覧", ""])
        for fr in pa["failed_runs"]:
            err = fr.get("error") or {}
            lines.append(f"- `{fr['forecast_id']}` ({fr['started_at']}) stage=`{fr['failed_stage']}`: `{err.get('type')}: {err.get('message')}`")
    lines.append("")
    return lines


def _render_ma_section(ma_eval: dict[str, Any]) -> list[str]:
    if not ma_eval.get("by_horizon"):
        return []
    lines = [
        f"## 移動平均観点での評価（Best MA: `{ma_eval['best_ma_label']}` / 局面: `{ma_eval['regime_pair']}`）",
        "",
        "| Horizon | N | モデル wMAPE | Best MA (EMA2d) | 対EMA2d | 方向的中率 | 3%超変動的中 | 5日線上下 | 25日線上下 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for h, st in ma_eval["by_horizon"].items():
        vs_e = f"{st['vs_best_ma_pct']:+.2f}%" if st["vs_best_ma_pct"] is not None else "—"
        lines.append(
            f"| `+{h}d` | {st['n']} | {_fmt_pct(st['model_wmape'])} | {_fmt_pct(st['best_ma_wmape'])} | {vs_e} | "
            f"{_fmt_pct(st['dir_acc'])} | {_fmt_pct(st['dir_acc_move_3pct'])} | "
            f"{_fmt_pct(st['above_ma5t_acc'])} | {_fmt_pct(st['above_ma25t_acc'])} |"
        )
    if ma_eval.get("by_trend_regime"):
        lines.extend(["", "| 局面 | N | モデル wMAPE | Naive | Best MA (EMA2d) | 対EMA2d |", "|---|---:|---:|---:|---:|---:|"])
        for reg, st in ma_eval["by_trend_regime"].items():
            vs_e = f"{st['vs_best_ma_pct']:+.2f}%" if st["vs_best_ma_pct"] is not None else "—"
            lines.append(
                f"| `{reg}` | {st['n']} | {_fmt_pct(st['model_wmape'])} | {_fmt_pct(st['naive_wmape'])} | "
                f"{_fmt_pct(st['best_ma_wmape'])} | {vs_e} |"
            )
    lines.append("")
    return lines


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render an audit summary dict as a concise Japanese Markdown report."""
    c = summary["counts"]
    lines = [
        "# ライブ予測監査レポート",
        "",
        f"- **DB最新日:** `{summary['db_max_date']}`",
        f"- **異常判定閾値 (`|APE|`):** `{summary['error_threshold'] * 100:.0f}%`（または `q10–q90` 区間外）",
        f"- **件数:** 合計 {c['n_total']} / 採点済 {c['n_evaluated']} / 未確定 {c['n_pending']} / 休市日 {c['n_market_closed']} / 要注意ミス {c['n_flagged']}",
        "",
    ]
    if summary.get("process_audit"):
        lines.extend(_render_process_section(summary["process_audit"]))
    if c["n_evaluated"] == 0:
        lines.extend(["## 状態", "", "採点可能な開市日実績がまだ揃っていません。次回DB更新後に `uv run audit` を再実行してください。", ""])
        if summary.get("recommendations"):
            lines.extend(["## 改善アクション候補", ""])
            lines.extend(f"- {rec}" for rec in summary["recommendations"])
            lines.append("")
        return "\n".join(lines)

    lines.extend([
        "## ホライズン別スコア",
        "",
        "| Horizon | N | wMAPE (↓) | Naive wMAPE | 対Naive | RMSE | MAE | Pinball | 80%カバー率 | 平均バイアス |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for h, st in summary["by_horizon"].items():
        vs_n = f"{st['vs_naive_pct']:+.2f}%" if st["vs_naive_pct"] is not None else "—"
        lines.append(
            f"| `+{h}d` | {st['n']} | {_fmt_pct(st['wmape'])} | {_fmt_pct(st['naive_wmape'])} | "
            f"{vs_n} | {_fmt_num(st['rmse'])} | {_fmt_num(st['mae'])} | {_fmt_num(st['pinball_loss'])} | "
            f"{_fmt_pct(st['coverage_80'])} | {_fmt_pct(st['mean_signed_pct_error'], signed=True)} |"
        )
    lines.append("")
    if summary.get("ma_evaluation"):
        lines.extend(_render_ma_section(summary["ma_evaluation"]))

    comp_rows = [(h, st["component_wmape"]) for h, st in summary["by_horizon"].items() if st.get("component_wmape")]
    if comp_rows:
        comp_names = sorted({k for _, d in comp_rows for k in d})
        lines.extend([
            "## 構成モデル別 wMAPE 比較",
            "",
            "| Horizon | " + " | ".join(f"`{n}`" for n in comp_names) + " | ブレンド |",
            "|---|" + "---:|" * (len(comp_names) + 1),
        ])
        for h, cmap in comp_rows:
            blend = _fmt_pct(summary["by_horizon"][h]["wmape"])
            cells = " | ".join(_fmt_pct(cmap.get(n)) for n in comp_names)
            lines.append(f"| `+{h}d` | {cells} | {blend} |")
        lines.append("")

    lines.extend([
        "## 品目別精度（ワースト順）",
        "",
        "| カテゴリ | 品目 | N | wMAPE | 対Naive | 平均バイアス | 80%カバー率 | 主な原因 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for r in summary["by_item"]:
        vs_n = f"{r['vs_naive_pct']:+.2f}%" if r["vs_naive_pct"] is not None else "—"
        lines.append(
            f"| {r['category']} | {r['item']} | {r['n']} | {_fmt_pct(r['wmape'])} | {vs_n} | "
            f"{_fmt_pct(r['mean_signed_pct_error'], signed=True)} | {_fmt_pct(r['coverage_80'])} | `{r['dominant_cause']}` |"
        )
    lines.append("")

    if summary["top_misses"]:
        lines.extend([
            "## 要注意ミス一覧・原因分解",
            "",
            "| 起点日 → 対象日 | H | 品目 | 予測 | 実績 | 誤差率 | 区間 | 主原因 | 根拠 |",
            "|---|---:|---|---:|---:|---:|---|---|---|",
        ])
        for m in summary["top_misses"]:
            lines.append(
                f"| {m['origin_date']} → {m['target_date']} | `+{m['horizon_days']}d` | {m['item']} | "
                f"{_fmt_num(m['pred_price'])} | {_fmt_num(m['actual_price'])} | "
                f"{_fmt_pct(m['signed_pct_error'], signed=True)} | `{m['interval_position']}` | "
                f"`{m['primary_cause']}` | {_fmt_evidence(m.get('evidence') or {})} |"
            )
        lines.append("")

    lines.extend(["## 改善アクション候補", ""])
    for rec in summary["recommendations"]:
        lines.append(f"- {rec}")
    lines.append("")
    return "\n".join(lines)
