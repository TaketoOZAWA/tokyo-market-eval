"""CLI entry point and Markdown report renderer for live forecast auditing."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

from src.audit.diagnose import evaluate_forecast_records, load_audit_tables
from src.audit.store import default_log_path, load_forecast_log
from src.audit.summary import build_audit_summary
from src.ingest.common import DEFAULT_DB_PATH

logger = logging.getLogger(__name__)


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
    if c["n_evaluated"] == 0:
        lines.extend(["## 状態", "", "採点可能な開市日実績がまだ揃っていません。次回DB更新後に `uv run audit` を再実行してください。", ""])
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


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit logged wholesale price forecasts against actuals.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="DuckDB path.")
    parser.add_argument("--log-path", type=Path, default=None, help="Forecast JSONL ledger path.")
    parser.add_argument("--run-id", type=str, default=None, help="Filter by run_id.")
    parser.add_argument("--horizon", type=int, default=None, help="Filter by horizon_days.")
    parser.add_argument("--error-threshold", type=float, default=0.15, help="Flag threshold for |APE|.")
    parser.add_argument("--all-runs", action="store_true", help="Do not deduplicate repeated runs.")
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON report path.")
    parser.add_argument("--out-md", type=Path, default=None, help="Output Markdown report path.")
    parser.add_argument("--no-save", action="store_true", help="Do not write JSON/Markdown report files.")
    parser.add_argument("--refresh", action="store_true", help="Refresh market and weather DB first.")
    parser.add_argument("--refresh-start", type=date.fromisoformat, default=date(2023, 1, 1))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    try:
        if args.refresh:
            from src.ingest.fetch_market import fetch_and_build_market_db
            from src.ingest.fetch_weather import fetch_and_load_weather

            fetch_and_build_market_db(args.refresh_start, date.today(), db_path=args.db)
            fetch_and_load_weather(db_path=args.db)

        log_path = args.log_path or default_log_path(args.db)
        records = load_forecast_log(
            log_path,
            dedupe=not args.all_runs,
            run_id=args.run_id,
            horizon=args.horizon,
        )
        panel_df, weather_df, origins_df, db_max_date = load_audit_tables(args.db)
        evaluated = evaluate_forecast_records(
            records,
            panel_df,
            weather_df,
            origins_df,
            db_max_date=db_max_date,
            error_threshold=args.error_threshold,
        )
        summary = build_audit_summary(evaluated, db_max_date=db_max_date, error_threshold=args.error_threshold)
        md_text = render_markdown_report(summary)

        if not args.no_save:
            out_dir = log_path.parent
            out_json = args.out_json or (out_dir / "audit_latest.json")
            out_md = args.out_md or (out_dir / "audit_latest.md")
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            out_md.write_text(md_text, encoding="utf-8")
            logger.info("Wrote audit reports: %s, %s", out_json, out_md)
        print(md_text)
    except Exception as exc:
        logger.error("Audit failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
