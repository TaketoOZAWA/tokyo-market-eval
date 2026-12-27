"""CLI entry point for live forecast auditing and DuckDB ledger maintenance."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

from src.audit.diagnose import evaluate_forecast_records, load_audit_tables, peek_db_max_date
from src.audit.ledger_db import compact_ledger, is_duckdb_path, migrate_legacy_jsonl_if_needed
from src.audit.ma_eval import build_ma_evaluation
from src.audit.process_audit import audit_process_runs
from src.audit.provenance import default_runs_path, load_run_logs
from src.audit.report import render_markdown_report
from src.audit.store import default_log_path, load_forecast_log
from src.audit.summary import build_audit_summary
from src.ingest.common import DEFAULT_DB_PATH

logger = logging.getLogger(__name__)

__all__ = ["main", "render_markdown_report"]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit logged wholesale price forecasts against actuals.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="DuckDB path.")
    parser.add_argument("--log-path", type=Path, default=None, help="Forecast ledger path (.duckdb or .jsonl).")
    parser.add_argument("--runs-path", type=Path, default=None, help="Process audit ledger path override.")
    parser.add_argument("--run-id", type=str, default=None, help="Filter by run_id.")
    parser.add_argument("--horizon", type=int, default=None, help="Filter by horizon_days.")
    parser.add_argument("--since", type=date.fromisoformat, default=None, help="Filter origin_date >= YYYY-MM-DD.")
    parser.add_argument("--until", type=date.fromisoformat, default=None, help="Filter origin_date <= YYYY-MM-DD.")
    parser.add_argument("--days", type=int, default=None, help="Audit only the last N days up to DB latest date.")
    parser.add_argument("--compact", action="store_true", help="Deduplicate and shrink DuckDB forecast ledger.")
    parser.add_argument("--retain-days", type=int, default=None, help="Archive rows older than N days to Parquet.")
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
        runs_path = args.runs_path or default_runs_path(log_path)
        if is_duckdb_path(log_path):
            migrate_legacy_jsonl_if_needed(log_path)

        ref_date = peek_db_max_date(args.db) or date.today()
        if args.compact or args.retain_days is not None:
            if not is_duckdb_path(log_path):
                raise ValueError("--compact/--retain-days require a DuckDB ledger (.duckdb).")
            if args.retain_days is not None and args.retain_days < 0:
                raise ValueError("--retain-days must be >= 0.")
            stats = compact_ledger(log_path, deduplicate=True, retain_days=args.retain_days, ref_date=ref_date)
            logger.info(
                "Compacted ledger %s: forecasts %d -> %d (archived %d), runs %d -> %d (archived %d)",
                log_path,
                stats["forecasts_before"], stats["forecasts_after"], stats["forecasts_archived"],
                stats["runs_before"], stats["runs_after"], stats["runs_archived"],
            )

        if args.days is not None and args.days < 0:
            raise ValueError("--days must be >= 0.")
        eff_since = args.since
        if eff_since is None and args.days is not None:
            eff_since = ref_date - timedelta(days=args.days)

        run_logs = load_run_logs(runs_path, run_id=args.run_id, since=eff_since, until=args.until)
        if not log_path.exists() and not run_logs:
            raise FileNotFoundError(
                f"Neither forecast log ({log_path}) nor process log ({runs_path}) exists. Run `uv run predict` first."
            )
        records = (
            load_forecast_log(
                log_path,
                dedupe=not args.all_runs,
                run_id=args.run_id,
                horizon=args.horizon,
                since=eff_since,
                until=args.until,
            )
            if log_path.exists()
            else []
        )
        if args.db.exists():
            panel_df, weather_df, origins_df, db_max_date = load_audit_tables(args.db)
            evaluated = evaluate_forecast_records(
                records, panel_df, weather_df, origins_df,
                db_max_date=db_max_date, error_threshold=args.error_threshold,
            )
        elif not records:
            db_max_date, evaluated = date.today(), []
        else:
            raise FileNotFoundError(f"DuckDB not found at {args.db}.")
        summary = build_audit_summary(evaluated, db_max_date=db_max_date, error_threshold=args.error_threshold)
        if args.db.exists() and evaluated:
            summary["ma_evaluation"] = build_ma_evaluation(evaluated, panel_df)
        process_audit = audit_process_runs(run_logs, evaluated)
        summary["process_audit"] = process_audit
        for rec in process_audit["process_recommendations"]:
            if rec not in summary["recommendations"]:
                summary["recommendations"].append(rec)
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
