"""DuckDB columnar ledger, legacy JSONL migration, and Parquet archiving."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb

logger = logging.getLogger(__name__)

_FORECAST_COLS = (
    "forecast_id", "predicted_at", "git_sha", "config_path", "run_id", "origin_date",
    "horizon_days", "target_date", "category", "item", "current_price", "pred_price",
    "q10", "q50", "q90", "expected_change_pct", "days_since_last_trade",
    "components_json", "origin_context_json",
)
_FC_SQL = ", ".join(_FORECAST_COLS)
_RN_SQL = "forecast_id, run_id, status, started_at, as_of, payload_json"
_RN_DATE = "COALESCE(as_of, TRY_CAST(substr(started_at, 1, 10) AS DATE))"
_INS_FC = f"INSERT INTO forecast_history ({_FC_SQL}) VALUES ({', '.join(['?'] * len(_FORECAST_COLS))})"
_INS_RN = f"INSERT INTO process_runs ({_RN_SQL}) VALUES (?, ?, ?, ?, ?, ?)"
_DDL_FC = (
    "CREATE TABLE IF NOT EXISTS forecast_history (seq BIGINT DEFAULT nextval('seq_forecast_history'), "
    "forecast_id VARCHAR NOT NULL, predicted_at VARCHAR NOT NULL, git_sha VARCHAR NOT NULL, "
    "config_path VARCHAR NOT NULL, run_id VARCHAR NOT NULL, origin_date DATE NOT NULL, horizon_days INTEGER NOT NULL, "
    "target_date DATE NOT NULL, category VARCHAR NOT NULL, item VARCHAR NOT NULL, current_price DOUBLE NOT NULL, "
    "pred_price DOUBLE NOT NULL, q10 DOUBLE NOT NULL, q50 DOUBLE NOT NULL, q90 DOUBLE NOT NULL, "
    "expected_change_pct DOUBLE NOT NULL, days_since_last_trade INTEGER NOT NULL, "
    "components_json VARCHAR NOT NULL, origin_context_json VARCHAR NOT NULL)"
)
_DDL_RN = (
    "CREATE TABLE IF NOT EXISTS process_runs (seq BIGINT DEFAULT nextval('seq_process_runs'), "
    "forecast_id VARCHAR NOT NULL, run_id VARCHAR NOT NULL, status VARCHAR NOT NULL, "
    "started_at VARCHAR NOT NULL, as_of DATE, payload_json VARCHAR NOT NULL)"
)


def is_duckdb_path(path: Path) -> bool:
    """Return True when the ledger path targets a DuckDB database file."""
    return path.suffix.lower() == ".duckdb"


def ensure_ledger_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Create forecast_history and process_runs tables and sequences if absent."""
    conn.execute("CREATE SEQUENCE IF NOT EXISTS seq_forecast_history START 1")
    conn.execute("CREATE SEQUENCE IF NOT EXISTS seq_process_runs START 1")
    conn.execute(_DDL_FC)
    conn.execute(_DDL_RN)


def _forecast_tuple(rec: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(rec["forecast_id"]), str(rec["predicted_at"]), str(rec.get("git_sha", "unknown")),
        str(rec.get("config_path", "")), str(rec["run_id"]),
        date.fromisoformat(str(rec["origin_date"])), int(rec["horizon_days"]),
        date.fromisoformat(str(rec["target_date"])), str(rec["category"]), str(rec["item"]),
        float(rec["current_price"]), float(rec["pred_price"]),
        float(rec["q10"]), float(rec["q50"]), float(rec["q90"]),
        float(rec["expected_change_pct"]), int(rec["days_since_last_trade"]),
        json.dumps(dict(rec.get("components") or {}), ensure_ascii=False),
        json.dumps(dict(rec.get("origin_context") or {}), ensure_ascii=False),
    )


def _run_tuple(rec: Mapping[str, Any]) -> tuple[Any, ...]:
    as_of_raw = rec.get("as_of")
    return (
        str(rec.get("forecast_id", "")), str(rec.get("run_id", "")),
        str(rec.get("status", "unknown")), str(rec.get("started_at", "")),
        date.fromisoformat(str(as_of_raw)) if as_of_raw else None,
        json.dumps(dict(rec), ensure_ascii=False),
    )


def _table_exists(conn: duckdb.DuckDBPyConnection, name: str) -> bool:
    row = conn.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchone()
    return bool(row and row[0])


def _where_clause(
    *, run_id: str | None = None, horizon: int | None = None,
    date_expr: str = "origin_date", since: date | None = None, until: date | None = None,
) -> tuple[str, list[Any]]:
    clauses, params = [], []
    if run_id is not None:
        clauses.append("run_id = ?")
        params.append(run_id)
    if horizon is not None:
        clauses.append("horizon_days = ?")
        params.append(int(horizon))
    if since is not None:
        clauses.append(f"{date_expr} >= CAST(? AS DATE)")
        params.append(since.isoformat())
    if until is not None:
        clauses.append(f"{date_expr} <= CAST(? AS DATE)")
        params.append(until.isoformat())
    return (("WHERE " + " AND ".join(clauses)) if clauses else ""), params


def _write_tables_atomic(
    db_path: Path, f_rows: Sequence[tuple[Any, ...]], r_rows: Sequence[tuple[Any, ...]], suffix: str,
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = db_path.with_name(f"{db_path.name}.{suffix}.tmp")
    try:
        conn = duckdb.connect(str(tmp_db))
        try:
            ensure_ledger_schema(conn)
            conn.execute("BEGIN")
            if f_rows:
                conn.executemany(_INS_FC, f_rows)
            if r_rows:
                conn.executemany(_INS_RN, r_rows)
            conn.execute("COMMIT")
        finally:
            conn.close()
        db_path.with_name(db_path.name + ".wal").unlink(missing_ok=True)
        tmp_db.replace(db_path)
    except Exception:
        tmp_db.unlink(missing_ok=True)
        raise


def migrate_legacy_jsonl_if_needed(db_path: Path) -> dict[str, int]:
    """Transactionally migrate sibling history.jsonl/runs.jsonl into a new DuckDB ledger."""
    if not is_duckdb_path(db_path) or db_path.exists():
        return {"forecasts": 0, "runs": 0}
    hist_path, runs_path = db_path.with_name("history.jsonl"), db_path.with_name("runs.jsonl")
    if not hist_path.exists() and not runs_path.exists():
        return {"forecasts": 0, "runs": 0}

    f_rows = [json.loads(ln) for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if hist_path.exists() else []
    r_rows = [json.loads(ln) for ln in runs_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if runs_path.exists() else []
    _write_tables_atomic(db_path, [_forecast_tuple(r) for r in f_rows], [_run_tuple(r) for r in r_rows], "migrate")
    if hist_path.exists():
        hist_path.replace(hist_path.with_name("history.jsonl.migrated"))
    if runs_path.exists():
        runs_path.replace(runs_path.with_name("runs.jsonl.migrated"))
    logger.info("Migrated legacy JSONL ledger to %s (forecasts=%d, runs=%d)", db_path, len(f_rows), len(r_rows))
    return {"forecasts": len(f_rows), "runs": len(r_rows)}


def append_forecasts_db(db_path: Path, records: Sequence[Mapping[str, Any]]) -> Path:
    """Append forecast payload dicts into forecast_history inside a transaction."""
    migrate_legacy_jsonl_if_needed(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(db_path))
    try:
        ensure_ledger_schema(conn)
        if records:
            conn.execute("BEGIN")
            conn.executemany(_INS_FC, [_forecast_tuple(r) for r in records])
            conn.execute("COMMIT")
    finally:
        conn.close()
    return db_path


def load_forecasts_db(
    db_path: Path, *, dedupe: bool = True, run_id: str | None = None,
    horizon: int | None = None, since: date | None = None, until: date | None = None,
) -> list[dict[str, Any]]:
    """Query forecast records from DuckDB with SQL-pushed filters and optional deduplication."""
    migrate_legacy_jsonl_if_needed(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Forecast log not found at {db_path}. Run `uv run predict` first.")
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        if not _table_exists(conn, "forecast_history"):
            return []
        where_sql, params = _where_clause(run_id=run_id, horizon=horizon, date_expr="origin_date", since=since, until=until)
        tail = (
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY run_id, origin_date, horizon_days, category, item "
            "ORDER BY seq DESC) = 1 ORDER BY origin_date, horizon_days, category, item"
            if dedupe else "ORDER BY seq ASC"
        )
        rows = conn.execute(f"SELECT {_FC_SQL} FROM forecast_history {where_sql} {tail}", params).fetchall()
    finally:
        conn.close()
    return [
        {
            "forecast_id": r[0], "predicted_at": r[1], "git_sha": r[2], "config_path": r[3], "run_id": r[4],
            "origin_date": r[5].isoformat(), "horizon_days": int(r[6]), "target_date": r[7].isoformat(),
            "category": r[8], "item": r[9], "current_price": r[10], "pred_price": r[11],
            "q10": r[12], "q50": r[13], "q90": r[14], "expected_change_pct": r[15],
            "days_since_last_trade": int(r[16]), "components": json.loads(r[17]), "origin_context": json.loads(r[18]),
        }
        for r in rows
    ]


def append_run_db(db_path: Path, record: Mapping[str, Any]) -> Path:
    """Append one process audit record to process_runs in DuckDB."""
    migrate_legacy_jsonl_if_needed(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(db_path))
    try:
        ensure_ledger_schema(conn)
        conn.execute(_INS_RN, _run_tuple(record))
    finally:
        conn.close()
    return db_path


def load_runs_db(
    db_path: Path, *, run_id: str | None = None, since: date | None = None, until: date | None = None,
) -> list[dict[str, Any]]:
    """Query process audit records from DuckDB with optional run_id and date window filters."""
    migrate_legacy_jsonl_if_needed(db_path)
    if not db_path.exists():
        return []
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        if not _table_exists(conn, "process_runs"):
            return []
        where_sql, params = _where_clause(run_id=run_id, date_expr=_RN_DATE, since=since, until=until)
        rows = conn.execute(f"SELECT payload_json FROM process_runs {where_sql} ORDER BY seq ASC", params).fetchall()
    finally:
        conn.close()
    return [json.loads(r[0]) for r in rows]


def _archive_parquet_yearly(
    conn: duckdb.DuckDBPyConnection, table: str, date_expr: str, cols_sql: str,
    partition_cols: str, order_col: str, archive_dir: Path, prefix: str,
) -> int:
    years = [int(r[0]) for r in conn.execute(f"SELECT DISTINCT EXTRACT(YEAR FROM {date_expr}) FROM {table} WHERE {date_expr} IS NOT NULL ORDER BY 1").fetchall()]
    if not years:
        return 0
    archive_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for yr in years:
        dest, tmp = archive_dir / f"{prefix}_{yr}.parquet", archive_dir / f".{prefix}_{yr}.tmp.parquet"
        dest_esc, tmp_esc = str(dest).replace("'", "''"), str(tmp).replace("'", "''")
        src_q = f"SELECT {cols_sql} FROM {table} WHERE EXTRACT(YEAR FROM {date_expr}) = {yr}"
        if dest.exists():
            src_q = f"SELECT {cols_sql} FROM read_parquet('{dest_esc}') UNION ALL {src_q}"
        dedup_q = f"SELECT {cols_sql} FROM ({src_q}) QUALIFY ROW_NUMBER() OVER (PARTITION BY {partition_cols} ORDER BY {order_col} DESC) = 1"
        n_yr = int(conn.execute(f"SELECT COUNT(*) FROM {table} WHERE EXTRACT(YEAR FROM {date_expr}) = {yr}").fetchone()[0])
        try:
            conn.execute(f"COPY ({dedup_q}) TO '{tmp_esc}' (FORMAT PARQUET, COMPRESSION ZSTD)")
            tmp.replace(dest)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        total += n_yr
    return total


def compact_ledger(
    db_path: Path, *, deduplicate: bool = True, retain_days: int | None = None,
    ref_date: date | None = None, archive_dir: Path | None = None,
) -> dict[str, int]:
    """Deduplicate, optionally archive old rows to yearly ZSTD Parquet, and shrink DuckDB."""
    migrate_legacy_jsonl_if_needed(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Forecast ledger not found at {db_path}.")
    cutoff = (ref_date or date.today()) - timedelta(days=retain_days) if retain_days is not None else None
    eff_archive = archive_dir or (db_path.parent / "archive")

    src = duckdb.connect(str(db_path), read_only=True)
    try:
        has_f, has_r = _table_exists(src, "forecast_history"), _table_exists(src, "process_runs")
        f_before = int(src.execute("SELECT COUNT(*) FROM forecast_history").fetchone()[0]) if has_f else 0
        r_before = int(src.execute("SELECT COUNT(*) FROM process_runs").fetchone()[0]) if has_r else 0
        f_q = f"SELECT {_FC_SQL} FROM forecast_history" + (" QUALIFY ROW_NUMBER() OVER (PARTITION BY run_id, origin_date, horizon_days, category, item ORDER BY seq DESC) = 1" if deduplicate else "")
        r_q = f"SELECT {_RN_SQL} FROM process_runs" + (" QUALIFY ROW_NUMBER() OVER (PARTITION BY forecast_id ORDER BY seq DESC) = 1" if deduplicate else "")
        f_rows, r_rows = (src.execute(f_q).fetchall() if has_f else []), (src.execute(r_q).fetchall() if has_r else [])
    finally:
        src.close()
    f_arch_n = r_arch_n = 0
    mem = duckdb.connect(":memory:")
    try:
        ensure_ledger_schema(mem)
        if f_rows:
            mem.executemany(_INS_FC, f_rows)
        if r_rows:
            mem.executemany(_INS_RN, r_rows)
        if cutoff is not None:
            c_iso = cutoff.isoformat()
            mem.execute(f"CREATE TEMP TABLE _fa AS SELECT {_FC_SQL} FROM forecast_history WHERE origin_date < CAST(? AS DATE)", [c_iso])
            mem.execute(f"CREATE TEMP TABLE _ra AS SELECT {_RN_SQL} FROM process_runs WHERE {_RN_DATE} < CAST(? AS DATE)", [c_iso])
            f_arch_n = _archive_parquet_yearly(mem, "_fa", "origin_date", _FC_SQL, "run_id, origin_date, horizon_days, category, item", "predicted_at", eff_archive, "forecast_history")
            r_arch_n = _archive_parquet_yearly(mem, "_ra", _RN_DATE, _RN_SQL, "forecast_id", "started_at", eff_archive, "process_runs")
            f_keep = mem.execute(f"SELECT {_FC_SQL} FROM forecast_history WHERE origin_date >= CAST(? AS DATE) ORDER BY origin_date, horizon_days, category, item", [c_iso]).fetchall()
            r_keep = mem.execute(f"SELECT {_RN_SQL} FROM process_runs WHERE {_RN_DATE} >= CAST(? AS DATE) OR {_RN_DATE} IS NULL ORDER BY started_at, forecast_id", [c_iso]).fetchall()
        else:
            f_keep = mem.execute(f"SELECT {_FC_SQL} FROM forecast_history ORDER BY origin_date, horizon_days, category, item").fetchall()
            r_keep = mem.execute(f"SELECT {_RN_SQL} FROM process_runs ORDER BY started_at, forecast_id").fetchall()
    finally:
        mem.close()
    _write_tables_atomic(db_path, f_keep, r_keep, "compact")
    return {"forecasts_before": f_before, "forecasts_after": len(f_keep), "forecasts_archived": f_arch_n, "runs_before": r_before, "runs_after": len(r_keep), "runs_archived": r_arch_n}
