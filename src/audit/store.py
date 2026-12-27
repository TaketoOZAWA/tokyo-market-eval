"""Forecast ledger storage (DuckDB default, JSONL compatible) and PIT origin contexts."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.audit._indexing import OriginsIndex, PanelOpenIndex, WeatherIndex
from src.audit._indexing import round_or_none as _round_or_none
from src.audit.ledger_db import (
    append_forecasts_db,
    append_run_db,
    is_duckdb_path,
    load_forecasts_db,
    load_runs_db,
)
from src.ingest.common import PROJECT_ROOT

__all__ = [
    "_compute_weighted_weather",
    "_round_or_none",
    "append_forecast_log",
    "append_run_log",
    "default_log_path",
    "default_runs_path",
    "extract_origin_contexts",
    "get_git_sha",
    "load_forecast_log",
    "load_run_logs",
]


def default_log_path(db_path: Path) -> Path:
    """Return default DuckDB forecast ledger path co-located with the market DB."""
    return db_path.parent / "forecasts" / "ledger.duckdb"


def default_runs_path(log_path: Path) -> Path:
    """Return process audit ledger path matching the forecast ledger backend."""
    return log_path if is_duckdb_path(log_path) else log_path.with_name("runs.jsonl")


@lru_cache(maxsize=1)
def get_git_sha() -> str:
    """Return current short git HEAD SHA, or 'unknown' outside a git repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5, check=True,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _compute_weighted_weather(
    weather_df: pd.DataFrame | None,
    weights: Mapping[str, float],
    start_exclusive: pd.Timestamp,
    end_inclusive: pd.Timestamp,
) -> dict[str, float | None] | None:
    return WeatherIndex.from_df(weather_df).weighted_summary(weights, start_exclusive, end_inclusive)


def extract_origin_contexts(
    panel_df: pd.DataFrame,
    weather_df: pd.DataFrame | None,
    origins_df: pd.DataFrame | None,
    forecast_df: pd.DataFrame,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Extract Point-in-Time context snapshots strictly using data on date <= origin_date."""
    if forecast_df.empty:
        return {}
    panel_idx = PanelOpenIndex.from_df(panel_df)
    origins_idx = OriginsIndex.from_df(origins_df)
    weather_idx = WeatherIndex.from_df(weather_df)

    contexts: dict[tuple[str, str, str], dict[str, Any]] = {}
    keys = forecast_df[["origin_date", "category", "item"]].drop_duplicates()
    for row in keys.itertuples(index=False):
        origin_str, cat, item = str(row.origin_date), str(row.category), str(row.item)
        origin_ts = pd.Timestamp(origin_str)
        start_7d = origin_ts - np.timedelta64(7, "D")
        start_28d = origin_ts - np.timedelta64(28, "D")
        q7_mean, _ = panel_idx.window_stats(cat, item, start_7d, origin_ts)
        q28_mean, p28_std = panel_idx.window_stats(cat, item, start_28d, origin_ts)
        top_origins = origins_idx.top_origins(cat, item, start_28d, origin_ts, top_k=3)
        weather_7d = weather_idx.weighted_summary(top_origins, start_7d, origin_ts)
        contexts[(origin_str, cat, item)] = {
            "qty_mean_7d": q7_mean,
            "qty_mean_28d": q28_mean,
            "price_std_28d": p28_std,
            "top_origins": top_origins,
            "weather_7d": weather_7d,
        }
    return contexts


def append_forecast_log(
    log_path: Path,
    forecast_df: pd.DataFrame,
    *,
    config_path: Path,
    contexts: Mapping[tuple[str, str, str], dict[str, Any]],
    components_by_key: Mapping[tuple[str, int, str, str], dict[str, float]] | None = None,
    forecast_id: str | None = None,
) -> Path:
    """Append forecast rows and Point-in-Time metadata to DuckDB or JSONL ledger."""
    now = datetime.now().astimezone()
    predicted_at = now.isoformat(timespec="seconds")
    sha = get_git_sha()
    try:
        cfg_label = str(config_path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        cfg_label = str(config_path)
    run_id = str(forecast_df["run_id"].iloc[0]) if not forecast_df.empty else "unknown"
    eff_fid = forecast_id or f"{now.strftime('%Y%m%dT%H%M%S')}_{run_id}_{sha}"

    payloads: list[dict[str, Any]] = []
    for rec in forecast_df.to_dict(orient="records"):
        ctx_key = (str(rec["origin_date"]), str(rec["category"]), str(rec["item"]))
        comp_key = (str(rec["origin_date"]), int(rec["horizon_days"]), str(rec["category"]), str(rec["item"]))
        payloads.append({
            "forecast_id": eff_fid,
            "predicted_at": predicted_at,
            "git_sha": sha,
            "config_path": cfg_label,
            **rec,
            "components": dict(components_by_key.get(comp_key, {})) if components_by_key else {},
            "origin_context": dict(contexts.get(ctx_key, {})),
        })

    if is_duckdb_path(log_path):
        return append_forecasts_db(log_path, payloads)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        for payload in payloads:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return log_path


def load_forecast_log(
    log_path: Path,
    *,
    dedupe: bool = True,
    run_id: str | None = None,
    horizon: int | None = None,
    since: date | None = None,
    until: date | None = None,
) -> list[dict[str, Any]]:
    """Read forecast records from DuckDB or JSONL with filtering and deduplication."""
    if is_duckdb_path(log_path):
        return load_forecasts_db(log_path, dedupe=dedupe, run_id=run_id, horizon=horizon, since=since, until=until)
    if not log_path.exists():
        raise FileNotFoundError(f"Forecast log not found at {log_path}. Run `uv run predict` first.")
    since_iso = since.isoformat() if since is not None else None
    until_iso = until.isoformat() if until is not None else None
    records: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            if run_id is not None and rec.get("run_id") != run_id:
                continue
            if horizon is not None and int(rec.get("horizon_days", -1)) != horizon:
                continue
            od = str(rec.get("origin_date", ""))
            if since_iso is not None and od < since_iso:
                continue
            if until_iso is not None and od > until_iso:
                continue
            records.append(rec)
    if not dedupe:
        return records
    latest: dict[tuple[str, str, int, str, str], dict[str, Any]] = {}
    for rec in records:
        key = (
            str(rec.get("run_id", "")), str(rec.get("origin_date", "")),
            int(rec.get("horizon_days", 0)), str(rec.get("category", "")), str(rec.get("item", "")),
        )
        latest[key] = rec
    return sorted(
        latest.values(),
        key=lambda r: (str(r["origin_date"]), int(r["horizon_days"]), str(r["category"]), str(r["item"])),
    )


def append_run_log(runs_path: Path, record: Mapping[str, Any]) -> Path:
    """Append one process audit record to DuckDB or runs.jsonl."""
    if is_duckdb_path(runs_path):
        return append_run_db(runs_path, record)
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    with runs_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
    return runs_path


def load_run_logs(
    runs_path: Path,
    *,
    run_id: str | None = None,
    since: date | None = None,
    until: date | None = None,
) -> list[dict[str, Any]]:
    """Load process audit records from DuckDB or runs.jsonl (returns [] if missing)."""
    if is_duckdb_path(runs_path):
        return load_runs_db(runs_path, run_id=run_id, since=since, until=until)
    if not runs_path.exists():
        return []
    since_iso = since.isoformat() if since is not None else None
    until_iso = until.isoformat() if until is not None else None
    rows: list[dict[str, Any]] = []
    with runs_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            if run_id is not None and rec.get("run_id") != run_id:
                continue
            r_date = str(rec.get("as_of") or str(rec.get("started_at") or "")[:10])
            if since_iso is not None and r_date and r_date < since_iso:
                continue
            if until_iso is not None and r_date and r_date > until_iso:
                continue
            rows.append(rec)
    return rows
