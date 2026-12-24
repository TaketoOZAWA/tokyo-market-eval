"""Input loading and output serialization helpers for Point-in-Time inference."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)

OUTPUT_COLUMNS = (
    "run_id",
    "origin_date",
    "horizon_days",
    "target_date",
    "category",
    "item",
    "current_price",
    "pred_price",
    "q10",
    "q50",
    "q90",
    "expected_change_pct",
    "days_since_last_trade",
)


def load_market_inputs(
    db_path: Path,
    *,
    items: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
    as_of: date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """Load market panel, origins, and weather strictly filtered to date <= as_of."""
    if not db_path.exists():
        raise FileNotFoundError(
            f"DuckDB not found at {db_path}. Run `uv run python -m src.ingest.fetch_market` first."
        )

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        clauses, params = [], []
        if items:
            clauses.append(f"item IN ({', '.join(['?'] * len(items))})")
            params.extend(items)
        if categories:
            clauses.append(f"category IN ({', '.join(['?'] * len(categories))})")
            params.extend(categories)
        if as_of is not None:
            clauses.append("date <= CAST(? AS DATE)")
            params.append(as_of.isoformat())
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        panel_df = conn.execute(
            f"SELECT * FROM market_daily_panel {where_sql} ORDER BY category, item, date", params
        ).df()
        origins_df = (
            conn.execute(
                f"SELECT * FROM item_daily_origins {where_sql} ORDER BY category, item, date, origin",
                params,
            ).df()
            if "item_daily_origins" in tables
            else None
        )
        weather_df = None
        if "weather_daily" in tables:
            w_sql = (
                "SELECT * FROM weather_daily WHERE date <= CAST(? AS DATE) ORDER BY origin, date"
                if as_of is not None
                else "SELECT * FROM weather_daily ORDER BY origin, date"
            )
            weather_df = conn.execute(w_sql, [as_of.isoformat()] if as_of is not None else []).df()
    finally:
        conn.close()

    panel_df["date"] = pd.to_datetime(panel_df["date"])
    if origins_df is not None and not origins_df.empty:
        origins_df["date"] = pd.to_datetime(origins_df["date"])
    if weather_df is not None and not weather_df.empty:
        weather_df["date"] = pd.to_datetime(weather_df["date"])
    return panel_df, weather_df, origins_df


def write_forecasts(
    df: pd.DataFrame, *, out_path: Path | None = None, fmt: str | None = None
) -> None:
    """Serialize forecast DataFrame as CSV, JSON, or human-readable stdout table."""
    eff_fmt = fmt or (("json" if out_path.suffix.lower() == ".json" else "csv") if out_path else "table")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if eff_fmt == "json":
            out_path.write_text(df.to_json(orient="records", indent=2, force_ascii=False), encoding="utf-8")
        else:
            df.to_csv(out_path, index=False)
        logger.info("Wrote %d forecast rows (%s) to %s", len(df), eff_fmt, out_path)
    elif eff_fmt == "json":
        print(df.to_json(orient="records", indent=2, force_ascii=False))
    elif eff_fmt == "csv":
        print(df.to_csv(index=False), end="")
    else:
        print(df.to_string(index=False))
