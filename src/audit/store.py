"""Append-only JSONL forecast ledger and Point-in-Time origin context snapshots."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ingest.common import PROJECT_ROOT


def default_log_path(db_path: Path) -> Path:
    """Return default forecast ledger path co-located with the DuckDB file."""
    return db_path.parent / "forecasts" / "history.jsonl"


@lru_cache(maxsize=1)
def get_git_sha() -> str:
    """Return current short git HEAD SHA, or 'unknown' outside a git repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        sha = out.stdout.strip()
        return sha or "unknown"
    except Exception:
        return "unknown"


def _round_or_none(val: Any, digits: int = 2) -> float | None:
    if val is None:
        return None
    f = float(val)
    return round(f, digits) if np.isfinite(f) else None


def _compute_weighted_weather(
    weather_df: pd.DataFrame | None,
    weights: Mapping[str, float],
    start_exclusive: pd.Timestamp,
    end_inclusive: pd.Timestamp,
) -> dict[str, float | None] | None:
    if weather_df is None or weather_df.empty:
        return None
    w_dt = pd.to_datetime(weather_df["date"])
    sub = weather_df.loc[(w_dt > start_exclusive) & (w_dt <= end_inclusive)]
    if sub.empty:
        return None
    eff_w = dict(weights) if weights else {"東京": 1.0}
    sub_w = sub.loc[sub["origin"].isin(eff_w.keys())].copy()
    if sub_w.empty:
        sub_w = sub.loc[sub["origin"] == "東京"].copy()
        eff_w = {"東京": 1.0}
    if sub_w.empty:
        return None

    agg = sub_w.groupby("origin", as_index=False).agg(
        temp_mean=("temp_mean", "mean"),
        precip_sum=("precip_sum", "sum"),
        sunshine_sec=("sunshine_sec", "mean"),
    )
    w_arr = np.array([float(eff_w.get(o, 0.0)) for o in agg["origin"]], dtype=np.float64)
    if not np.any(w_arr > 0):
        return None
    w_arr = w_arr / np.sum(w_arr)

    def _wmean(col: str) -> float | None:
        vals = pd.to_numeric(agg[col], errors="coerce").to_numpy(dtype=np.float64)
        mask = np.isfinite(vals)
        if not np.any(mask):
            return None
        wm = w_arr[mask]
        return _round_or_none(float(np.sum(wm * vals[mask]) / np.sum(wm)), 2)

    return {
        "temp_mean": _wmean("temp_mean"),
        "precip_sum": _wmean("precip_sum"),
        "sunshine_sec": _wmean("sunshine_sec"),
    }


def extract_origin_contexts(
    panel_df: pd.DataFrame,
    weather_df: pd.DataFrame | None,
    origins_df: pd.DataFrame | None,
    forecast_df: pd.DataFrame,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Extract Point-in-Time context snapshots strictly using data on date <= origin_date."""
    if forecast_df.empty:
        return {}

    p_dt = pd.to_datetime(panel_df["date"])
    panel = panel_df.assign(_dt=p_dt)
    orig = (
        origins_df.assign(_dt=pd.to_datetime(origins_df["date"]))
        if origins_df is not None and not origins_df.empty
        else None
    )
    weather = (
        weather_df.assign(_dt=pd.to_datetime(weather_df["date"]))
        if weather_df is not None and not weather_df.empty
        else None
    )

    contexts: dict[tuple[str, str, str], dict[str, Any]] = {}
    keys = forecast_df[["origin_date", "category", "item"]].drop_duplicates()
    for row in keys.itertuples(index=False):
        origin_str, cat, item = str(row.origin_date), str(row.category), str(row.item)
        origin_ts = pd.Timestamp(origin_str)
        start_7d = origin_ts - np.timedelta64(7, "D")
        start_28d = origin_ts - np.timedelta64(28, "D")

        item_p = panel.loc[
            (panel["category"] == cat)
            & (panel["item"] == item)
            & (panel["_dt"] <= origin_ts)
            & panel["is_market_open"].astype(bool)
        ]
        p_7 = item_p.loc[item_p["_dt"] > start_7d]
        p_28 = item_p.loc[item_p["_dt"] > start_28d]

        q7 = pd.to_numeric(p_7["observed_quantity_kg"], errors="coerce").dropna()
        q28 = pd.to_numeric(p_28["observed_quantity_kg"], errors="coerce").dropna()
        pr28 = pd.to_numeric(p_28["observed_mid_price"], errors="coerce").dropna()

        top_origins: dict[str, float] = {}
        if orig is not None:
            o_sub = orig.loc[
                (orig["category"] == cat)
                & (orig["item"] == item)
                & (orig["_dt"] > start_28d)
                & (orig["_dt"] <= origin_ts)
            ]
            if not o_sub.empty:
                totals = o_sub.groupby("origin")["n_rows"].sum().sort_values(ascending=False)
                total_n = float(totals.sum())
                if total_n > 0:
                    top_s = totals.head(3)
                    top_origins = {str(k): round(float(v) / total_n, 4) for k, v in top_s.items()}

        weather_7d = _compute_weighted_weather(weather, top_origins, start_7d, origin_ts)
        contexts[(origin_str, cat, item)] = {
            "qty_mean_7d": _round_or_none(q7.mean(), 1) if not q7.empty else None,
            "qty_mean_28d": _round_or_none(q28.mean(), 1) if not q28.empty else None,
            "price_std_28d": _round_or_none(pr28.std(ddof=0), 2) if len(pr28) >= 2 else None,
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
    """Append forecast rows and Point-in-Time metadata to the JSONL ledger."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    predicted_at = now.isoformat(timespec="seconds")
    sha = get_git_sha()
    try:
        cfg_label = str(config_path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        cfg_label = str(config_path)

    run_id = str(forecast_df["run_id"].iloc[0]) if not forecast_df.empty else "unknown"
    eff_fid = forecast_id or f"{now.strftime('%Y%m%dT%H%M%S')}_{run_id}_{sha}"

    lines: list[str] = []
    for rec in forecast_df.to_dict(orient="records"):
        ctx_key = (str(rec["origin_date"]), str(rec["category"]), str(rec["item"]))
        comp_key = (str(rec["origin_date"]), int(rec["horizon_days"]), str(rec["category"]), str(rec["item"]))
        payload: dict[str, Any] = {
            "forecast_id": eff_fid,
            "predicted_at": predicted_at,
            "git_sha": sha,
            "config_path": cfg_label,
            **rec,
            "components": dict(components_by_key.get(comp_key, {})) if components_by_key else {},
            "origin_context": dict(contexts.get(ctx_key, {})),
        }
        lines.append(json.dumps(payload, ensure_ascii=False))

    with log_path.open("a", encoding="utf-8") as fh:
        for ln in lines:
            fh.write(ln + "\n")
    return log_path


def load_forecast_log(
    log_path: Path,
    *,
    dedupe: bool = True,
    run_id: str | None = None,
    horizon: int | None = None,
) -> list[dict[str, Any]]:
    """Read forecast records from JSONL ledger with optional filtering and deduplication."""
    if not log_path.exists():
        raise FileNotFoundError(
            f"Forecast log not found at {log_path}. Run `uv run predict` first."
        )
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
            records.append(rec)

    if not dedupe:
        return records
    latest: dict[tuple[str, str, int, str, str], dict[str, Any]] = {}
    for rec in records:
        key = (
            str(rec.get("run_id", "")),
            str(rec.get("origin_date", "")),
            int(rec.get("horizon_days", 0)),
            str(rec.get("category", "")),
            str(rec.get("item", "")),
        )
        latest[key] = rec
    return sorted(
        latest.values(),
        key=lambda r: (str(r["origin_date"]), int(r["horizon_days"]), str(r["category"]), str(r["item"])),
    )
