"""Post-hoc forecast scoring, root-cause attribution, and improvement summaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.audit.store import _compute_weighted_weather, _round_or_none

CAUSE_PRIORITY = (
    "supply_shock",
    "weather_shock",
    "origin_shift",
    "model_bias",
    "interval_miss",
)


def load_audit_tables(
    db_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, date]:
    """Load market panel, origin counts, weather table, and latest panel date."""
    if not db_path.exists():
        raise FileNotFoundError(
            f"DuckDB not found at {db_path}. Run `uv run python -m src.ingest.fetch_market` first."
        )
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        panel_df = conn.execute(
            "SELECT category, item, date, is_market_open, observed_mid_price, observed_quantity_kg "
            "FROM market_daily_panel ORDER BY category, item, date"
        ).df()
        origins_df = (
            conn.execute("SELECT category, item, date, origin, n_rows FROM item_daily_origins").df()
            if "item_daily_origins" in tables
            else None
        )
        weather_df = (
            conn.execute(
                "SELECT origin, date, temp_mean, precip_sum, sunshine_sec FROM weather_daily"
            ).df()
            if "weather_daily" in tables
            else None
        )
    finally:
        conn.close()

    if panel_df.empty:
        raise RuntimeError("market_daily_panel is empty.")
    panel_df["date"] = pd.to_datetime(panel_df["date"])
    if origins_df is not None and not origins_df.empty:
        origins_df["date"] = pd.to_datetime(origins_df["date"])
    if weather_df is not None and not weather_df.empty:
        weather_df["date"] = pd.to_datetime(weather_df["date"])
    return panel_df, weather_df, origins_df, panel_df["date"].max().date()


def _origin_tv_distance(
    orig_df: pd.DataFrame | None,
    cat: str,
    item: str,
    origin_ts: pd.Timestamp,
    target_ts: pd.Timestamp,
    baseline_shares: Mapping[str, float],
) -> float | None:
    if orig_df is None or orig_df.empty or not baseline_shares:
        return None
    sub = orig_df.loc[
        (orig_df["category"] == cat)
        & (orig_df["item"] == item)
        & (orig_df["date"] > origin_ts)
        & (orig_df["date"] <= target_ts)
    ]
    if sub.empty:
        return None
    totals = sub.groupby("origin")["n_rows"].sum()
    denom = float(totals.sum())
    if denom <= 0:
        return None
    real_shares = {str(k): float(v) / denom for k, v in totals.items()}
    all_keys = set(baseline_shares) | set(real_shares)
    return 0.5 * sum(abs(real_shares.get(k, 0.0) - float(baseline_shares.get(k, 0.0))) for k in all_keys)


def _diagnose_causes(
    *,
    panel_df: pd.DataFrame,
    weather_df: pd.DataFrame | None,
    origins_df: pd.DataFrame | None,
    cat: str,
    item: str,
    origin_ts: pd.Timestamp,
    target_ts: pd.Timestamp,
    actual_qty: float | None,
    ctx: Mapping[str, Any],
    ape: float,
    in_interval: bool,
    error_threshold: float,
) -> tuple[list[str], str, dict[str, float | None]]:
    causes: list[str] = []
    evidence: dict[str, float | None] = {
        "qty_change_pct": None,
        "window_qty_change_pct": None,
        "temp_delta_c": None,
        "precip_total_mm": None,
        "sunshine_ratio": None,
        "origin_tv_dist": None,
    }

    base_qty = ctx.get("qty_mean_28d") or ctx.get("qty_mean_7d")
    if base_qty is not None and float(base_qty) > 0:
        b_q = float(base_qty)
        if actual_qty is not None and np.isfinite(actual_qty):
            evidence["qty_change_pct"] = _round_or_none((actual_qty - b_q) / b_q, 3)
        win_p = panel_df.loc[
            (panel_df["category"] == cat)
            & (panel_df["item"] == item)
            & (panel_df["date"] > origin_ts)
            & (panel_df["date"] <= target_ts)
            & panel_df["is_market_open"].astype(bool)
        ]
        win_q = pd.to_numeric(win_p["observed_quantity_kg"], errors="coerce").dropna()
        if not win_q.empty:
            evidence["window_qty_change_pct"] = _round_or_none((float(win_q.mean()) - b_q) / b_q, 3)
        qc = evidence["qty_change_pct"]
        wqc = evidence["window_qty_change_pct"]
        if (qc is not None and abs(qc) >= 0.30) or (wqc is not None and abs(wqc) >= 0.25):
            causes.append("supply_shock")

    base_w = ctx.get("weather_7d")
    top_origins = ctx.get("top_origins") or {}
    real_w = _compute_weighted_weather(weather_df, top_origins, origin_ts, target_ts)
    if real_w is not None:
        if real_w.get("precip_sum") is not None:
            evidence["precip_total_mm"] = _round_or_none(real_w["precip_sum"], 1)
        if base_w:
            if real_w.get("temp_mean") is not None and base_w.get("temp_mean") is not None:
                evidence["temp_delta_c"] = _round_or_none(real_w["temp_mean"] - base_w["temp_mean"], 2)
            b_sun = base_w.get("sunshine_sec")
            r_sun = real_w.get("sunshine_sec")
            if b_sun is not None and r_sun is not None and float(b_sun) > 0:
                evidence["sunshine_ratio"] = _round_or_none(float(r_sun) / float(b_sun), 2)
        td = evidence["temp_delta_c"]
        pr = evidence["precip_total_mm"]
        sr = evidence["sunshine_ratio"]
        if (td is not None and abs(td) >= 4.0) or (pr is not None and pr >= 50.0) or (sr is not None and sr <= 0.50):
            causes.append("weather_shock")

    tv = _origin_tv_distance(origins_df, cat, item, origin_ts, target_ts, top_origins)
    evidence["origin_tv_dist"] = _round_or_none(tv, 3)
    if tv is not None and tv >= 0.35:
        causes.append("origin_shift")

    flagged = bool(ape >= error_threshold or not in_interval)
    if not in_interval:
        causes.append("interval_miss")
    if flagged and not any(c in {"supply_shock", "weather_shock", "origin_shift"} for c in causes):
        causes.append("model_bias")

    if not flagged:
        return causes, "ok", evidence
    primary = next((c for c in CAUSE_PRIORITY if c in causes), causes[0])
    return causes, primary, evidence


def evaluate_forecast_records(
    records: Sequence[Mapping[str, Any]],
    panel_df: pd.DataFrame,
    weather_df: pd.DataFrame | None,
    origins_df: pd.DataFrame | None,
    *,
    db_max_date: date,
    error_threshold: float = 0.15,
) -> list[dict[str, Any]]:
    """Match forecast records against actual open-day outcomes and attribute misses."""
    lookup: dict[tuple[str, str, date], tuple[bool, float | None, float | None]] = {}
    for row in panel_df.itertuples(index=False):
        d = pd.Timestamp(row.date).date()
        obs_p = float(row.observed_mid_price) if pd.notna(row.observed_mid_price) else None
        obs_q = float(row.observed_quantity_kg) if pd.notna(row.observed_quantity_kg) else None
        lookup[(str(row.category), str(row.item), d)] = (bool(row.is_market_open), obs_p, obs_q)

    results: list[dict[str, Any]] = []
    for rec in records:
        out = dict(rec)
        target_d = date.fromisoformat(str(rec["target_date"]))
        origin_d = date.fromisoformat(str(rec["origin_date"]))
        if target_d > db_max_date:
            out.update({"status": "pending", "flagged": False, "causes": [], "primary_cause": "pending", "evidence": {}})
            results.append(out)
            continue

        obs = lookup.get((str(rec["category"]), str(rec["item"]), target_d))
        if obs is None or not obs[0] or obs[1] is None or obs[1] <= 0:
            out.update({"status": "market_closed", "flagged": False, "causes": ["market_closed"], "primary_cause": "market_closed", "evidence": {}})
            results.append(out)
            continue

        actual_p, actual_q = obs[1], obs[2]
        pred_p, cur_p = float(rec["pred_price"]), float(rec["current_price"])
        q10, q90 = float(rec["q10"]), float(rec["q90"])
        err = pred_p - actual_p
        abs_err = abs(err)
        ape = abs_err / actual_p
        in_iv = q10 <= actual_p <= q90
        pos = "inside" if in_iv else ("below_q10" if actual_p < q10 else "above_q90")
        comp_ape = {
            k: round(abs(float(v) - actual_p) / actual_p, 4)
            for k, v in (rec.get("components") or {}).items()
            if v is not None and np.isfinite(float(v))
        }
        causes, primary, evidence = _diagnose_causes(
            panel_df=panel_df, weather_df=weather_df, origins_df=origins_df,
            cat=str(rec["category"]), item=str(rec["item"]),
            origin_ts=pd.Timestamp(origin_d), target_ts=pd.Timestamp(target_d),
            actual_qty=actual_q, ctx=rec.get("origin_context") or {},
            ape=ape, in_interval=in_iv, error_threshold=error_threshold,
        )
        out.update({
            "status": "evaluated",
            "actual_price": round(actual_p, 2),
            "actual_qty_kg": _round_or_none(actual_q, 1),
            "error": round(err, 2),
            "abs_error": round(abs_err, 2),
            "ape": round(ape, 4),
            "signed_pct_error": round(err / actual_p, 4),
            "naive_abs_error": round(abs(cur_p - actual_p), 2),
            "beat_naive": abs_err < abs(cur_p - actual_p),
            "in_interval": in_iv,
            "interval_position": pos,
            "component_ape": comp_ape,
            "flagged": bool(ape >= error_threshold or not in_iv),
            "causes": causes,
            "primary_cause": primary,
            "evidence": evidence,
        })
        results.append(out)
    return results
