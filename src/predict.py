"""Point-in-Time inference CLI for generating future wholesale market price forecasts.

Usage:
    uv run predict
    uv run predict --out data/processed/forecasts.csv
    uv run predict --as-of 2026-10-24 --format json
    uv run predict --refresh --out data/processed/forecasts.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import yaml

from src.audit.provenance import (
    RunTracker,
    append_run_log,
    default_runs_path,
    summarize_data_snapshot,
    summarize_horizon_trace,
)
from src.audit.store import append_forecast_log, default_log_path, extract_origin_contexts
from src.features import build_features
from src.ingest.common import DEFAULT_DB_PATH, PROJECT_ROOT
from src.models import create_model

logger = logging.getLogger(__name__)

OUTPUT_COLUMNS = (
    "run_id", "origin_date", "horizon_days", "target_date", "category", "item",
    "current_price", "pred_price", "q10", "q50", "q90", "expected_change_pct", "days_since_last_trade",
)


def load_market_inputs(
    db_path: Path, *, items: Sequence[str] | None = None,
    categories: Sequence[str] | None = None, as_of: date | None = None,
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
        panel_df = conn.execute(f"SELECT * FROM market_daily_panel {where_sql} ORDER BY category, item, date", params).df()
        origins_df = conn.execute(
            f"SELECT * FROM item_daily_origins {where_sql} ORDER BY category, item, date, origin", params
        ).df() if "item_daily_origins" in tables else None
        weather_df = None
        if "weather_daily" in tables:
            w_sql = "SELECT * FROM weather_daily WHERE date <= CAST(? AS DATE) ORDER BY origin, date" if as_of is not None else "SELECT * FROM weather_daily ORDER BY origin, date"
            weather_df = conn.execute(w_sql, [as_of.isoformat()] if as_of is not None else []).df()
    finally:
        conn.close()

    panel_df["date"] = pd.to_datetime(panel_df["date"])
    if origins_df is not None and not origins_df.empty:
        origins_df["date"] = pd.to_datetime(origins_df["date"])
    if weather_df is not None and not weather_df.empty:
        weather_df["date"] = pd.to_datetime(weather_df["date"])
    return panel_df, weather_df, origins_df


def assemble_training_frame(
    panel_df: pd.DataFrame, feature_df: pd.DataFrame, horizon: int, as_of: date,
) -> pd.DataFrame:
    """Align origin features with real market-open targets strictly on target_date <= as_of."""
    df = feature_df.copy()
    df["origin_date"] = pd.to_datetime(df["date"])
    df["target_date"] = df["origin_date"] + np.timedelta64(horizon, "D")
    as_of_ts = pd.Timestamp(as_of)
    targets = panel_df.loc[
        panel_df["is_market_open"].astype(bool) & panel_df["observed_mid_price"].gt(0) & (pd.to_datetime(panel_df["date"]) <= as_of_ts),
        ["category", "item", "date", "observed_mid_price", "observed_quantity_kg"],
    ].copy()
    targets["target_date"] = pd.to_datetime(targets["date"])
    targets = targets.rename(columns={"observed_mid_price": "target_price", "observed_quantity_kg": "target_quantity_kg"}).drop(columns=["date"])
    origin_meta = panel_df[["category", "item", "date", "is_market_open"]].copy()
    origin_meta["origin_date"] = pd.to_datetime(origin_meta["date"])
    origin_meta = origin_meta.rename(columns={"is_market_open": "_open"}).drop(columns=["date"])
    sup = df.merge(origin_meta, on=["category", "item", "origin_date"], how="inner").merge(targets, on=["category", "item", "target_date"], how="inner")
    sup = sup.loc[sup["_open"].astype(bool) & (sup["target_date"] <= as_of_ts) & sup["ffill_mid_price"].gt(0) & sup["target_price"].gt(0)].drop(columns=["_open"])
    return sup.sort_values(["origin_date", "category", "item"]).reset_index(drop=True)


def _forecast_one_horizon(
    panel_df: pd.DataFrame, weather_df: pd.DataFrame | None, origins_df: pd.DataFrame | None,
    *, run_id: str, horizon: int, as_of: date, feature_cfg: dict[str, Any],
    model_cfg: dict[str, Any], components_out: dict[tuple[str, int, str, str], dict[str, float]] | None = None,
    tracker: RunTracker | None = None, max_days_since_last_trade: int | None = None,
) -> pd.DataFrame:
    t0 = time.perf_counter()
    feat_df, feat_cols = build_features(panel_df, weather_df, origins_df, feature_cfg, horizon)
    train_df = assemble_training_frame(panel_df, feat_df, horizon, as_of)
    feat_sec = time.perf_counter() - t0
    if train_df.empty:
        raise RuntimeError(f"Training frame is empty for horizon=+{horizon}d as_of={as_of}.")

    w_raw = train_df["target_quantity_kg"].to_numpy(dtype=np.float64)
    w_train = np.where(np.isfinite(w_raw) & (w_raw > 0), w_raw, 1.0)
    t1 = time.perf_counter()
    model = create_model(model_cfg)
    model.fit(train_df[feat_cols], train_df["target_price"].to_numpy(dtype=np.float64), sample_weight=w_train)
    fit_sec = time.perf_counter() - t1

    as_of_ts = pd.Timestamp(as_of)
    candidates = feat_df.loc[(pd.to_datetime(feat_df["date"]) <= as_of_ts) & feat_df["ffill_mid_price"].gt(0)].sort_values(["category", "item", "date"])
    latest = candidates.groupby(["category", "item"], as_index=False).tail(1).copy()
    if max_days_since_last_trade is not None:
        latest = latest.loc[pd.to_numeric(latest["days_since_last_trade"], errors="coerce").fillna(999999) <= max_days_since_last_trade].copy()
    if latest.empty:
        return pd.DataFrame(columns=list(OUTPUT_COLUMNS))

    t2 = time.perf_counter()
    pred = np.asarray(model.predict(latest[feat_cols]), dtype=np.float64)
    q_preds = model.predict_quantiles(latest[feat_cols], quantiles=(0.1, 0.5, 0.9))
    pred_sec = time.perf_counter() - t2
    cur = latest["ffill_mid_price"].to_numpy(dtype=np.float64)
    origin_dt = pd.to_datetime(latest["date"])
    origin_strs = origin_dt.dt.strftime("%Y-%m-%d").values
    cats, items = latest["category"].astype(str).values, latest["item"].astype(str).values
    if components_out is not None:
        comp_preds = model.predict_components(latest[feat_cols])
        for i in range(len(latest)):
            if comp_preds:
                components_out[(str(origin_strs[i]), horizon, str(cats[i]), str(items[i]))] = {
                    k: round(float(v[i]), 1) for k, v in comp_preds.items() if np.isfinite(float(v[i]))
                }
    pred_df = pd.DataFrame({
        "run_id": run_id, "origin_date": origin_strs, "horizon_days": horizon,
        "target_date": (origin_dt + np.timedelta64(horizon, "D")).dt.strftime("%Y-%m-%d").values,
        "category": cats, "item": items, "current_price": np.round(cur, 1), "pred_price": np.round(pred, 1),
        "q10": np.round(np.asarray(q_preds[0.1], dtype=np.float64), 1),
        "q50": np.round(np.asarray(q_preds[0.5], dtype=np.float64), 1),
        "q90": np.round(np.asarray(q_preds[0.9], dtype=np.float64), 1),
        "expected_change_pct": np.round((pred / cur - 1.0) * 100.0, 2),
        "days_since_last_trade": pd.to_numeric(latest["days_since_last_trade"], errors="coerce").fillna(0).astype(int).values,
    })
    if tracker is not None:
        tracker.add_horizon(summarize_horizon_trace(
            horizon, feat_cols, train_df, latest, pred_df,
            feature_sec=feat_sec, fit_sec=fit_sec, predict_sec=pred_sec,
            as_of=as_of, model_type=str(model_cfg.get("type", "unknown")),
        ))
    return pred_df


def generate_forecasts(
    config_path: Path, *, db_path: Path | None = None, as_of: date | None = None,
    horizons: Sequence[int] | None = None, log_path: Path | None = None,
    tracker: RunTracker | None = None, max_days_since_last_trade: int | None = None,
) -> pd.DataFrame:
    """Train configured model strictly up to as_of and forecast future horizons."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_id = str(config.get("run_id", config_path.stem))
    eff_horizons = [int(h) for h in (horizons or config.get("horizons", [7, 14]))]
    eff_db = db_path if db_path is not None else Path(config.get("db_path", DEFAULT_DB_PATH))
    if not eff_db.is_absolute():
        eff_db = PROJECT_ROOT / eff_db
    owns_tracker = tracker is None and log_path is not None
    eff_tracker = tracker or (RunTracker(config_path, run_id=run_id) if owns_tracker else None)
    if eff_tracker is not None:
        eff_tracker.set_code(config)

    t_load = time.perf_counter()
    data_cfg = config.get("data", {})
    panel_df, weather_df, origins_df = load_market_inputs(
        eff_db, items=data_cfg.get("items"), categories=data_cfg.get("categories"), as_of=as_of
    )
    if eff_tracker is not None:
        eff_tracker.add_stage("load_inputs", time.perf_counter() - t_load, meta={"panel_rows": len(panel_df)})
    if panel_df.empty:
        raise RuntimeError("No market panel rows available for the requested filters/as-of date.")

    eff_as_of = as_of if as_of is not None else panel_df["date"].max().date()
    if eff_tracker is not None:
        eff_tracker.set_data(summarize_data_snapshot(panel_df, weather_df, origins_df, db_path=eff_db, as_of=eff_as_of))
    cfg_max_stale = data_cfg.get("max_days_since_last_trade")
    eff_max_stale = max_days_since_last_trade if max_days_since_last_trade is not None else (int(cfg_max_stale) if cfg_max_stale is not None else None)
    feature_cfg, model_cfg = dict(config.get("features", {})), dict(config.get("model", {"type": "naive_last_week"}))
    comp_map: dict[tuple[str, int, str, str], dict[str, float]] = {}
    frames = [
        _forecast_one_horizon(
            panel_df, weather_df, origins_df, run_id=run_id, horizon=h, as_of=eff_as_of,
            feature_cfg=feature_cfg, model_cfg=model_cfg, components_out=comp_map, tracker=eff_tracker,
            max_days_since_last_trade=eff_max_stale,
        )
        for h in eff_horizons
    ]
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        raise RuntimeError(f"No forecasts generated as_of={eff_as_of}.")
    result = pd.concat(non_empty, ignore_index=True).loc[:, list(OUTPUT_COLUMNS)]
    result = result.sort_values(["horizon_days", "category", "item"]).reset_index(drop=True)
    if log_path is not None:
        fid = eff_tracker.forecast_id if eff_tracker is not None else None
        contexts = extract_origin_contexts(panel_df, weather_df, origins_df, result)
        append_forecast_log(log_path, result, config_path=config_path, contexts=contexts, components_by_key=comp_map, forecast_id=fid)
        if eff_tracker is not None:
            append_run_log(default_runs_path(log_path), eff_tracker.finalize("success", n_forecast_rows=len(result), as_of=eff_as_of))
        logger.info("Appended %d forecast rows to %s", len(result), log_path)
    return result


def write_forecasts(df: pd.DataFrame, *, out_path: Path | None = None, fmt: str | None = None) -> None:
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


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Point-in-Time wholesale price forecasts.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "production.yaml")
    parser.add_argument("--db", type=Path, default=None, help="Override DuckDB path.")
    parser.add_argument("--as-of", type=date.fromisoformat, default=None, help="Cutoff date (YYYY-MM-DD).")
    parser.add_argument("--horizons", nargs="+", type=int, default=None, help="Forecast horizons in days.")
    parser.add_argument("--out", type=Path, default=None, help="Output file path (.csv or .json).")
    parser.add_argument("--format", choices=["csv", "json", "table"], default=None, dest="fmt")
    parser.add_argument("--refresh", action="store_true", help="Refresh market and weather data first.")
    parser.add_argument("--refresh-start", type=date.fromisoformat, default=date(2023, 1, 1))
    parser.add_argument("--log-path", type=Path, default=None, help="Forecast JSONL ledger path.")
    parser.add_argument("--no-log", action="store_true", help="Skip appending predictions to the ledger.")
    parser.add_argument("--max-stale-days", type=int, default=None, help="Skip dormant items exceeding days_since_last_trade.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args, eff_log, tracker, stage = _parse_args(argv), None, None, "init"
    try:
        eff_db = args.db if args.db is not None else DEFAULT_DB_PATH
        if args.db is None and args.log_path is None and args.config.exists():
            cfg_db = Path((yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}).get("db_path", DEFAULT_DB_PATH))
            eff_db = cfg_db if cfg_db.is_absolute() else (PROJECT_ROOT / cfg_db)
        eff_log = None if args.no_log else (args.log_path or default_log_path(eff_db))
        if eff_log is not None:
            tracker = RunTracker(args.config, cli_args={"as_of": args.as_of.isoformat() if args.as_of else None, "horizons": args.horizons, "refresh": args.refresh})
        if args.refresh:
            from src.ingest.fetch_market import fetch_and_build_market_db
            from src.ingest.fetch_weather import fetch_and_load_weather

            stage, t_m = "refresh_market", time.perf_counter()
            fetch_and_build_market_db(args.refresh_start, date.today(), db_path=eff_db)
            if tracker:
                tracker.add_stage("refresh_market", time.perf_counter() - t_m)
            stage, t_w = "refresh_weather", time.perf_counter()
            fetch_and_load_weather(db_path=eff_db)
            if tracker:
                tracker.add_stage("refresh_weather", time.perf_counter() - t_w)
        stage = "forecast"
        df = generate_forecasts(args.config, db_path=args.db, as_of=args.as_of, horizons=args.horizons, log_path=eff_log, tracker=tracker, max_days_since_last_trade=args.max_stale_days)
        stage = "write_output"
        write_forecasts(df, out_path=args.out, fmt=args.fmt)
    except Exception as exc:
        if eff_log is not None and tracker is not None:
            append_run_log(default_runs_path(eff_log), tracker.finalize("failed", error=exc, failed_stage=stage, as_of=args.as_of))
        logger.error("Prediction failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
