"""Evaluation harness entry point for tokyo-market-eval.

Usage:
    uv run eval --config configs/baseline.yaml [--record] [--db data/market.duckdb]
    uv run python -m eval.run_eval --config configs/baseline.yaml [--record]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import yaml

from eval.leak_check import run_all_leak_checks
from eval.metrics import compute_all_metrics, wmape
from eval.split import generate_walk_forward_folds, slice_fold_data
from src.features import build_features
from src.models import create_model

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "market.duckdb"
SCOREBOARD_PATH = PROJECT_ROOT / "experiments" / "scoreboard.md"
LOGS_DIR = PROJECT_ROOT / "experiments" / "logs"

SCOREBOARD_HEADER = (
    "| Run ID | Date | Model / Experiment | Horizon | wMAPE (↓) | RMSE (↓) | "
    "MAE (↓) | Pinball (↓) | vs Baseline | Notes |"
)
SCOREBOARD_SEP = "|---|---|---|---|---:|---:|---:|---:|---:|---|"


def _load_data_from_duckdb(
    db_path: Path,
    items: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    if not db_path.exists():
        raise FileNotFoundError(
            f"DuckDB not found at {db_path}. Run `uv run python -m src.ingest.fetch_market` first."
        )

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        where_clauses: list[str] = []
        params: list[Any] = []
        if items:
            placeholders = ", ".join(["?"] * len(items))
            where_clauses.append(f"item IN ({placeholders})")
            params.extend(items)
        if categories:
            placeholders = ", ".join(["?"] * len(categories))
            where_clauses.append(f"category IN ({placeholders})")
            params.extend(categories)
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        panel_df = conn.execute(
            f"SELECT * FROM market_daily_panel {where_sql} ORDER BY category, item, date",
            params,
        ).df()

        origins_df = None
        if "item_daily_origins" in tables:
            origins_df = conn.execute(
                f"SELECT * FROM item_daily_origins {where_sql} ORDER BY category, item, date, origin",
                params,
            ).df()

        weather_df = None
        if "weather_daily" in tables:
            weather_df = conn.execute(
                "SELECT * FROM weather_daily ORDER BY origin, date"
            ).df()
    finally:
        conn.close()

    panel_df["date"] = pd.to_datetime(panel_df["date"])
    if origins_df is not None and not origins_df.empty:
        origins_df["date"] = pd.to_datetime(origins_df["date"])
    if weather_df is not None and not weather_df.empty:
        weather_df["date"] = pd.to_datetime(weather_df["date"])
    return panel_df, weather_df, origins_df


def _assemble_supervised_dataset(
    panel_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Align features at origin_date t with real market-open target at t + horizon."""
    df = feature_df.copy()
    df["origin_date"] = pd.to_datetime(df["date"])
    df["target_date"] = df["origin_date"] + pd.Timedelta(days=horizon)

    targets = panel_df.loc[
        panel_df["is_market_open"].astype(bool) & panel_df["observed_mid_price"].gt(0),
        ["category", "item", "date", "observed_mid_price", "observed_quantity_kg"],
    ].copy()
    targets["target_date"] = pd.to_datetime(targets["date"])
    targets = targets.rename(
        columns={
            "observed_mid_price": "target_price",
            "observed_quantity_kg": "target_quantity_kg",
        }
    ).drop(columns=["date"])

    # Join origin openness flag strictly for filtering valid forecast origin days
    origin_meta = panel_df[["category", "item", "date", "is_market_open"]].copy()
    origin_meta["origin_date"] = pd.to_datetime(origin_meta["date"])
    origin_meta = origin_meta.rename(columns={"is_market_open": "_origin_is_open"}).drop(
        columns=["date"]
    )

    sup = df.merge(origin_meta, on=["category", "item", "origin_date"], how="inner")
    sup = sup.merge(targets, on=["category", "item", "target_date"], how="inner")

    # Forecast after market close on open days where current price exists,
    # evaluated only on actual market-open future target dates.
    sup = sup.loc[
        sup["_origin_is_open"].astype(bool)
        & sup["ffill_mid_price"].notna()
        & (sup["ffill_mid_price"] > 0)
        & sup["target_price"].notna()
        & (sup["target_price"] > 0)
    ].drop(columns=["_origin_is_open"])

    sup = sup.sort_values(["origin_date", "category", "item"]).reset_index(drop=True)
    return sup


def _build_item_breakdown(oos_df: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (cat, item), g in oos_df.groupby(["category", "item"]):
        w = g["target_quantity_kg"].to_numpy(dtype=np.float64)
        w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
        y_true = g["target_price"].to_numpy(dtype=np.float64)
        y_pred = g["pred_price"].to_numpy(dtype=np.float64)
        y_base = g["baseline_pred"].to_numpy(dtype=np.float64)

        m_wmape = wmape(y_true, y_pred, w)
        b_wmape = wmape(y_true, y_base, w)
        vs_base = (m_wmape - b_wmape) / b_wmape * 100.0 if b_wmape > 0 else float("nan")
        rows.append(
            {
                "category": str(cat),
                "item": str(item),
                "n_samples": int(len(g)),
                "wmape": round(m_wmape, 6),
                "baseline_wmape": round(b_wmape, 6),
                "vs_baseline_pct": round(vs_base, 2),
                "mae": round(float(np.mean(np.abs(y_true - y_pred))), 2),
                "mean_target_price": round(float(np.mean(y_true)), 2),
            }
        )
    rows.sort(key=lambda r: r["wmape"], reverse=True)
    return rows


def _update_scoreboard(records: Sequence[dict[str, Any]], scoreboard_path: Path = SCOREBOARD_PATH) -> None:
    scoreboard_path.parent.mkdir(parents=True, exist_ok=True)
    existing_lines: list[str] = []
    if scoreboard_path.exists():
        existing_lines = scoreboard_path.read_text(encoding="utf-8").splitlines()

    if not existing_lines or not any(line.startswith("| Run ID |") for line in existing_lines):
        header_lines = [
            "# Experiment Scoreboard",
            "",
            "Out-of-sample Walk-Forward evaluation results generated by `eval/run_eval.py`.",
            "Detailed per-fold and per-item diagnostics are stored in `experiments/logs/<run_id>.json`.",
            "",
            SCOREBOARD_HEADER,
            SCOREBOARD_SEP,
        ]
        table_rows: list[str] = []
    else:
        sep_idx = next(i for i, line in enumerate(existing_lines) if line.startswith("|---"))
        header_lines = existing_lines[: sep_idx + 1]
        table_rows = [line for line in existing_lines[sep_idx + 1 :] if line.strip().startswith("|")]

    new_keys = {(r["run_id"], r["horizon_label"]) for r in records}
    kept_rows: list[str] = []
    for row in table_rows:
        parts = [p.strip() for p in row.strip().strip("|").split("|")]
        if len(parts) >= 4:
            rid = parts[0].strip("`")
            h_lbl = parts[3]
            if (rid, h_lbl) in new_keys:
                continue
        kept_rows.append(row)

    for r in records:
        line = (
            f"| `{r['run_id']}` | {r['date']} | {r['experiment_name']} | {r['horizon_label']} | "
            f"{r['wmape'] * 100:.2f}% | {r['rmse']:.1f} | {r['mae']:.1f} | {r['pinball_loss']:.1f} | "
            f"{r['vs_baseline_pct']:+.2f}% | {r['notes']} |"
        )
        kept_rows.append(line)

    scoreboard_path.write_text("\n".join(header_lines + kept_rows) + "\n", encoding="utf-8")
    logger.info("Updated scoreboard: %s", scoreboard_path)


def _evaluate_horizon(
    panel_df: pd.DataFrame,
    weather_df: pd.DataFrame | None,
    origins_df: pd.DataFrame | None,
    config: dict[str, Any],
    horizon: int,
) -> dict[str, Any]:
    feature_cfg = dict(config.get("features", {}))
    model_cfg = dict(config.get("model", {"type": "naive_last_week"}))
    eval_cfg = dict(config.get("eval", {}))
    quantiles = tuple(float(q) for q in eval_cfg.get("quantiles", [0.1, 0.5, 0.9]))

    feature_df, feature_cols = build_features(panel_df, weather_df, origins_df, feature_cfg, horizon)
    supervised_df = _assemble_supervised_dataset(panel_df, feature_df, horizon)

    if supervised_df.empty:
        raise RuntimeError(f"Supervised dataset is empty for horizon=+{horizon}d")

    min_date = supervised_df["origin_date"].min().date()
    max_date = supervised_df["origin_date"].max().date()
    folds = generate_walk_forward_folds(
        min_date=min_date,
        max_date=max_date,
        horizon=horizon,
        min_train_days=int(eval_cfg.get("min_train_days", 365)),
        test_window_days=int(eval_cfg.get("test_window_days", 30)),
        step_days=int(eval_cfg.get("step_days", 30)),
        eval_start=eval_cfg.get("eval_start"),
        eval_end=eval_cfg.get("eval_end"),
    )
    if not folds:
        raise RuntimeError(f"No Walk-Forward folds generated for {min_date} .. {max_date}")

    # Cutoff for causality perturbation: pick a date ~75% through panel date range
    panel_dates = sorted(pd.to_datetime(panel_df["date"]).dt.date.unique())
    cutoff_idx = max(0, min(len(panel_dates) - 2, int(len(panel_dates) * 0.75)))
    cutoff_date = panel_dates[cutoff_idx]
    if cutoff_date >= panel_dates[-1]:
        cutoff_date = panel_dates[-1] - timedelta(days=1)

    leak_result = run_all_leak_checks(
        panel_df=panel_df,
        weather_df=weather_df,
        origins_df=origins_df,
        feature_fn=build_features,
        feature_config=feature_cfg,
        feature_cols=feature_cols,
        supervised_df=supervised_df,
        folds=folds,
        horizon=horizon,
        cutoff_date=cutoff_date,
    )
    if not leak_result.passed:
        raise RuntimeError(f"LEAK CHECK FAILED (horizon=+{horizon}d): {leak_result.errors}")

    oos_chunks: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, Any]] = []

    for fold in folds:
        train_df, test_df = slice_fold_data(supervised_df, fold)
        if train_df.empty or test_df.empty:
            continue

        X_train = train_df[feature_cols]
        y_train = train_df["target_price"].to_numpy(dtype=np.float64)
        w_train = train_df["target_quantity_kg"].to_numpy(dtype=np.float64)
        w_train = np.where(np.isfinite(w_train) & (w_train > 0), w_train, 1.0)

        X_test = test_df[feature_cols]
        y_test = test_df["target_price"].to_numpy(dtype=np.float64)
        w_test = test_df["target_quantity_kg"].to_numpy(dtype=np.float64)
        w_test = np.where(np.isfinite(w_test) & (w_test > 0), w_test, 1.0)

        # Fixed reference baseline: Naive persistence (last week same weekday for +7d)
        baseline_model = create_model({"type": "naive_last_week"})
        baseline_model.fit(X_train, y_train, sample_weight=w_train)
        base_pred = np.asarray(baseline_model.predict(X_test), dtype=np.float64)

        # Candidate model
        model = create_model(model_cfg)
        model.fit(X_train, y_train, sample_weight=w_train)
        y_pred = np.asarray(model.predict(X_test), dtype=np.float64)
        q_preds = model.predict_quantiles(X_test, quantiles=quantiles)

        fold_metrics = compute_all_metrics(
            y_test, y_pred, weights=w_test, quantile_preds=q_preds, quantiles=quantiles
        )
        base_fold_wmape = wmape(y_test, base_pred, sample_weight=w_test)
        fold_vs_base = (
            (fold_metrics["wmape"] - base_fold_wmape) / base_fold_wmape * 100.0
            if base_fold_wmape > 0
            else float("nan")
        )

        fold_summaries.append(
            {
                "fold_id": fold.fold_id,
                "train_max_origin": fold.train_max_origin.isoformat(),
                "test_start": fold.test_start.isoformat(),
                "test_end": fold.test_end.isoformat(),
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
                "wmape": round(fold_metrics["wmape"], 6),
                "baseline_wmape": round(base_fold_wmape, 6),
                "vs_baseline_pct": round(fold_vs_base, 2),
                "rmse": round(fold_metrics["rmse"], 3),
                "mae": round(fold_metrics["mae"], 3),
                "pinball_loss": round(fold_metrics["pinball_loss"], 3),
            }
        )

        chunk = pd.DataFrame(
            {
                "fold_id": fold.fold_id,
                "category": test_df["category"].values,
                "item": test_df["item"].values,
                "origin_date": test_df["origin_date"].values,
                "target_date": test_df["target_date"].values,
                "target_price": y_test,
                "target_quantity_kg": w_test,
                "pred_price": y_pred,
                "baseline_pred": base_pred,
            }
        )
        for q, qv in q_preds.items():
            chunk[f"pred_q{int(round(q * 100)):02d}"] = np.asarray(qv, dtype=np.float64)
        oos_chunks.append(chunk)

    if not oos_chunks:
        raise RuntimeError(f"All Walk-Forward folds were empty for horizon=+{horizon}d")

    oos_df = pd.concat(oos_chunks, ignore_index=True)
    y_all = oos_df["target_price"].to_numpy(dtype=np.float64)
    w_all = oos_df["target_quantity_kg"].to_numpy(dtype=np.float64)
    p_all = oos_df["pred_price"].to_numpy(dtype=np.float64)
    b_all = oos_df["baseline_pred"].to_numpy(dtype=np.float64)

    q_all: dict[float, np.ndarray] = {}
    for q in quantiles:
        col = f"pred_q{int(round(q * 100)):02d}"
        if col in oos_df.columns:
            q_all[q] = oos_df[col].to_numpy(dtype=np.float64)

    overall = compute_all_metrics(y_all, p_all, weights=w_all, quantile_preds=q_all or None, quantiles=quantiles)
    base_overall = compute_all_metrics(y_all, b_all, weights=w_all)
    vs_baseline_pct = (
        (overall["wmape"] - base_overall["wmape"]) / base_overall["wmape"] * 100.0
        if base_overall["wmape"] > 0
        else float("nan")
    )

    return {
        "horizon": horizon,
        "horizon_label": f"+{horizon}d",
        "n_folds": len(fold_summaries),
        "n_features": len(feature_cols),
        "feature_cols": list(feature_cols),
        "leak_checks": leak_result.checks,
        "metrics": {k: round(v, 6) if np.isfinite(v) else None for k, v in overall.items()},
        "baseline_metrics": {
            k: round(v, 6) if np.isfinite(v) else None for k, v in base_overall.items()
        },
        "vs_baseline_pct": round(vs_baseline_pct, 2) if np.isfinite(vs_baseline_pct) else None,
        "folds": fold_summaries,
        "item_breakdown": _build_item_breakdown(oos_df),
    }


def run_evaluation(
    config_path: Path,
    *,
    db_path: Path | None = None,
    record: bool = False,
) -> dict[str, Any]:
    """Load config & data, run leak checks + Walk-Forward eval, save logs, optionally update scoreboard."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_id = str(config.get("run_id", config_path.stem))
    experiment_name = str(config.get("name", run_id))
    notes = str(config.get("notes", ""))
    horizons = [int(h) for h in config.get("horizons", [7, 14])]

    eff_db = db_path if db_path is not None else Path(config.get("db_path", DEFAULT_DB_PATH))
    if not eff_db.is_absolute():
        eff_db = PROJECT_ROOT / eff_db

    data_cfg = config.get("data", {})
    items = data_cfg.get("items")
    categories = data_cfg.get("categories")

    panel_df, weather_df, origins_df = _load_data_from_duckdb(eff_db, items=items, categories=categories)
    if panel_df.empty:
        raise RuntimeError(f"No rows loaded from market_daily_panel for items={items}, categories={categories}")

    logger.info(
        "Loaded panel: %d rows, %d items, %s .. %s",
        len(panel_df),
        panel_df["item"].nunique(),
        panel_df["date"].min().date(),
        panel_df["date"].max().date(),
    )

    today_str = date.today().isoformat()
    results_by_horizon: dict[str, Any] = {}
    scoreboard_records: list[dict[str, Any]] = []

    print(f"\n=== Evaluation: {run_id} ({experiment_name}) ===")
    print(f"{'Horizon':>8} | {'wMAPE':>8} | {'Base':>8} | {'vs Base':>9} | {'RMSE':>7} | {'MAE':>7} | {'Pinball':>7} | {'Folds':>5} | {'Leak':>6}")
    print("-" * 86)

    for h in horizons:
        res = _evaluate_horizon(panel_df, weather_df, origins_df, config, h)
        results_by_horizon[res["horizon_label"]] = res
        m = res["metrics"]
        bm = res["baseline_metrics"]
        vs = res["vs_baseline_pct"] or 0.0
        print(
            f"{res['horizon_label']:>8} | "
            f"{m['wmape'] * 100:>7.2f}% | "
            f"{bm['wmape'] * 100:>7.2f}% | "
            f"{vs:>+8.2f}% | "
            f"{m['rmse']:>7.1f} | "
            f"{m['mae']:>7.1f} | "
            f"{m['pinball_loss']:>7.1f} | "
            f"{res['n_folds']:>5d} | "
            f"{'PASS':>6}"
        )
        scoreboard_records.append(
            {
                "run_id": run_id,
                "date": today_str,
                "experiment_name": experiment_name,
                "horizon_label": res["horizon_label"],
                "wmape": m["wmape"],
                "rmse": m["rmse"],
                "mae": m["mae"],
                "pinball_loss": m["pinball_loss"],
                "vs_baseline_pct": vs,
                "notes": notes,
            }
        )

    report = {
        "run_id": run_id,
        "date": today_str,
        "name": experiment_name,
        "notes": notes,
        "config": config,
        "horizons": results_by_horizon,
    }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"{run_id}.json"
    log_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved evaluation log: %s", log_path)

    if record or bool(config.get("record", False)):
        _update_scoreboard(scoreboard_records)

    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Walk-Forward evaluation harness.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "baseline.yaml",
        help="Path to experiment YAML config.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Override DuckDB path.",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Append/update results in experiments/scoreboard.md.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    try:
        run_evaluation(args.config, db_path=args.db, record=args.record)
    except Exception as exc:
        logger.error("Evaluation failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
