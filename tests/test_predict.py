"""Unit tests for the Point-in-Time inference CLI (src/predict.py)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from src.features.price_calendar import build_price_calendar_features
from src.ingest.common import PROJECT_ROOT
from src.predict import OUTPUT_COLUMNS, _parse_args, generate_forecasts, main


def _build_synthetic_db(db_path: Path, n_days: int = 100) -> Path:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")

    panel_rows = []
    origin_rows = []
    for item, base_p in (("だいこん", 140.0), ("キャベツ", 160.0)):
        prices = np.clip(base_p + np.cumsum(rng.normal(0, 2.0, size=n_days)), 50.0, 400.0)
        for i, d in enumerate(dates):
            is_open = d.day_of_week != 6
            obs_p = float(prices[i]) if is_open else np.nan
            obs_q = float(10000.0 + rng.normal(0, 500.0)) if is_open else np.nan
            panel_rows.append(
                {
                    "category": "fresh",
                    "item": item,
                    "date": d.date(),
                    "is_market_open": is_open,
                    "observed_mid_price": obs_p,
                    "observed_high_price": obs_p * 1.1 if is_open else np.nan,
                    "observed_low_price": obs_p * 0.9 if is_open else np.nan,
                    "observed_quantity_kg": obs_q,
                    "n_markets": 5 if is_open else 0,
                    "n_origins": 2 if is_open else 0,
                }
            )
            if is_open:
                origin_rows.append(
                    {"category": "fresh", "item": item, "date": d.date(), "origin": "千葉", "n_rows": 3}
                )
                origin_rows.append(
                    {"category": "fresh", "item": item, "date": d.date(), "origin": "東京", "n_rows": 1}
                )

    panel_df = pd.DataFrame(panel_rows)
    for col, src in (
        ("ffill_mid_price", "observed_mid_price"),
        ("ffill_high_price", "observed_high_price"),
        ("ffill_low_price", "observed_low_price"),
        ("ffill_quantity_kg", "observed_quantity_kg"),
    ):
        panel_df[col] = panel_df.groupby(["category", "item"])[src].ffill()
    panel_df["days_since_last_trade"] = (
        panel_df.groupby(["category", "item"])["is_market_open"]
        .transform(lambda s: (~s).cumsum() - (~s).cumsum().where(s).ffill().fillna(0))
        .astype(int)
    )

    weather_rows = []
    for origin in ("千葉", "東京"):
        for d in dates:
            weather_rows.append(
                {
                    "origin": origin,
                    "date": d.date(),
                    "temp_max": 18.0 + float(rng.normal(0, 2.0)),
                    "temp_min": 8.0 + float(rng.normal(0, 2.0)),
                    "temp_mean": 13.0 + float(rng.normal(0, 2.0)),
                    "precip_sum": float(max(0.0, rng.normal(2.0, 4.0))),
                    "sunshine_sec": float(max(0.0, rng.normal(18000, 4000))),
                    "wind_max": float(max(1.0, rng.normal(10.0, 3.0))),
                }
            )

    conn = duckdb.connect(str(db_path))
    try:
        conn.register("_panel", panel_df)
        conn.register("_origins", pd.DataFrame(origin_rows))
        conn.register("_weather", pd.DataFrame(weather_rows))
        conn.execute("CREATE TABLE market_daily_panel AS SELECT * FROM _panel")
        conn.execute("CREATE TABLE item_daily_origins AS SELECT * FROM _origins")
        conn.execute("CREATE TABLE weather_daily AS SELECT * FROM _weather")
    finally:
        conn.close()
    return db_path


def _write_cfg(path: Path, db_path: Path) -> Path:
    cfg = {
        "run_id": "test-pred",
        "db_path": str(db_path),
        "horizons": [7, 14],
        "data": {"items": ["だいこん", "キャベツ"]},
        "features": {"use_weather": True, "weather_origin_window_days": 28},
        "model": {
            "type": "lgbm",
            "fit_quantiles": True,
            "quantiles": [0.1, 0.5, 0.9],
            "params": {"n_estimators": 15, "min_child_samples": 10, "random_state": 42},
        },
    }
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def test_generate_forecasts_schema_and_quantiles(tmp_path: Path) -> None:
    db_path = _build_synthetic_db(tmp_path / "market.duckdb")
    cfg_path = _write_cfg(tmp_path / "cfg.yaml", db_path)

    df = generate_forecasts(cfg_path, db_path=db_path)
    assert tuple(df.columns) == OUTPUT_COLUMNS
    assert len(df) == 4  # 2 items * 2 horizons
    assert (df["pred_price"] > 0).all()
    assert (df["q10"] <= df["q50"]).all()
    assert (df["q50"] <= df["q90"]).all()

    for _, row in df.iterrows():
        origin_d = date.fromisoformat(row["origin_date"])
        target_d = date.fromisoformat(row["target_date"])
        assert (target_d - origin_d).days == int(row["horizon_days"])


def test_as_of_point_in_time_invariance(tmp_path: Path) -> None:
    db_path = _build_synthetic_db(tmp_path / "market.duckdb")
    cfg_path = _write_cfg(tmp_path / "cfg.yaml", db_path)
    cutoff = date(2025, 3, 15)

    before = generate_forecasts(cfg_path, db_path=db_path, as_of=cutoff)

    # Aggressively perturb every row after cutoff across all 3 DuckDB tables
    conn = duckdb.connect(str(db_path))
    try:
        conn.execute(
            """
            UPDATE market_daily_panel
            SET observed_mid_price = observed_mid_price * 10.0 + 5000.0,
                ffill_mid_price = ffill_mid_price * 10.0 + 5000.0,
                observed_quantity_kg = observed_quantity_kg * 20.0
            WHERE date > DATE '2025-03-15'
            """
        )
        conn.execute("UPDATE weather_daily SET temp_mean = temp_mean + 99.0 WHERE date > DATE '2025-03-15'")
        conn.execute("UPDATE item_daily_origins SET n_rows = n_rows * 50 WHERE date > DATE '2025-03-15'")
    finally:
        conn.close()

    after = generate_forecasts(cfg_path, db_path=db_path, as_of=cutoff)
    for col in ("current_price", "pred_price", "q10", "q50", "q90"):
        np.testing.assert_allclose(before[col].to_numpy(), after[col].to_numpy())


def test_cli_csv_and_json_output(tmp_path: Path) -> None:
    db_path = _build_synthetic_db(tmp_path / "market.duckdb")
    cfg_path = _write_cfg(tmp_path / "cfg.yaml", db_path)
    csv_out = tmp_path / "out" / "forecasts.csv"
    json_out = tmp_path / "out" / "forecasts.json"

    main(["--config", str(cfg_path), "--db", str(db_path), "--out", str(csv_out)])
    main(["--config", str(cfg_path), "--db", str(db_path), "--out", str(json_out)])

    df_csv = pd.read_csv(csv_out)
    assert tuple(df_csv.columns) == OUTPUT_COLUMNS
    assert len(df_csv) == 4

    records = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(records) == 4
    assert tuple(records[0].keys()) == OUTPUT_COLUMNS

    # Default CLI runs auto-append to <db.parent>/forecasts/history.jsonl and runs.jsonl
    ledger = db_path.parent / "forecasts" / "history.jsonl"
    runs_log = db_path.parent / "forecasts" / "runs.jsonl"
    assert ledger.exists() and runs_log.exists()
    ledger_rows = [json.loads(ln) for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
    run_rows = [json.loads(ln) for ln in runs_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ledger_rows) == 8  # 2 CLI invocations * 4 rows
    assert len(run_rows) == 2
    assert ledger_rows[0]["forecast_id"] == run_rows[0]["forecast_id"]
    assert "origin_context" in ledger_rows[0]
    assert ledger_rows[0]["run_id"] == "test-pred"

    # --no-log suppresses appending to both ledgers
    no_log_out = tmp_path / "out" / "nolog.csv"
    main(["--config", str(cfg_path), "--db", str(db_path), "--out", str(no_log_out), "--no-log"])
    ledger_rows_after = [json.loads(ln) for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
    run_rows_after = [json.loads(ln) for ln in runs_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ledger_rows_after) == 8
    assert len(run_rows_after) == 2


def test_default_production_config_exists_and_loads() -> None:
    expected = PROJECT_ROOT / "configs" / "production.yaml"
    assert _parse_args([]).config == expected
    for name in ("production.yaml", "production_expanded.yaml", "production_yearround.yaml", "production_all.yaml"):
        cfg_path = PROJECT_ROOT / "configs" / name
        assert cfg_path.exists()
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert cfg.get("run_id")
        assert cfg.get("model", {}).get("type")


def test_same_name_cross_category_items_get_distinct_item_codes() -> None:
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    rows = []
    for cat, item, price in (("fresh", "かき", 200.0), ("fish", "かき", 900.0), ("fresh", "キャベツ", 120.0)):
        for d in dates:
            rows.append({
                "category": cat, "item": item, "date": d,
                "is_market_open": True, "observed_mid_price": price,
                "observed_high_price": price * 1.1, "observed_low_price": price * 0.9,
                "observed_quantity_kg": 1000.0, "ffill_mid_price": price,
                "ffill_high_price": price * 1.1, "ffill_low_price": price * 0.9,
                "ffill_quantity_kg": 1000.0, "days_since_last_trade": 0,
                "n_markets": 3, "n_origins": 1,
            })
    feat_df, _ = build_price_calendar_features(pd.DataFrame(rows), horizon=7)
    codes = feat_df.groupby(["category", "item"])["item_code"].first().to_dict()
    assert codes[("fresh", "かき")] != codes[("fish", "かき")]
    assert len(set(codes.values())) == 3
    # Sorted by (item, category): ('かき', 'fish') < ('かき', 'fresh') < ('キャベツ', 'fresh')
    assert codes[("fish", "かき")] < codes[("fresh", "かき")] < codes[("fresh", "キャベツ")]


def test_max_days_since_last_trade_skips_dormant_seasonal_items(tmp_path: Path) -> None:
    db_path = _build_synthetic_db(tmp_path / "market.duckdb", n_days=100)
    # Mark キャベツ as dormant for the last 30 days (days_since_last_trade >= 30)
    conn = duckdb.connect(str(db_path))
    try:
        conn.execute(
            """
            UPDATE market_daily_panel
            SET is_market_open = FALSE,
                observed_mid_price = NULL,
                observed_high_price = NULL,
                observed_low_price = NULL,
                observed_quantity_kg = NULL,
                days_since_last_trade = 30
            WHERE item = 'キャベツ' AND date > DATE '2025-03-11'
            """
        )
    finally:
        conn.close()

    cfg_path = _write_cfg(tmp_path / "cfg.yaml", db_path)
    df_all = generate_forecasts(cfg_path, db_path=db_path, horizons=[7])
    assert set(df_all["item"]) == {"だいこん", "キャベツ"}

    df_active = generate_forecasts(cfg_path, db_path=db_path, horizons=[7], max_days_since_last_trade=14)
    assert set(df_active["item"]) == {"だいこん"}

    # Config-level max_days_since_last_trade
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["data"]["max_days_since_last_trade"] = 14
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    df_cfg = generate_forecasts(cfg_path, db_path=db_path, horizons=[7])
    assert set(df_cfg["item"]) == {"だいこん"}

    # CLI override (--max-stale-days)
    out_csv = tmp_path / "all_cli.csv"
    main(["--config", str(cfg_path), "--db", str(db_path), "--horizons", "7", "--max-stale-days", "40", "--no-log", "--out", str(out_csv)])
    assert set(pd.read_csv(out_csv)["item"]) == {"だいこん", "キャベツ"}
