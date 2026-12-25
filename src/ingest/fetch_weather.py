"""Fetch daily historical weather for major Japanese production origins via Open-Meteo."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import duckdb
import httpx
import pandas as pd

from src.ingest.common import (
    DEFAULT_DB_PATH,
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_FORECAST_URL,
    PROCESSED_DIR,
    RAW_WEATHER_DIR,
    USER_AGENT,
    is_cache_stale,
)
from src.ingest.origin_coords import ORIGIN_COORDS

logger = logging.getLogger(__name__)

DAILY_VARIABLES = (
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "sunshine_duration",
    "wind_speed_10m_max",
)


def _retry_delay_seconds(exc: Exception, attempt: int, retry_after: str | None) -> float:
    if retry_after is not None:
        try:
            return min(max(float(retry_after.strip()), 60.0), 90.0)
        except ValueError:
            pass
    if "HTTP 429" in str(exc):
        return 62.0
    return min(2.0 ** attempt, 30.0)


def _get_json_with_retry(
    client: httpx.Client,
    url: str,
    params: dict[str, str],
    cache_path: Path,
    label: str,
    max_retries: int = 5,
) -> dict:
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        retry_after: str | None = None
        try:
            resp = client.get(url, params=params)
            if resp.status_code in {429, 500, 502, 503, 504}:
                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After")
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            resp.raise_for_status()
            payload = resp.json()
            tmp = cache_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(cache_path)
            logger.info("Fetched %s (%d days)", label, len(payload.get("daily", {}).get("time", [])))
            time.sleep(0.4)
            return payload
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                sleep_s = _retry_delay_seconds(exc, attempt, retry_after)
                logger.warning("Fetch failed for %s (%s). Retry %d/%d in %.1fs", label, exc, attempt, max_retries, sleep_s)
                time.sleep(sleep_s)
    raise RuntimeError(f"Failed to fetch {label}: {last_exc}")


def _fetch_origin_json(
    client: httpx.Client, origin: str, lat: float, lon: float,
    start_date: date, end_date: date, *, force: bool = False, max_retries: int = 5,
) -> dict:
    cache_path = RAW_WEATHER_DIR / f"{origin}.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not force and not is_cache_stale(cache_path, max_age_hours=168.0):
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            cached = payload.get("daily", {}).get("time", [])
            if cached and cached[0] <= start_date.isoformat() and cached[-1] >= (end_date - timedelta(days=4)).isoformat():
                logger.info("Using cached weather for %s (%s .. %s)", origin, cached[0], cached[-1])
                return payload
        except Exception:
            pass
    params = {
        "latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}",
        "start_date": start_date.isoformat(), "end_date": end_date.isoformat(),
        "daily": ",".join(DAILY_VARIABLES), "timezone": "Asia/Tokyo",
    }
    return _get_json_with_retry(client, OPEN_METEO_ARCHIVE_URL, params, cache_path, f"weather:{origin}", max_retries)


def _fetch_recent_weather_json(
    client: httpx.Client, origin: str, lat: float, lon: float,
    end_date: date, *, force: bool = False, max_retries: int = 4,
) -> dict:
    cache_path = RAW_WEATHER_DIR / f"{origin}_recent.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not force and not is_cache_stale(cache_path, max_age_hours=6.0):
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            cached = payload.get("daily", {}).get("time", [])
            if cached and cached[-1] >= end_date.isoformat():
                return payload
        except Exception:
            pass
    params = {
        "latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}",
        "daily": ",".join(DAILY_VARIABLES), "timezone": "Asia/Tokyo",
        "past_days": "10", "forecast_days": "1",
    }
    return _get_json_with_retry(client, OPEN_METEO_FORECAST_URL, params, cache_path, f"recent:{origin}", max_retries)


def _payload_to_df(origin: str, payload: dict) -> pd.DataFrame:
    daily = payload.get("daily", {})
    times = daily.get("time", [])
    if not times:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "origin": origin,
            "date": pd.to_datetime(times).date,
            "temp_max": daily.get("temperature_2m_max"),
            "temp_min": daily.get("temperature_2m_min"),
            "temp_mean": daily.get("temperature_2m_mean"),
            "precip_sum": daily.get("precipitation_sum"),
            "sunshine_sec": daily.get("sunshine_duration"),
            "wind_max": daily.get("wind_speed_10m_max"),
        }
    )


def fetch_and_load_weather(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    start_date: date | None = None,
    end_date: date | None = None,
    top_origins: int = 47,
    force: bool = False,
) -> Path:
    """Fetch Open-Meteo archive weather for top mapped origins and store in DuckDB."""
    conn = duckdb.connect(str(db_path))
    try:
        min_d, max_d = conn.execute(
            "SELECT MIN(date), MAX(date) FROM market_daily_panel"
        ).fetchall()[0]
        if min_d is None or max_d is None:
            raise RuntimeError("market_daily_panel is empty; run fetch_market first.")

        today = date.today()
        eff_start = start_date if start_date is not None else (min_d - timedelta(days=60))
        eff_end = end_date if end_date is not None else min(max_d, today)
        archive_end = min(eff_end, today - timedelta(days=5))

        rows = conn.execute(
            """
            SELECT origin, SUM(n_rows) AS total_rows
            FROM item_daily_origins
            GROUP BY origin
            ORDER BY total_rows DESC
            """
        ).fetchall()
    finally:
        conn.close()

    selected: list[str] = ["東京"]
    for origin, _ in rows:
        if origin in ORIGIN_COORDS and origin not in selected:
            selected.append(origin)
        if len(selected) >= top_origins:
            break

    logger.info(
        "Fetching Open-Meteo weather for %d origins (%s .. %s): %s",
        len(selected),
        eff_start,
        eff_end,
        ", ".join(selected),
    )

    frames: list[pd.DataFrame] = []
    with httpx.Client(
        timeout=httpx.Timeout(45.0, connect=15.0),
        headers={"User-Agent": USER_AGENT},
    ) as client:
        for origin in selected:
            lat, lon = ORIGIN_COORDS[origin]
            actual_archive_max = archive_end
            if eff_start <= archive_end:
                payload = _fetch_origin_json(client, origin, lat, lon, eff_start, archive_end, force=force)
                df = _payload_to_df(origin, payload)
                if not df.empty:
                    frames.append(df)
                    actual_archive_max = max(df["date"])
            if eff_end > actual_archive_max:
                try:
                    recent_payload = _fetch_recent_weather_json(client, origin, lat, lon, eff_end, force=force)
                    r_df = _payload_to_df(origin, recent_payload)
                    if not r_df.empty:
                        r_df = r_df.loc[(r_df["date"] > actual_archive_max) & (r_df["date"] <= eff_end)]
                        if not r_df.empty:
                            frames.append(r_df)
                except Exception as exc:
                    logger.warning("Recent weather fetch failed for %s; falling back to archive only: %s", origin, exc)

    if not frames:
        raise RuntimeError("No weather data fetched.")

    weather_df = pd.concat(frames, ignore_index=True)
    weather_df = weather_df.drop_duplicates(subset=["origin", "date"], keep="last")
    weather_df = weather_df.sort_values(["origin", "date"]).reset_index(drop=True)

    conn = duckdb.connect(str(db_path))
    try:
        conn.register("_weather_df", weather_df)
        conn.execute(
            """
            CREATE OR REPLACE TABLE weather_daily AS
            SELECT
                origin::VARCHAR AS origin,
                date::DATE AS date,
                temp_max::DOUBLE AS temp_max,
                temp_min::DOUBLE AS temp_min,
                temp_mean::DOUBLE AS temp_mean,
                precip_sum::DOUBLE AS precip_sum,
                sunshine_sec::DOUBLE AS sunshine_sec,
                wind_max::DOUBLE AS wind_max
            FROM _weather_df
            ORDER BY origin, date
            """
        )
        out_pq = PROCESSED_DIR / "weather_daily.parquet"
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        quoted_pq = "'" + str(out_pq.resolve()).replace("'", "''") + "'"
        conn.execute(
            f"COPY weather_daily TO {quoted_pq} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        n_rows = conn.execute("SELECT COUNT(*) FROM weather_daily").fetchall()[0][0]
        logger.info("Loaded weather_daily: %d rows -> %s", n_rows, out_pq)
    finally:
        conn.close()

    return db_path


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch Open-Meteo archive weather for major market origins."
    )
    parser.add_argument("--start", type=date.fromisoformat, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=date.fromisoformat, default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument("--top-origins", type=int, default=47, help="Number of top origins to fetch. Default: 47")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help=f"DuckDB path. Default: {DEFAULT_DB_PATH}")
    parser.add_argument("--force", action="store_true", help="Re-download cached weather JSON files.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    fetch_and_load_weather(
        db_path=args.db,
        start_date=args.start,
        end_date=args.end,
        top_origins=args.top_origins,
        force=args.force,
    )


if __name__ == "__main__":
    main()
