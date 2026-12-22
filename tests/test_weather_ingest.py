"""Offline unit tests for Open-Meteo 429 retry backoff and Archive cache bridging."""

from __future__ import annotations

import json
import os
import time
from datetime import date, timedelta
from pathlib import Path

import duckdb
import httpx
import pandas as pd
import pytest

from src.ingest import fetch_weather


def _daily_payload(dates: list[date], val: float) -> dict:
    n = len(dates)
    return {
        "daily": {
            "time": [d.isoformat() for d in dates],
            "temperature_2m_max": [val + 3.0] * n,
            "temperature_2m_min": [val - 3.0] * n,
            "temperature_2m_mean": [val] * n,
            "precipitation_sum": [1.0] * n,
            "sunshine_duration": [3600.0] * n,
            "wind_speed_10m_max": [5.0] * n,
        }
    }


def test_get_json_with_retry_waits_full_window_on_429(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(fetch_weather.time, "sleep", sleeps.append)

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, text='{"error":true}')
        if calls == 2:
            return httpx.Response(429, headers={"Retry-After": "75"}, text='{"error":true}')
        return httpx.Response(200, json=_daily_payload([date(2026, 12, 20)], 10.0))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        payload = fetch_weather._get_json_with_retry(
            client,
            "https://example.test/api",
            {},
            tmp_path / "out.json",
            "test:origin",
            max_retries=4,
        )

    assert calls == 3
    assert sleeps[0] == pytest.approx(62.0)
    assert sleeps[1] == pytest.approx(75.0)
    assert sleeps[2] == pytest.approx(0.4)
    assert payload["daily"]["time"] == ["2026-12-20"]


def test_fetch_weather_reuses_3day_archive_cache_and_bridges_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    today = date.today()
    archive_end = today - timedelta(days=5)
    stale_cache_end = archive_end - timedelta(days=2)  # 7 days before today

    db_path = tmp_path / "market.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute("CREATE TABLE market_daily_panel (date DATE)")
    conn.execute("INSERT INTO market_daily_panel VALUES (?), (?)", [stale_cache_end - timedelta(days=3), today])
    conn.execute("CREATE TABLE item_daily_origins (origin VARCHAR, n_rows BIGINT)")
    conn.execute("INSERT INTO item_daily_origins VALUES ('東京', 100)")
    conn.close()

    w_dir = tmp_path / "weather"
    w_dir.mkdir(parents=True, exist_ok=True)
    cache_file = w_dir / "東京.json"
    archive_dates = [stale_cache_end - timedelta(days=k) for k in range(3, -1, -1)]
    cache_file.write_text(json.dumps(_daily_payload(archive_dates, 5.0)), encoding="utf-8")
    # Set mtime to 3 days ago (> 24h, < 168h)
    three_days_ago = time.time() - 3 * 86400
    os.utime(cache_file, (three_days_ago, three_days_ago))

    monkeypatch.setattr(fetch_weather, "RAW_WEATHER_DIR", w_dir)
    monkeypatch.setattr(fetch_weather, "PROCESSED_DIR", tmp_path / "processed")

    def fail_if_archive_called(*args: object, **kwargs: object) -> dict:
        raise AssertionError("Archive API should not be called when 3-day cache is valid")

    def fake_recent(*args: object, **kwargs: object) -> dict:
        recent_dates = [stale_cache_end + timedelta(days=k) for k in range(0, 10)]
        return _daily_payload(recent_dates, 12.0)

    monkeypatch.setattr(fetch_weather, "_get_json_with_retry", fail_if_archive_called)
    monkeypatch.setattr(fetch_weather, "_fetch_recent_weather_json", fake_recent)

    fetch_weather.fetch_and_load_weather(db_path=db_path, start_date=archive_dates[0], top_origins=1)

    conn = duckdb.connect(str(db_path), read_only=True)
    df = conn.execute("SELECT date, temp_mean FROM weather_daily ORDER BY date").df()
    conn.close()
    got_dates = list(pd.to_datetime(df["date"]).dt.date)
    # Zero gap between stale_cache_end and today, and no future dates
    expected_span = (today - archive_dates[0]).days + 1
    assert len(got_dates) == expected_span
    assert got_dates[0] == archive_dates[0]
    assert got_dates[-1] == today
    # Cache date keeps archive value (5.0); day right after cache uses recent forecast (12.0)
    assert df.loc[pd.to_datetime(df["date"]).dt.date == stale_cache_end, "temp_mean"].iloc[0] == pytest.approx(5.0)
    next_d = stale_cache_end + timedelta(days=1)
    assert df.loc[pd.to_datetime(df["date"]).dt.date == next_d, "temp_mean"].iloc[0] == pytest.approx(12.0)
