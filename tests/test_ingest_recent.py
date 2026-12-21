"""Offline unit tests for recent daily report CSV and weather gap supplementation."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import httpx
import pandas as pd
import pytest

from src.ingest import fetch_weather
from src.ingest.market_panel import build_normalized_tables
from src.ingest.market_raw import ensure_raw_tables
from src.ingest.market_recent import (
    parse_nippo_daily_csv,
    parse_open_dates_html,
    supplement_recent_market_data,
)


def test_parse_open_dates_html_filters_range_and_dedupes() -> None:
    html = """
    <a href='20261030/SN_Sei_Shijou.html'>old</a>
    <a href='20261031/SN_Sei_Shijou.html'>cutoff</a>
    <a href='20261102/SN_Sei_Shijou.html'>d1</a>
    <a href='20261102/SN_Sei_Shijou.html'>d1-dup</a>
    <a href='20261105/SN_Sei_Shijou.html'>d2</a>
    <a href='20261199/SN_Sei_Shijou.html'>invalid</a>
    <a href='20261110/SN_Sei_Shijou.html'>after-end</a>
    <a href='20261104/SN_Sui_Shijou.html'>wrong-cat</a>
    """
    got = parse_open_dates_html(
        html,
        "Sei",
        after_date=date(2026, 10, 31),
        end_date=date(2026, 11, 6),
    )
    assert got == [date(2026, 11, 2), date(2026, 11, 5)]


def test_parse_nippo_daily_csv_fresh_and_fish() -> None:
    fresh_csv = "\n".join(
        [
            "販売結果（青果・豊洲）",
            "令和8年11月2日(月曜日)",
            "",
            "野菜（単位：キロ）",
            "【市況】,入荷量増加。",
            "品名,卸売数量計,販売方法,卸売数量,品種,産地,単位,高値(円),中値(円),安値(円)",
            "だいこん,1000,せり・入札,200,－,千葉,10,1200,－,800",
            ",,,,－,青森,10,－,1100,－",
            ",,相対,800,－,北海道,5,550,500,450",
            "小計,1000,せり・入札,200,－,－,－,－,－,－",
            "果実（単位：キロ）",
            "品名,卸売数量計,販売方法,卸売数量,品種,産地,単位,高値(円),中値(円),安値(円)",
            "りんご,500,相対,500,ふじ,青森,10,3000,2500,2000",
            "全分類合計（単位：キロ）",
            "品名,卸売数量計,販売方法,卸売数量,品種,産地,単位,高値(円),中値(円),安値(円)",
            "計,1500,相対,1300,－,－,－,－,－,－",
        ]
    ).encode("cp932")

    f_prices, f_qty = parse_nippo_daily_csv(
        fresh_csv, category="fresh", market_id="Sei_K1", market_name="豊洲", day=date(2026, 11, 2)
    )
    assert len(f_prices) == 4
    assert len(f_qty) == 3
    # First row: missing mid falls back to (high + low) / 2 after dividing by unit_kg=10
    assert f_prices[0][4] == "野菜"
    assert f_prices[0][5] == "だいこん"
    assert f_prices[0][6] == "せり・入札"
    assert f_prices[0][9] == 10.0
    assert f_prices[0][10] == pytest.approx(120.0)
    assert f_prices[0][11] is None
    assert f_prices[0][12] == pytest.approx(80.0)
    assert f_prices[0][13] == pytest.approx(100.0)
    # Carried forward item and method on second row
    assert f_prices[1][5] == "だいこん"
    assert f_prices[1][6] == "せり・入札"
    assert f_prices[1][8] == "青森"
    assert f_prices[1][13] == pytest.approx(110.0)
    # Relative row divided by unit_kg=5
    assert f_prices[2][11] == pytest.approx(100.0)
    # Fruit section
    assert f_prices[3][4] == "果実"
    assert f_prices[3][5] == "りんご"
    assert f_prices[3][7] == "ふじ"
    assert f_prices[3][13] == pytest.approx(250.0)

    fish_csv = "\n".join(
        [
            "販売結果（水産・豊洲）",
            "令和8年11月2日(月曜日)",
            "【市況】,堅調。",
            "",
            "大物（単位：キロ）",
            "品名,卸売数量計,販売方法,卸売数量,産地,銘柄,高値(円),中値(円),安値(円)",
            "まぐろ（生鮮）,500.0,せり・入札,500.0,青森,－,4000,－,3000",
            "小計,500.0,せり・入札,500.0,－,－,－,－,－",
        ]
    ).encode("cp932")

    s_prices, s_qty = parse_nippo_daily_csv(
        fish_csv, category="fish", market_id="Sui_K1", market_name="豊洲", day=date(2026, 11, 2)
    )
    assert len(s_prices) == 1
    assert len(s_qty) == 1
    assert s_prices[0][9] == 1.0
    assert s_prices[0][8] == "青森"
    assert s_prices[0][7] is None
    assert s_prices[0][13] == pytest.approx(3500.0)
    assert s_qty[0][7] == pytest.approx(500.0)


def test_supplement_recent_market_data_dedupes_and_stops_when_current(tmp_path: Path) -> None:
    conn = duckdb.connect()
    ensure_raw_tables(conn)
    conn.execute(
        """
        INSERT INTO raw_prices VALUES
            ('fresh', '豊洲', 'Sei_K1', DATE '2026-10-31', '野菜', 'だいこん', '相対', NULL, '千葉', 10.0, 120.0, 100.0, 80.0, 100.0),
            ('fish', '豊洲', 'Sui_K1', DATE '2026-10-31', '大物', 'まぐろ（生鮮）', 'せり・入札', NULL, '青森', 1.0, 4000.0, 3500.0, 3000.0, 3500.0)
        """
    )
    conn.execute(
        """
        INSERT INTO raw_quantities VALUES
            ('fresh', '豊洲', 'Sei_K1', DATE '2026-10-31', '野菜', 'だいこん', '相対', 500.0)
        """
    )

    requested: list[str] = []
    index_html = (
        "<a href='20261031/SN_Sei_Shijou.html'>dup</a>"
        "<a href='20261102/SN_Sei_Shijou.html'>new</a>"
    ).encode("cp932")
    daily_csv = "\n".join(
        [
            "野菜（単位：キロ）",
            "品名,卸売数量計,販売方法,卸売数量,品種,産地,単位,高値(円),中値(円),安値(円)",
            "だいこん,600,相対,600,－,千葉,10,1300,1100,900",
        ]
    ).encode("cp932")

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        requested.append(path)
        if path.endswith("/202611/SN_Sei_Hi.html"):
            return httpx.Response(200, content=index_html)
        if path.endswith("/202611/20261102/Sei/Sei_K1.csv"):
            return httpx.Response(200, content=daily_csv)
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        n_p, n_q = supplement_recent_market_data(
            conn,
            start_date=date(2026, 10, 31),
            end_date=date(2026, 11, 2),
            categories=("fresh",),
            cache_dir=tmp_path / "recent",
            client=client,
        )

    assert n_p == 1
    assert n_q == 1
    assert all("20261031" not in p for p in requested)

    build_normalized_tables(conn, start_date=date(2026, 10, 31), end_date=date(2026, 11, 2))
    dates = [r[0] for r in conn.execute("SELECT DISTINCT date FROM market_daily_item ORDER BY date").fetchall()]
    assert dates == [date(2026, 10, 31), date(2026, 11, 2)]

    # Calling again with end_date already covered issues zero HTTP requests
    requested.clear()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        n_p2, n_q2 = supplement_recent_market_data(
            conn,
            start_date=date(2026, 10, 31),
            end_date=date(2026, 11, 2),
            categories=("fresh",),
            cache_dir=tmp_path / "recent",
            client=client,
        )
    assert (n_p2, n_q2) == (0, 0)
    assert requested == []


def test_fetch_weather_bridges_archive_lag_without_future_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    today = date.today()
    archive_end = today - timedelta(days=5)
    db_path = tmp_path / "market.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute("CREATE TABLE market_daily_panel (date DATE)")
    conn.execute(
        "INSERT INTO market_daily_panel VALUES (?), (?)",
        [archive_end - timedelta(days=2), today],
    )
    conn.execute("CREATE TABLE item_daily_origins (origin VARCHAR, n_rows BIGINT)")
    conn.execute("INSERT INTO item_daily_origins VALUES ('東京', 100)")
    conn.close()

    monkeypatch.setattr(fetch_weather, "RAW_WEATHER_DIR", tmp_path / "weather")
    monkeypatch.setattr(fetch_weather, "PROCESSED_DIR", tmp_path / "processed")

    def fake_archive(
        client: httpx.Client, origin: str, lat: float, lon: float,
        start_date: date, end_date: date, **kwargs: object,
    ) -> dict:
        assert end_date == archive_end
        return {
            "daily": {
                "time": [(archive_end - timedelta(days=1)).isoformat(), archive_end.isoformat()],
                "temperature_2m_max": [10.0, 11.0],
                "temperature_2m_min": [2.0, 3.0],
                "temperature_2m_mean": [6.0, 7.0],
                "precipitation_sum": [0.0, 1.0],
                "sunshine_duration": [1000.0, 2000.0],
                "wind_speed_10m_max": [5.0, 6.0],
            }
        }

    def fake_recent(
        client: httpx.Client, origin: str, lat: float, lon: float,
        end_date: date, **kwargs: object,
    ) -> dict:
        # Include overlapping archive day (must NOT overwrite archive value 7.0) and a future day (must be dropped)
        return {
            "daily": {
                "time": [
                    archive_end.isoformat(),
                    (archive_end + timedelta(days=1)).isoformat(),
                    today.isoformat(),
                    (today + timedelta(days=1)).isoformat(),
                ],
                "temperature_2m_max": [99.0, 12.0, 13.0, 999.0],
                "temperature_2m_min": [99.0, 4.0, 5.0, 999.0],
                "temperature_2m_mean": [99.0, 8.0, 9.0, 999.0],
                "precipitation_sum": [99.0, 0.0, 2.0, 999.0],
                "sunshine_duration": [99.0, 3000.0, 4000.0, 999.0],
                "wind_speed_10m_max": [99.0, 7.0, 8.0, 999.0],
            }
        }

    monkeypatch.setattr(fetch_weather, "_fetch_origin_json", fake_archive)
    monkeypatch.setattr(fetch_weather, "_fetch_recent_weather_json", fake_recent)

    fetch_weather.fetch_and_load_weather(db_path=db_path, start_date=archive_end - timedelta(days=1), top_origins=1)

    conn = duckdb.connect(str(db_path), read_only=True)
    df = conn.execute("SELECT date, temp_mean FROM weather_daily ORDER BY date").df()
    conn.close()

    dates = list(pd.to_datetime(df["date"]).dt.date)
    assert max(dates) == today
    assert (today + timedelta(days=1)) not in dates
    # Archive day retains archive value (7.0), NOT forecast override (99.0)
    archive_val = df.loc[pd.to_datetime(df["date"]).dt.date == archive_end, "temp_mean"].iloc[0]
    assert archive_val == pytest.approx(7.0)
    today_val = df.loc[pd.to_datetime(df["date"]).dt.date == today, "temp_mean"].iloc[0]
    assert today_val == pytest.approx(9.0)
