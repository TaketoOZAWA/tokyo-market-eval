"""Offline unit tests for interior missing-month gap backfill and 47-prefecture weather default."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import httpx

from src.ingest import fetch_weather
from src.ingest.market_raw import ensure_raw_tables
from src.ingest.market_recent import supplement_recent_market_data
from src.ingest.origin_coords import ORIGIN_COORDS


def _make_fresh_daily_csv(item: str, mid_raw: int) -> bytes:
    return "\n".join(
        [
            "野菜（単位：キロ）",
            "品名,卸売数量計,販売方法,卸売数量,品種,産地,単位,高値(円),中値(円),安値(円)",
            f"{item},500,相対,500,－,千葉,10,{mid_raw + 100},{mid_raw},{mid_raw - 100}",
        ]
    ).encode("cp932")


def test_supplement_fills_interior_missing_months_without_duplicates(tmp_path: Path) -> None:
    conn = duckdb.connect()
    ensure_raw_tables(conn)
    conn.execute(
        """
        INSERT INTO raw_prices VALUES
            ('fresh', '豊洲', 'Sei_K1', DATE '2023-01-31', '野菜', 'だいこん', '相対', NULL, '千葉', 10.0, 120.0, 100.0, 80.0, 100.0),
            ('fresh', '豊洲', 'Sei_K1', DATE '2023-04-01', '野菜', 'だいこん', '相対', NULL, '千葉', 10.0, 130.0, 110.0, 90.0, 110.0)
        """
    )

    requested: list[str] = []
    idx_feb = "<a href='20230202/SN_Sei_Shijou.html'>feb</a>".encode("cp932")
    idx_mar = "<a href='20230302/SN_Sei_Shijou.html'>mar</a>".encode("cp932")
    csv_feb = _make_fresh_daily_csv("だいこん", 1050)
    csv_mar = _make_fresh_daily_csv("だいこん", 1080)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        requested.append(path)
        if path.endswith("/202302/SN_Sei_Hi.html"):
            return httpx.Response(200, content=idx_feb)
        if path.endswith("/202303/SN_Sei_Hi.html"):
            return httpx.Response(200, content=idx_mar)
        if path.endswith("/202302/20230202/Sei/Sei_K1.csv"):
            return httpx.Response(200, content=csv_feb)
        if path.endswith("/202303/20230302/Sei/Sei_K1.csv"):
            return httpx.Response(200, content=csv_mar)
        return httpx.Response(404)

    cache_dir = tmp_path / "recent"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        n_p, n_q = supplement_recent_market_data(
            conn,
            start_date=date(2023, 1, 1),
            end_date=date(2023, 4, 1),
            categories=("fresh",),
            cache_dir=cache_dir,
            client=client,
        )

    assert (n_p, n_q) == (2, 2)
    assert all("202301" not in p and "202304" not in p for p in requested)
    got_dates = [r[0] for r in conn.execute("SELECT DISTINCT date FROM raw_prices ORDER BY date").fetchall()]
    assert got_dates == [date(2023, 1, 31), date(2023, 2, 2), date(2023, 3, 2), date(2023, 4, 1)]

    # Re-running issues zero HTTP requests and inserts zero duplicates
    requested.clear()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        n_p2, n_q2 = supplement_recent_market_data(
            conn,
            start_date=date(2023, 1, 1),
            end_date=date(2023, 4, 1),
            categories=("fresh",),
            cache_dir=cache_dir,
            client=client,
        )
    assert (n_p2, n_q2) == (0, 0)
    assert requested == []


def test_past_month_index_html_reused_from_cache_on_rebuild(tmp_path: Path) -> None:
    cache_dir = tmp_path / "recent"
    (cache_dir / "202302").mkdir(parents=True)
    (cache_dir / "202302" / "SN_Sei_Hi.html").write_bytes(
        "<a href='20230202/SN_Sei_Shijou.html'>feb</a>".encode("cp932")
    )
    (cache_dir / "20230202" / "Sei").mkdir(parents=True)
    for k in range(1, 10):
        content = _make_fresh_daily_csv("にんじん", 1500) if k == 1 else b"\n"
        (cache_dir / "20230202" / "Sei" / f"Sei_K{k}.csv").write_bytes(content)

    conn = duckdb.connect()
    ensure_raw_tables(conn)
    conn.execute(
        """
        INSERT INTO raw_prices VALUES
            ('fresh', '豊洲', 'Sei_K1', DATE '2023-01-31', '野菜', 'にんじん', '相対', NULL, '千葉', 10.0, 160.0, 150.0, 140.0, 150.0),
            ('fresh', '豊洲', 'Sei_K1', DATE '2023-03-01', '野菜', 'にんじん', '相対', NULL, '千葉', 10.0, 160.0, 150.0, 140.0, 150.0)
        """
    )

    def fail_on_http(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Unexpected HTTP request when past-month cache exists: {request.url}")

    with httpx.Client(transport=httpx.MockTransport(fail_on_http)) as client:
        n_p, n_q = supplement_recent_market_data(
            conn,
            start_date=date(2023, 1, 1),
            end_date=date(2023, 3, 1),
            categories=("fresh",),
            cache_dir=cache_dir,
            client=client,
        )

    assert (n_p, n_q) == (1, 1)
    dates = [r[0] for r in conn.execute("SELECT DISTINCT date FROM raw_prices ORDER BY date").fetchall()]
    assert dates == [date(2023, 1, 31), date(2023, 2, 2), date(2023, 3, 1)]


def test_fetch_weather_default_top_origins_covers_all_47_prefectures() -> None:
    assert len(ORIGIN_COORDS) == 47
    assert fetch_weather._parse_args([]).top_origins == 47
