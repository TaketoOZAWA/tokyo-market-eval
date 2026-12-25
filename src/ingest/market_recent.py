"""Supplement missing/recent open market days from official daily report CSVs.

Source: Tokyo Central Wholesale Market Daily Report
        (https://www.shijou-nippo.metro.tokyo.lg.jp/SN/)
Annual bulk CSVs remain authoritative without duplicates; daily CSVs fill both
interior missing months and post-annual-CSV trailing open days.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import duckdb
import httpx
import pandas as pd

from src.ingest.common import NIPPO_BASE_URL, RAW_MARKET_RECENT_DIR, USER_AGENT, is_cache_stale
from src.ingest.market_nippo_parser import (
    CATEGORY_SPECS,
    PRICE_COLS,
    QTY_COLS,
    decode_nippo_bytes,
    parse_nippo_daily_csv,
    parse_open_dates_html,
)
from src.ingest.market_raw import ensure_raw_tables

logger = logging.getLogger(__name__)

__all__ = [
    "CATEGORY_SPECS",
    "list_open_dates_for_range",
    "parse_nippo_daily_csv",
    "parse_open_dates_html",
    "supplement_recent_market_data",
]


def _iter_year_months(start: date, end: date) -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return months


def _fetch_or_load_index_html(
    client: httpx.Client,
    url: str,
    dest: Path,
    *,
    year: int,
    month: int,
    force: bool = False,
) -> str | None:
    """Fetch a monthly nippo index HTML, caching past months permanently and current month briefly."""
    today = date.today()
    is_past_month = (year, month) < (today.year, today.month)
    if not force and dest.exists() and dest.stat().st_size > 0:
        if is_past_month or not is_cache_stale(dest, max_age_hours=2.0):
            return decode_nippo_bytes(dest.read_bytes())

    resp = client.get(url)
    if resp.status_code == 404:
        logger.warning("Skipping unavailable nippo index: %s", url)
        return None
    resp.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(resp.content)
    tmp.replace(dest)
    return decode_nippo_bytes(resp.content)


def list_open_dates_for_range(
    client: httpx.Client,
    category: str,
    after_date: date,
    end_date: date,
    *,
    cache_dir: Path | None = None,
    force: bool = False,
) -> list[date]:
    """Query monthly HTML index pages to discover open dates in (after_date, end_date]."""
    if category not in CATEGORY_SPECS:
        raise ValueError(f"Unsupported category: {category!r}")
    if after_date >= end_date:
        return []
    cat_dir, _ = CATEGORY_SPECS[category]
    dates: set[date] = set()
    for y, m in _iter_year_months(after_date + timedelta(days=1), end_date):
        url = f"{NIPPO_BASE_URL}/{y:04d}{m:02d}/SN_{cat_dir}_Hi.html"
        if cache_dir is not None:
            dest = cache_dir / f"{y:04d}{m:02d}" / f"SN_{cat_dir}_Hi.html"
            html = _fetch_or_load_index_html(client, url, dest, year=y, month=m, force=force)
            if html is None:
                continue
        else:
            resp = client.get(url)
            if resp.status_code == 404:
                logger.warning("Skipping unavailable nippo index: %s", url)
                continue
            resp.raise_for_status()
            html = decode_nippo_bytes(resp.content)
        dates.update(parse_open_dates_html(html, cat_dir, after_date=after_date, end_date=end_date))
    return sorted(dates)


def _fetch_or_load_daily_csv(
    client: httpx.Client, url: str, dest: Path, *, day: date, force: bool = False, max_retries: int = 3
) -> bytes | None:
    if not force and dest.exists() and dest.stat().st_size > 0:
        if day < date.today() or not is_cache_stale(dest, max_age_hours=2.0):
            return dest.read_bytes()

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.get(url)
            if resp.status_code == 404:
                return None
            if resp.status_code in {429, 500, 502, 503, 504}:
                raise RuntimeError(f"HTTP {resp.status_code} for {url}")
            resp.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(resp.content)
            tmp.replace(dest)
            time.sleep(0.03)
            return resp.content
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(min(2.0**attempt, 10.0))
    raise RuntimeError(f"Failed to fetch daily CSV {url}: {last_exc}")


def _insert_df(conn: duckdb.DuckDBPyConnection, table: str, rows: list[tuple], cols: list[str]) -> None:
    if not rows:
        return
    view = f"_recent_{table}_df"
    conn.register(view, pd.DataFrame(rows, columns=cols))
    try:
        conn.execute(f"INSERT INTO {table} SELECT * FROM {view}")
    finally:
        conn.unregister(view)


def supplement_recent_market_data(
    conn: duckdb.DuckDBPyConnection,
    *,
    start_date: date,
    end_date: date,
    categories: Sequence[str] = ("fresh", "fish"),
    cache_dir: Path = RAW_MARKET_RECENT_DIR,
    force: bool = False,
    client: httpx.Client | None = None,
) -> tuple[int, int]:
    """Fetch official daily CSVs for missing interior months and trailing open days."""
    ensure_raw_tables(conn)
    eff_end = min(end_date, date.today())
    price_rows: list[tuple] = []
    qty_rows: list[tuple] = []

    owns_client = client is None
    http = client or httpx.Client(
        timeout=httpx.Timeout(30.0, connect=15.0),
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    )
    try:
        for cat in categories:
            if cat not in CATEGORY_SPECS:
                continue
            max_d = conn.execute(
                "SELECT MAX(date) FROM raw_prices WHERE category = ?", [cat]
            ).fetchall()[0][0]
            existing_rows = conn.execute(
                "SELECT DISTINCT date FROM raw_prices WHERE category = ? AND date BETWEEN ? AND ?",
                [cat, start_date, eff_end],
            ).fetchall()
            existing_dates = {r[0] for r in existing_rows}
            existing_months = {(d.year, d.month) for d in existing_dates}

            gap_months = [
                ym for ym in _iter_year_months(start_date, eff_end) if ym not in existing_months
            ]
            tail_months = (
                _iter_year_months(max_d + timedelta(days=1), eff_end)
                if (max_d is not None and max_d < eff_end)
                else []
            )
            target_months = sorted(set(gap_months) | set(tail_months))
            if not target_months:
                continue

            cat_dir, markets = CATEGORY_SPECS[cat]
            open_date_set: set[date] = set()
            for y, m in target_months:
                url = f"{NIPPO_BASE_URL}/{y:04d}{m:02d}/SN_{cat_dir}_Hi.html"
                dest = cache_dir / f"{y:04d}{m:02d}" / f"SN_{cat_dir}_Hi.html"
                html = _fetch_or_load_index_html(http, url, dest, year=y, month=m, force=force)
                if html is None:
                    continue
                after_d = (
                    (start_date - timedelta(days=1))
                    if ((y, m) not in existing_months or max_d is None)
                    else max_d
                )
                for d in parse_open_dates_html(html, cat_dir, after_date=after_d, end_date=eff_end):
                    if d not in existing_dates:
                        open_date_set.add(d)

            open_dates = sorted(open_date_set)
            if not open_dates:
                continue
            logger.info(
                "Supplementing %s from nippo daily CSVs: %d open days (%s .. %s)",
                cat, len(open_dates), open_dates[0], open_dates[-1],
            )
            for day in open_dates:
                ym, ymd = day.strftime("%Y%m"), day.strftime("%Y%m%d")
                for market_id, market_name in markets:
                    url = f"{NIPPO_BASE_URL}/{ym}/{ymd}/{cat_dir}/{market_id}.csv"
                    dest = cache_dir / ymd / cat_dir / f"{market_id}.csv"
                    raw = _fetch_or_load_daily_csv(http, url, dest, day=day, force=force)
                    if raw is None:
                        continue
                    p, q = parse_nippo_daily_csv(raw, category=cat, market_id=market_id, market_name=market_name, day=day)
                    price_rows.extend(p)
                    qty_rows.extend(q)
    finally:
        if owns_client:
            http.close()

    _insert_df(conn, "raw_prices", price_rows, PRICE_COLS)
    _insert_df(conn, "raw_quantities", qty_rows, QTY_COLS)
    return len(price_rows), len(qty_rows)
