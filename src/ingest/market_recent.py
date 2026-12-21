"""Supplement recent open market days from official daily report CSVs.

Source: Tokyo Central Wholesale Market Daily Report
        (https://www.shijou-nippo.metro.tokyo.lg.jp/SN/)
Only dates strictly after the latest date already loaded in raw_prices are fetched
so annual bulk CSVs remain authoritative without duplicates.
"""

from __future__ import annotations

import csv
import io
import logging
import re
import time
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import duckdb
import httpx
import pandas as pd

from src.ingest.common import NIPPO_BASE_URL, RAW_MARKET_RECENT_DIR, USER_AGENT, is_cache_stale
from src.ingest.market_raw import ensure_raw_tables

logger = logging.getLogger(__name__)

CATEGORY_SPECS: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {
    "fresh": (
        "Sei",
        (
            ("Sei_K1", "豊洲"), ("Sei_K2", "大田"), ("Sei_K3", "豊島"),
            ("Sei_K4", "淀橋"), ("Sei_K5", "板橋"), ("Sei_K6", "世田谷"),
            ("Sei_K7", "北足立"), ("Sei_K8", "多摩NT"), ("Sei_K9", "葛西"),
        ),
    ),
    "fish": ("Sui", (("Sui_K1", "豊洲"), ("Sui_K2", "足立"), ("Sui_K3", "大田"))),
}

MISSING_TOKENS = frozenset({"", "-", "－", "−", "―"})

_PRICE_COLS = [
    "category", "market", "market_id", "date", "kind", "item", "sales_method",
    "variety_or_brand", "origin", "unit_kg", "high_yen_per_kg",
    "mid_yen_per_kg", "low_yen_per_kg", "effective_mid_yen_per_kg",
]
_QTY_COLS = [
    "category", "market", "market_id", "date", "kind", "item",
    "sales_method", "quantity_kg",
]


def _parse_num(val: str, *, allow_zero: bool = False) -> float | None:
    s = val.strip()
    if s in MISSING_TOKENS:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if (v >= 0 if allow_zero else v > 0) else None


def _clean_str(val: str) -> str | None:
    s = val.strip()
    return None if s in MISSING_TOKENS else s


def _decode_nippo_bytes(raw_bytes: bytes) -> str:
    for enc in ("cp932", "utf-8-sig"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("cp932", errors="replace")


def _iter_year_months(start: date, end: date) -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return months


def parse_open_dates_html(
    html: str, cat_dir: str, *, after_date: date, end_date: date
) -> list[date]:
    """Extract unique open market dates strictly in (after_date, end_date]."""
    pattern = re.compile(rf"(\d{{8}})/SN_{re.escape(cat_dir)}_Shijou\.html")
    found: set[date] = set()
    for token in pattern.findall(html):
        try:
            d = date(int(token[:4]), int(token[4:6]), int(token[6:8]))
        except ValueError:
            continue
        if after_date < d <= end_date:
            found.add(d)
    return sorted(found)


def list_open_dates_for_range(
    client: httpx.Client, category: str, after_date: date, end_date: date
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
        resp = client.get(url)
        if resp.status_code == 404:
            logger.warning("Skipping unavailable nippo index: %s", url)
            continue
        resp.raise_for_status()
        html = _decode_nippo_bytes(resp.content)
        dates.update(parse_open_dates_html(html, cat_dir, after_date=after_date, end_date=end_date))
    return sorted(dates)


def _effective_mid(high: float | None, mid: float | None, low: float | None) -> float | None:
    if mid is not None:
        return mid
    if high is not None and low is not None:
        return (high + low) / 2.0
    return None


def parse_nippo_daily_csv(
    raw_bytes: bytes, *, category: str, market_id: str, market_name: str, day: date
) -> tuple[list[tuple], list[tuple]]:
    """Parse one official daily market CSV into raw_prices and raw_quantities tuples."""
    if category not in CATEGORY_SPECS:
        raise ValueError(f"Unsupported category: {category!r}")
    text = _decode_nippo_bytes(raw_bytes)
    prices: list[tuple] = []
    quantities: list[tuple] = []
    current_kind: str | None = None
    in_table = False
    cur_item: str | None = None
    cur_method: str | None = None

    for row in csv.reader(io.StringIO(text)):
        if not row or all(c.strip() == "" for c in row):
            in_table = False
            cur_item = cur_method = None
            continue
        first = row[0].strip()
        if len(row) == 1 and "（単位：" in first:
            kind = first.split("（単位：", 1)[0].strip()
            current_kind = None if kind == "全分類合計" else kind
            in_table = False
            cur_item = cur_method = None
            continue
        if first == "品名":
            in_table = current_kind is not None
            cur_item = cur_method = None
            continue
        if not in_table or current_kind is None:
            continue
        if first in {"小計", "合計"} or first.endswith("計"):
            in_table = False
            cur_item = cur_method = None
            continue
        if first:
            cur_item = first
            cur_method = None
        if cur_item is None:
            continue
        if len(row) > 2 and row[2].strip():
            cur_method = row[2].strip()
            qty = _parse_num(row[3], allow_zero=True) if len(row) > 3 else None
            quantities.append((category, market_name, market_id, day, current_kind, cur_item, cur_method, qty))
        if cur_method is None:
            continue
        if category == "fresh" and len(row) >= 10:
            variety, origin = _clean_str(row[4]), _clean_str(row[5])
            unit_kg = _parse_num(row[6])
            high_r, mid_r, low_r = _parse_num(row[7]), _parse_num(row[8]), _parse_num(row[9])
            high = high_r / unit_kg if (unit_kg and high_r) else None
            mid = mid_r / unit_kg if (unit_kg and mid_r) else None
            low = low_r / unit_kg if (unit_kg and low_r) else None
            eff = _effective_mid(high, mid, low)
            prices.append((category, market_name, market_id, day, current_kind, cur_item, cur_method, variety, origin, unit_kg, high, mid, low, eff))
        elif category == "fish" and len(row) >= 9:
            origin, brand = _clean_str(row[4]), _clean_str(row[5])
            high, mid, low = _parse_num(row[6]), _parse_num(row[7]), _parse_num(row[8])
            eff = _effective_mid(high, mid, low)
            prices.append((category, market_name, market_id, day, current_kind, cur_item, cur_method, brand, origin, 1.0, high, mid, low, eff))

    return prices, quantities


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
    """Fetch official daily CSVs strictly after annual CSV cutoff and insert into DuckDB."""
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
            cur = conn.execute("SELECT MAX(date) FROM raw_prices WHERE category = ?", [cat])
            max_d = cur.fetchall()[0][0]
            after_date = max_d if max_d is not None else (start_date - timedelta(days=1))
            if after_date >= eff_end:
                continue
            open_dates = list_open_dates_for_range(http, cat, after_date, eff_end)
            if not open_dates:
                continue
            cat_dir, markets = CATEGORY_SPECS[cat]
            logger.info("Supplementing %s from nippo daily CSVs: %d open days (%s .. %s)", cat, len(open_dates), open_dates[0], open_dates[-1])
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

    _insert_df(conn, "raw_prices", price_rows, _PRICE_COLS)
    _insert_df(conn, "raw_quantities", qty_rows, _QTY_COLS)
    return len(price_rows), len(qty_rows)
