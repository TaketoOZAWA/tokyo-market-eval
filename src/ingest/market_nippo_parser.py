"""Pure parsers and constants for Tokyo Central Wholesale Market daily report CSV/HTML."""

from __future__ import annotations

import csv
import io
import re
from datetime import date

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

PRICE_COLS = [
    "category", "market", "market_id", "date", "kind", "item", "sales_method",
    "variety_or_brand", "origin", "unit_kg", "high_yen_per_kg",
    "mid_yen_per_kg", "low_yen_per_kg", "effective_mid_yen_per_kg",
]
QTY_COLS = [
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


def decode_nippo_bytes(raw_bytes: bytes) -> str:
    """Decode Shift-JIS (cp932) or UTF-8 BOM daily report payload bytes."""
    for enc in ("cp932", "utf-8-sig"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("cp932", errors="replace")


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
    text = decode_nippo_bytes(raw_bytes)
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
