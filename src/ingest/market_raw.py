"""Raw CSV parsing and normalization into DuckDB tables."""

from __future__ import annotations

from pathlib import Path

import duckdb

FRESH_PRICE_COLS = {
    "category": "VARCHAR",
    "market": "VARCHAR",
    "market_id": "VARCHAR",
    "date_str": "VARCHAR",
    "kind": "VARCHAR",
    "item": "VARCHAR",
    "sales_method": "VARCHAR",
    "variety": "VARCHAR",
    "origin": "VARCHAR",
    "unit_str": "VARCHAR",
    "high_str": "VARCHAR",
    "mid_str": "VARCHAR",
    "low_str": "VARCHAR",
}

FISH_PRICE_COLS = {
    "category": "VARCHAR",
    "market": "VARCHAR",
    "market_id": "VARCHAR",
    "date_str": "VARCHAR",
    "kind": "VARCHAR",
    "item": "VARCHAR",
    "sales_method": "VARCHAR",
    "origin": "VARCHAR",
    "brand": "VARCHAR",
    "high_str": "VARCHAR",
    "mid_str": "VARCHAR",
    "low_str": "VARCHAR",
}

QUANTITY_COLS = {
    "category": "VARCHAR",
    "market": "VARCHAR",
    "market_id": "VARCHAR",
    "date_str": "VARCHAR",
    "kind": "VARCHAR",
    "item": "VARCHAR",
    "sales_method": "VARCHAR",
    "qty_str": "VARCHAR",
}

_EFFECTIVE_MID_EXPR = """COALESCE(
    mid_yen_per_kg,
    CASE
        WHEN high_yen_per_kg IS NOT NULL AND low_yen_per_kg IS NOT NULL
        THEN (high_yen_per_kg + low_yen_per_kg) / 2.0
        ELSE NULL
    END
) AS effective_mid_yen_per_kg"""


def sql_quote_path(path: Path) -> str:
    """Safely single-quote a resolved filesystem path for DuckDB SQL."""
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def ensure_raw_tables(conn: duckdb.DuckDBPyConnection) -> None:
    """Create raw_prices and raw_quantities tables if they do not exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS raw_prices (
            category VARCHAR,
            market VARCHAR,
            market_id VARCHAR,
            date DATE,
            kind VARCHAR,
            item VARCHAR,
            sales_method VARCHAR,
            variety_or_brand VARCHAR,
            origin VARCHAR,
            unit_kg DOUBLE,
            high_yen_per_kg DOUBLE,
            mid_yen_per_kg DOUBLE,
            low_yen_per_kg DOUBLE,
            effective_mid_yen_per_kg DOUBLE
        );
        CREATE TABLE IF NOT EXISTS raw_quantities (
            category VARCHAR,
            market VARCHAR,
            market_id VARCHAR,
            date DATE,
            kind VARCHAR,
            item VARCHAR,
            sales_method VARCHAR,
            quantity_kg DOUBLE
        );
        """
    )


def _col_spec(cols: dict[str, str]) -> str:
    return ", ".join(f"'{k}': '{v}'" for k, v in cols.items())


def _positive_double_sql(col: str) -> str:
    cast_expr = f"TRY_CAST(NULLIF(TRIM({col}), '') AS DOUBLE)"
    return f"CASE WHEN {cast_expr} > 0 THEN {cast_expr} ELSE NULL END"


def normalize_price_csv(
    conn: duckdb.DuckDBPyConnection,
    csv_path: Path,
    category: str,
) -> int:
    """Parse one fresh or fish price CSV and append normalized rows to raw_prices.

    Uses explicit positional column names with skip=1 so UTF-8 BOM headers never
    break column lookup. Normalizes fresh prices by dividing by unit_kg (skipping
    non-numeric units like Unicode minus '−' or <= 0 values). Fish prices are
    already reported in yen/kg (unit_kg = 1.0).
    """
    ensure_raw_tables(conn)
    quoted = sql_quote_path(csv_path)
    before = conn.execute("SELECT COUNT(*) FROM raw_prices").fetchone()[0]

    if category == "fresh":
        col_spec = _col_spec(FRESH_PRICE_COLS)
        sql = f"""
            INSERT INTO raw_prices
            WITH src AS (
                SELECT * FROM read_csv(
                    {quoted}, header=false, skip=1, columns={{{col_spec}}},
                    ignore_errors=true, null_padding=true
                )
            ),
            parsed AS (
                SELECT
                    'fresh' AS category,
                    TRIM(market) AS market,
                    TRIM(market_id) AS market_id,
                    TRY_CAST(TRIM(date_str) AS DATE) AS date,
                    TRIM(kind) AS kind,
                    TRIM(item) AS item,
                    TRIM(sales_method) AS sales_method,
                    NULLIF(TRIM(variety), '') AS variety_or_brand,
                    NULLIF(TRIM(origin), '') AS origin,
                    {_positive_double_sql("unit_str")} AS unit_kg,
                    TRY_CAST(NULLIF(TRIM(high_str), '') AS DOUBLE) AS high_raw,
                    TRY_CAST(NULLIF(TRIM(mid_str), '') AS DOUBLE) AS mid_raw,
                    TRY_CAST(NULLIF(TRIM(low_str), '') AS DOUBLE) AS low_raw
                FROM src
            ),
            norm AS (
                SELECT
                    category, market, market_id, date, kind, item, sales_method,
                    variety_or_brand, origin, unit_kg,
                    CASE WHEN unit_kg > 0 AND high_raw > 0 THEN high_raw / unit_kg ELSE NULL END AS high_yen_per_kg,
                    CASE WHEN unit_kg > 0 AND mid_raw > 0 THEN mid_raw / unit_kg ELSE NULL END AS mid_yen_per_kg,
                    CASE WHEN unit_kg > 0 AND low_raw > 0 THEN low_raw / unit_kg ELSE NULL END AS low_yen_per_kg
                FROM parsed
                WHERE date IS NOT NULL AND item IS NOT NULL AND item <> ''
            )
            SELECT
                category, market, market_id, date, kind, item, sales_method,
                variety_or_brand, origin, unit_kg,
                high_yen_per_kg, mid_yen_per_kg, low_yen_per_kg,
                {_EFFECTIVE_MID_EXPR}
            FROM norm
        """
    elif category == "fish":
        col_spec = _col_spec(FISH_PRICE_COLS)
        sql = f"""
            INSERT INTO raw_prices
            WITH src AS (
                SELECT * FROM read_csv(
                    {quoted}, header=false, skip=1, columns={{{col_spec}}},
                    ignore_errors=true, null_padding=true
                )
            ),
            parsed AS (
                SELECT
                    'fish' AS category,
                    TRIM(market) AS market,
                    TRIM(market_id) AS market_id,
                    TRY_CAST(TRIM(date_str) AS DATE) AS date,
                    TRIM(kind) AS kind,
                    TRIM(item) AS item,
                    TRIM(sales_method) AS sales_method,
                    NULLIF(TRIM(brand), '') AS variety_or_brand,
                    NULLIF(TRIM(origin), '') AS origin,
                    1.0 AS unit_kg,
                    {_positive_double_sql("high_str")} AS high_yen_per_kg,
                    {_positive_double_sql("mid_str")} AS mid_yen_per_kg,
                    {_positive_double_sql("low_str")} AS low_yen_per_kg
                FROM src
            )
            SELECT
                category, market, market_id, date, kind, item, sales_method,
                variety_or_brand, origin, unit_kg,
                high_yen_per_kg, mid_yen_per_kg, low_yen_per_kg,
                {_EFFECTIVE_MID_EXPR}
            FROM parsed
            WHERE date IS NOT NULL AND item IS NOT NULL AND item <> ''
        """
    else:
        raise ValueError(f"Unsupported category: {category!r}")

    conn.execute(sql)
    after = conn.execute("SELECT COUNT(*) FROM raw_prices").fetchone()[0]
    return after - before


def normalize_quantity_csv(
    conn: duckdb.DuckDBPyConnection,
    csv_path: Path,
    category: str,
) -> int:
    """Parse one fresh or fish quantity CSV and append rows to raw_quantities."""
    if category not in {"fresh", "fish"}:
        raise ValueError(f"Unsupported category: {category!r}")
    ensure_raw_tables(conn)
    quoted = sql_quote_path(csv_path)
    col_spec = _col_spec(QUANTITY_COLS)
    before = conn.execute("SELECT COUNT(*) FROM raw_quantities").fetchone()[0]
    conn.execute(
        f"""
        INSERT INTO raw_quantities
        WITH src AS (
            SELECT * FROM read_csv(
                {quoted}, header=false, skip=1, columns={{{col_spec}}},
                ignore_errors=true, null_padding=true
            )
        )
        SELECT
            '{category}' AS category,
            TRIM(market) AS market,
            TRIM(market_id) AS market_id,
            TRY_CAST(TRIM(date_str) AS DATE) AS date,
            TRIM(kind) AS kind,
            TRIM(item) AS item,
            TRIM(sales_method) AS sales_method,
            CASE
                WHEN TRY_CAST(NULLIF(TRIM(qty_str), '') AS DOUBLE) >= 0
                THEN TRY_CAST(NULLIF(TRIM(qty_str), '') AS DOUBLE)
                ELSE NULL
            END AS quantity_kg
        FROM src
        WHERE TRY_CAST(TRIM(date_str) AS DATE) IS NOT NULL
          AND TRIM(item) <> ''
        """
    )
    after = conn.execute("SELECT COUNT(*) FROM raw_quantities").fetchone()[0]
    return after - before
