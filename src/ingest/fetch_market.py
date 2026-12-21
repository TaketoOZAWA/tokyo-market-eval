"""Fetch and normalize Tokyo Central Wholesale Market daily report CSVs into DuckDB.

Source: Tokyo Open Data Catalog (https://www.opendata.metro.tokyo.lg.jp/shijyou/)
Available fiscal years:
  - fresh (青果): FY2021 onward
  - fish  (水産): FY2020 onward
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import duckdb

from src.ingest.common import (
    DEFAULT_DB_PATH,
    PROCESSED_DIR,
    RAW_MARKET_DIR,
    TOKYO_MARKET_BASE_URL,
    date_to_fiscal_year,
    download_file,
    fiscal_years_for_range,
)

logger = logging.getLogger(__name__)

VALID_SALES_METHODS = ("相対", "せり・入札")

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


def _sql_quote_path(path: Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def _ensure_raw_tables(conn: duckdb.DuckDBPyConnection) -> None:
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
    _ensure_raw_tables(conn)
    quoted = _sql_quote_path(csv_path)

    if category == "fresh":
        col_spec = ", ".join(f"'{k}': '{v}'" for k, v in FRESH_PRICE_COLS.items())
        before = conn.execute("SELECT COUNT(*) FROM raw_prices").fetchone()[0]
        conn.execute(
            f"""
            INSERT INTO raw_prices
            WITH src AS (
                SELECT * FROM read_csv(
                    {quoted},
                    header=false,
                    skip=1,
                    columns={{{col_spec}}},
                    ignore_errors=true,
                    null_padding=true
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
                    CASE
                        WHEN TRY_CAST(NULLIF(TRIM(unit_str), '') AS DOUBLE) > 0
                        THEN TRY_CAST(NULLIF(TRIM(unit_str), '') AS DOUBLE)
                        ELSE NULL
                    END AS unit_kg,
                    TRY_CAST(NULLIF(TRIM(high_str), '') AS DOUBLE) AS high_raw,
                    TRY_CAST(NULLIF(TRIM(mid_str), '') AS DOUBLE) AS mid_raw,
                    TRY_CAST(NULLIF(TRIM(low_str), '') AS DOUBLE) AS low_raw
                FROM src
            ),
            norm AS (
                SELECT
                    category,
                    market,
                    market_id,
                    date,
                    kind,
                    item,
                    sales_method,
                    variety_or_brand,
                    origin,
                    unit_kg,
                    CASE WHEN unit_kg > 0 AND high_raw > 0 THEN high_raw / unit_kg ELSE NULL END AS high_yen_per_kg,
                    CASE WHEN unit_kg > 0 AND mid_raw > 0 THEN mid_raw / unit_kg ELSE NULL END AS mid_yen_per_kg,
                    CASE WHEN unit_kg > 0 AND low_raw > 0 THEN low_raw / unit_kg ELSE NULL END AS low_yen_per_kg
                FROM parsed
                WHERE date IS NOT NULL AND item IS NOT NULL AND item <> ''
            )
            SELECT
                category,
                market,
                market_id,
                date,
                kind,
                item,
                sales_method,
                variety_or_brand,
                origin,
                unit_kg,
                high_yen_per_kg,
                mid_yen_per_kg,
                low_yen_per_kg,
                COALESCE(
                    mid_yen_per_kg,
                    CASE
                        WHEN high_yen_per_kg IS NOT NULL AND low_yen_per_kg IS NOT NULL
                        THEN (high_yen_per_kg + low_yen_per_kg) / 2.0
                        ELSE NULL
                    END
                ) AS effective_mid_yen_per_kg
            FROM norm
            """
        )
        after = conn.execute("SELECT COUNT(*) FROM raw_prices").fetchone()[0]
        return after - before

    if category == "fish":
        col_spec = ", ".join(f"'{k}': '{v}'" for k, v in FISH_PRICE_COLS.items())
        before = conn.execute("SELECT COUNT(*) FROM raw_prices").fetchone()[0]
        conn.execute(
            f"""
            INSERT INTO raw_prices
            WITH src AS (
                SELECT * FROM read_csv(
                    {quoted},
                    header=false,
                    skip=1,
                    columns={{{col_spec}}},
                    ignore_errors=true,
                    null_padding=true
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
                    CASE
                        WHEN TRY_CAST(NULLIF(TRIM(high_str), '') AS DOUBLE) > 0
                        THEN TRY_CAST(NULLIF(TRIM(high_str), '') AS DOUBLE)
                        ELSE NULL
                    END AS high_yen_per_kg,
                    CASE
                        WHEN TRY_CAST(NULLIF(TRIM(mid_str), '') AS DOUBLE) > 0
                        THEN TRY_CAST(NULLIF(TRIM(mid_str), '') AS DOUBLE)
                        ELSE NULL
                    END AS mid_yen_per_kg,
                    CASE
                        WHEN TRY_CAST(NULLIF(TRIM(low_str), '') AS DOUBLE) > 0
                        THEN TRY_CAST(NULLIF(TRIM(low_str), '') AS DOUBLE)
                        ELSE NULL
                    END AS low_yen_per_kg
                FROM src
            )
            SELECT
                category,
                market,
                market_id,
                date,
                kind,
                item,
                sales_method,
                variety_or_brand,
                origin,
                unit_kg,
                high_yen_per_kg,
                mid_yen_per_kg,
                low_yen_per_kg,
                COALESCE(
                    mid_yen_per_kg,
                    CASE
                        WHEN high_yen_per_kg IS NOT NULL AND low_yen_per_kg IS NOT NULL
                        THEN (high_yen_per_kg + low_yen_per_kg) / 2.0
                        ELSE NULL
                    END
                ) AS effective_mid_yen_per_kg
            FROM parsed
            WHERE date IS NOT NULL AND item IS NOT NULL AND item <> ''
            """
        )
        after = conn.execute("SELECT COUNT(*) FROM raw_prices").fetchone()[0]
        return after - before

    raise ValueError(f"Unsupported category: {category!r}")


def normalize_quantity_csv(
    conn: duckdb.DuckDBPyConnection,
    csv_path: Path,
    category: str,
) -> int:
    """Parse one fresh or fish quantity CSV and append rows to raw_quantities."""
    if category not in {"fresh", "fish"}:
        raise ValueError(f"Unsupported category: {category!r}")
    _ensure_raw_tables(conn)
    quoted = _sql_quote_path(csv_path)
    col_spec = ", ".join(f"'{k}': '{v}'" for k, v in QUANTITY_COLS.items())
    before = conn.execute("SELECT COUNT(*) FROM raw_quantities").fetchone()[0]
    conn.execute(
        f"""
        INSERT INTO raw_quantities
        WITH src AS (
            SELECT * FROM read_csv(
                {quoted},
                header=false,
                skip=1,
                columns={{{col_spec}}},
                ignore_errors=true,
                null_padding=true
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


def build_normalized_tables(
    conn: duckdb.DuckDBPyConnection,
    start_date: date | None = None,
    end_date: date | None = None,
    export_parquet_path: Path | None = None,
) -> None:
    """Build item_daily_origins, market_daily_item, and causal market_daily_panel.

    Filters to VALID_SALES_METHODS ('相対', 'せり・入札') to avoid official overlap
    between 第三者販売 / 商物分離 and standard wholesale totals.
    Forward-fill in market_daily_panel is strictly causal (ROWS UNBOUNDED PRECEDING
    TO CURRENT ROW).
    """
    methods_sql = ", ".join(f"'{m}'" for m in VALID_SALES_METHODS)
    date_clauses: list[str] = []
    if start_date is not None:
        date_clauses.append(f"date >= DATE '{start_date.isoformat()}'")
    if end_date is not None:
        date_clauses.append(f"date <= DATE '{end_date.isoformat()}'")
    date_filter = (" AND " + " AND ".join(date_clauses)) if date_clauses else ""

    conn.execute(
        f"""
        CREATE OR REPLACE TABLE item_daily_origins AS
        SELECT
            category,
            item,
            date,
            origin,
            COUNT(*)::BIGINT AS n_rows
        FROM raw_prices
        WHERE sales_method IN ({methods_sql})
          AND origin IS NOT NULL
          AND origin <> ''
          AND origin <> '各地'
          AND origin <> '海外'
          AND origin <> '各地海外込'
          {date_filter}
        GROUP BY category, item, date, origin
        """
    )

    conn.execute(
        f"""
        CREATE OR REPLACE TABLE market_daily_item AS
        WITH price_by_market AS (
            SELECT
                category,
                market,
                item,
                sales_method,
                date,
                MEDIAN(effective_mid_yen_per_kg) FILTER (WHERE effective_mid_yen_per_kg > 0) AS mid_price,
                MEDIAN(high_yen_per_kg) FILTER (WHERE high_yen_per_kg > 0) AS high_price,
                MEDIAN(low_yen_per_kg) FILTER (WHERE low_yen_per_kg > 0) AS low_price,
                COUNT(DISTINCT origin) FILTER (WHERE origin IS NOT NULL AND origin <> '') AS n_origins_m
            FROM raw_prices
            WHERE sales_method IN ({methods_sql})
              {date_filter}
            GROUP BY category, market, item, sales_method, date
        ),
        qty_by_market AS (
            SELECT
                category,
                market,
                item,
                sales_method,
                date,
                SUM(quantity_kg) AS quantity_kg
            FROM raw_quantities
            WHERE sales_method IN ({methods_sql})
              {date_filter}
            GROUP BY category, market, item, sales_method, date
        ),
        joined AS (
            SELECT
                p.category,
                p.market,
                p.item,
                p.sales_method,
                p.date,
                p.mid_price,
                p.high_price,
                p.low_price,
                p.n_origins_m,
                COALESCE(q.quantity_kg, 0.0) AS quantity_kg
            FROM price_by_market p
            LEFT JOIN qty_by_market q
              ON p.category = q.category
             AND p.market = q.market
             AND p.item = q.item
             AND p.sales_method = q.sales_method
             AND p.date = q.date
        ),
        origin_counts AS (
            SELECT
                category,
                item,
                date,
                COUNT(DISTINCT origin) FILTER (WHERE origin IS NOT NULL AND origin <> '') AS n_origins
            FROM raw_prices
            WHERE sales_method IN ({methods_sql})
              {date_filter}
            GROUP BY category, item, date
        )
        SELECT
            j.category,
            j.item,
            j.date,
            COALESCE(
                SUM(j.mid_price * j.quantity_kg) FILTER (WHERE j.mid_price > 0 AND j.quantity_kg > 0)
                / NULLIF(SUM(j.quantity_kg) FILTER (WHERE j.mid_price > 0 AND j.quantity_kg > 0), 0),
                MEDIAN(j.mid_price) FILTER (WHERE j.mid_price > 0)
            ) AS mid_price,
            COALESCE(
                SUM(j.high_price * j.quantity_kg) FILTER (WHERE j.high_price > 0 AND j.quantity_kg > 0)
                / NULLIF(SUM(j.quantity_kg) FILTER (WHERE j.high_price > 0 AND j.quantity_kg > 0), 0),
                MEDIAN(j.high_price) FILTER (WHERE j.high_price > 0)
            ) AS high_price,
            COALESCE(
                SUM(j.low_price * j.quantity_kg) FILTER (WHERE j.low_price > 0 AND j.quantity_kg > 0)
                / NULLIF(SUM(j.quantity_kg) FILTER (WHERE j.low_price > 0 AND j.quantity_kg > 0), 0),
                MEDIAN(j.low_price) FILTER (WHERE j.low_price > 0)
            ) AS low_price,
            SUM(j.quantity_kg) AS total_quantity_kg,
            COUNT(DISTINCT j.market)::INTEGER AS n_markets,
            COALESCE(MAX(o.n_origins), 0)::INTEGER AS n_origins
        FROM joined j
        LEFT JOIN origin_counts o
          ON j.category = o.category
         AND j.item = o.item
         AND j.date = o.date
        GROUP BY j.category, j.item, j.date
        HAVING mid_price IS NOT NULL AND mid_price > 0
        ORDER BY j.category, j.item, j.date
        """
    )

    conn.execute(
        """
        CREATE OR REPLACE TABLE market_daily_panel AS
        WITH bounds AS (
            SELECT MIN(date) AS min_date, MAX(date) AS max_date
            FROM market_daily_item
        ),
        calendar AS (
            SELECT CAST(gs AS DATE) AS date
            FROM bounds, generate_series(bounds.min_date, bounds.max_date, INTERVAL 1 DAY) AS t(gs)
        ),
        items AS (
            SELECT DISTINCT category, item
            FROM market_daily_item
        ),
        grid AS (
            SELECT
                i.category,
                i.item,
                c.date,
                m.mid_price AS observed_mid_price,
                m.high_price AS observed_high_price,
                m.low_price AS observed_low_price,
                m.total_quantity_kg AS observed_quantity_kg,
                COALESCE(m.n_markets, 0)::INTEGER AS n_markets,
                COALESCE(m.n_origins, 0)::INTEGER AS n_origins,
                (m.mid_price IS NOT NULL) AS is_market_open
            FROM items i
            CROSS JOIN calendar c
            LEFT JOIN market_daily_item m
              ON i.category = m.category
             AND i.item = m.item
             AND c.date = m.date
        ),
        ffilled AS (
            SELECT
                category,
                item,
                date,
                is_market_open,
                observed_mid_price,
                observed_high_price,
                observed_low_price,
                observed_quantity_kg,
                n_markets,
                n_origins,
                LAST_VALUE(observed_mid_price IGNORE NULLS) OVER (
                    PARTITION BY category, item
                    ORDER BY date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS ffill_mid_price,
                LAST_VALUE(observed_high_price IGNORE NULLS) OVER (
                    PARTITION BY category, item
                    ORDER BY date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS ffill_high_price,
                LAST_VALUE(observed_low_price IGNORE NULLS) OVER (
                    PARTITION BY category, item
                    ORDER BY date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS ffill_low_price,
                LAST_VALUE(observed_quantity_kg IGNORE NULLS) OVER (
                    PARTITION BY category, item
                    ORDER BY date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS ffill_quantity_kg,
                LAST_VALUE(CASE WHEN is_market_open THEN date ELSE NULL END IGNORE NULLS) OVER (
                    PARTITION BY category, item
                    ORDER BY date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS last_trade_date
            FROM grid
        )
        SELECT
            category,
            item,
            date,
            is_market_open,
            observed_mid_price,
            observed_high_price,
            observed_low_price,
            observed_quantity_kg,
            n_markets,
            n_origins,
            ffill_mid_price,
            ffill_high_price,
            ffill_low_price,
            ffill_quantity_kg,
            CASE
                WHEN last_trade_date IS NOT NULL
                THEN DATEDIFF('day', last_trade_date, date)::INTEGER
                ELSE NULL
            END AS days_since_last_trade
        FROM ffilled
        ORDER BY category, item, date
        """
    )

    if export_parquet_path is not None:
        export_parquet_path.parent.mkdir(parents=True, exist_ok=True)
        quoted_pq = _sql_quote_path(export_parquet_path)
        conn.execute(
            f"COPY market_daily_panel TO {quoted_pq} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        logger.info("Exported %s", export_parquet_path)


def fetch_and_build_market_db(
    start_date: date,
    end_date: date,
    *,
    categories: Sequence[str] = ("fresh", "fish"),
    db_path: Path = DEFAULT_DB_PATH,
    force: bool = False,
) -> Path:
    """Download Tokyo market CSVs for requested range and build DuckDB tables."""
    current_fy = date_to_fiscal_year(date.today())
    fys = fiscal_years_for_range(start_date, end_date)
    logger.info("Fetching market CSVs for fiscal years %s, categories=%s", fys, list(categories))

    downloaded: list[tuple[str, str, Path]] = []
    for fy in fys:
        fy_dir = RAW_MARKET_DIR / str(fy)
        max_age_hours = 24.0 if fy >= current_fy else None
        for cat in categories:
            for kind in ("price", "quantity"):
                fname = f"result_{kind}_{cat}.csv"
                url = f"{TOKYO_MARKET_BASE_URL}/{fy}/{fname}"
                dest = fy_dir / fname
                try:
                    download_file(url, dest, force=force, max_age_hours=max_age_hours)
                    downloaded.append((cat, kind, dest))
                except FileNotFoundError:
                    logger.warning("Skipping unavailable file: %s", url)

    if not downloaded:
        raise RuntimeError("No market CSV files could be downloaded.")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(db_path))
    try:
        conn.execute("DROP TABLE IF EXISTS raw_prices")
        conn.execute("DROP TABLE IF EXISTS raw_quantities")
        _ensure_raw_tables(conn)

        for cat, kind, path in downloaded:
            if kind == "price":
                n = normalize_price_csv(conn, path, cat)
            else:
                n = normalize_quantity_csv(conn, path, cat)
            logger.info("Loaded %s (%s/%s): %d rows", path.name, cat, kind, n)

        build_normalized_tables(
            conn,
            start_date=start_date,
            end_date=end_date,
            export_parquet_path=PROCESSED_DIR / "market_daily_panel.parquet",
        )

        n_raw_p = conn.execute("SELECT COUNT(*) FROM raw_prices").fetchone()[0]
        n_raw_q = conn.execute("SELECT COUNT(*) FROM raw_quantities").fetchone()[0]
        n_daily = conn.execute("SELECT COUNT(*) FROM market_daily_item").fetchone()[0]
        n_panel = conn.execute("SELECT COUNT(*) FROM market_daily_panel").fetchone()[0]
        min_d, max_d = conn.execute(
            "SELECT MIN(date), MAX(date) FROM market_daily_panel"
        ).fetchone()
        logger.info(
            "Build complete: raw_prices=%d, raw_quantities=%d, market_daily_item=%d, "
            "market_daily_panel=%d (%s .. %s)",
            n_raw_p,
            n_raw_q,
            n_daily,
            n_panel,
            min_d,
            max_d,
        )
    finally:
        conn.close()

    return db_path


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch Tokyo Central Wholesale Market daily CSVs into DuckDB."
    )
    parser.add_argument(
        "--start",
        type=date.fromisoformat,
        default=date(2023, 1, 1),
        help="Start date (YYYY-MM-DD). Default: 2023-01-01",
    )
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=date.today(),
        help="End date (YYYY-MM-DD). Default: today",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=["fresh", "fish"],
        default=["fresh", "fish"],
        help="Market categories to fetch. Default: fresh fish",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Output DuckDB path. Default: {DEFAULT_DB_PATH}",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download cached CSV files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    fetch_and_build_market_db(
        start_date=args.start,
        end_date=args.end,
        categories=args.categories,
        db_path=args.db,
        force=args.force,
    )


if __name__ == "__main__":
    main()
