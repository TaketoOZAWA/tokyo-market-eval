"""Normalized daily item tables and strictly causal panel construction."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import duckdb

from src.ingest.market_raw import sql_quote_path

logger = logging.getLogger(__name__)

VALID_SALES_METHODS = ("相対", "せり・入札")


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
                category, market, item, sales_method, date,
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
                category, market, item, sales_method, date,
                SUM(quantity_kg) AS quantity_kg
            FROM raw_quantities
            WHERE sales_method IN ({methods_sql})
              {date_filter}
            GROUP BY category, market, item, sales_method, date
        ),
        joined AS (
            SELECT
                p.category, p.market, p.item, p.sales_method, p.date,
                p.mid_price, p.high_price, p.low_price, p.n_origins_m,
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
                category, item, date,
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
                i.category, i.item, c.date,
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
                category, item, date, is_market_open,
                observed_mid_price, observed_high_price, observed_low_price,
                observed_quantity_kg, n_markets, n_origins,
                LAST_VALUE(observed_mid_price IGNORE NULLS) OVER (
                    PARTITION BY category, item ORDER BY date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS ffill_mid_price,
                LAST_VALUE(observed_high_price IGNORE NULLS) OVER (
                    PARTITION BY category, item ORDER BY date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS ffill_high_price,
                LAST_VALUE(observed_low_price IGNORE NULLS) OVER (
                    PARTITION BY category, item ORDER BY date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS ffill_low_price,
                LAST_VALUE(observed_quantity_kg IGNORE NULLS) OVER (
                    PARTITION BY category, item ORDER BY date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS ffill_quantity_kg,
                LAST_VALUE(CASE WHEN is_market_open THEN n_markets ELSE NULL END IGNORE NULLS) OVER (
                    PARTITION BY category, item ORDER BY date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS ffill_n_markets,
                LAST_VALUE(CASE WHEN is_market_open THEN n_origins ELSE NULL END IGNORE NULLS) OVER (
                    PARTITION BY category, item ORDER BY date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS ffill_n_origins,
                LAST_VALUE(CASE WHEN is_market_open THEN date ELSE NULL END IGNORE NULLS) OVER (
                    PARTITION BY category, item ORDER BY date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS last_trade_date
            FROM grid
        )
        SELECT
            category, item, date, is_market_open,
            observed_mid_price, observed_high_price, observed_low_price,
            observed_quantity_kg, n_markets, n_origins,
            COALESCE(ffill_n_markets, 0)::INTEGER AS ffill_n_markets,
            COALESCE(ffill_n_origins, 0)::INTEGER AS ffill_n_origins,
            ffill_mid_price, ffill_high_price, ffill_low_price, ffill_quantity_kg,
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
        quoted_pq = sql_quote_path(export_parquet_path)
        conn.execute(
            f"COPY market_daily_panel TO {quoted_pq} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        logger.info("Exported %s", export_parquet_path)
