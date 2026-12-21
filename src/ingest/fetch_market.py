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
import httpx

from src.ingest.common import (
    DEFAULT_DB_PATH,
    PROCESSED_DIR,
    RAW_MARKET_DIR,
    TOKYO_MARKET_BASE_URL,
    date_to_fiscal_year,
    download_file,
    fiscal_years_for_range,
)
from src.ingest.market_panel import VALID_SALES_METHODS, build_normalized_tables
from src.ingest.market_raw import (
    ensure_raw_tables,
    normalize_price_csv,
    normalize_quantity_csv,
)
from src.ingest.market_recent import supplement_recent_market_data

logger = logging.getLogger(__name__)

__all__ = [
    "VALID_SALES_METHODS",
    "build_normalized_tables",
    "fetch_and_build_market_db",
    "main",
    "normalize_price_csv",
    "normalize_quantity_csv",
]


def fetch_and_build_market_db(
    start_date: date,
    end_date: date,
    *,
    categories: Sequence[str] = ("fresh", "fish"),
    db_path: Path = DEFAULT_DB_PATH,
    force: bool = False,
    include_recent: bool = True,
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
        ensure_raw_tables(conn)

        for cat, kind, path in downloaded:
            if kind == "price":
                n = normalize_price_csv(conn, path, cat)
            else:
                n = normalize_quantity_csv(conn, path, cat)
            logger.info("Loaded %s (%s/%s): %d rows", path.name, cat, kind, n)

        if include_recent:
            try:
                n_rp, n_rq = supplement_recent_market_data(
                    conn,
                    start_date=start_date,
                    end_date=end_date,
                    categories=categories,
                    force=force,
                )
                logger.info("Supplemented recent daily CSVs: prices=%d, quantities=%d", n_rp, n_rq)
            except (httpx.HTTPError, RuntimeError) as exc:
                logger.warning("Recent nippo supplementation failed; keeping annual CSV data only: %s", exc)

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
    parser.add_argument(
        "--no-recent",
        dest="include_recent",
        action="store_false",
        default=True,
        help="Skip supplementing post-annual-CSV open days from official daily CSVs.",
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
        include_recent=args.include_recent,
    )


if __name__ == "__main__":
    main()
