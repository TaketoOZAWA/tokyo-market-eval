"""Shared paths, fiscal year helpers, and resilient HTTP download utilities."""

from __future__ import annotations

import logging
import time
from datetime import date
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_MARKET_DIR = RAW_DIR / "market"
RAW_MARKET_RECENT_DIR = RAW_MARKET_DIR / "recent"
RAW_WEATHER_DIR = RAW_DIR / "weather"
PROCESSED_DIR = DATA_DIR / "processed"
DEFAULT_DB_PATH = DATA_DIR / "market.duckdb"

TOKYO_MARKET_BASE_URL = "https://www.opendata.metro.tokyo.lg.jp/shijyou"
NIPPO_BASE_URL = "https://www.shijou-nippo.metro.tokyo.lg.jp/SN"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
USER_AGENT = "tokyo-market-eval/0.1 (+https://github.com/tokyo-market-eval)"


def date_to_fiscal_year(d: date) -> int:
    """Convert a calendar date to Japanese fiscal year (Apr 1 - Mar 31)."""
    return d.year if d.month >= 4 else d.year - 1


def fiscal_years_for_range(start: date, end: date) -> list[int]:
    """Return all Japanese fiscal years overlapping [start, end]."""
    if start > end:
        raise ValueError(f"start ({start}) must be <= end ({end})")
    fy_start = date_to_fiscal_year(start)
    fy_end = date_to_fiscal_year(end)
    return list(range(fy_start, fy_end + 1))


def is_cache_stale(path: Path, max_age_hours: float = 24.0) -> bool:
    """Return True if file does not exist or is older than max_age_hours."""
    if not path.exists() or path.stat().st_size == 0:
        return True
    age_seconds = time.time() - path.stat().st_mtime
    return age_seconds > max_age_hours * 3600.0


def download_file(
    url: str,
    dest: Path,
    *,
    force: bool = False,
    max_retries: int = 4,
    timeout: float = 60.0,
    max_age_hours: float | None = None,
) -> Path:
    """Download URL to dest atomically with retry/backoff and local caching.

    If max_age_hours is None, any non-empty existing file is reused unless force=True.
    If max_age_hours is provided, existing files older than max_age_hours are refreshed.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and dest.exists() and dest.stat().st_size > 0:
        if max_age_hours is None or not is_cache_stale(dest, max_age_hours=max_age_hours):
            logger.info("Using cached file: %s", dest)
            return dest

    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    last_exc: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            logger.info("Downloading %s (attempt %d/%d)...", url, attempt, max_retries)
            with httpx.Client(
                timeout=httpx.Timeout(timeout, connect=20.0),
                headers={"User-Agent": USER_AGENT},
                follow_redirects=True,
            ) as client:
                with client.stream("GET", url) as resp:
                    if resp.status_code == 404:
                        raise FileNotFoundError(f"HTTP 404 Not Found: {url}")
                    resp.raise_for_status()
                    with tmp_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1 << 16):
                            fh.write(chunk)
            tmp_path.replace(dest)
            logger.info("Saved %s (%d bytes)", dest, dest.stat().st_size)
            return dest
        except FileNotFoundError:
            tmp_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            last_exc = exc
            if attempt < max_retries:
                sleep_s = min(2.0 ** attempt, 20.0)
                logger.warning("Download failed (%s). Retrying in %.1fs...", exc, sleep_s)
                time.sleep(sleep_s)

    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_exc}")
