"""Pre-indexed causal NumPy lookups for fast forecast context extraction and auditing."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from datetime import date
from typing import Any

import numpy as np
import pandas as pd


def round_or_none(val: Any, digits: int = 2) -> float | None:
    """Round finite numeric values or return None for missing/non-finite inputs."""
    if val is None:
        return None
    f = float(val)
    return round(f, digits) if np.isfinite(f) else None


def _to_day_scalar(value: date | pd.Timestamp) -> np.datetime64:
    return np.datetime64(pd.Timestamp(value).date(), "D")


def _to_day_array(series: pd.Series) -> np.ndarray:
    return pd.to_datetime(series).to_numpy(dtype="datetime64[D]")


class WeatherIndex:
    """Per-origin sorted weather arrays supporting O(log T) causal window summaries."""

    def __init__(self, by_origin: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> None:
        self._by_origin = by_origin

    @classmethod
    def from_df(cls, weather_df: pd.DataFrame | None) -> WeatherIndex:
        if weather_df is None or weather_df.empty:
            return cls({})
        by_origin: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        tmp = weather_df.assign(_d=_to_day_array(weather_df["date"])).sort_values(["origin", "_d"], kind="mergesort")
        for origin, grp in tmp.groupby("origin", sort=False):
            dates = grp["_d"].to_numpy(dtype="datetime64[D]")
            temp = pd.to_numeric(grp["temp_mean"], errors="coerce").to_numpy(dtype=np.float64)
            precip = pd.to_numeric(grp["precip_sum"], errors="coerce").to_numpy(dtype=np.float64)
            sun = pd.to_numeric(grp["sunshine_sec"], errors="coerce").to_numpy(dtype=np.float64)
            by_origin[str(origin)] = (dates, temp, precip, sun)
        return cls(by_origin)

    def _agg_for_weights(
        self,
        weights: Mapping[str, float],
        start_d: np.datetime64,
        end_d: np.datetime64,
    ) -> dict[str, float | None] | None:
        matched: list[tuple[float, float, float, float]] = []
        for origin, w_val in weights.items():
            entry = self._by_origin.get(str(origin))
            if entry is None:
                continue
            dates, temp, precip, sun = entry
            lo = int(np.searchsorted(dates, start_d, side="right"))
            hi = int(np.searchsorted(dates, end_d, side="right"))
            if hi <= lo:
                continue
            t_sl, p_sl, s_sl = temp[lo:hi], precip[lo:hi], sun[lo:hi]
            t_mean = float(np.nanmean(t_sl)) if np.any(np.isfinite(t_sl)) else float("nan")
            p_sum = float(np.nansum(p_sl))
            s_mean = float(np.nanmean(s_sl)) if np.any(np.isfinite(s_sl)) else float("nan")
            matched.append((float(w_val), t_mean, p_sum, s_mean))

        if not matched:
            return None
        arr = np.asarray(matched, dtype=np.float64)
        w_arr = arr[:, 0]
        if not np.any(w_arr > 0):
            return None
        w_arr = w_arr / np.sum(w_arr)

        def _wmean(col_idx: int) -> float | None:
            vals = arr[:, col_idx]
            mask = np.isfinite(vals)
            if not np.any(mask):
                return None
            wm = w_arr[mask]
            return round_or_none(float(np.sum(wm * vals[mask]) / np.sum(wm)), 2)

        return {
            "temp_mean": _wmean(1),
            "precip_sum": _wmean(2),
            "sunshine_sec": _wmean(3),
        }

    def weighted_summary(
        self,
        weights: Mapping[str, float],
        start_exclusive: date | pd.Timestamp,
        end_inclusive: date | pd.Timestamp,
    ) -> dict[str, float | None] | None:
        if not self._by_origin:
            return None
        start_d, end_d = _to_day_scalar(start_exclusive), _to_day_scalar(end_inclusive)
        if end_d <= start_d:
            return None
        eff_w = dict(weights) if weights else {"東京": 1.0}
        res = self._agg_for_weights(eff_w, start_d, end_d)
        if res is not None:
            return res
        return self._agg_for_weights({"東京": 1.0}, start_d, end_d)


class PanelOpenIndex:
    """Per-(category, item) sorted open-day arrays for fast causal price/quantity stats."""

    def __init__(self, by_key: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
        self._by_key = by_key

    @classmethod
    def from_df(cls, panel_df: pd.DataFrame) -> PanelOpenIndex:
        if panel_df.empty:
            return cls({})
        open_df = panel_df.loc[panel_df["is_market_open"].astype(bool)]
        if open_df.empty:
            return cls({})
        tmp = open_df.assign(_d=_to_day_array(open_df["date"])).sort_values(["category", "item", "_d"], kind="mergesort")
        by_key: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for (cat, item), grp in tmp.groupby(["category", "item"], sort=False):
            dates = grp["_d"].to_numpy(dtype="datetime64[D]")
            prices = pd.to_numeric(grp["observed_mid_price"], errors="coerce").to_numpy(dtype=np.float64)
            qty = pd.to_numeric(grp["observed_quantity_kg"], errors="coerce").to_numpy(dtype=np.float64)
            by_key[(str(cat), str(item))] = (dates, prices, qty)
        return cls(by_key)

    def window_stats(
        self,
        cat: str,
        item: str,
        start_exclusive: date | pd.Timestamp,
        end_inclusive: date | pd.Timestamp,
    ) -> tuple[float | None, float | None]:
        entry = self._by_key.get((cat, item))
        if entry is None:
            return None, None
        dates, prices, qty = entry
        lo = int(np.searchsorted(dates, _to_day_scalar(start_exclusive), side="right"))
        hi = int(np.searchsorted(dates, _to_day_scalar(end_inclusive), side="right"))
        if hi <= lo:
            return None, None
        q_valid = qty[lo:hi][np.isfinite(qty[lo:hi])]
        p_valid = prices[lo:hi][np.isfinite(prices[lo:hi])]
        q_mean = round_or_none(float(np.mean(q_valid)), 1) if q_valid.size else None
        p_std = round_or_none(float(np.std(p_valid, ddof=0)), 2) if p_valid.size >= 2 else None
        return q_mean, p_std

    def window_qty_mean(
        self,
        cat: str,
        item: str,
        start_exclusive: date | pd.Timestamp,
        end_inclusive: date | pd.Timestamp,
    ) -> float | None:
        entry = self._by_key.get((cat, item))
        if entry is None:
            return None
        dates, _, qty = entry
        lo = int(np.searchsorted(dates, _to_day_scalar(start_exclusive), side="right"))
        hi = int(np.searchsorted(dates, _to_day_scalar(end_inclusive), side="right"))
        if hi <= lo:
            return None
        q_valid = qty[lo:hi][np.isfinite(qty[lo:hi])]
        return float(np.mean(q_valid)) if q_valid.size else None


class OriginsIndex:
    """Per-(category, item) sorted origin count arrays for O(log T) share and TV lookups."""

    def __init__(self, by_key: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
        self._by_key = by_key

    @classmethod
    def from_df(cls, origins_df: pd.DataFrame | None) -> OriginsIndex:
        if origins_df is None or origins_df.empty:
            return cls({})
        tmp = origins_df.assign(_d=_to_day_array(origins_df["date"])).sort_values(["category", "item", "_d"], kind="mergesort")
        by_key: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for (cat, item), grp in tmp.groupby(["category", "item"], sort=False):
            dates = grp["_d"].to_numpy(dtype="datetime64[D]")
            names = grp["origin"].astype(str).to_numpy(dtype=object)
            n_rows = pd.to_numeric(grp["n_rows"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            by_key[(str(cat), str(item))] = (dates, names, n_rows)
        return cls(by_key)

    def _sum_counts(
        self,
        cat: str,
        item: str,
        start_exclusive: date | pd.Timestamp,
        end_inclusive: date | pd.Timestamp,
    ) -> dict[str, float]:
        entry = self._by_key.get((cat, item))
        if entry is None:
            return {}
        dates, names, n_rows = entry
        lo = int(np.searchsorted(dates, _to_day_scalar(start_exclusive), side="right"))
        hi = int(np.searchsorted(dates, _to_day_scalar(end_inclusive), side="right"))
        if hi <= lo:
            return {}
        totals: dict[str, float] = defaultdict(float)
        for name, val in zip(names[lo:hi], n_rows[lo:hi], strict=True):
            totals[str(name)] += float(val)
        return dict(totals)

    def top_origins(
        self,
        cat: str,
        item: str,
        start_exclusive: date | pd.Timestamp,
        end_inclusive: date | pd.Timestamp,
        *,
        top_k: int = 3,
    ) -> dict[str, float]:
        totals = self._sum_counts(cat, item, start_exclusive, end_inclusive)
        total_n = sum(totals.values())
        if total_n <= 0:
            return {}
        ordered = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return {k: round(v / total_n, 4) for k, v in ordered}

    def tv_distance(
        self,
        cat: str,
        item: str,
        start_exclusive: date | pd.Timestamp,
        end_inclusive: date | pd.Timestamp,
        baseline_shares: Mapping[str, float],
    ) -> float | None:
        if not self._by_key or not baseline_shares:
            return None
        totals = self._sum_counts(cat, item, start_exclusive, end_inclusive)
        denom = sum(totals.values())
        if denom <= 0:
            return None
        real_shares = {k: v / denom for k, v in totals.items()}
        all_keys = set(baseline_shares) | set(real_shares)
        return 0.5 * sum(abs(real_shares.get(k, 0.0) - float(baseline_shares.get(k, 0.0))) for k in all_keys)
