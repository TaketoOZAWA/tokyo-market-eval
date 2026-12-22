"""Strictly causal moving-average baseline and trend-regime audit evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from eval.metrics import wmape
from src.audit.store import _round_or_none

BEST_MA_LABEL = "cal_ema_2d"
REGIME_PAIR_LABEL = "open_sma_5t/open_sma_25t"
TREND_REGIMES = ("uptrend", "range", "downtrend")


def compute_causal_ma_lookup(
    panel_df: pd.DataFrame,
) -> dict[tuple[str, str, date], dict[str, float | None]]:
    """Compute strictly causal cal_ema_2d, open_sma_5t, and open_sma_25t per (cat, item, date)."""
    if panel_df.empty:
        return {}
    cols = ["category", "item", "date", "is_market_open", "observed_mid_price"]
    if "ffill_mid_price" in panel_df.columns:
        cols.append("ffill_mid_price")
    df = panel_df[cols].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["category", "item", "date"]).reset_index(drop=True)

    lookup: dict[tuple[str, str, date], dict[str, float | None]] = {}
    for (cat, item), g in df.groupby(["category", "item"], sort=False):
        obs = pd.to_numeric(g["observed_mid_price"], errors="coerce")
        if "ffill_mid_price" in g.columns:
            ff = pd.to_numeric(g["ffill_mid_price"], errors="coerce")
        else:
            ff = obs.where(obs.gt(0)).ffill()

        ema2 = ff.ewm(span=2, adjust=False, min_periods=1).mean()
        open_mask = g["is_market_open"].astype(bool) & obs.gt(0)
        open_vals = obs.loc[open_mask]
        sma5 = open_vals.rolling(5, min_periods=1).mean().reindex(g.index).ffill()
        sma25 = open_vals.rolling(25, min_periods=1).mean().reindex(g.index).ffill()

        cat_s, item_s = str(cat), str(item)
        dates = g["date"].dt.date.tolist()
        for dt_val, e2, m5, m25 in zip(dates, ema2.tolist(), sma5.tolist(), sma25.tolist(), strict=True):
            lookup[(cat_s, item_s, dt_val)] = {
                "cal_ema_2d": _round_or_none(e2, 4),
                "open_sma_5t": _round_or_none(m5, 4),
                "open_sma_25t": _round_or_none(m25, 4),
            }
    return lookup


def classify_trend_regime(
    ma_short: float | None,
    ma_long: float | None,
    *,
    band: float = 0.02,
) -> str:
    """Classify origin trend regime from short vs long moving average ratio."""
    if ma_short is None or ma_long is None or ma_short <= 0 or ma_long <= 0:
        return "unknown"
    ratio = ma_short / ma_long
    if ratio > 1.0 + band:
        return "uptrend"
    if ratio < 1.0 - band:
        return "downtrend"
    return "range"


def _pct_vs(model_wm: float, ref_wm: float) -> float | None:
    if np.isfinite(model_wm) and np.isfinite(ref_wm) and ref_wm > 0:
        return _round_or_none((model_wm - ref_wm) / ref_wm * 100.0, 2)
    return None


def _score_ma_horizon(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    yt = np.array([r["actual"] for r in rows], dtype=np.float64)
    yp = np.array([r["pred"] for r in rows], dtype=np.float64)
    cur = np.array([r["cur"] for r in rows], dtype=np.float64)
    wt = np.array([r["w"] for r in rows], dtype=np.float64)
    ema2 = np.array([r["ema2"] if r["ema2"] is not None else r["cur"] for r in rows], dtype=np.float64)

    wm_m = wmape(yt, yp, wt)
    wm_e = wmape(yt, ema2, wt)

    act_diff = yt - cur
    pred_diff = yp - cur
    moved = np.abs(act_diff) > 1e-6
    dir_acc = float(np.mean(np.sign(act_diff[moved]) == np.sign(pred_diff[moved]))) if moved.any() else None

    big = np.abs(act_diff / np.where(cur > 0, cur, np.nan)) >= 0.03
    dir_big = float(np.mean(np.sign(act_diff[big]) == np.sign(pred_diff[big]))) if big.any() else None

    m5_vals = [r for r in rows if r["ma5"] is not None and r["ma5"] > 0]
    above5 = float(np.mean([(r["actual"] > r["ma5"]) == (r["pred"] > r["ma5"]) for r in m5_vals])) if m5_vals else None
    m25_vals = [r for r in rows if r["ma25"] is not None and r["ma25"] > 0]
    above25 = float(np.mean([(r["actual"] > r["ma25"]) == (r["pred"] > r["ma25"]) for r in m25_vals])) if m25_vals else None

    return {
        "n": len(rows),
        "model_wmape": _round_or_none(wm_m, 4),
        "best_ma_wmape": _round_or_none(wm_e, 4),
        "vs_best_ma_pct": _pct_vs(wm_m, wm_e),
        "dir_acc": _round_or_none(dir_acc, 4),
        "dir_acc_move_3pct": _round_or_none(dir_big, 4),
        "above_ma5t_acc": _round_or_none(above5, 4),
        "above_ma25t_acc": _round_or_none(above25, 4),
    }


def build_ma_evaluation(
    evaluated_records: Sequence[Mapping[str, Any]],
    panel_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate matured forecasts against best causal MA baseline and trend regimes."""
    evaluated = [r for r in evaluated_records if r.get("status") == "evaluated"]
    if not evaluated:
        return {
            "best_ma_label": BEST_MA_LABEL,
            "regime_pair": REGIME_PAIR_LABEL,
            "by_horizon": {},
            "by_trend_regime": {},
        }

    ma_lookup = compute_causal_ma_lookup(panel_df)
    enriched: list[dict[str, Any]] = []
    for r in evaluated:
        orig_d = date.fromisoformat(str(r["origin_date"]))
        ref = ma_lookup.get((str(r["category"]), str(r["item"]), orig_d), {})
        w_raw = r.get("actual_qty_kg")
        w = float(w_raw) if (w_raw is not None and float(w_raw) > 0) else 1.0
        enriched.append({
            "h": int(r["horizon_days"]),
            "actual": float(r["actual_price"]),
            "pred": float(r["pred_price"]),
            "cur": float(r["current_price"]),
            "w": w,
            "ema2": ref.get("cal_ema_2d"),
            "ma5": ref.get("open_sma_5t"),
            "ma25": ref.get("open_sma_25t"),
            "regime": classify_trend_regime(ref.get("open_sma_5t"), ref.get("open_sma_25t")),
        })

    by_horizon = {
        str(h): _score_ma_horizon([x for x in enriched if x["h"] == h])
        for h in sorted({x["h"] for x in enriched})
    }

    by_regime: dict[str, dict[str, Any]] = {}
    for reg in TREND_REGIMES:
        sub = [x for x in enriched if x["regime"] == reg]
        if not sub:
            continue
        yt = np.array([x["actual"] for x in sub], dtype=np.float64)
        yp = np.array([x["pred"] for x in sub], dtype=np.float64)
        cur = np.array([x["cur"] for x in sub], dtype=np.float64)
        wt = np.array([x["w"] for x in sub], dtype=np.float64)
        ema2 = np.array([x["ema2"] if x["ema2"] is not None else x["cur"] for x in sub], dtype=np.float64)
        wm_m, wm_n, wm_e = wmape(yt, yp, wt), wmape(yt, cur, wt), wmape(yt, ema2, wt)
        by_regime[reg] = {
            "n": len(sub),
            "model_wmape": _round_or_none(wm_m, 4),
            "naive_wmape": _round_or_none(wm_n, 4),
            "best_ma_wmape": _round_or_none(wm_e, 4),
            "vs_naive_pct": _pct_vs(wm_m, wm_n),
            "vs_best_ma_pct": _pct_vs(wm_m, wm_e),
        }

    return {
        "best_ma_label": BEST_MA_LABEL,
        "regime_pair": REGIME_PAIR_LABEL,
        "by_horizon": by_horizon,
        "by_trend_regime": by_regime,
    }
