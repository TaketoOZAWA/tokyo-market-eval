"""Strictly causal YoY forward return, New-Year split, short momentum, and ratio clipping."""

from __future__ import annotations

import numpy as np
import pandas as pd

LOG_RET_CLIP = 2.0
_MIN_POS_PRICE = 1e-9


def _clipped_log_ratio(num: pd.Series, den: pd.Series, *, clip: float = LOG_RET_CLIP) -> np.ndarray:
    den_safe = den.where(den > _MIN_POS_PRICE, np.nan)
    num_safe = num.where(num > _MIN_POS_PRICE, np.nan)
    ratio = (num_safe / den_safe).clip(np.exp(-clip), np.exp(clip))
    return np.log(ratio.to_numpy(dtype=np.float64))


def apply_price_ratio_clips(out: pd.DataFrame) -> None:
    """Clip extreme price spread, return, and YoY ratios in place."""
    if "price_spread_ratio" in out.columns:
        out["price_spread_ratio"] = out["price_spread_ratio"].clip(lower=0.0, upper=5.0)
    for col in ("price_ret_7d", "price_ret_14d", "price_ret_28d"):
        if col in out.columns:
            out[col] = out[col].clip(lower=-0.95, upper=5.0)
    if "price_yoy_ratio" in out.columns:
        out["price_yoy_ratio"] = out["price_yoy_ratio"].clip(lower=0.1, upper=10.0)


def add_yoy_seasonal_features(
    out: pd.DataFrame,
    *,
    horizon: int,
    dormancy_days: int = 21,
) -> list[str]:
    """Append dormancy-masked YoY same-horizon log return and pre/post New-Year flags.

    Requires out to be sorted by ['category', 'item', 'date'] ascending.
    For horizon >= 364 or horizon <= 0, price_yoy_fwd_log_ret is left as NaN so
    future prices can never be referenced.
    """
    if 0 < horizon < 364:
        grp_p = out.groupby(["category", "item"], sort=False)["ffill_mid_price"]
        grp_s = out.groupby(["category", "item"], sort=False)["days_since_last_trade"]
        p_start = grp_p.shift(364)
        p_end = grp_p.shift(364 - horizon)
        s_start = grp_s.shift(364)
        s_end = grp_s.shift(364 - horizon)
        valid = (
            s_start.notna()
            & s_end.notna()
            & (s_start < dormancy_days)
            & (s_end < dormancy_days)
            & (p_start > _MIN_POS_PRICE)
            & (p_end > _MIN_POS_PRICE)
        )
        raw_log_ret = _clipped_log_ratio(p_end, p_start)
        out["price_yoy_fwd_log_ret"] = np.where(valid.to_numpy(dtype=bool), raw_log_ret, np.nan)
    else:
        out["price_yoy_fwd_log_ret"] = np.nan

    target_dt = pd.to_datetime(out["date"]) + np.timedelta64(horizon, "D")
    t_month = target_dt.dt.month
    t_day = target_dt.dt.day
    out["is_pre_new_year"] = ((t_month == 12) & (t_day >= 20) & (t_day <= 30)).astype(np.int8)
    out["is_post_new_year"] = ((t_month == 1) & (t_day >= 5) & (t_day <= 12)).astype(np.int8)
    return ["price_yoy_fwd_log_ret", "is_pre_new_year", "is_post_new_year"]


def add_short_momentum_features(
    out: pd.DataFrame,
    open_mask: pd.Series,
) -> list[str]:
    """Append strictly causal short-horizon log returns, EMA-2 gap, and open-day SMA 5/25 ratio."""
    grp_p = out.groupby(["category", "item"], sort=False)["ffill_mid_price"]
    price = out["ffill_mid_price"]
    lag_1d = out["price_lag_1d"] if "price_lag_1d" in out.columns else grp_p.shift(1)
    lag_3d = grp_p.shift(3)

    out["price_log_ret_1d"] = _clipped_log_ratio(price, lag_1d)
    out["price_log_ret_3d"] = _clipped_log_ratio(price, lag_3d)

    ema2 = grp_p.transform(lambda s: s.ewm(span=2, adjust=False, min_periods=1).mean())
    out["price_ema2_log_gap"] = _clipped_log_ratio(price, ema2)

    # Open-day trailing moving averages (5t / 25t) causally forward-filled across closed days
    mask_aligned = open_mask.reindex(out.index).fillna(False).astype(bool)
    open_price = price.where(mask_aligned, np.nan)
    sma5 = np.full(len(out), np.nan, dtype=np.float64)
    sma25 = np.full(len(out), np.nan, dtype=np.float64)
    for _, pos in out.groupby(["category", "item"], sort=False).groups.items():
        s = open_price.loc[pos]
        s_open = s.dropna()
        if s_open.empty:
            continue
        r5 = pd.Series(np.nan, index=s.index, dtype=np.float64)
        r25 = pd.Series(np.nan, index=s.index, dtype=np.float64)
        r5.loc[s_open.index] = s_open.rolling(5, min_periods=1).mean()
        r25.loc[s_open.index] = s_open.rolling(25, min_periods=1).mean()
        idx_arr = out.index.get_indexer(pos)
        sma5[idx_arr] = r5.ffill().to_numpy(dtype=np.float64)
        sma25[idx_arr] = r25.ffill().to_numpy(dtype=np.float64)

    out["open_sma5_25_log_ratio"] = _clipped_log_ratio(
        pd.Series(sma5, index=out.index),
        pd.Series(sma25, index=out.index),
    )
    return [
        "price_log_ret_1d",
        "price_log_ret_3d",
        "price_ema2_log_gap",
        "open_sma5_25_log_ratio",
    ]
