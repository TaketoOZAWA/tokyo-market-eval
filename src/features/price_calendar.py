"""Strictly causal price, volume, and calendar features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    den_safe = den.where(den.abs() > 1e-9, np.nan)
    return num / den_safe


def build_price_calendar_features(
    panel_df: pd.DataFrame,
    *,
    horizon: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal per-(category, item) price, volume, and calendar features."""
    df = panel_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["category", "item", "date"]).reset_index(drop=True)

    # Deterministic integer encodings independent of future numeric values;
    # encode items by (item, category) pair so homonyms like かき (柿 vs 牡蠣) never collide.
    categories = sorted(df["category"].astype(str).unique())
    cat_map = {c: i for i, c in enumerate(categories)}
    cat_strs = df["category"].astype(str).tolist()
    item_strs = df["item"].astype(str).tolist()
    item_pairs = list(zip(item_strs, cat_strs, strict=True))
    item_map = {pair: i for i, pair in enumerate(sorted(set(item_pairs)))}

    out = pd.DataFrame(
        {
            "category": df["category"].values,
            "item": df["item"].values,
            "date": df["date"].values,
            "category_code": pd.Series(cat_strs).map(cat_map).astype(np.int32).values,
            "item_code": pd.Series(item_pairs).map(item_map).astype(np.int32).values,
            "ffill_mid_price": pd.to_numeric(df["ffill_mid_price"], errors="coerce").values,
            "ffill_high_price": pd.to_numeric(df["ffill_high_price"], errors="coerce").values,
            "ffill_low_price": pd.to_numeric(df["ffill_low_price"], errors="coerce").values,
            "ffill_quantity_kg": pd.to_numeric(df["ffill_quantity_kg"], errors="coerce").values,
            "days_since_last_trade": pd.to_numeric(df["days_since_last_trade"], errors="coerce").values,
            "n_markets": pd.to_numeric(df.get("n_markets", 0), errors="coerce").fillna(0.0).values,
            "n_origins": pd.to_numeric(df.get("n_origins", 0), errors="coerce").fillna(0.0).values,
        }
    )

    out["price_spread_ratio"] = _safe_ratio(
        out["ffill_high_price"] - out["ffill_low_price"],
        out["ffill_mid_price"],
    )

    # Grouped causal lags & backward rolling windows
    grp_price = out.groupby(["category", "item"], sort=False)["ffill_mid_price"]
    grp_qty = out.groupby(["category", "item"], sort=False)["ffill_quantity_kg"]

    for lag in (1, 7, 14, 28, 364):
        out[f"price_lag_{lag}d"] = grp_price.shift(lag)

    out["price_ret_7d"] = _safe_ratio(out["ffill_mid_price"] - out["price_lag_7d"], out["price_lag_7d"])
    out["price_ret_14d"] = _safe_ratio(out["ffill_mid_price"] - out["price_lag_14d"], out["price_lag_14d"])
    out["price_ret_28d"] = _safe_ratio(out["ffill_mid_price"] - out["price_lag_28d"], out["price_lag_28d"])
    out["price_yoy_ratio"] = _safe_ratio(out["ffill_mid_price"], out["price_lag_364d"])

    for win in (7, 14, 28, 56):
        out[f"price_mean_{win}d"] = grp_price.transform(
            lambda s, w=win: s.rolling(w, min_periods=1).mean()
        )
    for win in (7, 28):
        out[f"price_std_{win}d"] = grp_price.transform(
            lambda s, w=win: s.rolling(w, min_periods=2).std()
        )

    out["price_zscore_28d"] = _safe_ratio(
        out["ffill_mid_price"] - out["price_mean_28d"],
        out["price_std_28d"],
    )
    out["price_ratio_to_28d_mean"] = _safe_ratio(out["ffill_mid_price"], out["price_mean_28d"])
    out["price_ratio_to_56d_mean"] = _safe_ratio(out["ffill_mid_price"], out["price_mean_56d"])

    # Volume features (causal)
    qty_pos = out["ffill_quantity_kg"].clip(lower=0.0)
    out["log_qty"] = np.log1p(qty_pos)
    out["qty_lag_7d"] = grp_qty.shift(7)
    out["qty_mean_7d"] = grp_qty.transform(lambda s: s.rolling(7, min_periods=1).mean())
    out["qty_mean_28d"] = grp_qty.transform(lambda s: s.rolling(28, min_periods=1).mean())
    out["qty_ratio_7d_28d"] = _safe_ratio(out["qty_mean_7d"], out["qty_mean_28d"])

    # Deterministic calendar features for origin date t and target date t + horizon
    origin_dt = pd.to_datetime(out["date"])
    target_dt = origin_dt + np.timedelta64(horizon, "D")
    t_doy = target_dt.dt.day_of_year.astype(np.float64)
    t_month = target_dt.dt.month
    t_day = target_dt.dt.day

    out["origin_dow"] = origin_dt.dt.day_of_week.astype(np.int32)
    out["target_dow"] = target_dt.dt.day_of_week.astype(np.int32)
    out["target_month"] = t_month.astype(np.int32)
    out["target_week"] = target_dt.dt.isocalendar().week.astype(np.int32)
    out["target_doy_sin"] = np.sin(2.0 * np.pi * t_doy / 365.25)
    out["target_doy_cos"] = np.cos(2.0 * np.pi * t_doy / 365.25)
    out["is_new_year_period"] = (((t_month == 12) & (t_day >= 25)) | ((t_month == 1) & (t_day <= 7))).astype(np.int8)
    out["is_golden_week"] = (((t_month == 4) & (t_day >= 29)) | ((t_month == 5) & (t_day <= 6))).astype(np.int8)
    out["is_obon_period"] = ((t_month == 8) & (t_day >= 10) & (t_day <= 17)).astype(np.int8)

    # Drop raw ffill_quantity_kg from model features only? Keep log_qty + means; keeping
    # ffill_quantity_kg is also fine and causal.
    feature_cols = [c for c in out.columns if c not in {"category", "item", "date"}]
    return out, feature_cols
