"""Strictly causal origin-weighted weather features from Open-Meteo daily records."""

from __future__ import annotations

import numpy as np
import pandas as pd

WEATHER_FEATURE_COLS = (
    "w_temp_mean_7d",
    "w_temp_mean_14d",
    "w_temp_mean_28d",
    "w_temp_diff_7d_28d",
    "w_precip_sum_7d",
    "w_precip_sum_14d",
    "w_precip_sum_28d",
    "w_sunshine_sum_14d",
    "w_sunshine_sum_28d",
    "w_heat_days_14d",
    "w_cold_days_14d",
    "w_heavy_rain_days_14d",
    "w_wind_max_7d",
)


def _compute_origin_weather_features(weather_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal rolling weather features per origin."""
    w = weather_df.copy()
    w["date"] = pd.to_datetime(w["date"])
    w = w.sort_values(["origin", "date"]).drop_duplicates(subset=["origin", "date"], keep="last")

    # Fill daily gaps per origin using complete calendar range up to max date (causal ffill only)
    frames: list[pd.DataFrame] = []
    for origin, g in w.groupby("origin", sort=False):
        g = g.sort_values("date").set_index("date")
        full_idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full_idx)
        g.index.name = "date"
        g["origin"] = origin
        for col in ("temp_max", "temp_min", "temp_mean", "precip_sum", "sunshine_sec", "wind_max"):
            if col in g.columns:
                g[col] = pd.to_numeric(g[col], errors="coerce").ffill()
            else:
                g[col] = np.nan

        t_mean = g["temp_mean"]
        t_max = g["temp_max"]
        t_min = g["temp_min"]
        precip = g["precip_sum"].fillna(0.0)
        sun_hr = g["sunshine_sec"].fillna(0.0) / 3600.0
        wind = g["wind_max"]

        out = pd.DataFrame(index=full_idx)
        out.index.name = "date"
        out["origin"] = origin
        out["w_temp_mean_7d"] = t_mean.rolling(7, min_periods=1).mean()
        out["w_temp_mean_14d"] = t_mean.rolling(14, min_periods=1).mean()
        out["w_temp_mean_28d"] = t_mean.rolling(28, min_periods=1).mean()
        out["w_temp_diff_7d_28d"] = out["w_temp_mean_7d"] - out["w_temp_mean_28d"]
        out["w_precip_sum_7d"] = precip.rolling(7, min_periods=1).sum()
        out["w_precip_sum_14d"] = precip.rolling(14, min_periods=1).sum()
        out["w_precip_sum_28d"] = precip.rolling(28, min_periods=1).sum()
        out["w_sunshine_sum_14d"] = sun_hr.rolling(14, min_periods=1).sum()
        out["w_sunshine_sum_28d"] = sun_hr.rolling(28, min_periods=1).sum()
        out["w_heat_days_14d"] = (t_max >= 30.0).astype(np.float64).rolling(14, min_periods=1).sum()
        out["w_cold_days_14d"] = (t_min <= 2.0).astype(np.float64).rolling(14, min_periods=1).sum()
        out["w_heavy_rain_days_14d"] = (precip >= 30.0).astype(np.float64).rolling(14, min_periods=1).sum()
        out["w_wind_max_7d"] = wind.rolling(7, min_periods=1).max()
        frames.append(out.reset_index())

    return pd.concat(frames, ignore_index=True)


def build_weather_features(
    panel_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    origins_df: pd.DataFrame | None,
    *,
    origin_window_days: int = 28,
) -> tuple[pd.DataFrame, list[str]]:
    """Compute strictly causal origin-weighted weather features for every panel row.

    Weights on date t are proportional to each origin's trading record counts over
    [t - origin_window_days + 1, t]. Rows without recent origin observations fall
    back to 東京 (Tokyo) weather on date t.
    """
    ow = _compute_origin_weather_features(weather_df)
    available_origins = sorted(ow["origin"].unique())
    if not available_origins:
        return pd.DataFrame(columns=["category", "item", "date"]), []

    panel_keys = panel_df[["category", "item", "date"]].copy()
    panel_keys["date"] = pd.to_datetime(panel_keys["date"])
    panel_dates = pd.DatetimeIndex(sorted(panel_keys["date"].unique()))

    # Pivot each weather feature to (date x origin) aligned to panel_dates (causal ffill only)
    w_matrices: dict[str, np.ndarray] = {}
    for col in WEATHER_FEATURE_COLS:
        piv = ow.pivot(index="date", columns="origin", values=col)
        piv = piv.reindex(columns=available_origins)
        piv = piv.reindex(piv.index.union(panel_dates)).sort_index().ffill()
        w_matrices[col] = piv.reindex(panel_dates).to_numpy(dtype=np.float64)

    fallback_origin = "東京" if "東京" in available_origins else available_origins[0]
    fb_idx = available_origins.index(fallback_origin)

    # Filter origins_df to available weather origins
    has_origins = origins_df is not None and not origins_df.empty
    if has_origins:
        org = origins_df.copy()
        org["date"] = pd.to_datetime(org["date"])
        org = org.loc[org["origin"].isin(available_origins)]
        has_origins = not org.empty

    result_frames: list[pd.DataFrame] = []
    n_dates = len(panel_dates)
    n_origins = len(available_origins)
    origin_to_idx = {o: i for i, o in enumerate(available_origins)}

    for (cat, item), g_keys in panel_keys.groupby(["category", "item"], sort=False):
        item_dates = pd.DatetimeIndex(g_keys["date"].sort_values().unique())
        date_pos = panel_dates.get_indexer(item_dates)

        if has_origins:
            g_org = org.loc[(org["category"] == cat) & (org["item"] == item)]
        else:
            g_org = pd.DataFrame()

        if g_org.empty:
            weights = np.zeros((n_dates, n_origins), dtype=np.float64)
            weights[:, fb_idx] = 1.0
        else:
            counts = np.zeros((n_dates, n_origins), dtype=np.float64)
            row_pos = panel_dates.get_indexer(g_org["date"].to_numpy())
            valid = row_pos >= 0
            if valid.any():
                col_pos = g_org.loc[valid, "origin"].map(origin_to_idx).to_numpy(dtype=np.intp)
                vals = pd.to_numeric(g_org.loc[valid, "n_rows"], errors="coerce").fillna(0.0).to_numpy()
                np.add.at(counts, (row_pos[valid], col_pos), vals)

            # Strictly causal trailing rolling sum over origin_window_days
            roll_counts = (
                pd.DataFrame(counts)
                .rolling(origin_window_days, min_periods=1)
                .sum()
                .to_numpy(dtype=np.float64)
            )
            row_sums = roll_counts.sum(axis=1, keepdims=True)
            weights = np.divide(
                roll_counts,
                row_sums,
                out=np.zeros_like(roll_counts),
                where=row_sums > 0,
            )
            zero_mask = row_sums.reshape(-1) <= 0
            weights[zero_mask, fb_idx] = 1.0

        data: dict[str, object] = {
            "category": cat,
            "item": item,
            "date": item_dates.values,
        }
        for col in WEATHER_FEATURE_COLS:
            mat = w_matrices[col]
            # Handle NaN weather entries gracefully by renormalizing available weight
            finite_mask = np.isfinite(mat)
            eff_w = np.where(finite_mask, weights, 0.0)
            eff_w_sum = eff_w.sum(axis=1)
            safe_mat = np.where(finite_mask, mat, 0.0)
            num = (eff_w * safe_mat).sum(axis=1)
            val = np.divide(num, eff_w_sum, out=np.full(n_dates, np.nan), where=eff_w_sum > 0)
            data[col] = val[date_pos]

        result_frames.append(pd.DataFrame(data))

    out_df = pd.concat(result_frames, ignore_index=True)
    return out_df, list(WEATHER_FEATURE_COLS)
