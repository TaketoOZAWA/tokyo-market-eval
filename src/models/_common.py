"""Shared pure helpers for log-return category-split ensemble models."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_turnover_weights(
    X: pd.DataFrame,
    sample_weight: np.ndarray | None,
    *,
    clip_min: float = 0.05,
    clip_max: float = 10.0,
) -> np.ndarray:
    """Compute turnover-aligned sample weights (quantity * price) clipped for stability."""
    n = len(X)
    base = X["ffill_mid_price"].to_numpy(dtype=np.float64)
    base_safe = np.where(np.isfinite(base) & (base > 0), base, 1.0)
    if sample_weight is None:
        qty = np.ones(n, dtype=np.float64)
    else:
        qty = np.asarray(sample_weight, dtype=np.float64)
        qty = np.where(np.isfinite(qty) & (qty > 0), qty, 1.0)
    turn = qty * base_safe
    mean_turn = float(np.mean(turn))
    if mean_turn <= 0.0 or not np.isfinite(mean_turn):
        return np.ones(n, dtype=np.float64)
    return np.clip(turn / mean_turn, clip_min, clip_max)


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    """Scale weights to unit mean when positive and finite."""
    mean_w = float(np.mean(weights))
    if mean_w > 0.0 and np.isfinite(mean_w):
        return weights / mean_w
    return weights


def to_log_return(X: pd.DataFrame, y: np.ndarray, *, log_clip: float = 2.0) -> np.ndarray:
    """Transform target prices to clipped log-returns relative to ffill_mid_price."""
    yt = np.asarray(y, dtype=np.float64)
    base = X["ffill_mid_price"].to_numpy(dtype=np.float64)
    base_safe = np.where(np.isfinite(base) & (base > 0), base, 1.0)
    ratio = np.clip(yt / base_safe, np.exp(-log_clip), np.exp(log_clip))
    return np.log(ratio)


def to_price(base: np.ndarray, log_ret: np.ndarray, *, log_clip: float = 2.0) -> np.ndarray:
    """Invert clipped log-return predictions back to yen/kg prices."""
    return np.clip(base * np.exp(np.clip(log_ret, -log_clip, log_clip)), 1.0, None)


def valid_numeric_columns(X_sub: pd.DataFrame, num_cols: list[str]) -> list[str]:
    """Return numeric columns that contain at least one finite value in X_sub."""
    return [c for c in num_cols if np.isfinite(X_sub[c].to_numpy(dtype=np.float64)).any()]


def enforce_non_crossing_quantiles(preds: dict[float, np.ndarray]) -> dict[float, np.ndarray]:
    """Sort quantile predictions per row so lower quantiles never exceed higher ones."""
    sorted_qs = sorted(preds.keys())
    if len(sorted_qs) > 1:
        stacked = np.vstack([preds[q] for q in sorted_qs])
        stacked = np.sort(stacked, axis=0)
        for idx, q in enumerate(sorted_qs):
            preds[q] = stacked[idx]
    return preds
