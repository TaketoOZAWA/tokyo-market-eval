"""Evaluation metrics for wholesale market price forecasting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def _to_1d_float(arr: np.ndarray | Sequence[float]) -> np.ndarray:
    return np.asarray(arr, dtype=np.float64).reshape(-1)


def wmape(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
    sample_weight: np.ndarray | Sequence[float] | None = None,
) -> float:
    """Weighted Mean Absolute Percentage Error (fraction, e.g. 0.12 = 12%).

    When sample_weight is target-day quantity_kg, this computes:
        sum(q_i * |y_i - yhat_i|) / sum(q_i * |y_i|)
    which equals total transaction-value-weighted error across items and days.
    """
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if sample_weight is not None:
        w = _to_1d_float(sample_weight)
        mask &= np.isfinite(w) & (w > 0)
        w = w[mask]
    else:
        w = np.ones(int(mask.sum()), dtype=np.float64)

    yt = yt[mask]
    yp = yp[mask]
    denom = float(np.sum(w * np.abs(yt)))
    if denom <= 0.0 or yt.size == 0:
        return float("nan")
    return float(np.sum(w * np.abs(yt - yp)) / denom)


def rmse(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
) -> float:
    """Root Mean Squared Error (yen/kg)."""
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")
    return float(np.sqrt(np.mean((yt[mask] - yp[mask]) ** 2)))


def mae(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
) -> float:
    """Mean Absolute Error (yen/kg)."""
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(yt[mask] - yp[mask])))


def pinball_loss(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
    quantile: float,
) -> float:
    """Pinball (quantile) loss for a single quantile q in (0, 1)."""
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")
    diff = yt[mask] - yp[mask]
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def mean_pinball_loss(
    y_true: np.ndarray | Sequence[float],
    quantile_preds: Mapping[float, np.ndarray | Sequence[float]],
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
) -> float:
    """Average pinball loss across the requested quantiles."""
    losses: list[float] = []
    for q in quantiles:
        if q in quantile_preds:
            val = pinball_loss(y_true, quantile_preds[q], q)
            if np.isfinite(val):
                losses.append(val)
    if not losses:
        return float("nan")
    return float(np.mean(losses))


def compute_all_metrics(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
    weights: np.ndarray | Sequence[float] | None = None,
    quantile_preds: Mapping[float, np.ndarray | Sequence[float]] | None = None,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
) -> dict[str, float]:
    """Compute primary and secondary evaluation metrics."""
    yt = _to_1d_float(y_true)
    yp = _to_1d_float(y_pred)
    valid_n = int(np.sum(np.isfinite(yt) & np.isfinite(yp)))

    if quantile_preds:
        pb = mean_pinball_loss(yt, quantile_preds, quantiles=quantiles)
    else:
        pb = pinball_loss(yt, yp, 0.5)

    return {
        "wmape": wmape(yt, yp, sample_weight=weights),
        "wmape_unweighted": wmape(yt, yp, sample_weight=None),
        "rmse": rmse(yt, yp),
        "mae": mae(yt, yp),
        "pinball_loss": pb,
        "n_samples": float(valid_n),
    }
