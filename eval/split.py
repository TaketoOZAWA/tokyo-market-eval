"""Strict Walk-Forward time-series splitting with horizon embargo."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    """One expanding-window Walk-Forward evaluation fold.

    Embargo invariant:
        train_max_origin + timedelta(days=horizon) <= test_start
    Every training label's target date is guaranteed to be known on or before
    the first forecast origin date in the test window.
    """

    fold_id: int
    train_start: date
    train_max_origin: date
    test_start: date
    test_end: date
    horizon: int


def _to_date(val: date | pd.Timestamp | str) -> date:
    if isinstance(val, pd.Timestamp):
        return val.date()
    if isinstance(val, str):
        return date.fromisoformat(val)
    return val


def generate_walk_forward_folds(
    min_date: date | pd.Timestamp | str,
    max_date: date | pd.Timestamp | str,
    horizon: int,
    *,
    min_train_days: int = 365,
    test_window_days: int = 30,
    step_days: int = 30,
    eval_start: date | pd.Timestamp | str | None = None,
    eval_end: date | pd.Timestamp | str | None = None,
) -> list[WalkForwardFold]:
    """Generate expanding-window Walk-Forward folds with strict horizon embargo."""
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if min_train_days <= horizon:
        raise ValueError("min_train_days must be greater than horizon")
    if test_window_days <= 0 or step_days <= 0:
        raise ValueError("test_window_days and step_days must be positive")

    d_min = _to_date(min_date)
    d_max = _to_date(max_date)
    first_test_start = d_min + timedelta(days=min_train_days)
    if eval_start is not None:
        first_test_start = max(first_test_start, _to_date(eval_start))
    last_allowed = d_max if eval_end is None else min(d_max, _to_date(eval_end))

    folds: list[WalkForwardFold] = []
    cur_start = first_test_start
    fold_id = 0
    while cur_start <= last_allowed:
        cur_end = min(cur_start + timedelta(days=test_window_days - 1), last_allowed)
        train_max_origin = cur_start - timedelta(days=horizon)
        if train_max_origin >= d_min:
            folds.append(
                WalkForwardFold(
                    fold_id=fold_id,
                    train_start=d_min,
                    train_max_origin=train_max_origin,
                    test_start=cur_start,
                    test_end=cur_end,
                    horizon=horizon,
                )
            )
            fold_id += 1
        cur_start = cur_start + timedelta(days=step_days)

    return folds


def slice_fold_data(
    df: pd.DataFrame,
    fold: WalkForwardFold,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice a supervised dataset into (train_df, test_df) honoring fold embargo."""
    origin_dates = pd.to_datetime(df["origin_date"]).dt.date
    target_dates = pd.to_datetime(df["target_date"]).dt.date

    train_mask = (
        (origin_dates >= fold.train_start)
        & (origin_dates <= fold.train_max_origin)
        & (target_dates <= fold.test_start)
    )
    test_mask = (origin_dates >= fold.test_start) & (origin_dates <= fold.test_end)
    return df.loc[train_mask].copy(), df.loc[test_mask].copy()
