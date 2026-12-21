"""Unit tests for Walk-Forward time-series splitting and embargo enforcement."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from eval.split import generate_walk_forward_folds, slice_fold_data


def test_walk_forward_embargo_holds_for_all_folds() -> None:
    min_d = date(2023, 1, 1)
    max_d = date(2024, 6, 30)
    for horizon in (7, 14):
        folds = generate_walk_forward_folds(
            min_d,
            max_d,
            horizon=horizon,
            min_train_days=365,
            test_window_days=30,
            step_days=30,
        )
        assert len(folds) >= 5
        for f in folds:
            assert f.train_max_origin + timedelta(days=horizon) <= f.test_start
            assert f.test_start <= f.test_end

        # Verify slice_fold_data filters strictly
        dates = pd.date_range(min_d, max_d, freq="D")
        df = pd.DataFrame(
            {
                "category": "fresh",
                "item": "だいこん",
                "origin_date": dates,
                "target_date": dates + np.timedelta64(horizon, "D"),
                "target_price": 150.0,
            }
        )
        for f in folds:
            tr, te = slice_fold_data(df, f)
            assert not tr.empty and not te.empty
            assert tr["target_date"].max().date() <= f.test_start
            assert te["origin_date"].min().date() >= f.test_start
            assert te["origin_date"].max().date() <= f.test_end
