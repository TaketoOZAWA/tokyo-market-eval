"""Unit tests for evaluation metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eval.metrics import compute_all_metrics, mae, mean_pinball_loss, pinball_loss, rmse, wmape


def test_wmape_unweighted_and_weighted() -> None:
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 180.0])
    # |10| + |20| = 30; denom = 300 -> 0.10
    assert wmape(y_true, y_pred) == pytest.approx(0.10)

    weights = np.array([1.0, 9.0])
    # num = 1*10 + 9*20 = 190; denom = 1*100 + 9*200 = 1900 -> 0.10
    assert wmape(y_true, y_pred, sample_weight=weights) == pytest.approx(0.10)

    y_pred2 = np.array([150.0, 200.0])
    # num = 1*50 + 9*0 = 50; denom = 1900
    assert wmape(y_true, y_pred2, sample_weight=weights) == pytest.approx(50.0 / 1900.0)


def test_rmse_mae_and_pinball() -> None:
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([103.0, 196.0])
    assert mae(y_true, y_pred) == pytest.approx(3.5)
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt((9.0 + 16.0) / 2.0))

    # At q=0.5, pinball loss = 0.5 * MAE
    assert pinball_loss(y_true, y_pred, 0.5) == pytest.approx(1.75)

    # Asymmetric check at q=0.9: underprediction penalized 9x more than overprediction
    assert pinball_loss([110.0], [100.0], 0.9) == pytest.approx(9.0)
    assert pinball_loss([90.0], [100.0], 0.9) == pytest.approx(1.0)

    q_preds = {0.1: y_pred - 10.0, 0.5: y_pred, 0.9: y_pred + 10.0}
    mpl = mean_pinball_loss(y_true, q_preds)
    assert math.isfinite(mpl)
    assert mpl > 0.0

    m = compute_all_metrics(y_true, y_pred, weights=[10.0, 20.0], quantile_preds=q_preds)
    assert m["n_samples"] == 2.0
    assert m["pinball_loss"] == pytest.approx(mpl)


def test_edge_cases_return_nan() -> None:
    assert math.isnan(wmape([0.0, 0.0], [1.0, 2.0]))
    assert math.isnan(wmape([np.nan], [1.0]))
    assert math.isnan(rmse([np.nan], [1.0]))
    assert math.isnan(mae([np.nan], [1.0]))
    assert math.isnan(pinball_loss([np.nan], [1.0], 0.5))
