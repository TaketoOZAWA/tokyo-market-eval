"""Leak-free AutoGluon-Tabular benchmark adapter (optional automl dependency)."""

from __future__ import annotations

import tempfile
import weakref
from typing import Any

import numpy as np
import pandas as pd

from src.models._common import (
    compute_dynamic_shrinkage,
    compute_turnover_weights,
    fit_item_volatility_scales,
    lookup_item_scales,
    normalize_weights,
    to_log_return,
    to_price,
)
from src.models.base import BaseModel

_TARGET_COL = "__ag_target__"
_WEIGHT_COL = "__ag_weight__"


class AutoGluonPriceModel(BaseModel):
    """AutoGluon-Tabular wrapper using chronological embargoed tuning data.

    Forces `num_bag_folds=0` to prevent random k-fold leakage across time-series
    observations, and optionally refits the winning ensemble on 100% of the fold
    training window via `refit_full(model='best')`.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = dict(config or {})
        self.presets = str(cfg.get("presets", "medium_quality"))
        self.time_limit = int(cfg.get("time_limit", 15))
        self.refit_full = bool(cfg.get("refit_full", True))
        self.excluded_model_types = list(
            cfg.get("excluded_model_types", ["KNN", "NN_TORCH", "FASTAI"])
        )
        self.categorical_cols = list(cfg.get("categorical_cols", ["category_code", "item_code"]))
        self.val_fraction = float(cfg.get("val_fraction", 0.15))
        self.embargo_fraction = float(cfg.get("embargo_fraction", 0.05))
        self.log_clip = float(cfg.get("log_clip", 2.0))
        self.weight_clip_min = float(cfg.get("weight_clip_min", 0.05))
        self.weight_clip_max = float(cfg.get("weight_clip_max", 10.0))
        self.volatility_scaling = bool(cfg.get("volatility_scaling", True))
        self.volatility_scale_mode = str(cfg.get("volatility_scale_mode", "mad"))
        self.volatility_floor = float(cfg.get("volatility_floor", 0.005))
        self.z_clip = float(cfg.get("z_clip", 6.0))
        self.dynamic_shrinkage = bool(cfg.get("dynamic_shrinkage", True))
        self.shrinkage = float(cfg.get("shrinkage", 0.85))
        self.shrinkage_noise_scale = float(cfg.get("shrinkage_noise_scale", 0.02))

        self._feature_cols: list[str] = []
        self._item_scale_map: dict[int, float] = {}
        self._default_scale: float = 1.0
        self._predictor: Any = None
        self._model_name: str | None = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._finalizer: weakref.finalize | None = None

    def _chronological_split(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, int]:
        """Split ordered training frame into (train_df, val_df, embargo_count)."""
        n = len(df)
        val_n = max(1, min(n // 3, int(round(n * self.val_fraction))))
        embargo_n = min(max(0, n - val_n - 1), int(round(n * self.embargo_fraction)))
        train_end = n - val_n - embargo_n
        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[n - val_n :].copy()
        return train_df, val_df, embargo_n

    def _cast_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in self.categorical_cols:
            if c in out.columns:
                out[c] = out[c].astype("category")
        return out

    def _cleanup_tmpdir(self) -> None:
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()
        self._finalizer = None
        self._tmpdir = None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> AutoGluonPriceModel:
        try:
            from autogluon.tabular import TabularPredictor
        except ImportError as exc:
            raise ImportError(
                "AutoGluonPriceModel requires optional dependencies. "
                "Install them via `uv sync --extra automl`."
            ) from exc

        self._cleanup_tmpdir()
        self._feature_cols = list(X.columns)

        y_log = to_log_return(X, y, log_clip=self.log_clip)
        turn_w = compute_turnover_weights(
            X, sample_weight, clip_min=self.weight_clip_min, clip_max=self.weight_clip_max
        )
        if self.volatility_scaling or self.dynamic_shrinkage:
            self._item_scale_map, self._default_scale = fit_item_volatility_scales(
                X, y_log, mode=self.volatility_scale_mode, floor=self.volatility_floor
            )

        if self.volatility_scaling:
            sig_tr = lookup_item_scales(X, self._item_scale_map, self._default_scale)
            target_tr = np.clip(y_log / sig_tr, -self.z_clip, self.z_clip)
            eff_w = normalize_weights(turn_w * sig_tr)
        else:
            target_tr = y_log
            eff_w = normalize_weights(turn_w)

        df_all = self._cast_categoricals(X[self._feature_cols])
        df_all[_TARGET_COL] = target_tr
        df_all[_WEIGHT_COL] = eff_w

        train_df, val_df, _ = self._chronological_split(df_all)

        tmpdir = tempfile.TemporaryDirectory(prefix="tme_autogluon_")
        self._tmpdir = tmpdir
        self._finalizer = weakref.finalize(self, tmpdir.cleanup)

        predictor = TabularPredictor(
            label=_TARGET_COL,
            sample_weight=_WEIGHT_COL,
            weight_evaluation=True,
            problem_type="regression",
            eval_metric="mean_absolute_error",
            path=tmpdir.name,
            verbosity=0,
        )
        predictor.fit(
            train_data=train_df,
            tuning_data=val_df,
            use_bag_holdout=False,
            num_bag_folds=0,
            time_limit=self.time_limit,
            presets=self.presets,
            excluded_model_types=self.excluded_model_types,
        )

        best_model = predictor.model_best
        if self.refit_full:
            refit_map = predictor.refit_full(model="best")
            best_model = refit_map.get(best_model, predictor.model_best)

        self._predictor = predictor
        self._model_name = best_model
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._predictor is None:
            raise RuntimeError("AutoGluonPriceModel must be fitted before calling predict().")
        X_pred = self._cast_categoricals(X[self._feature_cols])
        base = X["ffill_mid_price"].to_numpy(dtype=np.float64)
        z_hat = self._predictor.predict(X_pred, model=self._model_name).to_numpy(dtype=np.float64)
        sig = (
            lookup_item_scales(X, self._item_scale_map, self._default_scale)
            if self.volatility_scaling
            else np.ones(len(X), dtype=np.float64)
        )
        if self.dynamic_shrinkage:
            scales = lookup_item_scales(X, self._item_scale_map, self._default_scale)
            lam = compute_dynamic_shrinkage(
                scales, max_shrinkage=self.shrinkage, noise_scale=self.shrinkage_noise_scale
            )
        else:
            lam = np.full(len(X), self.shrinkage, dtype=np.float64)
        return to_price(base, lam * sig * z_hat, log_clip=self.log_clip)
