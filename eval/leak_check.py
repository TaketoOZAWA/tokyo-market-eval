"""Automated look-ahead bias and evaluation integrity checks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from eval.split import WalkForwardFold, slice_fold_data

FORBIDDEN_FEATURE_COLUMNS = frozenset(
    {
        "target_price",
        "target_date",
        "target_quantity_kg",
        "y_true",
        "y",
        "label",
        "future_mid_price",
        "future_high_price",
        "future_low_price",
        "future_quantity_kg",
        "observed_mid_price",
        "observed_high_price",
        "observed_low_price",
        "observed_quantity_kg",
        "is_market_open",
    }
)

FeatureBuilder = Callable[
    [pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, dict[str, Any], int],
    tuple[pd.DataFrame, list[str]],
]


@dataclass
class LeakCheckResult:
    """Result summary for all automated leak checks."""

    passed: bool
    checks: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _perturb_after_cutoff(
    df: pd.DataFrame,
    cutoff_date: date,
    cols_to_perturb: Sequence[str],
    date_col: str = "date",
) -> pd.DataFrame:
    out = df.copy()
    mask = pd.to_datetime(out[date_col]).dt.date > cutoff_date
    if not mask.any():
        return out
    for col in cols_to_perturb:
        if col not in out.columns:
            continue
        series = out[col]
        if pd.api.types.is_bool_dtype(series):
            out.loc[mask, col] = ~series.loc[mask]
        elif pd.api.types.is_integer_dtype(series):
            vals = series.loc[mask].astype(np.int64)
            perturbed = (vals * 7 + 9999).astype(series.dtype)
            out.loc[mask, col] = perturbed
        elif pd.api.types.is_numeric_dtype(series):
            vals = series.loc[mask].astype(float)
            out.loc[mask, col] = np.where(np.isfinite(vals), vals * 7.3 + 9999.0, 12345.0)
    return out


def check_feature_causality_perturbation(
    panel_df: pd.DataFrame,
    weather_df: pd.DataFrame | None,
    origins_df: pd.DataFrame | None,
    feature_fn: FeatureBuilder,
    feature_config: dict[str, Any],
    horizon: int,
    cutoff_date: date | pd.Timestamp | str,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-6,
) -> tuple[bool, dict[str, Any]]:
    """Verify no feature on date <= cutoff_date changes when future rows are perturbed."""
    cutoff = pd.to_datetime(cutoff_date).date()

    panel_mut = _perturb_after_cutoff(
        panel_df,
        cutoff,
        [
            "observed_mid_price",
            "observed_high_price",
            "observed_low_price",
            "observed_quantity_kg",
            "ffill_mid_price",
            "ffill_high_price",
            "ffill_low_price",
            "ffill_quantity_kg",
            "days_since_last_trade",
            "n_markets",
            "n_origins",
            "is_market_open",
        ],
    )

    weather_mut = None
    if weather_df is not None and not weather_df.empty:
        weather_mut = _perturb_after_cutoff(
            weather_df,
            cutoff,
            ["temp_max", "temp_min", "temp_mean", "precip_sum", "sunshine_sec", "wind_max"],
        )

    origins_mut = None
    if origins_df is not None and not origins_df.empty:
        origins_mut = _perturb_after_cutoff(origins_df, cutoff, ["n_rows"])

    base_feats, base_cols = feature_fn(panel_df, weather_df, origins_df, feature_config, horizon)
    mut_feats, mut_cols = feature_fn(panel_mut, weather_mut, origins_mut, feature_config, horizon)

    key_cols = ["category", "item", "date"]
    base_sub = base_feats.loc[pd.to_datetime(base_feats["date"]).dt.date <= cutoff].copy()
    mut_sub = mut_feats.loc[pd.to_datetime(mut_feats["date"]).dt.date <= cutoff].copy()

    base_sub["date"] = pd.to_datetime(base_sub["date"]).dt.date
    mut_sub["date"] = pd.to_datetime(mut_sub["date"]).dt.date
    base_sub = base_sub.sort_values(key_cols).reset_index(drop=True)
    mut_sub = mut_sub.sort_values(key_cols).reset_index(drop=True)

    failing_cols: list[str] = []
    if base_cols != mut_cols:
        failing_cols.append("<feature_col_list_changed>")
    if len(base_sub) != len(mut_sub):
        return False, {
            "name": "feature_causality_perturbation",
            "passed": False,
            "cutoff_date": cutoff.isoformat(),
            "error": f"Row count mismatch: {len(base_sub)} vs {len(mut_sub)}",
            "failing_columns": ["<row_count>"],
        }

    for col in base_cols:
        if col not in mut_sub.columns:
            failing_cols.append(col)
            continue
        s_base = base_sub[col]
        s_mut = mut_sub[col]
        if pd.api.types.is_numeric_dtype(s_base) and pd.api.types.is_numeric_dtype(s_mut):
            a = s_base.to_numpy(dtype=np.float64, na_value=np.nan)
            b = s_mut.to_numpy(dtype=np.float64, na_value=np.nan)
            if not np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True):
                failing_cols.append(col)
        else:
            eq = (s_base.astype(object).where(s_base.notna(), "__NA__")) == (
                s_mut.astype(object).where(s_mut.notna(), "__NA__")
            )
            if not bool(eq.all()):
                failing_cols.append(col)

    passed = len(failing_cols) == 0
    return passed, {
        "name": "feature_causality_perturbation",
        "passed": passed,
        "cutoff_date": cutoff.isoformat(),
        "n_rows_checked": int(len(base_sub)),
        "n_features_checked": int(len(base_cols)),
        "failing_columns": failing_cols,
    }


def check_fold_embargo(
    folds: Sequence[WalkForwardFold],
    supervised_df: pd.DataFrame,
) -> tuple[bool, dict[str, Any]]:
    """Verify strict horizon embargo and zero key overlap on every Walk-Forward fold."""
    violations: list[str] = []
    for fold in folds:
        if fold.train_max_origin + timedelta(days=fold.horizon) > fold.test_start:
            violations.append(
                f"fold={fold.fold_id}: fold metadata violates embargo "
                f"({fold.train_max_origin} + {fold.horizon}d > {fold.test_start})"
            )
        train_df, test_df = slice_fold_data(supervised_df, fold)
        if train_df.empty or test_df.empty:
            continue
        train_max_origin = pd.to_datetime(train_df["origin_date"]).dt.date.max()
        train_max_target = pd.to_datetime(train_df["target_date"]).dt.date.max()
        test_min_origin = pd.to_datetime(test_df["origin_date"]).dt.date.min()

        if train_max_origin + timedelta(days=fold.horizon) > test_min_origin:
            violations.append(
                f"fold={fold.fold_id}: train_max_origin({train_max_origin}) + {fold.horizon}d > test_min_origin({test_min_origin})"
            )
        if train_max_target > test_min_origin:
            violations.append(
                f"fold={fold.fold_id}: train_max_target({train_max_target}) > test_min_origin({test_min_origin})"
            )

        train_keys = set(
            zip(train_df["category"], train_df["item"], pd.to_datetime(train_df["origin_date"]).dt.date, strict=False)
        )
        test_keys = set(
            zip(test_df["category"], test_df["item"], pd.to_datetime(test_df["origin_date"]).dt.date, strict=False)
        )
        overlap = len(train_keys & test_keys)
        if overlap > 0:
            violations.append(f"fold={fold.fold_id}: {overlap} overlapping (category, item, origin_date) keys")

    passed = len(violations) == 0
    return passed, {
        "name": "fold_embargo",
        "passed": passed,
        "n_folds_checked": len(folds),
        "violations": violations,
    }


def check_forbidden_columns(feature_cols: Sequence[str]) -> tuple[bool, dict[str, Any]]:
    """Verify no target or raw future-observation columns are passed as model features."""
    bad = sorted(c for c in feature_cols if c in FORBIDDEN_FEATURE_COLUMNS or c.startswith("future_"))
    passed = len(bad) == 0
    return passed, {
        "name": "forbidden_columns",
        "passed": passed,
        "forbidden_found": bad,
    }


def check_target_integrity(
    supervised_df: pd.DataFrame,
    horizon: int,
) -> tuple[bool, dict[str, Any]]:
    """Verify target_date == origin_date + horizon and all targets are strictly positive."""
    if supervised_df.empty:
        return False, {
            "name": "target_integrity",
            "passed": False,
            "error": "supervised_df is empty",
        }
    origin_dt = pd.to_datetime(supervised_df["origin_date"])
    target_dt = pd.to_datetime(supervised_df["target_date"])
    delta_days = (target_dt - origin_dt).dt.days
    bad_delta = int((delta_days != horizon).sum())

    y = supervised_df["target_price"].to_numpy(dtype=np.float64)
    bad_y = int((~np.isfinite(y) | (y <= 0)).sum())

    passed = bad_delta == 0 and bad_y == 0
    return passed, {
        "name": "target_integrity",
        "passed": passed,
        "bad_horizon_rows": bad_delta,
        "bad_target_price_rows": bad_y,
        "n_rows": int(len(supervised_df)),
    }


def run_all_leak_checks(
    panel_df: pd.DataFrame,
    weather_df: pd.DataFrame | None,
    origins_df: pd.DataFrame | None,
    feature_fn: FeatureBuilder,
    feature_config: dict[str, Any],
    feature_cols: Sequence[str],
    supervised_df: pd.DataFrame,
    folds: Sequence[WalkForwardFold],
    horizon: int,
    cutoff_date: date | pd.Timestamp | str,
) -> LeakCheckResult:
    """Execute all automated look-ahead bias and evaluation integrity checks."""
    checks: list[dict[str, Any]] = []
    errors: list[str] = []

    for ok, info in (
        check_forbidden_columns(feature_cols),
        check_target_integrity(supervised_df, horizon),
        check_fold_embargo(folds, supervised_df),
        check_feature_causality_perturbation(
            panel_df,
            weather_df,
            origins_df,
            feature_fn,
            feature_config,
            horizon,
            cutoff_date,
        ),
    ):
        checks.append(info)
        if not ok:
            errors.append(f"{info['name']}: {info}")

    return LeakCheckResult(passed=len(errors) == 0, checks=checks, errors=errors)
