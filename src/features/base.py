"""Unified feature builder orchestrating price, calendar, and weather features."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.features.price_calendar import build_price_calendar_features
from src.features.weather import build_weather_features


def build_features(
    panel_df: pd.DataFrame,
    weather_df: pd.DataFrame | None,
    origins_df: pd.DataFrame | None,
    feature_config: dict[str, Any],
    horizon: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal Point-in-Time feature matrix.

    Returns (feature_df, feature_cols) where feature_df preserves identifier
    columns ['category', 'item', 'date'] plus all numeric feature columns.
    """
    feat_df, feat_cols = build_price_calendar_features(
        panel_df,
        horizon=horizon,
        use_yoy_seasonal_features=bool(feature_config.get("use_yoy_seasonal_features", False)),
        use_short_momentum_features=bool(feature_config.get("use_short_momentum_features", False)),
        clip_price_ratios=bool(feature_config.get("clip_price_ratios", False)),
        yoy_dormancy_days=int(feature_config.get("yoy_dormancy_days", 21)),
    )

    use_weather = bool(feature_config.get("use_weather", False))
    if use_weather and weather_df is not None and not weather_df.empty:
        weather_window = int(feature_config.get("weather_origin_window_days", 28))
        w_df, w_cols = build_weather_features(
            panel_df=panel_df,
            weather_df=weather_df,
            origins_df=origins_df,
            origin_window_days=weather_window,
        )
        if w_cols:
            feat_df = feat_df.merge(w_df, on=["category", "item", "date"], how="left")
            feat_cols.extend(w_cols)

    return feat_df, feat_cols
