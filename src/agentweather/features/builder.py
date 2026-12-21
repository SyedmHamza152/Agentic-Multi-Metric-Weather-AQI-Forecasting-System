"""Feature builder: hourly frame -> model features, split into the weather and air-quality groups.

LEAKAGE RULE: every feature at time t uses data from t and EARLIER only.
  lags        = shift(k)                      (k >= 1)
  rolling     = trailing window ending at t   (never centred, never forward)
  change rate = value(t) - value(t-k)
Only regular hourly index rows are used, so shift(k) is exactly k hours.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from agentweather.config.settings import ForecastConfig
from agentweather.features.time_features import add_time_features, add_wind_components

WEATHER_BASE = ["temperature_c", "humidity_pct", "precipitation_mm", "rain_probability", "uv_index",
                "wind_speed_ms", "wind_dir_sin", "wind_dir_cos", "pressure_hpa", "cloud_pct"]
AIR_BASE = ["us_aqi", "pm25", "pm10", "no2", "o3", "so2", "co"]
TIME_COLS = ["hour", "day_of_week", "day_of_month", "month", "is_weekend",
             "hour_sin", "hour_cos", "month_sin", "month_cos"]


def _derived(df: pd.DataFrame, cols: Sequence[str], cfg: ForecastConfig) -> pd.DataFrame:
    new: Dict[str, pd.Series] = {}
    for col in cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        for k in cfg.lag_hours:
            new[f"{col}_lag_{k}h"] = s.shift(k)
        for w in cfg.rolling_hours:
            minp = max(1, math.ceil(cfg.rolling_min_fraction * w))
            new[f"{col}_roll_mean_{w}h"] = s.rolling(w, min_periods=minp).mean()
        for w in cfg.rolling_extrema_hours:
            minp = max(1, math.ceil(cfg.rolling_min_fraction * w))
            new[f"{col}_roll_min_{w}h"] = s.rolling(w, min_periods=minp).min()
            new[f"{col}_roll_max_{w}h"] = s.rolling(w, min_periods=minp).max()
        for k in cfg.rate_of_change_hours:
            new[f"{col}_roc_{k}h"] = s - s.shift(k)
    return pd.DataFrame(new, index=df.index)


def _present(df: pd.DataFrame, cols: Sequence[str]) -> List[str]:
    return [c for c in cols if c in df.columns]


def build_features(
    hourly: pd.DataFrame, cfg: ForecastConfig, city: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (weather_features, air_features), both indexed by timestamp_utc and carrying `city`."""
    if hourly.empty:
        return pd.DataFrame(), pd.DataFrame()
    df = hourly.copy()
    if "wind_deg" in df.columns:
        df = add_wind_components(df)
    df = add_time_features(df, cfg.display_timezone, cfg.weekend_days)

    w_base = _present(df, WEATHER_BASE)
    a_base = _present(df, AIR_BASE)
    weather = pd.concat([df[w_base], _derived(df, w_base, cfg)], axis=1)
    air = pd.concat([df[a_base], _derived(df, a_base, cfg)], axis=1)

    meta_w = df[_present(df, ["weather_source", "weather_n_imputed_fields", "weather_n_outlier_flags"])]
    weather = pd.concat([meta_w, df[_present(df, ["wind_deg"])], weather, df[TIME_COLS]], axis=1)
    air_extra = _present(df, [f"aqi_sub_{p}" for p in ("pm25", "pm10", "o3", "co", "no2", "so2")]
                         + ["us_aqi_dominant", "us_aqi_n_pollutants", "us_aqi_24h_avg", "us_aqi_method",
                            "air_source", "air_n_imputed_fields", "air_n_outlier_flags", "n_stations"])
    air = pd.concat([df[air_extra], air], axis=1)

    for frame in (weather, air):
        frame.insert(0, "timestamp_pkt", df["timestamp_pkt"])
        frame.insert(0, "city", city)
    return weather, air
