"""Synthetic training tables for Phase 3 tests (tests only; never written to data/)."""
import numpy as np
import pandas as pd

from agentweather.config.settings import ForecastConfig, load_settings
from agentweather.features.builder import build_features
from agentweather.features.targets import build_targets
from agentweather.models.data import load_training_table
from agentweather.store import CSVStore

H = 24


def synthetic_hourly(n=700, seed=0):
    """Hourly frame with a daily cycle, a slow trend and noise for every metric."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC", name="timestamp_utc")
    t = np.arange(n)
    daily = np.sin(2 * np.pi * t / 24)
    df = pd.DataFrame({
        "temperature_c": 15 + 8 * daily + 0.01 * t + rng.normal(0, 0.5, n),
        "humidity_pct": np.clip(60 - 15 * daily + rng.normal(0, 2, n), 5, 100),
        "precipitation_mm": np.where(rng.random(n) < 0.15, rng.random(n) * 4, 0.0),
        "rain_probability": np.nan, "uv_index": np.clip(5 * daily, 0, None) + 0.01,
        "wind_speed_ms": np.clip(3 + daily + rng.normal(0, 0.3, n), 0, None),
        "wind_deg": (180 + 40 * daily + rng.normal(0, 5, n)) % 360,
        "pressure_hpa": 1013 + rng.normal(0, 1, n), "cloud_pct": 30.0,
        "pm25": np.clip(80 + 40 * daily + 0.05 * t + rng.normal(0, 8, n), 5, None),
        "pm10": 120.0, "no2": 30.0, "o3": 40.0, "so2": 5.0, "co": 800.0,
    }, index=idx)
    df["us_aqi"] = np.clip(df["pm25"] * 1.6 + rng.normal(0, 3, n), 0, 500)
    df["timestamp_pkt"] = [x.isoformat() for x in idx.tz_convert("Asia/Karachi")]
    return df


def synthetic_table(n=700, seed=0):
    cfg = ForecastConfig()
    hourly = synthetic_hourly(n, seed)
    weather, air = build_features(hourly, cfg, "Lahore")
    targets = build_targets(hourly, cfg.metrics, 24, 0.1, "Lahore")
    drop = ["city", "timestamp_pkt"]
    table = weather.join(air.drop(columns=drop), rsuffix="_air").join(targets.drop(columns=drop), rsuffix="_tgt")
    return table.asfreq("h")
