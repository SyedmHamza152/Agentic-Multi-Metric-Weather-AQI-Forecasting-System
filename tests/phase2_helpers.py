"""Synthetic frames for Phase 2 tests. Used ONLY in tests, never written to data/."""
import numpy as np
import pandas as pd


def hourly_index(n=100, start="2026-01-01 00:00"):
    return pd.date_range(start, periods=n, freq="h", tz="UTC", name="timestamp_utc")


def raw_air(n=100, start="2026-01-01 00:00", pm25=None, source_cols="openaq"):
    idx = hourly_index(n, start)
    vals = np.full(n, 40.0) if pm25 is None else np.asarray(pm25, dtype=float)
    df = pd.DataFrame({"timestamp_utc": idx.strftime("%Y-%m-%dT%H:%M:%SZ"), "city": "Lahore",
                       "location_id": 1, "pm25": vals})
    df["ingested_at_utc"] = "2026-01-10T00:00:00Z"
    return df


def raw_weather(n=100, start="2026-01-01 00:00", step_hours=1):
    idx = pd.date_range(start, periods=n, freq=f"{step_hours}h", tz="UTC")
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "timestamp_utc": idx.strftime("%Y-%m-%dT%H:%M:%SZ"), "city": "Lahore",
        "temperature_c": 15 + 5 * np.sin(np.arange(n) / 4), "humidity_pct": 60 + rng.normal(0, 2, n),
        "wind_speed_ms": 2 + rng.random(n), "wind_deg": (np.arange(n) * 10) % 360,
        "precipitation_mm": np.where(np.arange(n) % 10 == 0, 1.5, 0.0), "uv_index": np.nan,
        "pressure_hpa": 1015.0, "cloud_pct": 20.0, "ingested_at_utc": "2026-01-10T00:00:00Z",
    })


def hourly_frame(n=120):
    """Already-cleaned hourly frame (what the builders expect)."""
    idx = hourly_index(n)
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "temperature_c": 15 + np.arange(n) * 0.1, "humidity_pct": 50 + rng.normal(0, 1, n),
        "precipitation_mm": np.where(np.arange(n) % 7 == 0, 2.0, 0.0), "rain_probability": np.nan,
        "uv_index": 3.0, "wind_speed_ms": 2.0 + rng.random(n), "wind_deg": (np.arange(n) * 7) % 360,
        "pressure_hpa": 1012.0, "cloud_pct": 10.0, "us_aqi": 100 + np.arange(n, dtype=float),
        "pm25": 30 + np.arange(n, dtype=float), "pm10": 60.0, "no2": 20.0, "o3": 30.0, "so2": 5.0, "co": 500.0,
    }, index=idx)
    df["timestamp_pkt"] = [t.isoformat() for t in idx.tz_convert("Asia/Karachi")]
    return df
