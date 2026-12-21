"""Step 1: one naming convention, one time convention (UTC, floored to the hour), one row per hour.

Canonical weather columns: timestamp_utc, temperature_c, humidity_pct, wind_speed_ms, wind_deg,
precipitation_mm, rain_probability, uv_index, pressure_hpa, cloud_pct.
Canonical air columns: timestamp_utc, station_id, pm25, pm10, no2, o3, so2, co (all in µg/m³).
"""
from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd

from agentweather.utils.logger import get_logger

logger = get_logger(__name__)

WEATHER_COLUMNS = (
    "temperature_c", "humidity_pct", "wind_speed_ms", "wind_deg", "precipitation_mm",
    "rain_probability", "uv_index", "pressure_hpa", "cloud_pct",
)
AIR_COLUMNS = ("pm25", "pm10", "no2", "o3", "so2", "co")

_AIR_RENAMES = {
    "openweather": {"pm2_5": "pm25"},     # OpenWeather names PM2.5 "pm2_5"
    "openaq": {"location_id": "station_id"},
}


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in out.columns]
    return out


def parse_utc(values: pd.Series) -> pd.Series:
    """Parse timestamps to timezone-aware UTC. Unparseable values become NaT (counted by the caller)."""
    return pd.to_datetime(values, utc=True, errors="coerce", format="mixed")


def _prepare(df: pd.DataFrame, extra_keys: Tuple[str, ...] = ()) -> Tuple[pd.DataFrame, Dict[str, int]]:
    report = {"rows_in": int(len(df))}
    out = standardize_column_names(df)
    ts = parse_utc(out["timestamp_utc"])
    report["invalid_timestamps"] = int(ts.isna().sum())
    out = out.assign(timestamp_utc=ts.dt.floor("h")).dropna(subset=["timestamp_utc"])
    # Snapshots taken at e.g. 20:35 belong to the 20:00 hour.
    before = len(out)
    out = out.sort_values("timestamp_utc", kind="stable")
    ingested = out["ingested_at_utc"] if "ingested_at_utc" in out.columns else None
    if ingested is not None:
        out = out.assign(_ing=parse_utc(ingested)).sort_values(["timestamp_utc", "_ing"], kind="stable")
        out = out.drop(columns="_ing")
    out = out.drop_duplicates(subset=["timestamp_utc", *extra_keys], keep="last")  # newest ingestion wins
    report["duplicates_removed"] = int(before - len(out))
    return out.reset_index(drop=True), report


def standardize_weather(df: pd.DataFrame, source: str) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """-> (frame with canonical weather columns, report). Missing columns stay NaN (never zero-filled)."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["timestamp_utc", *WEATHER_COLUMNS, "source"]), {"rows_in": 0}
    out, report = _prepare(df)
    for col in WEATHER_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce") if col in out.columns else float("nan")
    out["source"] = source
    return out[["timestamp_utc", *WEATHER_COLUMNS, "source"]], report


def standardize_air(df: pd.DataFrame, source: str) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """-> (frame with canonical air columns in µg/m³, report). One row per (hour, station)."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["timestamp_utc", "station_id", *AIR_COLUMNS, "source"]), {"rows_in": 0}
    work = standardize_column_names(df).rename(columns=_AIR_RENAMES.get(source, {}))
    if "station_id" not in work.columns:
        work["station_id"] = "city"
    work["station_id"] = work["station_id"].astype(str)
    out, report = _prepare(work, extra_keys=("station_id",))
    for col in AIR_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce") if col in out.columns else float("nan")
    out["source"] = source
    return out[["timestamp_utc", "station_id", *AIR_COLUMNS, "source"]], report
