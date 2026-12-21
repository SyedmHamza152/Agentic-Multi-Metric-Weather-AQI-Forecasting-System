"""Open-Meteo archive client: historical weather reanalysis.

What it collects
  - Hourly weather for the city from the Open-Meteo Historical Weather API
    (ERA5-based reanalysis model). No API key needed.
  - Variables: temperature, humidity, wind speed/direction, precipitation,
    pressure, cloud cover, UV index and a WMO weather code mapped to a
    text description.

Output
  - One row per hour, same columns as the OpenWeather weather dataset, saved
    as its own dataset (openmeteo_weather.csv) with source "openmeteo_archive".

Limits you should know
  - Reanalysis data is model output, not station measurements: very accurate
    for temperature/pressure, slightly smoothed for precipitation.
  - The archive lags real time by ~5 days; the most recent days stay empty
    until Open-Meteo publishes them. Run the pipeline again later to fill in.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from agentweather.config.settings import CityConfig, OpenMeteoConfig
from agentweather.ingestion.schemas import ISO_FMT, OPENMETEO_WEATHER
from agentweather.ingestion.validators import safe_float, validate_dataframe
from agentweather.utils.exceptions import (
    ConfigError,
    DataValidationError,
)
from agentweather.utils.http import build_session, get_json
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)

HOURLY_VARIABLES = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "weather_code",
    "cloud_cover",
    "pressure_msl",
    "wind_speed_10m",
    "wind_direction_10m",
    # uv_index is not published by the archive API (forecast-only variable);
    # the column stays empty for these rows.
)

# WMO weather interpretation codes -> short text description
WEATHER_CODE_DESCRIPTIONS = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snowfall",
    73: "snowfall",
    75: "heavy snowfall",
    77: "snow grains",
    80: "slight rain showers",
    81: "rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime(ISO_FMT)


def _description(code: Any) -> Optional[str]:
    try:
        return WEATHER_CODE_DESCRIPTIONS.get(int(code))
    except (TypeError, ValueError):
        return None


def parse_archive(payload: Any, city: CityConfig) -> List[dict]:
    """Parse an archive response into one row per hour."""
    if not isinstance(payload, Mapping):
        raise DataValidationError("Open-Meteo: response is not a JSON object")
    hourly = payload.get("hourly")
    if not isinstance(hourly, Mapping):
        raise DataValidationError("Open-Meteo: response has no 'hourly' object")

    times = hourly.get("time") or []
    rows = []
    for i, raw_time in enumerate(times):
        try:
            ts = pd.Timestamp(raw_time)
            if ts.tzinfo is None:
                ts = ts.tz_localize(timezone.utc)
            else:
                ts = ts.tz_convert(timezone.utc)
        except (TypeError, ValueError):
            continue

        def value(name: str) -> Any:
            series = hourly.get(name) or []
            return series[i] if i < len(series) else None

        rows.append({
            "timestamp_utc": ts.strftime(ISO_FMT),
            "city": city.name,
            "latitude": city.latitude,
            "longitude": city.longitude,
            "temperature_c": safe_float(value("temperature_2m")),
            "humidity_pct": safe_float(value("relative_humidity_2m")),
            "wind_speed_ms": safe_float(value("wind_speed_10m")),
            "wind_deg": safe_float(value("wind_direction_10m")),
            "precipitation_mm": safe_float(value("precipitation")),
            "uv_index": safe_float(value("uv_index")),
            "pressure_hpa": safe_float(value("pressure_msl")),
            "cloud_pct": safe_float(value("cloud_cover")),
            "weather_description": _description(value("weather_code")),
            "source": "openmeteo_archive",
            "ingested_at_utc": _now_iso(),
        })
    return rows


class OpenMeteoClient:
    SERVICE = "Open-Meteo"

    def __init__(
        self,
        city: CityConfig,
        config: OpenMeteoConfig,
        session=None,
    ) -> None:
        self.city = city
        self.config = config
        self._session = session or build_session(max_retries=config.max_retries)

    def _get(self, **params: Any) -> Any:
        query = {
            "latitude": self.city.latitude,
            "longitude": self.city.longitude,
            "hourly": ",".join(HOURLY_VARIABLES),
            "timezone": "UTC",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm",
            **params,
        }
        url = f"{self.config.base_url.rstrip('/')}/v1/archive"
        return get_json(self._session, url, query, self.config.timeout_seconds, self.SERVICE)

    def fetch_history(self, start: datetime, end: datetime) -> pd.DataFrame:
        """Hourly weather between two datetimes, fetched in quarterly chunks."""
        start = start.astimezone(timezone.utc)
        end = end.astimezone(timezone.utc)
        if end <= start:
            raise DataValidationError("Open-Meteo history: end must be after start")

        rows: List[dict] = []
        cursor = start
        while cursor < end:
            chunk_end = min(cursor + timedelta(days=self.config.chunk_days), end)
            logger.info("Fetching Open-Meteo archive %s -> %s", cursor.date(), chunk_end.date())
            payload = self._get(
                start_date=cursor.strftime("%Y-%m-%d"),
                end_date=chunk_end.strftime("%Y-%m-%d"),
            )
            rows.extend(parse_archive(payload, self.city))
            cursor = chunk_end

        df = pd.DataFrame(rows).drop_duplicates(subset=["timestamp_utc"]) if rows else pd.DataFrame()
        return validate_dataframe(df, OPENMETEO_WEATHER)
