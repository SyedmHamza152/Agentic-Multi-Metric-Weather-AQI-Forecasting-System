"""Open-Meteo client: hourly weather history and recent hours (free, no API key).

Two endpoints, same output dataset (openmeteo_weather.csv):

  - fetch_history(): the Historical Weather Archive API (ERA5 reanalysis) for
    deep backfills — years of hourly data, but it lags real time by ~5 days.
  - fetch_recent(): the Forecast API with past_days, which also returns the
    most recent observed hours plus rain_probability and UV index. Only hours
    that have already happened are kept; future hours are model FORECASTS and
    storing them as observations would leak the future into training data.

Output columns match the openweather_weather schema plus rain_probability.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from agentweather.config.settings import CityConfig, OpenMeteoConfig
from agentweather.ingestion.schemas import ISO_FMT, OPENMETEO_WEATHER
from agentweather.ingestion.validators import safe_float, validate_dataframe
from agentweather.utils.exceptions import DataValidationError
from agentweather.utils.http import build_session, get_json
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)

ARCHIVE_VARIABLES = (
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

# Forecast API variable -> output column (adds rain_probability and uv_index)
FORECAST_VARIABLES = {
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "humidity_pct",
    "precipitation": "precipitation_mm",
    "precipitation_probability": "rain_probability",
    "wind_speed_10m": "wind_speed_ms",
    "wind_direction_10m": "wind_deg",
    "uv_index": "uv_index",
    "surface_pressure": "pressure_hpa",
    "cloud_cover": "cloud_pct",
}

# Requested from the forecast API but mapped to weather_description, not a column of its own
FORECAST_EXTRA_VARIABLES = ("weather_code",)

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


def _row(timestamp: str, city: CityConfig, values: Mapping[str, Any], source: str) -> dict:
    return {
        "timestamp_utc": timestamp,
        "city": city.name,
        "latitude": city.latitude,
        "longitude": city.longitude,
        "temperature_c": safe_float(values.get("temperature_c")),
        "humidity_pct": safe_float(values.get("humidity_pct")),
        "wind_speed_ms": safe_float(values.get("wind_speed_ms")),
        "wind_deg": safe_float(values.get("wind_deg")),
        "precipitation_mm": safe_float(values.get("precipitation_mm")),
        "rain_probability": safe_float(values.get("rain_probability")),
        "uv_index": safe_float(values.get("uv_index")),
        "pressure_hpa": safe_float(values.get("pressure_hpa")),
        "cloud_pct": safe_float(values.get("cloud_pct")),
        "weather_description": values.get("weather_description"),
        "source": source,
        "ingested_at_utc": _now_iso(),
    }


def parse_archive(payload: Any, city: CityConfig) -> List[dict]:
    """Parse an archive response into one row per hour."""
    if not isinstance(payload, Mapping):
        raise DataValidationError("Open-Meteo archive: response is not a JSON object")
    hourly = payload.get("hourly")
    if not isinstance(hourly, Mapping):
        raise DataValidationError("Open-Meteo archive: response has no 'hourly' object")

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

        rows.append(_row(ts.strftime(ISO_FMT), city, {
            "temperature_c": value("temperature_2m"),
            "humidity_pct": value("relative_humidity_2m"),
            "precipitation_mm": value("precipitation"),
            "uv_index": None,
            "pressure_hpa": value("pressure_msl"),
            "cloud_pct": value("cloud_cover"),
            "wind_speed_ms": value("wind_speed_10m"),
            "wind_deg": value("wind_direction_10m"),
            "weather_description": _description(value("weather_code")),
        }, source="openmeteo_archive"))
    return rows


def parse_recent(payload: Mapping[str, Any], city: CityConfig, now: Optional[datetime] = None) -> pd.DataFrame:
    """Parse a forecast-API response, keeping only hours that have already happened."""
    hourly = payload.get("hourly") if isinstance(payload, Mapping) else None
    if not hourly or "time" not in hourly:
        raise DataValidationError("Open-Meteo: response has no hourly data")

    df = pd.DataFrame({"timestamp_utc": pd.to_datetime(hourly["time"], utc=True)})
    for api_name, column in FORECAST_VARIABLES.items():
        values = hourly.get(api_name)
        df[column] = pd.to_numeric(pd.Series(values), errors="coerce") if values is not None else float("nan")

    codes = hourly.get("weather_code")
    if codes is not None:
        code_series = pd.Series(codes).reindex(df.index)
        df["weather_description"] = code_series.map(_description)

    cutoff = pd.Timestamp(now or datetime.now(timezone.utc)).floor("h")
    df = df[df["timestamp_utc"] <= cutoff].copy()  # observed hours only, never forecast hours
    if df.empty:
        raise DataValidationError("Open-Meteo: no observed hours in response")

    df["timestamp_utc"] = df["timestamp_utc"].dt.strftime(ISO_FMT)
    rows = [
        _row(ts, city, {**row.drop(labels=["timestamp_utc"]).to_dict()}, source="openmeteo")
        for ts, (_, row) in zip(df["timestamp_utc"], df.iterrows())
    ]
    return pd.DataFrame(rows)


class OpenMeteoClient:
    SERVICE = "Open-Meteo"

    def __init__(
        self,
        config: OpenMeteoConfig,
        city: CityConfig,
        session=None,
    ) -> None:
        self.config = config
        self.city = city
        self.session = session or build_session(config.max_retries)

    def _get(self, url: str, **params: Any) -> Any:
        return get_json(self.session, url, params, self.config.timeout_seconds, self.SERVICE)

    # ---- recent hours via the forecast API (fills the archive's ~5-day lag) ----
    def fetch_recent(self, past_days: Optional[int] = None, now: Optional[datetime] = None) -> pd.DataFrame:
        params = {
            "latitude": self.city.latitude,
            "longitude": self.city.longitude,
            "hourly": ",".join((*FORECAST_VARIABLES, *FORECAST_EXTRA_VARIABLES)),
            "wind_speed_unit": "ms",
            "timezone": "GMT",
            "past_days": past_days or self.config.past_days,
            "forecast_days": 1,
        }
        payload = self._get(self.config.base_url, **params)
        df = parse_recent(payload, self.city, now)
        return validate_dataframe(df, OPENMETEO_WEATHER)

    # ---- deep history via the archive API (ERA5 reanalysis) ----
    def _get_archive(self, **params: Any) -> Any:
        query = {
            "latitude": self.city.latitude,
            "longitude": self.city.longitude,
            "hourly": ",".join(ARCHIVE_VARIABLES),
            "timezone": "UTC",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm",
            **params,
        }
        return self._get(f"{self.config.archive_base_url.rstrip('/')}/v1/archive", **query)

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
            payload = self._get_archive(
                start_date=cursor.strftime("%Y-%m-%d"),
                end_date=chunk_end.strftime("%Y-%m-%d"),
            )
            rows.extend(parse_archive(payload, self.city))
            cursor = chunk_end

        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows).drop_duplicates(subset=["timestamp_utc"])
        return validate_dataframe(df, OPENMETEO_WEATHER)
