"""Feature group definitions and the mapping between Phase 1 datasets and Hopsworks feature groups.

Raw feature groups hold one canonical schema each (several providers per group, told apart by
`source`). Processed feature groups hold engineered features. Raw and processed are never mixed.
AQICN datasets are deliberately NOT mapped: AQICN terms do not allow archiving its observations here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import pandas as pd

from agentweather.utils.exceptions import SchemaError

BLOCKED_DATASETS = {"aqicn_air", "aqicn_forecast"}   # AQICN: no archiving without permission
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")      # Hopsworks feature naming rules


@dataclass(frozen=True)
class FeatureGroupSpec:
    name: str
    description: str
    primary_key: Tuple[str, ...]
    event_time: str
    kind: str                                  # "raw" (fixed columns) or "features" (dynamic columns)
    columns: Optional[Dict[str, str]] = None   # raw only: column -> "string" | "double" | "timestamp"
    iso_time_columns: Tuple[str, ...] = ()     # raw only: ISO text <-> timestamp conversion


RAW_WEATHER = FeatureGroupSpec(
    name="raw_weather_observations",
    description="Raw hourly/snapshot weather observations in UTC, one row per provider and timestamp.",
    primary_key=("city", "source", "timestamp_utc"), event_time="timestamp_utc", kind="raw",
    columns={
        "city": "string", "source": "string", "timestamp_utc": "timestamp", "latitude": "double",
        "longitude": "double", "temperature_c": "double", "humidity_pct": "double",
        "wind_speed_ms": "double", "wind_deg": "double", "precipitation_mm": "double",
        "rain_probability": "double", "uv_index": "double", "pressure_hpa": "double",
        "cloud_pct": "double", "weather_description": "string", "source_detail": "string",
        "ingested_at_utc": "timestamp",
    },
    iso_time_columns=("timestamp_utc", "ingested_at_utc"),
)

RAW_AIR = FeatureGroupSpec(
    name="raw_air_quality_observations",
    description="Raw pollutant concentrations (ug/m3) per provider and station. ow_aqi_1to5 is OpenWeather's "
                "1-5 index and is NOT a US AQI. us_aqi_computed is the Phase 1 EPA value (OpenAQ only).",
    primary_key=("city", "source", "station_id", "timestamp_utc"), event_time="timestamp_utc", kind="raw",
    columns={
        "city": "string", "source": "string", "station_id": "string", "timestamp_utc": "timestamp",
        "latitude": "double", "longitude": "double", "station_name": "string",
        "pm25": "double", "pm10": "double", "no2": "double", "o3": "double", "so2": "double",
        "co": "double", "no": "double", "nh3": "double", "ow_aqi_1to5": "double",
        "us_aqi_computed": "double", "aqi_pollutant": "string", "source_detail": "string",
        "ingested_at_utc": "timestamp",
    },
    iso_time_columns=("timestamp_utc", "ingested_at_utc"),
)

CLEANED_WEATHER = FeatureGroupSpec(
    name="cleaned_weather_features",
    description="Cleaned hourly weather (UTC) with time, lag, rolling and rate-of-change features.",
    primary_key=("city", "timestamp_utc"), event_time="timestamp_utc", kind="features",
)
CLEANED_AIR = FeatureGroupSpec(
    name="cleaned_air_quality_features",
    description="Cleaned hourly air quality with locally calculated US EPA AQI and derived features.",
    primary_key=("city", "timestamp_utc"), event_time="timestamp_utc", kind="features",
)
TRAINING_TARGETS = FeatureGroupSpec(
    name="forecast_training_targets",
    description="Targets Y(t+1..t+24) for every metric. Rows without a full future keep missing targets.",
    primary_key=("city", "timestamp_utc"), event_time="timestamp_utc", kind="features",
)

FORECASTS = FeatureGroupSpec(
    name="forecast_predictions",
    description="Model forecasts: one row per metric and forecast hour, with model name/version and issue time. "
                "History is kept (a new run adds rows) so forecasts can be audited against what happened.",
    primary_key=("city", "metric", "generated_at_utc", "forecast_timestamp_utc"),
    event_time="forecast_timestamp_utc", kind="features",
)

FEATURE_GROUPS: Dict[str, FeatureGroupSpec] = {
    s.name: s for s in (RAW_WEATHER, RAW_AIR, CLEANED_WEATHER, CLEANED_AIR, TRAINING_TARGETS, FORECASTS)
}


# ---- Phase 1 dataset <-> canonical raw schema ----
_ISO = "%Y-%m-%dT%H:%M:%SZ"


def _to_canonical(df: pd.DataFrame, spec: FeatureGroupSpec, provider: str,
                  renames: Dict[str, str], fixed: Dict[str, str]) -> pd.DataFrame:
    out = df.rename(columns=renames).copy()
    out["source_detail"] = out["source"] if "source" in out.columns else provider
    out["source"] = provider
    for col, value in fixed.items():
        out[col] = value
    for col in spec.columns:
        if col not in out.columns:
            out[col] = None
    out = out[list(spec.columns)]
    for col in spec.iso_time_columns:
        out[col] = pd.to_datetime(out[col], utc=True, errors="coerce", format="mixed")
    for col, kind in spec.columns.items():
        if kind == "string":
            # object dtype with None: pandas "string" dtype (pd.NA) breaks the hsfs
            # schema validator ("boolean value of NA is ambiguous"], and an all-None
            # object column is handled in HopsworksStore.save before insert.
            out[col] = out[col].astype("string").astype(object).where(out[col].notna(), None)
        elif kind == "double":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    return out


def _from_canonical(df: pd.DataFrame, spec: FeatureGroupSpec, provider: str,
                    renames: Dict[str, str], drop: Tuple[str, ...]) -> pd.DataFrame:
    out = df[df["source"] == provider].copy()
    out["source"] = out["source_detail"]
    inverse = {v: k for k, v in renames.items()}
    out = out.drop(columns=[c for c in ("source_detail", *drop) if c in out.columns]).rename(columns=inverse)
    for col in spec.iso_time_columns:
        out[col] = pd.to_datetime(out[col], utc=True).dt.strftime(_ISO)
    return out.reset_index(drop=True)


@dataclass(frozen=True)
class DatasetMapping:
    spec: FeatureGroupSpec
    to_fg: Callable[[pd.DataFrame], pd.DataFrame]
    from_fg: Callable[[pd.DataFrame], pd.DataFrame]


def _raw_mapping(spec, provider, renames, fixed, drop):
    return DatasetMapping(
        spec,
        lambda d: _to_canonical(d, spec, provider, renames, fixed),
        lambda d: _from_canonical(d, spec, provider, renames, drop),
    )


_OW_AIR_REN = {"pm2_5": "pm25", "ow_aqi": "ow_aqi_1to5"}
_OAQ_REN = {"location_id": "station_id", "location_name": "station_name", "us_aqi": "us_aqi_computed"}

DATASET_MAPPINGS: Dict[str, DatasetMapping] = {
    "openweather_weather": _raw_mapping(RAW_WEATHER, "openweather", {}, {}, ()),
    "openmeteo_weather": _raw_mapping(RAW_WEATHER, "openmeteo", {}, {}, ()),
    "openweather_air": _raw_mapping(RAW_AIR, "openweather", _OW_AIR_REN, {"station_id": "city"}, ("station_id",)),
    "openaq_air": _raw_mapping(RAW_AIR, "openaq", _OAQ_REN, {}, ()),
}
for _spec in (CLEANED_WEATHER, CLEANED_AIR, TRAINING_TARGETS, FORECASTS):
    DATASET_MAPPINGS[_spec.name] = DatasetMapping(_spec, lambda d: d, lambda d: d)


def validate_frame(df: pd.DataFrame, spec: FeatureGroupSpec) -> None:
    """Raise SchemaError listing EVERY problem found (so the fix is one round trip)."""
    problems = []
    for key in (*spec.primary_key, spec.event_time):
        if key not in df.columns:
            problems.append(f"missing required column '{key}'")
    if spec.kind == "raw":
        extra = set(df.columns) - set(spec.columns)
        missing = set(spec.columns) - set(df.columns)
        if extra:
            problems.append(f"unexpected columns {sorted(extra)}")
        if missing:
            problems.append(f"missing columns {sorted(missing)}")
    for col in df.columns:
        if not NAME_RE.match(str(col)):
            problems.append(f"invalid feature name '{col}' (lowercase letters, digits, _; max 63)")
    if not problems:
        for key in spec.primary_key:
            if df[key].isna().any():
                problems.append(f"primary key column '{key}' contains missing values")
        et = df[spec.event_time]
        if not pd.api.types.is_datetime64_any_dtype(et) or getattr(et.dt, "tz", None) is None:
            problems.append(f"event time '{spec.event_time}' must be a timezone-aware datetime (UTC)")
        elif et.isna().any():
            problems.append(f"event time '{spec.event_time}' contains missing values")
        if spec.kind == "raw":
            for col, kind in spec.columns.items():
                if kind == "double" and not pd.api.types.is_float_dtype(df[col]):
                    problems.append(f"column '{col}' must be float, got {df[col].dtype}")
    if problems:
        raise SchemaError(f"{spec.name}: " + "; ".join(problems))
