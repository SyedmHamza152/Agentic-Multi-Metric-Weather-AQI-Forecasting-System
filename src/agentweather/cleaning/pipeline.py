"""Cleaning pipeline: raw datasets (from any DataStore) -> one aligned hourly frame + a report."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Tuple

import pandas as pd

from agentweather.cleaning.align import add_local_time, combine_by_priority, to_hourly_grid
from agentweather.cleaning.impute import impute_short_gaps
from agentweather.cleaning.outliers import flag_outliers
from agentweather.cleaning.standardize import AIR_COLUMNS, WEATHER_COLUMNS, standardize_air, standardize_weather
from agentweather.cleaning.validate import validate_ranges
from agentweather.config.settings import CleaningConfig, ForecastConfig
from agentweather.features.aqi_calc import compute_us_aqi
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)

# raw dataset name -> source label used in cleaning config
WEATHER_DATASETS = {"openmeteo_weather": "openmeteo", "openweather_weather": "openweather"}
AIR_DATASETS = {"openaq_air": "openaq", "openweather_air": "openweather"}


@dataclass
class CleaningReport:
    """Everything the cleaning step changed, so nothing is hidden."""
    details: Dict[str, Dict] = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def add(self, key: str, value: Dict) -> None:
        self.details[key] = value

    def note(self, text: str) -> None:
        self.notes.append(text)
        logger.warning(text)


def _hourly_weather(df: pd.DataFrame) -> pd.DataFrame:
    # one row per hour already (standardize deduplicates)
    return to_hourly_grid(df.drop(columns=[], errors="ignore"))


def _hourly_air(df: pd.DataFrame) -> pd.DataFrame:
    """Several stations -> one city value per hour: the MEDIAN across stations (robust to a bad sensor)."""
    if df.empty:
        return df
    n_stations = df.groupby("timestamp_utc")["station_id"].nunique().max()
    agg = df.groupby("timestamp_utc")[list(AIR_COLUMNS)].median()
    agg["n_stations"] = df.groupby("timestamp_utc")["station_id"].nunique()
    agg["source"] = df.groupby("timestamp_utc")["source"].first()
    logger.info("air: aggregated up to %d station(s) per hour by median", n_stations)
    return agg.reset_index()


def clean_weather(
    raw: Mapping[str, pd.DataFrame], cfg: CleaningConfig, report: CleaningReport
) -> pd.DataFrame:
    frames = []
    for source in cfg.weather_source_priority:
        dataset = next((d for d, s in WEATHER_DATASETS.items() if s == source), None)
        df = raw.get(dataset, pd.DataFrame()) if dataset else pd.DataFrame()
        std, rep = standardize_weather(df, source)
        report.add(f"weather.{source}.standardize", rep)
        if std.empty:
            report.note(f"weather: source '{source}' has no data")
            continue
        std, invalid = validate_ranges(std)
        report.add(f"weather.{source}.out_of_range_set_nan", invalid)
        hourly = to_hourly_grid(std)
        report.add(f"weather.{source}.coverage", {
            "hours_in_grid": int(len(hourly)),
            "hours_with_temperature": int(hourly["temperature_c"].notna().sum()),
        })
        frames.append((source, hourly))
    combined = combine_by_priority(frames, cfg.weather_fallback_to_secondary)
    if combined.empty:
        return combined
    combined, filled = impute_short_gaps(combined, cfg.max_interpolation_gap_hours)
    report.add("weather.imputed_values", filled)
    combined, flagged = flag_outliers(combined)
    report.add("weather.outlier_flags", flagged)
    return combined


def clean_air(
    raw: Mapping[str, pd.DataFrame], cfg: CleaningConfig, report: CleaningReport
) -> pd.DataFrame:
    frames = []
    for source in cfg.air_source_priority:
        dataset = next((d for d, s in AIR_DATASETS.items() if s == source), None)
        df = raw.get(dataset, pd.DataFrame()) if dataset else pd.DataFrame()
        std, rep = standardize_air(df, source)
        report.add(f"air.{source}.standardize", rep)
        if std.empty:
            report.note(f"air: source '{source}' has no data")
            continue
        std, invalid = validate_ranges(std)
        report.add(f"air.{source}.out_of_range_set_nan", invalid)
        frames.append((source, to_hourly_grid(_hourly_air(std))))
    combined = combine_by_priority(frames, cfg.air_fallback_to_secondary)
    if combined.empty:
        return combined
    combined, filled = impute_short_gaps(combined, cfg.max_interpolation_gap_hours)
    report.add("air.imputed_values", filled)
    combined, flagged = flag_outliers(combined)
    report.add("air.outlier_flags", flagged)
    combined = compute_us_aqi(combined)   # US EPA AQI (NowCast for PM); never OpenWeather's 1-5 scale
    return combined


def build_hourly_frame(
    raw: Mapping[str, pd.DataFrame],
    cleaning: CleaningConfig,
    forecast: ForecastConfig,
) -> Tuple[pd.DataFrame, CleaningReport]:
    """Weather + air on one hourly UTC grid, with `timestamp_pkt` (UTC+5) for display."""
    report = CleaningReport()
    weather = clean_weather(raw, cleaning, report)
    air = clean_air(raw, cleaning, report)
    if weather.empty and air.empty:
        report.note("no usable weather or air-quality data")
        return pd.DataFrame(), report
    w = weather.add_prefix("w__") if not weather.empty else weather
    a = air.add_prefix("a__") if not air.empty else air
    both = [x for x in (w, a) if not x.empty]
    merged = both[0].join(both[1], how="outer") if len(both) == 2 else both[0]
    merged = merged.sort_index()
    full = pd.date_range(merged.index.min(), merged.index.max(), freq="h", tz="UTC", name="timestamp_utc")
    merged = merged.reindex(full)
    merged = _unprefix(merged)
    merged = add_local_time(merged, forecast.display_timezone)
    return merged, report


_KEEP_PREFIXED = {"source", "n_imputed_fields", "n_outlier_flags"}


def _unprefix(df: pd.DataFrame) -> pd.DataFrame:
    """Rename w__/a__ columns; shared bookkeeping columns keep a w_/a_ prefix so they do not collide."""
    rename = {}
    for c in df.columns:
        if c.startswith(("w__", "a__")):
            base = c[3:]
            rename[c] = ("weather_" if c.startswith("w__") else "air_") + base if base in _KEEP_PREFIXED else base
    return df.rename(columns=rename)
