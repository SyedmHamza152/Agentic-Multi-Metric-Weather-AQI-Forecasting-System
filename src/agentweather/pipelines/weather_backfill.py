"""Backfill missing hourly weather timestamps from the Open-Meteo Archive API (ERA5).

Scope is deliberately narrow:

  - Only timestamps that are MISSING from data/raw/openmeteo_weather.csv are fetched.
    Existing rows — every source, every column — are never touched.
  - Only gaps that ended more than `archive_lag_days` ago are filled; recent hours are
    the job of the normal ingestion pipeline (forecast API `past_days`), which also
    provides rain_probability and uv_index that the archive does not publish.
  - Fetched rows keep `source="openmeteo_archive"`, so ERA5 reanalysis stays
    distinguishable from forecast-API observations (`openmeteo`) and from
    OpenWeather rows. uv_index and rain_probability stay empty for archive rows —
    they are forecast-only variables and are never fabricated.

Run:  python -m agentweather.pipelines.weather_backfill [--dry-run] [--dataset openmeteo_weather]
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pandas as pd

from agentweather.config.settings import Settings, load_settings
from agentweather.ingestion.openmeteo_client import OpenMeteoClient
from agentweather.ingestion.schemas import OPENMETEO_WEATHER
from agentweather.store import CSVStore
from agentweather.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)

DATASET = OPENMETEO_WEATHER.name


def missing_timestamps(existing: pd.DataFrame) -> Tuple[pd.Timestamp, pd.Timestamp, pd.DatetimeIndex]:
    """(min, max, hourly index of timestamps absent from `existing`)."""
    ts = pd.to_datetime(existing["timestamp_utc"], utc=True)
    if ts.empty:
        return pd.Timestamp.min.tz_localize("UTC"), pd.Timestamp.max.tz_localize("UTC"), pd.DatetimeIndex([])
    full = pd.date_range(ts.min().floor("h"), ts.max().ceil("h"), freq="h")
    return ts.min(), ts.max(), full.difference(ts)


def backfillable_gaps(missing: pd.DatetimeIndex, now: datetime,
                      archive_lag_days: int) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Group missing timestamps into contiguous ranges that the archive API can serve.
    Ranges touching the most recent `archive_lag_days` are skipped (archive lags ERA5
    by ~5 days; those hours belong to the forecast-API recent fetch instead)."""
    cutoff = pd.Timestamp(now).floor("h") - pd.Timedelta(days=archive_lag_days)
    eligible = missing[missing <= cutoff]
    if eligible.empty:
        return []
    gaps, start, prev = [], eligible[0], eligible[0]
    for ts in eligible[1:]:
        if ts == prev + pd.Timedelta(hours=1):
            prev = ts
            continue
        gaps.append((start, prev + pd.Timedelta(hours=1)))   # end-exclusive
        start = prev = ts
    gaps.append((start, prev + pd.Timedelta(hours=1)))
    return gaps


def run_backfill(settings: Settings, store: CSVStore, dry_run: bool = False,
                 now: Optional[datetime] = None) -> dict:
    """Fetch and append missing weather hours. Returns a summary dict."""
    now = now or datetime.now(timezone.utc)
    existing = store.load(DATASET)
    lo, hi, missing = missing_timestamps(existing)
    gaps = backfillable_gaps(missing, now, settings.openmeteo.archive_lag_days)
    summary = {"dataset": DATASET, "existing_rows": len(existing),
               "missing_hours": int(len(missing)), "gaps": len(gaps),
               "fetched_rows": 0, "appended_rows": 0, "dry_run": dry_run}
    if existing.empty or not gaps:
        logger.info("%s: %d row(s), %d missing hour(s), nothing backfillable",
                    DATASET, len(existing), len(missing))
        return summary

    client = OpenMeteoClient(settings.openmeteo, settings.city)
    frames = []
    for start, end in gaps:
        logger.info("backfilling %s -> %s (%d h)", start, end, int((end - start) / pd.Timedelta(hours=1)))
        df = client.fetch_history(start.to_pydatetime(), end.to_pydatetime())
        if not df.empty:
            frames.append(df)
    if not frames:
        return summary
    fetched = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["timestamp_utc"])
    summary["fetched_rows"] = int(len(fetched))

    # belt and braces: never write a timestamp that already exists
    have = set(pd.to_datetime(existing["timestamp_utc"], utc=True))
    fetched_ts = pd.to_datetime(fetched["timestamp_utc"], utc=True)
    new_rows = fetched[~fetched_ts.isin(have)]
    summary["appended_rows"] = int(len(new_rows))
    if dry_run or new_rows.empty:
        return summary

    added = store.save(DATASET, new_rows, OPENMETEO_WEATHER.key_columns)
    summary["store_added"] = int(added)
    logger.info("%s: appended %d backfilled row(s)", DATASET, added)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill missing Open-Meteo weather hours from the archive API")
    parser.add_argument("--dry-run", action="store_true", help="report gaps without fetching or writing")
    args = parser.parse_args(argv)

    settings = load_settings()
    setup_logging(settings.log_level, settings.project_root / "logs")
    store = CSVStore(Path(settings.storage.raw_dir))
    summary = run_backfill(settings, store, dry_run=args.dry_run)
    logger.info("backfill summary: %s", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
