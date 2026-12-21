"""Phase 2 pipeline: raw datasets -> cleaned hourly frame -> features and targets -> processed store.

    python -m agentweather.pipelines.feature_pipeline            # read raw, write processed
    python -m agentweather.pipelines.feature_pipeline --dry-run  # compute and print only

Raw data is read from the configured backend. Processed output is ALWAYS written to CSV
(data/processed/) and, when storage.backend is "hopsworks", to the Hopsworks feature groups too.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import pandas as pd

from agentweather.cleaning.pipeline import AIR_DATASETS, WEATHER_DATASETS, build_hourly_frame
from agentweather.config.settings import Settings, load_settings
from agentweather.features.builder import build_features
from agentweather.features.targets import build_targets
from agentweather.store import CSVStore, DataStore, get_store
from agentweather.store.hopsworks_schema import CLEANED_AIR, CLEANED_WEATHER, TRAINING_TARGETS
from agentweather.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)


@dataclass
class FeatureRunResult:
    weather_features: pd.DataFrame
    air_features: pd.DataFrame
    targets: pd.DataFrame
    hourly: pd.DataFrame
    report: object
    rows_written: Dict[str, int] = field(default_factory=dict)


def _for_storage(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.reset_index()          # timestamp_utc becomes a normal column (the event time)


def run_feature_pipeline(
    settings: Settings,
    raw_store: DataStore,
    processed_stores: Sequence[DataStore] = (),
) -> FeatureRunResult:
    raw = {name: raw_store.load(name) for name in (*WEATHER_DATASETS, *AIR_DATASETS)}
    hourly, report = build_hourly_frame(raw, settings.cleaning, settings.forecast)
    if hourly.empty:
        raise RuntimeError("No usable raw data. Run the ingestion pipeline first.")
    city = settings.city.name
    weather, air = build_features(hourly, settings.forecast, city)
    targets = build_targets(hourly, settings.forecast.metrics, settings.forecast.horizon_hours,
                            settings.forecast.rain_threshold_mm, city)
    result = FeatureRunResult(weather, air, targets, hourly, report)
    outputs = ((CLEANED_WEATHER, weather), (CLEANED_AIR, air), (TRAINING_TARGETS, targets))
    for store in processed_stores:
        for spec, frame in outputs:
            if frame.empty:
                logger.warning("%s: empty, nothing written", spec.name)
                continue
            added = store.save(spec.name, _for_storage(frame), spec.primary_key)
            result.rows_written[f"{type(store).__name__}:{spec.name}"] = added
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AgentWeather Phase 2 feature pipeline")
    parser.add_argument("--dry-run", action="store_true", help="compute features but write nothing")
    args = parser.parse_args(argv)
    settings = load_settings()
    setup_logging(settings.log_level, settings.project_root / "logs")
    raw_store = get_store(settings)
    stores = []
    if not args.dry_run:
        stores.append(CSVStore(settings.storage.processed_dir))
        if settings.storage.backend == "hopsworks":
            stores.append(raw_store)
    result = run_feature_pipeline(settings, raw_store, stores)
    for note in result.report.notes:
        logger.warning("cleaning note: %s", note)
    logger.info("hourly rows=%d weather_features=%s air_features=%s targets=%s written=%s",
                len(result.hourly), result.weather_features.shape, result.air_features.shape,
                result.targets.shape, result.rows_written)
    return 0


if __name__ == "__main__":
    sys.exit(main())
