"""Storage layer. The rest of the code only talks to the DataStore interface."""
from agentweather.config.settings import Settings
from agentweather.store.base import DataStore
from agentweather.store.csv_store import CSVStore
from agentweather.store.resilient_store import ResilientStore, RoutedCSVStore
from agentweather.utils.breaker import CircuitBreaker
from agentweather.utils.exceptions import ConfigError


def get_store(settings: Settings) -> DataStore:
    """Return the storage backend chosen in settings.yaml (storage.backend).

    backend "hopsworks" returns a ResilientStore: Hopsworks is preferred but every call also
    writes the permanent CSV copy, and any Hopsworks failure (quota freeze, outage, missing
    package) falls back to CSV automatically — ingestion and inference never stop.
    """
    backend = settings.storage.backend
    if backend == "csv":
        return CSVStore(settings.storage.raw_dir)
    if backend == "hopsworks":
        from agentweather.store.hopsworks_store import HopsworksStore  # lazy: CSV users need no hopsworks package
        csv_fallback = RoutedCSVStore(settings.storage.raw_dir, settings.storage.processed_dir)
        # AQICN datasets cannot be archived in Hopsworks, so they always stay in CSV.
        primary = HopsworksStore(settings.hopsworks, settings.hopsworks_api_key, fallback=CSVStore(settings.storage.raw_dir))
        status_path = settings.project_root / "data" / "storage_status.json"
        return ResilientStore(primary, csv_fallback, status_path=status_path,
                              breaker=CircuitBreaker("hopsworks_feature_store", cooldown_seconds=1800))
    raise ConfigError(f"Unknown storage backend '{backend}' (use 'csv' or 'hopsworks')")


__all__ = ["DataStore", "CSVStore", "ResilientStore", "RoutedCSVStore", "get_store"]
