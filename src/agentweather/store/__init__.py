"""Storage layer. The rest of the code only talks to the DataStore interface."""
from agentweather.config.settings import Settings
from agentweather.store.base import DataStore
from agentweather.store.csv_store import CSVStore
from agentweather.utils.exceptions import ConfigError


def get_store(settings: Settings) -> DataStore:
    """Return the storage backend chosen in settings.yaml (storage.backend)."""
    backend = settings.storage.backend
    if backend == "csv":
        return CSVStore(settings.storage.raw_dir)
    if backend == "hopsworks":
        from agentweather.store.hopsworks_store import HopsworksStore  # lazy: CSV users need no hopsworks package
        # AQICN datasets cannot be archived in Hopsworks, so they stay in the CSV store.
        return HopsworksStore(settings.hopsworks, settings.hopsworks_api_key,
                              fallback=CSVStore(settings.storage.raw_dir))
    raise ConfigError(f"Unknown storage backend '{backend}' (use 'csv' or 'hopsworks')")


__all__ = ["DataStore", "CSVStore", "get_store"]
