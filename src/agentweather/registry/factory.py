"""Pick the model registry named in settings (training.registry_backend)."""
from __future__ import annotations

from pathlib import Path

from agentweather.config.settings import Settings
from agentweather.registry.local_registry import LocalModelRegistry, ModelRegistry
from agentweather.registry.resilient_registry import ResilientRegistry
from agentweather.utils.breaker import CircuitBreaker
from agentweather.utils.exceptions import ConfigError


def _local_registry(settings: Settings) -> LocalModelRegistry:
    path = settings.training.registry_dir
    return LocalModelRegistry(Path(path) if Path(path).is_absolute() else settings.project_root / path)


def get_registry(settings: Settings) -> ModelRegistry:
    backend = settings.training.registry_backend
    if backend == "local":
        return _local_registry(settings)
    if backend == "hopsworks":
        from agentweather.registry.hopsworks_registry import HopsworksModelRegistry
        primary = HopsworksModelRegistry(settings.hopsworks, settings.hopsworks_api_key)
        status_path = settings.project_root / "data" / "registry_status.json"
        # Local registry is the permanent fallback AND the system of record for new registrations.
        return ResilientRegistry(primary, _local_registry(settings), status_path=status_path,
                                 breaker=CircuitBreaker("hopsworks_model_registry", cooldown_seconds=1800))
    raise ConfigError(f"Unknown registry backend '{backend}' (use 'local' or 'hopsworks')")
