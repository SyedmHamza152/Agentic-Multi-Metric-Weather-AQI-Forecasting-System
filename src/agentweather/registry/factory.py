"""Pick the model registry named in settings (training.registry_backend)."""
from __future__ import annotations

from agentweather.config.settings import Settings
from agentweather.registry.local_registry import LocalModelRegistry, ModelRegistry
from agentweather.utils.exceptions import ConfigError


def get_registry(settings: Settings) -> ModelRegistry:
    backend = settings.training.registry_backend
    if backend == "local":
        path = settings.training.registry_dir
        from pathlib import Path
        return LocalModelRegistry(Path(path) if Path(path).is_absolute() else settings.project_root / path)
    if backend == "hopsworks":
        from agentweather.registry.hopsworks_registry import HopsworksModelRegistry
        return HopsworksModelRegistry(settings.hopsworks, settings.hopsworks_api_key)
    raise ConfigError(f"Unknown registry backend '{backend}' (use 'local' or 'hopsworks')")
