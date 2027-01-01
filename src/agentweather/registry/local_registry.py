"""File-based model registry (models/registry/<name>/v<N>/). Same interface as the Hopsworks one,
used as the fallback when Hopsworks is unavailable and in tests."""
from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

from agentweather.registry.metadata import METADATA_FILE, ModelMetadata
from agentweather.utils.exceptions import AgentWeatherError
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class RegisteredModel:
    name: str
    version: int
    metadata: ModelMetadata
    location: str


class ModelRegistry(ABC):
    @abstractmethod
    def register(self, name: str, artifact_dir: Union[str, Path], metadata: ModelMetadata) -> RegisteredModel: ...

    @abstractmethod
    def list_versions(self, name: str) -> List[RegisteredModel]: ...

    @abstractmethod
    def download(self, name: str, version: int, target_dir: Union[str, Path, None] = None) -> Path:
        """Return a local directory containing the model artifacts."""

    def get_best(self, name: str, metric: str, direction: str = "min") -> Optional[RegisteredModel]:
        """Version with the best VALIDATION `metric` (direction "min" or "max"); None if nothing qualifies."""
        if direction not in ("min", "max"):
            raise AgentWeatherError("direction must be 'min' or 'max'")
        scored = [m for m in self.list_versions(name) if metric in m.metadata.validation_metrics]
        if not scored:
            return None
        pick = min if direction == "min" else max
        return pick(scored, key=lambda m: m.metadata.validation_metrics[metric])

    def get_latest(self, name: str) -> Optional[RegisteredModel]:
        versions = self.list_versions(name)
        return max(versions, key=lambda m: m.version) if versions else None


class LocalModelRegistry(ModelRegistry):
    def __init__(self, base_dir: Union[str, Path]) -> None:
        self.base_dir = Path(base_dir)

    def _model_dir(self, name: str) -> Path:
        return self.base_dir / name

    def list_versions(self, name: str) -> List[RegisteredModel]:
        out = []
        for d in sorted(self._model_dir(name).glob("v*")) if self._model_dir(name).exists() else []:
            meta_file = d / METADATA_FILE
            if d.name[1:].isdigit() and meta_file.exists():
                out.append(RegisteredModel(name, int(d.name[1:]),
                                           ModelMetadata.from_json(meta_file.read_text()), str(d)))
        return sorted(out, key=lambda m: m.version)

    def register(self, name: str, artifact_dir: Union[str, Path], metadata: ModelMetadata) -> RegisteredModel:
        src = Path(artifact_dir)
        if not src.is_dir():
            raise AgentWeatherError(f"artifact_dir does not exist: {src}")
        metadata.validate()
        latest = self.get_latest(name)
        version = (latest.version + 1) if latest else 1
        dest = self._model_dir(name) / f"v{version}"
        shutil.copytree(src, dest)
        (dest / METADATA_FILE).write_text(metadata.to_json())
        from agentweather.registry.checksum import write_manifest
        write_manifest(dest)
        logger.info("Registered %s v%d locally at %s", name, version, dest)
        return RegisteredModel(name, version, metadata, str(dest))

    def download(self, name: str, version: int, target_dir: Union[str, Path, None] = None) -> Path:
        src = self._model_dir(name) / f"v{version}"
        if not src.exists():
            raise AgentWeatherError(f"{name} v{version} is not registered")
        if target_dir is None:
            return src
        shutil.copytree(src, Path(target_dir), dirs_exist_ok=True)
        return Path(target_dir)
