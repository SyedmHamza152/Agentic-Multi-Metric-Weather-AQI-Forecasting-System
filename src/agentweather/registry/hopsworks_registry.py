"""Hopsworks Model Registry wrapper: register, list, pick the best, download.

Metrics go into the registry's own `training_metrics` field (so Hopsworks can rank versions); the full
metadata (feature schema, horizons, config, timestamps) is saved next to the artifacts as model_metadata.json.
Registration is verified by listing the registry afterwards. Phase 3 does the actual training.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Union

from agentweather.config.settings import HopsworksConfig
from agentweather.registry.local_registry import ModelRegistry, RegisteredModel
from agentweather.registry.metadata import METADATA_FILE, ModelMetadata
from agentweather.store.hopsworks_store import connect_project
from agentweather.utils.exceptions import StorageError
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)


class HopsworksModelRegistry(ModelRegistry):
    def __init__(self, config: HopsworksConfig, api_key: Optional[str], project: Any = None) -> None:
        self.config, self._api_key, self._project, self._mr = config, api_key, project, None

    @property
    def registry(self):
        if self._mr is None:
            if self._project is None:
                self._project = connect_project(self.config, self._api_key)
            self._mr = self._project.get_model_registry()
        return self._mr

    def register(self, name: str, artifact_dir: Union[str, Path], metadata: ModelMetadata) -> RegisteredModel:
        metadata.validate()
        src = Path(artifact_dir)
        if not src.is_dir():
            raise StorageError(f"artifact_dir does not exist: {src}")
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "model"
            shutil.copytree(src, staged)
            (staged / METADATA_FILE).write_text(metadata.to_json())
            from agentweather.registry.checksum import write_manifest
            write_manifest(staged)
            try:
                model = self.registry.python.create_model(
                    name=name, metrics=dict(metadata.validation_metrics),
                    description=f"{metadata.model_family} model for {metadata.target_metric} "
                                f"({len(metadata.horizons)} horizons)",
                )
                model = model.save(str(staged))
            except Exception as exc:
                raise StorageError(f"Registering '{name}' in Hopsworks failed: {exc}") from exc
        version = int(model.version)
        if not any(m.version == version for m in self.list_versions(name)):   # verify, do not assume
            raise StorageError(f"{name} v{version} was saved but is not listed in the registry")
        logger.info("Registered %s v%d in Hopsworks", name, version)
        return RegisteredModel(name, version, metadata, f"hopsworks://{name}/{version}")

    def list_versions(self, name: str) -> List[RegisteredModel]:
        try:
            models = self.registry.get_models(name) or []
        except Exception as exc:
            if "not found" in str(exc).lower() or "404" in str(exc):
                return []
            raise StorageError(f"Listing models '{name}' failed: {exc}") from exc
        out = []
        for m in models:
            metrics = {k: float(v) for k, v in (getattr(m, "training_metrics", None) or {}).items()}
            meta = ModelMetadata(model_name=name, target_metric="", model_family="", horizons=[1],
                                 feature_columns=[], feature_schema={}, validation_metrics=metrics)
            out.append(RegisteredModel(name, int(m.version), meta, f"hopsworks://{name}/{m.version}"))
        return sorted(out, key=lambda r: r.version)

    def download(self, name: str, version: int, target_dir: Union[str, Path, None] = None) -> Path:
        try:
            model = self.registry.get_model(name, version=version)
            path = Path(model.download())
        except Exception as exc:
            raise StorageError(f"Downloading {name} v{version} failed: {exc}") from exc
        if target_dir is not None:
            shutil.copytree(path, Path(target_dir), dirs_exist_ok=True)
            return Path(target_dir)
        return path

    def load_metadata(self, name: str, version: int) -> ModelMetadata:
        return ModelMetadata.from_json((self.download(name, version) / METADATA_FILE).read_text())
