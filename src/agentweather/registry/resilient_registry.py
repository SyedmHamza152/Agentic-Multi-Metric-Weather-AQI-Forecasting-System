"""Resilient ModelRegistry: Hopsworks preferred, LocalModelRegistry as permanent fallback.

- list_versions merges both registries (deduplicated by version; the remote entry wins when
  both exist) so models registered during an outage remain visible.
- download tries the remote first, then local; a failed checksum manifest on one backend
  falls through to the other, and finally to the newest local version (last-known-good)
  with a loud warning — inference must not stop because a version number diverged.
- register always writes the local registry (system of record), then attempts the remote;
  a remote failure is recorded for the recovery sync, never raised.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from agentweather.registry.checksum import manifest_status
from agentweather.registry.local_registry import ModelRegistry, RegisteredModel
from agentweather.registry.metadata import METADATA_FILE, ModelMetadata
from agentweather.utils.breaker import CircuitBreaker
from agentweather.utils.exceptions import StorageError
from agentweather.utils.logger import get_logger
from agentweather.utils.status_file import write_status

logger = get_logger(__name__)


class ResilientRegistry(ModelRegistry):
    def __init__(self, primary: ModelRegistry, fallback: ModelRegistry, status_path=None,
                 breaker: Optional[CircuitBreaker] = None,
                 clock: Any = time.time) -> None:
        self.primary = primary
        self.fallback = fallback
        self.status_path = Path(status_path) if status_path else None
        self.breaker = breaker or CircuitBreaker("hopsworks_model_registry", cooldown_seconds=1800)
        self._clock = clock
        self._status: Dict[str, Any] = {"preferred": "hopsworks", "active": "local",
                                      "hopsworks_ok": None, "last_error": "", "updated_at": None}

    # ---- status ----
    def _record(self, hopsworks_ok: Optional[bool], error: str = "") -> None:
        self._status.update(hopsworks_ok=hopsworks_ok, last_error=error,
                            updated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._clock())))
        if self.status_path is not None:
            try:
                write_status(self.status_path, {"registry": self._status, "breaker": self.breaker.status()})
            except OSError:
                pass

    def status(self) -> Dict[str, Any]:
        return dict(self._status)

    def _primary(self, op: str, *args, **kwargs):
        if not self.breaker.allow():
            return None, "breaker_open"
        try:
            result = getattr(self.primary, op)(*args, **kwargs)
        except Exception as exc:
            self.breaker.failure(f"{type(exc).__name__}: {str(exc)[:200]}")
            self._record(False, f"{type(exc).__name__}: {str(exc)[:200]}")
            logger.warning("Hopsworks registry %s failed (%s); using local registry", op, type(exc).__name__)
            return None, "error"
        self.breaker.success()
        self._record(True)
        return result, "ok"

    # ---- listing: union of both backends ----
    def list_versions(self, name: str) -> List[RegisteredModel]:
        merged: Dict[int, RegisteredModel] = {}
        for m in self.fallback.list_versions(name):
            merged[m.version] = m
        remote, _ = self._primary("list_versions", name)
        if remote is not None:
            for m in remote:
                merged[m.version] = m                    # remote wins on version ties
        return sorted(merged.values(), key=lambda m: m.version)

    # ---- download with checksum verification and last-known-good ----
    def download(self, name: str, version: int, target_dir: Union[str, Path, None] = None) -> Path:
        errors = []
        for source, reg in (("hopsworks", self.primary), ("local", self.fallback)):
            if source == "hopsworks" and not self.breaker.allow():
                continue
            try:
                path = reg.download(name, version, target_dir)
            except Exception as exc:
                errors.append(f"{source}: {type(exc).__name__}: {str(exc)[:120]}")
                if source == "hopsworks":
                    self.breaker.failure(f"{type(exc).__name__}: {str(exc)[:200]}")
                    self._record(False, f"{type(exc).__name__}: {str(exc)[:200]}")
                continue
            if source == "hopsworks":
                self.breaker.success()
                self._record(True)
            status = manifest_status(path)
            if status in ("mismatch", "corrupt"):
                errors.append(f"{source}: checksum manifest {status}")
                logger.warning("%s v%d from %s failed checksum verification (%s)", name, version, source, status)
                continue
            if status == "missing":
                logger.warning("%s v%d from %s has no checksum manifest (legacy artifact)", name, version, source)
            return Path(path)
        # last-known-good: newest local version (versions can diverge between backends)
        local_versions = self.fallback.list_versions(name)
        if local_versions:
            latest = max(local_versions, key=lambda m: m.version)
            path = self.fallback.download(name, latest.version, target_dir)
            if manifest_status(path) == "ok":
                logger.warning("%s v%d unavailable (%s); serving last-known-good local v%d",
                               name, version, "; ".join(errors), latest.version)
                return Path(path)
        raise StorageError(f"{name} v{version} could not be downloaded from any registry: "
                           + "; ".join(errors))

    # ---- register: local first (system of record), remote best-effort ----
    def register(self, name: str, artifact_dir: Union[str, Path], metadata: ModelMetadata) -> RegisteredModel:
        local = self.fallback.register(name, artifact_dir, metadata)   # writes its own checksum manifest
        remote, state = self._primary("register", name, artifact_dir, metadata)
        if remote is not None:
            # keep the remote version visible locally so downloads line up after recovery
            return remote
        logger.warning("%s v%d registered locally only; Hopsworks sync will push it on recovery",
                       name, local.version)
        return local
