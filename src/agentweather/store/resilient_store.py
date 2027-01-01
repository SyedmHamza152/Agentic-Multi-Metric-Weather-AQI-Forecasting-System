"""Resilient DataStore: Hopsworks preferred, CSV always written, automatic failover.

Write path  (save): the CSV fallback is written FIRST — it is the permanent local copy and
the source of truth for backups and the Hopsworks sync job — then the Hopsworks primary is
attempted best-effort. A primary failure never loses the row and never raises.

Read path   (load): the CSV fallback is the system of record and is always freshest, so it
is preferred; the primary is only consulted when the fallback is empty (disaster recovery
when local CSVs are lost). exists() ORs both.

A CircuitBreaker throttles primary attempts while Hopsworks is down (frozen quota,
network outage), so a dead backend costs one failed probe per cooldown window, not one
per row. Every state change is persisted to a small JSON status file for the dashboard.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import pandas as pd

from agentweather.store.base import DataStore
from agentweather.store.csv_store import CSVStore
from agentweather.store.hopsworks_schema import DATASET_MAPPINGS
from agentweather.utils.breaker import CircuitBreaker
from agentweather.utils.logger import get_logger
from agentweather.utils.status_file import write_status

logger = get_logger(__name__)


class RoutedCSVStore(DataStore):
    """CSVStore that picks raw_dir vs processed_dir by the dataset's feature-group kind.

    Raw datasets (openmeteo_weather, openaq_air, ...) live in data/raw; processed datasets
    (cleaned_*, forecast_training_targets, agentweather_forecasts, ...) live in data/processed.
    Unknown datasets go to raw_dir, matching historical behaviour.
    """

    def __init__(self, raw_dir: Union[str, Path], processed_dir: Union[str, Path]) -> None:
        self.raw = CSVStore(raw_dir)
        self.processed = CSVStore(processed_dir)

    def _store(self, dataset: str) -> CSVStore:
        mapping = DATASET_MAPPINGS.get(dataset)
        if mapping is not None and mapping.spec.kind != "raw":
            return self.processed
        return self.raw

    def save(self, dataset: str, df: pd.DataFrame, key_columns: Sequence[str]) -> int:
        return self._store(dataset).save(dataset, df, key_columns)

    def load(self, dataset: str) -> pd.DataFrame:
        return self._store(dataset).load(dataset)

    def exists(self, dataset: str) -> bool:
        return self._store(dataset).exists(dataset)


_UNSET = object()


class ResilientStore(DataStore):
    """DataStore that never lets a Hopsworks outage stop local ingestion or inference."""

    def __init__(self, primary: DataStore, fallback: DataStore, status_path=None,
                 breaker: Optional[CircuitBreaker] = None,
                 clock: Any = time.time) -> None:
        self.primary = primary
        self.fallback = fallback
        self.status_path = Path(status_path) if status_path else None
        self.breaker = breaker or CircuitBreaker("hopsworks_feature_store", cooldown_seconds=1800)
        self._clock = clock
        self._status: Dict[str, Any] = {"preferred": "hopsworks", "active": "csv",
                                      "hopsworks_ok": None, "last_error": "", "updated_at": None}

    # ---- status reporting ----
    def _record(self, hopsworks_ok: Optional[bool], error: str = "") -> None:
        self._status.update(hopsworks_ok=hopsworks_ok, last_error=error,
                            updated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._clock())))
        if self.status_path is not None:
            try:
                write_status(self.status_path, {"storage": self._status, "breaker": self.breaker.status()})
            except OSError:
                pass

    def status(self) -> Dict[str, Any]:
        return dict(self._status)

    # ---- primary access through the breaker ----
    def _primary(self, op: str, *args, **kwargs):
        """Run a primary-store call if the breaker allows; _UNSET on skip/failure."""
        if not self.breaker.allow():
            return _UNSET
        try:
            result = getattr(self.primary, op)(*args, **kwargs)
        except Exception as exc:
            self.breaker.failure(f"{type(exc).__name__}: {str(exc)[:200]}")
            self._record(False, f"{type(exc).__name__}: {str(exc)[:200]}")
            logger.warning("Hopsworks %s failed (%s); using CSV fallback (breaker open %ds)",
                           op, type(exc).__name__, int(self.breaker.cooldown_seconds))
            return _UNSET
        self.breaker.success()
        self._record(True)
        return result

    # ---- DataStore interface ----
    def save(self, dataset: str, df: pd.DataFrame, key_columns: Sequence[str]) -> int:
        # CSV first: it is the permanent local copy and must survive even if the process
        # dies during the (slow) Hopsworks write.
        added = self.fallback.save(dataset, df, key_columns)
        self._primary("save", dataset, df, key_columns)
        return added

    def load(self, dataset: str) -> pd.DataFrame:
        local = self.fallback.load(dataset)
        if local is not None and not local.empty:
            return local
        remote = self._primary("load", dataset)
        if remote is not _UNSET and remote is not None and not remote.empty:
            logger.info("%s: served from Hopsworks (CSV fallback was empty)", dataset)
            return remote
        return local if local is not None else pd.DataFrame()

    def exists(self, dataset: str) -> bool:
        if self.fallback.exists(dataset):
            return True
        remote = self._primary("exists", dataset)
        return bool(remote) if remote is not _UNSET else False
