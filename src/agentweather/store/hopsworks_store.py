"""Hopsworks Feature Store backend. Implements the same DataStore interface as CSVStore.

- Connects lazily (so the CSV backend never needs the `hopsworks` package) with retries.
- Phase 1 datasets are translated to canonical raw feature groups (see hopsworks_schema).
- AQICN datasets are never written to Hopsworks; they go to the `fallback` store (CSV) with a warning.
- Every write is checked: schema first, duplicates removed on the primary key, and after the insert the
  keys are read back from Hopsworks. A write that cannot be confirmed raises StorageError.
- The API key is read from HOPSWORKS_API_KEY and never logged.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Optional, Sequence

import pandas as pd

from agentweather.config.settings import HopsworksConfig
from agentweather.store.base import DataStore
from agentweather.store.hopsworks_schema import (
    BLOCKED_DATASETS, DATASET_MAPPINGS, DatasetMapping, validate_frame,
)
from agentweather.utils.exceptions import (
    ConfigError, HopsworksConnectionError, PolicyError, SchemaError, StorageError,
)
from agentweather.utils.logger import get_logger

logger = get_logger(__name__)

LoginFn = Callable[..., Any]


def connect_project(config: HopsworksConfig, api_key: Optional[str], login: Optional[LoginFn] = None,
                    sleep: Callable[[float], None] = time.sleep):
    """Log in to Hopsworks and return the project, retrying on transient failures."""
    if not api_key:
        raise ConfigError("HOPSWORKS_API_KEY is not set. Add it to your .env file.")
    if login is None:
        try:
            import hopsworks  # lazy import
        except ImportError as exc:
            raise StorageError("The 'hopsworks' package is not installed (pip install hopsworks).") from exc
        login = hopsworks.login
    last: Optional[Exception] = None
    for attempt in range(1, config.max_retries + 1):
        try:
            project = login(project=config.project, host=config.host, port=config.port, api_key_value=api_key)
            logger.info("Connected to Hopsworks project '%s' on %s", config.project, config.host)
            return project
        except Exception as exc:  # the hopsworks client raises assorted exception types
            last = exc
            logger.warning("Hopsworks login attempt %d/%d failed: %s", attempt, config.max_retries,
                           _scrub(str(exc), api_key))
            if attempt < config.max_retries:
                sleep(config.retry_wait_seconds * attempt)
    raise HopsworksConnectionError(
        f"Could not connect to Hopsworks project '{config.project}' at {config.host}: {_scrub(str(last), api_key)}"
    ) from None


def _scrub(text: str, secret: Optional[str]) -> str:
    return text.replace(secret, "***") if secret else text


class HopsworksStore(DataStore):
    def __init__(self, config: HopsworksConfig, api_key: Optional[str],
                 fallback: Optional[DataStore] = None, project: Any = None,
                 login: Optional[LoginFn] = None) -> None:
        self.config = config
        self._api_key = api_key
        self.fallback = fallback
        self._project = project
        self._login = login
        self._fs = None

    # ---- connection ----
    @property
    def feature_store(self):
        if self._fs is None:
            if self._project is None:
                self._project = connect_project(self.config, self._api_key, self._login)
            self._fs = self._project.get_feature_store()
        return self._fs

    @property
    def project(self):
        _ = self.feature_store
        return self._project

    def _feature_group(self, mapping: DatasetMapping):
        spec = mapping.spec
        try:
            return self.feature_store.get_or_create_feature_group(
                name=spec.name, version=self.config.feature_group_version,
                description=spec.description, primary_key=list(spec.primary_key),
                event_time=spec.event_time, online_enabled=False,
                # ICEBERG writes go through the REST/catalog path; DELTA would make
                # the python engine write via delta-rs/HDFS, which fails on Hopsworks Cloud.
                time_travel_format="ICEBERG",
            )
        except Exception as exc:
            raise StorageError(f"Could not get or create feature group '{spec.name}': "
                               f"{_scrub(str(exc), self._api_key)}") from exc

    def _route(self, dataset: str) -> Optional[DatasetMapping]:
        """The mapping for this dataset, or None when it must go to the fallback store."""
        if dataset in BLOCKED_DATASETS:
            if self.fallback is None:
                raise PolicyError(f"'{dataset}' (AQICN) is not archived in Hopsworks: AQICN terms do not "
                                  "permit it without explicit permission.")
            logger.warning("%s is AQICN data: NOT sent to Hopsworks, using the fallback store instead", dataset)
            return None
        mapping = DATASET_MAPPINGS.get(dataset)
        if mapping is None:
            if self.fallback is None:
                raise ConfigError(f"No Hopsworks feature group is defined for dataset '{dataset}'")
            logger.info("%s has no Hopsworks feature group: using the fallback store", dataset)
            return None
        return mapping

    # ---- DataStore interface ----
    def exists(self, dataset: str) -> bool:
        mapping = self._route(dataset)
        if mapping is None:
            return self.fallback.exists(dataset)
        try:
            fg = self.feature_store.get_feature_group(mapping.spec.name, version=self.config.feature_group_version)
        except Exception:
            return False
        return fg is not None

    def load(self, dataset: str) -> pd.DataFrame:
        mapping = self._route(dataset)
        if mapping is None:
            return self.fallback.load(dataset)
        if not self.exists(dataset):
            return pd.DataFrame()
        fg = self._feature_group(mapping)
        try:
            df = fg.read()
        except Exception as exc:
            raise StorageError(f"Reading '{mapping.spec.name}' failed: {_scrub(str(exc), self._api_key)}") from exc
        if df is None or df.empty:
            return pd.DataFrame()
        return mapping.from_fg(df)

    def save(self, dataset: str, df: pd.DataFrame, key_columns: Sequence[str]) -> int:
        mapping = self._route(dataset)
        if mapping is None:
            return self.fallback.save(dataset, df, key_columns)
        if df is None or df.empty:
            logger.info("%s: nothing to save", dataset)
            return 0
        spec = mapping.spec
        frame = mapping.to_fg(df)
        validate_frame(frame, spec)                                    # 1. schema
        if spec.kind == "raw":
            # an all-missing string column would infer as Arrow `null` (rejected) and pandas
            # "string" dtype breaks the hsfs validator, so store "" — the column keeps its
            # string type and later writes with real values still fit the same schema.
            for col, kind in spec.columns.items():
                if kind == "string" and frame[col].isna().all():
                    frame[col] = ""
        frame = _avro_safe(frame)
        frame = frame.drop_duplicates(subset=list(spec.primary_key), keep="last").reset_index(drop=True)  # 2. no dupes

        fg = self._feature_group(mapping)
        self._check_against_existing_schema(fg, frame, spec.name)
        keys = list(spec.primary_key)
        try:
            existing = fg.select(keys).read()
        except Exception:
            existing = pd.DataFrame(columns=keys)                      # brand-new group has nothing to read
        new_rows = len(frame) - _count_matches(frame, existing, keys)

        try:
            fg.insert(frame, write_options={"wait_for_job": True})     # 3. upsert on the primary key
        except Exception as exc:
            raise StorageError(f"Insert into '{spec.name}' failed: {_scrub(str(exc), self._api_key)}") from exc

        self._verify(fg, frame, keys, spec.name)                       # 4. read back and confirm
        logger.info("%s -> %s: %d row(s) written (%d new), verified in Hopsworks", dataset, spec.name,
                    len(frame), new_rows)
        return new_rows

    # ---- helpers ----
    @staticmethod
    def _check_against_existing_schema(fg, frame: pd.DataFrame, name: str) -> None:
        features = getattr(fg, "features", None)
        if not features:
            return                                                     # new group: schema comes from this frame
        existing = {f.name for f in features}
        incoming = set(frame.columns)
        if existing != incoming:
            raise SchemaError(f"{name}: columns differ from the existing feature group. "
                              f"Only in data: {sorted(incoming - existing)}; "
                              f"only in Hopsworks: {sorted(existing - incoming)}. "
                              "Create a new feature_group_version to change the schema.")

    @staticmethod
    def _verify(fg, frame: pd.DataFrame, keys: Sequence[str], name: str) -> None:
        try:
            stored = fg.select(list(keys)).read()
        except Exception as exc:
            raise StorageError(f"{name}: could not read back to verify the write: {exc}") from exc
        missing = len(frame) - _count_matches(frame, stored, list(keys))
        if missing:
            raise StorageError(f"{name}: {missing} inserted row(s) were not found in Hopsworks after the write")


def _avro_safe(frame: pd.DataFrame) -> pd.DataFrame:
    """Object-dtype NaN becomes None so fastavro writes JSON null instead of float NaN
    (which fails union validation like ['null', 'string']). A column that is entirely
    missing would still infer as Arrow `null` — Hopsworks rejects that — so it is
    cast to float (double) instead."""
    frame = frame.copy()
    for col in frame.columns:
        if frame[col].dtype == object:
            if frame[col].isna().all():
                frame[col] = frame[col].astype(float)
            else:
                frame[col] = frame[col].where(frame[col].notna(), None)
    return frame


def _count_matches(frame: pd.DataFrame, other: pd.DataFrame, keys: Sequence[str]) -> int:
    """How many rows of `frame` have their primary key in `other`."""
    if other is None or other.empty:
        return 0
    def norm(d: pd.DataFrame) -> pd.Series:
        parts = []
        for k in keys:
            col = d[k]
            if pd.api.types.is_datetime64_any_dtype(col):
                col = pd.to_datetime(col, utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S")
            parts.append(col.astype(str))
        out = parts[0]
        for p in parts[1:]:
            out = out + "|" + p
        return out
    return int(norm(frame).isin(set(norm(other))).sum())
