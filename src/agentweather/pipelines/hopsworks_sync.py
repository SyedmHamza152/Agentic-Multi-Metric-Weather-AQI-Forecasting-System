"""Mirror pending CSV rows into Hopsworks feature groups, retrying whatever failed before.

CSV stays the source of truth; this job only replicates it. Sync state lives in
`data/hopsworks_sync_state.json`: per dataset it stores the content hash of every row already
confirmed in Hopsworks. A row is (re)uploaded when its hash is new — so updated CSV rows are
pushed again and Hopsworks upserts them on the primary key — and rows from failed batches keep
their old state, so they are retried on the next run. State is saved after every successful
batch, so a killed run loses at most one batch of progress.

Run:  python -m agentweather.pipelines.hopsworks_sync [--datasets a b] [--batch-size 2000] [--dry-run]
Needs HOPSWORKS_API_KEY. Exits non-zero if any batch failed (the state still records the
batches that did succeed).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from agentweather.config.settings import Settings, load_settings
from agentweather.store import CSVStore
from agentweather.store.hopsworks_schema import BLOCKED_DATASETS, DATASET_MAPPINGS, DatasetMapping
from agentweather.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)

STATE_FILE = "hopsworks_sync_state.json"
DEFAULT_BATCH_SIZE = 2000


def _state_path(settings: Settings) -> Path:
    return settings.project_root / "data" / STATE_FILE


def _load_state(path: Path) -> Dict[str, List[str]]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {k: list(v) for k, v in raw.get("datasets", {}).items()}
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("sync state %s unreadable (%s); starting fresh — Hopsworks upserts make this safe", path, exc)
        return {}


def _save_state(path: Path, state: Dict[str, List[str]]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"datasets": state}, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _iter_sources(settings: Settings, datasets: Optional[Iterable[str]] = None):
    """Yield (dataset, csv_dir, mapping) for every mapped dataset whose CSV exists."""
    wanted = set(datasets) if datasets else None
    for name, mapping in DATASET_MAPPINGS.items():
        if name in BLOCKED_DATASETS or (wanted and name not in wanted):
            continue
        directory = settings.storage.raw_dir if mapping.spec.kind == "raw" else settings.storage.processed_dir
        if not (Path(directory) / f"{name}.csv").exists():
            logger.info("%s: no CSV in %s, skipping", name, directory)
            continue
        yield name, Path(directory), mapping


def _prepare_features_frame(df: pd.DataFrame, mapping: DatasetMapping) -> pd.DataFrame:
    """Make a processed CSV frame acceptable to the feature store: timezone-aware event
    time/keys and numeric dtypes (a CSV reload turns everything into strings/objects)."""
    spec = mapping.spec
    out = df.copy()
    for col in (*spec.primary_key, spec.event_time):
        if col in out.columns and out[col].dtype == object:
            try:
                out[col] = pd.to_datetime(out[col], utc=True)
            except (ValueError, TypeError):
                pass                                            # e.g. 'city', 'metric': not a timestamp
    for col in out.columns:
        if out[col].dtype == object:
            nonnull = out[col].dropna()
            if nonnull.empty:
                continue
            try:
                conv = pd.to_numeric(out[col], errors="coerce")
            except (ValueError, TypeError):
                continue
            # convert only if every value that was present still parses (no silent NaN-ing)
            if bool((conv.notna().to_numpy() == out[col].notna().to_numpy()).all()):
                out[col] = conv.astype(float)
    return out


def _canonical_frame(df: pd.DataFrame, mapping: DatasetMapping) -> pd.DataFrame:
    """The frame exactly as HopsworksStore.save() would send it (minus dedup)."""
    frame = mapping.to_fg(df.copy())
    spec = mapping.spec
    if spec.kind == "raw":
        for col, kind in spec.columns.items():
            if kind == "string" and frame[col].isna().all():
                frame[col] = ""
    from agentweather.store.hopsworks_store import _avro_safe
    return _avro_safe(frame)


def _hash_frame(canonical: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(canonical, index=False).map(lambda v: f"{v:016x}")


def sync_dataset(name: str, mapping: DatasetMapping, hw_store, csv_store: CSVStore,
                 synced: set, state: Dict[str, List[str]], state_file: Path,
                 batch_size: int, dry_run: bool) -> Tuple[int, int]:
    """Upload pending rows of one dataset. Returns (uploaded_rows, failed_batches)."""
    df = csv_store.load(name)
    if df.empty:
        logger.info("%s: CSV is empty, nothing to sync", name)
        return 0, 0
    spec = mapping.spec
    upload_df = df if spec.kind == "raw" else _prepare_features_frame(df, mapping)
    canonical = _canonical_frame(upload_df, mapping)

    # rows with a missing primary key can never be written; drop them loudly instead of
    # letting them poison every batch (checked on the canonical frame: raw CSVs have no 'source')
    key_cols = list(spec.primary_key)
    bad = canonical[key_cols].isna().any(axis=1)
    if bad.any():
        logger.warning("%s: dropping %d row(s) with missing primary key %s", name, int(bad.sum()), key_cols)
        keep = ~bad.to_numpy()
        upload_df, canonical = upload_df.loc[keep].reset_index(drop=True), canonical.loc[keep].reset_index(drop=True)
    if upload_df.empty:
        return 0, 0

    hashes = _hash_frame(canonical)
    pending_pos = np.nonzero((~hashes.isin(synced)).to_numpy())[0]
    logger.info("%s: %d rows in CSV, %d pending upload (%d already synced)", name, len(upload_df),
                len(pending_pos), len(upload_df) - len(pending_pos))
    if dry_run or len(pending_pos) == 0:
        return 0, 0

    hash_list = hashes.tolist()
    uploaded, failed = 0, 0
    for start in range(0, len(pending_pos), batch_size):
        pos = pending_pos[start:start + batch_size]
        chunk = upload_df.iloc[pos]
        try:
            hw_store.save(name, chunk, spec.primary_key)
        except Exception as exc:                                   # StorageError and friends
            failed += 1
            logger.error("%s: batch of %d rows failed, kept pending for next run: %s",
                         name, len(chunk), str(exc)[:300])
            continue
        uploaded += len(chunk)
        synced.update(hash_list[i] for i in pos)
        state[name] = sorted(synced)
        _save_state(state_file, state)                             # persist after every batch
        logger.info("%s: batch uploaded and verified (%d rows so far)", name, uploaded)
    return uploaded, failed


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sync pending CSV rows to Hopsworks feature groups")
    parser.add_argument("--datasets", nargs="*", help="subset of dataset names (default: all mapped)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--dry-run", action="store_true", help="report pending rows without uploading")
    args = parser.parse_args(argv)

    settings = load_settings()
    setup_logging(settings.log_level, settings.project_root / "logs")
    state_file = _state_path(settings)
    state = _load_state(state_file)

    from agentweather.store.hopsworks_store import HopsworksStore
    hw_store = HopsworksStore(settings.hopsworks, settings.hopsworks_api_key)

    total_up, total_failed = 0, 0
    for name, csv_dir, mapping in _iter_sources(settings, args.datasets):
        synced = set(state.get(name, []))
        try:
            up, failed = sync_dataset(name, mapping, hw_store, CSVStore(csv_dir), synced, state,
                                      state_file, args.batch_size, args.dry_run)
        except Exception as exc:
            total_failed += 1
            logger.error("%s: sync aborted: %s", name, str(exc)[:300])
            continue
        total_up += up
        total_failed += failed

    if not args.dry_run:
        _save_state(state_file, state)
    logger.info("sync done: %d row(s) uploaded, %d failed batch(es)/dataset(s)", total_up, total_failed)
    return 1 if total_failed else 0


if __name__ == "__main__":
    sys.exit(main())
