"""Mirror pending CSV rows into Hopsworks feature groups, retrying whatever failed before.

CSV stays the source of truth; this job only replicates it. Sync state lives in
`data/hopsworks_sync_state.json`: per dataset it stores the content hash of every row already
confirmed in Hopsworks. A row is (re)uploaded when its hash is new — so updated CSV rows are
pushed again and Hopsworks upserts them on the primary key — and rows from failed batches keep
their old state, so they are retried on the next run. State is saved after every successful
batch, so a killed run loses at most one batch of progress.

Run:  python -m agentweather.pipelines.hopsworks_sync [--datasets a b] [--batch-size 2000] [--dry-run] [--no-models]
Needs HOPSWORKS_API_KEY. Exits non-zero if any batch failed (the state still records the
batches that did succeed). When Hopsworks cannot be reached at all the run logs the outage,
records it in the sync ledger and exits 0 — CSV remains the source of truth and there is
simply nothing to sync. Model-registry sync is REST-only and keeps working even while the
feature-store compute quota is frozen.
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


def _load_state(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"datasets": {}, "models": {}, "meta": {}}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {"datasets": {k: list(v) for k, v in raw.get("datasets", {}).items()},
                "models": raw.get("models", {}), "meta": raw.get("meta", {})}
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("sync state %s unreadable (%s); starting fresh — Hopsworks upserts make this safe", path, exc)
        return {"datasets": {}, "models": {}, "meta": {}}


def _save_state(path: Path, state: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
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
                 synced: set, state: Dict[str, Any], state_file: Path,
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
    state.setdefault("meta", {}).setdefault("pending_rows", {})[name] = int(len(pending_pos))
    logger.info("%s: %d rows in CSV, %d pending upload (%d already synced)", name, len(upload_df),
                len(pending_pos), len(upload_df) - len(pending_pos))
    if dry_run or len(pending_pos) == 0:
        return 0, 0

    datasets_state = state.setdefault("datasets", {})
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
        datasets_state[name] = sorted(synced)
        _save_state(state_file, state)                               # persist after every batch
        logger.info("%s: batch uploaded and verified (%d rows so far)", name, uploaded)
    return uploaded, failed


# ---------------- model registry sync ----------------

def _local_models(settings: Settings):
    """Yield (name, version, artifact_dir, metadata) for every locally registered model."""
    from agentweather.registry.local_registry import LocalModelRegistry
    from agentweather.registry.metadata import ModelMetadata, METADATA_FILE
    base = Path(settings.training.registry_dir)
    base = base if base.is_absolute() else settings.project_root / base
    reg = LocalModelRegistry(base)
    if not base.exists():
        return
    for name_dir in sorted(base.iterdir()):
        if not name_dir.is_dir():
            continue
        for v_dir in sorted(name_dir.glob("v*")):
            meta_file = v_dir / METADATA_FILE
            if not (v_dir.name[1:].isdigit() and meta_file.exists()):
                continue
            try:
                meta = ModelMetadata.from_json(meta_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("%s: unreadable metadata, skipped: %s", v_dir, exc)
                continue
            yield name_dir.name, int(v_dir.name[1:]), v_dir, meta


def _remote_equivalent(remote_reg, name: str, meta, remote_versions) -> Optional[int]:
    """Find a remote version that is the same model as this local one. Cheap check first:
    the registry's own training_metrics equal our validation_metrics (they are written from
    it at registration). Only if that is inconclusive do we download metadata.json — full
    artifact downloads are too slow to do speculatively for every version."""
    local_metrics = {k: float(v) for k, v in meta.validation_metrics.items()}
    for rv in remote_versions:
        rmetrics = {k: float(v) for k, v in (rv.metadata.validation_metrics or {}).items()}
        if rmetrics == local_metrics:
            return rv.version
    # metrics alone could collide in theory; confirm with the stored metadata.json
    for rv in remote_versions:
        try:
            rmeta = remote_reg.load_metadata(name, rv.version)
        except Exception:
            continue
        if (rmeta.model_family == meta.model_family and rmeta.target_metric == meta.target_metric
                and sorted(rmeta.horizons) == sorted(meta.horizons)
                and all(abs(rmeta.validation_metrics.get(k, float("nan")) - v) < 1e-9
                        for k, v in meta.validation_metrics.items())):
            return rv.version
    return None


def sync_models(settings: Settings, state: Dict[str, Any], state_file: Path,
                dry_run: bool) -> Tuple[int, int]:
    """Push locally registered model versions that are missing from the Hopsworks registry.
    Returns (models_synced, failures)."""
    from agentweather.registry.hopsworks_registry import HopsworksModelRegistry
    remote_reg = HopsworksModelRegistry(settings.hopsworks, settings.hopsworks_api_key)
    model_state = state.setdefault("models", {})
    synced_count, failures = 0, 0
    for name, local_v, artifact_dir, meta in _local_models(settings) or []:
        entry = model_state.setdefault(name, {})
        known = entry.get(str(local_v))
        try:
            remote_versions = remote_reg.list_versions(name)
        except Exception as exc:
            failures += 1
            logger.error("models: cannot list '%s' in Hopsworks registry: %s", name, str(exc)[:200])
            break
        remote_nums = {m.version for m in remote_versions}
        if known is not None and int(known) in remote_nums:
            continue                                            # already synced and still present
        if known is not None:
            logger.warning("models: %s local v%d was synced as remote v%s but that version is gone; re-syncing",
                           name, local_v, known)
        # is an equivalent already there under another version?
        equiv = _remote_equivalent(remote_reg, name, meta, remote_versions)
        if equiv is not None:
            entry[str(local_v)] = equiv
            _save_state(state_file, state)
            logger.info("models: %s local v%d already in Hopsworks as v%d (no upload needed)", name, local_v, equiv)
            continue
        if dry_run:
            logger.info("models: [dry-run] would register %s local v%d", name, local_v)
            continue
        try:
            registered = remote_reg.register(name, artifact_dir, meta)
        except Exception as exc:
            failures += 1
            logger.error("models: registering %s local v%d failed: %s", name, local_v, str(exc)[:300])
            continue
        entry[str(local_v)] = registered.version
        synced_count += 1
        _save_state(state_file, state)                           # persist after every model
        logger.info("models: %s local v%d -> Hopsworks v%d", name, local_v, registered.version)
    return synced_count, failures


def probe_hopsworks(settings: Settings) -> Tuple[bool, str]:
    """Check real connectivity: login to the project, then best-effort list feature groups.
    Write capability is proven by the verified inserts each sync batch performs — a probe
    row would pollute the store, so none is written."""
    from agentweather.store.hopsworks_store import HopsworksStore
    try:
        store = HopsworksStore(settings.hopsworks, settings.hopsworks_api_key)
        fs = store.feature_store                                   # forces login
        groups = None
        for meth in ("list_feature_groups", "get_feature_groups"):
            fn = getattr(fs, meth, None)
            if fn is not None:
                try:
                    groups = fn()
                    break
                except Exception:
                    continue
        detail = f"connected, {len(groups)} feature group(s) visible" if groups is not None \
            else "connected (group listing unavailable)"
        return True, detail
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:200]}"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sync pending CSV rows and models to Hopsworks")
    parser.add_argument("--datasets", nargs="*", help="subset of dataset names (default: all mapped)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--dry-run", action="store_true", help="report pending rows without uploading")
    parser.add_argument("--no-models", action="store_true", help="skip model-registry sync")
    parser.add_argument("--no-probe", action="store_true", help="skip the connectivity probe")
    args = parser.parse_args(argv)

    settings = load_settings()
    setup_logging(settings.log_level, settings.project_root / "logs")
    state_file = _state_path(settings)
    state = _load_state(state_file)
    meta = state.setdefault("meta", {})

    # ---- availability probe ----
    store_ok, probe_msg = (True, "probe skipped") if args.no_probe else probe_hopsworks(settings)
    meta.update(last_probe_utc=pd.Timestamp.now(tz="UTC").isoformat(),
                hopsworks_available=store_ok, probe_detail=probe_msg[:300])
    _save_state(state_file, state)
    logger.info("hopsworks probe: %s (%s)", "OK" if store_ok else "UNAVAILABLE", probe_msg)

    total_up, total_failed = 0, 0
    if store_ok:
        from agentweather.store.hopsworks_store import HopsworksStore
        hw_store = HopsworksStore(settings.hopsworks, settings.hopsworks_api_key)
        for name, csv_dir, mapping in _iter_sources(settings, args.datasets):
            synced = set(state["datasets"].get(name, []))
            try:
                up, failed = sync_dataset(name, mapping, hw_store, CSVStore(csv_dir), synced, state,
                                          state_file, args.batch_size, args.dry_run)
            except Exception as exc:
                total_failed += 1
                logger.error("%s: sync aborted: %s", name, str(exc)[:300])
                continue
            total_up += up
            total_failed += failed
    else:
        logger.warning("hopsworks unreachable; dataset sync skipped (CSV remains source of truth)")

    model_synced = model_failures = 0
    if not args.no_models:
        try:
            model_synced, model_failures = sync_models(settings, state, state_file, args.dry_run)
        except Exception as exc:
            model_failures += 1
            logger.error("model sync aborted: %s", str(exc)[:300])

    meta.update(last_run_utc=pd.Timestamp.now(tz="UTC").isoformat(),
                last_run_uploaded=total_up, last_run_failures=total_failed + model_failures)
    _save_state(state_file, state)
    logger.info("sync done: %d row(s) uploaded, %d model(s) synced, %d failure(s)",
                total_up, model_synced, total_failed + model_failures)
    return 1 if (total_failed or model_failures) else 0


if __name__ == "__main__":
    sys.exit(main())
