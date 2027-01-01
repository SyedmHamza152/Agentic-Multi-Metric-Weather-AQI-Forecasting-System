"""Backup export: copy the durable local state into one directory with a checksum manifest.

    python -m agentweather.pipelines.backup --out backup_export
    python -m agentweather.pipelines.backup --verify backup_export

What is exported (never .env or any secret):
  - data/raw/*.csv, data/processed/*.csv      (system of record for all datasets)
  - data/ledger/*.db                          (forecast/alert/report/drift/LLM history)
  - data/hopsworks_sync_state.json            (sync progress, so recovery resumes correctly)
  - models/registry/**                        (serialized model artifacts + metadata + manifests)
  - reports/**, config/settings.yaml          (results and configuration)

manifest.json records sha256, bytes, row count and columns for every CSV, plus file hashes
for everything else. `--verify` re-hashes an export and reports mismatches — used by tests and
before uploading a snapshot to a GitHub Release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from agentweather.config.settings import Settings, load_settings
from agentweather.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)

MANIFEST_NAME = "backup_manifest.json"

# (source-relative-to-project-root, include-glob-or-dir)
EXPORT_ROOTS = [
    ("data/raw", "*.csv"),
    ("data/processed", "*.csv"),
    ("data/ledger", "*.db"),
    ("models/registry", "*"),
    ("reports", "*"),
    ("config", "settings.yaml"),
]
ALWAYS_FILES = ["data/hopsworks_sync_state.json"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_files(settings: Settings):
    root = settings.project_root
    for rel, pattern in EXPORT_ROOTS:
        base = root / rel
        if not base.exists():
            continue
        if pattern == "*":
            files = [p for p in base.rglob("*") if p.is_file()]
        else:
            files = sorted(base.glob(pattern))
        for p in files:
            yield p, Path(rel) / p.relative_to(base)
    for rel in ALWAYS_FILES:
        p = root / rel
        if p.exists():
            yield p, Path(rel)


def _describe(path: Path, rel: Path) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"path": rel.as_posix(), "bytes": path.stat().st_size,
                             "sha256": _sha256(path)}
    if path.suffix == ".csv":
        try:
            df = pd.read_csv(path, nrows=0)
            entry["columns"] = list(df.columns)
            # row count without loading the whole file twice: cheap line count minus header
            with open(path, "rb") as fh:
                entry["rows"] = max(0, sum(1 for _ in fh) - 1)
        except Exception as exc:
            entry["csv_error"] = str(exc)[:120]
    return entry


def create_backup(settings: Settings, out_dir) -> Path:
    """Copy all durable state into out_dir and write backup_manifest.json. Returns out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    for src, rel in _iter_files(settings):
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        entries.append(_describe(dest, rel))
        logger.info("backup: %s (%d bytes)", rel.as_posix(), dest.stat().st_size)
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": settings.city.name,
        "storage_backend": settings.storage.backend,
        "registry_backend": settings.training.registry_backend,
        "file_count": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "files": entries,
    }
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    logger.info("backup complete: %d files, %d bytes -> %s", len(entries),
                manifest["total_bytes"], out)
    return out


def verify_backup(backup_dir) -> List[str]:
    """Re-hash every file in an export against its manifest. Returns a list of problems."""
    root = Path(backup_dir)
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.exists():
        return [f"{MANIFEST_NAME} not found"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    recorded = {e["path"]: e for e in manifest.get("files", [])}
    for rel, entry in recorded.items():
        p = root / rel
        if not p.exists():
            problems.append(f"missing: {rel}")
            continue
        if p.stat().st_size != entry["bytes"]:
            problems.append(f"size mismatch: {rel}")
        elif _sha256(p) != entry["sha256"]:
            problems.append(f"checksum mismatch: {rel}")
    return problems


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Export AgentWeather durable state with checksums")
    p.add_argument("--out", default="backup_export", help="output directory")
    p.add_argument("--verify", metavar="DIR", help="verify an existing export instead of creating one")
    args = p.parse_args(argv)

    settings = load_settings()
    setup_logging(settings.log_level, settings.project_root / "logs")
    if args.verify:
        problems = verify_backup(args.verify)
        if problems:
            for prob in problems:
                logger.error("backup verify: %s", prob)
            return 1
        logger.info("backup verified: %s", args.verify)
        return 0
    create_backup(settings, settings.project_root / args.out if not Path(args.out).is_absolute() else args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
