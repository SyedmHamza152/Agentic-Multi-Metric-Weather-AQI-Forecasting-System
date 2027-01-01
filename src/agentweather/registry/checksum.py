"""SHA-256 manifest for serialized model artifacts.

`artifact_manifest.json` sits next to pipeline.joblib / model_info.json inside a registered
model directory. It is written at registration time and verified on download, so a corrupted
or half-copied artifact is detected instead of silently loaded. The manifest itself is
excluded from its own hash list.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

MANIFEST_FILE = "artifact_manifest.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_manifest(directory) -> Dict[str, str]:
    """{relative_path: sha256} for every file in the artifact dir (excluding the manifest)."""
    root = Path(directory)
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != MANIFEST_FILE:
            out[p.relative_to(root).as_posix()] = _sha256(p)
    return out


def write_manifest(directory) -> Path:
    root = Path(directory)
    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "algorithm": "sha256", "files": artifact_manifest(root)}
    path = root / MANIFEST_FILE
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return path


def manifest_status(directory) -> str:
    """"ok" | "missing" | "mismatch" | "corrupt" — verifies every recorded file's sha256.
    Extra files not in the manifest are tolerated (e.g. files added after registration)."""
    root = Path(directory)
    path = root / MANIFEST_FILE
    if not path.exists():
        return "missing"
    try:
        recorded = json.loads(path.read_text(encoding="utf-8"))["files"]
    except (json.JSONDecodeError, KeyError, OSError):
        return "corrupt"
    current = artifact_manifest(root)
    for rel, digest in recorded.items():
        if rel not in current or current[rel] != digest:
            return "mismatch"
    return "ok"


def verify_manifest(directory) -> bool:
    return manifest_status(directory) == "ok"
