"""What produced a result: software versions, devices and the exact model files.

Recorded in every result as ``provenance`` so that an archived ``result.json`` can be traced
to the code and weights behind it. A published model is named by repository, revision and
format (``ModelInfo``); a local checkpoint has no revision, so the SHA-256 of the weight file
it was run from identifies it instead.
"""

from __future__ import annotations

import hashlib
import platform
import sys
from functools import cache
from importlib import metadata
from pathlib import Path
from typing import Any

from khoroos.config import ACTION_FORMAT_FILES, DETECTOR_FORMAT_FILES, Settings
from khoroos.models.files import weight_files

FORMAT_FILES = {"action": ACTION_FORMAT_FILES, "detector": DETECTOR_FORMAT_FILES}

#: Packages whose versions can change results.
PACKAGES = (
    "khoroos",
    "torch",
    "torchvision",
    "transformers",
    "torchcodec",
    "av",
    "numpy",
    "scipy",
    "onnxruntime",
    "onnxruntime-gpu",
    "trackers",
)


def package_versions() -> dict[str, str]:
    """Installed versions of :data:`PACKAGES`, leaving out those not installed."""
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


@cache
def _sha256(path: str, size: int, mtime: float) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, computed once per file version."""
    stat = path.stat()
    return _sha256(str(path), stat.st_size, stat.st_mtime)


def _weights(component: object, kind: str) -> dict[str, Any] | None:
    """Checkpoint folder, format and, for a local checkpoint, its weight files' digests.

    ``sha256`` is the weight file's digest. A checkpoint whose weights span several files
    (shards, ONNX external data, as :func:`~khoroos.models.files.weight_files` finds them)
    lists each one's under ``files``, by path in the folder.
    """
    from khoroos.models.registry import format_file

    inner = getattr(getattr(component, "pool", None), "primary", component)
    checkpoint = getattr(inner, "checkpoint", None)
    if checkpoint is None:
        return None
    entry: dict[str, Any] = {"checkpoint": str(checkpoint)}
    fmt = getattr(inner, "format", None)
    if fmt is not None:
        entry["format"] = fmt
    # A Hub snapshot is already identified by its revision; a local folder is not.
    if "snapshots" not in Path(checkpoint).parts and fmt in FORMAT_FILES[kind]:
        folder = Path(checkpoint)
        weights = weight_files(folder, format_file(kind, fmt)).present
        if len(weights) == 1:
            entry["sha256"] = file_sha256(weights[0])
        elif weights:
            entry["files"] = {
                path.relative_to(folder).as_posix(): file_sha256(path) for path in weights
            }
    return entry


def run_provenance(
    settings: Settings, detector: object, recognizer: object | None
) -> dict[str, Any]:
    """The ``provenance`` record of a run with these models."""
    try:
        devices = settings.resolved_devices()
    except ValueError:
        devices = [settings.device]
    record: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "devices": devices,
        # GPU-decoded pixels differ slightly from CPU-decoded ones, so results can too.
        "decode_device": settings.decode_device,
    }
    detector_weights = _weights(detector, "detector")
    if detector_weights:
        record["detector_weights"] = detector_weights
    action_weights = _weights(recognizer, "action") if recognizer else None
    if action_weights:
        record["action_weights"] = action_weights
    return record
