"""Checkpoint resolution.

Default models come from the configured Hugging Face repositories. Resolution order:

1. An explicit path passed by the caller.
2. ``KHOROOS_DETECTOR_PATH`` / ``KHOROOS_ACTION_PATH`` settings.
3. A cached Hub snapshot belonging to the configured repository.
4. The Hugging Face Hub (downloaded once, then cached).

A repository can hold the same model in several weight formats (see
``ACTION_FORMAT_FILES`` and ``DETECTOR_FORMAT_FILES``). Only the selected format is
downloaded, together with the small JSON metadata files, and a cached snapshot counts as
complete only when every file of that format's weights is present: each shard of a split
checkpoint and the external-data files of an ONNX model (see :mod:`khoroos.models.files`).
A download that leaves some out fetches them next.

Notebook checkpoints and legacy, unscoped weight directories are never searched.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

try:  # huggingface_hub 1.x
    from huggingface_hub.errors import IncompleteSnapshotError
except ImportError:  # pragma: no cover - older huggingface_hub returns partial snapshots

    class IncompleteSnapshotError(LocalEntryNotFoundError):  # type: ignore[no-redef]
        snapshot_path: str


from khoroos.config import (
    ACTION_FORMAT_FILES,
    ACTION_MODELS,
    DETECTOR_FORMAT_FILES,
    DETECTOR_MODELS,
    Settings,
    get_settings,
)
from khoroos.models.files import weight_files

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DownloadProgress:
    """How far a checkpoint download has got, for someone waiting on it."""

    kind: str  # "detector" or "action"
    repo_id: str
    format: str
    #: Bytes fetched so far and expected in all; total is 0 until the sizes are known.
    downloaded_bytes: int = 0
    total_bytes: int = 0
    done: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "repo_id": self.repo_id,
            "format": self.format,
            "downloaded_bytes": self.downloaded_bytes,
            "total_bytes": self.total_bytes,
            "done": self.done,
        }


_download_observer: ContextVar[Callable[[DownloadProgress], None] | None] = ContextVar(
    "khoroos_download_observer", default=None
)
_current_download: ContextVar[DownloadProgress | None] = ContextVar(
    "khoroos_current_download", default=None
)


@contextmanager
def reporting_downloads(observer: Callable[[DownloadProgress], None]) -> Iterator[None]:
    """Send ``observer`` the progress of every checkpoint download started in this block.

    It is called when a download starts, as its bytes arrive (from the downloader's threads),
    and when it ends. Nothing is called when the checkpoint is already cached.
    """
    token = _download_observer.set(observer)
    try:
        yield
    finally:
        _download_observer.reset(token)


def _progress_bar_class(observer: Callable[[DownloadProgress], None], started: DownloadProgress):
    """A ``huggingface_hub`` progress bar that also reports bytes to ``observer``."""
    from huggingface_hub.utils import tqdm as hub_tqdm

    class ReportingBar(hub_tqdm):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            # The snapshot's byte total across files; its other bars count files or transfer.
            self._reports = kwargs.get("name") == "huggingface_hub.snapshot_download"
            self._seen = 0
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            if self._reports and n:
                self._seen += int(n)
                total = int(self.total or 0)
                observer(
                    DownloadProgress(
                        started.kind,
                        started.repo_id,
                        started.format,
                        downloaded_bytes=self._seen,
                        total_bytes=max(total, self._seen),
                    )
                )
            return super().update(n)

    return ReportingBar

#: Files that must be present for a directory to count as a usable checkpoint.
_REQUIRED = ("config.json",)
#: Per kind, files of which at least one must be present: the action model's processor.
_ONE_OF = {"action": ("video_preprocessor_config.json", "preprocessor_config.json")}

#: FP32 weights: single file, sharded, or legacy PyTorch.
_FP32_WEIGHTS = ("model.safetensors", "model-*-of-*.safetensors", "pytorch_model*.bin")

#: Weight formats and published models, by checkpoint kind.
FORMAT_FILES = {"action": ACTION_FORMAT_FILES, "detector": DETECTOR_FORMAT_FILES}
PUBLISHED = {"action": ACTION_MODELS, "detector": DETECTOR_MODELS}


class CheckpointNotFoundError(RuntimeError):
    """Raised when a checkpoint cannot be located locally or fetched from the Hub."""


def _weight_patterns(kind: str, fmt: str | None) -> tuple[str, ...]:
    if fmt in (None, "fp32"):
        return _FP32_WEIGHTS
    relative = FORMAT_FILES[kind][fmt]
    # A split safetensors file comes with its index; an ONNX model's external data is
    # named inside it, so it is fetched once the model is in.
    if relative.endswith(".safetensors"):
        return (relative, f"{relative}.index.json")
    return (relative,)


def format_file(kind: str, fmt: str | None) -> str | None:
    """The file naming format ``fmt``'s weights in a checkpoint; None for FP32's choices."""
    return None if fmt in (None, "fp32") else FORMAT_FILES[kind][fmt]


def checkpoint_problem(path: Path, kind: str = "detector", fmt: str | None = None) -> str | None:
    """What keeps ``path`` from being a complete ``kind`` checkpoint in ``fmt``, or None."""
    if not path.is_dir():
        return "not a directory"
    absent = [name for name in _REQUIRED if not (path / name).is_file()]
    one_of = _ONE_OF.get(kind, ())
    if one_of and not any((path / name).is_file() for name in one_of):
        absent.append(" or ".join(one_of))
    absent += weight_files(path, format_file(kind, fmt)).missing
    return f"missing {', '.join(absent)}" if absent else None


def _is_checkpoint(path: Path, kind: str = "detector", fmt: str | None = None) -> bool:
    return checkpoint_problem(path, kind, fmt) is None


def available_formats(path: Path, kind: str = "action") -> list[str]:
    """Weight formats of ``kind`` present in a local checkpoint directory."""
    path = Path(path).expanduser()
    return [fmt for fmt in FORMAT_FILES[kind] if _is_checkpoint(path, kind, fmt)]


def onnxruntime_available() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def weight_format(
    kind: str,
    settings: Settings | None = None,
    device: str | None = None,
    explicit: str | Path | None = None,
) -> str:
    """The concrete weight format of ``kind`` to load, resolving ``auto`` for ``device``.

    ``auto`` chooses among the formats the selected source provides: FP16 on CUDA, an ONNX
    format on a CPU when ONNX Runtime is installed (INT8, unless a published model names a
    faster ``cpu_format``), otherwise FP32. A published model's formats are known without
    network access; a local directory offers the files it contains, and a custom repository
    is assumed to provide FP32 only.
    """
    settings = settings or get_settings()
    chosen = getattr(settings, f"{kind}_format")
    if chosen != "auto":
        return chosen
    local = explicit if explicit is not None else getattr(settings, f"{kind}_path")
    cpu_format = "onnx-int8"
    if local is not None:
        offered = available_formats(Path(local), kind)
    elif getattr(settings, f"{kind}_repo") is None:
        published = PUBLISHED[kind][getattr(settings, f"{kind}_model")]
        offered = list(published["formats"])
        cpu_format = published.get("cpu_format", cpu_format)
    else:
        offered = ["fp32"]
    device_type = (device or settings.resolved_device()).split(":")[0]
    if device_type == "cuda" and "fp16" in offered:
        return "fp16"
    if device_type == "cpu" and cpu_format in offered:
        if onnxruntime_available():
            return cpu_format
        logger.info(
            "Using FP32 %s weights on the CPU. Install ONNX Runtime "
            "(pip install 'khoroos[onnx]') to use the faster ONNX model.",
            kind,
        )
    return "fp32"


def action_format(
    settings: Settings | None = None,
    device: str | None = None,
    explicit: str | Path | None = None,
) -> str:
    """The concrete action weight format; see :func:`weight_format`."""
    return weight_format("action", settings, device, explicit)


def detector_format(
    settings: Settings | None = None,
    device: str | None = None,
    explicit: str | Path | None = None,
) -> str:
    """The concrete detector weight format; see :func:`weight_format`."""
    return weight_format("detector", settings, device, explicit)


def _repo_id(kind: str, settings: Settings) -> str:
    if kind == "detector":
        return settings.resolved_detector_repo
    if kind == "action":
        return settings.resolved_action_repo
    raise ValueError(f"Unknown checkpoint kind {kind!r}")


def _cached_snapshot(repo_id: str, settings: Settings) -> Path | None:
    try:
        return Path(
            snapshot_download(
                repo_id=repo_id,
                cache_dir=settings.weights_dir,
                local_files_only=True,
            )
        )
    except IncompleteSnapshotError as exc:
        # Khoroos downloads only the selected weight format, so a snapshot is partial by
        # design. huggingface_hub 1.x refuses partial snapshots offline; the cached one is
        # still the right directory, and _is_checkpoint decides whether it is enough.
        return Path(exc.snapshot_path)
    except LocalEntryNotFoundError:
        return None


def local_config_path(kind: str, settings: Settings) -> Path | None:
    """Resolve local metadata with the same precedence as inference, without weights.

    An explicitly configured directory is authoritative even when its metadata is missing.
    No downloads or model imports are performed.
    """
    repo_id = _repo_id(kind, settings)
    configured = getattr(settings, f"{kind}_path")
    if configured is not None:
        path = Path(configured).expanduser() / "config.json"
        return path if path.is_file() else None
    snapshot = _cached_snapshot(repo_id, settings)
    path = snapshot / "config.json" if snapshot else None
    return path if path is not None and path.is_file() else None


def _download_from_hub(
    repo_id: str, settings: Settings, allow_patterns: list[str] | None = None
) -> Path:
    logger.info("Downloading %s from the Hugging Face Hub (this happens once)...", repo_id)
    kwargs: dict[str, object] = {} if allow_patterns is None else {"allow_patterns": allow_patterns}
    observer, started = _download_observer.get(), _current_download.get()
    if observer is not None and started is not None:
        kwargs["tqdm_class"] = _progress_bar_class(observer, started)
    try:
        path = snapshot_download(repo_id=repo_id, cache_dir=settings.weights_dir, **kwargs)
    except Exception as exc:
        raise CheckpointNotFoundError(
            f"Could not download {repo_id!r} from the Hugging Face Hub: {exc}. "
            "For private repositories, run `hf auth login` or set HF_TOKEN to a token "
            "with read access to this repository."
        ) from exc
    return Path(path)


def resolve_checkpoint(
    kind: str,
    explicit: str | Path | None = None,
    settings: Settings | None = None,
    allow_download: bool = True,
    fmt: str | None = None,
) -> Path:
    """Resolve a checkpoint directory for ``kind`` (``"detector"`` or ``"action"``).

    ``fmt`` names the weight format that must be present; by default it is
    :func:`weight_format` for the configured device.
    """
    settings = settings or get_settings()
    repo_id = _repo_id(kind, settings)
    if fmt is None:
        fmt = weight_format(kind, settings, explicit=explicit)
    what = f"{kind} checkpoint ({fmt})"

    if explicit is not None:
        path = Path(explicit).expanduser()
        problem = checkpoint_problem(path, kind, fmt)
        if problem:
            raise CheckpointNotFoundError(f"{path} is not a valid {what} directory: {problem}.")
        return path

    configured = getattr(settings, f"{kind}_path")
    if configured is not None:
        path = Path(configured).expanduser()
        problem = checkpoint_problem(path, kind, fmt)
        if problem:
            raise CheckpointNotFoundError(
                f"Configured {what} {path} is missing or incomplete: {problem}."
            )
        return path

    cached = _cached_snapshot(repo_id, settings)
    if cached is not None and _is_checkpoint(cached, kind, fmt):
        return cached

    if allow_download:
        observer = _download_observer.get()
        started = DownloadProgress(kind, repo_id, fmt)
        token = _current_download.set(started)
        if observer is not None:
            observer(started)
        try:
            path = _download_from_hub(repo_id, settings, ["*.json", *_weight_patterns(kind, fmt)])
            # Shards and ONNX external data are named inside the files just fetched.
            missing = weight_files(path, format_file(kind, fmt)).missing
            if missing:
                path = _download_from_hub(repo_id, settings, list(missing))
        finally:
            _current_download.reset(token)
            if observer is not None:
                observer(DownloadProgress(kind, repo_id, fmt, done=True))
        if _is_checkpoint(path, kind, fmt):
            return path
        raise CheckpointNotFoundError(
            f"{repo_id!r} does not provide the {fmt} {kind} format. Choose another with "
            f"KHOROOS_{kind.upper()}_FORMAT or `--{kind}-format`."
        )

    raise CheckpointNotFoundError(
        f"No complete {what} for {repo_id!r} is cached. "
        "Run `khoroos models download` while authenticated with Hugging Face."
    )


def fetch_checkpoint(kind: str, settings: Settings | None = None) -> Path:
    """Make sure ``kind``'s checkpoint, in the format its first device will load, is here.

    Downloads it if needed (see :func:`reporting_downloads` to follow that), so a run can
    fetch its models up front rather than part-way through.
    """
    settings = settings or get_settings()
    device = settings.resolved_devices()[0]
    return resolve_checkpoint(kind, settings=settings, fmt=weight_format(kind, settings, device))


def checkpoint_status(settings: Settings | None = None) -> dict[str, dict[str, object]]:
    """Report where each checkpoint would come from, without downloading anything."""
    settings = settings or get_settings()
    status: dict[str, dict[str, object]] = {}
    for kind in ("detector", "action"):
        repo = _repo_id(kind, settings)
        try:
            path = resolve_checkpoint(kind, settings=settings, allow_download=False)
            source = "local" if getattr(settings, f"{kind}_path") is not None else "hub"
            status[kind] = {"available": True, "path": str(path), "source": source}
            if source == "hub":
                status[kind]["hub_repo"] = repo
        except CheckpointNotFoundError:
            status[kind] = {"available": False, "path": None, "hub_repo": repo}
        custom = (
            getattr(settings, f"{kind}_repo") is not None
            or getattr(settings, f"{kind}_path") is not None
        )
        status[kind]["model"] = None if custom else getattr(settings, f"{kind}_model")
        status[kind]["format"] = weight_format(kind, settings)
    return status
