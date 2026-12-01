"""Background job management for the web UI.

Analysis is a multi-minute, GPU-bound operation, so it cannot run inside a request
handler. Jobs run on a single background worker thread — one at a time, because the two
models together occupy enough memory that concurrent runs would thrash — and progress is
published to subscribers over queues that the SSE endpoint drains.

Previews (:mod:`khoroos.pipeline.preview`) run on the same worker with the same loaded
detector, so a preview never competes with an analysis for memory. A video can be stored
on the server before any job uses it (:meth:`JobManager.stage_video`), so previews and the
analysis that follows share one upload.

One job at a time does not mean one GPU at a time: a job whose device is a multi-device
spec splits each batch across those devices inside the single run. See
:mod:`khoroos.models.parallel`.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import queue
import shutil
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khoroos.config import ACTION_MODELS, DETECTOR_MODELS, AnalysisParams, Settings, get_settings
from khoroos.pipeline.types import AnalysisResult, ProgressEvent

if TYPE_CHECKING:  # importing the runner eagerly would pull torch in at web-app startup
    from khoroos.models.registry import DownloadProgress
    from khoroos.pipeline.runner import AnalysisRunner

logger = logging.getLogger(__name__)


def download_message(progress: DownloadProgress) -> str:
    """A download in words: which model, why, and how far it has got."""
    models = DETECTOR_MODELS if progress.kind == "detector" else ACTION_MODELS
    name = next(
        (m["description"].split(",")[0] for m in models.values() if m["repo"] == progress.repo_id),
        progress.repo_id,
    )
    what = "detector" if progress.kind == "detector" else "behaviour model"
    text = f"Downloading the {what} ({name}), needed once on this server"
    if progress.total_bytes:
        mb = 1024 * 1024
        done, total = progress.downloaded_bytes / mb, progress.total_bytes / mb
        return f"{text}: {done:.0f} of {total:.0f} MB"
    return f"{text}…"


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self in (JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED)


@dataclass
class Job:
    """One video analysis request and everything produced from it."""

    job_id: str
    video_path: Path
    original_filename: str
    params: AnalysisParams

    render_overlay: bool = False
    #: Whether the job's video is a copy made for it (a direct upload). The manager then owns
    #: the file and deletes it once no job or staged entry refers to it. A video already on
    #: the server is never deleted, wherever it is.
    owns_video: bool = False
    device: str = "cpu"
    #: The published detector and behaviour model to use; None for the server's own.
    detector_model: str | None = None
    action_model: str | None = None

    state: JobState = JobState.QUEUED
    progress: float = 0.0
    stage: str = "queued"
    message: str = "Waiting to start"
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    result: AnalysisResult | None = None
    overlay_path: Path | None = None
    #: What went wrong after the analysis succeeded: exports or the annotated video.
    problems: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    _cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def status_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "device": self.device,
            "detector_model": self.detector_model,
            "action_model": self.action_model,
            "tracker": self.params.tracker,
            "state": self.state.value,
            "progress": round(self.progress, 4),
            "stage": self.stage,
            "message": self.message,
            "detail": self.detail,
            "error": self.error,
            "filename": self.original_filename,
            "created_at": self.created_at,
            "runtime_s": round(
                (self.finished_at or time.time()) - (self.started_at or self.created_at), 1
            ),
            "has_overlay": self.overlay_path is not None and self.overlay_path.exists(),
            "problems": self.problems,
        }


@dataclass
class StagedVideo:
    """A video stored on the server for previews and the jobs that follow them.

    An uploaded video (``owned``) is the manager's: it lives under ``jobs_dir/staged`` and is
    deleted once it has gone unused for ``Settings.job_ttl_hours`` and no job refers to it. A
    video already on the server is only referred to, never deleted.
    """

    video_id: str
    path: Path
    name: str
    size_bytes: int
    owned: bool
    info: dict[str, Any]
    last_used: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "name": self.name,
            "size_mb": round(self.size_bytes / 1e6, 1),
            "video": self.info,
        }


@dataclass(eq=False)
class _Task:
    """Work for the worker thread that is not a job: a preview."""

    work: Callable[[Any], Any]
    device: str
    detector_model: str | None
    action_model: str | None = None
    future: Future = field(default_factory=Future)


class WorkerBusyError(RuntimeError):
    """Raised when a preview is requested while an analysis is queued or running."""


class JobManager:
    """Owns the worker thread, the job registry, staged videos and progress fan-out."""

    def __init__(
        self, settings: Settings | None = None, runner: AnalysisRunner | None = None
    ) -> None:
        self.settings = settings or (runner.settings if runner is not None else get_settings())
        #: Built on first use so the UI starts before the weights load. Injectable so
        #: callers — tests, embedders — can supply an already-loaded or stubbed runner.
        self.runner = runner
        self._managed_runner: AnalysisRunner | None = None
        self._runner_devices: list[str] | None = None
        self._runner_detector: str | None = None
        self._runner_action: str | None = None
        self._jobs: dict[str, Job] = {}
        self._videos: dict[str, StagedVideo] = {}
        #: Files the manager made (uploads), by resolved path, with the folder made for each
        #: one, if any. Only these are ever deleted; where a file lies never decides it.
        self._owned: dict[Path, Path | None] = {}
        #: Files in use by work that holds no job or staged entry, such as a running preview.
        self._borrowed: Counter[Path] = Counter()
        #: Owned files whose deletion failed, tried again by :meth:`cleanup_expired`.
        self._undeleted: set[Path] = set()
        #: Deleted jobs' folders kept while other work reads a file in them, as when one
        #: job analyses another's annotated video; removed once nothing does.
        self._kept_folders: set[Path] = set()
        #: The model download the worker is waiting on, for anyone to show; None when none.
        self._download: dict[str, Any] | None = None
        self._tasks: set[_Task] = set()
        self._lock = threading.Lock()
        self._queue: queue.Queue[str | _Task | None] = queue.Queue()
        self._subscribers: dict[str, list[queue.Queue]] = {}
        self._closed = threading.Event()
        self.settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._worker = threading.Thread(target=self._run_worker, daemon=True, name="khoroos-worker")
        self._worker.start()

    # -- registry ----------------------------------------------------------

    def create_job(
        self,
        video_path: Path,
        original_filename: str,
        params: AnalysisParams,
        render_overlay: bool = False,
        device: str | None = None,
        detector_model: str | None = None,
        action_model: str | None = None,
        *,
        owns_video: bool = False,
    ) -> Job:
        if self._closed.is_set():
            raise RuntimeError("Job manager is closed.")
        from khoroos.devices import resolve_devices

        requested = device if device is not None else self.settings.device
        selected_device = ",".join(resolve_devices(requested))
        job = Job(
            job_id=uuid.uuid4().hex[:12],
            video_path=video_path,
            original_filename=original_filename,
            params=params,
            render_overlay=render_overlay,
            owns_video=owns_video,
            device=selected_device,
            detector_model=check_detector_model(detector_model),
            action_model=check_action_model(action_model),
        )
        with self._lock:
            # Resolution may take time. Check again under the shutdown lock so a job
            # cannot be registered after close() has taken its cancellation snapshot.
            if self._closed.is_set():
                raise RuntimeError("Job manager is closed.")
            if owns_video:
                self._owned.setdefault(video_path.resolve(), None)
            self._jobs[job.job_id] = job
            self._subscribers[job.job_id] = []
            self._queue.put(job.job_id)
        logger.info("Queued job %s for %s", job.job_id, original_filename)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state.is_terminal:
                return False
            job._cancel.set()
            queued = job.state == JobState.QUEUED
            if queued:
                job.state = JobState.CANCELLED
                job.message = "Cancelled before starting"
                job.finished_at = time.time()
        if queued:
            self._publish(job)
        return True

    def delete(self, job_id: str) -> bool:
        """Delete a terminal job and its managed artifacts, never an external source video.

        The video goes too only if the manager made it (a direct or staged upload) and no
        other job or staged entry still refers to it. The job's folder waits, likewise, while
        another job, staged video or preview reads a file in it, such as this job's
        annotated video, and goes once nothing does.

        Returns False if the job is absent. Active jobs raise ValueError. Registry changes
        and deletion are serialized so cleanup and HTTP deletion share the same operation.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if not job.state.is_terminal:
                raise ValueError("Cancel the job and wait for it to stop before deleting it.")
            directory = self.settings.jobs_dir / job_id
            if directory.exists():
                if self._in_use_within_locked(directory, besides=job):
                    self._kept_folders.add(directory)
                else:
                    shutil.rmtree(directory)
            del self._jobs[job_id]
            self._subscribers.pop(job_id, None)
            self._release_quietly_locked(job.video_path)
            return True

    def _in_use_within_locked(self, directory: Path, besides: Job | None = None) -> bool:
        """Whether a job (other than ``besides``), staged video or preview reads a file in
        ``directory``."""
        root = directory.resolve()
        paths = [v.path.resolve() for v in self._videos.values()]
        paths += [j.video_path.resolve() for j in self._jobs.values() if j is not besides]
        paths += list(self._borrowed)
        return any(path.is_relative_to(root) for path in paths)

    def _remove_kept_folders_locked(self) -> None:
        for directory in list(self._kept_folders):
            if self._in_use_within_locked(directory):
                continue
            try:
                shutil.rmtree(directory)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning("Could not delete %s; will try again later: %s", directory, exc)
                continue
            self._kept_folders.discard(directory)

    @contextlib.contextmanager
    def using_staged_video(self, video_id: str) -> Iterator[StagedVideo | None]:
        """The staged video, kept on disk until the block ends, or None if unknown.

        For work that reads a staged video without a job, such as a preview, or before its
        job exists: discarding the video meanwhile leaves its file until the block ends.
        """
        with self._lock:
            video = self._videos.get(video_id)
            if video is None:
                target = None
            else:
                video.last_used = time.time()
                target = video.path.resolve()
                self._borrowed[target] += 1
        try:
            yield video
        finally:
            if target is not None:
                with self._lock:
                    self._borrowed[target] -= 1
                    if self._borrowed[target] <= 0:
                        del self._borrowed[target]
                    self._release_quietly_locked(target)

    def job_dir(self, job_id: str) -> Path:
        path = self.settings.jobs_dir / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def runner_is_injected(self) -> bool:
        """Whether the runner was supplied by the caller rather than built here."""
        return self.runner is not None and self.runner is not self._managed_runner

    # -- staged videos ------------------------------------------------------

    @property
    def staged_dir(self) -> Path:
        return self.settings.jobs_dir / "staged"

    def new_staged_path(self, filename: str) -> Path:
        """A fresh path, in a folder of its own under ``staged_dir``, for an upload.

        The manager owns the file and its folder from here on: :meth:`release` deletes both
        once nothing refers to the file, as when the upload fails.
        """
        directory = self.staged_dir / uuid.uuid4().hex[:12]
        directory.mkdir(parents=True)
        path = directory / (Path(filename).name or "video")
        with self._lock:
            self._owned[path.resolve()] = directory.resolve()
        return path

    def stage_video(self, path: Path, name: str, *, owned: bool) -> StagedVideo:
        """Register a video for previews and jobs; reads its size, frame rate and length.

        ``owned`` videos (uploads) are the manager's and deleted when no longer used. A video
        that cannot be decoded raises :class:`~khoroos.video.reader.VideoReadError`, and an
        owned one is removed first.
        """
        if owned:
            with self._lock:
                self._owned.setdefault(path.resolve(), None)
        try:
            info = self._probe(path)
        except Exception:
            self.release(path)
            raise
        video = StagedVideo(
            video_id=uuid.uuid4().hex[:12],
            path=path,
            name=name,
            size_bytes=path.stat().st_size,
            owned=owned,
            info=info,
        )
        with self._lock:
            self._videos[video.video_id] = video
        return video

    def staged_video(self, video_id: str) -> StagedVideo | None:
        """The staged video, marked as just used, or None if unknown or expired."""
        with self._lock:
            video = self._videos.get(video_id)
            if video is not None:
                video.last_used = time.time()
            return video

    def discard_video(self, video_id: str) -> bool:
        """Forget a staged video; its file goes once no job uses it."""
        with self._lock:
            video = self._videos.pop(video_id, None)
        if video is None:
            return False
        self.release(video.path)
        return True

    def _probe(self, path: Path) -> dict[str, Any]:
        runner = self.runner
        factory = runner.analyzer.components.source_factory if runner is not None else None
        if factory is None:
            from khoroos.video.reader import VideoSource as factory
        source = factory(path)
        try:
            return source.info.to_dict()
        finally:
            source.close()

    def release(self, path: Path) -> None:
        """Delete ``path`` if the manager made it and nothing refers to it any more.

        Nothing means no job, staged entry or running preview. A file the manager did not
        make is left alone, wherever it is. The folder made for an upload goes too once
        empty; anything else put in it is kept. A file that cannot be deleted stays the
        manager's, and :meth:`cleanup_expired` tries again.
        """
        with self._lock:
            self._release_quietly_locked(path)

    def _release_quietly_locked(self, path: Path) -> None:
        try:
            self._release_locked(path)
        except OSError as exc:
            logger.warning("Could not delete %s; will try again later: %s", path, exc)
        # Whatever just stopped reading ``path`` may have been the last reader in a kept folder.
        self._remove_kept_folders_locked()

    def _release_locked(self, path: Path) -> None:
        # Checked and removed under one lock, so a job created meanwhile keeps its video.
        target = path.resolve()
        if target not in self._owned:
            return
        in_use = (
            target in self._borrowed
            or any(v.path.resolve() == target for v in self._videos.values())
            or any(j.video_path.resolve() == target for j in self._jobs.values())
        )
        if in_use:
            self._undeleted.discard(target)
            return
        self._undeleted.add(target)
        target.unlink(missing_ok=True)
        # Forgotten only once gone, so a failed deletion can be tried again.
        folder = self._owned.pop(target)
        self._undeleted.discard(target)
        if folder is not None:
            with contextlib.suppress(OSError):
                folder.rmdir()

    # -- previews -------------------------------------------------------------

    def busy(self) -> bool:
        """Whether an analysis is queued or running."""
        with self._lock:
            return any(not job.state.is_terminal for job in self._jobs.values())

    def run_preview(
        self,
        work: Callable[[Any], Any],
        device: str | None = None,
        detector_model: str | None = None,
        timeout: float | None = None,
        action_model: str | None = None,
    ) -> Any:
        """Run ``work(analyzer)`` on the worker thread with the models for these choices.

        ``action_model`` is the behaviour model the next analysis will use. Previews never
        load it, but naming it keeps the worker from reloading the detector for that
        analysis.

        Blocks until it finishes and returns its result or raises its exception. Raises
        :class:`WorkerBusyError` while an analysis is queued or running: a preview would
        otherwise wait for the whole analysis.
        """
        from khoroos.devices import resolve_devices

        requested = device if device is not None else self.settings.device
        task = _Task(
            work=work,
            device=",".join(resolve_devices(requested)),
            detector_model=check_detector_model(detector_model),
            action_model=check_action_model(action_model),
        )
        if self.busy():
            raise WorkerBusyError("An analysis is running; previews resume when it finishes.")
        with self._lock:
            # Checked under the lock close() takes, so no task is queued behind its stop.
            if self._closed.is_set():
                raise RuntimeError("Job manager is closed.")
            self._tasks.add(task)
            self._queue.put(task)
        try:
            return task.future.result(timeout=timeout)
        finally:
            with self._lock:
                self._tasks.discard(task)

    def _run_task(self, task: _Task) -> None:
        from khoroos.models.registry import reporting_downloads

        if not task.future.set_running_or_notify_cancel():
            return
        try:
            self._prepare_runner(task.device, task.detector_model, task.action_model)
            assert self.runner is not None
            with reporting_downloads(self._note_download):
                task.future.set_result(task.work(self.runner.analyzer))
        except BaseException as exc:  # handed to the waiting request
            task.future.set_exception(exc)

    # -- model downloads ----------------------------------------------------

    @property
    def download(self) -> dict[str, Any] | None:
        """The model download the worker is waiting on, as
        :class:`~khoroos.models.registry.DownloadProgress` fields, or None."""
        with self._lock:
            return None if self._download is None else dict(self._download)

    def _note_download(self, progress: DownloadProgress) -> None:
        entry = None
        if not progress.done:
            entry = progress.to_dict() | {"message": download_message(progress)}
        with self._lock:
            self._download = entry

    def _job_download_observer(self, job: Job) -> Callable[[DownloadProgress], None]:
        """Report a model download as the job's ``download`` stage, a few times a second."""
        last = {"at": 0.0, "counted": False}

        def observe(progress: DownloadProgress) -> None:
            self._note_download(progress)
            now = time.monotonic()
            if progress.done:
                job.stage, job.message, job.detail = "loading", "Loading models", {}
                last["counted"] = False
            else:
                # Bytes arrive from the downloader's threads; once the page has a count, a
                # few updates a second are plenty.
                counted = progress.downloaded_bytes > 0
                if counted and last["counted"] and now - last["at"] < 0.4:
                    return
                job.stage = "download"
                job.message = download_message(progress)
                job.detail = {"download": progress.to_dict()}
                last["counted"] = counted
            last["at"] = now
            self._publish(job)

        return observe

    # -- progress fan-out ---------------------------------------------------

    def subscribe(self, job_id: str) -> queue.Queue:
        """Return a queue receiving this job's status updates until it terminates."""
        q: queue.Queue = queue.Queue()
        with self._lock:
            self._subscribers.setdefault(job_id, []).append(q)
        job = self.get(job_id)
        if job is not None:
            q.put(job.status_dict())
        return q

    def unsubscribe(self, job_id: str, q: queue.Queue) -> None:
        with self._lock:
            subscribers = self._subscribers.get(job_id, [])
            if q in subscribers:
                subscribers.remove(q)

    def _publish(self, job: Job) -> None:
        payload = job.status_dict()
        with self._lock:
            subscribers = list(self._subscribers.get(job.job_id, []))
        for q in subscribers:
            with contextlib.suppress(queue.Full):  # queues are unbounded in practice
                q.put_nowait(payload)

    # -- worker -------------------------------------------------------------

    def _run_worker(self) -> None:
        """Keep managed model cleanup on the thread that uses the models.

        close() may time out while inference is finishing. Its caller must never release
        weights that this thread is still using. Borrowed runners are left untouched.
        """
        try:
            self._work_until_stopped()
        finally:
            if self._managed_runner is not None:
                self._release(self._runner_devices or [])

    def _work_until_stopped(self) -> None:
        while True:
            try:
                self.cleanup_expired()
            except OSError:
                logger.exception("Could not clean up expired jobs")
            try:
                job_id = self._queue.get(timeout=60)
            except queue.Empty:
                continue
            if job_id is None:
                return
            if isinstance(job_id, _Task):
                self._run_task(job_id)
                continue
            job = self.get(job_id)
            if job is None or job.state.is_terminal:
                continue
            try:
                self._process(job)
            except Exception:  # pragma: no cover - defensive
                logger.exception("Worker crashed on job %s", job_id)

    def _process(self, job: Job) -> None:
        from khoroos.pipeline.analyze import CancelledError

        with self._lock:
            if job.state.is_terminal or job.job_id not in self._jobs:
                return
            job.state = JobState.RUNNING
            job.started_at = time.time()
            job.stage = "loading"
            job.message = "Loading models"
        self._publish(job)

        def on_progress(event: ProgressEvent) -> None:
            job.stage = event.stage
            job.progress = event.progress
            job.message = event.message
            job.detail = event.detail
            self._publish(job)

        from khoroos.models.registry import reporting_downloads

        try:
            self._prepare_runner(job.device, job.detector_model, job.action_model)
            assert self.runner is not None
            with reporting_downloads(self._job_download_observer(job)):
                # Missing models are fetched now, while the page says so, rather than
                # part-way through the run; an embedder's runner may not offer this.
                fetch = getattr(self.runner, "fetch_models", None)
                if fetch is not None:
                    fetch()
                artifacts = self.runner.run(
                    job.video_path,
                    output_dir=self.job_dir(job.job_id),
                    params=job.params,
                    render_overlay=job.render_overlay,
                    on_progress=on_progress,
                    should_cancel=job._cancel.is_set,
                    # A full disk should not throw away a multi-minute analysis: the result
                    # is already in memory and served from there, only the downloads are lost.
                    require_exports=False,
                )

            job.result = artifacts.result
            job.overlay_path = artifacts.overlay
            # An embedder's runner may return its own artifacts object without the list.
            job.problems = list(getattr(artifacts, "problems", []))
            for problem in job.problems:
                logger.warning("Job %s: %s", job.job_id, problem)

            self._finish(job, JobState.COMPLETED, "Analysis complete")

        except CancelledError:
            self._finish(job, JobState.CANCELLED, "Cancelled")
        except Exception as exc:
            logger.exception("Job %s failed", job.job_id)
            job.error = str(exc)
            self._finish(job, JobState.FAILED, f"Failed: {exc}")

    def _prepare_runner(
        self, device: str, detector_model: str | None = None, action_model: str | None = None
    ) -> None:
        """Reuse models for the same devices, detector and behaviour model; else reload.

        Models load on first use, so a new runner costs nothing until it runs.
        """
        from khoroos.devices import resolve_devices
        from khoroos.pipeline.runner import AnalysisRunner

        # Rechecked at execution time in case hardware changed while the job was queued.
        devices = resolve_devices(device)
        detector = detector_model or self.settings.detector_model
        action = action_model or self.settings.action_model
        if self.runner is not None:
            current = self._runner_devices or resolve_devices(self.runner.settings.device)
            current_detector = self._runner_detector or self.runner.settings.detector_model
            current_action = self._runner_action or self.runner.settings.action_model
            if current == devices and current_detector == detector and current_action == action:
                return
            if self.runner is not self._managed_runner:
                what = (
                    "devices"
                    if current != devices
                    else "detectors"
                    if current_detector != detector
                    else "behaviour models"
                )
                raise ValueError(f"An injected runner cannot switch {what}; configure it directly.")
            self._release(current)
        self.runner = AnalysisRunner(
            settings=self.settings.with_overrides(
                device=",".join(devices), detector_model=detector, action_model=action
            )
        )
        self._managed_runner = self.runner
        self._runner_devices = devices
        self._runner_detector = detector
        self._runner_action = action

    def _release(self, devices: list[str]) -> None:
        """Drop the managed runner and hand each device its cached memory back."""
        runner = self._managed_runner
        self.runner = None
        self._managed_runner = None
        self._runner_devices = None
        self._runner_detector = None
        self._runner_action = None
        # Weights first, then the device worker threads a multi-device model holds; only
        # then is the memory actually free to give back.
        close = getattr(runner, "close", None)
        if close is not None:
            close()
        del runner
        gc.collect()
        for device in devices:
            if device.startswith("cuda:"):
                import torch

                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
            elif device == "mps":
                import torch

                torch.mps.empty_cache()

    def _finish(self, job: Job, state: JobState, message: str) -> None:
        job.state = state
        job.message = message
        job.finished_at = time.time()
        if state == JobState.COMPLETED:
            job.progress = 1.0
        self._publish(job)

    # -- housekeeping -------------------------------------------------------

    def cleanup_expired(self) -> int:
        """Delete terminal jobs once the configured TTL has elapsed since completion.

        Staged videos unused for as long are forgotten too; their files go once no job
        refers to them.
        """
        cutoff = time.time() - self.settings.job_ttl_hours * 3600
        removed = 0
        for job in self.list_jobs():
            if not job.state.is_terminal or job.finished_at is None or job.finished_at >= cutoff:
                continue
            removed += int(self.delete(job.job_id))
        with self._lock:
            stale = [v.video_id for v in self._videos.values() if v.last_used < cutoff]
        for video_id in stale:
            self.discard_video(video_id)
        with self._lock:
            for path in list(self._undeleted):
                self._release_quietly_locked(path)
            self._remove_kept_folders_locked()
        return removed

    def close(self, timeout: float = 5.0) -> None:
        """Cancel unfinished work and wait up to ``timeout`` for worker cleanup.

        Cancellation is cooperative: a running model call may outlast the timeout. The
        worker releases its managed runner when it exits. Repeated calls can wait again;
        an injected runner is never closed by the manager.
        """
        with self._lock:
            first_close = not self._closed.is_set()
            self._closed.set()
            job_ids = list(self._jobs) if first_close else []
        if first_close:
            for job_id in job_ids:
                self.cancel(job_id)
            self._queue.put(None)
            # Previews queued behind the stop marker would otherwise wait forever; one the
            # worker has started cannot be cancelled and finishes first.
            with self._lock:
                pending = list(self._tasks)
            for task in pending:
                task.future.cancel()
        # A progress callback may request shutdown from the worker itself.
        if threading.current_thread() is not self._worker:
            self._worker.join(timeout=timeout)


def check_detector_model(name: str | None) -> str | None:
    """``name`` if it is a published detector (or None); otherwise a ValueError."""
    if name is not None and name not in DETECTOR_MODELS:
        raise ValueError(f"detector_model must be one of: {', '.join(DETECTOR_MODELS)}")
    return name


def check_action_model(name: str | None) -> str | None:
    """``name`` if it is a published behaviour model (or None); otherwise a ValueError."""
    if name is not None and name not in ACTION_MODELS:
        raise ValueError(f"action_model must be one of: {', '.join(ACTION_MODELS)}")
    return name
