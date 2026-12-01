"""HTTP API for the web UI."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import mimetypes
import os
import queue
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from khoroos.config import (
    MAX_PREVIEW_SECONDS,
    PRESETS,
    VIDEO_SUFFIXES,
    AnalysisParams,
    params_for_preset,
)
from khoroos.pipeline.jobs import Job, JobManager, JobState, StagedVideo, WorkerBusyError

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_SUFFIXES = VIDEO_SUFFIXES


def _manager(request: Request) -> JobManager:
    return request.app.state.jobs


def _job_or_404(request: Request, job_id: str) -> Job:
    job = _manager(request).get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


@router.get("/downloads")
def current_download(request: Request) -> dict[str, Any]:
    """The model download the server is waiting on, if any, so a page can say why it waits.

    ``download`` is null, or has ``kind``, ``repo_id``, ``format``, ``downloaded_bytes``,
    ``total_bytes`` (0 until known) and ``message``, the same in words.
    """
    return {"download": _manager(request).download}


@router.get("/config")
def get_config(request: Request) -> dict[str, Any]:
    """Everything the frontend needs to render its controls.

    Same description ``khoroos info`` prints, so the two surfaces cannot disagree about
    what presets exist or which checkpoints are present.
    """
    from khoroos.environment import describe_environment

    manager = _manager(request)
    if manager.runner_is_injected:
        # Preserve injected metadata while keeping defaults independent of previous jobs.
        analyzer = manager.runner.analyzer
        settings = analyzer.settings.with_overrides(device=request.app.state.settings.device)
        return analyzer.describe_environment(settings=settings)
    # Models the worker loaded for earlier jobs and previews are not this server's defaults.
    return describe_environment(request.app.state.settings)


@router.get("/browse")
def browse(request: Request, path: str | None = None) -> dict[str, Any]:
    """List video files in a server-side directory.

    Farm recordings are routinely multi-gigabyte; uploading them through the browser is
    slow and wasteful when the file already sits on the machine running Khoroos.
    """
    base = Path(path).expanduser() if path else Path.home()
    try:
        base = base.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=f"Cannot open {base}: {exc}") from exc
    if not base.is_dir():
        raise HTTPException(status_code=400, detail="Not a directory")

    directories: list[dict[str, Any]] = []
    videos: list[dict[str, Any]] = []
    try:
        for entry in sorted(base.iterdir(), key=lambda p: p.name.lower()):
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_dir():
                    directories.append({"name": entry.name, "path": str(entry)})
                elif entry.suffix.lower() in ALLOWED_SUFFIXES:
                    videos.append(
                        {
                            "name": entry.name,
                            "path": str(entry),
                            "size_mb": round(entry.stat().st_size / 1e6, 1),
                        }
                    )
            except OSError:
                continue
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=f"Permission denied: {base}") from exc

    return {
        "path": str(base),
        "parent": str(base.parent) if base.parent != base else None,
        "directories": directories,
        "videos": videos,
    }


# ---------------------------------------------------------------------------
# Videos
# ---------------------------------------------------------------------------


def _video_path_on_server(server_path: str) -> Path:
    video_path = Path(server_path).expanduser()
    if not video_path.is_file():
        raise HTTPException(status_code=400, detail=f"No such file: {video_path}")
    if video_path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"Unsupported video type {video_path.suffix}")
    return video_path


def _upload_suffix(file: UploadFile) -> str:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"Unsupported video type {suffix!r}")
    return suffix


async def _receive_upload(file: UploadFile, destination: Path, limit_mb: int) -> None:
    """Write an upload to ``destination`` in chunks, refusing it past ``limit_mb``."""
    limit = limit_mb * 1024 * 1024
    written = 0
    try:
        # "xb": a fresh file only, never one another upload is writing.
        with destination.open("xb") as handle:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > limit:
                    raise HTTPException(
                        status_code=413, detail=f"Upload exceeds the {limit_mb} MB limit."
                    )
                handle.write(chunk)
    except BaseException:
        # Too large, the client gone, or the disk full: a partial upload is no video.
        destination.unlink(missing_ok=True)
        raise


@router.post("/videos")
async def stage_video(
    request: Request,
    file: UploadFile | None = File(None),
    server_path: str | None = Form(None),
) -> dict[str, Any]:
    """Store a video on the server for previews and the analysis that follows them.

    Returns a ``video_id`` that ``/preview/*`` and ``/jobs`` accept in place of a file, so
    a video is uploaded once however many previews come before its analysis.
    """
    from khoroos.video.reader import VideoReadError

    manager = _manager(request)
    if file is None and not server_path:
        raise HTTPException(status_code=400, detail="Provide either a file upload or server_path.")
    if server_path:
        path, name, owned = _video_path_on_server(server_path), None, False
    else:
        assert file is not None
        _upload_suffix(file)
        path = manager.new_staged_path(file.filename or "video")
        try:
            await _receive_upload(file, path, request.app.state.settings.max_upload_mb)
        except BaseException:
            manager.release(path)
            raise
        name, owned = file.filename, True
    try:
        video = await run_in_threadpool(manager.stage_video, path, name or path.name, owned=owned)
    except VideoReadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return video.to_dict()


@router.delete("/videos/{video_id}")
def discard_video(request: Request, video_id: str) -> dict[str, bool]:
    """Forget a stored video. An uploaded copy is deleted once no analysis uses it."""
    if not _manager(request).discard_video(video_id):
        raise HTTPException(status_code=404, detail="Video not found")
    return {"deleted": True}


_VIDEO_GONE = "Video not found; it may have expired. Choose it again."


def _staged_or_404(request: Request, video_id: str) -> StagedVideo:
    video = _manager(request).staged_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail=_VIDEO_GONE)
    return video


@contextlib.contextmanager
def _using_staged_or_404(request: Request, video_id: str) -> Iterator[StagedVideo]:
    """The staged video, kept on disk while the block runs even if it is discarded."""
    with _manager(request).using_staged_video(video_id) as video:
        if video is None:
            raise HTTPException(status_code=404, detail=_VIDEO_GONE)
        yield video


# ---------------------------------------------------------------------------
# Previews
# ---------------------------------------------------------------------------


class PreviewRequest(BaseModel):
    """Settings a preview shares with the analysis it is a preview of."""

    model_config = ConfigDict(extra="forbid")

    video_id: str
    device: str | None = None
    detector_model: str | None = None
    #: The behaviour model the analysis will use; previews do not load it.
    action_model: str | None = None
    preset: str = "balanced"
    detection_confidence: float | None = None
    tracker: str | None = None
    roi: str | None = None
    detection_batch_size: int | None = None

    def params(self) -> AnalysisParams:
        return _build_params(
            self.preset,
            {
                "detection_confidence": self.detection_confidence,
                "tracker": self.tracker,
                "roi": self.roi,
                "detection_batch_size": self.detection_batch_size,
            },
        )


class DetectionPreviewRequest(PreviewRequest):
    #: Time of the frame; None picks one second in, or the middle of a shorter video.
    seconds: float | None = Field(None, ge=0)


class TrackingPreviewRequest(PreviewRequest):
    start_seconds: float = Field(0.0, ge=0)
    duration_seconds: float = Field(5.0, gt=0, le=MAX_PREVIEW_SECONDS)


def _run_preview(request: Request, body: PreviewRequest, work) -> Any:
    """Run ``work(analyzer, path, params)`` on the analysis worker; HTTP errors for failures."""
    from khoroos.video.reader import VideoReadError

    params = body.params()
    try:
        # Held from the lookup until the preview ends, so discarding the video meanwhile
        # cannot delete the file under it.
        with _using_staged_or_404(request, body.video_id) as video:
            return _manager(request).run_preview(
                lambda analyzer: work(analyzer, video.path, params),
                device=body.device,
                detector_model=body.detector_model,
                action_model=body.action_model,
            )
    except WorkerBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, VideoReadError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _jpeg_url(frame, max_width: int | None, quality: int) -> str:
    from khoroos.pipeline.preview import encode_jpeg

    data = base64.b64encode(encode_jpeg(frame, max_width=max_width, quality=quality))
    return "data:image/jpeg;base64," + data.decode("ascii")


@router.post("/preview/detections")
def preview_detections(request: Request, body: DetectionPreviewRequest) -> dict[str, Any]:
    """Detect birds in one frame of a stored video with the given settings.

    Returns every box down to ``score_floor``, so the page can show any confidence without
    another request, and the frame itself as a JPEG data URL.
    """
    from khoroos.pipeline.preview import preview_detections as detect

    preview = _run_preview(
        request,
        body,
        lambda analyzer, path, params: detect(analyzer, path, body.seconds, params),
    )
    payload = preview.to_dict()
    payload["count"] = preview.count(roi=body.params().roi)
    payload["image"] = _jpeg_url(preview.frame, max_width=1280, quality=85)
    return payload


@router.post("/preview/tracking")
def preview_tracking(request: Request, body: TrackingPreviewRequest) -> dict[str, Any]:
    """Detect and track birds for a few seconds of a stored video with the given settings.

    Returns the detector frames as JPEG data URLs with each track's boxes on them.
    """
    from khoroos.pipeline.preview import preview_tracking as track

    preview = _run_preview(
        request,
        body,
        lambda analyzer, path, params: track(
            analyzer, path, body.start_seconds, body.duration_seconds, params
        ),
    )
    payload = preview.to_dict()
    payload["frames"] = [_jpeg_url(frame, None, 75) for frame in preview.frames]
    return payload


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


def _build_params(preset: str, overrides: dict[str, Any]) -> AnalysisParams:
    if preset not in PRESETS:
        raise HTTPException(status_code=400, detail=f"Unknown preset {preset!r}")
    try:
        return params_for_preset(preset, **overrides)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _tracklet_directory(enabled: bool, value: str | None, default: Path) -> str | None:
    """Check destinations before accepting a potentially large upload."""
    if not enabled:
        return None
    try:
        path = Path(value.strip() if value and value.strip() else default).expanduser().resolve()
        ancestor = path
        while not ancestor.exists():
            ancestor = ancestor.parent
        if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
            raise ValueError(f"Directory is not writable: {path}")
        return str(path)
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid tracklet directory: {exc}") from exc


@router.post("/jobs")
async def create_job(
    request: Request,
    file: UploadFile | None = File(None),
    server_path: str | None = Form(None),
    video_id: str | None = Form(None),
    preset: str = Form("balanced"),
    device: str | None = Form(None),
    detector_model: str | None = Form(None),
    action_model: str | None = Form(None),
    max_seconds: float | None = Form(None),
    min_confidence: float | None = Form(None),
    detection_confidence: float | None = Form(None),
    tracker: str | None = Form(None),
    detection_batch_size: int | None = Form(None),
    action_batch_size: int | None = Form(None),
    action_classes: str | None = Form(None),
    behaviour_groups: str | None = Form(None),
    invalid_boxes: str | None = Form(None),
    roi: str | None = Form(None),
    render_overlay: bool = Form(False),
    save_raw_tracklets: bool = Form(False),
    raw_tracklets_dir: str | None = Form(None),
    save_classified_tracklets: bool = Form(False),
    classified_tracklets_dir: str | None = Form(None),
) -> dict[str, Any]:
    """Start an analysis from an upload, a path on the server or a stored video."""
    manager = _manager(request)
    settings = request.app.state.settings

    if file is None and not server_path and not video_id:
        raise HTTPException(
            status_code=400, detail="Provide a file upload, server_path or video_id."
        )

    from khoroos.devices import resolve_devices
    from khoroos.pipeline.jobs import check_action_model, check_detector_model

    try:
        requested = device if device is not None else settings.device
        selected_device = ",".join(resolve_devices(requested))
        check_detector_model(detector_model or None)
        check_action_model(action_model or None)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Validated before the upload is consumed: farm recordings run to gigabytes, and
    # writing one to disk only to reject it over a typo'd preset wastes minutes.
    params = _build_params(
        preset,
        {
            "max_duration_seconds": max_seconds,
            "min_confidence": min_confidence,
            "detection_confidence": detection_confidence,
            "tracker": tracker,
            "detection_batch_size": detection_batch_size,
            "action_batch_size": action_batch_size,
            "action_classes": action_classes,
            "behaviour_groups": behaviour_groups,
            "invalid_boxes": invalid_boxes,
            "roi": roi,
            "raw_tracklets_dir": _tracklet_directory(
                save_raw_tracklets, raw_tracklets_dir, settings.cache_dir / "tracklets" / "raw"
            ),
            "classified_tracklets_dir": _tracklet_directory(
                save_classified_tracklets,
                classified_tracklets_dir,
                settings.cache_dir / "tracklets" / "classified",
            ),
        },
    )

    holding = contextlib.ExitStack()
    if video_id:
        # Held until the job refers to it, so a discard meanwhile cannot delete it.
        staged = holding.enter_context(_using_staged_or_404(request, video_id))
        video_path, original_name = staged.path, staged.name
    elif server_path:
        video_path = _video_path_on_server(server_path)
        original_name = video_path.name
    else:
        assert file is not None
        suffix = _upload_suffix(file)
        uploads = settings.jobs_dir / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        # A fresh name per upload: two uploads of one file must not share, and so overwrite
        # or delete, each other's copy.
        stem = Path(file.filename or "video").stem
        video_path = uploads / f"{stem}-{uuid.uuid4().hex[:12]}{suffix}"
        await _receive_upload(file, video_path, settings.max_upload_mb)
        original_name = file.filename or video_path.name

    try:
        with holding:
            job = manager.create_job(
                video_path=video_path,
                original_filename=original_name,
                params=params,
                render_overlay=render_overlay,
                device=selected_device,
                detector_model=detector_model or None,
                action_model=action_model or None,
                owns_video=file is not None and not video_id and not server_path,
            )
    except BaseException:
        # An upload no job took would otherwise stay on disk for good.
        if file is not None and not video_id and not server_path:
            video_path.unlink(missing_ok=True)
        raise
    return job.status_dict()


@router.get("/jobs")
def list_jobs(request: Request) -> dict[str, Any]:
    return {"jobs": [job.status_dict() for job in _manager(request).list_jobs()]}


@router.get("/jobs/{job_id}")
def get_job(request: Request, job_id: str) -> dict[str, Any]:
    return _job_or_404(request, job_id).status_dict()


@router.post("/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str) -> dict[str, Any]:
    _job_or_404(request, job_id)
    cancelled = _manager(request).cancel(job_id)
    if not cancelled:
        raise HTTPException(status_code=409, detail="Job already finished.")
    return {"cancelled": True}


#: Seconds a progress stream may stay quiet before it repeats the job's status.
HEARTBEAT_SECONDS = 5.0


@router.get("/jobs/{job_id}/events")
async def job_events(request: Request, job_id: str) -> StreamingResponse:
    """Server-sent events carrying progress until the job reaches a terminal state."""
    manager = _manager(request)
    _job_or_404(request, job_id)
    subscription = manager.subscribe(job_id)

    async def stream():
        loop = asyncio.get_running_loop()
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    payload = await loop.run_in_executor(
                        None, subscription.get, True, HEARTBEAT_SECONDS
                    )
                except queue.Empty:
                    # The status again, not a comment: it keeps proxies from closing the
                    # connection, and the page takes a silent stream as one held back by a
                    # proxy (see followJob) and fetches the status itself instead.
                    job = manager.get(job_id)
                    if job is None:
                        break
                    payload = job.status_dict()

                yield f"data: {json.dumps(payload)}\n\n"
                if payload.get("state") in {
                    JobState.COMPLETED.value,
                    JobState.FAILED.value,
                    JobState.CANCELLED.value,
                }:
                    break
        finally:
            manager.unsubscribe(job_id, subscription)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        # no-transform: a proxy that compresses the stream has to buffer it to do so.
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@router.get("/jobs/{job_id}/result")
def get_result(request: Request, job_id: str, include_tracks: bool = True) -> JSONResponse:
    job = _job_or_404(request, job_id)
    if job.result is None:
        raise HTTPException(status_code=409, detail=f"Job is {job.state.value}, not completed.")
    return JSONResponse(job.result.to_dict(include_tracks=include_tracks))


@router.get("/jobs/{job_id}/video")
def get_video(request: Request, job_id: str, annotated: bool = False) -> FileResponse:
    """Serve the source or annotated video.

    ``FileResponse`` handles HTTP range requests, which the player needs in order to seek
    when the user clicks the timeline.
    """
    job = _job_or_404(request, job_id)
    path = job.overlay_path if annotated else job.video_path
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Video not available")

    media_type = mimetypes.guess_type(path.name)[0] or "video/mp4"
    return FileResponse(path, media_type=media_type, filename=path.name)


@router.get("/jobs/{job_id}/export/{artifact}")
def download_export(request: Request, job_id: str, artifact: str) -> FileResponse:
    """Download one of the generated export files."""
    job = _job_or_404(request, job_id)
    if job.result is None:
        raise HTTPException(status_code=409, detail="Job has not completed.")

    from khoroos.statistics.export import BUNDLE_FILES

    # The annotated video streams from its own endpoint.
    filenames = {key: name for key, name in BUNDLE_FILES.items() if key != "overlay"}
    if artifact not in filenames:
        raise HTTPException(status_code=404, detail=f"Unknown export {artifact!r}")

    path = _manager(request).job_dir(job_id) / filenames[artifact]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Export not found")
    return FileResponse(path, filename=f"{Path(job.original_filename).stem}-{filenames[artifact]}")


@router.delete("/jobs/{job_id}")
def delete_job(request: Request, job_id: str) -> dict[str, bool]:
    manager = _manager(request)
    try:
        deleted = manager.delete(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"deleted": True}
