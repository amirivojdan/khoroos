"""The analysis orchestrator: video file in, :class:`AnalysisResult` out.

Runs as a generator of :class:`ProgressEvent` so the CLI and the web UI can both render
progress from the same source, then yields the finished result last.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np

from khoroos.annotations import Detections
from khoroos.config import (
    AnalysisParams,
    Settings,
    get_settings,
    params_for_preset,
)
from khoroos.interfaces import (
    Detector,
    VideoClassifier,
    VideoReader,
    component_name,
    default_confidence,
    model_card,
)
from khoroos.models.card import per_class_f1, per_class_support
from khoroos.models.selection import SelectedClasses
from khoroos.pipeline.classification import classify_clips, extract_batch
from khoroos.pipeline.components import PipelineComponents
from khoroos.pipeline.provenance import run_provenance
from khoroos.pipeline.types import (
    ActionPrediction,
    AnalysisResult,
    ModelInfo,
    ProgressEvent,
    Track,
    Tracklet,
    VideoInfo,
)
from khoroos.video.tracklet_export import TrackletExporter

logger = logging.getLogger(__name__)

#: Clips decoded in one pass in the classify stage, in time order (see
#: :func:`~khoroos.tracking.tracklets.extract_clips`); at least one classifier batch.
CLIPS_PER_DECODE = 32

# Relative cost of each stage, used to turn per-stage progress into one overall bar.
_STAGE_WEIGHTS = {
    "probe": 0.01,
    "detect": 0.45,
    "track": 0.02,
    "clips": 0.12,
    "classify": 0.35,
    "metrics": 0.05,
}


def _cumulative_offsets() -> dict[str, float]:
    """Starting offset of each stage on the overall bar.

    Computed once, so a stage's end and the next stage's start are the *same* float.
    Re-summing the weights per event instead lets floating-point ordering make the bar
    tick backwards between stages.
    """
    offsets: dict[str, float] = {}
    running = 0.0
    for stage, weight in _STAGE_WEIGHTS.items():
        offsets[stage] = running
        running += weight
    return offsets


_STAGE_OFFSETS = _cumulative_offsets()


class CancelledError(RuntimeError):
    """Raised when a caller-supplied cancel check fires."""


class VideoAnalyzer:
    """Holds the loaded models so repeated analyses do not reload their weights.

    ``action_model`` and ``action_format`` choose the behaviour model and its weight format
    (see ``khoroos.ACTION_MODELS``), and ``detector_model`` and ``detector_format`` the
    detector (see ``khoroos.DETECTOR_MODELS``); they override the same fields of ``settings``.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        detector: Detector | None = None,
        recognizer: VideoClassifier | None = None,
        components: PipelineComponents | None = None,
        *,
        action_model: str | None = None,
        action_format: str | None = None,
        detector_model: str | None = None,
        detector_format: str | None = None,
    ) -> None:
        if recognizer is not None and (action_model or action_format):
            raise ValueError(
                "action_model and action_format select a built-in model; they cannot be "
                "combined with an injected recognizer."
            )
        if detector is not None and (detector_model or detector_format):
            raise ValueError(
                "detector_model and detector_format select a built-in detector; they cannot "
                "be combined with an injected detector."
            )
        self.settings = (settings or get_settings()).with_overrides(
            action_model=action_model,
            action_format=action_format,
            detector_model=detector_model,
            detector_format=detector_format,
        )
        self._detector = detector
        self._recognizer = recognizer
        self.components = components or PipelineComponents()

    @property
    def detector(self) -> Detector:
        if self._detector is None:
            from khoroos.models.parallel import build_detector

            self._detector = build_detector(self.settings)
        return self._detector

    @property
    def recognizer(self) -> VideoClassifier:
        if self._recognizer is None:
            from khoroos.models.parallel import build_recognizer

            self._recognizer = build_recognizer(self.settings)
        return self._recognizer

    def open_video(self, path: str | Path) -> VideoReader:
        """Open ``path`` with the components' reader, decoding on ``Settings.decode_device``.

        A custom ``source_factory`` is called with the path alone and decides for itself.
        """
        from khoroos.video.reader import VideoSource

        factory = self.components.source_factory
        if factory is VideoSource:
            return VideoSource(path, device=self.settings.decode_device)
        return factory(path)

    def fetch_models(self) -> None:
        """Download any model checkpoint this analyzer will load and does not have yet.

        Models load on first use, so a missing behaviour model would otherwise be downloaded
        part-way through an analysis, after detection and tracking. Models supplied by the
        caller, or already loaded, are left alone.
        """
        from khoroos.models.registry import fetch_checkpoint

        if self._detector is None:
            fetch_checkpoint("detector", self.settings)
        if self._recognizer is None:
            fetch_checkpoint("action", self.settings)

    def close(self) -> None:
        """Drop loaded models and the device worker threads a multi-device model holds.

        The analyzer reloads on next use, so this is about releasing hardware promptly —
        the web worker calls it before loading the same models onto a different device.
        """
        models = (self._detector, self._recognizer)
        self._detector = self._recognizer = None
        # Attempt both cleanups even if a custom component raises. Detaching first also
        # makes a repeated close harmless after a partially failed cleanup.
        with ExitStack() as cleanup:
            for model in reversed(models):
                close = getattr(model, "close", None)
                if close is not None:
                    cleanup.callback(close)

    def __enter__(self) -> VideoAnalyzer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def describe_environment(self, *, settings: Settings | None = None) -> dict[str, Any]:
        """Describe models without loading them, optionally using presentation settings.

        A web application can supply its configured device default while retaining metadata
        from this analyzer's injected components. Neither settings object is mutated.
        """
        from khoroos.environment import describe_environment

        return describe_environment(
            settings if settings is not None else self.settings,
            classifier=self._recognizer,
            detector=self._detector,
        )

    # -- previews -----------------------------------------------------------

    def preview_detections(
        self,
        video_path: str | Path,
        seconds: float | None = None,
        params: AnalysisParams | None = None,
        preset: str = "balanced",
    ):
        """Detect birds in one frame; see :func:`khoroos.pipeline.preview.preview_detections`."""
        from khoroos.pipeline.preview import preview_detections

        return preview_detections(self, video_path, seconds, params, preset)

    def preview_tracking(
        self,
        video_path: str | Path,
        start_seconds: float = 0.0,
        duration_seconds: float = 5.0,
        params: AnalysisParams | None = None,
        preset: str = "balanced",
        frame_width: int | None = 800,
    ):
        """Detect and track a few seconds; see :func:`khoroos.pipeline.preview.preview_tracking`."""
        from khoroos.pipeline.preview import preview_tracking

        return preview_tracking(
            self, video_path, start_seconds, duration_seconds, params, preset, frame_width
        )

    # -- main entry points -------------------------------------------------

    def analyze(
        self,
        video_path: str | Path,
        params: AnalysisParams | None = None,
        preset: str = "balanced",
        on_progress: Callable[[ProgressEvent], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> AnalysisResult:
        """Analyse a video, returning the finished result."""
        result: AnalysisResult | None = None
        for item in self.iter_analyze(video_path, params, preset, should_cancel=should_cancel):
            if isinstance(item, ProgressEvent):
                if on_progress is not None:
                    on_progress(item)
            else:
                result = item
        if result is None:
            raise RuntimeError("Pipeline finished without producing a result")
        return result

    def iter_analyze(
        self,
        video_path: str | Path,
        params: AnalysisParams | None = None,
        preset: str = "balanced",
        should_cancel: Callable[[], bool] | None = None,
    ) -> Iterator[ProgressEvent | AnalysisResult]:
        """Run the pipeline, yielding progress events then the final result."""
        params = params or params_for_preset(preset)
        yield ProgressEvent("probe", 0.0, "Opening video")
        source = self.open_video(video_path)
        try:
            yield from self._run(source, params, should_cancel)
        finally:
            source.close()

    def _run(
        self,
        source: VideoReader,
        params: AnalysisParams,
        should_cancel: Callable[[], bool] | None,
    ) -> Iterator[ProgressEvent | AnalysisResult]:
        """Coordinate stages for an open source; iter_analyze owns its lifetime."""
        started = time.perf_counter()
        warnings: list[str] = []
        if params.detection_confidence is None:
            # Resolved here, so results record the threshold that was actually used.
            params = params.model_copy(
                update={"detection_confidence": default_confidence(self.detector)}
            )

        def check_cancel() -> None:
            if should_cancel is not None and should_cancel():
                raise CancelledError("Analysis cancelled.")

        def progress(stage: str, fraction: float, message: str = "", **detail):
            overall = _STAGE_OFFSETS[stage] + _STAGE_WEIGHTS[stage] * min(max(fraction, 0.0), 1.0)
            return ProgressEvent(
                stage=stage, progress=min(overall, 1.0), message=message, detail=detail
            )

        selected = (
            SelectedClasses(self.recognizer, params.action_classes)
            if params.action_classes is not None
            else None
        )

        info = source.info
        tracklet_exporter = TrackletExporter(params, info.filename)
        yield progress(
            "probe",
            1.0,
            f"{info.width}x{info.height}, {info.fps:.1f} fps, {info.duration_seconds:.1f}s",
            video=info.to_dict(),
        )

        max_frames = None
        if params.max_duration_seconds is not None:
            max_frames = max(1, int(np.ceil(params.max_duration_seconds * info.fps)))

        limit = info.num_frames if max_frames is None else min(info.num_frames, max_frames)
        analyzed_info = VideoInfo(
            filename=info.filename,
            fps=info.fps,
            duration_seconds=min(info.duration_seconds, limit / info.fps),
            width=info.width,
            height=info.height,
            num_frames=limit,
        )

        # -- 2. detect + 3. track -------------------------------------------
        params = resolve_track_max_age(params, info.fps)
        tracker = self.components.tracker_factory(params)
        detect_threshold = detection_threshold(tracker, params)
        frame_counts: list[tuple[float, int]] = []
        dropped_boxes = 0
        # The detector still sees the whole frame at the scale it was trained on; the region
        # decides which of its findings are ours.
        region = None if params.roi is None else roi_pixels(params.roi, info.width, info.height)
        outside_region = 0

        total_detect_frames = max(1, len(range(0, limit, params.detection_stride)))
        done = 0
        detect_started = time.perf_counter()

        yield progress("detect", 0.0, "Detecting birds")
        for indices, frames in source.iter_batches(
            batch_size=params.detection_batch_size,
            stride=params.detection_stride,
            max_frames=max_frames,
        ):
            check_cancel()
            detections = self.detector.detect(
                frames,
                confidence_threshold=detect_threshold,
                nms_threshold=params.nms_threshold,
                box_padding=params.box_padding,
            )
            for frame_index, raw in zip(indices, detections, strict=True):
                frame = screen_detections(raw, params, region)
                dropped_boxes += frame.dropped
                outside_region += frame.outside
                t = source.time_of(frame_index)
                frame_counts.append((t, int(frame.confident.sum())))
                tracker.update(frame_index, t, frame.boxes, frame.scores)

            done += len(indices)
            elapsed = time.perf_counter() - detect_started
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total_detect_frames - done) / rate if rate > 0 else None
            yield progress(
                "detect",
                done / total_detect_frames,
                f"Detecting birds — frame {done}/{total_detect_frames}",
                frames_done=done,
                frames_total=total_detect_frames,
                fps=round(rate, 2),
                eta_s=round(eta, 1) if eta else None,
            )

        summary: dict[str, Any] = {"track_max_age_frames": params.track_max_age}
        if dropped_boxes:
            warnings.append(f"Dropped {dropped_boxes} invalid detection boxes.")
        if region is not None:
            kept = sum(count for _, count in frame_counts)
            summary["detections_in_region"] = kept
            summary["detections_outside_region"] = outside_region
            if not kept:
                warnings.append(
                    "No detections fell inside the region of interest; check that it covers "
                    "the part of the frame the birds are in."
                )

        yield progress("track", 0.5, "Linking detections into tracks")
        tracks: list[Track] = tracker.finalize()
        if not tracks:
            warnings.append("No confirmed tracks were produced.")
        yield progress("track", 1.0, f"{len(tracks)} birds tracked", n_tracks=len(tracks))

        # -- 4. tracklet windows -------------------------------------------
        yield progress("clips", 0.0, "Selecting stable clips")
        tracklets: list[Tracklet] = []
        reject_totals: dict[str, int] = {}
        # Why each track long enough for a clip got none: the reason most of its windows failed.
        unclipped: dict[str, int] = {}
        for i, track in enumerate(tracks):
            check_cancel()
            built, rejects = self.components.tracklet_builder(
                track, params, analyzed_info.fps, analyzed_info.width, analyzed_info.height
            )
            tracklets.extend(built)
            for key, value in rejects.items():
                reject_totals[key] = reject_totals.get(key, 0) + value
            if not built and any(rejects.values()):
                reason = max(rejects, key=lambda key: rejects[key])
                unclipped[reason] = unclipped.get(reason, 0) + 1
            if i % 10 == 0:
                yield progress("clips", (i + 1) / max(1, len(tracks)), "Selecting stable clips")

        total_windows = len(tracklets) + sum(reject_totals.values())
        summary["clips_accepted"] = len(tracklets)
        summary["clips_rejected"] = reject_totals
        if total_windows:
            reject_share = sum(reject_totals.values()) / total_windows
            if reject_share > 0.5:
                reasons = ", ".join(
                    f"{count} {reason}"
                    for reason, count in sorted(reject_totals.items(), key=lambda kv: -kv[1])
                    if count
                )
                warnings.append(
                    f"{reject_share:.0%} of candidate clips were rejected as unstable or "
                    f"outside the crop geometry limits ({reasons})."
                )
        clipped = len({t.track_id for t in tracklets})
        eligible = clipped + sum(unclipped.values())
        summary["tracks"] = len(tracks)
        summary["tracks_classified"] = clipped
        summary["tracks_without_clips"] = unclipped
        if not tracklets:
            warnings.append(
                "No clips passed the stability and size gates; no actions were classified."
            )
        elif eligible and clipped < 0.5 * eligible:
            warnings.append(_unclassified_warning(clipped, eligible, unclipped, params))
        yield progress(
            "clips",
            1.0,
            f"{len(tracklets)} clips selected",
            n_tracklets=len(tracklets),
            rejects=reject_totals,
        )

        # -- 5. classify ----------------------------------------------------
        predictions: list[ActionPrediction] = []
        classes: list[str] = []
        if tracklets:
            recognizer = selected or SelectedClasses(self.recognizer)
            classes = list(recognizer.classes)
            batch_size = params.action_batch_size
            classify_started = time.perf_counter()

            yield progress("classify", 0.0, "Recognising actions")
            # Clips are decoded in groups that follow the video's time, not the tracks: a
            # group's clips then share most of their frames, and one pass decodes them all.
            # Groups are larger than the classifier's batch, which is small by default, so
            # each pass serves several batches. Results keep the tracklets' order, and
            # exported clips their names.
            order = sorted(
                range(len(tracklets)), key=lambda i: (tracklets[i].frame_indices[0], i)
            )
            group_size = max(batch_size, CLIPS_PER_DECODE)
            groups = [order[i : i + group_size] for i in range(0, len(order), group_size)]
            extract = self.components.clip_extractor

            def decode(group: list[int]) -> list:
                chosen = [tracklets[i] for i in group]
                return extract_batch(source, chosen, recognizer.num_frames, extract)

            indexed: list[tuple[int, ActionPrediction]] = []
            done_clips = 0
            # One thread decodes the next group while the models classify this one;
            # decoding releases the GIL, so the two overlap. A GPU decoder works only on the
            # thread that opened it, so it decodes each group in turn here instead.
            ahead = not getattr(source, "thread_bound", False)
            with ThreadPoolExecutor(1, thread_name_prefix="khoroos-decode") as decoder:
                upcoming = decoder.submit(decode, groups[0]) if ahead else None
                for number, group in enumerate(groups):
                    check_cancel()
                    group_clips = upcoming.result() if upcoming is not None else decode(group)
                    if ahead and number + 1 < len(groups):
                        upcoming = decoder.submit(decode, groups[number + 1])
                    for first in range(0, len(group), batch_size):
                        batch = group[first : first + batch_size]
                        indexed.extend(
                            classify_clips(
                                [tracklets[i] for i in batch],
                                group_clips[first : first + batch_size],
                                recognizer,
                                indices=batch,
                                min_confidence=params.min_confidence,
                                exporter=tracklet_exporter,
                                check_cancel=check_cancel,
                            )
                        )

                        done_clips += len(batch)
                        elapsed = time.perf_counter() - classify_started
                        rate = done_clips / elapsed if elapsed > 0 else 0.0
                        eta = (len(tracklets) - done_clips) / rate if rate > 0 else None
                        yield progress(
                            "classify",
                            done_clips / len(tracklets),
                            f"Recognising actions — clip {done_clips}/{len(tracklets)}",
                            clips_done=done_clips,
                            clips_total=len(tracklets),
                            clips_per_s=round(rate, 2),
                            eta_s=round(eta, 1) if eta else None,
                        )
            predictions = [prediction for _, prediction in sorted(indexed, key=lambda x: x[0])]

        # -- 6. metrics -----------------------------------------------------
        yield progress("metrics", 0.2, "Computing descriptive statistics")

        card = model_card(self.recognizer) if tracklets else {}
        f1 = {k: v for k, v in per_class_f1(card).items() if k in classes}
        model_info = ModelInfo(
            detector=component_name(self.detector),
            action=component_name(self.recognizer) if tracklets else "not-run",
            classes=classes,
            per_class_f1=f1,
            per_class_support={k: v for k, v in per_class_support(card).items() if k in classes},
        )

        configured_groups = (
            self.settings.behaviour_groups
            if params.behaviour_groups is None
            else params.behaviour_groups
        )
        groups = {name: list(members) for name, members in configured_groups.items()}
        metrics = self.components.metrics(
            predictions,
            analyzed_info,
            frame_counts,
            classes=classes,
            behaviour_groups=groups,
            bin_seconds=_pick_bin_seconds(analyzed_info.duration_seconds),
        )
        # Nearly every flock video loses some tracks, as birds leave the view or are hidden,
        # so the count is a figure of the run, not a warning; see the outputs guide.
        summary["lost_tracks"] = int(tracker.lost_track_count)

        result = AnalysisResult(
            video=analyzed_info,
            params=params.model_dump()
            | {
                "behaviour_groups": groups,
                "tracklet_exports": tracklet_exporter.directories,
            },
            model=model_info,
            tracks=tracks,
            predictions=predictions,
            metrics=metrics,
            warnings=warnings,
            summary=summary,
            provenance=run_provenance(
                self.settings, self.detector, self.recognizer if tracklets else None
            ),
            frame_counts=frame_counts,
            runtime_seconds=time.perf_counter() - started,
        )

        yield progress("metrics", 1.0, "Done")
        yield result


#: Why a track got no clip, as "N birds ..." would end.
_REASONS = {
    "geometry": "were outside the crop size limits, usually smaller than min_crop_size ({size} px)",
    "unstable": "moved too unsteadily",
    "coverage": "were too often undetected",
    "short": "were seen too briefly",
}


def _unclassified_warning(
    clipped: int, eligible: int, unclipped: dict[str, int], params: AnalysisParams
) -> str:
    """Say that the behaviour statistics cover only some of the tracked birds, and why."""
    reasons = "; ".join(
        f"{count} {_REASONS.get(reason, reason).format(size=params.min_crop_size)}"
        for reason, count in sorted(unclipped.items(), key=lambda kv: -kv[1])
    )
    return (
        f"Only {clipped} of the {eligible} birds tracked long enough for a clip had one "
        f"classified, so the behaviour "
        f"statistics describe those {clipped}; the heat map of all bird-time shows every "
        f"tracked bird. Of the others, {reasons}."
    )


def resolve_track_max_age(params: AnalysisParams, fps: float) -> AnalysisParams:
    """``params`` with ``track_max_age`` in this video's frames, if it was not set directly.

    The tracker's memory is configured in seconds (``track_max_age_seconds``) so that it
    means the same at any frame rate; trackers count frames, so it is converted here, once
    the frame rate is known. Results record the frames used.
    """
    if params.track_max_age is not None:
        return params
    return params.model_copy(update={"track_max_age": params.track_max_age_frames(fps)})


def detection_threshold(tracker: object, params: AnalysisParams) -> float:
    """The score down to which the detector runs for this tracker.

    Trackers such as ByteTrack also use boxes below the confidence threshold to keep
    existing tracks alive. The detector then runs at the tracker's floor; bird counts and the
    region-of-interest summary still count only confident detections.
    """
    assert params.detection_confidence is not None, "resolve the detector's default first"
    floor = getattr(tracker, "detection_floor", None)
    return params.detection_confidence if floor is None else min(floor, params.detection_confidence)


@dataclass(frozen=True, slots=True)
class ScreenedDetections:
    """One frame's detections after the analysis's own checks.

    ``boxes`` and ``scores`` are what the tracker receives: every box the detector returned
    whose centre lies in the region of interest. ``confident`` marks those that reach the
    detection confidence and so count as birds. ``dropped`` counts invalid boxes removed and
    ``outside`` confident boxes removed for lying outside the region.
    """

    boxes: np.ndarray
    scores: np.ndarray
    confident: np.ndarray
    dropped: int = 0
    outside: int = 0


def screen_detections(
    raw: object,
    params: AnalysisParams,
    region: np.ndarray | None,
) -> ScreenedDetections:
    """Validate one frame's detector output and keep the boxes inside ``region``.

    ``region`` is the region of interest as a pixel polygon (:func:`roi_pixels`), or None.
    """
    detected = Detections.coerce(raw, invalid_boxes=params.invalid_boxes)
    boxes, scores = detected
    confident = scores >= params.detection_confidence
    outside = 0
    if region is not None:
        keep = inside_roi(boxes, region)
        outside = int((~keep & confident).sum())
        boxes, scores, confident = boxes[keep], scores[keep], confident[keep]
    return ScreenedDetections(boxes, scores, confident, detected.dropped_count, outside)


def roi_pixels(roi, width: int, height: int) -> np.ndarray:
    """The region's polygon in pixels, ``(N, 2)``, for a frame of this size.

    ``roi`` is a polygon of fractional ``(x, y)`` points, or a rectangle ``(x1, y1, x2, y2)``.
    """
    from khoroos.config import parse_roi

    points = np.asarray(parse_roi(roi), dtype=np.float64)
    return points * np.array([width, height], dtype=np.float64)


def inside_roi(boxes: np.ndarray, region) -> np.ndarray:
    """Mask of boxes whose centre lies within ``region``, a pixel polygon ``(N, 2)``.

    Centre-inside rather than any-overlap: a bird on the boundary belongs to whichever side
    it is mostly on, and its membership does not flicker as the box grows and shrinks
    between frames — which it would if a single overlapping pixel were enough. A centre on
    the boundary counts as inside. Pixel bounds ``(x1, y1, x2, y2)`` are accepted too.
    """
    if len(boxes) == 0:
        return np.zeros(0, dtype=bool)
    polygon = np.asarray(region, dtype=np.float64)
    if polygon.shape == (4,):
        x1, y1, x2, y2 = polygon
        polygon = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    centres = np.stack(
        [(boxes[:, 0] + boxes[:, 2]) / 2.0, (boxes[:, 1] + boxes[:, 3]) / 2.0], axis=1
    ).astype(np.float64)
    return points_in_polygon(centres, polygon)


def points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Mask of ``(M, 2)`` points inside or on the edge of an ``(N, 2)`` polygon (even-odd)."""
    x, y = points[:, 0:1], points[:, 1:2]
    ax, ay = polygon[:, 0], polygon[:, 1]
    bx, by = np.roll(ax, -1), np.roll(ay, -1)
    # A ray to the right crosses an edge whose ends lie on either side of the point's y.
    straddles = (ay > y) != (by > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing_x = ax + (y - ay) * (bx - ax) / (by - ay)
    inside = (straddles & (x < crossing_x)).sum(axis=1) % 2 == 1
    # On an edge: collinear with it and within its extent.
    cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
    scale = np.hypot(bx - ax, by - ay)
    within = (
        (x >= np.minimum(ax, bx) - 1e-9)
        & (x <= np.maximum(ax, bx) + 1e-9)
        & (y >= np.minimum(ay, by) - 1e-9)
        & (y <= np.maximum(ay, by) + 1e-9)
    )
    on_edge = (np.abs(cross) <= 1e-9 * np.maximum(scale, 1.0)) & within
    return inside | on_edge.any(axis=1)


def _pick_bin_seconds(duration: float) -> float:
    """Timeline bin length: at most 120 bins up to an hour, minute bins beyond.

    1 s bins up to a minute (up to 60 bins), 5 s up to ten minutes (120), 30 s up to an hour
    (120), and 60 s for longer recordings, so 60 bins per hour of video.
    """
    if duration <= 60:
        return 1.0
    if duration <= 600:
        return 5.0
    if duration <= 3600:
        return 30.0
    return 60.0


def analyze_video(
    video_path: str | Path,
    preset: str = "balanced",
    params: AnalysisParams | None = None,
    settings: Settings | None = None,
    on_progress: Callable[[ProgressEvent], None] | None = None,
    *,
    detector: Detector | None = None,
    recognizer: VideoClassifier | None = None,
    components: PipelineComponents | None = None,
    action_model: str | None = None,
    action_format: str | None = None,
    detector_model: str | None = None,
    detector_format: str | None = None,
) -> AnalysisResult:
    """Convenience wrapper: analyse one video with freshly loaded models, then release them.

    ``action_model`` (for example ``"videomae-base"``) and ``action_format`` (for example
    ``"onnx-int8"``) choose the behaviour model; see ``khoroos.ACTION_MODELS``.
    ``detector_model`` (for example ``"yolox-l"``) and ``detector_format`` choose the
    detector; see ``khoroos.DETECTOR_MODELS``.
    """
    analyzer = VideoAnalyzer(
        settings=settings,
        detector=detector,
        recognizer=recognizer,
        components=components,
        action_model=action_model,
        action_format=action_format,
        detector_model=detector_model,
        detector_format=detector_format,
    )
    try:
        return analyzer.analyze(
            video_path,
            params=params,
            preset=preset,
            on_progress=on_progress,
        )
    finally:
        # Release the models this call loaded, and the worker threads a multi-device model
        # holds; models the caller passed in remain the caller's to close.
        owned = (
            analyzer._detector if detector is None else None,
            analyzer._recognizer if recognizer is None else None,
        )
        for model in owned:
            close = getattr(model, "close", None)
            if close is not None:
                close()
