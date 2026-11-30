"""Quick looks at what the detector and tracker make of a video, before a full analysis.

A full analysis can take longer than the video itself. These previews run the same
detector, tracker and region-of-interest filtering on one frame, or on a few seconds, so
settings can be checked on the footage they will be used on:

* :func:`preview_detections` detects birds in one frame. It keeps every box down to a low
  score floor, so the effect of any detection confidence can be shown without running the
  detector again: greedy overlap removal keeps the same boxes above a threshold whichever
  lower floor it started from.
* :func:`preview_tracking` detects and tracks for a few seconds, exactly as an analysis
  does over that stretch (the same frame stride, detector threshold, region filter and
  tracker), and returns the frames with each track's boxes.

Both take a :class:`~khoroos.pipeline.analyze.VideoAnalyzer` and use its detector and
components, so a custom detector or tracker is previewed as it will run. Neither loads the
action model.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from khoroos.config import (
    MAX_PREVIEW_SECONDS,
    PREVIEW_SCORE_FLOOR,
    AnalysisParams,
    params_for_preset,
)
from khoroos.interfaces import component_name, default_confidence
from khoroos.pipeline.analyze import (
    detection_threshold,
    inside_roi,
    resolve_track_max_age,
    roi_pixels,
    screen_detections,
)
from khoroos.pipeline.types import Track

if TYPE_CHECKING:
    from khoroos.pipeline.analyze import VideoAnalyzer


@dataclass(slots=True)
class DetectionPreview:
    """The detector's boxes on one frame.

    ``boxes`` (``xyxy`` source pixels) and ``scores`` hold every box scoring at least
    ``score_floor``, after overlap removal and box padding, across the whole frame.
    ``detection_confidence`` is the threshold an analysis with the same settings would use.
    """

    frame_index: int
    time_seconds: float
    frame: np.ndarray  # (H, W, 3) uint8 RGB at the source resolution
    boxes: np.ndarray
    scores: np.ndarray
    detection_confidence: float
    score_floor: float
    detector: str
    runtime_seconds: float

    def count(
        self,
        confidence: float | None = None,
        roi=None,
    ) -> int:
        """Birds counted at ``confidence`` (default: the analysis threshold) within ``roi``.

        ``roi`` takes any form ``AnalysisParams.roi`` does: polygon points or a rectangle.
        """
        threshold = self.detection_confidence if confidence is None else confidence
        if threshold < self.score_floor:
            raise ValueError(f"the preview kept boxes down to {self.score_floor} only")
        keep = self.scores >= threshold
        if roi is not None:
            height, width = self.frame.shape[:2]
            keep &= inside_roi(self.boxes, roi_pixels(roi, width, height))
        return int(keep.sum())

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible description, without the frame's pixels."""
        height, width = self.frame.shape[:2]
        return {
            "frame_index": self.frame_index,
            "time_s": round(self.time_seconds, 3),
            "width": width,
            "height": height,
            "detector": self.detector,
            "detection_confidence": self.detection_confidence,
            "score_floor": self.score_floor,
            "runtime_s": round(self.runtime_seconds, 3),
            "boxes": np.round(self.boxes, 1).tolist(),
            "scores": np.round(self.scores, 4).tolist(),
        }


@dataclass(slots=True)
class TrackingPreview:
    """Tracks over a few seconds, with the frames the detector saw.

    ``frame_indices`` are the detector frames (every ``detection_stride``-th source frame
    from the start). ``detections[k]`` holds the boxes and scores the tracker received on
    frame ``k``: those inside the region of interest, down to the tracker's floor.
    ``tracks`` are the confirmed tracks; each observation's box is where the tracker placed
    the bird on that frame. ``frames`` are the frames, scaled to ``frame_width`` if one was
    given (boxes stay in source pixels), or empty if frames were not kept.
    """

    start_seconds: float
    fps: float
    width: int
    height: int
    frame_indices: list[int]
    times: list[float]
    detections: list[tuple[np.ndarray, np.ndarray]]
    tracks: list[Track]
    detection_confidence: float
    detection_threshold: float
    tracker: str
    detector: str
    lost_track_count: int
    runtime_seconds: float
    frames: list[np.ndarray] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """Counts that describe how well the tracker kept identities over the clip.

        ``tracks_started_late`` counts tracks whose first box is more than a second into
        the clip: a bird coming into view, or a bird given a new identity.
        """
        frames = max(1, len(self.frame_indices))
        tracked = sum(len(track) for track in self.tracks)
        confident = sum(
            int((scores >= self.detection_confidence).sum()) for _, scores in self.detections
        )
        late = 0
        if self.times:
            cutoff = self.times[0] + 1.0
            late = sum(1 for track in self.tracks if track.start_seconds > cutoff)
        return {
            "frames": len(self.frame_indices),
            "tracks": len(self.tracks),
            "mean_tracked_per_frame": round(tracked / frames, 2),
            "mean_detected_per_frame": round(confident / frames, 2),
            "tracks_started_late": late,
            "lost_tracks": self.lost_track_count,
        }

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible description, without the frames' pixels."""
        position = {index: k for k, index in enumerate(self.frame_indices)}
        return {
            "start_s": round(self.start_seconds, 3),
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "frame_indices": self.frame_indices,
            "times": [round(t, 3) for t in self.times],
            "detector": self.detector,
            "tracker": self.tracker,
            "detection_confidence": self.detection_confidence,
            "detection_threshold": self.detection_threshold,
            "runtime_s": round(self.runtime_seconds, 3),
            "summary": self.summary(),
            "detections": [
                {"boxes": np.round(boxes, 1).tolist(), "scores": np.round(scores, 4).tolist()}
                for boxes, scores in self.detections
            ],
            # Observations as [position in frame_indices, x1, y1, x2, y2].
            "tracks": [
                {
                    "id": track.track_id,
                    "boxes": [
                        [position[o.frame_index], *(round(float(v), 1) for v in o.box)]
                        for o in track.observations
                        if o.frame_index in position
                    ],
                }
                for track in self.tracks
            ],
        }


def preview_detections(
    analyzer: VideoAnalyzer,
    video_path: str | Path,
    seconds: float | None = None,
    params: AnalysisParams | None = None,
    preset: str = "balanced",
) -> DetectionPreview:
    """Detect birds in the frame at ``seconds`` (default: one second in, or the middle).

    Uses ``params``' overlap threshold, box padding and invalid-box policy. The region of
    interest is not applied, so the boxes outside it can be shown; :meth:`DetectionPreview.count`
    applies one.
    """
    params = _resolve(analyzer, params, preset)
    source = analyzer.components.source_factory(video_path)
    try:
        info = source.info
        if seconds is None:
            seconds = min(1.0, info.duration_seconds / 2)
        index = _frame_at(seconds, info.fps, info.num_frames)
        started = time.perf_counter()
        frame = source.get_frames([index])
        floor = min(PREVIEW_SCORE_FLOOR, params.detection_confidence)
        raw = analyzer.detector.detect(
            frame,
            confidence_threshold=floor,
            nms_threshold=params.nms_threshold,
            box_padding=params.box_padding,
        )[0]
        screened = screen_detections(raw, params, None)
        runtime = time.perf_counter() - started
        return DetectionPreview(
            frame_index=index,
            time_seconds=source.time_of(index),
            frame=_to_hwc(frame[0]),
            boxes=screened.boxes.astype(np.float32).reshape(-1, 4),
            scores=screened.scores.astype(np.float32).reshape(-1),
            detection_confidence=float(params.detection_confidence),
            score_floor=floor,
            detector=component_name(analyzer.detector),
            runtime_seconds=runtime,
        )
    finally:
        source.close()


def preview_tracking(
    analyzer: VideoAnalyzer,
    video_path: str | Path,
    start_seconds: float = 0.0,
    duration_seconds: float = 5.0,
    params: AnalysisParams | None = None,
    preset: str = "balanced",
    frame_width: int | None = 800,
) -> TrackingPreview:
    """Detect and track birds for ``duration_seconds`` from ``start_seconds``.

    Runs as an analysis would over that stretch. ``frame_width`` scales the frames kept for
    display (``None`` keeps none).
    """
    if not 0 < duration_seconds <= MAX_PREVIEW_SECONDS:
        raise ValueError(f"duration_seconds must be within 0 and {MAX_PREVIEW_SECONDS:g}")
    params = _resolve(analyzer, params, preset)
    source = analyzer.components.source_factory(video_path)
    try:
        info = source.info
        start = _frame_at(start_seconds, info.fps, info.num_frames)
        stop = min(info.num_frames, start + max(1, int(np.ceil(duration_seconds * info.fps))))
        indices = list(range(start, stop, params.detection_stride))

        started = time.perf_counter()
        params = resolve_track_max_age(params, info.fps)
        tracker = analyzer.components.tracker_factory(params)
        threshold = detection_threshold(tracker, params)
        region = None if params.roi is None else roi_pixels(params.roi, info.width, info.height)
        detections: list[tuple[np.ndarray, np.ndarray]] = []
        frames: list[np.ndarray] = []
        for batch_start in range(0, len(indices), params.detection_batch_size):
            batch = indices[batch_start : batch_start + params.detection_batch_size]
            images = source.get_frames(batch)
            outputs = analyzer.detector.detect(
                images,
                confidence_threshold=threshold,
                nms_threshold=params.nms_threshold,
                box_padding=params.box_padding,
            )
            for frame_index, image, raw in zip(batch, images, outputs, strict=True):
                screened = screen_detections(raw, params, region)
                tracker.update(
                    frame_index, source.time_of(frame_index), screened.boxes, screened.scores
                )
                detections.append((screened.boxes.reshape(-1, 4), screened.scores.reshape(-1)))
                if frame_width is not None:
                    frames.append(_scaled(_to_hwc(image), frame_width))
        tracks = tracker.finalize()
        return TrackingPreview(
            start_seconds=source.time_of(start),
            fps=info.fps,
            width=info.width,
            height=info.height,
            frame_indices=indices,
            times=[source.time_of(i) for i in indices],
            detections=detections,
            tracks=tracks,
            detection_confidence=float(params.detection_confidence),
            detection_threshold=float(threshold),
            tracker=params.tracker,
            detector=component_name(analyzer.detector),
            lost_track_count=int(getattr(tracker, "lost_track_count", 0)),
            runtime_seconds=time.perf_counter() - started,
            frames=frames,
        )
    finally:
        source.close()


def encode_jpeg(frame: np.ndarray, max_width: int | None = None, quality: int = 80) -> bytes:
    """JPEG bytes of an ``(H, W, 3)`` RGB frame, scaled down to ``max_width`` if wider."""
    from PIL import Image

    image = Image.fromarray(frame)
    if max_width is not None and image.width > max_width:
        image = image.resize(
            (max_width, max(1, round(image.height * max_width / image.width))),
            Image.Resampling.BILINEAR,
        )
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _resolve(analyzer: VideoAnalyzer, params: AnalysisParams | None, preset: str) -> AnalysisParams:
    params = params or params_for_preset(preset)
    if params.detection_confidence is None:
        params = params.model_copy(
            update={"detection_confidence": default_confidence(analyzer.detector)}
        )
    return params


def _frame_at(seconds: float, fps: float, num_frames: int) -> int:
    if seconds < 0:
        raise ValueError("seconds must not be negative")
    return min(num_frames - 1, int(round(seconds * fps)))


def _to_hwc(frame: Any) -> np.ndarray:
    """``(C, H, W)`` uint8 tensor or array as a contiguous ``(H, W, C)`` array."""
    array = frame.cpu().numpy() if hasattr(frame, "cpu") else np.asarray(frame)
    return np.ascontiguousarray(array.transpose(1, 2, 0))


def _scaled(frame: np.ndarray, width: int) -> np.ndarray:
    if frame.shape[1] <= width:
        return frame
    from PIL import Image

    height = max(1, round(frame.shape[0] * width / frame.shape[1]))
    image = Image.fromarray(frame).resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(image)


__all__ = [
    "MAX_PREVIEW_SECONDS",
    "PREVIEW_SCORE_FLOOR",
    "DetectionPreview",
    "TrackingPreview",
    "encode_jpeg",
    "preview_detections",
    "preview_tracking",
]
