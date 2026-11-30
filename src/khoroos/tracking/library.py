"""Trackers from the ``trackers`` package (Roboflow, Apache-2.0), behind Khoroos's interface.

The package provides ByteTrack, OC-SORT, BoT-SORT, C-BIoU and McByte;
:data:`khoroos.config.TRACKERS` lists the names Khoroos uses.

Khoroos calls a tracker once per detector frame, so the library tracker runs in its
fixed-rate mode: one Kalman step per call. Its settings are mapped from
:class:`~khoroos.config.AnalysisParams` so they mean the same as for Khoroos's own tracker:

* ``track_max_age`` (video frames, from ``track_max_age_seconds`` at the video's frame rate)
  becomes the number of detector frames a lost track is kept, as for
  :class:`~khoroos.tracking.tracker.BirdTracker`;
* ``track_min_hits`` is the number of matched detections before a track is confirmed;
* ``detection_confidence`` is the score a detection needs to start a track, and the line
  between high- and low-confidence detections in two-stage trackers;
* camera motion compensation is off: farm cameras are fixed, and Khoroos does not pass frames.

Matching thresholds keep the values each method's authors chose; ``tracker_options`` can set
any constructor argument. The library reports a track only once it is confirmed; the
adapter keeps the boxes of each unconfirmed track and adds them when it is confirmed, so a
track starts at the bird's first detection, as with Khoroos's own tracker.

Each observation records the tracker's Kalman estimate of the box after the update, as
:class:`~khoroos.tracking.tracker.BirdTracker` does, not the raw detection. The clip stability
check compares each step with the track's typical motion; for a resting bird that motion is
tiny, so the frame-to-frame jitter of raw detections would make most windows look unstable.
"""

from __future__ import annotations

import inspect
import logging
import math
import warnings
from typing import Any

import numpy as np

from khoroos.config import TRACKERS, AnalysisParams
from khoroos.interfaces import Tracker
from khoroos.pipeline.types import Track, TrackObservation
from khoroos.tracking.tracker import iou_matrix

logger = logging.getLogger(__name__)


def _import_library():
    """Import ``trackers`` and ``supervision`` without their import-time FutureWarnings.

    supervision warns about its own use of a deprecated pydeprecate argument when imported;
    the warnings concern supervision's code, not Khoroos's, and would otherwise be printed at
    the start of every analysis.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        import supervision
        import trackers
    return trackers, supervision


def _raw_id(tracklet) -> int:
    """The library's ID for a tracklet: -1 until it is confirmed."""
    value = getattr(tracklet, "tracker_id", None)
    return -1 if value is None else int(value)


def detector_steps(params: AnalysisParams) -> int:
    """``track_max_age`` in detector frames: how many updates a lost track survives."""
    return max(1, math.ceil(params.track_max_age_frames() / params.detection_stride))


class LibraryTracker(Tracker):
    """Adapter from a ``trackers`` package tracker to Khoroos's :class:`Tracker`."""

    def __init__(self, name: str, params: AnalysisParams, detection_confidence: float) -> None:
        spec = TRACKERS.get(name)
        if spec is None or spec["library_class"] is None:
            raise ValueError(f"{name!r} is not a trackers-package tracker")
        library, self._sv = _import_library()

        self.name = name
        self.min_hits = params.track_min_hits
        self.max_missed = detector_steps(params)
        if spec["low_confidence"]:
            self.detection_floor = min(params.track_low_confidence, detection_confidence)

        cls = getattr(library, spec["library_class"])
        accepted = inspect.signature(cls.__init__).parameters
        settings: dict[str, Any] = {
            # Fixed-rate mode at the 30 fps reference: lost_track_buffer counts updates.
            "frame_rate": 30.0,
            "lost_track_buffer": self.max_missed,
            "minimum_consecutive_frames": params.track_min_hits,
            "track_activation_threshold": detection_confidence,
            "high_conf_det_threshold": detection_confidence,
            "enable_cmc": False,
        }
        settings = {k: v for k, v in settings.items() if k in accepted}
        options = dict(params.tracker_options or {})
        unknown = sorted(set(options) - set(accepted) - {"self"})
        if unknown:
            raise ValueError(
                f"tracker_options {unknown} are not arguments of {spec['library_class']}; "
                f"it accepts {sorted(set(accepted) - {'self'})}"
            )
        settings.update(options)
        self.settings = settings
        self._tracker = cls(**settings)
        self._observations: dict[int, list[TrackObservation]] = {}
        self._last_update: dict[int, int] = {}
        #: Boxes of tracks not yet confirmed, keyed by the library's tracklet object.
        self._pending: dict[int, list[TrackObservation]] = {}
        self._updates = 0

    def update(
        self,
        frame_index: int,
        time_seconds: float,
        boxes: np.ndarray,
        scores: np.ndarray,
    ) -> list[tuple[int, np.ndarray]]:
        sv = self._sv
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        detections = sv.Detections(
            xyxy=boxes, confidence=scores, class_id=np.zeros(len(boxes), dtype=int)
        )
        result = self._tracker.update(detections)
        tracklets = [
            tracklet
            for tracklet in getattr(self._tracker, "tracks", [])
            if hasattr(tracklet, "get_state_bbox")
        ]
        by_id = {_raw_id(tracklet): tracklet for tracklet in tracklets if _raw_id(tracklet) >= 0}

        ids = [] if result.tracker_id is None else [int(i) for i in result.tracker_id]
        unconfirmed_rows = [row for row, i in enumerate(ids) if i < 0]
        self._remember_unconfirmed(tracklets, result, unconfirmed_rows, frame_index, time_seconds)

        confirmed: list[tuple[int, np.ndarray]] = []
        for row, raw_id in enumerate(ids):
            if raw_id < 0:
                continue  # unconfirmed track or unmatched low-confidence box
            tracklet = by_id.get(raw_id)
            box = (
                np.asarray(tracklet.get_state_bbox(), dtype=np.float64)
                if tracklet is not None
                else np.asarray(result.xyxy[row], dtype=np.float64)
            )
            track_id = raw_id + 1  # Khoroos numbers tracks from 1
            if track_id not in self._observations:
                # Newly confirmed: start the track at its first detection.
                key = id(tracklet) if tracklet is not None else None
                self._observations[track_id] = self._pending.pop(key, [])
            self._observations[track_id].append(
                TrackObservation(
                    frame_index=frame_index,
                    time_seconds=time_seconds,
                    box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    score=float(result.confidence[row]),
                )
            )
            self._last_update[track_id] = self._updates
            confirmed.append((track_id, box.astype(np.float32)))

        # Forget unconfirmed tracks the library has dropped (their ids can be reused).
        alive = {id(tracklet) for tracklet in tracklets}
        self._pending = {k: v for k, v in self._pending.items() if k in alive}
        self._updates += 1
        return confirmed

    def _remember_unconfirmed(self, tracklets, result, rows, frame_index, time_seconds):
        """Keep this frame's box of every unconfirmed track the library just updated."""
        updated = [
            tracklet
            for tracklet in tracklets
            if _raw_id(tracklet) < 0 and getattr(tracklet, "time_since_update", 1) == 0
        ]
        if not updated:
            return
        states = np.array([t.get_state_bbox() for t in updated], dtype=np.float64).reshape(-1, 4)
        candidates = np.asarray(result.xyxy[rows], dtype=np.float64).reshape(-1, 4)
        # The library returns unconfirmed matches with ID -1; the detection that overlaps a
        # track's estimate most supplies its score.
        overlaps = iou_matrix(states.astype(np.float32), candidates.astype(np.float32))
        for k, tracklet in enumerate(updated):
            score = float(result.confidence[rows[int(overlaps[k].argmax())]]) if len(rows) else 0.0
            box = states[k]
            self._pending.setdefault(id(tracklet), []).append(
                TrackObservation(
                    frame_index=frame_index,
                    time_seconds=time_seconds,
                    box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    score=score,
                )
            )

    def finalize(self) -> list[Track]:
        tracks = [
            Track(track_id=track_id, observations=observations)
            for track_id, observations in sorted(self._observations.items())
            if len(observations) >= self.min_hits
        ]
        # Lost: unmatched for longer than the tracker keeps a track, before the video ended.
        last = self._updates - 1
        self.lost_track_count = sum(
            1 for t in tracks if last - self._last_update[t.track_id] > self.max_missed
        )
        logger.info("%s produced %d confirmed tracks", self.name, len(tracks))
        return tracks

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"LibraryTracker({self.name}, {self.settings})"
