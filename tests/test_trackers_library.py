"""Tracker choice: Khoroos's SORT and the ``trackers`` package behind one interface."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from khoroos.cli import app
from khoroos.config import TRACKERS, AnalysisParams, params_for_preset
from khoroos.pipeline.components import PipelineComponents, default_tracker
from khoroos.tracking import library
from khoroos.tracking.tracker import BirdTracker

LIBRARY = [name for name, spec in TRACKERS.items() if spec["library_class"]]


def walk(tracker, frames=30, birds=3, gap=None, low_in_gap=False):
    """Birds walking right; bird 1 is missed (or only weakly detected) during ``gap``."""
    for f in range(frames):
        boxes, scores = [], []
        for b in range(birds):
            x = 50 + 200 * b + 4 * f
            if b == 1 and gap is not None and f in gap:
                if not low_in_gap:
                    continue
                score = 0.3
            else:
                score = 0.9
            boxes.append([x, 100, x + 60, 160])
            scores.append(score)
        tracker.update(f, f / 25, np.array(boxes, np.float32), np.array(scores, np.float32))
    return tracker.finalize()


# ---------------------------------------------------------------------------
# Settings and selection
# ---------------------------------------------------------------------------


def test_sort_is_the_default_and_unknown_trackers_are_rejected():
    assert AnalysisParams().tracker == "sort"
    assert isinstance(default_tracker(AnalysisParams()), BirdTracker)
    with pytest.raises(ValueError):
        AnalysisParams(tracker="deepsort")


def test_tracker_options_arrive_as_json_text_or_mappings():
    assert params_for_preset(tracker_options='{"minimum_iou_threshold": 0.2}').tracker_options == {
        "minimum_iou_threshold": 0.2
    }
    assert AnalysisParams(tracker_options="").tracker_options is None
    with pytest.raises(ValueError):
        AnalysisParams(tracker_options="[1, 2]")


def test_track_max_age_counts_video_frames_for_every_tracker():
    params = params_for_preset("balanced", track_max_age=15)  # detector on every 2nd frame
    assert library.detector_steps(params) == 8
    assert default_tracker(params).max_age == 8


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", LIBRARY)
def test_every_library_tracker_keeps_birds_apart_through_a_short_gap(name):
    tracker = library.LibraryTracker(name, AnalysisParams(tracker=name), detection_confidence=0.7)
    tracks = walk(tracker, gap=range(10, 13))
    assert len(tracks) == 3
    assert [t.track_id for t in tracks] == sorted({t.track_id for t in tracks})
    assert min(t.track_id for t in tracks) >= 1
    for track in tracks:
        frames = [o.frame_index for o in track.observations]
        assert frames == sorted(frames)
    assert tracker.lost_track_count == 0


def test_settings_are_mapped_and_camera_motion_compensation_is_off():
    params = params_for_preset("balanced", tracker="botsort", track_min_hits=4)
    tracker = library.LibraryTracker("botsort", params, detection_confidence=0.7)
    assert tracker.settings["lost_track_buffer"] == 8
    assert tracker.settings["frame_rate"] == 30.0
    assert tracker.settings["minimum_consecutive_frames"] == 4
    assert tracker.settings["track_activation_threshold"] == 0.7
    assert tracker.settings["high_conf_det_threshold"] == 0.7
    assert tracker.settings["enable_cmc"] is False
    assert tracker.detection_floor == params.track_low_confidence

    ocsort = library.LibraryTracker("ocsort", AnalysisParams(tracker="ocsort"), 0.7)
    assert ocsort.detection_floor is None  # OC-SORT ignores low-confidence boxes


def test_tracker_options_reach_the_library_and_typos_are_caught():
    params = AnalysisParams(tracker="bytetrack", tracker_options={"minimum_iou_threshold": 0.25})
    assert library.LibraryTracker("bytetrack", params, 0.7).settings["minimum_iou_threshold"] == 0.25
    bad = AnalysisParams(tracker="bytetrack", tracker_options={"minimum_iou": 0.25})
    with pytest.raises(ValueError, match="minimum_iou"):
        library.LibraryTracker("bytetrack", bad, 0.7)


def test_bytetrack_bridges_a_gap_with_low_confidence_boxes():
    params = AnalysisParams(tracker="bytetrack", track_max_age=1)  # a lost track dies at once
    without = walk(library.LibraryTracker("bytetrack", params, 0.7), gap=range(10, 16))
    bridged = walk(
        library.LibraryTracker("bytetrack", params, 0.7), gap=range(10, 16), low_in_gap=True
    )
    assert len(without) == 4, "without the weak boxes the bird's track breaks in two"
    assert len(bridged) == 3, "the weak boxes keep the bird's track alive"


def test_a_track_that_ends_early_is_counted_as_lost():
    tracker = library.LibraryTracker("bytetrack", AnalysisParams(track_max_age=2), 0.7)
    for f in range(20):
        birds = 2 if f < 8 else 1  # the second bird leaves after frame 7
        boxes = np.array([[50 + 200 * b + 4 * f, 100, 110 + 200 * b + 4 * f, 160]
                          for b in range(birds)], np.float32)
        tracker.update(f, f / 25, boxes, np.full(birds, 0.9, np.float32))
    assert len(tracker.finalize()) == 2
    assert tracker.lost_track_count == 1


# ---------------------------------------------------------------------------
# In the analysis
# ---------------------------------------------------------------------------


class ScoredDetector:
    """Two confident birds and one faint box, filtered by the threshold it is called with."""

    checkpoint = Path("scored-detector")
    default_confidence = 0.7

    def __init__(self):
        self.calls, self.thresholds = 0, []

    def detect(self, images, confidence_threshold=0.3, nms_threshold=0.6, box_padding=0.0):
        if isinstance(images, torch.Tensor):
            images = list(images)
        self.thresholds.append(confidence_threshold)
        out = []
        for _ in images:
            f = self.calls
            self.calls += 1
            boxes = np.array(
                [[60 + 2 * f, 150, 210 + 2 * f, 300], [360 + f, 150, 510 + f, 300],
                 [20, 20, 60, 60]],
                np.float32,
            )
            scores = np.array([0.9, 0.85, 0.2], np.float32)
            keep = scores >= confidence_threshold
            out.append((boxes[keep], scores[keep]))
        return out


class RecordingTracker(BirdTracker):
    def __init__(self, floor):
        super().__init__()
        self.detection_floor = floor
        self.received = []

    def update(self, frame_index, time_seconds, boxes, scores):
        self.received.append(len(boxes))
        return super().update(frame_index, time_seconds, boxes, scores)


@pytest.mark.parametrize("floor", [None, 0.1])
def test_low_confidence_boxes_reach_the_tracker_but_not_the_bird_count(
    make_stub_analyzer, synthetic_video, floor
):
    from khoroos.config import get_settings
    from khoroos.pipeline.analyze import VideoAnalyzer

    trackers = []

    def factory(params):
        trackers.append(RecordingTracker(floor))
        return trackers[-1]

    detector = ScoredDetector()
    analyzer = VideoAnalyzer(
        settings=get_settings().with_overrides(device="cpu"),
        detector=detector,
        recognizer=make_stub_analyzer().recognizer,
        components=PipelineComponents(tracker_factory=factory),
    )
    result = analyzer.analyze(synthetic_video, params=params_for_preset("balanced"))
    assert set(detector.thresholds) == {0.7 if floor is None else 0.1}
    assert set(trackers[0].received) == {2 if floor is None else 3}
    assert result.metrics["population"]["mean"] == 2


@pytest.mark.parametrize("name", LIBRARY)
def test_the_analysis_runs_with_every_library_tracker(make_stub_analyzer, synthetic_video, name):
    params = params_for_preset("balanced", detection_stride=1, tracker=name)
    result = make_stub_analyzer().analyze(synthetic_video, params=params)
    assert len(result.tracks) == 2
    assert result.predictions
    assert result.params["tracker"] == name


# ---------------------------------------------------------------------------
# Command line and environment
# ---------------------------------------------------------------------------


def test_cli_rejects_an_unknown_tracker_before_any_work(synthetic_video):
    result = CliRunner().invoke(app, ["analyze", str(synthetic_video), "--tracker", "deepsort"])
    assert result.exit_code == 2
    assert "tracker" in result.output


def test_info_lists_every_tracker():
    from khoroos.environment import tracker_choices

    assert [c["id"] for c in tracker_choices()] == list(TRACKERS)
    result = CliRunner().invoke(app, ["info"])
    assert result.exit_code == 0
    assert "Trackers:" in result.output and "bytetrack" in result.output


@pytest.mark.parametrize("name", LIBRARY)
def test_tracks_start_at_the_first_detection_not_at_confirmation(name):
    tracker = library.LibraryTracker(name, AnalysisParams(track_min_hits=3), 0.7)
    tracks = walk(tracker, frames=12, birds=2)
    assert len(tracks) == 2
    # Each bird was detected from frame 0; the library confirms it a few frames later.
    assert [t.observations[0].frame_index for t in tracks] == [0, 0]
    assert all(len(t.observations) == 12 for t in tracks)
    assert all(0.0 < o.score <= 1.0 for t in tracks for o in t.observations)
