"""Detection and tracking previews run the analysis's own detector, tracker and filters."""

from __future__ import annotations

import io

import numpy as np
import pytest

from khoroos.config import MAX_PREVIEW_SECONDS, PREVIEW_SCORE_FLOOR, params_for_preset
from khoroos.pipeline.preview import encode_jpeg


class ScoredStubDetector:
    """Three fixed boxes with scores 0.9, 0.5 and 0.2; records the threshold it was given."""

    checkpoint = "scored-stub"
    default_confidence = 0.6

    def __init__(self):
        self.thresholds = []

    def detect(self, images, confidence_threshold=0.3, nms_threshold=0.6, box_padding=0.0):
        self.thresholds.append(confidence_threshold)
        boxes = np.array(
            [[10, 10, 110, 110], [400, 200, 500, 300], [200, 300, 260, 360]], dtype=np.float32
        )
        scores = np.array([0.9, 0.5, 0.2], dtype=np.float32)
        keep = scores >= confidence_threshold
        return [(boxes[keep], scores[keep]) for _ in range(len(images))]


@pytest.fixture
def scored_analyzer(stub_analyzer):
    stub_analyzer._detector = ScoredStubDetector()
    return stub_analyzer


def test_detection_preview_keeps_boxes_down_to_the_floor(scored_analyzer, synthetic_video):
    preview = scored_analyzer.preview_detections(synthetic_video, seconds=2.0)

    assert preview.frame_index == 50
    assert preview.time_seconds == pytest.approx(2.0)
    assert preview.frame.shape == (480, 640, 3) and preview.frame.dtype == np.uint8
    assert scored_analyzer.detector.thresholds == [PREVIEW_SCORE_FLOOR]
    assert preview.scores.tolist() == pytest.approx([0.9, 0.5, 0.2])
    # The detector's own default decides what counts, unless a confidence is given.
    assert preview.detection_confidence == 0.6
    assert preview.count() == 1
    assert preview.count(0.3) == 2
    # The region keeps boxes whose centre is inside it: here only the bottom-middle one.
    assert preview.count(0.1, roi=(0.25, 0.6, 0.75, 1.0)) == 1
    with pytest.raises(ValueError, match="down to"):
        preview.count(0.05)
    payload = preview.to_dict()
    assert payload["width"] == 640 and payload["height"] == 480
    assert len(payload["boxes"]) == 3 and payload["detector"] == "scored-stub"


def test_detection_preview_defaults_to_a_frame_one_second_in(scored_analyzer, synthetic_video):
    preview = scored_analyzer.preview_detections(synthetic_video)
    assert preview.frame_index == 25


def test_a_low_confidence_lowers_the_floor(scored_analyzer, synthetic_video):
    params = params_for_preset("balanced", detection_confidence=0.05)
    preview = scored_analyzer.preview_detections(synthetic_video, 0.0, params)
    assert preview.score_floor == 0.05
    assert preview.count() == 3


def test_tracking_preview_runs_the_analysis_stride_and_tracker(stub_analyzer, synthetic_video):
    preview = stub_analyzer.preview_tracking(
        synthetic_video, start_seconds=1.0, duration_seconds=2.0, frame_width=320
    )

    # 25 fps, balanced stride 2: frames 25, 27, ... 73.
    assert preview.frame_indices == list(range(25, 75, 2))
    assert preview.times[0] == pytest.approx(1.0)
    assert preview.tracker == "sort"
    assert len(preview.frames) == len(preview.frame_indices)
    assert preview.frames[0].shape == (240, 320, 3)
    assert len(preview.tracks) == 2
    summary = preview.summary()
    assert summary["frames"] == 25
    assert summary["tracks"] == 2
    assert summary["mean_detected_per_frame"] == 2.0
    assert summary["tracks_started_late"] == 0

    payload = preview.to_dict()
    assert len(payload["detections"]) == 25
    first = payload["tracks"][0]["boxes"][0]
    assert first[0] == 0 and len(first) == 5  # position in frame_indices, then the box


def test_tracking_preview_applies_the_region_before_tracking(stub_analyzer, synthetic_video):
    params = params_for_preset("balanced", roi="0.5,0,1,1")
    preview = stub_analyzer.preview_tracking(synthetic_video, 0.0, 1.0, params, frame_width=None)
    assert preview.frames == []
    assert len(preview.tracks) == 1
    assert all(len(boxes) == 1 for boxes, _ in preview.detections)


def test_tracking_preview_stops_at_the_end_of_the_video(stub_analyzer, synthetic_video):
    preview = stub_analyzer.preview_tracking(synthetic_video, 3.5, 2.0, frame_width=None)
    assert preview.frame_indices[-1] < 100
    assert preview.frame_indices[0] == 88  # 3.5 s at 25 fps, rounded


@pytest.mark.parametrize("seconds", [0.0, MAX_PREVIEW_SECONDS + 1])
def test_tracking_preview_length_is_bounded(stub_analyzer, synthetic_video, seconds):
    with pytest.raises(ValueError, match="duration_seconds"):
        stub_analyzer.preview_tracking(synthetic_video, 0.0, seconds)


def test_previews_do_not_load_the_action_model(make_stub_analyzer, synthetic_video):
    analyzer = make_stub_analyzer()
    analyzer._recognizer = None
    analyzer.preview_detections(synthetic_video)
    analyzer.preview_tracking(synthetic_video, 0.0, 1.0, frame_width=None)
    assert analyzer._recognizer is None


def test_jpeg_encoding_scales_wide_frames():
    from PIL import Image

    frame = np.zeros((100, 400, 3), dtype=np.uint8)
    assert Image.open(io.BytesIO(encode_jpeg(frame, max_width=200))).size == (200, 50)
    assert Image.open(io.BytesIO(encode_jpeg(frame))).size == (400, 100)
