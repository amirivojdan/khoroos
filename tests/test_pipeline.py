"""End-to-end pipeline tests using stub models over a generated video."""

from __future__ import annotations

import csv
import json

import pytest

from khoroos.config import params_for_preset
from khoroos.pipeline.types import AnalysisResult, ProgressEvent
from khoroos.video.reader import VideoReadError, VideoSource

# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


def test_reader_reports_metadata(synthetic_video):
    with VideoSource(synthetic_video) as source:
        assert source.width == 640
        assert source.height == 480
        assert source.fps == pytest.approx(25.0, abs=0.5)
        assert source.num_frames > 90


def test_reader_returns_chw_uint8(synthetic_video):
    with VideoSource(synthetic_video) as source:
        frames = source.get_frames([0, 5, 10])
        assert frames.shape == (3, 3, 480, 640)
        assert frames.dtype.is_floating_point is False


def test_reader_clamps_out_of_range_indices(synthetic_video):
    with VideoSource(synthetic_video) as source:
        frames = source.get_frames([-5, 10**6])
        assert frames.shape[0] == 2


def test_reader_rejects_a_missing_file(tmp_path):
    with pytest.raises(VideoReadError):
        VideoSource(tmp_path / "nope.mp4")


def test_iter_batches_respects_stride(synthetic_video):
    with VideoSource(synthetic_video) as source:
        indices = [i for batch, _ in source.iter_batches(batch_size=8, stride=4) for i in batch]
        assert indices == list(range(0, source.num_frames, 4))


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def test_pipeline_produces_a_result(stub_analyzer, synthetic_video):
    params = params_for_preset("balanced", detection_stride=1)
    result = stub_analyzer.analyze(synthetic_video, params=params)

    assert isinstance(result, AnalysisResult)
    assert len(result.tracks) == 2, "the two synthetic birds should be tracked separately"
    assert result.predictions, "clips should have been classified"
    assert result.metrics["time_budget"]["total_bird_seconds"] > 0
    assert result.runtime_seconds > 0


def test_progress_events_are_monotonic_and_complete(stub_analyzer, synthetic_video):
    events: list[ProgressEvent] = []
    result = None
    for item in stub_analyzer.iter_analyze(
        synthetic_video, params=params_for_preset("balanced", detection_stride=1)
    ):
        if isinstance(item, ProgressEvent):
            events.append(item)
        else:
            result = item

    assert result is not None
    assert events
    progresses = [e.progress for e in events]
    assert progresses == sorted(progresses), "progress must never go backwards"
    assert progresses[-1] == pytest.approx(1.0, abs=0.01)
    assert {"probe", "detect", "track", "clips", "classify", "metrics"} <= {e.stage for e in events}


def test_cancellation_stops_the_run(stub_analyzer, synthetic_video):
    from khoroos.pipeline.analyze import CancelledError

    with pytest.raises(CancelledError):
        stub_analyzer.analyze(synthetic_video, should_cancel=lambda: True)


def test_max_duration_limits_work(stub_analyzer, synthetic_video):
    params = params_for_preset("balanced", detection_stride=1, max_duration_seconds=1.0)
    result = stub_analyzer.analyze(synthetic_video, params=params)
    assert max(t for t, _ in result.frame_counts) <= 1.05
    assert result.video.duration_seconds == pytest.approx(1.0)
    assert result.video.num_frames == 25


@pytest.mark.parametrize(("detection_batch", "action_batch"), [(7, 2), (3, 1)])
def test_batch_sizes_govern_the_forward_passes(
    stub_analyzer, synthetic_video, detection_batch, action_batch
):
    """The configured batch sizes must drive the actual calls, not merely be recorded.

    Both models are wrapped so every call's batch length is captured. A run's final batch
    is short whenever the work does not divide evenly, so the check is that no batch
    exceeds the setting and that at least one full batch was formed.
    """
    detector_batches: list[int] = []
    action_batches: list[int] = []

    real_detect = stub_analyzer.detector.detect
    real_classify = stub_analyzer.recognizer.classify

    def detect(images, **kwargs):
        detector_batches.append(len(images))
        return real_detect(images, **kwargs)

    def classify(clips):
        action_batches.append(len(clips))
        return real_classify(clips)

    stub_analyzer.detector.detect = detect
    stub_analyzer.recognizer.classify = classify

    params = params_for_preset(
        "balanced",
        detection_stride=1,
        detection_batch_size=detection_batch,
        action_batch_size=action_batch,
    )
    stub_analyzer.analyze(synthetic_video, params=params)

    assert detector_batches, "the detector was never called"
    assert action_batches, "the action model was never called"
    assert max(detector_batches) == detection_batch
    assert all(n <= detection_batch for n in detector_batches)
    assert max(action_batches) == action_batch
    assert all(n <= action_batch for n in action_batches)


def test_low_confidence_becomes_uncertain(stub_analyzer, synthetic_video):
    params = params_for_preset("balanced", detection_stride=1, min_confidence=0.99)
    result = stub_analyzer.analyze(synthetic_video, params=params)

    assert result.predictions
    assert all(p.is_uncertain for p in result.predictions)
    assert all(p.label == "uncertain" for p in result.predictions)
    assert result.metrics["time_budget"]["uncertain_share"] == pytest.approx(1.0)


def test_result_is_json_serialisable(stub_analyzer, synthetic_video):
    result = stub_analyzer.analyze(
        synthetic_video, params=params_for_preset("balanced", detection_stride=1)
    )
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["schema_version"] == "3.0"
    assert {"video", "params", "model", "predictions", "metrics", "tracks"} <= set(payload)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def test_export_bundle_is_written(stub_analyzer, synthetic_video, tmp_path):
    from khoroos.statistics.export import export_all

    result = stub_analyzer.analyze(
        synthetic_video, params=params_for_preset("balanced", detection_stride=1)
    )
    paths = export_all(result, tmp_path / "out")

    for name in ("result", "predictions", "time_budget", "per_bird", "metrics"):
        assert paths[name].exists(), f"{name} was not written"

    with paths["predictions"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(result.predictions)
    assert {"track_id", "start_s", "label", "confidence"} <= set(rows[0])


# ---------------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------------


#: The overlay's fixed header bar, drawn once per frame regardless of any detection.
HEADER_RECT = (0, 0, 330, 26)


def _render_recording_rectangles(monkeypatch, stub_analyzer, video, output, min_confidence):
    """Render an overlay, returning every rectangle drawn that is not the header bar."""
    from PIL import ImageDraw

    from khoroos.video import writer as writer_module

    real_draw = ImageDraw.Draw
    drawn: list[tuple] = []

    class RecordingDraw:
        def __init__(self, *args, **kwargs):
            self._draw = real_draw(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._draw, name)

        def rectangle(self, xy, *args, **kwargs):
            drawn.append(tuple(xy))
            return self._draw.rectangle(xy, *args, **kwargs)

    monkeypatch.setattr(writer_module.ImageDraw, "Draw", RecordingDraw)

    result = stub_analyzer.analyze(
        video,
        params=params_for_preset("balanced", detection_stride=1, min_confidence=min_confidence),
    )
    assert result.predictions, "the fixture produced no predictions to draw"
    # Long enough to cover the first classified window, which starts at t=1s once the
    # tracks are confirmed — a shorter render would draw nothing either way.
    limit = min(p.end_seconds for p in result.predictions) + 0.5
    writer_module.render_overlay(video, result, output, max_seconds=limit)
    # Every tracked bird gets a small square marker at its centre, classified or not; only
    # the behaviour boxes and their labels count as marking a behaviour.
    def marker(rect):
        x1, y1, x2, y2 = rect
        return abs((x2 - x1) - (y2 - y1)) < 1e-6 and x2 - x1 <= 12

    return [rect for rect in drawn if rect != HEADER_RECT and not marker(rect)]


def test_overlay_draws_confident_actions(stub_analyzer, synthetic_video, tmp_path, monkeypatch):
    marks = _render_recording_rectangles(
        monkeypatch, stub_analyzer, synthetic_video, tmp_path / "confident.mp4", 0.5
    )
    assert marks, "confident predictions should be marked on the video"


def test_overlay_omits_uncertain_actions(stub_analyzer, synthetic_video, tmp_path, monkeypatch):
    """An uncertain window is an absence of a finding, so nothing is drawn for it."""
    marks = _render_recording_rectangles(
        monkeypatch, stub_analyzer, synthetic_video, tmp_path / "uncertain.mp4", 0.99
    )
    assert marks == [], f"uncertain windows were marked on the video: {marks[:3]}"


def test_overlay_marks_every_tracked_bird(stub_analyzer, synthetic_video, tmp_path, monkeypatch):
    import khoroos.video.writer as writer_module

    centres = []
    monkeypatch.setattr(
        writer_module, "track_colour", lambda track_id: centres.append(track_id) or "#00c2e8"
    )
    result = stub_analyzer.analyze(synthetic_video, params=params_for_preset("fast"))
    writer_module.render_overlay(synthetic_video, result, tmp_path / "markers.mp4", max_seconds=2)
    assert set(centres) == {t.track_id for t in result.tracks if t.start_seconds < 2}


def test_overlay_video_is_playable(stub_analyzer, synthetic_video, tmp_path):
    from khoroos.video.writer import render_overlay

    result = stub_analyzer.analyze(
        synthetic_video, params=params_for_preset("balanced", detection_stride=1)
    )
    output = render_overlay(synthetic_video, result, tmp_path / "annotated.mp4", max_seconds=1.0)

    assert output.exists() and output.stat().st_size > 0
    with VideoSource(output) as source:
        assert source.num_frames > 0
        assert (source.width, source.height) == (640, 480)


# ---------------------------------------------------------------------------
# Region of interest
# ---------------------------------------------------------------------------
#
# The stub detector puts one bird around x=135 and another around x=435 of a 640px frame,
# both centred near y=225 of 480, so a region can separate them by construction.


def test_roi_keeps_only_the_birds_centred_inside(make_stub_analyzer, synthetic_video):
    whole = make_stub_analyzer().analyze(
        synthetic_video, params=params_for_preset("balanced", detection_stride=1)
    )
    left = make_stub_analyzer().analyze(
        synthetic_video,
        params=params_for_preset("balanced", detection_stride=1, roi="0,0,0.45,1"),
    )

    assert len(whole.tracks) == 2
    assert len(left.tracks) == 1, "only the bird centred in the left of the frame survives"
    assert left.metrics["population"]["mean"] < whole.metrics["population"]["mean"]
    assert left.summary["detections_in_region"] > 0
    assert left.summary["detections_outside_region"] > 0
    assert not left.warnings


def test_a_roi_holding_no_birds_says_so_rather_than_failing(stub_analyzer, synthetic_video):
    """An empty region is a mistake worth reporting, not a crash and not a silent zero."""
    result = stub_analyzer.analyze(
        synthetic_video,
        params=params_for_preset("balanced", detection_stride=1, roi="0,0,1,0.2"),
    )
    assert result.tracks == []
    assert result.predictions == []
    assert any("No detections fell inside" in warning for warning in result.warnings)


def test_the_roi_is_recorded_with_the_result(stub_analyzer, synthetic_video):
    """Results have to say which region produced them, or they cannot be compared."""
    result = stub_analyzer.analyze(
        synthetic_video,
        params=params_for_preset("fast", roi=[0.1, 0.25, 0.8, 0.9]),
    )
    # A rectangle is kept as its corners, the form every region takes.
    assert result.params["roi"] == ((0.1, 0.25), (0.8, 0.25), (0.8, 0.9), (0.1, 0.9))
    assert json.loads(json.dumps(result.to_dict()))["params"]["roi"] == [
        [0.1, 0.25], [0.8, 0.25], [0.8, 0.9], [0.1, 0.9],
    ]


def test_membership_is_decided_by_the_box_centre():
    """Centre-inside keeps a bird's membership stable as its box grows and shrinks."""
    import numpy as np

    from khoroos.pipeline.analyze import inside_roi, roi_pixels

    bounds = roi_pixels((0.25, 0.25, 0.75, 0.75), 640, 480)
    assert bounds.tolist() == [[160, 120], [480, 120], [480, 360], [160, 360]]

    boxes = np.array(
        [
            [300, 220, 340, 260],  # wholly inside
            [10, 10, 50, 50],  # wholly outside
            [100, 60, 140, 100],  # overlaps nothing, centre well outside
            [150, 110, 170, 130],  # centre exactly on the boundary
            [0, 0, 320, 240],  # straddles the edge, centre inside
        ],
        dtype=np.float32,
    )
    assert inside_roi(boxes, bounds).tolist() == [True, False, False, True, True]
    assert inside_roi(np.zeros((0, 4), dtype=np.float32), bounds).shape == (0,)
    # Pixel bounds, as callers of the rectangle-only version passed them, still work.
    assert inside_roi(boxes, (160.0, 120.0, 480.0, 360.0)).tolist() == [
        True, False, False, True, True,
    ]


def test_a_polygon_region_keeps_the_centres_inside_its_outline():
    import numpy as np

    from khoroos.pipeline.analyze import inside_roi, roi_pixels

    # A triangle with its right angle at the top left of a 100 x 100 frame.
    triangle = roi_pixels("0,0;1,0;0,1", 100, 100)
    boxes = np.array(
        [
            [10, 10, 20, 20],  # centre (15, 15): inside
            [70, 70, 90, 90],  # centre (80, 80): beyond the diagonal
            [40, 40, 60, 60],  # centre (50, 50): on the diagonal
            [80, 0, 100, 10],  # centre (90, 5): inside the corner
        ],
        dtype=np.float32,
    )
    assert inside_roi(boxes, triangle).tolist() == [True, False, True, True]


def test_a_polygon_region_is_recorded_for_the_heat_map(make_stub_analyzer, synthetic_video):
    analyzer = make_stub_analyzer()
    # The stub's birds sit at x 60-510, y 150-300 of a 640 x 480 frame; a triangle over the left.
    result = analyzer.analyze(
        synthetic_video,
        params=params_for_preset("balanced", detection_stride=1, roi="0,0;0.6,0;0,1"),
    )
    # The web heat map outlines the region from the saved parameters.
    assert [list(point) for point in result.params["roi"]] == [[0.0, 0.0], [0.6, 0.0], [0.0, 1.0]]
    assert "spatial" not in result.metrics
    assert {track.track_id for track in result.tracks}, "the left bird is inside"


def test_the_trackers_memory_is_the_same_time_at_any_frame_rate():
    from khoroos.pipeline.analyze import resolve_track_max_age

    params = params_for_preset("balanced")
    assert params.track_max_age is None
    assert resolve_track_max_age(params, 25.0).track_max_age == 15
    assert resolve_track_max_age(params, 100.0).track_max_age == 60
    # Frames given directly win over seconds.
    frames = params_for_preset("balanced", track_max_age=9)
    assert resolve_track_max_age(frames, 100.0).track_max_age == 9


def test_results_record_the_trackers_frames_and_routine_figures(stub_analyzer, synthetic_video):
    result = stub_analyzer.analyze(
        synthetic_video, params=params_for_preset("fast", max_duration_seconds=3)
    )
    assert result.params["track_max_age"] >= 1
    assert result.summary["track_max_age_frames"] == result.params["track_max_age"]
    assert "lost_tracks" in result.summary
    assert not any("were lost" in warning for warning in result.warnings)
    assert result.to_dict()["schema_version"] == "3.0"


def test_the_saved_result_keeps_every_probability_and_its_provenance(stub_analyzer, synthetic_video, tmp_path):
    result = stub_analyzer.analyze(
        synthetic_video, params=params_for_preset("fast", max_duration_seconds=3)
    )
    payload = json.loads(result.save_json(tmp_path / "result.json").read_text())
    prediction = payload["predictions"][0]
    assert len(prediction["probabilities"]) == len(result.predictions[0].probabilities)
    assert "probabilities" not in result.to_dict()["predictions"][0], "the web form stays compact"
    provenance = payload["provenance"]
    assert provenance["packages"]["khoroos"] and provenance["devices"]


def test_a_local_checkpoint_is_identified_by_its_weights(tmp_path):
    import hashlib

    from khoroos.pipeline.provenance import _weights

    folder = tmp_path / "my-detector"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"weights")

    class Local:
        checkpoint = folder
        format = "fp32"

    entry = _weights(Local(), "detector")
    assert entry["sha256"] == hashlib.sha256(b"weights").hexdigest()


def test_a_split_checkpoint_is_identified_by_every_file(tmp_path):
    import hashlib
    import json

    from khoroos.pipeline.provenance import _weights

    folder = tmp_path / "sharded"
    (folder / "shards").mkdir(parents=True)
    # Shard paths may lie in subfolders.
    shards = {"a.weight": "shards/part-1.safetensors", "b.weight": "shards/part-2.safetensors"}
    for name in set(shards.values()):
        (folder / name).write_bytes(name.encode())
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": shards}))

    class Local:
        checkpoint = folder
        format = "fp32"

    entry = _weights(Local(), "action")
    assert set(entry["files"]) == {"model.safetensors.index.json", *shards.values()}
    assert entry["files"]["shards/part-2.safetensors"] == hashlib.sha256(
        b"shards/part-2.safetensors"
    ).hexdigest()


def test_onnx_weights_are_identified_by_the_files_the_model_names(tmp_path, onnx_model):
    from khoroos.pipeline import provenance

    folder = tmp_path / "exported"
    onnx_model(folder / "onnx" / "model.onnx", "weights.bin")

    class Local:
        checkpoint = folder
        format = "onnx-fp32"

    before = provenance._weights(Local(), "detector")
    assert set(before["files"]) == {"onnx/model.onnx", "onnx/weights.bin"}
    # Other weights under the same name: the record changes with them.
    data = bytearray((folder / "onnx" / "weights.bin").read_bytes())
    data[0] ^= 0xFF
    (folder / "onnx" / "weights.bin").write_bytes(bytes(data))
    provenance._sha256.cache_clear()
    after = provenance._weights(Local(), "detector")
    assert after["files"]["onnx/weights.bin"] != before["files"]["onnx/weights.bin"]


def test_a_run_says_when_most_birds_were_never_classified(stub_analyzer, synthetic_video):
    from khoroos.pipeline.analyze import _unclassified_warning

    # Larger than the synthetic birds, so no clip passes the size limit.
    small = stub_analyzer.analyze(
        synthetic_video,
        params=params_for_preset("fast", max_duration_seconds=3, min_crop_size=1000),
    )
    assert small.summary["tracks_classified"] == 0
    assert sum(small.summary["tracks_without_clips"].values()) >= 1

    message = _unclassified_warning(
        15, 98, {"geometry": 70, "unstable": 13}, params_for_preset("balanced")
    )
    assert message.startswith("Only 15 of the 98 birds tracked long enough for a clip had one")
    assert "70 were outside the crop size limits, usually smaller than min_crop_size (100 px)" in message
    assert "13 moved too unsteadily" in message
