"""Activity heat maps: the density the export bundle and the web viewer draw."""

from __future__ import annotations

import numpy as np
import pytest

from khoroos.pipeline.types import ActionPrediction
from khoroos.statistics.heatmap import activity_density, export_heatmaps, heat_rgba


def window(
    start, end, box=(100.0, 100.0, 180.0, 180.0), label="resting", track_id=1, uncertain=False
):
    return ActionPrediction(
        track_id=track_id,
        start_seconds=start,
        end_seconds=end,
        label="uncertain" if uncertain else label,
        confidence=0.9,
        probabilities={label: 0.9},
        box=box,
        is_uncertain=uncertain,
    )


def test_a_spot_peaks_at_its_seconds_where_the_bird_was():
    density = activity_density([window(0, 2)], 640, 480)
    assert density.shape == (60, 80)
    r, c = np.unravel_index(density.argmax(), density.shape)
    assert (r, c) == (140 // 8, 140 // 8)
    assert density.max() == pytest.approx(2.0, rel=1e-3)


def test_overlapping_windows_are_not_counted_twice():
    one = activity_density([window(0, 2)], 640, 480)
    overlapping = activity_density([window(0, 2), window(1, 3)], 640, 480)
    # Two windows overlapping by a second cover three seconds, not four.
    assert overlapping.max() == pytest.approx(3.0, rel=1e-3)
    assert one.max() < overlapping.max()


def test_larger_birds_spread_further():
    near = activity_density([window(0, 2, box=(100, 100, 300, 300))], 640, 480)
    far = activity_density([window(0, 2, box=(180, 180, 220, 220))], 640, 480)
    assert (near > 0.1).sum() > (far > 0.1).sum()


def test_one_behaviour_keeps_only_its_confident_windows():
    predictions = [
        window(0, 2, label="feeding"),
        window(0, 2, label="feeding", track_id=2, uncertain=True, box=(400, 300, 480, 380)),
        window(0, 2, label="resting", track_id=3, box=(400, 100, 480, 180)),
    ]
    feeding = activity_density(predictions, 640, 480, behaviour="feeding")
    everything = activity_density(predictions, 640, 480)
    assert feeding.sum() == pytest.approx(everything.sum() / 3, rel=0.05)


def test_colours_fade_out_where_there_is_little():
    density = activity_density([window(0, 2)], 640, 480)
    rgba = heat_rgba(density)
    assert rgba[..., 3].max() == round(255 * 0.88)
    assert rgba[0, -1, 3] == 0
    assert not heat_rgba(np.zeros((3, 3))).any()


def test_export_writes_the_picture_and_every_density(stub_analyzer, synthetic_video, tmp_path):
    from khoroos.config import params_for_preset

    result = stub_analyzer.analyze(
        synthetic_video, params=params_for_preset("fast", max_duration_seconds=3)
    )
    frame = np.zeros((result.video.height, result.video.width, 3), dtype=np.uint8)
    paths = export_heatmaps(result, tmp_path, frame)
    assert paths["heatmap"].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    with np.load(paths["heatmaps"]) as archive:
        assert "all" in archive.files
        assert int(archive["meta_bin_px"]) == 8
        labels = {p.label for p in result.predictions if not p.is_uncertain}
        assert labels <= set(archive.files)


def test_tracked_time_counts_a_hidden_stretch_as_one_step():
    from khoroos.pipeline.types import Track, TrackObservation
    from khoroos.statistics.heatmap import presence_spots

    box = (0.0, 0.0, 10.0, 10.0)
    track = Track(1, [TrackObservation(f, t, box, 0.9) for f, t in ((0, 0.0), (2, 0.08), (40, 1.6))])
    seconds = [s for _, s in presence_spots([track], 0.08)]
    assert seconds == pytest.approx([0.08, 0.08, 0.08])


def test_every_tracked_bird_is_in_the_all_bird_time_map(stub_analyzer, synthetic_video):
    from khoroos.config import params_for_preset
    from khoroos.statistics.heatmap import activity_densities

    # No clip passes this size limit, yet the birds were tracked.
    result = stub_analyzer.analyze(
        synthetic_video, params=params_for_preset("fast", max_duration_seconds=3, min_crop_size=1000)
    )
    assert not result.predictions and result.tracks
    assert activity_densities(result)["all"].max() > 0
