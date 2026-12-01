"""Clips decoded together are the clips decoded one at a time, only faster to make."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from khoroos.pipeline.types import Tracklet
from khoroos.tracking.tracklets import extract_clip, extract_clips


def tracklet(track_id, first, length, center, crop=(48, 40)):
    centers = np.tile(np.asarray(center, dtype=float), (length, 1))
    centers[:, 0] += np.arange(length)  # moving right
    boxes = np.column_stack([centers - 10, centers + 10])
    return Tracklet(
        track_id, first / 25, (first + length) / 25, list(range(first, first + length)),
        boxes, crop, centers,
    )


@pytest.fixture
def source(synthetic_video):
    from khoroos.video.reader import VideoSource

    with VideoSource(synthetic_video) as video:
        yield video


def test_clips_decoded_together_match_clips_decoded_alone(source):
    tracklets = [
        tracklet(1, 0, 50, (100, 200)),
        tracklet(2, 10, 50, (400, 220)),
        tracklet(1, 25, 50, (125, 200)),  # overlaps the first in time
        tracklet(3, 60, 50, (630, 470)),  # runs past the frame's edge and the video's end
        tracklet(4, 5, 8, (50, 50), crop=(0, 40)),  # no crop: no clip
        tracklet(5, 30, 20, (320, 240), crop=(2000, 2000)),  # crop larger than the frame
    ]
    together = extract_clips(source, tracklets, target_frames=16)
    for item, clip in zip(tracklets, together, strict=True):
        alone = extract_clip(source, item, target_frames=16)
        if alone is None:
            assert clip is None
        else:
            assert torch.equal(clip, alone)
    assert together[4] is None
    assert together[0].shape[0] == 16 and together[4 - 1].shape[0] == 16


def test_frames_are_the_same_whatever_the_thread_count(synthetic_video):
    from khoroos.video.reader import VideoSource

    indices = [0, 7, 33, 34, 80, 99]
    with VideoSource(synthetic_video, num_threads=1) as one, VideoSource(synthetic_video) as auto:
        assert torch.equal(one.get_frames(indices), auto.get_frames(indices))


def test_batch_size_and_order_do_not_change_the_results(make_stub_analyzer, synthetic_video):
    from khoroos.config import params_for_preset

    def run(batch_size):
        params = params_for_preset("fast", max_duration_seconds=4, action_batch_size=batch_size)
        result = make_stub_analyzer().analyze(synthetic_video, params=params)
        return [(p.track_id, p.start_seconds, p.label, p.confidence) for p in result.predictions]

    one_at_a_time, all_at_once = run(1), run(64)
    assert one_at_a_time and one_at_a_time == all_at_once
    # Tracklet order: by track, then time, whatever order the batches were classified in.
    assert one_at_a_time == sorted(one_at_a_time, key=lambda p: (p[0], p[1]))


@pytest.mark.parametrize("value", ["cpu", "cuda", "CUDA:1", " cuda:0 "])
def test_the_decode_device_accepts_cpu_and_cuda(value):
    from khoroos.config import Settings

    assert Settings(decode_device=value).decode_device == value.strip().lower()


@pytest.mark.parametrize("value", ["gpu", "mps", "cuda:x", "all"])
def test_the_decode_device_refuses_anything_else(value):
    from pydantic import ValidationError

    from khoroos.config import Settings

    with pytest.raises(ValidationError, match="decode_device"):
        Settings(decode_device=value)


def test_videos_are_decoded_on_the_cpu_by_default(tmp_path):
    from khoroos.config import Settings

    assert Settings(cache_dir=tmp_path).decode_device == "cpu"


def test_the_analyzer_opens_videos_on_the_decode_device(monkeypatch, tmp_path):
    from dataclasses import replace

    from khoroos.config import Settings
    from khoroos.pipeline.analyze import VideoAnalyzer
    from khoroos.video import reader

    opened = []
    monkeypatch.setattr(
        reader.VideoSource, "__init__", lambda self, path, num_threads=0, device="cpu": opened.append(device)
    )
    settings = Settings(cache_dir=tmp_path, device="cpu", decode_device="cuda:1")
    analyzer = VideoAnalyzer(settings=settings, detector=object(), recognizer=object())
    analyzer.open_video("video.mp4")
    assert opened == ["cuda:1"]
    # A custom reader decides for itself.
    custom = replace(analyzer.components, source_factory=lambda path: ("custom", path))
    analyzer.components = custom
    assert analyzer.open_video("video.mp4") == ("custom", "video.mp4")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_gpu_decoded_frames_come_back_on_the_cpu(synthetic_video):
    from khoroos.video.reader import VideoSource

    indices = [0, 12, 50, 99]
    with VideoSource(synthetic_video, device="cuda") as gpu, VideoSource(synthetic_video) as cpu:
        on_gpu, on_cpu = gpu.get_frames(indices), cpu.get_frames(indices)
    assert on_gpu.device.type == "cpu" and on_gpu.shape == on_cpu.shape
    # Close to, but not necessarily the same as, CPU decoding.
    assert (on_gpu.int() - on_cpu.int()).abs().max() <= 8


def test_provenance_records_the_decode_device(tmp_path):
    from khoroos.config import Settings
    from khoroos.pipeline.provenance import run_provenance

    record = run_provenance(Settings(cache_dir=tmp_path, device="cpu"), object(), None)
    assert record["decode_device"] == "cpu"


def test_a_gpu_decoded_video_is_read_on_its_own_thread(make_stub_analyzer, synthetic_video):
    import threading

    from khoroos.config import params_for_preset
    from khoroos.video.reader import VideoSource

    threads = set()

    class ThreadBound(VideoSource):
        thread_bound = True  # as when decoding on a GPU

        def get_frames(self, indices):
            threads.add(threading.get_ident())
            return super().get_frames(indices)

    analyzer = make_stub_analyzer()
    from dataclasses import replace

    analyzer.components = replace(analyzer.components, source_factory=ThreadBound)
    result = analyzer.analyze(synthetic_video, params=params_for_preset("fast", max_duration_seconds=4))
    assert result.predictions
    assert threads == {threading.get_ident()}, "every frame read on the thread that opened it"
