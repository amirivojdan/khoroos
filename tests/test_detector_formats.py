"""Detector choice and weight formats: settings, downloads, YOLOX loading and inference, CLI."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from khoroos import config
from khoroos.cli import app
from khoroos.config import DETECTOR_FORMAT_FILES, DETECTOR_MODELS, Settings
from khoroos.models import registry
from khoroos.models.yolox import YoloxDetector, letterbox
from khoroos.models.yolox_net import YOLOX

YOLOX_L = DETECTOR_MODELS["yolox-l"]["repo"]
#: The smallest YOLOX the architecture allows: fast enough to run in unit tests.
TINY = dict(depth=0.33, width=0.125)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for name in (
        "DETECTOR_PATH", "DETECTOR_REPO", "DETECTOR_MODEL", "DETECTOR_FORMAT",
        "ACTION_PATH", "ACTION_REPO", "ACTION_MODEL", "ACTION_FORMAT",
    ):
        monkeypatch.delenv(f"KHOROOS_{name}", raising=False)
    return Settings(device="cpu", cache_dir=tmp_path / "cache")


def yolox_config(**extra):
    return {
        "model_type": "yolox",
        "num_classes": 1,
        "id2label": {"0": "Chicken"},
        "input_size": [64, 64],
        "channel_order": "bgr",
        "pad_value": 114,
        **TINY,
        **extra,
    }


def tiny_network(seed=0):
    torch.manual_seed(seed)
    model = YOLOX(1, **TINY).eval()
    # Random batch-norm statistics, so folding them into the convolutions is exercised.
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.uniform_(-0.5, 0.5)
            module.running_var.uniform_(0.5, 2.0)
            module.weight.data.uniform_(0.5, 1.5)
            module.bias.data.uniform_(-0.2, 0.2)
    return model


def yolox_checkpoint(path, formats=("fp32",), network=None):
    """A real tiny YOLOX checkpoint directory in the requested formats."""
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(yolox_config()))
    network = network or tiny_network()
    state = {k: v.contiguous() for k, v in network.state_dict().items()}
    for fmt in formats:
        target = path / DETECTOR_FORMAT_FILES[fmt]
        target.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "fp32":
            save_file(state, target)
        elif fmt == "fp16":
            save_file({k: v.half() if v.is_floating_point() else v for k, v in state.items()}, target)
        else:
            target.touch()
    return path


def hub_snapshot(settings, repo_id, formats):
    repo_cache = settings.weights_dir / ("models--" + repo_id.replace("/", "--"))
    (repo_cache / "refs").mkdir(parents=True, exist_ok=True)
    (repo_cache / "refs" / "main").write_text("c" * 40)
    return yolox_checkpoint(repo_cache / "snapshots" / ("c" * 40), formats)


# ---------------------------------------------------------------------------
# Settings and format choice
# ---------------------------------------------------------------------------


def test_detector_model_selects_repository_and_a_custom_repository_overrides_it(settings):
    assert settings.detector_model == "dfine-l"
    assert settings.resolved_detector_repo == "amirivojdan/khoroos_detector_dfine_l"
    large = settings.with_overrides(detector_model="yolox-l")
    assert large.resolved_detector_repo == YOLOX_L
    assert large.with_overrides(detector_repo="me/mine").resolved_detector_repo == "me/mine"
    assert Settings(detector_repo=" ").detector_repo is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"detector_model": "yolox-xxl"},
        {"detector_model": "rtdetrv2"},
        {"detector_format": "onnx-q4"},
        {"detector_format": "int3"},
    ],
)
def test_unknown_detector_or_format_is_rejected(settings, overrides):
    with pytest.raises(ValueError):
        settings.with_overrides(**overrides)


@pytest.mark.parametrize(
    ("model", "device", "onnx", "expected"),
    [
        ("yolox-l", "cuda", True, "fp16"),
        ("yolox-s", "cuda:1", False, "fp16"),
        ("yolox-m", "cpu", True, "onnx-int8"),
        ("yolox-m", "cpu", False, "fp32"),
        ("yolox-s", "mps", True, "fp32"),
    ],
)
def test_auto_detector_format_depends_on_device_and_model(
    settings, monkeypatch, model, device, onnx, expected
):
    monkeypatch.setattr(registry, "onnxruntime_available", lambda: onnx)
    chosen = settings.with_overrides(detector_model=model)
    assert registry.detector_format(chosen, device) == expected


def test_local_detector_offers_the_formats_it_contains(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "onnxruntime_available", lambda: True)
    local = yolox_checkpoint(tmp_path / "local", formats=("onnx-fp32", "onnx-int8"))
    assert registry.available_formats(local, "detector") == ["onnx-fp32", "onnx-int8"]
    assert registry.detector_format(settings, "cpu", explicit=local) == "onnx-int8"
    custom = settings.with_overrides(detector_model="yolox-l", detector_repo="me/mine")
    assert registry.detector_format(custom, "cuda") == "fp32"


def test_only_the_selected_detector_format_is_downloaded(settings, monkeypatch):
    calls = []

    def download(repo_id, *, cache_dir, local_files_only=False, allow_patterns=None):
        calls.append((repo_id, local_files_only, allow_patterns))
        if local_files_only:
            raise registry.LocalEntryNotFoundError("not cached")
        return str(hub_snapshot(settings, repo_id, formats=("onnx-int8",)))

    monkeypatch.setattr(registry, "snapshot_download", download)
    chosen = settings.with_overrides(detector_model="yolox-l", detector_format="onnx-int8")
    path = registry.resolve_checkpoint("detector", settings=chosen)
    assert (path / "onnx/model_int8.onnx").exists()
    assert calls == [(YOLOX_L, True, None), (YOLOX_L, False, ["*.json", "onnx/model_int8.onnx"])]


def test_status_reports_detector_model_and_format(settings, monkeypatch):
    monkeypatch.setattr(registry, "onnxruntime_available", lambda: True)
    status = registry.checkpoint_status(settings.with_overrides(detector_model="yolox-s"))
    assert status["detector"]["model"] == "yolox-s"
    assert status["detector"]["format"] == "onnx-int8"
    assert status["detector"]["hub_repo"] == DETECTOR_MODELS["yolox-s"]["repo"]


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------


def test_folding_batch_norm_keeps_the_outputs():
    model = tiny_network()
    x = torch.rand(2, 3, 64, 64) * 255
    with torch.inference_mode():
        expected = model(x)
        actual = model.fuse()(x)
    assert expected.shape == (2, 8 * 8 + 4 * 4 + 2 * 2, 6)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-3)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def test_letterbox_scales_into_the_top_left_and_pads_with_grey():
    frame = torch.full((3, 72, 128), 200, dtype=torch.uint8)
    frame[0] = 10  # red channel
    batch, ratios = letterbox([frame], (64, 64), 114, torch.device("cpu"))
    assert ratios == [0.5]
    assert batch.shape == (1, 3, 64, 64)
    assert torch.all(batch[0, 0, :36] == 10) and torch.all(batch[0, 1, :36] == 200)
    assert torch.all(batch[0, :, 36:] == 114)


def test_letterbox_handles_mixed_frame_sizes_and_batched_tensors():
    small = torch.zeros(3, 32, 32, dtype=torch.uint8)
    wide = torch.full((3, 16, 128), 255, dtype=torch.uint8)
    batch, ratios = letterbox([small, wide, small], (64, 64), 114, torch.device("cpu"))
    assert ratios == [2.0, 0.5, 2.0]
    assert torch.all(batch[1, :, :8] == 255) and torch.all(batch[1, :, 8:] == 114)
    stacked, same = letterbox(torch.stack([small, small]), (64, 64), 114, torch.device("cpu"))
    assert same == [2.0, 2.0]
    torch.testing.assert_close(stacked, batch[[0, 2]])


def test_letterbox_matches_opencv_bilinear_scaling():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)
    expected = cv2.resize(image, (64, 36), interpolation=cv2.INTER_LINEAR)
    frame = torch.from_numpy(image).permute(2, 0, 1)
    batch, _ = letterbox([frame], (64, 64), 114, torch.device("cpu"))
    actual = batch[0, :, :36].permute(1, 2, 0).numpy()
    # OpenCV's fixed-point arithmetic can round the other way by one intensity level.
    assert np.abs(actual - expected.astype(np.float32)).max() <= 1


# ---------------------------------------------------------------------------
# YoloxDetector
# ---------------------------------------------------------------------------


def test_load_detector_picks_yolox_from_the_checkpoint(settings, tmp_path):
    from khoroos.models.detector import load_detector

    path = yolox_checkpoint(tmp_path / "yolox")
    detector = load_detector(checkpoint=path, settings=settings)
    assert isinstance(detector, YoloxDetector)
    assert detector.format == "fp32"
    assert detector.name == "yolox [fp32]"
    assert detector.id2label == {0: "Chicken"}


def test_load_detector_rejects_checkpoints_of_other_detectors(settings, tmp_path):
    from khoroos.models.detector import load_detector

    path = tmp_path / "other"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"model_type": "rt_detr_v2"}))
    (path / "model.safetensors").touch()
    with pytest.raises(ValueError, match="model_type 'rt_detr_v2'"):
        load_detector(checkpoint=path, settings=settings)
    with pytest.raises(ValueError, match="not a YOLOX checkpoint"):
        YoloxDetector(checkpoint=path, settings=settings)


def test_fp16_detector_weights_are_refused_on_a_cpu(settings, tmp_path):
    path = yolox_checkpoint(tmp_path / "yolox", formats=("fp16",))
    with pytest.raises(ValueError, match="FP16 detector weights need a GPU"):
        YoloxDetector(checkpoint=path, settings=settings, detector_format="fp16")


def test_postprocessing_scales_thresholds_suppresses_and_clamps(settings, tmp_path):
    detector = YoloxDetector(checkpoint=yolox_checkpoint(tmp_path / "yolox"), settings=settings)

    def fake_forward(batch):
        assert batch.shape == (2, 3, 64, 64)
        rows = [
            [20, 10, 8, 4, 0.9, 0.8],  # kept: score 0.72
            [21, 10, 8, 4, 0.9, 0.7],  # overlaps the first; suppressed
            [40, 20, 8, 4, 0.5, 0.5],  # below the threshold
            [2, 2, 8, 8, 0.9, 0.9],  # crosses the top-left edge; clamped
            [50, 20, float("inf"), 4, 0.9, 0.9],  # invalid geometry; dropped and counted
        ]
        first = torch.tensor(rows, dtype=torch.float32)
        second = torch.zeros(0, 6)
        padded = torch.zeros(2, len(rows), 6)
        padded[0] = first
        padded[1, : len(second)] = second
        return padded

    detector._forward = fake_forward
    frames = [torch.zeros(3, 36, 64, dtype=torch.uint8), torch.zeros(3, 64, 64, dtype=torch.uint8)]
    first, second = detector.detect(frames, confidence_threshold=0.3, nms_threshold=0.5)
    # 64x36 frames are scaled by 1 into the 64x64 input, so boxes keep their pixels.
    np.testing.assert_allclose(first.boxes, [[0, 0, 6, 6], [16, 8, 24, 12]])
    np.testing.assert_allclose(first.scores, [0.81, 0.72], rtol=1e-6)
    assert first.class_ids.tolist() == [0, 0]
    assert first.dropped_count == 1
    assert len(second) == 0


def test_boxes_are_returned_in_frame_pixels(settings, tmp_path):
    detector = YoloxDetector(checkpoint=yolox_checkpoint(tmp_path / "yolox"), settings=settings)
    detector._forward = lambda batch: torch.tensor([[[16, 8, 8, 4, 0.9, 0.9]]])
    # A 128x72 frame is halved to fit 64x64, so input pixels are doubled on the way back.
    (result,) = detector.detect([torch.zeros(3, 72, 128, dtype=torch.uint8)])
    np.testing.assert_allclose(result.boxes, [[24, 12, 40, 20]])


def test_tiny_detector_runs_on_every_kind_of_frame(settings, tmp_path):
    from PIL import Image

    detector = YoloxDetector(checkpoint=yolox_checkpoint(tmp_path / "yolox"), settings=settings)
    rng = np.random.default_rng(0)
    array = rng.integers(0, 256, (48, 80, 3), dtype=np.uint8)
    inputs = [
        torch.from_numpy(array).permute(2, 0, 1).contiguous(),
        array,
        Image.fromarray(array),
    ]
    # Tensors take the direct path, arrays and images go through PIL; both must agree.
    results = [detector.detect([x], confidence_threshold=0.0, nms_threshold=0.5)[0] for x in inputs]
    assert len(results[0]) > 0
    assert len(detector.detect(inputs, confidence_threshold=0.0)) == 3
    for result in results[1:]:
        np.testing.assert_array_equal(result.boxes, results[0].boxes)
    for result in results:
        assert np.all(result.boxes[:, [0, 2]] <= 80) and np.all(result.boxes[:, [1, 3]] <= 48)
    assert detector.detect([]) == []
    (empty,) = detector.detect(inputs[:1], confidence_threshold=1.0)
    assert len(empty) == 0


def test_onnx_detector_formats_match_pytorch(settings, tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    network = tiny_network()
    path = yolox_checkpoint(tmp_path / "yolox", formats=("fp32",), network=network)
    (path / "onnx").mkdir()
    fused = tiny_network().fuse()
    torch.onnx.export(
        fused,
        (torch.zeros(1, 3, 64, 64),),
        str(path / DETECTOR_FORMAT_FILES["onnx-fp32"]),
        input_names=["images"],
        output_names=["output"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=64)}},
        dynamo=True,
        external_data=False,
    )
    frames = [torch.randint(0, 256, (3, 48, 80), dtype=torch.uint8) for _ in range(3)]
    reference = YoloxDetector(checkpoint=path, settings=settings, detector_format="fp32")
    onnx = YoloxDetector(checkpoint=path, settings=settings, detector_format="onnx-fp32")
    assert onnx.session is not None and onnx.name == "yolox [onnx-fp32]"
    for expected, actual in zip(
        reference.detect(frames, confidence_threshold=0.0),
        onnx.detect(frames, confidence_threshold=0.0),
        strict=True,
    ):
        np.testing.assert_allclose(actual.boxes, expected.boxes, atol=1e-2)
        np.testing.assert_allclose(actual.scores, expected.scores, atol=1e-4)


# ---------------------------------------------------------------------------
# Parallel loading, CLI and Python API
# ---------------------------------------------------------------------------


def test_detector_replicas_share_one_automatic_format(settings, monkeypatch):
    from khoroos.models.parallel import ParallelDetector, build_detector

    seen = []

    class FakeDetector:
        checkpoint = "fake"

        def __init__(self, settings=None):
            self.device = settings.device
            seen.append(settings.detector_format)

    monkeypatch.setattr("khoroos.models.detector.load_detector", FakeDetector)
    model = build_detector(
        settings.with_overrides(detector_model="yolox-m"), devices=["cuda:0", "cuda:1"]
    )
    try:
        assert isinstance(model, ParallelDetector)
        assert seen == ["fp16", "fp16"]
    finally:
        model.close()


def test_models_list_shows_detectors(settings, monkeypatch):
    monkeypatch.setattr(config, "_settings", settings.with_overrides(detector_model="yolox-m"))
    result = CliRunner().invoke(app, ["models", "list"])
    assert result.exit_code == 0, result.output
    for name, info in DETECTOR_MODELS.items():
        assert name in result.output
        assert info["repo"] in result.output
    assert "yolox-m  (selected)" in result.output
    assert "videomae-base  (selected)" in result.output


def test_models_download_fetches_every_detector_format_on_request(settings, monkeypatch):
    requested = []

    def resolve(kind, explicit=None, settings=None, allow_download=True, fmt=None):
        requested.append((kind, fmt, settings.detector_model))
        return "somewhere"

    monkeypatch.setattr(config, "_settings", settings)
    monkeypatch.setattr(registry, "resolve_checkpoint", resolve)
    result = CliRunner().invoke(
        app, ["models", "download", "--detector-model", "yolox-s", "--detector-format", "all"]
    )
    assert result.exit_code == 0, result.output
    assert requested == [("detector", fmt, "yolox-s") for fmt in DETECTOR_FORMAT_FILES] + [
        ("action", None, "yolox-s")
    ]


def test_analyze_rejects_an_unknown_detector(synthetic_video):
    result = CliRunner().invoke(
        app, ["analyze", str(synthetic_video), "--detector-model", "yolox-xxl"]
    )
    assert result.exit_code != 0
    assert "detector_model must be one of" in result.output


def test_python_api_selects_detector_and_format(settings):
    import khoroos
    from khoroos import AnalysisRunner, VideoAnalyzer

    assert khoroos.DETECTOR_MODELS is DETECTOR_MODELS
    analyzer = VideoAnalyzer(settings, detector_model="yolox-l", detector_format="onnx-int8")
    assert analyzer.settings.detector_model == "yolox-l"
    assert analyzer.settings.detector_format == "onnx-int8"
    assert VideoAnalyzer(settings).settings.detector_model == "dfine-l"
    runner = AnalysisRunner(settings=settings, detector_model="yolox-s")
    assert runner.settings.detector_model == "yolox-s"

    with pytest.raises(ValueError, match="detector_model"):
        VideoAnalyzer(settings, detector_model="yolox-xxl")
    with pytest.raises(ValueError, match="injected detector"):
        VideoAnalyzer(settings, detector=object(), detector_model="yolox-s")
    with pytest.raises(ValueError, match="VideoAnalyzer"):
        AnalysisRunner(VideoAnalyzer(settings), detector_format="fp16")


# ---------------------------------------------------------------------------
# Default confidence
# ---------------------------------------------------------------------------


def test_detection_confidence_defaults_to_the_detectors_own(settings, tmp_path):
    from khoroos.config import AnalysisParams, params_for_preset
    from khoroos.interfaces import default_confidence

    assert AnalysisParams().detection_confidence is None
    assert params_for_preset("balanced").detection_confidence is None
    assert params_for_preset("balanced", detection_confidence=0.4).detection_confidence == 0.4
    assert all(DETECTOR_MODELS[f"yolox-{s}"]["default_confidence"] == 0.70 for s in "sml")

    path = yolox_checkpoint(tmp_path / "yolox")
    assert YoloxDetector(checkpoint=path, settings=settings).default_confidence == 0.30
    config = json.loads((path / "config.json").read_text())
    (path / "config.json").write_text(json.dumps(config | {"default_confidence": 0.7}))
    assert YoloxDetector(checkpoint=path, settings=settings).default_confidence == 0.7
    assert default_confidence(object()) == 0.30


@pytest.mark.parametrize(("declared", "explicit", "used"), [(0.7, None, 0.7), (0.7, 0.2, 0.2)])
def test_the_analysis_uses_and_records_the_threshold(
    make_stub_analyzer, synthetic_video, declared, explicit, used
):
    from khoroos.config import params_for_preset

    analyzer = make_stub_analyzer()
    detector = analyzer.detector
    seen = []
    original = detector.detect

    def detect(images, confidence_threshold=0.3, **options):
        seen.append(confidence_threshold)
        return original(images, confidence_threshold=confidence_threshold, **options)

    detector.detect = detect
    detector.default_confidence = declared
    params = params_for_preset("fast", max_duration_seconds=1, detection_confidence=explicit)
    result = analyzer.analyze(synthetic_video, params=params)
    assert set(seen) == {used}
    assert result.params["detection_confidence"] == used


# ---------------------------------------------------------------------------
# Frame helpers and annotation output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec", ["yolo", "coco"])
def test_detect_annotations_encode_clamped_edge_boxes(settings, tmp_path, codec):
    from khoroos.annotations import CocoCodec, YoloCodec

    codec = YoloCodec([0]) if codec == "yolo" else CocoCodec(image_id=1)
    detector = YoloxDetector(checkpoint=yolox_checkpoint(tmp_path / "yolox"), settings=settings)
    # One box crossing the left edge of a 64x32 frame (scaled by 1 into the 64x64 input).
    detector._forward = lambda batch: torch.tensor([[[5, 16, 20, 20, 0.9, 0.9]]])
    output = detector.detect_annotations(
        [np.zeros((32, 64, 3), np.uint8)], codec, image_sizes=[(64, 32)]
    )[0]
    decoded = codec.decode(output, width=64, height=32)
    np.testing.assert_allclose(decoded.boxes, [[0, 6, 15, 26]], atol=1e-4)
    assert decoded.class_ids.tolist() == [0]


def test_as_uint8_frames_returns_host_tensors_and_rejects_other_inputs():
    from khoroos.models.detector import as_uint8_frames

    frames = [torch.zeros((3, 8, 8), dtype=torch.uint8)]
    assert all(frame.device.type == "cpu" for frame in as_uint8_frames(frames))
    assert as_uint8_frames(torch.zeros((2, 3, 8, 8), dtype=torch.uint8)).device.type == "cpu"
    assert as_uint8_frames([np.zeros((8, 8, 3), np.uint8)]) is None
    assert as_uint8_frames([torch.zeros((3, 8, 8), dtype=torch.float32)]) is None
    assert as_uint8_frames([torch.zeros((1, 8, 8), dtype=torch.uint8)]) is None
