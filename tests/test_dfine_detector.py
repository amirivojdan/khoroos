"""D-FINE detectors: selection, loading, post-processing and the ONNX format."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from khoroos.config import DETECTOR_FORMAT_FILES, DETECTOR_MODELS, Settings
from khoroos.models import registry
from khoroos.models.detector import detector_family, load_detector

transformers = pytest.importorskip("transformers")

#: A small input keeps the network fast on a CPU; D-FINE-N's strides give 8x8 + 4x4 anchors.
INPUT = 128


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for name in ("DETECTOR_PATH", "DETECTOR_REPO", "DETECTOR_MODEL", "DETECTOR_FORMAT"):
        monkeypatch.delenv(f"KHOROOS_{name}", raising=False)
    return Settings(device="cpu", cache_dir=tmp_path / "cache")


def tiny_config():
    """D-FINE-N's architecture with one class and few queries (randomly initialised)."""
    config = transformers.DFineConfig()
    config.num_labels = 1
    config.id2label = {0: "Chicken"}
    config.label2id = {"Chicken": 0}
    backbone = config.backbone_config
    backbone.hidden_sizes = [128, 256, 512, 1024]
    backbone.layer_type = "basic"
    backbone.embedding_size = 32
    backbone.stem_channels = [3, 16, 16]
    backbone.stage_in_channels = [16, 64, 256, 512]
    backbone.stage_mid_channels = [16, 32, 64, 128]
    backbone.stage_out_channels = [64, 256, 512, 1024]
    backbone.stage_num_blocks = [1, 1, 2, 1]
    backbone.stage_downsample = [False, True, True, True]
    backbone.stage_light_block = [False, False, True, True]
    backbone.stage_kernel_size = [3, 3, 5, 5]
    backbone.stage_numb_of_layers = [3, 3, 3, 3]
    backbone.out_indices = [3, 4]
    backbone.use_learnable_affine_block = True
    config.num_feature_levels = 2
    config.encoder_ffn_dim = 512
    config.encode_proj_layers = [1]
    config.d_model = 128
    config.encoder_hidden_dim = 128
    config.decoder_ffn_dim = 512
    config.encoder_in_channels = [512, 1024]
    config.decoder_n_points = [6, 6]
    config.decoder_in_channels = [128, 128]
    config.feat_strides = [16, 32]
    config.depth_mult = 0.5
    config.decoder_layers = 3
    config.hidden_expansion = 0.34
    config.head_dim = config.d_model // config.decoder_attention_heads
    config.num_queries = 20
    config.input_size = [INPUT, INPUT]
    config.default_confidence = 0.55
    return config


@pytest.fixture(scope="module")
def network():
    torch.manual_seed(0)
    return transformers.DFineForObjectDetection(tiny_config()).eval()


def dfine_checkpoint(path, network, formats=("fp32",)):
    """A real tiny D-FINE checkpoint directory in the requested formats."""
    import copy
    import tempfile
    from pathlib import Path

    network.save_pretrained(path)
    if "fp32" not in formats:
        (path / DETECTOR_FORMAT_FILES["fp32"]).unlink()
    if "fp16" in formats:
        with tempfile.TemporaryDirectory() as temp:
            copy.deepcopy(network).half().save_pretrained(temp)
            (Path(temp) / "model.safetensors").replace(path / DETECTOR_FORMAT_FILES["fp16"])
    return path


def frames(count=2, height=72, width=96, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 256, (3, height, width), dtype=torch.uint8, generator=generator)
            for _ in range(count)]


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", ["n", "s", "m", "l", "x"])
def test_dfine_models_are_published_in_every_format(settings, size):
    model = DETECTOR_MODELS[f"dfine-{size}"]
    assert model["family"] == "dfine"
    assert model["repo"] == f"amirivojdan/khoroos_detector_dfine_{size}"
    assert model["formats"] == tuple(DETECTOR_FORMAT_FILES)
    chosen = settings.with_overrides(detector_model=f"dfine-{size}")
    assert chosen.resolved_detector_repo == model["repo"]
    assert detector_family(settings=chosen) == "dfine"


def test_every_published_detector_names_its_family():
    assert {m["family"] for m in DETECTOR_MODELS.values()} == {"yolox", "dfine"}
    assert detector_family(settings=Settings(detector_model="yolox-s")) == "yolox"


@pytest.mark.parametrize(("model", "cpu"), [("dfine-n", "onnx-fp32"), ("dfine-s", "onnx-fp32"),
                                          ("dfine-m", "onnx-int8"), ("dfine-l", "onnx-int8")])
def test_auto_format_for_a_dfine_model(settings, monkeypatch, model, cpu):
    monkeypatch.setattr(registry, "onnxruntime_available", lambda: True)
    chosen = settings.with_overrides(detector_model=model)
    assert registry.detector_format(chosen, "cuda") == "fp16"
    assert registry.detector_format(chosen, "cpu") == cpu
    monkeypatch.setattr(registry, "onnxruntime_available", lambda: False)
    assert registry.detector_format(chosen, "cpu") == "fp32"


def test_a_local_checkpoint_declares_its_family(settings, tmp_path, network):
    path = dfine_checkpoint(tmp_path / "dfine", network)
    assert detector_family(path, settings) == "dfine"
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"model_type": "rt_detr_v2"}))
    with pytest.raises(ValueError, match="model_type 'rt_detr_v2'"):
        detector_family(other, settings)


def test_a_custom_repository_is_identified_from_its_config(settings, tmp_path, monkeypatch):
    import huggingface_hub

    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_type": "d_fine"}))
    fetched = []

    def download(repo_id, filename, cache_dir):
        fetched.append((repo_id, filename))
        return str(config)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    chosen = settings.with_overrides(detector_repo="me/my-dfine")
    assert detector_family(settings=chosen) == "dfine"
    assert fetched == [("me/my-dfine", "config.json")]


# ---------------------------------------------------------------------------
# Loading and inference
# ---------------------------------------------------------------------------


def test_load_detector_picks_dfine_from_the_checkpoint(settings, tmp_path, network):
    from khoroos.models.dfine import DFineDetector

    detector = load_detector(checkpoint=dfine_checkpoint(tmp_path / "dfine", network),
                             settings=settings)
    assert isinstance(detector, DFineDetector)
    assert detector.format == "fp32"
    assert detector.name == "dfine [fp32]"
    assert detector.input_size == (INPUT, INPUT)
    assert detector.default_confidence == 0.55
    assert detector.id2label == {0: "Chicken"}


def test_dfine_detector_refuses_other_checkpoints(settings, tmp_path):
    from khoroos.models.dfine import DFineDetector

    path = tmp_path / "yolox"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"model_type": "yolox"}))
    (path / "model.safetensors").touch()
    with pytest.raises(ValueError, match="not a D-FINE checkpoint"):
        DFineDetector(checkpoint=path, settings=settings)


def test_fp16_dfine_weights_are_refused_on_a_cpu(settings, tmp_path, network):
    from khoroos.models.dfine import DFineDetector

    path = dfine_checkpoint(tmp_path / "dfine", network, formats=("fp16",))
    with pytest.raises(ValueError, match="FP16 detector weights need a GPU"):
        DFineDetector(checkpoint=path, settings=settings, detector_format="fp16")


def test_resize_ignores_proportions_and_scales_to_unit_range():
    from khoroos.models.dfine import resize

    batch = resize([torch.full((3, 36, 64), 255, dtype=torch.uint8),
                    torch.zeros(3, 128, 128, dtype=torch.uint8)], (32, 32), torch.device("cpu"))
    assert batch.shape == (2, 3, 32, 32)
    torch.testing.assert_close(batch[0], torch.ones(3, 32, 32))
    torch.testing.assert_close(batch[1], torch.zeros(3, 32, 32))


def test_postprocessing_scales_thresholds_suppresses_and_clamps(settings, tmp_path, network):
    from khoroos.models.dfine import DFineDetector

    detector = DFineDetector(checkpoint=dfine_checkpoint(tmp_path / "dfine", network),
                             settings=settings)

    def logit(p):
        return float(np.log(p / (1 - p)))

    def fake_forward(batch):
        assert batch.shape == (2, 3, INPUT, INPUT)
        # Normalised centre x, centre y, width, height.
        boxes = torch.tensor([[
            [0.50, 0.50, 0.20, 0.20],  # kept
            [0.51, 0.50, 0.20, 0.20],  # overlaps the first; suppressed
            [0.20, 0.20, 0.10, 0.10],  # below the threshold
            [0.02, 0.02, 0.10, 0.10],  # crosses the top-left edge; clamped
            [0.80, 0.80, float("nan"), 0.1],  # invalid geometry; dropped and counted
        ], [[0.5, 0.5, 0.1, 0.1]] * 5])
        logits = torch.tensor([[[logit(0.9)], [logit(0.8)], [logit(0.2)], [logit(0.7)],
                                [logit(0.9)]], [[logit(0.1)]] * 5])
        return logits, boxes

    detector._forward = fake_forward
    frames_in = [torch.zeros(3, 50, 200, dtype=torch.uint8), torch.zeros(3, 64, 64, dtype=torch.uint8)]
    first, second = detector.detect(frames_in, confidence_threshold=0.3, nms_threshold=0.5)
    # Boxes are fractions of the frame, whatever its proportions: 200 wide, 50 high.
    np.testing.assert_allclose(first.boxes, [[80, 20, 120, 30], [0, 0, 14, 3.5]], atol=1e-4)
    np.testing.assert_allclose(first.scores, [0.9, 0.7], rtol=1e-5)
    assert first.class_ids.tolist() == [0, 0]
    assert first.dropped_count == 1
    assert len(second) == 0


def test_tiny_dfine_runs_on_every_kind_of_frame(settings, tmp_path, network):
    from PIL import Image

    detector = load_detector(checkpoint=dfine_checkpoint(tmp_path / "dfine", network),
                             settings=settings)
    array = np.random.default_rng(0).integers(0, 256, (48, 80, 3), dtype=np.uint8)
    inputs = [torch.from_numpy(array).permute(2, 0, 1).contiguous(), array, Image.fromarray(array)]
    results = [detector.detect([x], confidence_threshold=0.0, nms_threshold=1.0)[0] for x in inputs]
    assert len(results[0]) > 0
    for result in results[1:]:
        np.testing.assert_array_equal(result.boxes, results[0].boxes)
    for result in results:
        assert np.all(result.boxes[:, [0, 2]] <= 80) and np.all(result.boxes[:, [1, 3]] <= 48)
    assert len(detector.detect(inputs, confidence_threshold=0.0)) == 3
    assert detector.detect([]) == []
    (empty,) = detector.detect(inputs[:1], confidence_threshold=1.0)
    assert len(empty) == 0


def test_onnx_dfine_matches_pytorch(settings, tmp_path, network):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from khoroos.models.dfine import DFineDetector

    path = dfine_checkpoint(tmp_path / "dfine", network)

    class Network(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, images):
            out = self.model(pixel_values=images)
            return out.logits, out.pred_boxes

    (path / "onnx").mkdir()
    torch.onnx.export(
        Network(network), (torch.rand(2, 3, INPUT, INPUT),),
        str(path / DETECTOR_FORMAT_FILES["onnx-fp32"]),
        input_names=["images"], output_names=["logits", "pred_boxes"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}, "pred_boxes": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    reference = DFineDetector(checkpoint=path, settings=settings, detector_format="fp32")
    onnx = DFineDetector(checkpoint=path, settings=settings, detector_format="onnx-fp32")
    assert onnx.session is not None and onnx.name == "dfine [onnx-fp32]"
    batch = frames(3)
    for expected, actual in zip(
        reference.detect(batch, confidence_threshold=0.0, nms_threshold=1.0),
        onnx.detect(batch, confidence_threshold=0.0, nms_threshold=1.0),
        strict=True,
    ):
        # ONNX Runtime may return the queries in another order: compare them sorted.
        assert len(actual) == len(expected)
        order_e, order_a = np.argsort(-expected.scores), np.argsort(-actual.scores)
        np.testing.assert_allclose(actual.scores[order_a], expected.scores[order_e], atol=1e-3)
        np.testing.assert_allclose(actual.boxes[order_a][:5], expected.boxes[order_e][:5], atol=0.1)
