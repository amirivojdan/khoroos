"""Action model and weight-format selection: settings, downloads, loading and the CLI."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from khoroos import config
from khoroos.cli import app
from khoroos.config import ACTION_FORMAT_FILES, ACTION_MODELS, Settings
from khoroos.models import registry
from khoroos.models.parallel import ParallelClassifier, build_recognizer

LARGE = ACTION_MODELS["videomae-large"]["repo"]


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for name in ("ACTION_PATH", "ACTION_REPO", "ACTION_MODEL", "ACTION_FORMAT"):
        monkeypatch.delenv(f"KHOROOS_{name}", raising=False)
    return Settings(device="cpu", cache_dir=tmp_path / "cache")


def write_checkpoint(path, formats=("fp32",), labels=("a", "b", "c"), frames=4):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"id2label": dict(enumerate(labels)), "frames_per_clip": frames})
    )
    (path / "video_preprocessor_config.json").write_text("{}")
    for fmt in formats:
        weights = path / ACTION_FORMAT_FILES[fmt]
        weights.parent.mkdir(parents=True, exist_ok=True)
        weights.touch()
    return path


def hub_snapshot(settings, repo_id, formats):
    repo_cache = settings.weights_dir / ("models--" + repo_id.replace("/", "--"))
    (repo_cache / "refs").mkdir(parents=True, exist_ok=True)
    (repo_cache / "refs" / "main").write_text("b" * 40)
    return write_checkpoint(repo_cache / "snapshots" / ("b" * 40), formats)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def test_model_selects_repository_and_a_custom_repository_overrides_it(settings):
    assert settings.action_model == "videomae-base"
    assert settings.resolved_action_repo == ACTION_MODELS["videomae-base"]["repo"]
    large = settings.with_overrides(action_model="videomae-large")
    assert large.resolved_action_repo == LARGE
    assert large.with_overrides(action_repo="me/mine").resolved_action_repo == "me/mine"
    assert Settings(action_repo=" ").action_repo is None


@pytest.mark.parametrize(
    "overrides",
    [{"action_model": "videomae-huge"}, {"action_model": "vjepa2"}, {"action_format": "int3"}],
)
def test_unknown_model_or_format_is_rejected(settings, overrides):
    with pytest.raises(ValueError):
        settings.with_overrides(**overrides)


# ---------------------------------------------------------------------------
# Automatic format choice
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "device", "onnx", "expected"),
    [
        ("videomae-large", "cuda", True, "fp16"),
        ("videomae-large", "cuda:1", False, "fp16"),
        ("videomae-large", "cpu", True, "onnx-int8"),
        ("videomae-large", "cpu", False, "fp32"),
        ("videomae-large", "mps", True, "fp32"),
    ],
)
def test_auto_format_depends_on_device_and_what_the_model_offers(
    settings, monkeypatch, model, device, onnx, expected
):
    monkeypatch.setattr(registry, "onnxruntime_available", lambda: onnx)
    chosen = settings.with_overrides(action_model=model)
    assert registry.action_format(chosen, device) == expected


def test_explicit_format_wins_and_custom_sources_offer_their_files(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "onnxruntime_available", lambda: True)
    assert registry.action_format(settings.with_overrides(action_format="onnx-q4"), "cuda") == (
        "onnx-q4"
    )
    custom_repo = settings.with_overrides(action_model="videomae-large", action_repo="me/mine")
    assert registry.action_format(custom_repo, "cuda") == "fp32"

    local = write_checkpoint(tmp_path / "local", formats=("onnx-int8", "onnx-fp32"))
    assert registry.available_formats(local) == ["onnx-fp32", "onnx-int8"]
    assert registry.action_format(settings.with_overrides(action_path=local), "cpu") == "onnx-int8"
    assert registry.action_format(settings, "cpu", explicit=local) == "onnx-int8"


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------


def test_only_the_selected_format_is_downloaded(settings, monkeypatch):
    calls = []

    def download(repo_id, *, cache_dir, local_files_only=False, allow_patterns=None):
        calls.append((local_files_only, allow_patterns))
        if local_files_only:
            raise registry.LocalEntryNotFoundError("not cached")
        return str(hub_snapshot(settings, repo_id, formats=("onnx-int8",)))

    monkeypatch.setattr(registry, "snapshot_download", download)
    chosen = settings.with_overrides(action_model="videomae-large", action_format="onnx-int8")
    path = registry.resolve_checkpoint("action", settings=chosen)
    assert (path / "onnx/model_int8.onnx").exists()
    assert calls == [(True, None), (False, ["*.json", "onnx/model_int8.onnx"])]


def test_a_cached_snapshot_must_contain_the_selected_format(settings, monkeypatch):
    path = hub_snapshot(settings, LARGE, formats=("fp32",))
    fp32 = settings.with_overrides(action_model="videomae-large", action_format="fp32")
    assert registry.resolve_checkpoint("action", settings=fp32, allow_download=False) == path

    fp16 = fp32.with_overrides(action_format="fp16")
    with pytest.raises(registry.CheckpointNotFoundError, match=r"\(fp16\)"):
        registry.resolve_checkpoint("action", settings=fp16, allow_download=False)

    def download(repo_id, active_settings, allow_patterns=None):
        assert allow_patterns == ["*.json", "model.fp16.safetensors", "model.fp16.safetensors.index.json"]
        (path / "model.fp16.safetensors").touch()
        return path

    monkeypatch.setattr(registry, "_download_from_hub", download)
    assert registry.resolve_checkpoint("action", settings=fp16) == path


def test_a_repository_without_the_format_says_so(settings, monkeypatch):
    path = hub_snapshot(settings, "me/mine", formats=("fp32",))
    monkeypatch.setattr(registry, "_download_from_hub", lambda *args: path)
    custom = settings.with_overrides(action_repo="me/mine", action_format="onnx-int8")
    with pytest.raises(registry.CheckpointNotFoundError, match="does not provide the onnx-int8"):
        registry.resolve_checkpoint("action", settings=custom)


def test_status_reports_model_and_format(settings, monkeypatch):
    monkeypatch.setattr(registry, "onnxruntime_available", lambda: True)
    status = registry.checkpoint_status(settings.with_overrides(action_model="videomae-base"))
    assert status["action"]["model"] == "videomae-base"
    assert status["action"]["format"] == "onnx-int8"
    assert status["action"]["hub_repo"] == ACTION_MODELS["videomae-base"]["repo"]
    custom = registry.checkpoint_status(settings.with_overrides(action_repo="me/mine"))
    assert custom["action"]["model"] is None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def test_replicas_share_one_automatic_format(settings, monkeypatch):
    seen = []

    class FakeModel:
        checkpoint = "fake"
        classes = list(config.ACTION_CLASSES)
        num_frames = 16

        def __init__(self, settings=None):
            self.device = settings.device
            seen.append(settings.action_format)

    monkeypatch.setattr("khoroos.models.action.ActionRecognizer", FakeModel, raising=False)
    model = build_recognizer(
        settings.with_overrides(action_model="videomae-large"), devices=["cuda:0", "cuda:1"]
    )
    try:
        assert isinstance(model, ParallelClassifier)
        assert seen == ["fp16", "fp16"]
    finally:
        model.close()


def test_fp16_weights_are_refused_on_a_cpu(settings, tmp_path):
    from khoroos.models.action import ActionRecognizer

    path = write_checkpoint(tmp_path / "model", formats=("fp16",))
    with pytest.raises(ValueError, match="FP16 action weights need a GPU"):
        ActionRecognizer(checkpoint=path, settings=settings, action_format="fp16")


def onnx_checkpoint(path, frames=4, size=8, classes=("a", "b", "c")):
    """A tiny real ONNX classifier: flattened pixels times a fixed matrix."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper
    from transformers import VideoMAEVideoProcessor

    write_checkpoint(path, formats=(), labels=classes, frames=frames)
    VideoMAEVideoProcessor(
        size={"shortest_edge": size}, crop_size={"height": size, "width": size}
    ).save_pretrained(path)
    features = frames * 3 * size * size
    weight = np.random.default_rng(0).standard_normal((features, len(classes))).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Flatten", ["pixel_values"], ["flat"], axis=1),
            helper.make_node("MatMul", ["flat", "weight"], ["logits"]),
        ],
        "tiny",
        [
            helper.make_tensor_value_info(
                "pixel_values", TensorProto.FLOAT, ["batch", frames, 3, size, size]
            )
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", len(classes)])],
        [numpy_helper.from_array(weight, "weight")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    (path / "onnx").mkdir()
    onnx.save(model, path / "onnx" / "model_int8.onnx")
    return path, weight


def test_onnx_format_runs_with_onnx_runtime(settings, tmp_path):
    from khoroos.models.action import ActionRecognizer

    path, weight = onnx_checkpoint(tmp_path / "onnx-model")
    model = ActionRecognizer(checkpoint=path, settings=settings, classes=["c", "a"])
    assert model.format == "onnx-int8"  # auto: the only format this directory offers
    assert model.num_frames == 4
    assert model.name == "onnx-model [onnx-int8]"

    clips = [torch.randint(0, 255, (7, 3, 12, 10), dtype=torch.uint8) for _ in range(2)]
    probabilities = model.classify(clips)

    from khoroos.models.action import sample_frame_indices

    resampled = [clip[torch.as_tensor(sample_frame_indices(7, 4))] for clip in clips]
    pixels = model.processor(resampled, return_tensors="pt")["pixel_values"].numpy()
    logits = torch.from_numpy(pixels.reshape(2, -1) @ weight)
    expected = torch.softmax(logits, dim=-1).numpy()[:, [2, 0]]
    np.testing.assert_allclose(probabilities, expected, rtol=1e-4, atol=1e-6)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_models_list_shows_every_model_and_format(settings, monkeypatch):
    monkeypatch.setattr(config, "_settings", settings)
    result = CliRunner().invoke(app, ["models", "list"])
    assert result.exit_code == 0, result.output
    for name, info in ACTION_MODELS.items():
        assert name in result.output
        assert info["repo"] in result.output
    assert "videomae-base  (selected)" in result.output
    assert "onnx-q4" in result.output


def test_models_download_fetches_every_format_on_request(settings, monkeypatch):
    requested = []

    def resolve(kind, explicit=None, settings=None, allow_download=True, fmt=None):
        requested.append((kind, fmt, settings.action_model))
        return "somewhere"

    monkeypatch.setattr(config, "_settings", settings)
    monkeypatch.setattr(registry, "resolve_checkpoint", resolve)
    result = CliRunner().invoke(
        app, ["models", "download", "--action-model", "videomae-small", "--action-format", "all"]
    )
    assert result.exit_code == 0, result.output
    assert requested == [("detector", None, "videomae-small")] + [
        ("action", fmt, "videomae-small") for fmt in ACTION_FORMAT_FILES
    ]


def test_analyze_rejects_an_unknown_action_model(synthetic_video):
    result = CliRunner().invoke(
        app, ["analyze", str(synthetic_video), "--action-model", "videomae-huge"]
    )
    assert result.exit_code != 0
    assert "action_model must be one of" in result.output


def test_python_api_selects_model_and_format(settings):
    import khoroos
    from khoroos import AnalysisRunner, VideoAnalyzer

    assert khoroos.ACTION_MODELS is ACTION_MODELS
    analyzer = VideoAnalyzer(settings, action_model="videomae-base", action_format="onnx-int8")
    assert analyzer.settings.action_model == "videomae-base"
    assert analyzer.settings.action_format == "onnx-int8"
    assert analyzer.settings.resolved_action_repo == ACTION_MODELS["videomae-base"]["repo"]
    # Unset arguments keep the configured choice.
    assert VideoAnalyzer(settings).settings.action_model == settings.action_model

    runner = AnalysisRunner(settings=settings, action_model="videomae-small")
    assert runner.analyzer.settings.action_model == "videomae-small"
    assert runner.settings.action_model == "videomae-small"


def test_python_api_rejects_unknown_or_conflicting_choices(settings):
    from khoroos import AnalysisRunner, VideoAnalyzer

    with pytest.raises(ValueError, match="action_model"):
        VideoAnalyzer(settings, action_model="videomae-huge")
    with pytest.raises(ValueError):
        VideoAnalyzer(settings, action_format="onnx-int2")
    with pytest.raises(ValueError, match="injected recognizer"):
        VideoAnalyzer(settings, recognizer=object(), action_model="videomae-base")
    with pytest.raises(ValueError, match="VideoAnalyzer"):
        AnalysisRunner(VideoAnalyzer(settings), action_format="fp16")
