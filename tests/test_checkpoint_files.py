"""A checkpoint counts as complete only with every file its weights are read from."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from khoroos.models import registry
from khoroos.models.files import onnx_external_data, weight_files


def write_config(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"id2label": {"0": "chicken"}}))
    (path / "video_preprocessor_config.json").write_text("{}")
    return path


def write_index(path, shards):
    weight_map = {f"layer{i}.weight": name for i, name in enumerate(shards)}
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def test_a_split_checkpoint_needs_every_shard(tmp_path):
    folder = write_config(tmp_path / "split")
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    write_index(folder, shards)
    (folder / shards[0]).write_bytes(b"first")
    found = weight_files(folder, None)
    assert found.missing == (shards[1],) and not found.complete
    assert "missing model-00002-of-00002.safetensors" in registry.checkpoint_problem(folder)
    (folder / shards[1]).write_bytes(b"second")
    assert registry.checkpoint_problem(folder) is None


def test_a_lone_shard_without_its_index_is_not_a_checkpoint(tmp_path):
    folder = write_config(tmp_path / "lone")
    (folder / "model-00001-of-00002.safetensors").write_bytes(b"first")
    assert not registry._is_checkpoint(folder)


def test_a_shard_outside_the_checkpoint_is_never_used(tmp_path):
    folder = write_config(tmp_path / "escaping")
    (tmp_path / "elsewhere.safetensors").write_bytes(b"not ours")
    write_index(folder, ["../elsewhere.safetensors"])
    found = weight_files(folder, None)
    assert not found.complete and found.missing == ("../elsewhere.safetensors",)


def test_the_action_model_needs_its_processor_settings(tmp_path):
    folder = write_config(tmp_path / "action")
    (folder / "model.safetensors").write_bytes(b"weights")
    assert registry._is_checkpoint(folder, "action")
    (folder / "video_preprocessor_config.json").unlink()
    assert "preprocessor_config.json" in registry.checkpoint_problem(folder, "action")
    assert registry._is_checkpoint(folder, "detector")


def test_an_onnx_model_needs_the_data_files_it_names(tmp_path, onnx_model):
    folder = write_config(tmp_path / "onnx-model")
    model = onnx_model(folder / "onnx" / "model.onnx", "tensor-data.bin")
    assert onnx_external_data(model) == ["tensor-data.bin"]
    assert registry._is_checkpoint(folder, "detector", "onnx-fp32")
    (folder / "onnx" / "tensor-data.bin").unlink()
    assert registry.checkpoint_problem(folder, "detector", "onnx-fp32") == (
        "missing onnx/tensor-data.bin"
    )


def test_a_model_with_its_weights_inside_names_no_data_file(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(graph), path)
    assert onnx_external_data(path) == []


def test_a_download_fetches_the_data_files_the_model_names(tmp_path, monkeypatch, onnx_model):
    from khoroos.config import Settings

    settings = Settings(device="cpu", cache_dir=tmp_path / "cache", detector_format="onnx-fp32")
    folder = tmp_path / "snapshot"
    requests = []

    def download(repo_id, active_settings, allow_patterns=None):
        requests.append(allow_patterns)
        if len(requests) == 1:
            write_config(folder)
            onnx_model(folder / "onnx" / "model.onnx", "model.onnx.weights")
            # As if the first request had not matched the data file's name.
            (folder / "onnx" / "model.onnx.weights").rename(tmp_path / "held-back")
        else:
            (tmp_path / "held-back").rename(folder / "onnx" / "model.onnx.weights")
        return folder

    monkeypatch.setattr(registry, "_cached_snapshot", lambda repo_id, settings: None)
    monkeypatch.setattr(registry, "_download_from_hub", download)
    assert registry.resolve_checkpoint("detector", settings=settings) == folder
    assert requests == [["*.json", "onnx/model.onnx"], ["onnx/model.onnx.weights"]]


def hub_layout(tmp_path, files):
    """A snapshot as the Hugging Face cache lays it out: each file a link into ``blobs``."""
    blobs, snapshot = tmp_path / "blobs", tmp_path / "snapshots" / ("c" * 40)
    blobs.mkdir(parents=True)
    for i, (name, data) in enumerate(files.items()):
        blob = blobs / f"blob{i}"
        blob.write_bytes(data)
        link = snapshot / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(Path("../" * (len(Path(name).parts) + 1)) / "blobs" / blob.name)
    return snapshot


def test_a_split_checkpoint_in_the_hub_cache_is_complete(tmp_path):
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    index = {"weight_map": {"a": shards[0], "b": shards[1]}}
    snapshot = hub_layout(
        tmp_path,
        {
            "config.json": b"{}",
            "model.safetensors.index.json": json.dumps(index).encode(),
            shards[0]: b"first",
            shards[1]: b"second",
        },
    )
    assert (snapshot / shards[0]).is_symlink()
    found = weight_files(snapshot, None)
    assert found.complete and len(found.present) == 3
    assert registry._is_checkpoint(snapshot, "detector", "fp32")


def test_onnx_data_in_the_hub_cache_is_found(tmp_path, onnx_model):
    built = onnx_model(tmp_path / "built" / "model.onnx", "model.onnx.weights")
    snapshot = hub_layout(
        tmp_path / "cache",
        {
            "config.json": b"{}",
            "onnx/model.onnx": built.read_bytes(),
            "onnx/model.onnx.weights": (built.parent / "model.onnx.weights").read_bytes(),
        },
    )
    assert registry._is_checkpoint(snapshot, "detector", "onnx-fp32")
    assert [p.name for p in weight_files(snapshot, "onnx/model.onnx").present] == [
        "model.onnx",
        "model.onnx.weights",
    ]
