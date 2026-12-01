"""Which files a checkpoint's weights are read from.

One answer serves three questions: whether a checkpoint is complete enough to load, which
files a download still needs, and which files identify a run's weights in its provenance.

A weight format names one file (``model.safetensors``, ``onnx/model.onnx``; see
``ACTION_FORMAT_FILES``). That file may not hold all the weights:

* a safetensors or PyTorch checkpoint split into shards has an index
  (``model.safetensors.index.json``) whose ``weight_map`` names every shard;
* an ONNX model may keep its tensors in external-data files, named inside the model, which
  may be called anything.

Only files inside the checkpoint folder count: a shard or external-data path that leaves
it is treated as missing, never followed.
"""

from __future__ import annotations

import json
import mmap
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

#: The FP32 weight files tried in turn when no other format is chosen.
FP32_CANDIDATES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)


@dataclass(frozen=True)
class WeightFiles:
    """The files a format's weights are read from, found and not found."""

    #: Present files, the format's own file (or index) first.
    present: tuple[Path, ...]
    #: Needed but absent, relative to the checkpoint folder, as a download names them.
    missing: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return bool(self.present) and not self.missing


def weight_files(folder: str | Path, relative: str | None) -> WeightFiles:
    """The files the weights at ``relative`` (None for FP32) in ``folder`` are read from."""
    folder = Path(folder)
    candidates = FP32_CANDIDATES if relative is None else (relative, f"{relative}.index.json")
    for name in candidates:
        path = folder / name
        if path.is_file():
            if name.endswith(".index.json"):
                return _sharded(folder, path)
            if path.suffix == ".onnx":
                return _with_external_data(folder, path)
            return WeightFiles((path,), ())
    return WeightFiles((), (candidates[0],))


def _inside(folder: Path, path: Path) -> bool:
    """Whether ``path``, as named, lies in ``folder``.

    Judged on the name alone (``..`` and absolute paths leave the folder), not on where a
    link points: a Hugging Face snapshot links each file to the cache's ``blobs`` folder
    beside it, and a checkpoint folder's own links are its owner's choice.
    """
    return Path(os.path.normpath(path)).is_relative_to(os.path.normpath(folder))


def _relative(folder: Path, path: Path) -> str:
    return Path(os.path.normpath(path)).relative_to(os.path.normpath(folder)).as_posix()


def _sharded(folder: Path, index: Path) -> WeightFiles:
    try:
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        names = sorted(set(weight_map.values()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        # An unreadable index names no shard; the checkpoint cannot be loaded from it.
        return WeightFiles((index,), (_relative(folder, index),))
    present, missing = [index], []
    for name in names:
        # Shard names are relative to the index's folder and may contain subfolders.
        shard = index.parent / str(name)
        if _inside(folder, shard) and shard.is_file():
            present.append(shard)
        else:
            missing.append(_relative(folder, shard) if _inside(folder, shard) else str(name))
    return WeightFiles(tuple(present), tuple(missing))


def _with_external_data(folder: Path, model: Path) -> WeightFiles:
    try:
        locations = onnx_external_data(model)
    except (OSError, ValueError, IndexError):
        # Not a model this reader understands; ONNX Runtime will say what is wrong with it.
        return WeightFiles((model,), ())
    present, missing = [model], []
    for location in locations:
        # The ONNX format resolves locations against the model file's folder.
        path = model.parent / location
        if _inside(folder, path) and path.is_file():
            present.append(path)
        else:
            missing.append(_relative(folder, path) if _inside(folder, path) else location)
    return WeightFiles(tuple(present), tuple(missing))


# -- ONNX external data ------------------------------------------------------------------
#
# Read from the protobuf directly so that neither the onnx package nor loading the model is
# needed. Field numbers are from onnx.proto (IR version 3 onwards).

_MODEL_GRAPH = 7
_MODEL_FUNCTIONS = 25
_FUNCTION_NODES = 7
_GRAPH_NODES, _GRAPH_INITIALIZERS, _GRAPH_SPARSE_INITIALIZERS = 1, 5, 15
_NODE_ATTRIBUTES = 5
_ATTRIBUTE_TENSOR, _ATTRIBUTE_GRAPH = 5, 6
_ATTRIBUTE_TENSORS, _ATTRIBUTE_GRAPHS = 10, 11
_ATTRIBUTE_SPARSE_TENSOR, _ATTRIBUTE_SPARSE_TENSORS = 22, 23
_SPARSE_VALUES, _SPARSE_INDICES = 1, 2
_TENSOR_EXTERNAL_DATA = 13
_ENTRY_KEY, _ENTRY_VALUE = 1, 2


def onnx_external_data(model: str | Path) -> list[str]:
    """The external-data file locations an ONNX model's tensors refer to, in order."""
    path = Path(model)
    if path.stat().st_size == 0:
        return []
    with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        found: dict[str, None] = {}
        for field, start, end in _fields(buf, 0, len(buf)):
            if field == _MODEL_GRAPH:
                _graph(buf, start, end, found)
            elif field == _MODEL_FUNCTIONS:
                for inner, s, e in _fields(buf, start, end):
                    if inner == _FUNCTION_NODES:
                        _node(buf, s, e, found)
        return list(found)


def _varint(buf, i: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = buf[i]
        i += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, i
        shift += 7
        if shift > 63:
            raise ValueError("Malformed varint")


def _fields(buf, start: int, end: int) -> Iterator[tuple[int, int, int]]:
    """The length-delimited fields in ``buf[start:end]`` as ``(number, start, end)``."""
    i = start
    while i < end:
        key, i = _varint(buf, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            _, i = _varint(buf, i)
        elif wire == 1:
            i += 8
        elif wire == 2:
            length, i = _varint(buf, i)
            if i + length > end:
                raise ValueError("Field runs past its message")
            yield number, i, i + length
            i += length
        elif wire == 5:
            i += 4
        else:
            raise ValueError(f"Unsupported wire type {wire}")


def _graph(buf, start: int, end: int, found: dict[str, None]) -> None:
    for field, s, e in _fields(buf, start, end):
        if field == _GRAPH_INITIALIZERS:
            _tensor(buf, s, e, found)
        elif field == _GRAPH_SPARSE_INITIALIZERS:
            _sparse(buf, s, e, found)
        elif field == _GRAPH_NODES:
            _node(buf, s, e, found)


def _node(buf, start: int, end: int, found: dict[str, None]) -> None:
    for field, s, e in _fields(buf, start, end):
        if field != _NODE_ATTRIBUTES:
            continue
        for inner, a, b in _fields(buf, s, e):
            if inner in (_ATTRIBUTE_TENSOR, _ATTRIBUTE_TENSORS):
                _tensor(buf, a, b, found)
            elif inner in (_ATTRIBUTE_GRAPH, _ATTRIBUTE_GRAPHS):
                _graph(buf, a, b, found)
            elif inner in (_ATTRIBUTE_SPARSE_TENSOR, _ATTRIBUTE_SPARSE_TENSORS):
                _sparse(buf, a, b, found)


def _sparse(buf, start: int, end: int, found: dict[str, None]) -> None:
    for field, s, e in _fields(buf, start, end):
        if field in (_SPARSE_VALUES, _SPARSE_INDICES):
            _tensor(buf, s, e, found)


def _tensor(buf, start: int, end: int, found: dict[str, None]) -> None:
    for field, s, e in _fields(buf, start, end):
        if field != _TENSOR_EXTERNAL_DATA:
            continue
        entry = {number: bytes(buf[a:b]) for number, a, b in _fields(buf, s, e)}
        if entry.get(_ENTRY_KEY) == b"location" and _ENTRY_VALUE in entry:
            found.setdefault(entry[_ENTRY_VALUE].decode("utf-8"), None)
