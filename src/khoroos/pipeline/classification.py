"""Prepare, classify, and export one batch of tracklet crops.

The analyzer owns batch scheduling and progress. This module keeps each crop attached to
its source window and export identity, including when extraction skips a window. Tensors
live only for the duration of one call; returned predictions contain no image data.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from khoroos.config import UNCERTAIN_LABEL
from khoroos.interfaces import VideoClassifier, VideoReader
from khoroos.pipeline.components import ClipExtractor
from khoroos.pipeline.types import ActionPrediction, Tracklet
from khoroos.video.tracklet_export import TrackletExporter

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True, slots=True)
class _PreparedClip:
    index: int
    tracklet: Tracklet
    tensor: torch.Tensor
    raw_path: Path | None


def classify_batch(
    source: VideoReader,
    tracklets: Sequence[Tracklet],
    recognizer: VideoClassifier,
    *,
    start_index: int,
    min_confidence: float,
    extract_clip: ClipExtractor,
    exporter: TrackletExporter,
    check_cancel: Callable[[], None],
) -> list[ActionPrediction]:
    """Classify accepted crops in input order, preserving their original export indices.

    Raw clips are saved before inference so they survive a classifier failure. Empty or
    missing crops are skipped without shifting later filenames or probability rows.
    The recognizer must validate its probabilities (the pipeline uses SelectedClasses).
    """
    check_cancel()
    clips = extract_batch(source, tracklets, recognizer.num_frames, extract_clip)
    indices = range(start_index, start_index + len(tracklets))
    return [
        prediction
        for _, prediction in classify_clips(
            tracklets,
            clips,
            recognizer,
            indices=indices,
            min_confidence=min_confidence,
            exporter=exporter,
            check_cancel=check_cancel,
        )
    ]


def extract_batch(
    source: VideoReader,
    tracklets: Sequence[Tracklet],
    target_frames: int,
    extract_clip: ClipExtractor,
) -> list[torch.Tensor | None]:
    """Each tracklet's clip, or None. The built-in extractor decodes the batch's frames in
    one pass (:func:`~khoroos.tracking.tracklets.extract_clips`); a custom one is called per
    clip."""
    from khoroos.tracking import tracklets as built_in

    if extract_clip is built_in.extract_clip:
        return built_in.extract_clips(source, tracklets, target_frames=target_frames)
    return [extract_clip(source, t, target_frames=target_frames) for t in tracklets]


def classify_clips(
    tracklets: Sequence[Tracklet],
    clips: Sequence[torch.Tensor | None],
    recognizer: VideoClassifier,
    *,
    indices: Sequence[int],
    min_confidence: float,
    exporter: TrackletExporter,
    check_cancel: Callable[[], None],
) -> list[tuple[int, ActionPrediction]]:
    """Classify extracted clips; ``(export index, prediction)`` in input order.

    ``indices`` give each tracklet's place in the run, which names its exported files.
    """
    prepared: list[_PreparedClip] = []
    for index, tracklet, clip in zip(indices, tracklets, clips, strict=True):
        check_cancel()
        if clip is None or clip.shape[0] == 0:
            continue
        raw_path = exporter.save("raw", index, tracklet, clip)
        prepared.append(_PreparedClip(index, tracklet, clip, raw_path))

    if not prepared:
        return []

    check_cancel()
    probabilities = recognizer.classify([item.tensor for item in prepared])
    classes = list(recognizer.classes)
    predictions: list[tuple[int, ActionPrediction]] = []
    for item, row in zip(prepared, probabilities, strict=True):
        check_cancel()
        prediction = _to_prediction(item.tracklet, row, classes, min_confidence)
        exporter.save(
            "classified", item.index, item.tracklet, item.tensor, prediction, item.raw_path
        )
        predictions.append((item.index, prediction))
    return predictions


def _to_prediction(
    tracklet: Tracklet,
    probabilities: np.ndarray,
    classes: list[str],
    min_confidence: float,
) -> ActionPrediction:
    best = int(np.argmax(probabilities))
    confidence = float(probabilities[best])
    uncertain = confidence < min_confidence

    # The middle frame represents the window in the heat map and exports.
    x1, y1, x2, y2 = (float(v) for v in tracklet.boxes[len(tracklet.boxes) // 2])
    return ActionPrediction(
        track_id=tracklet.track_id,
        start_seconds=tracklet.start_seconds,
        end_seconds=tracklet.end_seconds,
        label=UNCERTAIN_LABEL if uncertain else classes[best],
        confidence=confidence,
        probabilities={c: float(p) for c, p in zip(classes, probabilities, strict=True)},
        box=(x1, y1, x2, y2),
        is_uncertain=uncertain,
    )
