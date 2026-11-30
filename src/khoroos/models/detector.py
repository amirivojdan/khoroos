"""Chicken detectors: loading and the frame helpers they share.

:func:`load_detector` loads the configured detector (``Settings.detector_model``): one of
the YOLOX (:mod:`khoroos.models.yolox`) or D-FINE (:mod:`khoroos.models.dfine`) models
fine-tuned on ChickenDet, or a local or custom checkpoint of either kind. Frames arrive
from :class:`~khoroos.video.reader.VideoSource` as ``(C, H, W)`` uint8 RGB tensors; the
detector also accepts numpy arrays and PIL images, converted by :func:`to_pil`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from khoroos.config import DETECTOR_MODELS, Settings, get_settings
from khoroos.interfaces import Detector

logger = logging.getLogger(__name__)


def to_pil(image: Image.Image | np.ndarray | torch.Tensor) -> Image.Image:
    """Coerce a frame to a PIL RGB image.

    Handles the three shapes that reach the detector: PIL images, ``(H, W, C)`` numpy
    arrays, and the ``(C, H, W)`` uint8 tensors the video reader yields.
    """
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, torch.Tensor):
        array = image.detach().cpu()
        if array.ndim == 3 and array.shape[0] in (1, 3):  # CHW -> HWC
            array = array.permute(1, 2, 0)
        array = array.numpy()
    else:
        array = np.asarray(image)
        if array.ndim == 3 and array.shape[0] in (1, 3) and array.shape[2] not in (1, 3):
            array = np.transpose(array, (1, 2, 0))

    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    return Image.fromarray(array).convert("RGB")


def as_uint8_frames(images) -> torch.Tensor | list[torch.Tensor] | None:
    """Return ``images`` as host uint8 RGB tensors if they already are such, else None.

    The conditions are exactly the cases where using the frames directly gives what
    :func:`to_pil` would have produced: ``(C, H, W)`` uint8 RGB tensors. Anything else —
    float tensors needing the clip-and-cast, single-channel frames needing the grayscale
    expansion, numpy arrays, PIL images — goes through :func:`to_pil`, because for those
    the conversion does real work. A batched ``(B, C, H, W)`` tensor is returned as-is.
    """
    if isinstance(images, torch.Tensor):
        if images.ndim != 4 or images.dtype != torch.uint8 or images.shape[1] != 3:
            return None
        return images if images.device.type == "cpu" else images.cpu()

    frames: list[torch.Tensor] = []
    for image in images:
        if (
            not isinstance(image, torch.Tensor)
            or image.ndim != 3
            or image.dtype != torch.uint8
            or image.shape[0] != 3
        ):
            return None
        # Matching to_pil, which moves to host before conversion.
        frames.append(image if image.device.type == "cpu" else image.cpu())
    return frames


def pad_boxes(boxes: torch.Tensor, padding: float, height: int, width: int) -> torch.Tensor:
    """Grow each box by ``padding`` of its own size, clamped to the frame."""
    if boxes.numel() == 0:
        return boxes
    padding = max(0.0, padding)
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    padded = boxes.clone()
    padded[:, 0] = torch.clamp(boxes[:, 0] - widths * padding, min=0, max=float(width))
    padded[:, 1] = torch.clamp(boxes[:, 1] - heights * padding, min=0, max=float(height))
    padded[:, 2] = torch.clamp(boxes[:, 2] + widths * padding, min=0, max=float(width))
    padded[:, 3] = torch.clamp(boxes[:, 3] + heights * padding, min=0, max=float(height))
    return padded


#: ``config.json`` ``model_type`` of each detector family.
MODEL_TYPES = {"yolox": "yolox", "d_fine": "dfine"}


def detector_family(checkpoint: str | Path | None = None, settings: Settings | None = None) -> str:
    """``"yolox"`` or ``"dfine"``: the network the configured detector uses.

    A published model's family is known without network access. A local directory, or a
    custom repository, declares it in ``config.json`` (``model_type``); for a custom
    repository only that file is fetched.
    """
    settings = settings or get_settings()
    local = checkpoint if checkpoint is not None else settings.detector_path
    if local is not None:
        config = Path(local).expanduser() / "config.json"
    elif settings.detector_repo is None:
        return DETECTOR_MODELS[settings.detector_model]["family"]
    else:
        from huggingface_hub import hf_hub_download

        config = Path(
            hf_hub_download(settings.detector_repo, "config.json", cache_dir=settings.weights_dir)
        )
    if not config.is_file():
        # The detector itself reports the missing checkpoint.
        return "yolox"
    model_type = json.loads(config.read_text("utf-8")).get("model_type")
    if model_type not in MODEL_TYPES:
        raise ValueError(
            f"{config} has model_type {model_type!r}; Khoroos detectors are "
            f"{' or '.join(map(repr, MODEL_TYPES))}."
        )
    return MODEL_TYPES[model_type]


def load_detector(
    checkpoint: str | Path | None = None,
    settings: Settings | None = None,
    device: str | None = None,
    detector_format: str | None = None,
) -> Detector:
    """Load the configured detector, YOLOX or D-FINE.

    ``detector_format`` overrides ``Settings.detector_format``.
    """
    settings = (settings or get_settings()).with_overrides(
        device=device, detector_format=detector_format
    )
    if detector_family(checkpoint, settings) == "dfine":
        from khoroos.models.dfine import DFineDetector

        return DFineDetector(checkpoint, settings)
    from khoroos.models.yolox import YoloxDetector

    return YoloxDetector(checkpoint, settings)
