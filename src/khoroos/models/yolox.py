"""Chicken detector: YOLOX fine-tuned on ChickenDet.

A YOLOX checkpoint directory holds ``config.json`` (``"model_type": "yolox"``, the size's
depth and width multipliers, labels and input geometry) and its weights in one or more
formats (``khoroos.config.DETECTOR_FORMAT_FILES``): PyTorch FP32 or FP16 safetensors, run
by the network in :mod:`khoroos.models.yolox_net`, or ONNX FP32, FP16 or INT8, run with
ONNX Runtime.

Preprocessing must match training, where YOLOX read images with OpenCV: the frame is scaled
to fit the input (640x640) with its aspect ratio kept, placed in the top-left corner of a
canvas filled with grey (114), and fed as BGR values in [0, 255]. Scaling is bilinear with
half-pixel centres, as ``cv2.INTER_LINEAR``, rounded back to whole intensity levels. Frames
are scaled on the model's device, which is much faster than on the host and reproduces
the training evaluation's AP (see the model cards).

The PyTorch formats fold batch norm into the convolutions at load time and run in their
own precision; ``Settings.use_bf16`` does not apply, since BF16 would round box
coordinates by several pixels at the far side of the image. FP16 is the fast GPU format.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms

from khoroos.annotations import Detections
from khoroos.config import DETECTOR_FORMAT_FILES, Settings, get_settings
from khoroos.interfaces import Detector
from khoroos.models.detector import as_uint8_frames, pad_boxes, to_pil
from khoroos.models.onnx import onnx_session
from khoroos.models.registry import detector_format, resolve_checkpoint

logger = logging.getLogger(__name__)


def as_frames(images) -> list[torch.Tensor] | torch.Tensor:
    """``(C, H, W)`` uint8 RGB tensors for any input the Detector interface accepts."""
    frames = as_uint8_frames(images)
    if frames is not None:
        return frames
    return [
        torch.from_numpy(np.array(to_pil(image))).permute(2, 0, 1).contiguous() for image in images
    ]


def letterbox(
    frames: list[torch.Tensor] | torch.Tensor,
    size: tuple[int, int],
    pad_value: float,
    device: torch.device,
) -> tuple[torch.Tensor, list[float]]:
    """Scale each frame into the top-left of a ``size`` canvas; returns the batch and scales.

    Frames of one size are scaled together. Output is float32 RGB in [0, 255].
    """
    height, width = size
    batch = torch.full((len(frames), 3, height, width), float(pad_value), device=device)
    ratios = [0.0] * len(frames)
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, frame in enumerate(frames):
        groups[(int(frame.shape[-2]), int(frame.shape[-1]))].append(index)
    for (h, w), indices in groups.items():
        ratio = min(height / h, width / w)
        new_h, new_w = int(h * ratio), int(w * ratio)
        if isinstance(frames, torch.Tensor):
            group = frames[indices].to(device)
        else:
            # Moving frames one by one and stacking on the device is several times faster
            # than stacking full-resolution frames in host memory first.
            group = torch.stack([frames[i].to(device) for i in indices])
        group = group.float()
        if (new_h, new_w) != (h, w):
            group = F.interpolate(group, size=(new_h, new_w), mode="bilinear", align_corners=False)
            group = group.round_().clamp_(0, 255)
        batch[indices, :, :new_h, :new_w] = group
        for i in indices:
            ratios[i] = ratio
    return batch, ratios


class YoloxDetector(Detector):
    """Batched YOLOX detector.

    ``detector_format`` overrides ``Settings.detector_format``; ``auto`` picks the format
    for the device (see :func:`khoroos.models.registry.weight_format`).
    """

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        settings: Settings | None = None,
        device: str | None = None,
        detector_format: str | None = None,
    ) -> None:
        self.settings = (settings or get_settings()).with_overrides(
            device=device, detector_format=detector_format
        )
        self.device = torch.device(self.settings.resolved_device())
        self.format = _resolve_format(self.settings, checkpoint)
        if self.format == "fp16" and self.device.type == "cpu":
            raise ValueError(
                "FP16 detector weights need a GPU. On a CPU use onnx-int8 (with ONNX Runtime) "
                "or fp32."
            )
        self.checkpoint = resolve_checkpoint("detector", checkpoint, self.settings, fmt=self.format)
        config = json.loads((Path(self.checkpoint) / "config.json").read_text("utf-8"))
        if config.get("model_type") != "yolox":
            raise ValueError(f"{self.checkpoint} is not a YOLOX checkpoint")
        self.config = config
        self.input_size = tuple(int(v) for v in config["input_size"])
        self.pad_value = float(config.get("pad_value", 114))
        self.bgr = config.get("channel_order", "bgr") == "bgr"
        self.id2label = {int(k): v for k, v in config["id2label"].items()}
        # YOLOX scores (objectness x class probability) run low, so a generic 0.3 keeps
        # marginal boxes; the checkpoint declares the threshold chosen on validation data.
        self.default_confidence = float(config.get("default_confidence", 0.30))
        self.name = self._describe_source(checkpoint)

        self.model = self.session = None
        if self.format.startswith("onnx"):
            path = Path(self.checkpoint) / DETECTOR_FORMAT_FILES[self.format]
            self.session = onnx_session(path, self.device, "detector")
            self._input_name = self.session.get_inputs()[0].name
        else:
            from safetensors.torch import load_file

            from khoroos.models.yolox_net import YOLOX

            model = YOLOX(len(self.id2label), config["depth"], config["width"])
            weights = load_file(Path(self.checkpoint) / DETECTOR_FORMAT_FILES[self.format])
            model.load_state_dict(weights, strict=True)
            # Folding in FP32 keeps the FP16 model's only rounding the final cast.
            model = model.float().fuse()
            dtype = torch.float16 if self.format == "fp16" else torch.float32
            self.model = model.to(self.device, dtype).eval()
            if self.device.type == "cuda":
                # Measured about 20% faster on CUDA for this convolutional network.
                self.model = self.model.to(memory_format=torch.channels_last)

    def _describe_source(self, explicit: str | Path | None) -> str:
        """Model identity recorded with results: repository, revision and format."""
        path = Path(self.checkpoint)
        if explicit is not None or self.settings.detector_path is not None:
            return f"{path.name} [{self.format}]"
        return f"{self.settings.resolved_detector_repo}@{path.name[:7]} [{self.format}]"

    def _forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Raw predictions ``(B, N, 5 + classes)`` as float32, on the model's device."""
        if self.session is not None:
            values = batch.cpu().numpy()
            return torch.from_numpy(self.session.run(None, {self._input_name: values})[0])
        batch = batch.to(next(self.model.parameters()).dtype)
        if self.device.type == "cuda":
            batch = batch.contiguous(memory_format=torch.channels_last)
        return self.model(batch).float()

    @torch.inference_mode()
    def detect(
        self,
        images,
        confidence_threshold: float = 0.30,
        nms_threshold: float = 0.60,
        box_padding: float = 0.0,
    ) -> list[Detections]:
        """Detect chickens in a batch of frames.

        Accepts ``(C, H, W)`` uint8 RGB tensors, a ``(B, C, H, W)`` batch, ``(H, W, C)``
        numpy arrays or PIL images. Scores are
        objectness times class probability, as in YOLOX's own evaluation. Returns one
        ``Detections`` per image with ``xyxy`` pixel boxes.
        """
        if len(images) == 0:
            return []
        frames = as_frames(images)
        sizes = [(int(f.shape[-2]), int(f.shape[-1])) for f in frames]
        preprocess_device = self.device if self.model is not None else torch.device("cpu")
        batch, ratios = letterbox(frames, self.input_size, self.pad_value, preprocess_device)
        if self.bgr:
            batch = batch.flip(1)
        predictions = self._forward(batch)

        # Score and threshold the whole batch at once where the predictions are, then move
        # only the candidates to the host: per-image work on the GPU would synchronise the
        # device many times per batch, which costs more than the model.
        class_scores, labels = predictions[..., 5:].max(dim=2)
        scores = predictions[..., 4] * class_scores
        image_index, anchor = (scores >= confidence_threshold).nonzero(as_tuple=True)
        candidates = predictions[image_index, anchor, :4].cpu()
        all_scores = scores[image_index, anchor].cpu()
        all_labels = labels[image_index, anchor].cpu()
        counts = torch.bincount(image_index, minlength=len(frames)).tolist()
        scale = torch.tensor(ratios).repeat_interleave(torch.tensor(counts)).unsqueeze(1)
        centre, extent = candidates[:, :2], candidates[:, 2:] / 2
        all_boxes = torch.cat([centre - extent, centre + extent], dim=1) / scale

        out: list[Detections] = []
        for index, (boxes, scores, labels) in enumerate(
            zip(
                all_boxes.split(counts),
                all_scores.split(counts),
                all_labels.split(counts),
                strict=True,
            )
        ):
            valid = torch.isfinite(boxes).all(dim=1) & (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
            dropped = int((~valid).sum())
            boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
            keep = batched_nms(boxes, scores, labels, nms_threshold)
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

            height, width = sizes[index]
            boxes = pad_boxes(boxes, box_padding, height, width)
            inside = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
            dropped += int((~inside).sum())
            out.append(
                Detections(
                    boxes[inside].numpy().astype(np.float32),
                    scores[inside].numpy().astype(np.float32),
                    labels[inside].numpy(),
                    dropped_count=dropped,
                )
            )
        return out

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"YoloxDetector({self.name}, device={self.device})"


def _resolve_format(settings: Settings, checkpoint: str | Path | None) -> str:
    # Module-level so the constructor's ``detector_format`` argument cannot shadow it.
    return detector_format(settings, explicit=checkpoint)
