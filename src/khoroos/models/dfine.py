"""Chicken detector: D-FINE fine-tuned on ChickenDet.

A D-FINE checkpoint directory holds ``config.json`` (a Hugging Face Transformers
``DFineConfig``, ``"model_type": "d_fine"``, plus Khoroos's input size and default
confidence) and its weights in one or more formats (``khoroos.config.DETECTOR_FORMAT_FILES``):
PyTorch FP32 or FP16 safetensors, run by Transformers' ``DFineForObjectDetection``, or ONNX
FP32, FP16 or INT8, run with ONNX Runtime.

Preprocessing matches D-FINE's training and evaluation: the frame is resized to the input
size (640x640) without keeping its proportions, bilinearly with antialiasing, and fed as RGB
values in [0, 1]. The model returns a score logit and a normalised centre-size box for each
of its 300 queries; D-FINE needs no non-maximum suppression, but Khoroos applies its usual
NMS so every detector is post-processed alike.

The FP16 format runs the network in half precision on a GPU. ``Settings.use_bf16`` does not
apply, since BF16 would round box coordinates by several pixels at the far side of a frame.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms

from khoroos.annotations import Detections
from khoroos.config import DETECTOR_FORMAT_FILES, Settings, get_settings
from khoroos.interfaces import Detector
from khoroos.models.detector import pad_boxes
from khoroos.models.onnx import onnx_session
from khoroos.models.registry import detector_format, resolve_checkpoint
from khoroos.models.yolox import as_frames

logger = logging.getLogger(__name__)

MODEL_TYPE = "d_fine"


def resize(
    frames: list[torch.Tensor] | torch.Tensor, size: tuple[int, int], device: torch.device
) -> torch.Tensor:
    """Resize each frame to ``size`` (ignoring its proportions); float RGB in [0, 1].

    Frames of one size are resized together.
    """
    height, width = size
    batch = torch.empty((len(frames), 3, height, width), device=device)
    groups: dict[tuple[int, int], list[int]] = {}
    for index, frame in enumerate(frames):
        groups.setdefault((int(frame.shape[-2]), int(frame.shape[-1])), []).append(index)
    for (h, w), indices in groups.items():
        if isinstance(frames, torch.Tensor):
            group = frames[indices].to(device)
        else:
            group = torch.stack([frames[i].to(device) for i in indices])
        group = group.float()
        if (h, w) != (height, width):
            group = F.interpolate(
                group, size=(height, width), mode="bilinear", align_corners=False, antialias=True
            )
        batch[indices] = group.clamp_(0, 255).div_(255)
    return batch


class DFineDetector(Detector):
    """Batched D-FINE detector.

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
        self.format = detector_format_for(self.settings, checkpoint)
        if self.format == "fp16" and self.device.type == "cpu":
            raise ValueError(
                "FP16 detector weights need a GPU. On a CPU use onnx-int8 (with ONNX Runtime) "
                "or fp32."
            )
        self.checkpoint = resolve_checkpoint("detector", checkpoint, self.settings, fmt=self.format)
        config = json.loads((Path(self.checkpoint) / "config.json").read_text("utf-8"))
        if config.get("model_type") != MODEL_TYPE:
            raise ValueError(f"{self.checkpoint} is not a D-FINE checkpoint")
        self.config = config
        self.input_size = tuple(int(v) for v in config.get("input_size", (640, 640)))
        self.id2label = {int(k): v for k, v in config["id2label"].items()}
        self.default_confidence = float(config.get("default_confidence", 0.50))
        self.name = self._describe_source(checkpoint)

        self.model = self.session = None
        if self.format.startswith("onnx"):
            path = Path(self.checkpoint) / DETECTOR_FORMAT_FILES[self.format]
            self.session = onnx_session(path, self.device, "detector")
            self._input_name = self.session.get_inputs()[0].name
        else:
            self.model = _load_network(Path(self.checkpoint), self.format, self.device)

    def _describe_source(self, explicit: str | Path | None) -> str:
        """Model identity recorded with results: repository, revision and format."""
        path = Path(self.checkpoint)
        if explicit is not None or self.settings.detector_path is not None:
            return f"{path.name} [{self.format}]"
        return f"{self.settings.resolved_detector_repo}@{path.name[:7]} [{self.format}]"

    def _forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Score logits ``(B, Q, classes)`` and normalised cxcywh boxes ``(B, Q, 4)``."""
        if self.session is not None:
            logits, boxes = self.session.run(None, {self._input_name: batch.cpu().numpy()})
            return torch.from_numpy(logits), torch.from_numpy(boxes)
        dtype = next(self.model.parameters()).dtype
        out = self.model(pixel_values=batch.to(dtype))
        return out.logits.float(), out.pred_boxes.float()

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
        numpy arrays or PIL images. Scores are the sigmoid of D-FINE's class logits. Returns
        one ``Detections`` per image with ``xyxy`` pixel boxes.
        """
        if len(images) == 0:
            return []
        frames = as_frames(images)
        sizes = [(int(f.shape[-2]), int(f.shape[-1])) for f in frames]
        preprocess_device = self.device if self.model is not None else torch.device("cpu")
        batch = resize(frames, self.input_size, preprocess_device)
        logits, boxes = self._forward(batch)

        # Threshold the whole batch where the predictions are, then move only the
        # candidates to the host (per-image GPU work would synchronise many times).
        scores, labels = logits.sigmoid().max(dim=2)
        image_index, query = (scores >= confidence_threshold).nonzero(as_tuple=True)
        candidates = boxes[image_index, query].cpu()
        all_scores = scores[image_index, query].cpu()
        all_labels = labels[image_index, query].cpu()
        image_index = image_index.cpu()
        frame_size = torch.tensor([[w, h, w, h] for h, w in sizes], dtype=torch.float32)
        centre, extent = candidates[:, :2], candidates[:, 2:] / 2
        all_boxes = torch.cat([centre - extent, centre + extent], dim=1) * frame_size[image_index]
        counts = torch.bincount(image_index, minlength=len(frames)).tolist()

        out: list[Detections] = []
        for index, (boxes_i, scores_i, labels_i) in enumerate(
            zip(
                all_boxes.split(counts),
                all_scores.split(counts),
                all_labels.split(counts),
                strict=True,
            )
        ):
            height, width = sizes[index]
            boxes_i = boxes_i.clone()
            boxes_i[:, 0::2] = boxes_i[:, 0::2].clamp(0, width)
            boxes_i[:, 1::2] = boxes_i[:, 1::2].clamp(0, height)
            valid = torch.isfinite(boxes_i).all(dim=1) & (boxes_i[:, 2:] > boxes_i[:, :2]).all(1)
            dropped = int((~valid).sum())
            boxes_i, scores_i, labels_i = boxes_i[valid], scores_i[valid], labels_i[valid]
            keep = batched_nms(boxes_i, scores_i, labels_i, nms_threshold)
            boxes_i, scores_i, labels_i = boxes_i[keep], scores_i[keep], labels_i[keep]

            boxes_i = pad_boxes(boxes_i, box_padding, height, width)
            inside = (boxes_i[:, 2:] > boxes_i[:, :2]).all(dim=1)
            dropped += int((~inside).sum())
            out.append(
                Detections(
                    boxes_i[inside].numpy().astype(np.float32),
                    scores_i[inside].numpy().astype(np.float32),
                    labels_i[inside].numpy(),
                    dropped_count=dropped,
                )
            )
        return out

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"DFineDetector({self.name}, device={self.device})"


def detector_format_for(settings: Settings, checkpoint: str | Path | None) -> str:
    # Module-level so the constructor's ``detector_format`` argument cannot shadow it.
    return detector_format(settings, explicit=checkpoint)


def _load_network(path: Path, fmt: str, device: torch.device) -> torch.nn.Module:
    """``DFineForObjectDetection`` from ``path``'s FP32 or FP16 safetensors."""
    from transformers import DFineForObjectDetection
    from transformers.utils import logging as hf_logging

    dtype = torch.float16 if fmt == "fp16" else torch.float32
    verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        model = DFineForObjectDetection.from_pretrained(
            path, variant="fp16" if fmt == "fp16" else None, dtype=dtype
        )
    finally:
        hf_logging.set_verbosity(verbosity)
    return model.to(device).eval()
