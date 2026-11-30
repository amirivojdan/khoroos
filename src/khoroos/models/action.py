"""Action recognition: classify tracklet clips into the ChickenAct ethogram.

Khoroos offers three action models (``khoroos.config.ACTION_MODELS``): VideoMAE Small,
Base and Large, fully fine-tuned on ChickenAct over 16-frame, 224 px clips. Each checkpoint
records its frame count, labels and preprocessing, and can hold its weights in several
formats: PyTorch FP32 or FP16, or ONNX (FP32, FP16, INT8, 4-bit) run with ONNX Runtime.

Frame sampling here must match training exactly (uniform indices over the clip, last-frame
padding when short) — any mismatch silently degrades accuracy rather than raising.
"""

from __future__ import annotations

import json
import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch

from khoroos.config import ACTION_FORMAT_FILES, Settings, get_settings
from khoroos.interfaces import VideoClassifier
from khoroos.models.metadata import labels_from_mapping
from khoroos.models.onnx import onnx_session
from khoroos.models.registry import action_format, resolve_checkpoint
from khoroos.models.selection import ClassSelection

logger = logging.getLogger(__name__)

#: Fallback when the checkpoint config does not declare it.
DEFAULT_FRAMES_PER_CLIP = 16


def sample_frame_indices(total_frames: int, num_frames: int) -> np.ndarray:
    """Uniformly sample ``num_frames`` indices from ``total_frames``.

    Identical to the training-time sampler: when the clip is shorter than the model's
    window, the final frame is repeated rather than looping.
    """
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if total_frames <= 0:
        raise ValueError("Clip has no frames.")
    if total_frames >= num_frames:
        return np.round(np.linspace(0, total_frames - 1, num_frames)).astype(int)
    indices = np.arange(total_frames)
    pad = np.full(num_frames - total_frames, total_frames - 1)
    return np.concatenate([indices, pad])


def _config_value(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


class ActionRecognizer(VideoClassifier):
    """Classifies clips using checkpoint labels, optionally selecting an ordered subset.

    ``action_format`` overrides ``Settings.action_format``; ``auto`` picks the format for
    the device (see :func:`khoroos.models.registry.action_format`).
    """

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        settings: Settings | None = None,
        device: str | None = None,
        classes: list[str] | None = None,
        action_format: str | None = None,
    ) -> None:
        from transformers import AutoVideoProcessor

        self.settings = (settings or get_settings()).with_overrides(
            device=device, action_format=action_format
        )
        self.device = torch.device(self.settings.resolved_device())
        self.format = _resolve_format(self.settings, checkpoint)
        if self.format == "fp16" and self.device.type == "cpu":
            raise ValueError(
                "FP16 action weights need a GPU. On a CPU use onnx-int8 (with ONNX Runtime) "
                "or fp32."
            )
        self.checkpoint = resolve_checkpoint("action", checkpoint, self.settings, fmt=self.format)
        self.name = self._describe_source(checkpoint)

        self.processor = AutoVideoProcessor.from_pretrained(
            str(self.checkpoint),
            local_files_only=True,
        )
        self.model = self.session = None
        if self.format.startswith("onnx"):
            config = json.loads((Path(self.checkpoint) / "config.json").read_text("utf-8"))
            self.session = self._onnx_session()
            self._input_name = self.session.get_inputs()[0].name
        else:
            from transformers import AutoModelForVideoClassification

            kwargs = {"variant": "fp16"} if self.format == "fp16" else {}
            model = AutoModelForVideoClassification.from_pretrained(
                str(self.checkpoint),
                local_files_only=True,
                **kwargs,
            )
            if self.format == "fp16":
                model = model.half()
            self.model = model.to(self.device).eval()
            config = self.model.config

        id2label = _config_value(config, "id2label")
        self.id2label = {int(k): v for k, v in id2label.items()}
        self.classes = labels_from_mapping(id2label)
        self.selection = ClassSelection(self.classes, classes)
        self.classes = self.selection.classes
        self.num_frames = int(_config_value(config, "frames_per_clip", DEFAULT_FRAMES_PER_CLIP))
        if self.num_frames < 1:
            raise ValueError("Checkpoint frames_per_clip must be positive")

    def _describe_source(self, explicit: str | Path | None) -> str:
        """Model identity recorded with results: repository, revision and format."""
        path = Path(self.checkpoint)
        if explicit is not None or self.settings.action_path is not None:
            return f"{path.name} [{self.format}]"
        return f"{self.settings.resolved_action_repo}@{path.name[:7]} [{self.format}]"

    def _onnx_session(self):
        path = Path(self.checkpoint) / ACTION_FORMAT_FILES[self.format]
        return onnx_session(path, self.device, "action model")

    def _autocast(self):
        if self.settings.use_bf16 and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _logits(self, inputs) -> torch.Tensor:
        if self.session is not None:
            values = inputs[self._input_name].numpy().astype(np.float32, copy=False)
            return torch.from_numpy(self.session.run(None, {self._input_name: values})[0])
        if self.format == "fp16":
            return self.model(**inputs.to(self.device, torch.float16)).logits
        inputs = inputs.to(self.device)
        with self._autocast():
            return self.model(**inputs).logits

    @torch.inference_mode()
    def classify(self, clips: list[torch.Tensor]) -> np.ndarray:
        """Classify a batch of clips.

        Each clip is a ``(T, C, H, W)`` uint8 tensor. Clips are resampled to the model's
        frame count before preprocessing.

        Returns an ``(N, num_classes)`` float32 array of softmax probabilities.
        """
        if not clips:
            return np.zeros((0, len(self.classes)), dtype=np.float32)

        resampled = []
        for clip in clips:
            if clip.ndim != 4:
                raise ValueError(f"Expected clip of shape (T, C, H, W), got {tuple(clip.shape)}")
            idx = sample_frame_indices(clip.shape[0], self.num_frames)
            resampled.append(clip[torch.as_tensor(idx, dtype=torch.long)])

        inputs = self.processor(resampled, return_tensors="pt")
        probs = torch.softmax(self._logits(inputs).float(), dim=-1)
        return self.selection.apply(probs.cpu().numpy(), len(clips))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ActionRecognizer({self.name}, device={self.device}, classes={len(self.classes)})"


def _resolve_format(settings: Settings, checkpoint: str | Path | None) -> str:
    # Module-level so the constructor's ``action_format`` argument cannot shadow the function.
    return action_format(settings, explicit=checkpoint)
