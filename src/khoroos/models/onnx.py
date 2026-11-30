"""ONNX Runtime sessions for the ONNX weight formats of the detector and action models."""

from __future__ import annotations

from pathlib import Path

import torch


def onnx_session(path: str | Path, device: torch.device, what: str):
    """An inference session for ``path`` on ``device`` (a CPU or a CUDA GPU).

    ``what`` names the model in error messages, for example ``"action model"``.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            f"ONNX {what} formats need ONNX Runtime: pip install 'khoroos[onnx]' for CPUs "
            "or 'khoroos[onnx-gpu]' for NVIDIA GPUs."
        ) from exc
    if device.type == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(
                "This ONNX Runtime build cannot use CUDA. Install onnxruntime-gpu, or run "
                "the ONNX model on the CPU with --device cpu."
            )
        providers = [
            ("CUDAExecutionProvider", {"device_id": device.index or 0}),
            "CPUExecutionProvider",
        ]
    elif device.type == "cpu":
        providers = ["CPUExecutionProvider"]
    else:
        raise ValueError(
            f"ONNX {what} formats run on a CPU or CUDA GPU, not {device.type}. "
            "Use the fp32 format instead."
        )
    # Node placement and device discovery warnings are expected and harmless.
    ort.set_default_logger_severity(3)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(str(path), options, providers=providers)
    if device.type == "cuda" and session.get_providers()[0] != "CUDAExecutionProvider":
        # ONNX Runtime falls back to the CPU silently when CUDA fails to initialise.
        raise RuntimeError(
            f"ONNX Runtime could not start CUDA for the {what}. Check that "
            "onnxruntime-gpu matches the installed CUDA, or use --device cpu."
        )
    return session
