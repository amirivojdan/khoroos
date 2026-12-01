"""Runtime configuration for Khoroos.

Every tunable lives here so the CLI, the web UI and library callers all agree on defaults.
Settings can be overridden by environment variables prefixed with ``KHOROOS_``.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# ---------------------------------------------------------------------------
# Ethogram
# ---------------------------------------------------------------------------

#: The 15 behaviours the action model was trained on (ChickenAct ethogram).
ACTION_CLASSES: tuple[str, ...] = (
    "body_shaking",
    "drinking",
    "dust_bathing",
    "feeding",
    "head_scratching",
    "litter_pecking",
    "litter_scratching",
    "pooping",
    "preening",
    "resting",
    "running",
    "standing",
    "stretching",
    "walking",
    "wing_flapping",
)

#: File extensions taken for videos when browsing a folder or analysing one.
VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg"})

#: Label used when the classifier is not confident enough to commit to a class.
UNCERTAIN_LABEL = "uncertain"

#: Lowest score a detection preview keeps, so any confidence above it can be shown.
PREVIEW_SCORE_FLOOR = 0.10
#: Longest stretch a tracking preview covers. Its frames are held in memory.
MAX_PREVIEW_SECONDS = 10.0

# ---------------------------------------------------------------------------
# Action models
# ---------------------------------------------------------------------------

#: Weight formats an action checkpoint can provide, mapped to the file that holds them.
#: ``auto`` picks one for the device; see :func:`khoroos.models.registry.action_format`.
ACTION_FORMAT_FILES: dict[str, str] = {
    "fp32": "model.safetensors",
    "fp16": "model.fp16.safetensors",
    "onnx-fp32": "onnx/model.onnx",
    "onnx-fp16": "onnx/model_fp16.onnx",
    "onnx-int8": "onnx/model_int8.onnx",
    "onnx-q4": "onnx/model_q4.onnx",
}
ActionFormat = Literal["auto", "fp32", "fp16", "onnx-fp32", "onnx-fp16", "onnx-int8", "onnx-q4"]

_ALL_FORMATS = tuple(ACTION_FORMAT_FILES)

#: Published action models. Macro-F1 is on the ChickenAct all-farm test set (1,529 clips);
#: unseen-farm macro-F1 is the mean over five leave-one-farm-out models.
ACTION_MODELS: dict[str, dict[str, Any]] = {
    "videomae-small": {
        "repo": "amirivojdan/khoroos_action_videomae_small",
        "formats": _ALL_FORMATS,
        "description": "VideoMAE Small, fully fine-tuned; 16 frames, 224 px",
        "macro_f1": 0.865,
        "unseen_farm_macro_f1": 0.616,
    },
    "videomae-base": {
        "repo": "amirivojdan/khoroos_action_videomae_base",
        "formats": _ALL_FORMATS,
        "description": "VideoMAE Base, fully fine-tuned; 16 frames, 224 px",
        "macro_f1": 0.911,
        "unseen_farm_macro_f1": 0.731,
    },
    "videomae-large": {
        "repo": "amirivojdan/khoroos_action_videomae_large",
        "formats": _ALL_FORMATS,
        "description": "VideoMAE Large, fully fine-tuned; 16 frames, 224 px",
        "macro_f1": 0.921,
        "unseen_farm_macro_f1": 0.756,
    },
}
DEFAULT_ACTION_MODEL = "videomae-base"

# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------

#: Weight formats a detector checkpoint can provide. The 4-bit action format does not apply:
#: it quantises the matrix multiplications of transformer layers only, and the detectors are
#: mostly convolutional.
DETECTOR_FORMAT_FILES: dict[str, str] = {
    fmt: path for fmt, path in ACTION_FORMAT_FILES.items() if fmt != "onnx-q4"
}
DetectorFormat = Literal["auto", "fp32", "fp16", "onnx-fp32", "onnx-fp16", "onnx-int8"]

_DETECTOR_FORMATS = tuple(DETECTOR_FORMAT_FILES)

#: Published chicken detectors. ``family`` names the network (``yolox`` or ``dfine``). AP is
#: COCO box AP (IoU 0.50:0.95) on the ChickenDet test set, a commercial house that none of
#: the models saw in training; ``default_confidence`` was chosen on the validation pens.
#: ``cpu_format`` is what ``auto`` picks on a CPU with ONNX Runtime (default ``onnx-int8``).
DETECTOR_MODELS: dict[str, dict[str, Any]] = {
    "yolox-s": {
        "family": "yolox",
        "repo": "amirivojdan/khoroos_detector_yolox_s",
        "formats": _DETECTOR_FORMATS,
        "description": "YOLOX-S, 8.9 M parameters; 640x640 input",
        "default_confidence": 0.70,
        "ap": 0.791,
        "ap50": 0.970,
    },
    "yolox-m": {
        "family": "yolox",
        "repo": "amirivojdan/khoroos_detector_yolox_m",
        "formats": _DETECTOR_FORMATS,
        "description": "YOLOX-M, 25.3 M parameters; 640x640 input",
        "default_confidence": 0.70,
        "ap": 0.802,
        "ap50": 0.967,
    },
    "yolox-l": {
        "family": "yolox",
        "repo": "amirivojdan/khoroos_detector_yolox_l",
        "formats": _DETECTOR_FORMATS,
        "description": "YOLOX-L, 54.1 M parameters; 640x640 input",
        "default_confidence": 0.70,
        "ap": 0.835,
        "ap50": 0.971,
    },
    **{
        f"dfine-{size}": {
            "family": "dfine",
            "repo": f"amirivojdan/khoroos_detector_dfine_{size}",
            "formats": _DETECTOR_FORMATS,
            "description": f"D-FINE-{size.upper()}, {params} M parameters; 640x640 input",
            "default_confidence": confidence,
            "ap": ap,
            "ap50": ap50,
            "cpu_format": cpu_format,
        }
        # On a CPU, INT8 pays off from D-FINE-M up; for N and S the FP32 ONNX model is as
        # fast (N: faster) and more accurate. Measured on the GB10's 20-core Arm CPU.
        for size, params, confidence, ap, ap50, cpu_format in (
            ("n", 3.7, 0.65, 0.778, 0.955, "onnx-fp32"),
            ("s", 10.2, 0.55, 0.826, 0.957, "onnx-fp32"),
            ("m", 19.2, 0.55, 0.836, 0.967, "onnx-int8"),
            ("l", 30.7, 0.65, 0.860, 0.972, "onnx-int8"),
            ("x", 61.5, 0.55, 0.860, 0.972, "onnx-int8"),
        )
    },
}
DEFAULT_DETECTOR_MODEL = "dfine-l"

#: Descriptive groupings of related behavior labels.
BEHAVIOUR_GROUPS: dict[str, tuple[str, ...]] = {
    "maintenance": ("preening", "dust_bathing", "wing_flapping", "stretching", "body_shaking"),
    "locomotion": ("walking", "running"),
    "inactive": ("resting", "standing"),
    "ingestive": ("feeding", "drinking"),
    "foraging": ("litter_pecking", "litter_scratching"),
    "other": ("head_scratching", "pooping"),
}


# ---------------------------------------------------------------------------
# Trackers
# ---------------------------------------------------------------------------

#: Multi-object trackers. ``sort`` is Khoroos's own SORT tracker; the others come from
#: Roboflow's ``trackers`` package (Apache-2.0). ``low_confidence`` marks trackers that use
#: detections below the analysis confidence threshold to keep existing tracks alive.
TRACKERS: dict[str, dict[str, Any]] = {
    "sort": {
        "description": "Khoroos's SORT tracker: Kalman filter and IoU matching",
        "library_class": None,
        "low_confidence": False,
    },
    "bytetrack": {
        "description": "ByteTrack: also matches low-confidence boxes to existing tracks",
        "library_class": "ByteTrackTracker",
        "low_confidence": True,
    },
    "ocsort": {
        "description": "OC-SORT: corrects the motion model when a lost track is found again",
        "library_class": "OCSORTTracker",
        "low_confidence": False,
    },
    "botsort": {
        "description": "BoT-SORT: ByteTrack-style matching with an improved motion model",
        "library_class": "BoTSORTTracker",
        "low_confidence": True,
    },
    "cbiou": {
        "description": "C-BIoU: matches with enlarged boxes, for fast or irregular motion",
        "library_class": "CBIoUTracker",
        "low_confidence": True,
    },
    "mcbyte": {
        "description": "McByte: ByteTrack-style matching that locks in unambiguous matches",
        "library_class": "McByteTracker",
        "low_confidence": True,
    },
}
DEFAULT_TRACKER = "sort"
TrackerName = Literal["sort", "bytetrack", "ocsort", "botsort", "cbiou", "mcbyte"]


def validate_groups(value):
    """Validate descriptive group membership; no reserved labels or duplicate memberships."""
    if not isinstance(value, dict):
        raise ValueError("behaviour_groups must be a mapping of names to label lists")
    seen = set()
    for name, members in value.items():
        if not isinstance(name, str) or not name.strip() or name in (UNCERTAIN_LABEL, "ungrouped"):
            raise ValueError("Group names must be nonempty and not reserved")
        if not isinstance(members, (list, tuple)) or not members:
            raise ValueError("Each behavior group must have a nonempty label list")
        for member in members:
            if not isinstance(member, str) or not member.strip() or member == UNCERTAIN_LABEL:
                raise ValueError("Group labels must be nonempty and exclude 'uncertain'")
            if member in seen:
                raise ValueError(f"Label {member!r} belongs to more than one group or is repeated")
            seen.add(member)
    return {name: list(members) for name, members in value.items()}


# ---------------------------------------------------------------------------
# Analysis parameters
# ---------------------------------------------------------------------------


def parse_roi(value: Any) -> tuple[tuple[float, float], ...] | None:
    """A region of interest as polygon points, from any of the ways it can be written.

    Accepts a polygon, ``"x,y;x,y;x,y"`` or a sequence of ``(x, y)`` pairs, or a rectangle,
    ``"x1,y1,x2,y2"`` or four numbers, which becomes its four corners. Values are fractions
    of the frame. Empty means no region. Pure string and float work, so config stays free
    of numpy.
    """
    if value is None or value == "":
        return None
    if isinstance(value, str):
        text = value.strip()
        if ";" in text:
            value = [point.split(",") for point in text.split(";") if point.strip()]
        else:
            value = text.split(",")
    if not isinstance(value, (list, tuple)):
        raise ValueError("roi must be x1,y1,x2,y2 or a polygon x,y;x,y;x,y")
    try:
        if len(value) == 4 and not any(isinstance(v, (list, tuple)) for v in value):
            x1, y1, x2, y2 = (float(str(v).strip()) for v in value)
            if x1 >= x2 or y1 >= y2:
                raise ValueError("roi must have x1 < x2 and y1 < y2")
            points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        else:
            points = []
            for point in value:
                if not isinstance(point, (list, tuple)) or len(point) != 2:
                    raise ValueError("roi polygon points must each be x,y")
                points.append((float(str(point[0]).strip()), float(str(point[1]).strip())))
    except (TypeError, ValueError) as exc:
        if str(exc).startswith("roi"):
            raise
        raise ValueError("roi values must be numbers") from None
    if len(points) < 3:
        raise ValueError("roi needs at least three points, or a rectangle x1,y1,x2,y2")
    if not all(0.0 <= v <= 1.0 for point in points for v in point):
        raise ValueError("roi values are fractions of the frame and must be within 0 and 1")
    if polygon_area(points) < 1e-4:
        raise ValueError("roi must enclose an area")
    return tuple(points)


def polygon_area(points) -> float:
    """Area of a polygon given as ``(x, y)`` points (shoelace formula)."""
    total = 0.0
    for (x1, y1), (x2, y2) in zip(points, [*points[1:], points[0]], strict=True):
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


def format_roi(points) -> str:
    """A region as ``x,y;x,y;...``, the form ``--roi`` and the web form take."""
    return ";".join(f"{x:g},{y:g}" for x, y in points)


class AnalysisParams(BaseModel):
    """Parameters controlling a single video analysis run."""

    # Both surfaces let users name a parameter (``--set`` on the CLI, an overrides map in
    # the web API), so an unknown name has to be an error. Silently ignoring a typo would
    # hand back results that quietly used the defaults.
    model_config = ConfigDict(extra="forbid")

    # -- detection ---------------------------------------------------------
    #: Detector score threshold. Unset uses the detector's own default (``default_confidence``
    #: in ``DETECTOR_MODELS``), chosen on validation data: 0.70 for the YOLOX detectors,
    #: 0.55-0.65 for the D-FINE ones.
    #: Results record the value actually used.
    detection_confidence: float | None = Field(None, ge=0.0, le=1.0)
    nms_threshold: float = Field(0.60, ge=0.0, le=1.0)
    box_padding: float = Field(0.10, ge=0.0, le=1.0)
    detection_batch_size: int = Field(16, ge=1)
    #: Run the detector on every Nth frame. Intermediate frames are carried by the
    #: Kalman filter, so this trades tracking precision for throughput.
    detection_stride: int = Field(2, ge=1)
    invalid_boxes: Literal["error", "drop"] = "error"
    #: Analyse only this area: a polygon of three or more ``(x, y)`` points, as fractions of
    #: width and height. A rectangle may be given as ``(x1, y1, x2, y2)`` and is kept as its
    #: four corners. Fractions rather than pixels so one setting survives a change of
    #: recording resolution. None analyses the whole frame.
    roi: tuple[tuple[float, float], ...] | None = None
    #: None uses Settings.behaviour_groups; an empty mapping disables grouping.
    behaviour_groups: dict[str, list[str]] | None = None

    @field_validator("behaviour_groups", mode="before")
    @classmethod
    def parse_groups(cls, value):
        if isinstance(value, str):
            value = json.loads(value)
        return validate_groups(value) if value is not None else None

    @field_validator("roi", mode="before")
    @classmethod
    def parse_roi(cls, value):
        return parse_roi(value)

    # -- tracking ----------------------------------------------------------
    #: Tracker (``khoroos.config.TRACKERS``): ``sort`` or one from the ``trackers`` package.
    tracker: TrackerName = DEFAULT_TRACKER
    #: Minimum IoU to match a detection to a track. Used by ``sort``; the other trackers
    #: keep their own published thresholds unless ``tracker_options`` sets them.
    track_iou_threshold: float = Field(0.30, ge=0.0, le=1.0)
    #: How long a track survives without detections before it is closed. In seconds, so the
    #: tracker behaves the same at any frame rate; 0.6 s is 15 frames at 25 fps.
    track_max_age_seconds: float = Field(0.6, gt=0.0)
    #: The same in video frames. Unset derives it from ``track_max_age_seconds`` and the
    #: video's frame rate, and results record the value used; set, it wins.
    track_max_age: int | None = Field(None, ge=1)
    track_min_hits: int = Field(3, ge=1, description="Detections before a track is confirmed.")
    #: Lowest detector score passed to trackers that use low-confidence boxes (ByteTrack,
    #: BoT-SORT, C-BIoU, McByte). Such boxes only extend existing tracks; bird counts and
    #: new tracks still use ``detection_confidence``.
    track_low_confidence: float = Field(0.10, ge=0.0, le=1.0)
    #: Extra keyword arguments for a ``trackers`` package tracker, for example
    #: ``{"minimum_iou_threshold": 0.2}``. Ignored by ``sort``.
    tracker_options: dict[str, Any] | None = None

    @field_validator("tracker_options", mode="before")
    @classmethod
    def parse_tracker_options(cls, value):
        # CLI --set and web form values arrive as JSON text.
        if isinstance(value, str):
            value = json.loads(value) if value.strip() else None
        if value is not None and not isinstance(value, dict):
            raise ValueError("tracker_options must be a JSON object of keyword arguments")
        return value

    # -- tracklet windows --------------------------------------------------
    window_seconds: float = Field(2.0, gt=0.0)
    stride_seconds: float = Field(1.0, gt=0.0)
    #: Fraction of a window's detector frames on which the track's bird was detected. Frames
    #: between detections are filled in for the crop, but they are not evidence of the bird.
    min_window_coverage: float = Field(
        0.6,
        ge=0.0,
        le=1.0,
        description="Fraction of the window's detector frames the bird must be detected on.",
    )
    #: Stability gates ported from the dataset-generation cropper.
    stability_min_iou: float = Field(0.50, ge=0.0, le=1.0)
    stability_max_bad_frac: float = Field(0.10, ge=0.0, le=1.0)
    stability_jump_factor: float = Field(0.70, gt=0.0)
    min_crop_size: int = Field(100, ge=1)
    min_crop_aspect_ratio: float = Field(0.50, gt=0.0, le=1.0)
    #: Percentile of per-frame box size used for the fixed crop. Robust to the occasional
    #: oversized detection, which a plain max would let dictate the whole window.
    crop_size_percentile: float = Field(90.0, gt=0.0, le=100.0)
    #: A crop larger than this fraction of the frame is not a single bird.
    max_crop_frame_fraction: float = Field(0.50, gt=0.0, le=1.0)

    # -- classification ----------------------------------------------------
    action_batch_size: int = Field(4, ge=1)
    action_classes: list[str] | None = Field(
        None, description="Ordered classes of interest; None uses all checkpoint labels."
    )

    min_confidence: float = Field(
        0.50, ge=0.0, le=1.0, description="Below this the prediction is reported as 'uncertain'."
    )

    #: Optional export roots. Each analysis creates a unique subdirectory in each root.
    raw_tracklets_dir: str | None = None
    classified_tracklets_dir: str | None = None

    @field_validator("raw_tracklets_dir", "classified_tracklets_dir")
    @classmethod
    def check_tracklet_directory(cls, value):
        if value is not None and (not value.strip() or "\x00" in value):
            raise ValueError("Tracklet directory must be a nonempty path")
        return value

    # -- limits ------------------------------------------------------------
    max_duration_seconds: float | None = Field(
        None, gt=0.0, description="Analyse only the first N seconds. None = whole video."
    )

    @field_validator("action_classes", mode="before")
    @classmethod
    def parse_action_classes(cls, value):
        # CLI --set values arrive as strings; Python and JSON callers use lists.
        if isinstance(value, str):
            value = [item.strip() for item in value.split(",")]
        if value is not None:
            if not isinstance(value, (list, tuple)):
                raise ValueError("action_classes must be a list or comma-separated string")
            if not value or any(not isinstance(c, str) or not c.strip() for c in value):
                raise ValueError("action_classes must contain nonempty labels")
            if len(set(value)) != len(value) or UNCERTAIN_LABEL in value:
                raise ValueError("action_classes must be unique and exclude 'uncertain'")
        return value

    def track_max_age_frames(self, fps: float | None = None) -> int:
        """``track_max_age`` if set, else ``track_max_age_seconds`` at ``fps``.

        Without a frame rate (a tracker built outside an analysis), 25 fps is assumed. An
        analysis converts it at the video's own rate before building the tracker.
        """
        if self.track_max_age is not None:
            return self.track_max_age
        return max(1, math.ceil(self.track_max_age_seconds * (fps or 25.0) - 1e-6))

    def describe(self) -> str:
        region = "" if self.roi is None else " roi=" + format_roi(self.roi)
        return (
            f"conf={self.detection_confidence or 'detector default'} "
            f"stride={self.detection_stride} "
            f"tracker={self.tracker} "
            f"window={self.window_seconds}s/{self.stride_seconds}s "
            f"min_conf={self.min_confidence}{region}"
        )


#: Named presets trading throughput against temporal resolution.
PRESETS: dict[str, dict] = {
    "fast": {
        "detection_stride": 4,
        "window_seconds": 2.0,
        "stride_seconds": 2.0,
        "detection_batch_size": 24,
        "action_batch_size": 6,
    },
    "balanced": {
        "detection_stride": 2,
        "window_seconds": 2.0,
        "stride_seconds": 1.0,
        "detection_batch_size": 16,
        "action_batch_size": 4,
    },
    "thorough": {
        "detection_stride": 1,
        "window_seconds": 2.0,
        "stride_seconds": 0.5,
        "detection_batch_size": 12,
        "action_batch_size": 4,
    },
}

PresetName = Literal["fast", "balanced", "thorough"]


def params_for_preset(preset: str = "balanced", **overrides) -> AnalysisParams:
    """Build :class:`AnalysisParams` from a named preset plus explicit overrides.

    ``None`` overrides are dropped, so a caller can pass unset CLI flags or absent form
    fields straight through without filtering them first.
    """
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Choose from {sorted(PRESETS)}.")
    values = dict(PRESETS[preset])
    values.update({k: v for k, v in overrides.items() if v is not None})
    return _build(AnalysisParams, values, "analysis parameter")


def parse_overrides(items: Iterable[str]) -> dict[str, str]:
    """Parse ``name=value`` strings into a mapping.

    Lets the CLI accept any parameter the library defines without growing a flag per
    field. Values stay strings; pydantic coerces them when the model is built.
    """
    parsed: dict[str, str] = {}
    for item in items:
        name, separator, value = item.partition("=")
        if not separator or not name.strip():
            raise ValueError(f"Expected name=value, got {item!r}.")
        parsed[name.strip()] = value.strip()
    return parsed


def _build[ModelT: BaseModel](model: type[ModelT], values: Mapping[str, Any], what: str) -> ModelT:
    """Instantiate ``model``, turning pydantic's report into a one-line message.

    The same wrong name can arrive from a CLI flag or an HTTP form, so the explanation —
    including the list of valid names — belongs here rather than in either surface.
    """
    try:
        return model(**values)
    except ValidationError as exc:
        known = ", ".join(sorted(model.model_fields))
        problems = []
        for error in exc.errors():
            field = ".".join(str(part) for part in error["loc"]) or "?"
            if error["type"] == "extra_forbidden":
                problems.append(f"unknown {what} {field!r}")
            else:
                problems.append(f"{field}: {error['msg']}")
        raise ValueError(f"{'; '.join(problems)}. Valid names: {known}.") from exc


# ---------------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------------


#: One part of a device spec. ``all`` and ``cuda:all`` mean every GPU; see khoroos.devices.
_DEVICE_SYNTAX = re.compile(r"auto|all|cpu|mps|cuda(?::(?:[0-9]+|all))?")


def _default_cache_dir() -> Path:
    if xdg := os.environ.get("XDG_CACHE_HOME"):
        return Path(xdg) / "khoroos"
    return Path.home() / ".cache" / "khoroos"


class Settings(BaseSettings):
    """Process-wide settings, overridable via ``KHOROOS_*`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="KHOROOS_", extra="ignore", validate_assignment=True
    )

    #: ``cuda`` / ``cpu`` / ``mps``; ``auto`` picks the best single device. Several devices
    #: — ``all``, or a list like ``cuda:0,cuda:1`` — split each analysis across them.
    device: str = "auto"
    #: Where videos are decoded: ``cpu`` (the default), or ``cuda`` / ``cuda:<index>`` for the
    #: GPU's video decoder (NVDEC). GPU decoding spares the CPU, but its pixels differ
    #: slightly from the CPU's, which the models were trained on, so results can shift.
    decode_device: str = "cpu"
    behaviour_groups: dict[str, list[str]] = Field(
        default_factory=lambda: {name: list(members) for name, members in BEHAVIOUR_GROUPS.items()}
    )

    @field_validator("device")
    @classmethod
    def validate_device(cls, value):
        # Syntax only: whether the hardware exists is a question for khoroos.devices, which
        # needs torch. Settings must stay importable and checkable without it.
        parts = [part.strip() for part in str(value).split(",")]
        if not all(re.fullmatch(_DEVICE_SYNTAX, part) for part in parts):
            raise ValueError(
                "device must be auto, all, cpu, mps, cuda, cuda:<index>, or a comma-separated "
                "list of those, e.g. cuda:0,cuda:1"
            )
        return ",".join(parts)

    @field_validator("decode_device")
    @classmethod
    def validate_decode_device(cls, value):
        value = str(value).strip().lower()
        if not re.fullmatch(r"cpu|cuda(:\d+)?", value):
            raise ValueError("decode_device must be cpu, cuda, or cuda:<index>")
        return value

    @field_validator("behaviour_groups", mode="before")
    @classmethod
    def check_groups(cls, value):
        return validate_groups(value)

    def with_overrides(self, **overrides) -> Settings:
        """Return a validated copy; callers never need to mutate global settings."""
        values = self.model_dump()
        values.update({k: v for k, v in overrides.items() if v is not None})
        return type(self).model_validate(values)

    #: Use bfloat16 autocast on CUDA. Falls back to fp32 elsewhere.
    use_bf16: bool = True

    cache_dir: Path = Field(default_factory=_default_cache_dir)

    #: Local checkpoint directories. When unset, weights are fetched from the Hub.
    detector_path: Path | None = None
    action_path: Path | None = None

    #: Which published detector to use; see ``DETECTOR_MODELS``.
    detector_model: str = DEFAULT_DETECTOR_MODEL
    #: Weight format of the detector, chosen like ``action_format``.
    detector_format: DetectorFormat = "auto"
    #: A custom detector repository. When set it replaces ``detector_model``'s repository.
    detector_repo: str | None = None

    #: Which published action model to use; see ``ACTION_MODELS``.
    action_model: str = DEFAULT_ACTION_MODEL
    #: Weight format of the action model. ``auto`` uses FP16 on CUDA, ONNX INT8 on CPUs when
    #: ONNX Runtime is installed, and FP32 otherwise, among the formats the model provides.
    action_format: ActionFormat = "auto"
    #: A custom action repository. When set it replaces ``action_model``'s repository.
    action_repo: str | None = None

    @field_validator("action_model")
    @classmethod
    def validate_action_model(cls, value):
        if value not in ACTION_MODELS:
            raise ValueError(f"action_model must be one of: {', '.join(ACTION_MODELS)}")
        return value

    @field_validator("detector_model")
    @classmethod
    def validate_detector_model(cls, value):
        if value not in DETECTOR_MODELS:
            raise ValueError(f"detector_model must be one of: {', '.join(DETECTOR_MODELS)}")
        return value

    @field_validator("action_repo", "detector_repo", mode="before")
    @classmethod
    def blank_repo_is_unset(cls, value):
        return None if isinstance(value, str) and not value.strip() else value

    @property
    def resolved_action_repo(self) -> str:
        """The Hub repository the action model comes from."""
        return self.action_repo or ACTION_MODELS[self.action_model]["repo"]

    @property
    def resolved_detector_repo(self) -> str:
        """The Hub repository the detector comes from."""
        return self.detector_repo or DETECTOR_MODELS[self.detector_model]["repo"]

    #: Web UI.
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    #: Further names the web interface answers to, such as the machine's network name or a
    #: reverse proxy's public name; ``KHOROOS_ALLOWED_HOSTS`` takes them comma-separated.
    #: ``*`` accepts any name. See :mod:`khoroos.web.security`.
    allowed_hosts: Annotated[list[str], NoDecode] = Field(default_factory=list)

    @field_validator("allowed_hosts", mode="before")
    @classmethod
    def split_hosts(cls, value):
        if isinstance(value, str):
            value = [name.strip() for name in value.split(",")]
        return [name for name in value if name and name.strip()]

    max_upload_mb: int = 4096
    job_ttl_hours: float = 24.0

    def resolved_device(self) -> str:
        """The single device a model loads onto; the first, when several are configured."""
        primary = self.device.split(",")[0]
        if primary not in ("auto", "all"):
            return primary
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def resolved_devices(self) -> list[str]:
        """Every device a run uses, in order. More than one splits each batch across them."""
        from khoroos.devices import resolve_devices

        return resolve_devices(self.device)

    @property
    def jobs_dir(self) -> Path:
        return self.cache_dir / "jobs"

    @property
    def weights_dir(self) -> Path:
        return self.cache_dir / "weights"


_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def set_settings(settings: Settings) -> None:
    global _settings
    _settings = settings
