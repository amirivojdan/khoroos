"""What this installation can do: version, device, presets, ethogram, checkpoints.

The web UI renders its controls from this, and ``khoroos info`` prints it. Keeping one
description means the presets offered in the browser are by construction the presets the
CLI runs, and a missing checkpoint is reported the same way on both.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any

from khoroos.config import (
    ACTION_MODELS,
    DEFAULT_TRACKER,
    DETECTOR_MODELS,
    MAX_PREVIEW_SECONDS,
    PRESETS,
    PREVIEW_SCORE_FLOOR,
    TRACKERS,
    Settings,
    get_settings,
)

DEFAULT_PRESET = "balanced"


def tracker_choices() -> list[dict[str, Any]]:
    """Every tracker Khoroos offers, with a one-line description."""
    return [{"id": name, "description": spec["description"]} for name, spec in TRACKERS.items()]


def detector_choices() -> list[dict[str, Any]]:
    """Every published detector, with what a user needs to choose between them."""
    return [
        {
            "id": name,
            "family": spec["family"],
            "description": spec["description"],
            "default_confidence": spec["default_confidence"],
            "ap": spec["ap"],
        }
        for name, spec in DETECTOR_MODELS.items()
    ]


def action_choices() -> list[dict[str, Any]]:
    """Every published behaviour model, with its accuracy on seen and unseen farms."""
    return [
        {
            "id": name,
            "description": spec["description"],
            "macro_f1": spec["macro_f1"],
            "unseen_farm_macro_f1": spec["unseen_farm_macro_f1"],
        }
        for name, spec in ACTION_MODELS.items()
    ]


def describe_environment(
    settings: Settings | None = None,
    *,
    classifier: object | None = None,
    detector: object | None = None,
) -> dict[str, Any]:
    """Describe the installation as plain JSON-serialisable data."""
    settings = settings or get_settings()

    # Imported here so `khoroos.environment` stays importable from `khoroos/__init__`
    # without a cycle, and so importing this module does not drag in the model registry.
    from khoroos import __version__
    from khoroos.devices import device_choices, resolve_devices
    from khoroos.interfaces import component_name
    from khoroos.models.metadata import checkpoint_classes
    from khoroos.models.registry import checkpoint_status
    from khoroos.models.selection import validate_classes

    metadata_error = None
    if classifier is not None:
        classes = validate_classes(classifier.classes)
        classes_source = "classifier"
    else:
        try:
            classes, path = checkpoint_classes(settings)
            classes_source = str(path) if path else "unavailable"
        except (OSError, ValueError, AttributeError) as exc:
            classes, classes_source, metadata_error = [], "unavailable", str(exc)
    groups = {
        name: [label for label in members if label in classes]
        for name, members in settings.behaviour_groups.items()
        if any(label in classes for label in members)
    }

    models = checkpoint_status(settings)
    for kind, component in (("action", classifier), ("detector", detector)):
        if component is not None:
            models[kind] = {
                "available": True,
                "path": str(getattr(component, "checkpoint", None) or component_name(component)),
                "source": "injected",
            }

    choices = device_choices()
    device = settings.resolved_device()
    default_device = settings.device
    with suppress(ValueError):
        # What the configured spec means right now: "cuda" and "all" name hardware only
        # indirectly, and the UI reports the devices a run would actually use.
        device = ",".join(resolve_devices(settings.device))
        if default_device not in {choice["id"] for choice in choices} | {"auto"}:
            # A spec the picker has no entry for — "cuda", or an explicit device list —
            # preselects the devices it resolves to. An unavailable one stays visible as
            # written rather than being silently replaced.
            default_device = device

    return {
        "version": __version__,
        "device": device,
        "default_device": default_device,
        "devices": choices,
        "presets": {name: dict(values) for name, values in PRESETS.items()},
        "default_preset": DEFAULT_PRESET,
        "classes": classes,
        "classes_source": classes_source,
        "metadata_error": metadata_error,
        "behaviour_groups": groups,
        "models": models,
        "trackers": tracker_choices(),
        "default_tracker": DEFAULT_TRACKER,
        "detector_models": detector_choices(),
        "default_detector": settings.detector_model,
        # A custom checkpoint or repository, or an injected detector, replaces the published
        # ones, so choosing among them would change nothing.
        "detector_choice": detector is None
        and settings.detector_path is None
        and settings.detector_repo is None,
        "action_models": action_choices(),
        "default_action_model": settings.action_model,
        # As for the detector: a custom or injected behaviour model replaces the published.
        "action_choice": classifier is None
        and settings.action_path is None
        and settings.action_repo is None,
        "preview": {
            "score_floor": PREVIEW_SCORE_FLOOR,
            "max_seconds": MAX_PREVIEW_SECONDS,
        },
        "max_upload_mb": settings.max_upload_mb,
        "cache_dir": str(settings.cache_dir),
        "tracklet_directories": {
            "raw": str((settings.cache_dir / "tracklets" / "raw").expanduser().resolve()),
            "classified": str(
                (settings.cache_dir / "tracklets" / "classified").expanduser().resolve()
            ),
        },
    }
