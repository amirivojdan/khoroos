"""Where birds spent their time: heat maps of tracked birds and of each behaviour.

All bird-time comes from the tracks: every detected bird counts, classified or not, so the
map shows where the flock was. Each behaviour's map comes from the classified windows that
labelled it: each window adds its share of bird-time — overlapping windows split as in the
time budget — as a Gaussian spot centred on its representative box. A spot's spread (one sigma) is a
fraction of that box's size, so a bird near the camera covers more of the frame than one at
the back, and its peak is the window's seconds whatever its size, so a value reads as time a
bird spent there. The web viewer draws the same map over the video; this module computes it
for the export bundle and for scripts.

The density is binned in blocks of ``bin_px`` source pixels. Spots are grouped by size in
steps of ``SIGMA_STEP`` so each group is blurred once, as the viewer does.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import numpy as np

from khoroos.config import UNCERTAIN_LABEL
from khoroos.pipeline.types import ActionPrediction, AnalysisResult, Track
from khoroos.statistics.metrics import effective_intervals

#: Source pixels per density bin.
BIN_PX = 8
#: A spot spreads (one Gaussian sigma) over this fraction of its bird's size by default.
SPREAD = 0.3
#: Spot sizes are grouped in steps of this ratio, so each group is blurred once.
SIGMA_STEP = 1.1
#: The viewer's sequential blues, light to dark (``--seq-200`` to ``--seq-700``).
RAMP = ("#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")


def _kernel(sigma: float) -> np.ndarray:
    radius = math.ceil(3 * sigma)
    k = np.arange(-radius, radius + 1, dtype=np.float64)
    # Unnormalised: a spot keeps its seconds as its peak.
    return np.exp(-(k**2) / (2 * sigma * sigma))


def _blur(raw: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import convolve1d

    kernel = _kernel(sigma)
    across = convolve1d(raw, kernel, axis=1, mode="constant")
    return convolve1d(across, kernel, axis=0, mode="constant")


def _density(
    spots: list[tuple[tuple[float, float, float, float], float]],
    width: int,
    height: int,
    spread: float,
    bin_px: int,
) -> np.ndarray:
    """Spots ``(box, seconds)`` as a ``(rows, columns)`` array of seconds."""
    if spread <= 0 or bin_px < 1:
        raise ValueError("spread must be positive and bin_px at least 1")
    columns = math.ceil(width / bin_px)
    rows = math.ceil(height / bin_px)
    groups: dict[int, np.ndarray] = {}
    for (x1, y1, x2, y2), seconds in spots:
        size = math.sqrt(max(1.0, (x2 - x1) * (y2 - y1)))
        step = round(math.log(max(1.0, spread * size / bin_px)) / math.log(SIGMA_STEP))
        raw = groups.setdefault(step, np.zeros((rows, columns), dtype=np.float64))
        c = min(columns - 1, max(0, int(((x1 + x2) / 2) // bin_px)))
        r = min(rows - 1, max(0, int(((y1 + y2) / 2) // bin_px)))
        raw[r, c] += seconds
    density = np.zeros((rows, columns), dtype=np.float64)
    for step, raw in groups.items():
        density += _blur(raw, SIGMA_STEP**step)
    return density.astype(np.float32)


def activity_density(
    predictions: list[ActionPrediction],
    width: int,
    height: int,
    *,
    behaviour: str | None = None,
    spread: float = SPREAD,
    bin_px: int = BIN_PX,
) -> np.ndarray:
    """Classified bird-time over the frame as a ``(rows, columns)`` array of seconds.

    ``behaviour`` keeps one behaviour's confidently labelled windows; None keeps every
    window, uncertain ones included. ``spread`` is the spot's sigma as a fraction of the
    bird's size (the viewer's Smoothing). Bin ``(r, c)`` covers source pixels
    ``[c * bin_px, (c + 1) * bin_px)`` across and ``[r * bin_px, (r + 1) * bin_px)`` down.
    """
    spots = [
        (p.box, end - start)
        for p, start, end in effective_intervals(predictions)
        if behaviour is None or (not p.is_uncertain and p.label == behaviour)
    ]
    return _density(spots, width, height, spread, bin_px)


def presence_spots(
    tracks: list[Track], step_seconds: float
) -> list[tuple[tuple[float, float, float, float], float]]:
    """Each track observation as a spot of the time until the next, at most ``step_seconds``.

    Observations fall on detector frames, ``step_seconds`` apart while a bird is seen; a
    longer gap is time the bird was not seen, so it counts only one step. The last
    observation counts one step too.
    """
    spots = []
    for track in tracks:
        observations = track.observations
        for here, after in zip(observations, [*observations[1:], None], strict=True):
            gap = step_seconds if after is None else after.time_seconds - here.time_seconds
            spots.append((here.box, max(0.0, min(gap, step_seconds))))
    return spots


def presence_density(
    result: AnalysisResult, *, spread: float = SPREAD, bin_px: int = BIN_PX
) -> np.ndarray:
    """Tracked bird-time over the frame: every detected bird, classified or not."""
    fps = result.video.fps or 25.0
    step = int(result.params.get("detection_stride") or 1) / fps
    spots = presence_spots(result.tracks, step)
    return _density(spots, result.video.width, result.video.height, spread, bin_px)


def activity_densities(
    result: AnalysisResult, *, spread: float = SPREAD, bin_px: int = BIN_PX
) -> dict[str, np.ndarray]:
    """Tracked bird-time (``"all"``) and each confidently labelled behaviour's density."""
    width, height = result.video.width, result.video.height
    densities = {"all": presence_density(result, spread=spread, bin_px=bin_px)}
    labels = sorted({p.label for p in result.predictions if not p.is_uncertain})
    for label in labels:
        if label == UNCERTAIN_LABEL or label == "all":
            continue
        densities[label] = activity_density(
            result.predictions, width, height, behaviour=label, spread=spread, bin_px=bin_px
        )
    return densities


def _rgb(hex_colour: str) -> np.ndarray:
    value = int(hex_colour.lstrip("#"), 16)
    return np.array([(value >> 16) & 255, (value >> 8) & 255, value & 255], dtype=np.float32)


def heat_rgba(density: np.ndarray) -> np.ndarray:
    """The density as RGBA, ``(rows, columns, 4)`` uint8, coloured as in the viewer.

    Light to dark blue relative to the busiest spot, and transparent where there is little,
    with opacity rising from nothing so the faint edge fades out instead of ending.
    """
    peak = float(density.max()) if density.size else 0.0
    rgba = np.zeros((*density.shape, 4), dtype=np.uint8)
    if peak <= 0:
        return rgba
    t = density / peak
    stops = np.stack([_rgb(c) for c in RAMP])
    position = t * (len(RAMP) - 1)
    k = np.minimum(len(RAMP) - 2, np.floor(position)).astype(int)
    f = (position - k)[..., None]
    colour = stops[k] + f * (stops[k + 1] - stops[k])
    alpha = np.minimum(0.88, 0.95 * t**0.6)
    alpha[t < 0.01] = 0
    rgba[..., :3] = np.round(colour).astype(np.uint8)
    rgba[..., 3] = np.round(255 * alpha).astype(np.uint8)
    return rgba


def render_heatmap(
    density: np.ndarray,
    width: int,
    height: int,
    frame: np.ndarray | None = None,
    *,
    bin_px: int = BIN_PX,
) -> bytes:
    """A PNG of the density over ``frame`` (``(H, W, 3)`` RGB) in grey, or over white.

    The scene is greyed and darkened, as in the viewer, so the blue reads over any lighting.
    """
    from PIL import Image, ImageOps

    if frame is not None:
        base = ImageOps.grayscale(Image.fromarray(frame)).resize((width, height))
        base = Image.eval(base, lambda v: int(v * 0.72)).convert("RGBA")
    else:
        base = Image.new("RGBA", (width, height), (255, 255, 255, 255))
    heat = Image.fromarray(heat_rgba(density), "RGBA").resize(
        (density.shape[1] * bin_px, density.shape[0] * bin_px), Image.Resampling.BILINEAR
    )
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    layer.paste(heat, (0, 0))
    out = io.BytesIO()
    Image.alpha_composite(base, layer).convert("RGB").save(out, format="PNG", optimize=True)
    return out.getvalue()


def export_heatmaps(
    result: AnalysisResult, output_dir: str | Path, frame: np.ndarray | None = None
) -> dict[str, Path]:
    """Write ``heatmap.png`` (tracked bird-time) and ``heatmaps.npz`` (every density).

    The archive holds one array per key of :func:`activity_densities` and the settings
    used as ``meta_bin_px``, ``meta_spread``, ``meta_width`` and ``meta_height``. Nothing is
    written when no bird was tracked.
    """
    output_dir = Path(output_dir)
    if not result.tracks or not result.video.width:
        return {}
    from khoroos.statistics.export import published

    densities = activity_densities(result)
    width, height = result.video.width, result.video.height
    meta: dict[str, Any] = {"bin_px": BIN_PX, "spread": SPREAD, "width": width, "height": height}
    arrays = dict(densities) | {f"meta_{k}": np.asarray(v) for k, v in meta.items()}
    with published(output_dir) as scratch:
        (scratch / "heatmap.png").write_bytes(
            render_heatmap(densities["all"], width, height, frame)
        )
        np.savez_compressed(scratch / "heatmaps.npz", **arrays)
    return {"heatmap": output_dir / "heatmap.png", "heatmaps": output_dir / "heatmaps.npz"}
