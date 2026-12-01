"""Exporting results to formats animal scientists actually work in."""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from khoroos.pipeline.types import AnalysisResult

#: Every file a run writes into its output folder, by export name. Once a run has written its
#: own, it removes those of them an earlier run left, so a reused folder never mixes runs.
BUNDLE_FILES = {
    "result": "result.json",
    "metrics": "metrics.json",
    "predictions": "predictions.csv",
    "time_budget": "time_budget.csv",
    "per_bird": "per_bird.csv",
    "heatmap": "heatmap.png",
    "heatmaps": "heatmaps.npz",
    "overlay": "annotated.mp4",
}


def bundle_collision(video_path: str | Path, output_dir: str | Path) -> str | None:
    """The :data:`BUNDLE_FILES` name ``video_path`` is in ``output_dir``, or None.

    Compared after resolving links, so no alias of the video can be overwritten or removed
    as an earlier run's output.
    """
    video = Path(video_path).resolve()
    for name in BUNDLE_FILES.values():
        if (Path(output_dir) / name).resolve() == video:
            return name
    return None


def remove_stale_bundle(
    output_dir: str | Path, written: Iterable[str | Path], keep: Iterable[str | Path] = ()
) -> None:
    """Remove the :data:`BUNDLE_FILES` in ``output_dir`` this run did not write.

    ``written`` are this run's files; ``keep`` are files never to remove, such as the input
    video. Anything not named in :data:`BUNDLE_FILES` is left alone.
    """
    spared = {Path(path).resolve() for path in [*written, *keep]}
    for name in BUNDLE_FILES.values():
        path = Path(output_dir) / name
        if path.resolve() not in spared:
            path.unlink(missing_ok=True)


def predictions_to_csv(result: AnalysisResult, path: str | Path) -> Path:
    """One row per classified window — the tidy format for stats software."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "video",
                "track_id",
                "start_s",
                "end_s",
                "duration_s",
                "label",
                "confidence",
                "uncertain",
                "box_x1",
                "box_y1",
                "box_x2",
                "box_y2",
            ]
        )
        for p in result.predictions:
            writer.writerow(
                [
                    result.video.filename,
                    p.track_id,
                    f"{p.start_seconds:.3f}",
                    f"{p.end_seconds:.3f}",
                    f"{p.end_seconds - p.start_seconds:.3f}",
                    p.label,
                    f"{p.confidence:.4f}",
                    int(p.is_uncertain),
                    *(f"{v:.1f}" for v in p.box),
                ]
            )
    return path


def time_budget_to_csv(result: AnalysisResult, path: str | Path) -> Path:
    """Flock-level behaviour budget, one row per behaviour."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    by_class = result.metrics.get("time_budget", {}).get("by_class", {})

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["video", "behaviour", "bird_seconds", "share", "share_of_confident", "n_windows"]
        )
        for label, values in by_class.items():
            writer.writerow(
                [
                    result.video.filename,
                    label,
                    values["seconds"],
                    values["share"],
                    values["share_of_confident"],
                    values["n_windows"],
                ]
            )
    return path


def per_bird_to_csv(result: AnalysisResult, path: str | Path) -> Path:
    """Per-track behaviour budget. Approximate — identity switches are possible."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    per_bird = result.metrics.get("per_bird", {})
    classes = result.model.classes or []

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "video",
                "track_id",
                "start_s",
                "end_s",
                "observed_s",
                "dominant",
                "n_windows",
                "uncertain_share",
            ]
            + [f"share_{c}" for c in classes]
        )
        for values in per_bird.values():
            shares = values.get("by_class", {})
            writer.writerow(
                [
                    result.video.filename,
                    values["track_id"],
                    values["start_s"],
                    values["end_s"],
                    values["observed_seconds"],
                    values["dominant"] or "",
                    values["n_windows"],
                    values.get("uncertain_share", 0.0),
                ]
                + [shares.get(c, 0.0) for c in classes]
            )
    return path


@contextmanager
def published(output_dir: str | Path) -> Iterator[Path]:
    """A scratch folder in ``output_dir`` whose files move into it once all are written.

    Each file appears complete or not at all: a full disk or a crash part-way leaves no
    truncated file under a final name for a reader, or the web interface, to take as done.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=".partial-", dir=output_dir))
    try:
        yield scratch
        for written in sorted(scratch.iterdir()):
            os.replace(written, output_dir / written.name)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def export_all(result: AnalysisResult, output_dir: str | Path) -> dict[str, Path]:
    """Write the full export bundle into ``output_dir``, each file complete or not at all."""
    output_dir = Path(output_dir)
    with published(output_dir) as scratch:
        result.save_json(scratch / "result.json")
        predictions_to_csv(result, scratch / "predictions.csv")
        time_budget_to_csv(result, scratch / "time_budget.csv")
        per_bird_to_csv(result, scratch / "per_bird.csv")
        (scratch / "metrics.json").write_text(
            json.dumps(result.metrics, indent=2), encoding="utf-8"
        )
    keys = ("result", "predictions", "time_budget", "per_bird", "metrics")
    return {key: output_dir / BUNDLE_FILES[key] for key in keys}
