"""One analysis, end to end: analyse, export, optionally render an overlay.

:class:`~khoroos.pipeline.analyze.VideoAnalyzer` produces an
:class:`~khoroos.pipeline.types.AnalysisResult` and stops there. But neither the CLI nor
the web UI wants only that — both want the result *plus* the export bundle on disk, plus
an annotated video when asked. This module owns that sequence so "a run" means the same
thing on both surfaces, and so a change to what a run produces lands in one place.

The surfaces keep what is genuinely theirs: the CLI owns its progress bar and summary
table, the web worker owns job state and SSE fan-out. Both call :meth:`AnalysisRunner.run`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import TracebackType

from khoroos.config import AnalysisParams, Settings, get_settings
from khoroos.pipeline.analyze import CancelledError, VideoAnalyzer
from khoroos.pipeline.types import AnalysisResult, ProgressEvent
from khoroos.statistics.export import (
    BUNDLE_FILES,
    bundle_collision,
    published,
    remove_stale_bundle,
)

logger = logging.getLogger(__name__)

#: Stages the runner adds after the pipeline's own stages have finished. The pipeline's
#: progress already reaches 1.0 by then, so these report completion rather than fractions.
POST_STAGES = ("export", "overlay")


@dataclass(slots=True)
class RunArtifacts:
    """Everything one run produced."""

    result: AnalysisResult
    output_dir: Path
    exports: dict[str, Path] = field(default_factory=dict)
    overlay: Path | None = None
    #: Set when exports failed and ``require_exports`` was False.
    export_error: str | None = None
    #: Set when the annotated video failed and ``require_exports`` was False.
    overlay_error: str | None = None
    #: Set when the run was cancelled after its analysis, before or while the annotated video
    #: rendered, and ``require_exports`` was False: the analysis stands, the video does not.
    overlay_cancelled: bool = False

    @property
    def problems(self) -> list[str]:
        """What went wrong after the analysis itself succeeded, in words for the user."""
        problems = []
        if self.export_error:
            problems.append(f"The result files could not be written: {self.export_error}")
        if self.overlay_error:
            problems.append(f"The annotated video could not be made: {self.overlay_error}")
        if self.overlay_cancelled:
            problems.append(
                "The annotated video was cancelled; the analysis had finished and is kept."
            )
        return problems

    @property
    def paths(self) -> dict[str, Path]:
        """Exports plus the overlay, for callers that just want to list what was written."""
        paths = dict(self.exports)
        if self.overlay is not None:
            paths["overlay"] = self.overlay
        return paths


def _published_path(path: str | Path, scratch: Path, output_dir: Path) -> Path:
    """Where a file an exporter wrote into ``scratch`` lies once published."""
    path = Path(path)
    return output_dir / path.relative_to(scratch) if path.is_relative_to(scratch) else path


class AnalysisRunner:
    """Runs analyses and writes their artifacts.

    Holds a :class:`VideoAnalyzer`, so a long-lived caller (the web worker) reuses loaded
    weights across runs while a one-shot caller (the CLI) pays for them once.
    """

    def __init__(
        self,
        analyzer: VideoAnalyzer | None = None,
        settings: Settings | None = None,
        *,
        exporter: Callable[[AnalysisResult, Path], dict[str, Path]] | None = None,
        overlay_renderer: Callable[..., Path] | None = None,
        action_model: str | None = None,
        action_format: str | None = None,
        detector_model: str | None = None,
        detector_format: str | None = None,
    ) -> None:
        choices = dict(
            action_model=action_model,
            action_format=action_format,
            detector_model=detector_model,
            detector_format=detector_format,
        )
        if analyzer is not None and any(choices.values()):
            raise ValueError("Choose models and formats on the VideoAnalyzer you pass in.")
        self.exporter = exporter
        self.overlay_renderer = overlay_renderer
        self.settings = settings or (analyzer.settings if analyzer is not None else get_settings())
        if analyzer is None:
            analyzer = VideoAnalyzer(settings=self.settings, **choices)
            # Keep the runner's settings in step with the model choice it just applied.
            self.settings = analyzer.settings
        self.analyzer = analyzer

    def run(
        self,
        video_path: str | Path,
        output_dir: str | Path,
        params: AnalysisParams | None = None,
        preset: str = "balanced",
        render_overlay: bool = False,
        on_progress: Callable[[ProgressEvent], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        require_exports: bool = True,
    ) -> RunArtifacts:
        """Analyse ``video_path`` and write its artifacts into ``output_dir``.

        ``require_exports`` is what the two surfaces genuinely disagree on. The CLI was
        asked for files and should fail loudly if it cannot write them or the annotated
        video; the web worker holds the result in memory and would rather complete the job
        with downloads degraded than throw away a multi-minute analysis over a full disk or
        a video that will not encode. Such failures are then reported in
        :attr:`RunArtifacts.problems`. ``should_cancel`` is checked before and while the
        annotated video renders too. Cancelling during analysis raises
        :class:`~khoroos.pipeline.analyze.CancelledError`; cancelling after it skips the video
        and, unless ``require_exports``, returns the finished analysis with the video marked
        cancelled.
        """
        output_dir = Path(output_dir)
        video_path = Path(video_path)
        collision = bundle_collision(video_path, output_dir)
        if collision is not None:
            raise ValueError(
                f"{video_path} is where this run would write {collision}. "
                "Choose another output folder, or rename the video."
            )

        def emit(stage: str, message: str) -> None:
            if on_progress is not None:
                on_progress(ProgressEvent(stage=stage, progress=1.0, message=message))

        result = self.analyzer.analyze(
            video_path,
            params=params,
            preset=preset,
            on_progress=on_progress,
            should_cancel=should_cancel,
        )

        artifacts = RunArtifacts(result=result, output_dir=output_dir)

        emit("export", "Writing exports")
        artifacts.exports = self._export(result, output_dir, require_exports, artifacts, video_path)

        if render_overlay:
            artifacts.overlay = self._overlay(
                video_path, result, output_dir, require_exports, artifacts, should_cancel, emit
            )
        if artifacts.export_error is None:
            # An earlier run's files this run did not replace, such as its heat map when this
            # run tracked no bird. Removed only once this run's are written, so a run that
            # fails first leaves the folder with the earlier results, not with none.
            written = list(artifacts.exports.values())
            if artifacts.overlay is not None:
                written.append(artifacts.overlay)
            remove_stale_bundle(output_dir, written, keep=[video_path])
        return artifacts

    def _overlay(
        self,
        video_path: Path,
        result: AnalysisResult,
        output_dir: Path,
        require_exports: bool,
        artifacts: RunArtifacts,
        should_cancel: Callable[[], bool] | None,
        emit: Callable[[str, str], None],
    ) -> Path | None:
        """Render the annotated video, or record why not; see :meth:`run`."""
        try:
            # Cancelled once the analysis was done: the analysis stands, the video is skipped.
            if should_cancel is not None and should_cancel():
                raise CancelledError("Analysis cancelled.")
            emit("overlay", "Rendering annotated video")
            render = self.overlay_renderer
            if render is None:
                from khoroos.video.writer import render_overlay as render

                render = partial(
                    render,
                    source_factory=self.analyzer.components.source_factory,
                    should_cancel=should_cancel,
                )
            return render(
                video_path,
                result,
                output_dir / BUNDLE_FILES["overlay"],
                max_seconds=result.video.duration_seconds,
            )
        except CancelledError:
            if require_exports:
                raise
            artifacts.overlay_cancelled = True
        except Exception as exc:
            if require_exports:
                raise
            logger.exception("Could not render the annotated video for %s", video_path)
            artifacts.overlay_error = str(exc) or type(exc).__name__
        return None

    def _still(self, video_path: Path, result: AnalysisResult):
        """The frame halfway through the analysed part, for the heat map to lie over."""
        try:
            source = self.analyzer.components.source_factory(video_path)
            try:
                index = max(0, min(source.info.num_frames, result.video.num_frames) // 2)
                frame = source.get_frames([index])[0]
                return frame.permute(1, 2, 0).cpu().numpy()
            finally:
                source.close()
        except Exception:  # the map is still useful over a plain background
            logger.warning("Could not read a still of %s for the heat map", video_path)
            return None

    def fetch_models(self) -> None:
        """Download any model this runner will load and does not have yet; see
        :meth:`VideoAnalyzer.fetch_models`."""
        self.analyzer.fetch_models()

    def close(self) -> None:
        """Release the loaded models. The runner reloads them on its next run."""
        self.analyzer.close()

    def __enter__(self) -> AnalysisRunner:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _export(
        self,
        result: AnalysisResult,
        output_dir: Path,
        require_exports: bool,
        artifacts: RunArtifacts,
        video_path: Path,
    ) -> dict[str, Path]:
        export = self.exporter
        heatmaps = export is None
        if export is None:
            from khoroos.statistics.export import export_all as export

        try:
            # Every file is written to a scratch folder first and moved in only once all are,
            # so a failure part-way (say, in the heat maps) leaves the earlier run's files
            # whole rather than the new results beside the old heat map.
            with published(output_dir) as scratch:
                staged = export(result, scratch)
                if heatmaps:
                    from khoroos.statistics.heatmap import export_heatmaps

                    still = self._still(video_path, result)
                    staged.update(export_heatmaps(result, scratch, still))
            return {key: _published_path(path, scratch, output_dir) for key, path in staged.items()}
        except Exception as exc:
            if require_exports:
                raise
            logger.exception("Could not write exports to %s", output_dir)
            artifacts.export_error = str(exc) or type(exc).__name__
            return {}
