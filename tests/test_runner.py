"""The shared runner — the sequence both the CLI and the web worker drive."""

from __future__ import annotations

import pytest

from khoroos.config import params_for_preset


@pytest.fixture
def quick_params():
    """Short window over the 4-second synthetic clip, so runs stay fast."""
    return params_for_preset("fast", max_duration_seconds=3.0)


def test_run_produces_result_and_exports(stub_runner, synthetic_video, tmp_path, quick_params):
    artifacts = stub_runner.run(synthetic_video, output_dir=tmp_path, params=quick_params)

    assert artifacts.result.predictions
    assert set(artifacts.exports) == {
        "result",
        "predictions",
        "time_budget",
        "per_bird",
        "metrics",
        "heatmap",
        "heatmaps",
    }
    for path in artifacts.exports.values():
        assert path.exists() and path.stat().st_size > 0
    assert artifacts.overlay is None
    assert artifacts.export_error is None


def test_progress_reaches_the_export_stage(stub_runner, synthetic_video, tmp_path, quick_params):
    """The runner's own stages must reach callers, or the UI stalls at 100% mid-write."""
    stages = []
    stub_runner.run(
        synthetic_video,
        output_dir=tmp_path,
        params=quick_params,
        on_progress=lambda event: stages.append(event.stage),
    )

    assert "detect" in stages
    assert stages[-1] == "export"


def test_progress_never_moves_backwards(stub_runner, synthetic_video, tmp_path, quick_params):
    values = []
    stub_runner.run(
        synthetic_video,
        output_dir=tmp_path,
        params=quick_params,
        on_progress=lambda event: values.append(event.progress),
    )

    assert values == sorted(values)
    assert values[-1] == pytest.approx(1.0)


def test_unwritable_output_fails_when_exports_are_required(
    stub_runner, synthetic_video, tmp_path, quick_params
):
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the output directory should be")

    with pytest.raises(OSError):
        stub_runner.run(synthetic_video, output_dir=blocked, params=quick_params)


def test_export_failure_is_survivable_for_the_web_worker(
    stub_runner, synthetic_video, tmp_path, quick_params
):
    """A job that cannot write downloads still returns its analysis."""
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the output directory should be")

    artifacts = stub_runner.run(
        synthetic_video, output_dir=blocked, params=quick_params, require_exports=False
    )

    assert artifacts.result.predictions
    assert artifacts.exports == {}
    assert artifacts.export_error


def test_cancellation_stops_the_run(stub_runner, synthetic_video, tmp_path, quick_params):
    from khoroos.pipeline.analyze import CancelledError

    with pytest.raises(CancelledError):
        stub_runner.run(
            synthetic_video,
            output_dir=tmp_path,
            params=quick_params,
            should_cancel=lambda: True,
        )


def test_runner_context_releases_models_after_export_failure(
    stub_runner, synthetic_video, tmp_path, quick_params
):
    closed = []
    stub_runner.analyzer.detector.close = lambda: closed.append("detector")
    stub_runner.analyzer.recognizer.close = lambda: closed.append("recognizer")
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    with pytest.raises(OSError), stub_runner as active:
        active.run(synthetic_video, output_dir=blocked, params=quick_params)
    assert closed == ["detector", "recognizer"]


def _failing_renderer(*args, **kwargs):
    raise RuntimeError("encoder exploded")


def test_a_failed_annotated_video_keeps_the_analysis(stub_analyzer, synthetic_video, tmp_path, quick_params):
    from khoroos.pipeline.runner import AnalysisRunner

    runner = AnalysisRunner(analyzer=stub_analyzer, overlay_renderer=_failing_renderer)
    artifacts = runner.run(
        synthetic_video, tmp_path, params=quick_params, render_overlay=True, require_exports=False
    )
    assert artifacts.result.predictions
    assert artifacts.overlay is None
    assert artifacts.problems == ["The annotated video could not be made: encoder exploded"]


def test_a_failed_annotated_video_fails_a_strict_run(stub_analyzer, synthetic_video, tmp_path, quick_params):
    from khoroos.pipeline.runner import AnalysisRunner

    runner = AnalysisRunner(analyzer=stub_analyzer, overlay_renderer=_failing_renderer)
    with pytest.raises(RuntimeError, match="encoder exploded"):
        runner.run(synthetic_video, tmp_path, params=quick_params, render_overlay=True)


def test_cancelling_while_the_annotated_video_renders(stub_runner, synthetic_video, tmp_path, quick_params):
    from khoroos.pipeline.analyze import CancelledError

    stages = []

    def on_progress(event):
        stages.append(event.stage)

    with pytest.raises(CancelledError):
        stub_runner.run(
            synthetic_video,
            tmp_path,
            params=quick_params,
            render_overlay=True,
            on_progress=on_progress,
            should_cancel=lambda: bool(stages) and stages[-1] == "overlay",
        )
    assert not (tmp_path / "annotated.mp4").exists()


def test_cancelling_after_the_analysis_keeps_it_and_skips_the_video(
    stub_runner, synthetic_video, tmp_path, quick_params
):
    stages = []
    artifacts = stub_runner.run(
        synthetic_video,
        tmp_path,
        params=quick_params,
        render_overlay=True,
        on_progress=lambda event: stages.append(event.stage),
        should_cancel=lambda: bool(stages) and stages[-1] == "export",
        require_exports=False,
    )
    assert artifacts.result.predictions
    assert artifacts.overlay is None and artifacts.overlay_cancelled
    assert "overlay" not in stages
    assert not (tmp_path / "annotated.mp4").exists()
    assert "cancelled" in artifacts.problems[0]


def test_an_export_that_fails_part_way_leaves_no_partial_files(tmp_path, stub_analyzer, synthetic_video, quick_params, monkeypatch):
    import khoroos.statistics.export as export

    result = stub_analyzer.analyze(synthetic_video, params=quick_params)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(export, "per_bird_to_csv", fail)
    with pytest.raises(OSError, match="disk full"):
        export.export_all(result, tmp_path)
    assert list(tmp_path.iterdir()) == [], "nothing published, scratch removed"
