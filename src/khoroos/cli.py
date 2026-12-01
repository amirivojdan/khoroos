"""Command-line interface."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Annotated

import typer

from khoroos.config import (
    ACTION_FORMAT_FILES,
    ACTION_MODELS,
    DETECTOR_FORMAT_FILES,
    DETECTOR_MODELS,
    PRESETS,
    TRACKERS,
    get_settings,
    params_for_preset,
    parse_overrides,
)

app = typer.Typer(
    name="khoroos",
    help="Poultry behavior analysis from farm video.",
    no_args_is_help=True,
    add_completion=False,
)
models_app = typer.Typer(name="models", help="Manage model checkpoints.", no_args_is_help=True)
app.add_typer(models_app)


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


ActionModelOption = Annotated[
    str | None,
    typer.Option(
        "--action-model",
        help=f"Action model: {', '.join(ACTION_MODELS)}. See `khoroos models list`.",
    ),
]
ActionFormatOption = Annotated[
    str | None,
    typer.Option(
        "--action-format",
        help=f"Action weight format: auto, {', '.join(ACTION_FORMAT_FILES)}. auto picks one "
        "for the device.",
    ),
]

DetectorModelOption = Annotated[
    str | None,
    typer.Option(
        "--detector-model",
        help=f"Detector: {', '.join(DETECTOR_MODELS)}. See `khoroos models list`.",
    ),
]
DecodeDeviceOption = Annotated[
    str | None,
    typer.Option(
        "--decode-device",
        help="Where to decode the video: cpu (default), or cuda / cuda:<index> for the GPU's "
        "video decoder. GPU decoding spares the CPU but its pixels differ slightly, so "
        "results can shift.",
    ),
]
DetectorFormatOption = Annotated[
    str | None,
    typer.Option(
        "--detector-format",
        help=f"Detector weight format: auto, {', '.join(DETECTOR_FORMAT_FILES)}. auto picks "
        "one for the device.",
    ),
]

TrackerOption = Annotated[
    str | None,
    typer.Option(
        "--tracker",
        help=f"Tracker: {', '.join(TRACKERS)}. See `khoroos info`.",
    ),
]


def _runtime_settings(**overrides):
    try:
        return get_settings().with_overrides(**overrides)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _videos(paths: list[Path]) -> list[Path]:
    """The video files named, with each folder replaced by the videos directly in it."""
    from khoroos.config import VIDEO_SUFFIXES

    videos: list[Path] = []
    for path in paths:
        if path.is_dir():
            found = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
            )
            if not found:
                raise ValueError(f"No videos in {path}")
            videos.extend(found)
        elif path.is_file():
            videos.append(path)
        else:
            raise ValueError(f"No such video: {path}")
    return videos


@app.command()
def analyze(
    video: Annotated[
        list[Path],
        typer.Argument(
            help="Video files to analyse, or folders of them. With more than one video, each "
            "gets its own folder in --output, named after the video.",
            show_default=False,
        ),
    ],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output directory.")] = Path(
        "khoroos-output"
    ),
    preset: Annotated[
        str, typer.Option("--preset", "-p", help=f"One of: {', '.join(PRESETS)}.")
    ] = "balanced",
    max_seconds: Annotated[
        float | None, typer.Option("--max-seconds", help="Analyse only the first N seconds.")
    ] = None,
    min_confidence: Annotated[
        float | None, typer.Option("--min-confidence", help="Below this, actions are 'uncertain'.")
    ] = None,
    detection_confidence: Annotated[
        float | None,
        typer.Option("--detection-confidence", help="Detector score threshold."),
    ] = None,
    detection_batch_size: Annotated[
        int | None,
        typer.Option(
            "--detection-batch-size",
            help="Frames per detector forward pass. Higher is faster but needs more memory.",
        ),
    ] = None,
    action_batch_size: Annotated[
        int | None,
        typer.Option(
            "--action-batch-size",
            help="Clips per action-model forward pass. Each clip is 16 frames, so this "
            "dominates memory use.",
        ),
    ] = None,
    roi: Annotated[
        str | None,
        typer.Option(
            "--roi",
            metavar="REGION",
            help="Analyse only this area, in 0-1 fractions of the frame: a rectangle "
            "x1,y1,x2,y2 (e.g. 0.1,0.25,0.8,0.9) or a polygon of three or more points "
            "x,y;x,y;x,y (quote it in the shell). Birds whose centre falls outside it are "
            "ignored.",
        ),
    ] = None,
    tracker: TrackerOption = None,
    overlay: Annotated[
        bool, typer.Option("--overlay/--no-overlay", help="Render an annotated video.")
    ] = False,
    set_param: Annotated[
        list[str] | None,
        typer.Option(
            "--set",
            "-s",
            metavar="NAME=VALUE",
            help="Override any analysis parameter, e.g. -s window_seconds=3. Repeatable.",
        ),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option(
            "--device",
            help="cuda, cpu, mps, auto, all, or a list like cuda:0,cuda:1 to split the "
            "work across several GPUs.",
        ),
    ] = None,
    action_model: ActionModelOption = None,
    action_format: ActionFormatOption = None,
    detector_model: DetectorModelOption = None,
    detector_format: DetectorFormatOption = None,
    decode_device: DecodeDeviceOption = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Analyse videos and write each one's results to a directory."""
    _setup_logging(verbose)

    try:
        videos = _videos(video)
    except ValueError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from None
    stems = [v.stem for v in videos]
    if len(set(stems)) != len(stems):
        typer.secho(
            "Two videos share a name, so their results would share a folder; rename one.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(2)

    settings = _runtime_settings(
        device=device,
        action_model=action_model,
        action_format=action_format,
        detector_model=detector_model,
        detector_format=detector_format,
        decode_device=decode_device,
    )

    try:
        # The named flags are shorthands for the same fields `--set` reaches, so they go
        # through one map. An explicit `--set` wins over its shorthand.
        overrides: dict[str, object] = {
            "max_duration_seconds": max_seconds,
            "min_confidence": min_confidence,
            "detection_confidence": detection_confidence,
            "detection_batch_size": detection_batch_size,
            "action_batch_size": action_batch_size,
            "roi": roi,
            "tracker": tracker,
        }
        overrides.update(parse_overrides(set_param or []))
        params = params_for_preset(preset, **overrides)
    except ValueError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from None

    from khoroos.pipeline.runner import AnalysisRunner

    try:
        selected = settings.resolved_devices()
    except ValueError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from None

    if len(selected) > 1:
        typer.echo(
            "Batches are split across these devices, so --detection-batch-size and "
            "--action-batch-size are totals."
        )

    failed: list[Path] = []
    # One runner for every video, so the models load once.
    with AnalysisRunner(settings=settings) as analysis_runner:
        for number, path in enumerate(videos, start=1):
            count = f" ({number} of {len(videos)})" if len(videos) > 1 else ""
            typer.echo(f"Analysing {path}{count} [{preset}] on {', '.join(selected)}")
            destination = output if len(videos) == 1 else output / path.stem
            try:
                artifacts = _analyze_one(analysis_runner, path, destination, params, overlay)
            except Exception as exc:
                if len(videos) == 1:
                    raise
                # One unreadable recording should not stop a folder's worth of analyses.
                logging.getLogger(__name__).debug("Analysis of %s failed", path, exc_info=True)
                typer.secho(f"  Failed: {exc}", fg=typer.colors.RED, err=True)
                failed.append(path)
                continue
            _print_summary(artifacts.result)
            typer.echo("\nWrote:")
            for name, written in artifacts.paths.items():
                typer.echo(f"  {name:12s} {written}")
            typer.echo("")

    if failed:
        typer.secho(
            f"{len(failed)} of {len(videos)} videos failed: " + ", ".join(str(p) for p in failed),
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)


def _analyze_one(analysis_runner, video: Path, output: Path, params, overlay: bool):
    with typer.progressbar(length=1000, label="starting") as bar:
        position = 0

        def on_progress(event) -> None:
            # The bar never moves backwards: stage weights are approximate, and a bar that
            # retreats reads as a bug during a run that already takes minutes.
            nonlocal position
            target = min(int(event.progress * 1000), 1000)
            step = max(target - position, 0)
            position += step
            bar.label = event.stage
            bar.update(step)

        return analysis_runner.run(
            video,
            output_dir=output,
            params=params,
            render_overlay=overlay,
            on_progress=on_progress,
        )


def _print_summary(result) -> None:
    metrics = result.metrics
    budget = metrics.get("time_budget", {})
    population = metrics.get("population", {})

    typer.echo("")
    typer.secho("Summary", bold=True)
    typer.echo(f"  video            {result.video.filename} ({result.video.duration_seconds:.1f}s)")
    typer.echo(f"  runtime          {result.runtime_seconds:.1f}s")
    typer.echo(f"  birds tracked    {len(result.tracks)}")
    typer.echo(f"  mean in frame    {population.get('mean', 0)}")
    typer.echo(f"  clips classified {len(result.predictions)}")
    typer.echo(f"  observed         {budget.get('total_bird_seconds', 0):.0f} bird-seconds")

    by_class = budget.get("by_class", {})
    if by_class:
        typer.echo("\n  Time budget:")
        for label, values in list(by_class.items())[:8]:
            bar = "█" * int(values["share"] * 30)
            typer.echo(f"    {label:18s} {values['share']:6.1%} {bar}")

    summary = result.summary
    if "detections_in_region" in summary:
        typer.echo(
            f"  region           {summary['detections_in_region']} detections inside, "
            f"{summary['detections_outside_region']} outside ignored"
        )
    if summary.get("lost_tracks"):
        typer.echo(
            f"  tracks lost      {summary['lost_tracks']} (a bird that reappears gets a new ID)"
        )
    for warning in result.warnings:
        typer.secho(f"  [warning] {warning}", fg=typer.colors.MAGENTA)


@app.command()
def ui(
    host: Annotated[str | None, typer.Option("--host", help="Bind address.")] = None,
    port: Annotated[int | None, typer.Option("--port", help="Port to listen on.")] = None,
    no_browser: Annotated[
        bool, typer.Option("--no-browser", help="Do not open a browser.")
    ] = False,
    device: Annotated[
        str | None,
        typer.Option(
            "--device",
            help="cuda, cpu, mps, auto, all, or a list like cuda:0,cuda:1 to split the "
            "work across several GPUs.",
        ),
    ] = None,
    action_model: ActionModelOption = None,
    action_format: ActionFormatOption = None,
    detector_model: DetectorModelOption = None,
    detector_format: DetectorFormatOption = None,
    decode_device: DecodeDeviceOption = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Launch the web interface."""
    _setup_logging(verbose)

    settings = _runtime_settings(
        device=device,
        host=host,
        port=port,
        action_model=action_model,
        action_format=action_format,
        detector_model=detector_model,
        detector_format=detector_format,
        decode_device=decode_device,
    )

    try:
        import uvicorn
    except ImportError:
        typer.secho(
            "The web interface needs extra dependencies. Install them with:\n"
            "  pip install 'khoroos[web]'",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1) from None

    from khoroos.web.app import create_app

    if settings.host not in ("127.0.0.1", "localhost", "::1"):
        typer.secho(
            f"Serving on {settings.host} exposes Khoroos to your network. It has no "
            f"authentication — only do this on a trusted network.",
            fg=typer.colors.YELLOW,
        )

    url = f"http://{settings.host}:{settings.port}"
    typer.secho(f"Khoroos UI: {url}", fg=typer.colors.GREEN, bold=True)

    if not no_browser:
        import threading
        import webbrowser

        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    web_app = create_app(settings)
    uvicorn.run(web_app, host=settings.host, port=settings.port, log_level="info")


@models_app.command("status")
def models_status() -> None:
    """Show where model checkpoints will be loaded from."""
    from khoroos.models.registry import checkpoint_status

    _print_checkpoints(checkpoint_status(get_settings()))


@models_app.command("list")
def models_list() -> None:
    """List the published detectors and action models and the formats each provides."""
    from khoroos.models.registry import checkpoint_status, weight_format

    settings = get_settings()
    status = checkpoint_status(settings)
    sections = (
        ("Detectors", "detector", DETECTOR_MODELS),
        ("Action models", "action", ACTION_MODELS),
    )
    for title, kind, models in sections:
        typer.secho(f"{title}\n", bold=True, underline=True)
        for name, info in models.items():
            selected = name == status[kind].get("model")
            typer.secho(f"{name}{'  (selected)' if selected else ''}", bold=True)
            typer.echo(f"  {info['description']}")
            typer.echo(f"  repository  {info['repo']}")
            if "ap" in info:
                typer.echo(
                    f"  test AP     {info['ap']:.3f} (AP50 {info['ap50']:.3f}) on a commercial "
                    "house unseen in training"
                )
            if "default_confidence" in info:
                typer.echo(f"  confidence  {info['default_confidence']:.2f} unless set")
            if "macro_f1" in info:
                typer.echo(
                    f"  macro-F1    {info['macro_f1']:.3f} on the test set, "
                    f"{info['unseen_farm_macro_f1']:.3f} on unseen farms"
                )
            choice = settings.with_overrides(**{f"{kind}_model": name, f"{kind}_repo": ""})
            auto = weight_format(kind, choice)
            formats = [f"{fmt} (auto here)" if fmt == auto else fmt for fmt in info["formats"]]
            typer.echo(f"  formats     {', '.join(formats)}")
        typer.echo("")
    typer.echo(
        "Select with KHOROOS_DETECTOR_MODEL / KHOROOS_DETECTOR_FORMAT and "
        "KHOROOS_ACTION_MODEL / KHOROOS_ACTION_FORMAT, or the matching --detector-model, "
        "--detector-format, --action-model and --action-format options."
    )


def _download_formats(kind: str, settings, fmt: str | None) -> list[str | None]:
    """Formats to fetch: the selected one, or with ``all`` every format the source offers."""
    if fmt != "all":
        return [None]
    files = DETECTOR_FORMAT_FILES if kind == "detector" else ACTION_FORMAT_FILES
    models = DETECTOR_MODELS if kind == "detector" else ACTION_MODELS
    custom = (
        getattr(settings, f"{kind}_repo") is not None
        or getattr(settings, f"{kind}_path") is not None
    )
    if custom:
        return list(files)
    return list(models[getattr(settings, f"{kind}_model")]["formats"])


@models_app.command("download")
def models_download(
    action_model: ActionModelOption = None,
    action_format: Annotated[
        str | None,
        typer.Option(
            "--action-format",
            help=f"Action weight format: auto, all, {', '.join(ACTION_FORMAT_FILES)}.",
        ),
    ] = None,
    detector_model: DetectorModelOption = None,
    detector_format: Annotated[
        str | None,
        typer.Option(
            "--detector-format",
            help=f"Detector weight format: auto, all, {', '.join(DETECTOR_FORMAT_FILES)}.",
        ),
    ] = None,
    device: Annotated[
        str | None, typer.Option("--device", help="Device that auto chooses a format for.")
    ] = None,
) -> None:
    """Download model checkpoints so later runs work offline.

    Only the selected formats are downloaded; pass --detector-format all or
    --action-format all for every one.
    """
    from khoroos.models.registry import CheckpointNotFoundError, resolve_checkpoint

    settings = _runtime_settings(
        device=device,
        action_model=action_model,
        action_format=None if action_format == "all" else action_format,
        detector_model=detector_model,
        detector_format=None if detector_format == "all" else detector_format,
    )
    targets = [
        ("detector", fmt) for fmt in _download_formats("detector", settings, detector_format)
    ] + [("action", fmt) for fmt in _download_formats("action", settings, action_format)]

    failed = False
    for kind, fmt in targets:
        label = f"{kind} ({fmt})" if fmt else kind
        typer.echo(f"Resolving {label}...")
        try:
            path = resolve_checkpoint(kind, settings=settings, allow_download=True, fmt=fmt)
        except CheckpointNotFoundError as exc:
            failed = True
            typer.secho(f"  {label}: {exc}", fg=typer.colors.RED, err=True)
        else:
            typer.secho(f"  {label}: {path}", fg=typer.colors.GREEN)
    if failed:
        raise typer.Exit(1)


@app.command()
def info(
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Show presets, behaviours and checkpoint status.

    The same description the web UI builds its controls from.
    """
    from khoroos.environment import describe_environment

    env = describe_environment(get_settings())

    if as_json:
        typer.echo(json.dumps(env, indent=2))
        return

    typer.secho(f"Khoroos {env['version']}", bold=True)
    typer.echo(f"  device      {env['device']}")
    typer.echo(f"  configured  {env['default_device']}")
    typer.echo(f"  cache       {env['cache_dir']}")

    typer.echo("\n  Presets:")
    for name, values in env["presets"].items():
        default = " (default)" if name == env["default_preset"] else ""
        summary = " ".join(f"{k}={v}" for k, v in values.items())
        typer.echo(f"    {name:10s}{default:10s} {summary}")

    typer.echo("\n  Behaviours:")
    for group, members in env["behaviour_groups"].items():
        typer.echo(f"    {group:12s} {', '.join(members)}")

    typer.echo("\n  Trackers:")
    for choice in env["trackers"]:
        default = " (default)" if choice["id"] == env["default_tracker"] else ""
        typer.echo(f"    {choice['id']:10s}{default:10s} {choice['description']}")

    typer.echo("\n  Models:")
    _print_checkpoints(env["models"])


def _print_checkpoints(models: dict) -> None:
    for kind, details in models.items():
        choice = ""
        if details.get("format"):
            choice = f" [{details.get('model') or 'custom'}, {details['format']}]"
        if details["available"]:
            typer.secho(f"    {kind:9s} ✓ {details['path']}{choice}", fg=typer.colors.GREEN)
        else:
            typer.secho(
                f"    {kind:9s} ✗ not found locally (would download {details['hub_repo']}){choice}",
                fg=typer.colors.YELLOW,
            )


@app.command()
def version() -> None:
    """Print the installed version."""
    from khoroos import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
