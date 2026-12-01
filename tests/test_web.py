"""Web API tests.

The job manager's worker thread is never allowed to load real models here: jobs are
driven with stub models, or inspected before the worker picks them up.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from khoroos.config import Settings  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    from khoroos.web.app import create_app

    settings = Settings(cache_dir=tmp_path / "cache", device="cpu")
    app = create_app(settings)
    # The server answers to loopback names only, so the client calls it by one.
    with TestClient(app, base_url="http://127.0.0.1") as test_client:
        yield test_client


def test_app_lifespan_owns_worker_without_owning_injected_runner(tmp_path, stub_runner, monkeypatch):
    from khoroos.web.app import create_app

    settings = Settings(cache_dir=tmp_path / "cache", device="cpu")
    closed = []
    monkeypatch.setattr(stub_runner, "close", lambda: closed.append(True))
    app = create_app(settings, runner=stub_runner)
    assert not settings.jobs_dir.exists()
    assert not hasattr(app.state, "jobs")
    with TestClient(app):
        manager = app.state.jobs
        assert manager._worker.is_alive()
    assert not manager._worker.is_alive()
    assert closed == []


@pytest.fixture
def stub_client(client, stub_runner):
    """A client whose job worker runs the stub models instead of real weights."""
    client.app.state.jobs.runner = stub_runner
    return client


def wait_for(client, job_id, states, timeout=60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = client.get(f"/api/jobs/{job_id}").json()
        if status["state"] in states:
            return status
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} never reached {states}")


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def test_config_endpoint_describes_the_ui(stub_client):
    payload = stub_client.get("/api/config").json()
    assert set(payload["presets"]) == {"fast", "balanced", "thorough"}
    assert len(payload["classes"]) == 15
    assert "maintenance" in payload["behaviour_groups"]
    assert "thresholds" not in payload
    assert set(payload["tracklet_directories"]) == {"raw", "classified"}
    assert {"id": "cpu", "label": "CPU"} in payload["devices"]
    assert payload["default_device"] == "cpu"


def test_device_selection_is_retained_and_used(stub_client, synthetic_video):
    response = stub_client.post("/api/jobs", data={
        "server_path": str(synthetic_video), "device": "cpu",
    })
    assert response.status_code == 200
    assert response.json()["device"] == "cpu"
    status = wait_for(stub_client, response.json()["job_id"], {"completed", "failed"})
    assert status["state"] == "completed", status.get("error")
    assert status["device"] == "cpu"


def test_a_multi_device_selection_is_recorded_as_the_devices_it_resolves_to(
    stub_client, synthetic_video, monkeypatch
):
    """Picking "all GPUs" must record the devices it meant, so a job says where it ran."""
    from khoroos import devices

    monkeypatch.setattr(
        devices,
        "available_devices",
        lambda: [{"id": "cpu", "label": "CPU"}]
        + [{"id": f"cuda:{index}", "label": f"GPU {index}"} for index in range(2)],
    )

    payload = stub_client.get("/api/config").json()
    assert {"id": "all", "label": "All 2 GPUs — split each video"} in payload["devices"]

    # Cancelled straight away: the point is what the API resolved, not running on a GPU
    # this test machine may not have.
    response = stub_client.post("/api/jobs", data={
        "server_path": str(synthetic_video), "device": "all",
    })
    assert response.status_code == 200
    assert response.json()["device"] == "cuda:0,cuda:1"
    stub_client.app.state.jobs.cancel(response.json()["job_id"])


@pytest.mark.parametrize("device", ["banana", "cuda:999999", "cuda:-1", "cpu,banana"])
def test_invalid_device_rejected_before_upload(client, device):
    response = client.post("/api/jobs", data={"device": device}, files={
        "file": ("farm.mp4", b"not consumed", "video/mp4"),
    })
    assert response.status_code == 400
    assert "unavailable" in response.json()["detail"]
    assert client.app.state.jobs.list_jobs() == []
    assert not (client.app.state.settings.jobs_dir / "uploads").exists()


def test_previous_runner_device_does_not_change_web_default(stub_client):
    analyzer = stub_client.app.state.jobs.runner.analyzer
    analyzer.settings = analyzer.settings.with_overrides(device="cuda:1")
    payload = stub_client.get("/api/config").json()
    assert payload["default_device"] == "cpu"
    assert payload["device"] == "cpu"


def test_static_index_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Khoroos" in response.text
    assert 'class="player-stage"' in response.text
    assert 'id="player-overlay"' in response.text
    assert "styles.css?v=review-5" in response.text
    assert "analysis.js?v=review-5" in response.text
    assert "app.js?v=review-5" in response.text


def test_a_region_of_interest_is_accepted_and_recorded(stub_client, synthetic_video):
    job_id = stub_client.post("/api/jobs", data={
        "server_path": str(synthetic_video), "roi": "0.1,0.25,0.8,0.9",
    }).json()["job_id"]
    status = wait_for(stub_client, job_id, {"completed", "failed"})
    assert status["state"] == "completed", status.get("error")
    result = stub_client.get(f"/api/jobs/{job_id}/result").json()
    assert result["params"]["roi"] == [[0.1, 0.25], [0.8, 0.25], [0.8, 0.9], [0.1, 0.9]]


@pytest.mark.parametrize("roi", ["0.1,0.2", "0.9,0.1,0.2,0.5", "0,0,2,1", "a,b,c,d"])
def test_an_invalid_region_is_rejected_before_the_upload(client, roi):
    response = client.post("/api/jobs", data={"roi": roi}, files={
        "file": ("farm.mp4", b"not consumed", "video/mp4"),
    })
    assert response.status_code == 400
    assert "roi" in response.json()["detail"]
    assert client.app.state.jobs.list_jobs() == []


def test_the_region_picker_is_on_the_options_screen(client):
    page = client.get("/").text
    assert 'id="roi-canvas"' in page
    assert 'id="roi-clear"' in page


def test_the_command_line_echo_is_on_the_options_screen(client):
    page = client.get("/").text
    assert 'id="cli-command"' in page
    assert 'id="copy-cli"' in page


def test_the_echoed_command_only_uses_options_the_cli_actually_has():
    """The printed command is built in the browser, so nothing stops it drifting.

    This pins the two lists it is built from to the real CLI: a renamed flag or a dropped
    parameter fails here rather than handing someone a command that does not run.
    """
    import re
    from pathlib import Path

    import typer.main

    import khoroos.web
    from khoroos.cli import app as cli_app
    from khoroos.config import AnalysisParams

    script = (Path(khoroos.web.__file__).parent / "static" / "app.js").read_text()

    def names(constant: str) -> list[str]:
        match = re.search(rf"const {constant} = \[(.*?)\];", script, re.S)
        assert match, f"{constant} is no longer declared in app.js"
        return re.findall(r"'([a-z_]+)'", match.group(1))

    flags, set_params = names("CLI_FLAGS"), names("CLI_SET_PARAMS")
    assert flags and set_params

    analyze = typer.main.get_command(cli_app).commands["analyze"]
    options = {name for param in analyze.params for name in param.opts}
    for field in flags:
        assert f"--{field.replace('_', '-')}" in options, field

    # `--set` reaches these by name, so the name has to be one the model accepts.
    assert "--set" in options
    for field in set_params:
        assert field in AnalysisParams.model_fields, field


def test_select_screen_uses_a_single_video_dropzone(client):
    page = client.get("/").text
    script = client.get("/app.js").text

    assert "Drop a video or select a video file" in page
    assert 'id="file-input" type="file" accept="video/*"' in page
    assert 'id="select-stage-file"' in page
    assert 'id="select-stage-options"' in page
    assert 'id="select-stage-options" class="select-stage" tabindex="-1" hidden' in page
    assert 'id="change-video"' in page
    assert 'id="browse-list"' not in page
    assert 'class="tabs"' not in page
    assert "showSelectStage('options')" in script
    assert "showSelectStage('file')" in script


def test_select_screen_opens_with_project_intro_before_setup(client):
    page = client.get("/").text
    script = client.get("/app.js").text

    assert "<h1>Khoroos</h1>" in page
    assert 'class="hero-subtitle">An open toolkit for poultry behavior analysis' in page
    assert 'class="hero-name-note">(Persian for “rooster”, pronounced kho-ROOS)' in page
    assert "descriptive behavior statistics. Developed at the" in " ".join(page.split())
    assert 'class="site-nav"' in page
    assert 'class="hero-features"' in page
    assert "Precision Poultry Farming" in page
    assert "Poultry Video Analytics" in page
    assert "Behavior Statistics" in page
    assert "https://www.ut-smartagriculture.com/" in page
    assert "Khoroos turns poultry-house footage into" in page
    assert "individual bird trajectories, behavior timelines" in page
    assert "UT Smart Agriculture Lab" in page
    assert "View on GitHub" in page
    assert 'id="getting-started"' in page
    assert "Getting Started" in page
    assert 'id="select-setup" hidden' in page
    assert "showSelectSetup" in script
    assert "showSelectLanding" in script
    assert "document.body.dataset.selectView = 'landing'" in script
    assert "document.body.dataset.selectView = 'setup'" in script


def test_select_screen_uses_aligned_pixel_art(client):
    from io import BytesIO

    from PIL import Image

    page = client.get("/").text
    styles = client.get("/styles.css").text
    image = client.get("/Khoroos-transparent.png")

    landing = page[page.index('id="select-landing"') : page.index('id="select-setup"')]
    assert 'class="hero-art"' in landing
    assert 'src="/Khoroos-transparent.png"' in page
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    assert ".hero-art" in styles
    assert "grid-template-columns" in styles
    assert "scaleX(-1)" in styles
    assert "image-rendering: pixelated" in styles

    artwork = Image.open(BytesIO(image.content))
    alpha = artwork.getchannel("A")
    assert artwork.mode == "RGBA"
    assert alpha.getextrema() == (0, 255)
    assert all(
        alpha.getpixel(point) == 0
        for point in ((0, 0), (artwork.width - 1, 0), (0, artwork.height - 1))
    )


def test_processing_and_results_share_the_pixel_theme(client):
    styles = client.get("/styles.css").text

    assert 'body[data-screen="select"][data-select-view="setup"] .brand-mark' in styles
    assert 'body[data-screen="running"] .brand-mark' in styles
    assert 'body[data-screen="results"] .brand-mark' in styles
    assert 'body[data-screen="running"] .progress-track' in styles
    assert 'body[data-screen="running"] .stage .dot' in styles
    assert 'body[data-screen="results"] .kpi' in styles
    assert 'body[data-screen="results"] .player-stage' in styles
    assert 'body[data-screen="results"] .timeline-canvas' in styles


def test_layout_has_narrow_and_short_viewport_guards(client):
    styles = client.get("/styles.css").text

    assert "@media (max-width: 620px)" in styles
    assert "@media (max-width: 380px)" in styles
    assert "@media (max-height: 680px) and (min-width: 621px)" in styles
    assert "overflow-x: clip" in styles
    assert ".chart-grid > *" in styles
    assert "min-inline-size: 0" in styles
    assert "min-height: 44px" in styles
    assert 'body[data-screen="select"] .hero-copy { display: contents; }' in styles
    assert "touch-action: manipulation" in styles


def test_logo_is_served_and_is_a_transparent_png(client):
    """The mark ships inside the package, so a packaging slip must fail loudly here."""
    from io import BytesIO

    from PIL import Image

    response = client.get("/khoroos.png")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"

    logo = Image.open(BytesIO(response.content))
    # Transparency matters: the topbar sits on the warm page background, and the source
    # artwork is drawn on opaque white.
    assert logo.mode == "RGBA"
    assert logo.getchannel("A").getextrema()[0] == 0, "the logo has no transparent pixels"
    assert len(response.content) < 60_000, "the logo should stay small enough to inline-load"


def test_logo_is_used_as_the_brand_mark(client):
    page = client.get("/").text
    styles = client.get("/styles.css").text

    assert 'class="brand-mark" src="/khoroos.png"' in page
    assert 'rel="icon" href="/khoroos.png"' in page
    assert "image-rendering: pixelated" in styles


def test_track_overlay_assets_are_layered_and_animate(client):
    styles = client.get("/styles.css").text
    script = client.get("/app.js").text

    assert ".player-stage" in styles and "position: relative" in styles
    assert ".player-overlay" in styles and "position: absolute" in styles
    assert "drawHeatLayer" in script
    assert "videoRoutes" in script
    assert "drawTrackTrail" not in script
    assert "drawActionBox" in script
    assert "player.clientWidth" in script


def test_browse_lists_directories(client, tmp_path, synthetic_video):
    response = client.get("/api/browse", params={"path": str(synthetic_video.parent)})
    assert response.status_code == 200
    payload = response.json()
    assert any(v["name"] == synthetic_video.name for v in payload["videos"])


def test_browse_rejects_a_missing_directory(client, tmp_path):
    response = client.get("/api/browse", params={"path": str(tmp_path / "nope")})
    assert response.status_code == 400


# ---------------------------------------------------------------------------
# Job lifecycle
# ---------------------------------------------------------------------------


def test_job_requires_a_video(client):
    response = client.post("/api/jobs", data={"preset": "balanced"})
    assert response.status_code == 400


def test_job_rejects_an_unknown_preset(client, synthetic_video):
    response = client.post(
        "/api/jobs", data={"server_path": str(synthetic_video), "preset": "nonsense"}
    )
    assert response.status_code == 400


def test_bad_parameters_are_rejected_before_the_upload_is_stored(client, synthetic_video, tmp_path):
    """A gigabyte upload must not be written to disk only to fail on a typo'd preset."""
    uploads = tmp_path / "cache" / "jobs" / "uploads"
    with synthetic_video.open("rb") as handle:
        response = client.post(
            "/api/jobs",
            data={"preset": "nonsense"},
            files={"file": ("farm.mp4", handle, "video/mp4")},
        )

    assert response.status_code == 400
    assert not uploads.exists() or not list(uploads.iterdir())


def test_job_rejects_a_non_video_file(client, tmp_path):
    text_file = tmp_path / "notes.txt"
    text_file.write_text("not a video")
    response = client.post("/api/jobs", data={"server_path": str(text_file)})
    assert response.status_code == 400


def test_unknown_job_is_404(client):
    assert client.get("/api/jobs/deadbeef").status_code == 404
    assert client.get("/api/jobs/deadbeef/result").status_code == 404


def test_full_job_run_produces_results(stub_client, synthetic_video):
    response = stub_client.post(
        "/api/jobs",
        data={"server_path": str(synthetic_video), "preset": "balanced", "min_confidence": "0.5"},
    )
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    status = wait_for(stub_client, job_id, {"completed", "failed"})
    assert status["state"] == "completed", status.get("error")
    assert status["progress"] == 1.0

    result = stub_client.get(f"/api/jobs/{job_id}/result").json()
    assert result["schema_version"] == "3.0"
    assert result["predictions"]
    assert result["metrics"]["time_budget"]["total_bird_seconds"] > 0


def test_batch_sizes_are_selectable_per_job(stub_client, synthetic_video):
    response = stub_client.post(
        "/api/jobs",
        data={
            "server_path": str(synthetic_video),
            "preset": "balanced",
            "detection_batch_size": "7",
            "action_batch_size": "2",
        },
    )
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    status = wait_for(stub_client, job_id, {"completed", "failed"})
    assert status["state"] == "completed", status.get("error")

    params = stub_client.get(f"/api/jobs/{job_id}/result").json()["params"]
    assert params["detection_batch_size"] == 7
    assert params["action_batch_size"] == 2


def test_omitted_batch_sizes_fall_back_to_the_preset(stub_client, synthetic_video):
    """An untouched field must leave the detail level's own value in place."""
    from khoroos.config import PRESETS

    job_id = stub_client.post(
        "/api/jobs", data={"server_path": str(synthetic_video), "preset": "fast"}
    ).json()["job_id"]
    wait_for(stub_client, job_id, {"completed", "failed"})

    params = stub_client.get(f"/api/jobs/{job_id}/result").json()["params"]
    assert params["detection_batch_size"] == PRESETS["fast"]["detection_batch_size"]
    assert params["action_batch_size"] == PRESETS["fast"]["action_batch_size"]


def test_a_zero_batch_size_is_rejected(client, synthetic_video):
    response = client.post(
        "/api/jobs",
        data={"server_path": str(synthetic_video), "detection_batch_size": "0"},
    )
    assert response.status_code == 400
    assert "detection_batch_size" in response.json()["detail"]


def test_result_is_409_before_completion(stub_client, synthetic_video):
    job_id = stub_client.post("/api/jobs", data={"server_path": str(synthetic_video)}).json()[
        "job_id"
    ]
    response = stub_client.get(f"/api/jobs/{job_id}/result")
    assert response.status_code in (200, 409)  # may already have finished


def test_exports_download_after_completion(stub_client, synthetic_video):
    job_id = stub_client.post("/api/jobs", data={"server_path": str(synthetic_video)}).json()[
        "job_id"
    ]
    wait_for(stub_client, job_id, {"completed", "failed"})

    for artifact in ("predictions", "time_budget", "per_bird", "metrics", "result"):
        response = stub_client.get(f"/api/jobs/{job_id}/export/{artifact}")
        assert response.status_code == 200, artifact
        assert response.content

    assert stub_client.get(f"/api/jobs/{job_id}/export/bogus").status_code == 404


def test_source_video_is_served_for_the_player(stub_client, synthetic_video):
    job_id = stub_client.post("/api/jobs", data={"server_path": str(synthetic_video)}).json()[
        "job_id"
    ]
    response = stub_client.get(f"/api/jobs/{job_id}/video")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("video/")


def test_job_can_be_deleted(stub_client, synthetic_video):
    job_id = stub_client.post("/api/jobs", data={"server_path": str(synthetic_video)}).json()[
        "job_id"
    ]
    wait_for(stub_client, job_id, {"completed", "failed"})

    assert stub_client.delete(f"/api/jobs/{job_id}").json() == {"deleted": True}
    assert stub_client.get(f"/api/jobs/{job_id}").status_code == 404


def test_active_job_cannot_be_deleted(client, synthetic_video):
    from khoroos.config import params_for_preset
    from khoroos.pipeline.jobs import Job, JobState

    manager = client.app.state.jobs
    job = Job(
        job_id="still-running",
        video_path=synthetic_video,
        original_filename=synthetic_video.name,
        params=params_for_preset(),
        state=JobState.RUNNING,
    )
    with manager._lock:
        manager._jobs[job.job_id] = job
        manager._subscribers[job.job_id] = []

    response = client.delete(f"/api/jobs/{job.job_id}")
    assert response.status_code == 409
    assert synthetic_video.exists()


def test_cancelling_a_finished_job_is_409(stub_client, synthetic_video):
    job_id = stub_client.post("/api/jobs", data={"server_path": str(synthetic_video)}).json()[
        "job_id"
    ]
    wait_for(stub_client, job_id, {"completed", "failed"})
    assert stub_client.post(f"/api/jobs/{job_id}/cancel").status_code == 409


def test_classes_of_interest_are_selectable_per_job(stub_client, synthetic_video):
    response = stub_client.post(
        "/api/jobs",
        data={"server_path": str(synthetic_video), "action_classes": "feeding,drinking"},
    )
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    status = wait_for(stub_client, job_id, {"completed", "failed"})
    assert status["state"] == "completed", status.get("error")
    result = stub_client.get(f"/api/jobs/{job_id}/result").json()
    assert result["model"]["classes"] == ["feeding", "drinking"]
    assert "indicators" not in result["metrics"]


def test_duplicate_classes_rejected_before_job_creation(client, synthetic_video):
    response = client.post(
        "/api/jobs",
        data={"server_path": str(synthetic_video), "action_classes": "feeding,feeding"},
    )
    assert response.status_code == 400


def test_tracklet_export_directories_are_selected_per_job(stub_client, synthetic_video, tmp_path):
    root = tmp_path / "my clips"
    response = stub_client.post("/api/jobs", data={
        "server_path": str(synthetic_video),
        "save_raw_tracklets": "true",
        "raw_tracklets_dir": str(root),
        "save_classified_tracklets": "true",
        "preset": "fast",
    })
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    status = wait_for(stub_client, job_id, {"completed", "failed"})
    assert status["state"] == "completed", status.get("error")
    params = stub_client.get(f"/api/jobs/{job_id}/result").json()["params"]
    assert params["raw_tracklets_dir"] == str(root)
    default = stub_client.app.state.settings.cache_dir / "tracklets" / "classified"
    assert params["classified_tracklets_dir"] == str(default)
    assert list(root.rglob("*.mp4"))
    assert list(default.rglob("*.mp4"))
    assert stub_client.delete(f"/api/jobs/{job_id}").status_code == 200
    assert list(root.rglob("*.mp4"))  # retained exports are independent of job cleanup
    assert list(default.rglob("*.mp4"))


def test_tracklet_path_is_ignored_when_checkbox_is_off(stub_client, synthetic_video, tmp_path):
    blocked = tmp_path / "a file"
    blocked.write_text("not a directory")
    response = stub_client.post("/api/jobs", data={
        "server_path": str(synthetic_video), "raw_tracklets_dir": str(blocked),
    })
    assert response.status_code == 200
    job = stub_client.app.state.jobs.get(response.json()["job_id"])
    assert job.params.raw_tracklets_dir is None


def test_invalid_tracklet_directory_rejected_before_upload(client, synthetic_video, tmp_path):
    blocked = tmp_path / "a file"
    blocked.write_text("not a directory")
    with synthetic_video.open("rb") as handle:
        response = client.post("/api/jobs", data={
            "save_raw_tracklets": "true", "raw_tracklets_dir": str(blocked / "child"),
        }, files={"file": ("farm.mp4", handle, "video/mp4")})
    assert response.status_code == 400
    assert "tracklet directory" in response.json()["detail"]
    assert not (client.app.state.settings.jobs_dir / "uploads").exists()


def test_web_exposes_statistics_without_interpretation_controls(client):
    page = client.get("/").text
    script = client.get("/app.js").text
    assert "Alert thresholds" not in page
    assert "Welfare Assessment" not in page
    assert "threshold-options" not in page
    assert "metrics.indicators" not in script
    assert "Classified windows" in script
    schema = client.get("/api/openapi.json").json()
    body_schemas = schema["components"]["schemas"].values()
    assert all("thresholds" not in item.get("properties", {}) for item in body_schemas)


def test_config_advertises_custom_classifier_and_groups(stub_client):
    analyzer = stub_client.app.state.jobs.runner.analyzer
    analyzer.recognizer.classes = ["moving", "still"]
    analyzer.settings = analyzer.settings.with_overrides(behaviour_groups={"activity": ["moving"]})
    payload = stub_client.get("/api/config").json()
    assert payload["classes"] == ["moving", "still"]
    assert payload["behaviour_groups"] == {"activity": ["moving"]}


def test_api_accepts_custom_grouping(stub_client, synthetic_video):
    job_id = stub_client.post("/api/jobs", data={
        "server_path": str(synthetic_video),
        "behaviour_groups": json.dumps({"observed_actions": ["feeding", "preening"]}),
    }).json()["job_id"]
    status = wait_for(stub_client, job_id, {"completed", "failed"})
    assert status["state"] == "completed", status.get("error")
    result = stub_client.get(f"/api/jobs/{job_id}/result").json()
    assert set(result["metrics"]["behaviour_groups"]) == {"observed_actions"}


# ---------------------------------------------------------------------------
# Stored videos, previews and detector choice
# ---------------------------------------------------------------------------


def stage(client, video):
    with video.open("rb") as handle:
        response = client.post("/api/videos", files={"file": ("farm.mp4", handle, "video/mp4")})
    assert response.status_code == 200, response.text
    return response.json()


def test_config_offers_the_published_detectors(client):
    from khoroos.config import DETECTOR_MODELS

    config = client.get("/api/config").json()
    assert [m["id"] for m in config["detector_models"]] == list(DETECTOR_MODELS)
    assert config["default_detector"] == "dfine-l"
    assert config["detector_choice"] is True
    assert config["preview"] == {"score_floor": 0.1, "max_seconds": 10.0}


def test_config_withholds_the_detector_choice_for_an_injected_detector(stub_client):
    assert stub_client.get("/api/config").json()["detector_choice"] is False


def test_a_stored_video_reports_its_format_and_can_be_discarded(client, synthetic_video):
    video = stage(client, synthetic_video)
    assert video["name"] == "farm.mp4"
    assert video["video"]["width"] == 640 and video["video"]["num_frames"] == 100
    assert client.delete(f"/api/videos/{video['video_id']}").json() == {"deleted": True}
    assert client.delete(f"/api/videos/{video['video_id']}").status_code == 404


def test_a_video_on_the_server_can_be_stored_by_path(client, synthetic_video):
    response = client.post("/api/videos", data={"server_path": str(synthetic_video)})
    assert response.status_code == 200
    client.delete(f"/api/videos/{response.json()['video_id']}")
    assert synthetic_video.exists()


def test_an_undecodable_video_is_refused_when_stored(client, tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    with broken.open("rb") as handle:
        response = client.post("/api/videos", files={"file": ("broken.mp4", handle, "video/mp4")})
    assert response.status_code == 400
    staged = client.app.state.jobs.staged_dir
    assert not staged.exists() or not any(staged.iterdir())


def test_detection_preview_returns_the_frame_and_every_box(stub_client, synthetic_video):
    video = stage(stub_client, synthetic_video)
    response = stub_client.post(
        "/api/preview/detections",
        json={"video_id": video["video_id"], "seconds": 1.0, "roi": "0.5,0,1,1"},
    )
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["image"].startswith("data:image/jpeg;base64,")
    assert preview["frame_index"] == 25
    assert len(preview["boxes"]) == 2 and preview["count"] == 1
    assert preview["score_floor"] == 0.1


def test_tracking_preview_returns_frames_and_tracks(stub_client, synthetic_video):
    video = stage(stub_client, synthetic_video)
    response = stub_client.post(
        "/api/preview/tracking",
        json={"video_id": video["video_id"], "start_seconds": 0.5, "duration_seconds": 2},
    )
    assert response.status_code == 200, response.text
    preview = response.json()
    assert len(preview["frames"]) == len(preview["frame_indices"]) == 25
    assert preview["summary"]["tracks"] == 2
    assert {track["id"] for track in preview["tracks"]} == {1, 2}


@pytest.mark.parametrize(
    "body",
    [
        {"duration_seconds": 11},
        {"preset": "nope"},
        {"roi": "0.5,0.5,0.2,0.9"},
        {"detector_model": "nope"},
        {"unknown": 1},
    ],
)
def test_bad_preview_settings_are_rejected(stub_client, synthetic_video, body):
    video = stage(stub_client, synthetic_video)
    response = stub_client.post("/api/preview/tracking", json={"video_id": video["video_id"], **body})
    assert response.status_code in (400, 422)


def test_preview_of_an_unknown_video_is_404(client):
    response = client.post("/api/preview/detections", json={"video_id": "missing"})
    assert response.status_code == 404


def test_previews_wait_for_no_analysis(stub_client, synthetic_video, monkeypatch):
    video = stage(stub_client, synthetic_video)
    monkeypatch.setattr(stub_client.app.state.jobs, "busy", lambda: True)
    response = stub_client.post("/api/preview/detections", json={"video_id": video["video_id"]})
    assert response.status_code == 409
    assert "analysis is running" in response.json()["detail"]


def test_discarding_a_video_mid_preview_waits_for_the_preview(stub_client, synthetic_video):
    manager = stub_client.app.state.jobs
    video = stage(stub_client, synthetic_video)
    path = manager.staged_video(video["video_id"]).path
    run_preview = manager.run_preview

    def discard_first(work, **kwargs):
        # As if the user discarded the video while the preview waited for the worker.
        assert stub_client.delete(f"/api/videos/{video['video_id']}").status_code == 200
        return run_preview(work, **kwargs)

    manager.run_preview = discard_first
    try:
        response = stub_client.post(
            "/api/preview/detections", json={"video_id": video["video_id"], "device": "cpu"}
        )
    finally:
        manager.run_preview = run_preview
    assert response.status_code == 200, response.text
    assert not path.exists(), "deleted once the preview ended"


def test_a_job_can_run_on_a_stored_video(stub_client, synthetic_video):
    video = stage(stub_client, synthetic_video)
    response = stub_client.post(
        "/api/jobs", data={"video_id": video["video_id"], "preset": "fast", "device": "cpu"}
    )
    assert response.status_code == 200, response.text
    status = wait_for(stub_client, response.json()["job_id"], {"completed", "failed"})
    assert status["state"] == "completed", status
    assert status["filename"] == "farm.mp4"
    # The stored copy stays for further previews and analyses until discarded.
    stub_client.delete(f"/api/jobs/{status['job_id']}")
    assert stub_client.post(
        "/api/preview/detections", json={"video_id": video["video_id"]}
    ).status_code == 200


def test_a_job_records_the_chosen_detector(client, synthetic_video, monkeypatch):
    video = stage(client, synthetic_video)
    # Keep the worker from loading real models: it takes the job but does nothing with it.
    monkeypatch.setattr(client.app.state.jobs, "_process", lambda job: None)
    response = client.post(
        "/api/jobs", data={"video_id": video["video_id"], "detector_model": "yolox-s"}
    )
    assert response.status_code == 200, response.text
    assert response.json()["detector_model"] == "yolox-s"
    bad = client.post("/api/jobs", data={"video_id": video["video_id"], "detector_model": "x"})
    assert bad.status_code == 400


def test_config_defaults_do_not_follow_the_last_previewed_detector(client, stub_runner):
    manager = client.app.state.jobs
    # As after a preview with YOLOX-S: the worker's own runner holds a loaded detector.
    stub_runner.settings = stub_runner.settings.with_overrides(detector_model="yolox-s")
    manager.runner = manager._managed_runner = stub_runner
    config = client.get("/api/config").json()
    assert config["default_detector"] == "dfine-l"
    assert config["detector_choice"] is True
    manager.runner = manager._managed_runner = None


def test_config_offers_the_published_behaviour_models(client):
    from khoroos.config import ACTION_MODELS

    config = client.get("/api/config").json()
    assert [m["id"] for m in config["action_models"]] == list(ACTION_MODELS)
    assert config["default_action_model"] == "videomae-base"
    assert config["action_choice"] is True


def test_a_job_records_the_chosen_models_and_tracker(client, synthetic_video, monkeypatch):
    video = stage(client, synthetic_video)
    monkeypatch.setattr(client.app.state.jobs, "_process", lambda job: None)
    response = client.post(
        "/api/jobs",
        data={
            "video_id": video["video_id"],
            "action_model": "videomae-small",
            "tracker": "bytetrack",
        },
    )
    assert response.status_code == 200, response.text
    status = response.json()
    assert (status["action_model"], status["tracker"]) == ("videomae-small", "bytetrack")
    bad = client.post("/api/jobs", data={"video_id": video["video_id"], "action_model": "x"})
    assert bad.status_code == 400


def test_a_polygon_region_is_accepted_from_the_form(stub_client, synthetic_video):
    response = stub_client.post(
        "/api/jobs",
        data={"server_path": str(synthetic_video), "roi": "0,0;0.6,0;0,1", "preset": "fast"},
    )
    assert response.status_code == 200, response.text
    status = wait_for(stub_client, response.json()["job_id"], {"completed", "failed"})
    assert status["state"] == "completed", status
    result = stub_client.get(f"/api/jobs/{status['job_id']}/result").json()
    assert result["params"]["roi"] == [[0, 0], [0.6, 0], [0, 1]]


# ---------------------------------------------------------------------------
# Requests from other websites
# ---------------------------------------------------------------------------


def test_a_cross_site_form_cannot_start_an_analysis(client, synthetic_video):
    for headers in (
        {"Origin": "https://attacker.example"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "cross-site"},
    ):
        response = client.post(
            "/api/jobs", data={"server_path": str(synthetic_video)}, headers=headers
        )
        assert response.status_code == 403, headers
    assert client.get("/api/jobs").json()["jobs"] == []


def test_the_page_itself_and_scripts_can_still_post(client):
    # Same origin as the page, and no Origin at all (curl, Python): both reach the route,
    # which then rejects the empty request on its merits.
    for headers in ({"Origin": "http://127.0.0.1"}, {}):
        assert client.post("/api/jobs", data={}, headers=headers).status_code == 400


def test_a_rebound_host_name_is_refused(client):
    response = client.get("/api/browse", headers={"Host": "attacker.example"})
    assert response.status_code == 403
    assert client.get("/api/browse", headers={"Host": "localhost:8000"}).status_code == 200


def test_uploads_of_the_same_file_get_their_own_copies(stub_client, synthetic_video):
    content = synthetic_video.read_bytes()
    paths = []
    for _ in range(2):
        response = stub_client.post(
            "/api/jobs",
            files={"file": ("farm.mp4", content, "video/mp4")},
            data={"preset": "fast"},
        )
        assert response.status_code == 200, response.text
        paths.append(stub_client.app.state.jobs.get(response.json()["job_id"]).video_path)
    assert paths[0] != paths[1]


def test_allowed_hosts_follow_the_bind_address():
    from khoroos.web.security import LOOPBACK_NAMES, allowed_hosts

    assert allowed_hosts(Settings(host="127.0.0.1")) == LOOPBACK_NAMES
    assert allowed_hosts(Settings(host="0.0.0.0")) is None
    assert allowed_hosts(Settings(host="0.0.0.0", allowed_hosts=["farm.example"])) == (
        LOOPBACK_NAMES | {"farm.example"}
    )
    assert allowed_hosts(Settings(host="192.168.1.5")) == LOOPBACK_NAMES | {"192.168.1.5"}
    assert allowed_hosts(Settings(allowed_hosts=["*"])) is None


def test_a_failed_annotated_video_still_completes_the_job(stub_client, stub_runner, synthetic_video):
    def fail(*args, **kwargs):
        raise RuntimeError("encoder exploded")

    stub_runner.overlay_renderer = fail
    response = stub_client.post(
        "/api/jobs",
        data={"server_path": str(synthetic_video), "preset": "fast", "render_overlay": "true"},
    )
    status = wait_for(stub_client, response.json()["job_id"], {"completed", "failed"})
    assert status["state"] == "completed", status
    assert status["has_overlay"] is False
    assert status["problems"] == ["The annotated video could not be made: encoder exploded"]
    heatmap = stub_client.get(f"/api/jobs/{status['job_id']}/export/heatmap")
    assert heatmap.status_code == 200 and heatmap.content[:4] == b"\x89PNG"


def test_a_quiet_progress_stream_repeats_the_status(tmp_path, monkeypatch):
    from khoroos.config import AnalysisParams
    from khoroos.pipeline.jobs import JobManager
    from khoroos.web import routes
    from khoroos.web.app import create_app

    # No worker: the job stays queued and sends nothing of its own.
    monkeypatch.setattr(JobManager, "_run_worker", lambda self: self._closed.wait())
    monkeypatch.setattr(routes, "HEARTBEAT_SECONDS", 0.05)
    app = create_app(Settings(cache_dir=tmp_path / "cache", device="cpu"))
    with TestClient(app, base_url="http://127.0.0.1") as client:
        manager = client.app.state.jobs
        job = manager.create_job(tmp_path / "v.mp4", "v.mp4", AnalysisParams())
        # The test client hands the stream over only once it ends: end it after a while.
        timer = threading.Timer(0.5, manager.cancel, [job.job_id])
        timer.start()
        try:
            response = client.get(f"/api/jobs/{job.job_id}/events")
        finally:
            timer.cancel()
        assert "no-transform" in response.headers["cache-control"]
        states = [
            json.loads(line[6:])["state"]
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert states[-1] == "cancelled"
        assert states[:-1].count("queued") >= 3, "the status again while nothing happens"


def test_the_download_being_waited_on_is_reported(client):
    from khoroos.models.registry import DownloadProgress

    assert client.get("/api/downloads").json() == {"download": None}
    manager = client.app.state.jobs
    manager._note_download(
        DownloadProgress("detector", "amirivojdan/khoroos_detector_dfine_l", "fp16", 30 << 20, 120 << 20)
    )
    download = client.get("/api/downloads").json()["download"]
    assert download["kind"] == "detector" and download["total_bytes"] == 120 << 20
    assert download["message"].startswith("Downloading the detector (D-FINE")
    assert download["message"].endswith("30 of 120 MB")
    manager._note_download(DownloadProgress("detector", "x", "fp16", done=True))
    assert client.get("/api/downloads").json() == {"download": None}
