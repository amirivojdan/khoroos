"""Job deletion and expiry share one lifecycle operation."""

from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue

import pytest

from khoroos.config import AnalysisParams, Settings
from khoroos.pipeline.jobs import JobManager, JobState

_REAL_RUN_WORKER = JobManager._run_worker


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(JobManager, "_run_worker", lambda self: self._closed.wait())
    manager = JobManager(Settings(cache_dir=tmp_path / "cache", device="cpu"))
    yield manager
    manager.close()


def test_active_job_cannot_be_deleted(manager, tmp_path):
    source = tmp_path / "external.mp4"
    source.write_bytes(b"video")
    job = manager.create_job(source, source.name, AnalysisParams())
    with pytest.raises(ValueError, match="Cancel"):
        manager.delete(job.job_id)
    assert manager.get(job.job_id) is job
    manager.cancel(job.job_id)
    assert manager.delete(job.job_id)
    assert source.exists()
    assert not manager.delete(job.job_id)
    # A worker that obtained the job before cancellation must not restart it.
    manager._process(job)
    assert job.state == JobState.CANCELLED


def test_expiry_deletes_managed_uploads_and_artifacts(manager):
    source = manager.settings.jobs_dir / "upload.mp4"
    source.write_bytes(b"video")
    job = manager.create_job(source, source.name, AnalysisParams(), owns_video=True)
    directory = manager.job_dir(job.job_id)
    (directory / "result.json").write_text("{}")
    manager.cancel(job.job_id)
    job.finished_at = 0
    subscription = manager.subscribe(job.job_id)
    assert manager.cleanup_expired() == 1
    assert not source.exists()
    assert not directory.exists()
    assert manager.list_jobs() == []
    manager.unsubscribe(job.job_id, subscription)


def test_concurrent_deletion_has_one_owner(manager, tmp_path):
    job = manager.create_job(tmp_path / "source.mp4", "source.mp4", AnalysisParams())
    manager.cancel(job.job_id)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(manager.delete, [job.job_id, job.job_id]))
    assert sorted(results) == [False, True]


def test_failed_artifact_removal_retains_registry(manager, tmp_path, monkeypatch):
    import shutil

    job = manager.create_job(tmp_path / "source.mp4", "source.mp4", AnalysisParams())
    manager.job_dir(job.job_id)
    manager.cancel(job.job_id)

    def fail(path):
        raise OSError("disk error")

    monkeypatch.setattr(shutil, "rmtree", fail)
    with pytest.raises(OSError):
        manager.delete(job.job_id)
    assert manager.get(job.job_id) is job


def test_recently_finished_old_job_is_retained(manager, tmp_path):
    job = manager.create_job(tmp_path / "source.mp4", "source.mp4", AnalysisParams())
    job.created_at = 0
    manager.cancel(job.job_id)
    assert manager.cleanup_expired() == 0
    assert manager.get(job.job_id) is job


def test_idle_worker_runs_expiry_and_survives_cleanup_failure(manager, monkeypatch):
    attempts = []

    def cleanup():
        attempts.append(True)
        if len(attempts) == 1:
            raise OSError("temporary storage failure")
        return 0

    class IdleQueue(Queue):
        def get(self, *, timeout):
            assert timeout == 60
            if len(attempts) == 1:
                raise Empty
            return None

    monkeypatch.setattr(manager, "cleanup_expired", cleanup)
    monkeypatch.setattr(manager, "_queue", IdleQueue())
    # The fixture suppresses the background thread; run the real loop synchronously.
    _REAL_RUN_WORKER(manager)
    assert len(attempts) == 2


@pytest.mark.parametrize("accelerator", ["mps", "cuda:1"])
def test_jobs_reuse_runner_and_release_models_before_device_switch(
    manager, tmp_path, monkeypatch, accelerator
):
    import weakref
    from contextlib import nullcontext
    from types import SimpleNamespace

    import torch

    from khoroos import devices
    from khoroos.pipeline import runner

    monkeypatch.setattr(devices, "resolve_devices", lambda device: device.split(","))
    released = []
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: released.append("mps"))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append("cuda:1"))
    constructed = []
    references = []

    class RecordingRunner:
        def __init__(self, settings):
            if references:
                assert references[-1]() is None, "Previous models must be released before loading"
            self.settings = settings
            constructed.append(settings.device)
            references.append(weakref.ref(self))

        def run(self, *args, **kwargs):
            return SimpleNamespace(result=None, overlay=None, export_error=None)

    monkeypatch.setattr(runner, "AnalysisRunner", RecordingRunner)
    jobs = [manager.create_job(tmp_path / "video.mp4", "video.mp4", AnalysisParams(), device=device)
            for device in ("cpu", accelerator, accelerator, "cpu")]
    for job in jobs:
        manager._process(job)
        assert job.state == JobState.COMPLETED, job.error
        assert job.status_dict()["device"] == job.device
    assert constructed == ["cpu", accelerator, "cpu"]
    assert released == [accelerator]
    assert manager.settings.device == "cpu"


def test_runner_initialization_failure_finishes_job(manager, tmp_path, monkeypatch):
    from khoroos.pipeline import runner

    def fail(**kwargs):
        raise RuntimeError("initialization failed")

    monkeypatch.setattr(runner, "AnalysisRunner", fail)
    job = manager.create_job(tmp_path / "video.mp4", "video.mp4", AnalysisParams())
    subscription = manager.subscribe(job.job_id)
    manager._process(job)
    assert job.state == JobState.FAILED
    assert job.error == "initialization failed"
    assert job.finished_at is not None
    statuses = []
    while not subscription.empty():
        statuses.append(subscription.get_nowait()["state"])
    assert statuses[-1] == "failed"
    assert manager.runner is None


def test_unavailable_device_at_execution_marks_job_failed(manager, tmp_path, monkeypatch):
    from khoroos import devices

    job = manager.create_job(tmp_path / "video.mp4", "video.mp4", AnalysisParams())

    def unavailable(device):
        raise ValueError("Device became unavailable")

    monkeypatch.setattr(devices, "resolve_devices", unavailable)
    manager._process(job)
    assert job.state == JobState.FAILED
    assert "unavailable" in job.error
    assert manager.runner is None


def test_injected_runner_is_not_replaced_on_device_switch(manager, stub_runner, monkeypatch):
    from khoroos import devices

    monkeypatch.setattr(devices, "resolve_devices", lambda device: device.split(","))
    stub_runner.settings = stub_runner.settings.with_overrides(device="cpu")
    manager.runner = stub_runner
    manager._prepare_runner("cpu")
    with pytest.raises(ValueError, match="injected runner"):
        manager._prepare_runner("mps")
    assert manager.runner is stub_runner


def test_a_multi_device_job_keeps_its_devices_and_releases_every_one(manager, tmp_path, monkeypatch):
    """A job may name several devices; the run splits across them and frees them all."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    import torch

    from khoroos import devices
    from khoroos.pipeline import runner

    monkeypatch.setattr(devices, "resolve_devices", lambda device: device.split(","))
    emptied: list[str] = []

    @contextmanager
    def selected(device):
        emptied.append(device)
        yield

    monkeypatch.setattr(torch.cuda, "device", selected)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    constructed: list[str] = []
    closed: list[str] = []

    class RecordingRunner:
        def __init__(self, settings):
            self.settings = settings
            constructed.append(settings.device)

        def run(self, *args, **kwargs):
            return SimpleNamespace(result=None, overlay=None, export_error=None)

        def close(self):
            closed.append(self.settings.device)

    monkeypatch.setattr(runner, "AnalysisRunner", RecordingRunner)

    both = manager.create_job(
        tmp_path / "v.mp4", "v.mp4", AnalysisParams(), device="cuda:0,cuda:1"
    )
    assert both.device == "cuda:0,cuda:1"
    assert both.status_dict()["device"] == "cuda:0,cuda:1"
    manager._process(both)
    assert both.state == JobState.COMPLETED, both.error

    # The same pair of devices reuses the loaded models rather than reloading them.
    again = manager.create_job(
        tmp_path / "v.mp4", "v.mp4", AnalysisParams(), device="cuda:0,cuda:1"
    )
    manager._process(again)
    assert constructed == ["cuda:0,cuda:1"]

    # Moving to one device releases the models and empties the cache of *both* GPUs.
    one = manager.create_job(tmp_path / "v.mp4", "v.mp4", AnalysisParams(), device="cuda:1")
    manager._process(one)
    assert constructed == ["cuda:0,cuda:1", "cuda:1"]
    assert closed == ["cuda:0,cuda:1"]
    assert emptied == ["cuda:0", "cuda:1"]


def test_shutdown_waits_for_inference_before_releasing_owned_models(tmp_path, monkeypatch):
    import threading

    from khoroos.pipeline import runner
    from khoroos.pipeline.analyze import CancelledError

    started, finish, released = threading.Event(), threading.Event(), threading.Event()
    release_threads = []

    class BlockingRunner:
        def __init__(self, settings):
            self.settings = settings

        def run(self, *args, should_cancel, **kwargs):
            started.set()
            assert finish.wait(5)
            assert should_cancel()
            raise CancelledError("Stopped")

        def close(self):
            release_threads.append(threading.current_thread())
            released.set()

    monkeypatch.setattr(runner, "AnalysisRunner", BlockingRunner)
    manager = JobManager(Settings(cache_dir=tmp_path, device="cpu"))
    try:
        job = manager.create_job(tmp_path / "video.mp4", "video.mp4", AnalysisParams())
        assert started.wait(5)
        manager.close(timeout=0)
        assert manager._worker.is_alive()
        assert not released.is_set(), "A timed-out close must not release models still in use"
    finally:
        finish.set()
        manager.close()
    assert not manager._worker.is_alive()
    assert released.is_set()
    assert release_threads == [manager._worker]
    assert manager.runner is None
    assert job.state == JobState.CANCELLED


def test_job_admission_rechecks_shutdown_after_device_resolution(manager, tmp_path, monkeypatch):
    from khoroos import devices

    def close_during_resolution(spec):
        manager.close()
        return ["cpu"]

    monkeypatch.setattr(devices, "resolve_devices", close_during_resolution)
    with pytest.raises(RuntimeError, match="closed"):
        manager.create_job(tmp_path / "video.mp4", "video.mp4", AnalysisParams())
    assert manager.list_jobs() == []


def test_worker_can_request_shutdown_without_joining_itself(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from khoroos.pipeline import runner

    class CallbackRunner:
        def __init__(self, settings):
            self.settings = settings

        def run(self, *args, **kwargs):
            manager.close()
            return SimpleNamespace(result=None, overlay=None, export_error=None)

        def close(self):
            pass

    monkeypatch.setattr(runner, "AnalysisRunner", CallbackRunner)
    manager = JobManager(Settings(cache_dir=tmp_path, device="cpu"))
    try:
        job = manager.create_job(tmp_path / "video.mp4", "video.mp4", AnalysisParams())
        manager._worker.join(timeout=5)
        assert not manager._worker.is_alive()
        assert job.state == JobState.COMPLETED, job.error
    finally:
        manager.close()


# ---------------------------------------------------------------------------
# Detector choice, previews and staged videos
# ---------------------------------------------------------------------------


def test_jobs_reload_the_runner_only_when_the_detector_changes(manager, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from khoroos.pipeline import runner

    constructed = []

    class RecordingRunner:
        def __init__(self, settings):
            self.settings = settings
            constructed.append(settings.detector_model)

        def run(self, *args, **kwargs):
            return SimpleNamespace(result=None, overlay=None, export_error=None)

    monkeypatch.setattr(runner, "AnalysisRunner", RecordingRunner)
    for model in (None, "dfine-l", "yolox-s", "yolox-s", None):
        job = manager.create_job(tmp_path / "v.mp4", "v.mp4", AnalysisParams(), detector_model=model)
        manager._process(job)
        assert job.state == JobState.COMPLETED, job.error
        assert job.status_dict()["detector_model"] == model
    # None is the server's own detector, the default dfine-l.
    assert constructed == ["dfine-l", "yolox-s", "dfine-l"]


def test_an_unknown_detector_is_refused(manager, tmp_path):
    with pytest.raises(ValueError, match="detector_model"):
        manager.create_job(tmp_path / "v.mp4", "v.mp4", AnalysisParams(), detector_model="nope")


def test_an_injected_runner_cannot_switch_detectors(manager, stub_runner, tmp_path):
    manager.runner = stub_runner
    job = manager.create_job(tmp_path / "v.mp4", "v.mp4", AnalysisParams(), detector_model="yolox-s")
    manager._process(job)
    assert job.state == JobState.FAILED
    assert "cannot switch detectors" in job.error


def test_previews_run_on_the_worker_with_its_analyzer(tmp_path, stub_runner):
    manager = JobManager(Settings(cache_dir=tmp_path / "cache", device="cpu"), runner=stub_runner)
    try:
        import threading

        seen = []

        def work(analyzer):
            seen.append((analyzer, threading.current_thread().name))
            return 42

        assert manager.run_preview(work, timeout=30) == 42
        assert seen == [(stub_runner.analyzer, "khoroos-worker")]

        def fail(analyzer):
            raise ValueError("bad frame")

        with pytest.raises(ValueError, match="bad frame"):
            manager.run_preview(fail, timeout=30)
    finally:
        manager.close()


def test_previews_are_refused_while_an_analysis_is_queued(manager, tmp_path):
    from khoroos.pipeline.jobs import WorkerBusyError

    job = manager.create_job(tmp_path / "v.mp4", "v.mp4", AnalysisParams())
    with pytest.raises(WorkerBusyError):
        manager.run_preview(lambda analyzer: None, timeout=1)
    manager.cancel(job.job_id)
    assert not manager.busy()


def test_closing_cancels_previews_that_have_not_started(manager):
    from concurrent.futures import CancelledError

    # The fixture's worker never runs, so the preview stays queued until close().
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(manager.run_preview, lambda analyzer: None)
        while not manager._tasks:
            pass
        manager.close()
        with pytest.raises(CancelledError):
            waiting.result(timeout=10)


def test_staged_uploads_outlive_their_jobs_until_unused(manager, synthetic_video):
    import shutil

    path = manager.new_staged_path("clip.mp4")
    shutil.copy(synthetic_video, path)
    video = manager.stage_video(path, "clip.mp4", owned=True)
    assert video.info["num_frames"] == 100 and video.to_dict()["name"] == "clip.mp4"
    assert manager.staged_video(video.video_id) is video

    jobs = [manager.create_job(path, "clip.mp4", AnalysisParams()) for _ in range(2)]
    for job in jobs:
        manager.cancel(job.job_id)
    assert manager.delete(jobs[0].job_id)
    assert path.exists(), "still staged and used by the second job"
    assert manager.discard_video(video.video_id)
    assert path.exists(), "still used by the second job"
    assert manager.staged_video(video.video_id) is None
    assert manager.delete(jobs[1].job_id)
    assert not path.parent.exists()


def test_a_video_on_the_server_is_never_deleted(manager, synthetic_video):
    video = manager.stage_video(synthetic_video, synthetic_video.name, owned=False)
    job = manager.create_job(synthetic_video, synthetic_video.name, AnalysisParams())
    manager.cancel(job.job_id)
    manager.delete(job.job_id)
    manager.discard_video(video.video_id)
    assert synthetic_video.exists()


def test_unused_staged_videos_expire(manager, synthetic_video):
    import shutil

    path = manager.new_staged_path("clip.mp4")
    shutil.copy(synthetic_video, path)
    video = manager.stage_video(path, "clip.mp4", owned=True)
    manager.cleanup_expired()
    assert manager.staged_video(video.video_id) is video
    video.last_used = 0
    manager.cleanup_expired()
    assert manager.staged_video(video.video_id) is None
    assert not path.exists()


def test_an_undecodable_upload_is_removed(manager, tmp_path):
    from khoroos.video.reader import VideoReadError

    path = manager.new_staged_path("broken.mp4")
    path.write_bytes(b"not a video")
    with pytest.raises(VideoReadError):
        manager.stage_video(path, "broken.mp4", owned=True)
    assert not path.parent.exists()


def test_jobs_reload_the_runner_when_the_behaviour_model_changes(manager, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from khoroos.pipeline import runner

    constructed = []

    class RecordingRunner:
        def __init__(self, settings):
            self.settings = settings
            constructed.append((settings.detector_model, settings.action_model))

        def run(self, *args, **kwargs):
            return SimpleNamespace(result=None, overlay=None, export_error=None)

    monkeypatch.setattr(runner, "AnalysisRunner", RecordingRunner)
    for action in (None, "videomae-base", "videomae-small", "videomae-small"):
        job = manager.create_job(tmp_path / "v.mp4", "v.mp4", AnalysisParams(), action_model=action)
        manager._process(job)
        assert job.state == JobState.COMPLETED, job.error
        status = job.status_dict()
        assert status["action_model"] == action and status["tracker"] == "sort"
    assert constructed == [("dfine-l", "videomae-base"), ("dfine-l", "videomae-small")]
    with pytest.raises(ValueError, match="action_model"):
        manager.create_job(tmp_path / "v.mp4", "v.mp4", AnalysisParams(), action_model="nope")


def test_deleting_a_job_keeps_a_video_another_job_uses(manager):
    source = manager.settings.jobs_dir / "uploads" / "shared.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"video")
    first = manager.create_job(source, source.name, AnalysisParams(), owns_video=True)
    second = manager.create_job(source, source.name, AnalysisParams())
    manager.cancel(first.job_id)
    assert manager.delete(first.job_id)
    assert source.exists(), "the second job still needs it"
    manager.cancel(second.job_id)
    assert manager.delete(second.job_id)
    assert not source.exists(), "the manager made it, and nothing refers to it any more"


def test_a_server_video_inside_the_jobs_folder_is_not_taken_as_owned(manager):
    source = manager.settings.jobs_dir / "picked-by-hand.mp4"
    source.write_bytes(b"video")
    job = manager.create_job(source, source.name, AnalysisParams())
    manager.cancel(job.job_id)
    assert manager.delete(job.job_id)
    assert source.exists()


def test_an_uploaded_job_video_staged_for_previews_outlives_the_job(manager):
    source = manager.settings.jobs_dir / "uploads" / "direct.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"video")
    job = manager.create_job(source, source.name, AnalysisParams(), owns_video=True)
    manager._probe = lambda path: {"num_frames": 1}
    video = manager.stage_video(source, source.name, owned=False)
    manager.cancel(job.job_id)
    assert manager.delete(job.job_id)
    assert source.exists(), "still staged for previews"
    assert manager.discard_video(video.video_id)
    assert not source.exists(), "the manager made it, and nothing refers to it any more"


def test_a_borrowed_video_inside_the_staged_folder_is_never_deleted(manager):
    folder = manager.staged_dir / "by-hand"
    folder.mkdir(parents=True)
    source, sibling = folder / "picked.mp4", folder / "notes.txt"
    source.write_bytes(b"video")
    sibling.write_text("keep me")
    job = manager.create_job(source, source.name, AnalysisParams())
    manager.cancel(job.job_id)
    assert manager.delete(job.job_id)
    assert source.exists() and sibling.exists()


def test_an_upload_folder_keeps_files_it_did_not_make(manager):
    path = manager.new_staged_path("clip.mp4")
    path.write_bytes(b"video")
    stray = path.parent / "stray.txt"
    stray.write_text("keep me")
    manager.release(path)
    assert not path.exists() and stray.exists()


def test_a_running_preview_keeps_its_video_until_it_ends(manager):
    path = manager.new_staged_path("clip.mp4")
    path.write_bytes(b"video")
    manager._probe = lambda path: {"num_frames": 1}
    video = manager.stage_video(path, "clip.mp4", owned=True)
    with manager.using_staged_video(video.video_id) as held:
        assert held is video
        assert manager.discard_video(video.video_id)
        assert path.exists(), "the preview is still reading it"
    assert not path.exists() and not path.parent.exists()
    with manager.using_staged_video(video.video_id) as gone:
        assert gone is None


def test_a_failed_deletion_is_tried_again(manager, monkeypatch):
    from pathlib import Path

    path = manager.new_staged_path("clip.mp4")
    path.write_bytes(b"video")
    real_unlink = Path.unlink
    failing = {"on": True}

    def unlink(self, missing_ok=False):
        if failing["on"] and self == path.resolve():
            raise PermissionError("in use")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    manager.release(path)
    assert path.exists()
    manager.release(path)
    assert path.exists(), "still failing"
    failing["on"] = False
    manager.cleanup_expired()
    assert not path.exists()


def test_a_failed_deletion_does_not_stop_the_job_going(manager, monkeypatch):
    from pathlib import Path

    source = manager.settings.jobs_dir / "upload.mp4"
    source.write_bytes(b"video")
    job = manager.create_job(source, source.name, AnalysisParams(), owns_video=True)
    manager.cancel(job.job_id)
    real_unlink = Path.unlink

    def unlink(self, missing_ok=False):
        if self == source.resolve():
            raise PermissionError("in use")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert manager.delete(job.job_id)
    assert manager.get(job.job_id) is None and source.exists()
    monkeypatch.setattr(Path, "unlink", real_unlink)
    manager.cleanup_expired()
    assert not source.exists()


def test_a_job_folder_stays_while_another_job_analyses_a_file_in_it(manager):
    first = manager.create_job(manager.settings.jobs_dir / "a.mp4", "a.mp4", AnalysisParams())
    annotated = manager.job_dir(first.job_id) / "annotated.mp4"
    annotated.write_bytes(b"video")
    manager.cancel(first.job_id)
    # The second job picks the first one's annotated video from the server.
    second = manager.create_job(annotated, annotated.name, AnalysisParams())
    assert manager.delete(first.job_id)
    assert manager.get(first.job_id) is None
    assert annotated.exists(), "the second job still needs it"
    manager.cancel(second.job_id)
    assert manager.delete(second.job_id)
    assert not annotated.parent.exists(), "gone once nothing reads it"


def test_a_job_folder_stays_while_a_staged_video_or_preview_reads_from_it(manager):
    job = manager.create_job(manager.settings.jobs_dir / "a.mp4", "a.mp4", AnalysisParams())
    annotated = manager.job_dir(job.job_id) / "annotated.mp4"
    annotated.write_bytes(b"video")
    manager._probe = lambda path: {"num_frames": 1}
    video = manager.stage_video(annotated, annotated.name, owned=False)
    manager.cancel(job.job_id)
    with manager.using_staged_video(video.video_id):
        assert manager.delete(job.job_id)
        manager.discard_video(video.video_id)
        assert annotated.exists(), "the preview is still reading it"
    assert not annotated.parent.exists()


def test_expiry_keeps_a_job_folder_another_job_reads(manager):
    first = manager.create_job(manager.settings.jobs_dir / "a.mp4", "a.mp4", AnalysisParams())
    annotated = manager.job_dir(first.job_id) / "annotated.mp4"
    annotated.write_bytes(b"video")
    manager.cancel(first.job_id)
    first.finished_at = 0
    manager.create_job(annotated, annotated.name, AnalysisParams())
    assert manager.cleanup_expired() == 1
    assert annotated.exists()


def test_a_job_says_which_model_it_is_downloading(manager, tmp_path):
    from types import SimpleNamespace

    from khoroos.models import registry
    from khoroos.models.registry import DownloadProgress

    repo = "amirivojdan/khoroos_action_videomae_base"
    during = {}

    class DownloadingRunner:
        settings = manager.settings

        def fetch_models(self):
            observe = registry._download_observer.get()
            observe(DownloadProgress("action", repo, "fp16"))
            observe(DownloadProgress("action", repo, "fp16", 50 << 20, 200 << 20))
            during["download"] = manager.download
            observe(DownloadProgress("action", repo, "fp16", done=True))

        def run(self, *args, **kwargs):
            return SimpleNamespace(result=None, overlay=None, export_error=None)

    manager.runner = DownloadingRunner()
    job = manager.create_job(tmp_path / "v.mp4", "v.mp4", AnalysisParams())
    updates = manager.subscribe(job.job_id)
    manager._process(job)
    statuses = []
    while not updates.empty():
        statuses.append(updates.get())
    downloads = [s for s in statuses if s["stage"] == "download"]
    assert downloads, statuses
    assert "behaviour model (VideoMAE Base)" in downloads[-1]["message"]
    assert downloads[-1]["detail"]["download"]["total_bytes"] == 200 << 20
    assert during["download"]["kind"] == "action"
    assert manager.download is None
    assert statuses[-1]["state"] == "completed"
