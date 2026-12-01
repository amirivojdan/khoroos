"""The web viewer's arithmetic agrees with the Python package's.

``static/analysis.js`` re-implements the time accounting and the heat map so the page can
redraw them at once; these run it under Node on the same clips and compare.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from khoroos.pipeline.types import ActionPrediction
from khoroos.statistics.heatmap import activity_density
from khoroos.statistics.metrics import effective_intervals

NODE = shutil.which("node")
SCRIPT = Path(__file__).parents[1] / "src" / "khoroos" / "web" / "static" / "analysis.js"

# CI sets KHOROOS_REQUIRE_NODE so a missing Node fails these rather than skipping them.
if NODE is None and os.environ.get("KHOROOS_REQUIRE_NODE"):
    raise RuntimeError("KHOROOS_REQUIRE_NODE is set but Node.js is not installed")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def clips(seed=0, n=60):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        start = rng.uniform(0, 20)
        x, y = rng.uniform(0, 600), rng.uniform(0, 440)
        size = rng.uniform(20, 160)
        uncertain = rng.random() < 0.2
        label = rng.choice(["resting", "feeding", "preening"])
        out.append(
            ActionPrediction(
                track_id=rng.randint(1, 6),
                start_seconds=start,
                end_seconds=start + rng.choice([1.0, 2.0]),
                label="uncertain" if uncertain else label,
                confidence=0.9,
                probabilities={label: 0.9},
                box=(x, y, x + size, y + size * rng.uniform(0.6, 1.4)),
                is_uncertain=uncertain,
            )
        )
    return out


def exact(p: ActionPrediction) -> dict:
    """A clip as the result serialises it, without the rounding, so both sides see one input."""
    return {
        "track_id": p.track_id,
        "start_s": p.start_seconds,
        "end_s": p.end_seconds,
        "label": p.label,
        "uncertain": p.is_uncertain,
        "box": list(p.box),
    }


def run_js(predictions, width, height, behaviour, spread):
    program = f"""
    const a = require({json.dumps(str(SCRIPT))});
    const predictions = {json.dumps([exact(p) for p in predictions])};
    const effective = a.effectiveIntervals(predictions);
    const density = a.activityDensity(effective, {width}, {height},
      {{ behaviour: {json.dumps(behaviour)}, spread: {spread}, bin: 8 }});
    process.stdout.write(JSON.stringify({{
      seconds: effective.map(({{ p, seconds }}) => [p.track_id, p.start_s, seconds]),
      bins: Array.from(density.bins), rows: density.rows, columns: density.columns,
    }}));
    """
    done = subprocess.run([NODE, "-e", program], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


@pytest.mark.parametrize(("behaviour", "spread"), [("", 0.3), ("resting", 0.3), ("", 0.8)])
def test_the_viewer_and_the_package_agree(behaviour, spread):
    predictions = clips()
    js = run_js(predictions, 640, 480, behaviour, spread)

    python = [
        (p.track_id, p.start_seconds, end - start)
        for p, start, end in effective_intervals(predictions)
    ]
    assert len(js["seconds"]) == len(python)
    np.testing.assert_allclose(
        np.array(sorted(map(tuple, js["seconds"]))), np.array(sorted(python))
    )

    expected = activity_density(predictions, 640, 480, behaviour=behaviour or None, spread=spread)
    got = np.array(js["bins"]).reshape(js["rows"], js["columns"])
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=0.02, atol=0.02 * expected.max())


def test_the_viewer_and_the_package_show_the_same_behaviour_at_every_moment():
    from khoroos.statistics.metrics import behaviour_at, behaviour_index

    # The reviewer's case: feeding over [0, 2) and an uncertain clip over [1, 3).
    feeding = ActionPrediction(1, 0.0, 2.0, "feeding", 0.9, {"feeding": 0.9}, (0, 0, 9, 9))
    unsure = ActionPrediction(1, 1.0, 3.0, "uncertain", 0.3, {"feeding": 0.3}, (0, 0, 9, 9), True)
    predictions = [feeding, unsure, *clips(seed=3, n=40)]
    times = [round(0.05 * i, 2) for i in range(500)]
    index = behaviour_index(predictions)
    python = [
        [
            (None if (p := behaviour_at(index, track, t)) is None else [p.label, p.start_seconds])
            for t in times
        ]
        for track in range(1, 7)
    ]
    program = f"""
    const a = require({json.dumps(str(SCRIPT))});
    const index = a.behaviourIndex({json.dumps([exact(p) for p in predictions])});
    const times = {json.dumps(times)};
    const out = [1, 2, 3, 4, 5, 6].map((track) => times.map((t) => {{
      const p = a.behaviourAt(index, track, t);
      return p === null ? null : [p.label, p.start_s];
    }}));
    process.stdout.write(JSON.stringify(out));
    """
    done = subprocess.run([NODE, "-e", program], capture_output=True, text=True, check=True)
    assert json.loads(done.stdout) == python
    # At 1.75 s the uncertain clip holds the moment, as the time budget counts it.
    assert behaviour_at(index, 1, 1.75).is_uncertain


def test_tracked_bird_time_agrees_too():
    from khoroos.pipeline.types import Track, TrackObservation
    from khoroos.statistics.heatmap import _density, presence_spots

    rng = random.Random(7)
    tracks = []
    for track_id in range(1, 5):
        t, x, y = 0.0, rng.uniform(50, 550), rng.uniform(50, 400)
        observations = []
        for frame in range(0, 120, 2):
            # Now and then a gap, as when a bird is hidden for a while.
            t = frame / 25 + (0.6 if frame > 60 and track_id % 2 else 0)
            x, y = x + rng.uniform(-3, 3), y + rng.uniform(-3, 3)
            observations.append(TrackObservation(frame, t, (x, y, x + 70, y + 60), 0.9))
        tracks.append(Track(track_id, observations))
    step = 2 / 25
    # The analysed part ends partway through the last detections.
    end = 4.75
    expected = _density(presence_spots(tracks, step, end), 640, 480, 0.3, 8)
    program = f"""
    const a = require({json.dumps(str(SCRIPT))});
    const tracks = {json.dumps([t.to_dict() for t in tracks])};
    const density = a.activityDensity(a.presenceSpots(tracks, {step}, {end}), 640, 480, {{ spread: 0.3, bin: 8 }});
    process.stdout.write(JSON.stringify(Array.from(density.bins)));
    """
    done = subprocess.run([NODE, "-e", program], capture_output=True, text=True, check=True)
    got = np.array(json.loads(done.stdout)).reshape(expected.shape)
    np.testing.assert_allclose(got, expected, rtol=0.02, atol=0.02 * expected.max())


FOLLOW_HARNESS = """
const a = require(%s);
// A fake clock, stream and server. Steps: a job state (the stream sends it), "drop" (the
// stream fails), "tick" (the next timer fires) or "advance:<ms>" (time passes).
function run(script) {
  const log = [];
  let timers = [];
  let clock = 0;
  let stream = null;
  let fetches = 0;
  const follower = a.followJob({
    openStream(onStatus, onDrop) {
      log.push('open');
      stream = { onStatus, onDrop, close() { log.push('close'); stream = null; } };
      return stream;
    },
    fetchStatus() {
      const reply = script.fetches[Math.min(fetches++, script.fetches.length - 1)];
      log.push('fetch');
      if (reply === 'network') return Promise.reject(new Error('offline'));
      if (reply === 'gone') return Promise.resolve(null);
      return Promise.resolve({ state: reply, progress: 0.5 });
    },
    schedule(fn, ms) { log.push('wait ' + ms); timers.push({ at: clock + ms, fn }); },
    now: () => clock,
    onStatus(status) { log.push('status ' + status.state); },
    onEnd(status) { log.push('end ' + (status ? status.state : 'gone')); },
  });
  const next = () => {
    timers.sort((x, y) => x.at - y.at);
    const timer = timers.shift();
    clock = Math.max(clock, timer.at);
    timer.fn();
  };
  return { log, stream: () => stream, next, timers: () => timers, setClock: (t) => { clock = t; } , clock: () => clock };
}
const settle = () => new Promise((resolve) => setImmediate(resolve));
async function drive(script) {
  const t = run(script);
  for (const step of script.stream) {
    if (step === 'drop') t.stream().onDrop();
    else if (step === 'tick') t.next();
    else if (step.startsWith('advance:')) {
      const until = t.clock() + Number(step.slice(8));
      while (t.timers().some((timer) => timer.at <= until)) { t.next(); await settle(); }
      t.setClock(until);
    } else t.stream().onStatus({ state: step, progress: 0.5 });
    await settle();
  }
  return t.log;
}
"""


def follow(script: dict) -> list[str]:
    program = FOLLOW_HARNESS % json.dumps(str(SCRIPT)) + (
        f"drive({json.dumps(script)}).then((log) => process.stdout.write(JSON.stringify(log)));"
    )
    done = subprocess.run([NODE, "-e", program], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def events(log: list[str]) -> list[str]:
    """The log without its timers."""
    return [entry for entry in log if not entry.startswith("wait")]


def test_a_dropped_stream_reconnects_while_the_job_runs():
    log = follow({"stream": ["running", "drop", "tick", "running", "completed"], "fetches": ["running"]})
    assert events(log) == [
        "open", "status running", "close", "fetch", "status running", "open",
        "status running", "status completed", "close", "end completed",
    ]


@pytest.mark.parametrize("outcome", ["completed", "failed", "cancelled"])
def test_a_job_that_ends_while_the_stream_is_down_is_reported(outcome):
    log = events(follow({"stream": ["running", "drop", "tick"], "fetches": [outcome]}))
    assert log[-2:] == [f"status {outcome}", f"end {outcome}"]
    assert log.count("open") == 1, "no new stream for a job that ended"


def test_checks_wait_longer_while_the_server_cannot_be_reached():
    log = follow(
        {
            # Checks at 0.5, 1.5, 3.5 and 7.5 s after the drop.
            "stream": ["running", "drop", "advance:8000"],
            "fetches": ["network"] * 3 + ["running"],
        }
    )
    # The checks after the drop, leaving out the watchdog's timers.
    after_drop = log[log.index("close") :]
    waits = iter(entry for entry in after_drop if entry.startswith("wait"))
    assert all(step in waits for step in ["wait 500", "wait 1000", "wait 2000", "wait 4000"])
    assert events(log)[-2:] == ["status running", "open"]


def test_a_job_gone_from_the_server_ends_the_follow():
    assert follow({"stream": ["running", "drop", "tick"], "fetches": ["gone"]})[-1] == "end gone"


def test_a_message_after_reconnecting_resets_the_wait():
    log = follow(
        {
            "stream": ["running", "drop", "tick", "running", "drop", "tick"],
            "fetches": ["running", "running"],
        }
    )
    assert log.count("wait 500") == 2 and "wait 1000" not in log


def test_a_stream_held_back_by_a_proxy_gives_way_to_fetching_the_status():
    # As through a Cloudflare quick tunnel: the stream opens and nothing arrives.
    log = events(
        follow({"stream": ["advance:7500"], "fetches": ["running", "running", "running", "completed"]})
    )
    assert log[:2] == ["open", "close"], "given up after 4 s of silence"
    assert log[2:] == ["fetch", "status running"] * 3 + ["fetch", "status completed", "end completed"]


def test_a_stream_that_falls_silent_later_gives_way_too():
    log = events(follow({"stream": ["running", "advance:11000", "advance:2000"], "fetches": ["completed"]}))
    assert log == ["open", "status running", "close", "fetch", "status completed", "end completed"]


def test_a_stream_with_regular_messages_is_kept():
    steps = []
    for _ in range(6):
        steps += ["running", "advance:5000"]
    log = events(follow({"stream": steps, "fetches": ["completed"]}))
    assert "fetch" not in log and log.count("open") == 1
