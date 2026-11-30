"""The web viewer's arithmetic agrees with the Python package's.

``static/analysis.js`` re-implements the time accounting and the heat map so the page can
redraw them at once; these run it under Node on the same clips and compare.
"""

from __future__ import annotations

import json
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
    expected = _density(presence_spots(tracks, step), 640, 480, 0.3, 8)
    program = f"""
    const a = require({json.dumps(str(SCRIPT))});
    const tracks = {json.dumps([t.to_dict() for t in tracks])};
    const density = a.activityDensity(a.presenceSpots(tracks, {step}), 640, 480, {{ spread: 0.3, bin: 8 }});
    process.stdout.write(JSON.stringify(Array.from(density.bins)));
    """
    done = subprocess.run([NODE, "-e", program], capture_output=True, text=True, check=True)
    got = np.array(json.loads(done.stdout)).reshape(expected.shape)
    np.testing.assert_allclose(got, expected, rtol=0.02, atol=0.02 * expected.max())
