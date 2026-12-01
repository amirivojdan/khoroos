"""Descriptive statistics derived from classified tracklets.

Durations and proportions describe model-assigned observations. No domain conclusions,
alert rules, or normative reference values are applied.
"""

from __future__ import annotations

import logging
from bisect import bisect_right
from collections import defaultdict
from typing import Any

import numpy as np

from khoroos.config import BEHAVIOUR_GROUPS, UNCERTAIN_LABEL
from khoroos.pipeline.types import ActionPrediction, VideoInfo

logger = logging.getLogger(__name__)


def effective_intervals(
    predictions: list[ActionPrediction],
) -> list[tuple[ActionPrediction, float, float]]:
    """Share each track's observed time among its windows, each moment counted once.

    Action windows deliberately overlap so short behaviours are less likely to fall on a
    boundary. Summing every window's full duration would therefore double-count bird-time
    (or quadruple it in the thorough preset). Each moment a window covers instead goes to
    the window covering it whose centre is nearest. Windows of one length, as the pipeline
    makes, split each overlap halfway between their centres; windows of different lengths
    split only where they overlap, and a window inside a longer one takes its own time from
    it. Time no window covers stays uncounted.

    Returns ``(prediction, start, end)`` spans in time order per track. A window gets one
    span, or none if others took all its time, except one with a shorter window inside it:
    that gets a span on either side.
    """
    by_track: dict[int, list[ActionPrediction]] = defaultdict(list)
    for prediction in predictions:
        if prediction.end_seconds > prediction.start_seconds:
            by_track[prediction.track_id].append(prediction)

    effective: list[tuple[ActionPrediction, float, float]] = []
    for track_predictions in by_track.values():
        effective.extend(_track_spans(track_predictions))
    return effective


def _track_spans(
    predictions: list[ActionPrediction],
) -> list[tuple[ActionPrediction, float, float]]:
    """One track's spans; see :func:`effective_intervals`."""
    ordered = sorted(
        predictions, key=lambda p: (0.5 * (p.start_seconds + p.end_seconds), p.start_seconds)
    )
    centres = [0.5 * (p.start_seconds + p.end_seconds) for p in ordered]
    points = sorted({t for p in ordered for t in (p.start_seconds, p.end_seconds)})
    by_start = sorted(range(len(ordered)), key=lambda i: ordered[i].start_seconds)
    following = 0
    active: list[int] = []
    spans: list[list] = []  # [index, start, end]
    for a, b in zip(points, points[1:], strict=False):
        # The windows covering [a, b) are the same throughout it.
        while following < len(by_start) and ordered[by_start[following]].start_seconds <= a:
            active.append(by_start[following])
            following += 1
        active = [i for i in active if ordered[i].end_seconds >= b]
        covering = sorted(active)
        if not covering:
            continue
        # Which centre is nearest changes only halfway between two of them.
        cuts = sorted(
            {
                0.5 * (centres[i] + centres[j])
                for i in covering
                for j in covering
                if i < j and a < 0.5 * (centres[i] + centres[j]) < b
            }
        )
        for lo, hi in zip([a, *cuts], [*cuts, b], strict=True):
            middle = 0.5 * (lo + hi)
            # The nearest centre; on a tie the earlier window, by centre then start.
            owner = min(covering, key=lambda i: (abs(centres[i] - middle), i))
            if spans and spans[-1][0] == owner and spans[-1][2] == lo:
                spans[-1][2] = hi
            else:
                spans.append([owner, lo, hi])
    return [(ordered[i], start, end) for i, start, end in spans]


#: The former private name, kept for callers that used it.
_effective_intervals = effective_intervals


BehaviourIndex = dict[int, tuple[list[float], list[tuple[float, float, ActionPrediction]]]]


def behaviour_index(predictions: list[ActionPrediction]) -> BehaviourIndex:
    """Each track's effective intervals as ``(start, end, prediction)`` in time order, with
    their starts, for :func:`behaviour_at`."""
    spans_by_track: dict[int, list[tuple[float, float, ActionPrediction]]] = defaultdict(list)
    for p, start, end in effective_intervals(predictions):
        spans_by_track[p.track_id].append((start, end, p))
    index: BehaviourIndex = {}
    for track_id, spans in spans_by_track.items():
        spans.sort(key=lambda span: span[0])
        index[track_id] = ([span[0] for span in spans], spans)
    return index


def behaviour_at(index: BehaviourIndex, track_id: int, t: float) -> ActionPrediction | None:
    """The clip a track's behaviour comes from at time ``t``, uncertain or not, or None.

    The time budget's own rule: the clip whose effective interval holds ``t``. The annotated
    video and the web viewer use it too, so a moment is counted, drawn and shown alike.
    """
    entry = index.get(track_id)
    if entry is None:
        return None
    starts, spans = entry
    i = bisect_right(starts, t) - 1
    if i < 0:
        return None
    start, end, prediction = spans[i]
    return prediction if start <= t < end else None


def time_budget(predictions: list[ActionPrediction]) -> dict[str, Any]:
    """Share of observed bird-time spent in each behaviour.

    Uncertain predictions are counted separately rather than being folded into a class,
    so the budget always states how much of the footage the model declined to label.
    """
    seconds: dict[str, float] = defaultdict(float)
    windows: dict[str, set[int]] = defaultdict(set)
    total = 0.0

    for p, start, end in effective_intervals(predictions):
        duration = end - start
        label = UNCERTAIN_LABEL if p.is_uncertain else p.label
        seconds[label] += duration
        # A window with a shorter one inside it has two spans; count it once.
        windows[label].add(id(p))
        total += duration

    confident_total = total - seconds.get(UNCERTAIN_LABEL, 0.0)

    return {
        "total_bird_seconds": round(total, 2),
        "confident_bird_seconds": round(confident_total, 2),
        "uncertain_share": round(seconds.get(UNCERTAIN_LABEL, 0.0) / total, 4) if total else 0.0,
        "by_class": {
            label: {
                "seconds": round(secs, 2),
                "share": round(secs / total, 4) if total else 0.0,
                # Share among confidently labelled time only — the number to quote when
                # comparing behaviour composition across videos.
                "share_of_confident": (
                    round(secs / confident_total, 4)
                    if confident_total and label != UNCERTAIN_LABEL
                    else 0.0
                ),
                "n_windows": len(windows[label]),
            }
            for label, secs in sorted(seconds.items(), key=lambda kv: -kv[1])
        },
    }


def group_shares(
    budget: dict[str, Any],
    classes: list[str] | None = None,
    behaviour_groups: dict[str, list[str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate the class budget into ethological behaviour groups."""
    by_class = budget["by_class"]
    confident = budget["confident_bird_seconds"]

    out: dict[str, dict[str, Any]] = {}
    groups = BEHAVIOUR_GROUPS if behaviour_groups is None else behaviour_groups
    for group, members in groups.items():
        if classes is not None:
            members = tuple(m for m in members if m in classes)
            if not members:
                continue
        secs = sum(by_class.get(m, {}).get("seconds", 0.0) for m in members)
        out[group] = {
            "seconds": round(secs, 2),
            # Of confidently labelled time, as the key says: uncertain time belongs to no
            # group. Named like the time budget's own share of confident time, not its
            # ``share``, which is of all observed time.
            "share_of_confident": round(secs / confident, 4) if confident else 0.0,
            "members": list(members),
        }
    return out


def per_bird_budgets(predictions: list[ActionPrediction]) -> dict[int, dict[str, Any]]:
    """Behaviour budget for each tracked bird.

    Approximate by construction: identity switches in a dense flock mean a "bird" here is
    a track, not necessarily one animal for the whole video. ``by_class`` shares are of the
    track's observed time, uncertain time included; ``dominant`` is the behaviour with the
    most confidently labelled time, or None when all of it was uncertain.
    """
    by_track: dict[int, list[ActionPrediction]] = defaultdict(list)
    for p in predictions:
        by_track[p.track_id].append(p)

    out: dict[int, dict[str, Any]] = {}
    for track_id, preds in by_track.items():
        preds.sort(key=lambda p: p.start_seconds)
        budget = time_budget(preds)
        out[track_id] = {
            "track_id": track_id,
            "start_s": round(preds[0].start_seconds, 2),
            "end_s": round(preds[-1].end_seconds, 2),
            "observed_seconds": budget["total_bird_seconds"],
            "uncertain_share": budget["uncertain_share"],
            "by_class": {k: v["share"] for k, v in budget["by_class"].items()},
            "dominant": next(
                (label for label in budget["by_class"] if label != UNCERTAIN_LABEL), None
            ),
            "n_windows": len(preds),
        }
    return out


def activity_timeline(
    predictions: list[ActionPrediction],
    duration_seconds: float,
    bin_seconds: float = 5.0,
) -> dict[str, Any]:
    """Behaviour composition over video time, binned for plotting."""
    if duration_seconds <= 0:
        return {"bin_seconds": bin_seconds, "bins": [], "classes": []}

    n_bins = max(1, int(np.ceil(duration_seconds / bin_seconds)))
    labels = sorted({UNCERTAIN_LABEL if p.is_uncertain else p.label for p in predictions})
    matrix = np.zeros((n_bins, len(labels)), dtype=np.float32)
    label_index = {name: i for i, name in enumerate(labels)}

    for p, effective_start, effective_end in effective_intervals(predictions):
        label = UNCERTAIN_LABEL if p.is_uncertain else p.label
        # Spread the window's duration across every bin it overlaps.
        start_bin = int(effective_start // bin_seconds)
        end_bin = int(max(effective_start, effective_end - 1e-6) // bin_seconds)
        for b in range(start_bin, min(end_bin, n_bins - 1) + 1):
            bin_start = b * bin_seconds
            bin_end = bin_start + bin_seconds
            overlap = min(effective_end, bin_end) - max(effective_start, bin_start)
            if overlap > 0:
                matrix[b, label_index[label]] += overlap

    return {
        "bin_seconds": bin_seconds,
        "classes": labels,
        "bins": [
            {
                "t": round(i * bin_seconds, 2),
                "seconds": [round(float(v), 3) for v in matrix[i]],
            }
            for i in range(n_bins)
        ],
    }


def population_stats(frame_counts: list[tuple[float, int]]) -> dict[str, Any]:
    """Bird-count statistics from raw per-frame detections."""
    if not frame_counts:
        return {"mean": 0.0, "median": 0.0, "min": 0, "max": 0, "series": []}
    values = np.array([c for _, c in frame_counts], dtype=np.float32)
    return {
        "mean": round(float(values.mean()), 2),
        "median": round(float(np.median(values)), 2),
        "min": int(values.min()),
        "max": int(values.max()),
        "series": [[round(t, 2), int(c)] for t, c in frame_counts],
    }


def _track_bouts(
    intervals: list[tuple[ActionPrediction, float, float]],
) -> list[tuple[str, float, bool]]:
    """One track's bouts as ``(label, seconds, censored)``; see :func:`bout_stats`."""
    intervals = sorted(intervals, key=lambda item: item[1])
    found: list[tuple[str, float, bool]] = []
    current: list | None = None  # [label, start, end, start_seen]
    seen_until: float | None = None  # end of the time covered so far
    after_confident = False  # whether the clip before was a confident label
    for p, start, end in intervals:
        # Touching the time before, so nothing went unseen in between.
        adjacent = seen_until is not None and start <= seen_until + 1e-6
        if current is not None and adjacent and not p.is_uncertain and p.label == current[0]:
            current[2] = max(current[2], end)
        else:
            if current is not None:
                # Its end was seen only if another behaviour followed at once.
                end_seen = adjacent and not p.is_uncertain
                found.append((current[0], current[2] - current[1], not (current[3] and end_seen)))
            start_seen = adjacent and after_confident
            current = None if p.is_uncertain else [p.label, start, end, start_seen]
        seen_until = max(end, seen_until) if adjacent else end
        after_confident = not p.is_uncertain
    if current is not None:
        found.append((current[0], current[2] - current[1], True))
    return found


def bout_stats(predictions: list[ActionPrediction]) -> dict[str, Any]:
    """Bout counts and durations per behaviour.

    A bout is a run of consecutive windows of the same behaviour within one track, so
    "10 short feeding visits" reads differently from "one long feeding period". An uncertain
    window or a gap in the track ends a bout.

    A bout is *complete* only when both of its ends were seen: another behaviour came right
    before it and another right after. Any other bout is *censored*, because the bird may
    have kept doing it through the time no behaviour was seen: before the track began or
    after it ended (the recording's start or end, a bird coming into view or leaving it, a
    track that broke), across a gap in the track, or through an uncertain window. Its true
    length is unknown and only a lower bound. Averaging such bouts with complete ones biases
    the mean downwards, most on short recordings, so ``mean_complete_duration_s`` averages
    complete bouts only (None when there are none). ``n_bouts``, ``mean_duration_s`` and
    ``total_s`` count every bout.
    """
    intervals_by_track: dict[int, list[tuple[ActionPrediction, float, float]]] = defaultdict(list)
    for p, start, end in effective_intervals(predictions):
        intervals_by_track[p.track_id].append((p, start, end))

    bouts: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for intervals in intervals_by_track.values():
        for label, duration, censored in _track_bouts(intervals):
            bouts[label].append((duration, censored))

    out: dict[str, Any] = {}
    for label, entries in sorted(bouts.items()):
        durations = [duration for duration, _ in entries]
        complete = [duration for duration, censored in entries if not censored]
        out[label] = {
            "n_bouts": len(durations),
            "mean_duration_s": round(float(np.mean(durations)), 2),
            "total_s": round(float(np.sum(durations)), 2),
            "n_censored": len(durations) - len(complete),
            "mean_complete_duration_s": round(float(np.mean(complete)), 2) if complete else None,
        }
    return out


def compute_metrics(
    predictions: list[ActionPrediction],
    video: VideoInfo,
    frame_counts: list[tuple[float, int]],
    bin_seconds: float = 5.0,
    classes: list[str] | None = None,
    behaviour_groups: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Return descriptive summaries for any classifier vocabulary.

    classes records the selected vocabulary; observed labels drive the statistics.
    Behavior groups are configurable, descriptive aggregations; an empty mapping disables them.
    """
    budget = time_budget(predictions)
    return {
        "time_budget": budget,
        "behaviour_groups": group_shares(budget, classes, behaviour_groups),
        "population": population_stats(frame_counts),
        "timeline": activity_timeline(predictions, video.duration_seconds, bin_seconds),
        "per_bird": per_bird_budgets(predictions),
        "bouts": bout_stats(predictions),
    }
