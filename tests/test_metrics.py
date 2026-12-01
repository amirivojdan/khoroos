"""Descriptive statistics: durations, proportions, counts, and overlap accounting."""

from __future__ import annotations

import pytest

from khoroos.config import UNCERTAIN_LABEL
from khoroos.pipeline.types import ActionPrediction, VideoInfo
from khoroos.statistics.metrics import (
    activity_timeline,
    bout_stats,
    compute_metrics,
    group_shares,
    per_bird_budgets,
    population_stats,
    time_budget,
)

VIDEO = VideoInfo(
    filename="test.mp4", fps=25.0, duration_seconds=60.0, width=1280, height=720, num_frames=1500
)


def make_prediction(
    track_id=1,
    start=0.0,
    end=2.0,
    label="resting",
    confidence=0.9,
    uncertain=False,
    box=(10.0, 10.0, 110.0, 110.0),
) -> ActionPrediction:
    return ActionPrediction(
        track_id=track_id,
        start_seconds=start,
        end_seconds=end,
        label=UNCERTAIN_LABEL if uncertain else label,
        confidence=confidence,
        probabilities={label: confidence},
        box=box,
        is_uncertain=uncertain,
    )


# ---------------------------------------------------------------------------
# Time budget
# ---------------------------------------------------------------------------


def test_time_budget_shares_sum_to_one():
    predictions = [
        make_prediction(label="resting", start=0, end=2),
        make_prediction(label="feeding", start=2, end=4),
        make_prediction(label="preening", start=4, end=6),
    ]
    budget = time_budget(predictions)
    assert budget["total_bird_seconds"] == pytest.approx(6.0)
    # Shares are rounded to 4 dp for the JSON payload, so they sum to 1 only approximately.
    assert sum(v["share"] for v in budget["by_class"].values()) == pytest.approx(1.0, abs=1e-3)


def test_uncertain_time_is_reported_not_absorbed():
    predictions = [
        make_prediction(label="resting", start=0, end=2),
        make_prediction(start=2, end=4, uncertain=True),
    ]
    budget = time_budget(predictions)

    assert budget["uncertain_share"] == pytest.approx(0.5)
    assert budget["confident_bird_seconds"] == pytest.approx(2.0)
    # 'resting' is all of the *confident* time but only half the total.
    assert budget["by_class"]["resting"]["share"] == pytest.approx(0.5)
    assert budget["by_class"]["resting"]["share_of_confident"] == pytest.approx(1.0)


def test_empty_budget_does_not_divide_by_zero():
    budget = time_budget([])
    assert budget["total_bird_seconds"] == 0
    assert budget["uncertain_share"] == 0.0


def test_group_shares_use_confident_time_only():
    predictions = [
        make_prediction(label="preening", start=0, end=2),  # comfort
        make_prediction(label="walking", start=2, end=4),  # locomotion
        make_prediction(start=4, end=8, uncertain=True),
    ]
    groups = group_shares(time_budget(predictions))
    assert groups["maintenance"]["share_of_confident"] == pytest.approx(0.5)
    assert groups["locomotion"]["share_of_confident"] == pytest.approx(0.5)


def test_overlapping_windows_do_not_double_count_bird_time():
    predictions = [
        make_prediction(label="resting", start=0, end=2),
        make_prediction(label="feeding", start=1, end=3),
    ]
    budget = time_budget(predictions)

    assert budget["total_bird_seconds"] == pytest.approx(3.0)
    assert budget["by_class"]["resting"]["seconds"] == pytest.approx(1.5)
    assert budget["by_class"]["feeding"]["seconds"] == pytest.approx(1.5)


def test_overlapping_windows_of_one_class_cover_the_union_once():
    predictions = [
        make_prediction(label="resting", start=0, end=2),
        make_prediction(label="resting", start=1, end=3),
        make_prediction(label="resting", start=2, end=4),
    ]
    budget = time_budget(predictions)
    assert budget["total_bird_seconds"] == pytest.approx(4.0)
    assert budget["by_class"]["resting"]["seconds"] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Per-bird and bouts
# ---------------------------------------------------------------------------


def test_per_bird_budgets_split_by_track():
    predictions = [
        make_prediction(track_id=1, label="feeding", start=0, end=2),
        make_prediction(track_id=2, label="resting", start=0, end=2),
        make_prediction(track_id=2, label="resting", start=2, end=4),
    ]
    per_bird = per_bird_budgets(predictions)
    assert set(per_bird) == {1, 2}
    assert per_bird[2]["observed_seconds"] == pytest.approx(4.0)
    assert per_bird[2]["dominant"] == "resting"


def test_consecutive_windows_merge_into_one_bout():
    predictions = [
        make_prediction(label="feeding", start=0, end=2),
        make_prediction(label="feeding", start=2, end=4),
        make_prediction(label="feeding", start=4, end=6),
    ]
    bouts = bout_stats(predictions)
    assert bouts["feeding"]["n_bouts"] == 1
    assert bouts["feeding"]["mean_duration_s"] == pytest.approx(6.0)


def test_separated_windows_are_separate_bouts():
    predictions = [
        make_prediction(label="feeding", start=0, end=2),
        make_prediction(label="resting", start=2, end=4),
        make_prediction(label="feeding", start=4, end=6),
    ]
    bouts = bout_stats(predictions)
    assert bouts["feeding"]["n_bouts"] == 2


def test_bouts_do_not_merge_across_birds():
    predictions = [
        make_prediction(track_id=1, label="feeding", start=0, end=2),
        make_prediction(track_id=2, label="feeding", start=2, end=4),
    ]
    assert bout_stats(predictions)["feeding"]["n_bouts"] == 2


# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------


def test_timeline_bins_cover_the_video():
    predictions = [make_prediction(label="resting", start=0, end=10)]
    timeline = activity_timeline(predictions, duration_seconds=60.0, bin_seconds=5.0)
    assert len(timeline["bins"]) == 12
    assert sum(sum(b["seconds"]) for b in timeline["bins"]) == pytest.approx(10.0, abs=0.01)


def test_timeline_splits_a_window_across_bins():
    predictions = [make_prediction(label="resting", start=3, end=7)]
    timeline = activity_timeline(predictions, duration_seconds=20.0, bin_seconds=5.0)
    assert timeline["bins"][0]["seconds"][0] == pytest.approx(2.0)
    assert timeline["bins"][1]["seconds"][0] == pytest.approx(2.0)


def test_timeline_does_not_double_count_overlapping_windows():
    predictions = [
        make_prediction(label="resting", start=0, end=2),
        make_prediction(label="feeding", start=1, end=3),
    ]
    timeline = activity_timeline(predictions, duration_seconds=3.0, bin_seconds=1.0)
    assert sum(sum(values for values in b["seconds"]) for b in timeline["bins"]) == pytest.approx(
        3.0
    )


# ---------------------------------------------------------------------------
# Alerts — the honesty guarantees
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Full metric set
# ---------------------------------------------------------------------------


def test_compute_metrics_is_json_serialisable():
    import json

    predictions = [
        make_prediction(track_id=i % 3, label="feeding", start=i * 2, end=i * 2 + 2)
        for i in range(20)
    ]
    metrics = compute_metrics(predictions, VIDEO, [(t / 25.0, 5) for t in range(0, 100, 5)])
    # Keys are used verbatim by the frontend, so a rename must break a test.
    assert {"time_budget", "population", "timeline", "per_bird", "bouts"} <= set(metrics)
    json.dumps(metrics)


def test_compute_metrics_handles_no_predictions():
    metrics = compute_metrics([], VIDEO, [])
    assert metrics["time_budget"]["total_bird_seconds"] == 0
    assert metrics["population"]["mean"] == 0.0


@pytest.mark.parametrize(
    "label,uncertain", [("resting", False), ("feeding", True), ("custom", False)]
)
def test_statistics_never_emit_interpretations(label, uncertain):
    predictions = [
        make_prediction(label=label, start=i * 2, end=i * 2 + 2, uncertain=uncertain)
        for i in range(100)
    ]
    metrics = compute_metrics(predictions, VIDEO, [(0, 10)], classes=[label])
    assert set(metrics) == {
        "time_budget",
        "behaviour_groups",
        "population",
        "timeline",
        "per_bird",
        "bouts",
    }
    assert metrics["time_budget"]["total_bird_seconds"] == 200
    assert metrics["time_budget"]["uncertain_share"] == (1 if uncertain else 0)


def test_class_subset_only_groups_available_labels():
    metrics = compute_metrics([make_prediction(label="feeding")], VIDEO, [], classes=["feeding"])
    assert set(metrics["behaviour_groups"]) == {"ingestive"}
    assert metrics["behaviour_groups"]["ingestive"]["members"] == ["feeding"]
    assert compute_metrics([], VIDEO, [], classes=["custom"])["behaviour_groups"] == {}


def test_a_birds_dominant_behaviour_is_never_uncertain():
    predictions = [
        make_prediction(track_id=1, label="feeding", start=0, end=2, uncertain=True),
        make_prediction(track_id=1, label="feeding", start=2, end=4, uncertain=True),
        make_prediction(track_id=1, label="resting", start=4, end=6),
        make_prediction(track_id=2, label="resting", start=0, end=2, uncertain=True),
    ]
    per_bird = per_bird_budgets(predictions)
    assert per_bird[1]["dominant"] == "resting"
    assert per_bird[1]["uncertain_share"] == pytest.approx(2 / 3, abs=1e-3)
    assert per_bird[2]["dominant"] is None


def test_bouts_at_a_tracks_ends_are_censored():
    predictions = [
        make_prediction(label="feeding", start=0, end=2),
        make_prediction(label="resting", start=2, end=4),
        make_prediction(label="resting", start=4, end=6),
        make_prediction(label="feeding", start=6, end=8),
        make_prediction(label="preening", start=8, end=10),
    ]
    bouts = bout_stats(predictions)
    # Feeding opens the track, so its first bout is censored; the second is complete.
    assert bouts["feeding"]["n_bouts"] == 2
    assert bouts["feeding"]["n_censored"] == 1
    assert bouts["feeding"]["mean_complete_duration_s"] == pytest.approx(2.0)
    assert bouts["resting"]["n_censored"] == 0
    # Preening closes the track: censored, so no complete bout to average.
    assert bouts["preening"]["n_censored"] == 1
    assert bouts["preening"]["mean_complete_duration_s"] is None


def test_an_uncertain_window_ends_a_bout():
    predictions = [
        make_prediction(label="feeding", start=0, end=2),
        make_prediction(label="feeding", start=2, end=4, uncertain=True),
        make_prediction(label="feeding", start=4, end=6),
    ]
    assert bout_stats(predictions)["feeding"]["n_bouts"] == 2


def test_no_frames_still_report_every_population_key():
    assert set(population_stats([])) == set(population_stats([(0.0, 3)]))


def test_bouts_next_to_uncertainty_or_a_gap_are_censored():
    predictions = [
        make_prediction(label="walking", start=0, end=2),
        make_prediction(label="feeding", start=2, end=4),
        make_prediction(label="feeding", start=4, end=6, uncertain=True),
        make_prediction(label="resting", start=6, end=8),
        make_prediction(label="walking", start=8, end=10),
        # Unseen from 10 s to 12 s.
        make_prediction(label="preening", start=12, end=14),
        make_prediction(label="walking", start=14, end=16),
    ]
    bouts = bout_stats(predictions)
    # Feeding may have gone on through the uncertain window; resting may have begun in it.
    assert bouts["feeding"]["n_censored"] == 1
    assert bouts["feeding"]["mean_complete_duration_s"] is None
    assert bouts["resting"]["n_censored"] == 1
    # The middle walking bout ends at the gap, preening starts after it.
    assert bouts["walking"]["n_censored"] == 3
    assert bouts["preening"]["n_censored"] == 1


def test_a_bout_between_two_others_is_complete():
    predictions = [
        make_prediction(label="walking", start=0, end=2),
        make_prediction(label="feeding", start=2, end=4),
        make_prediction(label="feeding", start=4, end=6),
        make_prediction(label="resting", start=6, end=8),
    ]
    feeding = bout_stats(predictions)["feeding"]
    assert feeding["n_bouts"] == 1 and feeding["n_censored"] == 0
    assert feeding["mean_complete_duration_s"] == pytest.approx(4.0)


def _spans(*windows):
    from khoroos.statistics.metrics import effective_intervals

    predictions = [make_prediction(start=a, end=b, label=f"w{i}") for i, (a, b) in enumerate(windows)]
    return [(p.label, round(s, 6), round(e, 6)) for p, s, e in effective_intervals(predictions)]


@pytest.mark.parametrize(
    ("windows", "expected"),
    [
        # Equal windows overlapping by half: split halfway between centres.
        ([(0, 2), (1, 3), (2, 4)], [("w0", 0, 1.5), ("w1", 1.5, 2.5), ("w2", 2.5, 4)]),
        # Equal windows with a gap: nothing is trimmed and the gap stays uncounted.
        ([(0, 2), (5, 7)], [("w0", 0, 2), ("w1", 5, 7)]),
        # The review's case: windows of different lengths that do not touch keep all their time.
        ([(0, 1), (2, 10)], [("w0", 0, 1), ("w1", 2, 10)]),
        # Different lengths that overlap: the halfway point (4.25) lies past the overlap,
        # so the split falls at its end and no time is lost.
        ([(0, 4), (3, 10)], [("w0", 0, 4), ("w1", 4, 10)]),
        # A short window inside a long one takes the time nearer its centre than the long one's.
        ([(0, 10), (2, 4)], [("w0", 0, 2), ("w1", 2, 4), ("w0", 4, 10)]),
        # Identical windows: the time is counted once, for the first.
        ([(0, 2), (0, 2)], [("w0", 0, 2)]),
    ],
)
def test_effective_intervals_match_values_worked_by_hand(windows, expected):
    assert sorted(_spans(*windows), key=lambda span: span[1]) == expected


def test_observed_time_is_the_union_of_the_windows():
    import random

    rng = random.Random(3)
    for _ in range(50):
        windows = []
        for _ in range(rng.randint(1, 8)):
            a = round(rng.uniform(0, 20), 2)
            windows.append((a, round(a + rng.uniform(0.2, 6), 2)))
        union, reach = 0.0, None
        for a, b in sorted(windows):
            if reach is None or a > reach:
                union += b - a
                reach = b
            elif b > reach:
                union += b - reach
                reach = b
        spans = _spans(*windows)
        assert sum(e - s for _, s, e in spans) == pytest.approx(union)
        ordered = sorted(spans, key=lambda span: span[1])
        assert all(x[2] <= y[1] + 1e-9 for x, y in zip(ordered, ordered[1:], strict=False))


def test_a_window_split_in_two_counts_once():
    predictions = [
        make_prediction(start=0, end=10, label="resting"),
        make_prediction(start=2, end=4, label="feeding"),
    ]
    budget = time_budget(predictions)
    assert budget["by_class"]["resting"]["n_windows"] == 1
    assert budget["by_class"]["resting"]["seconds"] == pytest.approx(8.0)
    assert budget["total_bird_seconds"] == pytest.approx(10.0)
