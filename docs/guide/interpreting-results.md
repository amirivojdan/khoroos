# Understanding the statistics

Khoroos extracts measurements from detections, tracks, and model-assigned behavior labels.
It does not infer welfare status or recommend interventions.

## Duration and proportions

`time_budget.total_bird_seconds` is the combined observation duration across tracks.
Classification windows overlap, so each moment a window covers is counted once, for the
covering window whose centre is nearest. Windows of one length, as Khoroos makes them, split
each overlap halfway between their centres; windows of different lengths (from a custom
window builder) split only where they overlap, and a short window inside a long one takes its
own time from it. Budgets thus count no bird-time twice and drop none a window covers. Gaps
remain unobserved.

Each class has a duration, a share of all observed time, a share of confidently labeled time,
and a window count. Uncertain time remains a separate category. Proportions describe the
sampled track windows, not the entire flock or all frames in a recording.

## Counts and bouts

Population statistics summarize raw detections on sampled frames. Track count is the number
of confirmed trajectories, not a verified count of unique animals.

Bouts combine adjacent same-label intervals within a track. Reported bout counts and durations
depend on the window size, sampling stride, confidence cutoff, and tracking continuity.

A bout is *complete* when both its ends were seen: another behaviour came right before it and
another right after. Any other bout is *censored*: the bird may have kept doing it through
time when no behaviour was seen, before the track began or after it ended (the start or end
of the recording, the bird coming into view or leaving it, a broken track), across a gap in
the track, or through an uncertain window. Its recorded length is only a lower bound, so
averaging it with complete bouts shortens the mean, more so on short recordings, broken
tracks and uncertain footage. Quote `mean_complete_duration_s`, the mean of complete bouts, and report `n_censored`
with it; the web interface shows the complete-bout mean.

## Where birds spend their time

The heat map of all bird-time comes from the tracks: each detection of a tracked bird adds
the time until its next detection (at most the detector's spacing) as a Gaussian spot
centred on its box, so every tracked bird counts, classified or not. A behaviour's heat map
comes from the classified windows: each adds its share of observed bird-time, with
overlapping windows split as in the time budget, as a spot centred on its representative box.
Spots spread over a fraction of the box's size (the **Smoothing** setting) and peak at their
seconds whatever the bird's size, so colour reads as time spent there. Uncertain windows
count toward no behaviour. The map is relative: its darkest colour is the busiest spot of
that video, so compare where activity happens, not how much, between recordings.

A spot keeps its seconds as its peak height, not as its total, so the map does not preserve
time: summing a zone's cells in `heatmaps.npz` does not give the bird-seconds spent there,
and a large, near bird adds more to the sum than a small, far one for the same time. For
time per zone, count the tracks' boxes or the predictions' boxes inside the zone instead.

Only birds with a classified clip appear in the behaviour maps and in every behaviour
statistic: the time budget, bouts, timelines and per-bird figures. A bird whose clips all
failed the quality checks, most often because its box is smaller than `min_crop_size`
(100 px by default) far from a wide-angle camera, is tracked but never classified. When that
is most of the tracked birds, the run's warnings say so, and `summary.tracks_classified`
gives the count; the behaviour statistics then describe the larger, nearer birds, not the
flock. Lowering `min_crop_size` classifies smaller birds, but the behaviour models'
accuracy on such small crops has not been measured.

The windows' boxes are in `result.json` (`predictions[].box`) and `predictions.csv`
(`box_x1` to `box_y2`, in video pixels), with `start_s` and `end_s`, so the same map, or
time spent in zones you draw around feeders and drinkers, can be computed from either. No
interpretation is attached to the spatial distribution.

## Model metadata and processing notes

Confidence, uncertain share, and observation duration document how measurements were produced.
`warnings` lists problems that may affect the results; routine figures such as lost tracks
and region-of-interest counts are in `summary` (see [outputs](outputs.md#result-schema)).
Per-class evaluation F1 and test support are included only when supplied in a checkpoint's
`model_card.json` or by an injected classifier; a Hugging Face README alone does not supply
these values. Warnings report problems such as no tracks or most clips rejected. They do not
produce domain alerts.

## Schema migration

Result schema **3.0** (Khoroos 0.4.0):

- `metrics.spatial` and the `occupancy_cell` setting are removed; the occupancy grid is
  replaced by the heat maps (`heatmap.png`, `heatmaps.npz`).
- Behaviour groups report `share_of_confident` in place of `share`; the value is unchanged.
- Routine figures move from `warnings` to the new `summary`: the region-of-interest counts
  and `lost_tracks`. `warnings` keeps only problems.
- Per-bird entries add `uncertain_share`, and `dominant` is never `uncertain`.
- Bouts add `n_censored` and `mean_complete_duration_s`.
- `track_max_age_seconds` (default 0.6 s) sets the tracker's memory; `track_max_age`
  (frames) is derived from it and the video's frame rate unless set, and is recorded.

Result schema **2.0** removes `metrics.indicators`, `metrics.alerts`, and `metrics.thresholds`.
Descriptive behavior groups use `maintenance` in place of `comfort`.
`khoroos.statistics` replaces `khoroos.welfare`; update metrics and export imports.
`WelfareThresholds`, `thresholds_from_overrides`, the `thresholds` Python argument, and the
CLI `--threshold` option have been removed. Custom metrics callables receive only
`classes`, `behaviour_groups`, and `bin_seconds` as keyword options after predictions, video,
and frame counts.
