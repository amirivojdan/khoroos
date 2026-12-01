# Outputs

A command-line run and `AnalysisRunner.run()` write the same export bundle.

| File | Contents | Typical use |
| --- | --- | --- |
| `result.json` | Full versioned result: tracks, predictions with every class probability, and provenance | Archival and application integration |
| `metrics.json` | Behavior time budgets, population summaries, bouts, and timelines | Summary reporting |
| `predictions.csv` | One row per classified track window | Statistical analysis |
| `time_budget.csv` | Flock-level row per behaviour | Ethogram and budget reporting |
| `per_bird.csv` | Approximate per-track behaviour shares, uncertain share and dominant behaviour | Exploratory individual-level analysis |
| `heatmap.png` | Where birds spent their time, over a grey frame of the video | Figures and visual review |
| `heatmaps.npz` | The heat map's densities, for all bird-time and each behaviour | Zone analysis and custom figures |
| `annotated.mp4` | Optional rendered boxes and labels | Sharing and visual review |

The heat maps are written when at least one bird was tracked. `heatmaps.npz` is a NumPy
archive. `all` is the time of every tracked bird, whether or not it had a clip classified.
`behaviour_0`, `behaviour_1`, ... are one per behaviour, from the classified clips, in the
order of the labels in `behaviours`, so a label can be any text. Each is `(rows, columns)`
of bird-time in blocks of `meta_bin_px` source pixels, made with spots spread over
`meta_spread` of each bird's size; the values are not seconds per zone (see
[where birds spend their time](interpreting-results.md#where-birds-spend-their-time)).
`heatmap.png` shows `all`. In Python:

```python
from khoroos.statistics.heatmap import load_heatmaps

everyone, behaviours, meta = load_heatmaps("heatmaps.npz")
feeding = behaviours["feeding"]
```

`khoroos.statistics.heatmap.activity_density` computes a map for any settings.

A run writes all of these files but the annotated video into a scratch folder first and
moves them into its output folder only once every one is written, so a failure part-way
leaves the earlier run's files as they were. Then it removes the files of this list that an
earlier run left and this run did not replace, so the folder never mixes two recordings'
results. Other files in
the folder are left alone. A run refuses to start when the video it would analyse is one of
these files in its output folder, such as an earlier `annotated.mp4`, even through a link.

`heatmaps.npz` records its layout in `format_version`; `load_heatmaps` also reads the 0.4.0
layout, which named each behaviour's array by its label and stored no version.

When the annotated video cannot be made (for example, the encoder fails), a command-line run
fails after writing the other files. In the web interface the analysis still completes,
without the video, and the results page says what went wrong.

## Optional tracklet exports

Set `AnalysisParams.raw_tracklets_dir` or `AnalysisParams.classified_tracklets_dir` to
enable clip exports independently. The CLI accepts these through `--set`, for example:

```bash
khoroos analyze farm.mp4 -o results/ --set raw_tracklets_dir=clips/raw --set classified_tracklets_dir=clips/classified
```

Each chosen root gets a unique `<video-name>-<run-id>` subfolder. Raw MP4s and JSON sidecars
are saved directly inside it; classified clips and sidecars go into behavior subfolders.
Custom labels that contain path separators or other special characters receive a safe,
disambiguated folder name; their exact labels remain in the JSON. Below-threshold predictions
go into `uncertain`.

These are accepted action windows, not complete bird trajectories or rejected candidate
windows. The exported frames are the cropped RGB frames passed to the classifier, before
its preprocessing, encoded as H.264. Temporal sampling matches inference, and playback rate
preserves the source window's duration. Odd crop dimensions are padded by one edge pixel for
MP4 compatibility. Encoding is lossy; these files are not lossless tensor archives.

Each sidecar records the source filename, track ID, source start/end times, frame indices of
the source window (before sampling), encoded frame count, crop dimensions, and playback rate.
Classified sidecars additionally include the assigned label, uncertainty flag, confidence,
representative box, top predictions, and all returned class probabilities.

The actual run directories are recorded in `result.json` under `params.tracklet_exports`.
Raw clips are saved before their batch is classified, so they remain available if classification
fails. Completed files from failed or cancelled runs are retained. Normal web job cleanup does
not remove exports stored outside the managed jobs directory.

## Result schema

`result.json` includes a `schema_version`. Breaking changes to its serialized structure require
a version change, so downstream consumers should check this field before parsing.

The top-level object contains:

- `video`: source metadata and analyzed duration
- `params`: effective analysis parameters
- `model`: checkpoint provenance, classes, and reliability metadata
- `tracks`: time-indexed bird boxes
- `predictions`: labels, confidence, alternatives, and boxes for each window
- `metrics`: aggregated budgets, population statistics, bouts, and timelines
- `warnings`: problems detected during the run that may affect the results, such as most
  candidate clips being rejected or no detections inside the region of interest
- `summary`: routine figures about the run: detections inside and outside the region of
  interest, accepted and rejected clips by reason, tracks and how many had a clip
  classified (`tracks_classified`; `tracks_without_clips` counts the others by the reason
  most of their clips failed), tracks lost (`lost_tracks`; nearly every
  flock video loses some, as birds leave the view or are hidden), and the tracker's memory in
  frames (`track_max_age_frames`)
- `frame_counts`: time-indexed bird counts
- `runtime_s`: total analysis runtime

Coordinates are expressed as `(x1, y1, x2, y2)` pixels in the source-video coordinate system.
Times are expressed in seconds, computed as frame index divided by the video's frame rate.
Khoroos assumes a constant frame rate: in a variable-frame-rate recording (common from phones
and some recorders) times, windows and the overlay drift from the footage. Convert such a
video first, for example `ffmpeg -i in.mp4 -fps_mode cfr -r 25 out.mp4`.

`result.json` is the archival form: each prediction keeps every class's probability
(`probabilities`) besides the leading three (`top_k`), so classes can be regrouped or
probabilities analysed later. The web interface's own copy keeps only the leading three.
`provenance` records the Python and package versions, the devices, and each model's
checkpoint and format. For a local checkpoint it adds the SHA-256 of the weight file
(`sha256`), or, when the weights span several files, of each under `files`: every shard the
index names, and every external-data file the ONNX model refers to. Files the model does not
load, such as configuration and processor settings, are not hashed. A published model is
identified by repository and revision in `model`.

In `metrics`, shares come in two kinds, named for what they divide by. In `time_budget`,
`share` is of all observed bird-time, uncertain time included, and `share_of_confident` of
confidently labelled time only. Behaviour groups (`behaviour_groups`) give only
`share_of_confident`, since uncertain time belongs to no group. Per-bird `by_class` shares are
of the track's observed time, with `uncertain_share` alongside; `dominant` is the behaviour
with the most confidently labelled time, or empty when all of it was uncertain.

Each behaviour in `bouts` has `n_bouts`, `mean_duration_s` and `total_s` over every bout,
`n_censored`, the bouts with an end not seen (at the start or end of their track, a gap, or an
uncertain window), and
`mean_complete_duration_s`, the mean of the others (null when there are none); see
[counts and bouts](interpreting-results.md#counts-and-bouts).

## Uncertain predictions

When the best action probability is below `min_confidence`, the prediction label is
`uncertain`, its `uncertain` flag is true, and the leading class probabilities remain available
in `result.json`. Do not silently discard uncertain time when computing a custom budget.

## Per-bird caution

A bird identifier represents a track, not a permanently identified animal. Occlusion and dense
flocks can cause identity switches. Flock-level summaries are more robust than comparisons
between individual track identifiers.
