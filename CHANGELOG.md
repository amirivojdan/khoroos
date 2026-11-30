# Changelog

## 0.4.0

Result schema 3.0; see [schema migration](docs/guide/interpreting-results.md#schema-migration).

### Added

- D-FINE detectors (N, S, M, L, X); D-FINE-L is the default.
- Detector and tracking previews in the web interface, a polygon region of interest, and
  five trackers from the `trackers` package (ByteTrack, OC-SORT, BoT-SORT, C-BIoU, McByte).
- Layers over the results video: an activity heat map (by behaviour, with adjustable
  smoothing), every bird's route, and the followed bird's route coloured by behaviour.
- `heatmap.png` and `heatmaps.npz` in every export bundle, and
  `khoroos.statistics.heatmap` to compute heat maps in Python.
- `khoroos analyze` takes several videos or folders, loading the models once.
- Bouts report `n_censored` and `mean_complete_duration_s`; per-bird results report
  `uncertain_share`.
- `summary` in results for routine figures (region counts, lost tracks, clips, tracker memory).
- `track_max_age_seconds` (default 0.6 s): the tracker's memory in seconds, so it behaves the
  same at any frame rate. At 25 fps it equals the previous 15 frames.
- The results page lists the run's warnings and anything that failed after the analysis.
- A warning, and `summary.tracks_classified`, when most tracked birds never had a clip
  classified, so the behaviour statistics describe only some of the birds.
- `result.json` keeps every class's probability per prediction, and `provenance`: package
  versions, devices, and the SHA-256 of a local checkpoint's weights.

### Changed

- The web server refuses requests addressed to other host names and state-changing requests
  from other websites. `KHOROOS_ALLOWED_HOSTS` names further hosts.
- A failed annotated video no longer fails a web job, and cancelling now stops its rendering.
- Behaviour groups report `share_of_confident` in place of `share`.
- The heat map of all bird-time counts every tracked bird, from the tracks, not only the
  birds with a classified clip; behaviour heat maps still come from classified clips.
- The web viewer, the annotated video and the statistics agree on which clip a moment
  belongs to: overlapping clips split halfway between their centres, and a moment held by an
  uncertain clip shows no behaviour. Before, the viewer and the video could show a behaviour
  the statistics counted as uncertain.
- Exports are written complete or not at all; a failure leaves no truncated file.
- The window coverage check counts the detector frames on which the bird was actually
  detected. It used to count frames filled in between detections, so it never rejected a
  window. On the Big Broiler pens it now rejects about 0.1% of the windows it used to keep.
- Cancelling after the analysis skips the annotated video and keeps the finished analysis.
- A bird's `dominant` behaviour is never `uncertain`.
- `warnings` keeps only problems; region counts and lost tracks move to `summary`.
- `analyze_video` releases the models it loaded.
- The fading trails are gone from the results video, the tracking preview and the annotated video; a square in the track's colour marks the centre of every tracked bird instead.

### Removed

- The occupancy grid: `metrics.spatial`, the `occupancy_cell` setting and `--occupancy-cell`.
- The `/api/jobs/{id}/frame` endpoint.

### Fixed

- Two uploads of the same file could share, and so overwrite or delete, one copy.
- Deleting a job could delete a video another job used, or one picked from the server that
  happened to lie in the jobs folder. A job now deletes only a video uploaded for it, and only
  when no other job uses it. Interrupted uploads are removed.
- `population` lacked `median` when no frame had been analysed.
- Custom behaviour labels were inserted into the budget table without escaping.
