# Changelog

## 0.6.0

### Added

- `--decode-device` / `KHOROOS_DECODE_DEVICE` decodes videos on the GPU (`cuda`,
  `cuda:<index>`) instead of the CPU. Off by default: GPU-decoded pixels differ slightly
  from the CPU-decoded frames the models were trained on. Results record it in
  `provenance.decode_device`.

### Changed

- The classify stage decodes much faster, and the GPUs no longer wait on one CPU thread.
  FFmpeg now picks its own decoding thread count (torchcodec's default was one thread).
  Clips are decoded 32 at a time in time order, in one forward pass that shares frames
  between overlapping clips, while the models classify the previous group. On a 1080p
  video with a keyframe every 12.5 s, clip extraction went from 1.8 to 30 clips per second,
  with identical clips. `extract_clips` does the same for scripts; `VideoSource` takes
  `num_threads`.

## 0.5.0

### Added

- The web interface says when it is downloading a model, which one, and how far it has
  got, both during an analysis (as a "download" stage) and while a preview waits
  (`GET /api/downloads`). An analysis fetches both of its models before it starts, rather
  than the behaviour model part-way through. `AnalysisRunner.fetch_models()` and
  `khoroos.models.registry.reporting_downloads` do the same for scripts.

### Changed

- `heatmaps.npz` names each behaviour's array `behaviour_0`, `behaviour_1`, ... in the order
  of the new `behaviours` label array, so any label works; `all` and the `meta_*` settings
  are unchanged. `khoroos.statistics.heatmap.load_heatmaps` reads it back by label, and
  `behaviour_densities` replaces `activity_densities` (which mixed in `all`).
- A bout counts as complete only when another behaviour was seen right before and right
  after it. Bouts next to an uncertain window or a gap in the track are now censored too, not
  only those at the ends of their track, so `mean_complete_duration_s` averages fewer bouts.
- `heatmaps.npz` stores `format_version` (2); `load_heatmaps` reads the 0.4.0 layout too.
- Once a run has written its files, it removes those an earlier run left in its output folder
  (`result.json`, the CSVs, the heat maps, `annotated.mp4`) that it did not replace; other
  files are left alone.
- Provenance lists the digest of every file of a local checkpoint split into shards or kept
  with ONNX external data, under `files`, reading the external-data files from the model.
- A checkpoint counts as complete only with every shard its index names, every external-data
  file its ONNX model refers to, and, for an action model, its processor settings. A
  download fetches any it left out.
- Each moment goes to the covering window whose centre is nearest. For windows of one
  length, as Khoroos makes them, nothing changes; windows of different lengths no longer
  lose time they alone covered.

### Fixed

- Deleting a job could still delete a video staged for previews, or, for a video picked from
  the server inside the staged folder, that folder and everything in it. The job manager now
  deletes only files it made itself, once no job or staged video refers to them, and never a
  file it did not make, whatever folder it is in.
- A behaviour named `file` stopped the heat-map export, and one named like a `meta_` key or
  `all` lost its map.
- A heat-map failure other than a disk error failed a web job instead of being reported.
- The tracked bird-time heat map counted time past the end of the analysed part.
- Building a heat map allocated a full grid per detection.
- A run could delete the video it analysed, when that video was named like one of its
  outputs (an earlier `annotated.mp4`) in its output folder. Such a run is now refused.
- Discarding a video while a preview of it ran could delete the file under the preview.
- A video whose deletion failed was never tried again; it now is, at the next cleanup.
- Deleting a job removed its folder even while another job, staged video or preview used a
  file in it, such as its annotated video picked as another job's input. The folder now
  stays until nothing uses it.
- A failure while writing the heat maps left the new tables beside the earlier run's heat
  maps. All of a run's files are now written before any is moved into the output folder.
- Behind a proxy that holds the progress stream back, such as a Cloudflare quick tunnel,
  the page showed no progress until the analysis finished. A stream silent for a few
  seconds is now replaced by asking the server for the job's status every second; the
  server repeats the status every 5 s while a job is quiet, so a working stream never falls
  silent that long.
- When the progress stream dropped during an analysis, the page stopped updating. It now
  checks the job, waiting longer each time while the server is unreachable, reconnects while
  the analysis runs, and reports a failed, cancelled or expired job.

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
  window. On the Big Broiler pens it now rejects about 0.3% of the windows it used to keep.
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
