# Web interface

Complete [installation and model download](../getting-started.md), then launch the server:

```bash
khoroos ui
```

Open `http://127.0.0.1:8000`, choose a video, select a detail level, and start the analysis.
While it runs, the page shows the whole run's progress and the step it is on, such as
"Step 2 of 7 Detect birds (D-FINE-L): 120 of 750 frames · 35 frames/s". The seven steps
are: read the video, detect birds, track each bird, cut a clip around each bird, recognize
behaviors, compute statistics, and save the results.

## Choose a device

Use **Run on** before starting an analysis to select **Automatic**, **CPU**, an available
GPU (listed by index and model name), **Apple GPU** when available, or **All N GPUs** when
the server has more than one. Automatic prefers CUDA, then Apple GPU, then CPU — always a
single device. CPU inference can be slow.

The list describes hardware visible to the Khoroos server, not the computer displaying
the browser. In Docker, only GPUs exposed to the container appear, and GPU indices are
local to that container.

The initial selection follows the server's `--device` or `KHOROOS_DEVICE` setting. For example:

```bash
khoroos ui --device cuda:1
```

Each queued job keeps its selected device, and both models run on that device. Jobs still
run one at a time. Consecutive jobs on the same device reuse loaded models; switching
devices reloads them and adds startup time. Unavailable selections are rejected, and
execution errors are reported instead of silently falling back to another device.

**All N GPUs** splits one analysis across every GPU rather than running several jobs at
once: each batch is divided between the GPUs and reassembled in order, so the analysis is
the same and the run is faster. A job created this way reports the devices it resolved to,
such as `cuda:0,cuda:1`. Because the batch is divided rather than duplicated, the batch
sizes under advanced settings remain totals across all the GPUs — see
[using several GPUs](configuration.md#using-several-gpus).

Applications embedding a custom runner must configure its device directly; the web worker
does not relocate or replace injected models when a different device is requested.

## Choose the models

**Analysis pipeline** shows the steps every video passes through, from the video to the
statistics, with a model to choose for each:

1. **Detect birds**: one of the eight published detectors, with the server's own
   (`--detector-model` or `KHOROOS_DETECTOR_MODEL`) selected. Its note gives the detector's
   size, test-set AP and default confidence; see
   [detectors and formats](configuration.md#detectors-and-formats).
2. **Track each bird**: one of the six [trackers](configuration.md#trackers).
3. **Recognize behaviors**: VideoMAE Small, Base or Large, with the server's own
   (`--action-model` or `KHOROOS_ACTION_MODEL`) selected. Its note gives the model's
   macro-F1 on the test set and on farms it was not trained on; see
   [action models and formats](configuration.md#action-models-and-formats).

The choices appear in the copyable command as `--detector-model`, `--tracker` and
`--action-model`. Changing the detector or behavior model between jobs or previews reloads
the models. A picker is replaced by a note when the server uses its own checkpoint or
repository for that step.

The first analysis or preview with a model this server has not used before downloads it.
The page says so while it waits, naming the model and how many megabytes have arrived; an
analysis fetches both of its models before it starts reading the video.

## Preview the detector and tracker

A full analysis can take longer than the video. **Preview and region of interest** shows
what the settings do on the chosen video first, using the same detector, tracker and
filtering as the analysis:

- **Frame at** chooses the moment to look at.
- **Detect birds in this frame** draws the detector's boxes with their scores. Boxes that
  reach the detector confidence are solid; weaker ones, down to 0.10, are dashed. The
  **Detector confidence** slider sets the analysis's threshold and redraws at once, without
  running the detector again. Once detections are shown, moving to another frame or
  choosing another detector detects again.
- **Track birds for 5 s from here** detects and tracks five seconds from that moment, as
  the analysis would with the chosen detail level, tracker and region, and plays the clip
  with each track's ID. The summary counts the tracks and how many began more than a
  second in: each is a bird coming into view or a track that broke and restarted under a
  new ID. Play or step through the clip to check that IDs stay on their birds. A changed
  setting marks the clip as out of date.

The first preview sends the video to the server, with its progress shown, and loads the
detector; later previews take about a second, and the analysis reuses the uploaded copy
instead of uploading the file again. While an analysis is running, previews are refused
until it finishes.

## Restrict the analysis to part of the frame

Mark the area to analyse on the preview frame, and **Clear region** to go back to the whole
frame:

- **Click** to place a corner. After three, the region closes; each further click adds a
  corner to the nearest edge.
- **Drag** on a frame with no corners for a rectangle.
- **Drag a corner** to move it, or select it and use the arrow keys (with Shift for larger
  steps).
- **Double-click a corner**, or select it and press Delete, to remove it.

Outside the region the frame is dimmed. A bird counts when the centre of its box falls
inside; with detections shown, the summary says how many are inside the region. The corners
are kept as fractions of the frame, so the region means the same thing on a recording of
any resolution, and it appears in the copyable command as `--roi 'x,y;x,y;...'`.

The results player shows the saved region as a dashed cyan outline. It stays visible
when **Show tracks** is off and when viewing the annotated video, and follows the picture
as the player is resized.

Until a preview runs, the frame is decoded in the browser from the file you selected, so
nothing is uploaded. Browsers read fewer video containers than Khoroos does; when one cannot
be shown, the page says so, and a detection or tracking preview shows frames that Khoroos
decoded instead.

See [region of interest](configuration.md#region-of-interest) for what the setting does to
the pipeline.

Under advanced options, **Behaviors of interest** lists the active classifier's behaviors
as checkboxes. All are selected by default; clear the selection and click the behaviors
you want, or uncheck those you do not need. Select at least one behavior. If model metadata
is not installed yet, analysis includes all behaviors; reload after the first analysis to
make the choices available.

## Save tracklet clips

In **Advanced settings**, enable **Save raw tracklets**, **Save classified tracklets**, or
both. Each checkbox reveals its own destination field and **Browse** button. Browse folders
on the machine running Khoroos, or type a new directory to create when analysis starts.

The defaults are `KHOROOS_CACHE_DIR/tracklets/raw` and
`KHOROOS_CACHE_DIR/tracklets/classified` (normally under `~/.cache/khoroos`). Each analysis
creates a unique subfolder so repeated runs do not overwrite clips. These defaults also
live in the persistent data volume when using the provided Docker Compose configuration.
In Docker, custom destinations must be paths inside the container; use a bind mount to
save directly into a host folder.

Raw exports contain the cropped, temporally sampled clips supplied to the classifier.
Classified exports contain those same clips grouped into predicted behavior folders,
including `uncertain`, with a JSON file containing predictions and source information beside
each MP4. Labels are not burned into the video. See [Outputs](outputs.md) for format details.

Both options are off by default. Saving clips adds encoding time and disk usage. Completed
results display the actual export directories. Saved clips remain after the web job expires
or is deleted, and partial runs can leave completed clips for review.

## Review results

The results page pairs the video with a behaviour timeline. Select a point on the timeline to
seek the video, or select a bird row to [follow that bird](#follow-one-bird). Tracks and recognized behaviours
are rendered in the browser, so seeking does not require a pre-rendered overlay.

Windows below the configured confidence threshold are left unmarked in the video and are
reported as `uncertain` in the data exports.

**Notes on this run**, above the figures, lists the run's warnings, such as most candidate
clips being rejected, and anything that failed after the analysis: when the annotated video
or the result files cannot be written, the analysis still completes and the note says why.
Downloads under **Export** include the heat map as a picture and, per behaviour, as arrays;
see [Outputs](outputs.md).

Switches above the video choose what is drawn over it:

- **Show tracks**: a square at the centre of every tracked bird, in the colour of its route,
  and a box labelled with the bird's ID, behaviour and confidence while a behaviour was
  confidently recognised.
- **All routes**: every track's whole route, each in its own colour. Colours repeat across a flock; they only tell neighbouring routes apart. Hover a route for
  its bird, when it was tracked and what it did most; click it to
  [follow that bird](#follow-one-bird). The routes fade while a bird is followed, so its own
  route stands out.
- **Heat map**: where birds spent their time. **All tracked birds** counts every tracked
  bird, classified or not; a behaviour counts the clips classified as it, each clip's share
  of bird-time (overlapping clips split as in the time budget). Each is a soft spot centred
  on the bird and sized from its own box, so birds near the camera make larger spots than
  birds at the back. Darker blue means more time; the footage turns grey underneath so the
  heat reads over any lighting. Below the video, **Heat of** switches between all tracked birds
  and one behaviour at a time, and **Smoothing** sets how far each spot spreads, from a
  tenth of a bird's size (sharp) to a whole bird (smooth). Hover for the time spent within
  a bird's width of the pointer. See
  [interpreting results](interpreting-results.md#where-birds-spend-their-time).

The layers combine: the heat map lies under the routes, which lie under the boxes, and the
region of interest stays outlined. Clicking a route acts on the route instead of playing or
pausing the video; anywhere else, and on the video's own controls, clicks work as usual.

### Follow one bird

Select a bird's row in the individual timeline, or click its route, to follow it; select
the row again, or the × on the **Following bird** chip, to stop. While a bird is followed:

- **The video** draws its whole route under its box, coloured by what it was doing (the
  timeline's behaviour colours; grey where it was uncertain or not classified): faint where
  it is still to go, solid where it has been, with a ring where its track starts and a
  square where it ends. Hover the route for when the bird was at that spot; click to jump
  the video to the start of that visit.
- **The time budget** shows that bird's budget instead of the flock's.

A route is the tracker's, not necessarily the bird's whole stay in view: when a track
breaks, the same bird carries on under a new ID, so a route that ends in the middle of the
pen often continues as another bird's route.

## Network access

The server binds to localhost by default. To access it from another device on a trusted
network:

```bash
KHOROOS_ALLOWED_HOSTS=192.168.1.20,farm-pc khoroos ui --host 0.0.0.0 --port 8000
```

The server answers only to the names it is reached by: on localhost, `localhost`,
`127.0.0.1` and `::1`; otherwise also its bind address and the names listed in
`KHOROOS_ALLOWED_HOSTS` (comma-separated; `*` for any). It also refuses requests that change
something (starting, cancelling or deleting jobs, uploads, previews) sent from another
website's page. Together these stop a page open in your browser from driving Khoroos or
reading your files through it. Scripts and `curl` are unaffected.

!!! danger "No built-in authentication"

    Khoroos does not authenticate web users. Do not expose the server to the public internet.
    Put it behind an authenticated reverse proxy if remote access is required.

A tunnel or reverse proxy forwards requests under its own name, which the server has to
answer to: add it to `KHOROOS_ALLOWED_HOSTS` (for a Cloudflare quick tunnel, the
`*.trycloudflare.com` name it prints). A quick tunnel's address is public and unprotected,
so anyone who learns it can use the server; for anything beyond a short test, use a named
tunnel behind Cloudflare Access or another login.

Progress reaches the page as a stream of updates. Some proxies hold such a stream back until
it ends (Cloudflare's quick tunnels do not support it at all). The page notices when no
update has arrived for a few seconds and asks the server for the job's progress every second
instead, so progress still shows, a little more coarsely.

## Storage

Uploads and result files are stored below the configured cache directory. A video uploaded
for previews is deleted once it has gone unused for `KHOROOS_JOB_TTL_HOURS` and no job uses
it. The job list and
queue live in memory: restarting the server clears the list and interrupts pending work.
Saved files remain on disk but are not restored into the UI. Export needed results before
restarting.

During a server session, terminal jobs expire `KHOROOS_JOB_TTL_HOURS` after completion.
The worker checks between analyses and every minute while idle. Files left from earlier
sessions are not automatically cleaned up. See
[Configuration](configuration.md).
