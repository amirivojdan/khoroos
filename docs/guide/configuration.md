# Configuration

Khoroos has two layers of configuration:

| Layer | Scope | How to set it |
| --- | --- | --- |
| Process settings | Device, paths, cache, and web server | `KHOROOS_*` environment variables |
| Analysis parameters | Detection, tracking, clips, and classification | Preset, CLI `--set`, or `AnalysisParams` |

## Environment variables

Every `Settings` field has a `KHOROOS_`-prefixed environment variable.

| Variable | Default | Purpose |
| --- | --- | --- |
| `KHOROOS_DEVICE` | `auto` | `cuda`, `cpu`, `mps`, automatic selection, or several devices: `all` / `cuda:0,cuda:1` |
| `KHOROOS_DECODE_DEVICE` | `cpu` | Where videos are decoded: `cpu`, or `cuda` / `cuda:<index>` for the GPU's decoder; see [decoding on the GPU](#decoding-on-the-gpu) |
| `KHOROOS_USE_BF16` | `true` | Use bfloat16 autocast on CUDA |
| `KHOROOS_CACHE_DIR` | Platform cache directory | Model, upload, and job storage |
| `KHOROOS_DETECTOR_MODEL` | `dfine-l` | Detector: `yolox-s`, `yolox-m`, `yolox-l`, `dfine-n`, `dfine-s`, `dfine-m`, `dfine-l`, `dfine-x` |
| `KHOROOS_DETECTOR_FORMAT` | `auto` | Detector weight format; see [detectors and formats](#detectors-and-formats) |
| `KHOROOS_DETECTOR_REPO` | unset | Custom Hugging Face detector repository, replacing the detector's |
| `KHOROOS_ACTION_MODEL` | `videomae-base` | Action model: `videomae-small`, `videomae-base`, `videomae-large` |
| `KHOROOS_ACTION_FORMAT` | `auto` | Action weight format; see [action models and formats](#action-models-and-formats) |
| `KHOROOS_ACTION_REPO` | unset | Custom Hugging Face action repository, replacing the action model's |
| `KHOROOS_DETECTOR_PATH` | unset | Local detector checkpoint directory |
| `KHOROOS_ACTION_PATH` | unset | Local action checkpoint directory |
| `KHOROOS_HOST` | `127.0.0.1` | Web bind address |
| `KHOROOS_PORT` | `8000` | Web port |
| `KHOROOS_ALLOWED_HOSTS` | none | Further host names the web interface answers to, comma-separated; `*` for any. See [network access](web-interface.md#network-access) |
| `KHOROOS_MAX_UPLOAD_MB` | `4096` | Maximum web upload size |
| `KHOROOS_JOB_TTL_HOURS` | `24` | Hours to retain terminal web jobs after completion, within a server session |

For example:

```bash
KHOROOS_DEVICE=cpu khoroos analyze farm.mp4 --output results/
KHOROOS_ACTION_REPO=my-account/my-classifier khoroos models download
```

Boolean settings accept values supported by Pydantic settings, such as `true` and `false`.

## Model sources

By default, both models come from the public Hugging Face repositories of the selected
detector and action model.
Run `khoroos models download`; no login or token is required for these models.
`khoroos models status` shows the checkpoint paths that inference will use.

If you select a private replacement repository, authenticate with `hf auth login` or set
`HF_TOKEN` with read access to that repository.

Hub snapshots are cached under `KHOROOS_CACHE_DIR/weights`, separated by repository and
revision. A cached checkpoint is reused offline. Changing a repository setting selects that
repository's cache; the old `weights/detector`, `weights/action`, and `notebooks/checkpoints`
directories are ignored.

For a custom local model, explicitly set `KHOROOS_DETECTOR_PATH` or `KHOROOS_ACTION_PATH`,
or pass `checkpoint=` to the model constructor. Explicit paths take precedence over the Hub.
Unset these variables to return to the default repositories.

A checkpoint, local or cached, counts as complete only with every file its weights are read
from: `config.json`, the action model's processor settings (`video_preprocessor_config.json`
or `preprocessor_config.json`), the chosen format's weight file, every shard a
`*.index.json` names, and every external-data file an ONNX model refers to. An incomplete
local checkpoint is refused with the files it lacks; an incomplete download fetches them.

## Detectors and formats

Khoroos finds birds with one of eight detectors fine-tuned on ChickenDet: three YOLOX and
five D-FINE sizes. AP is COCO box AP (IoU 0.50–0.95) on the ChickenDet test set, a commercial
house that none of the detectors saw in training, measured through Khoroos (YOLOX with its
overlap removal at IoU 0.65, D-FINE without it, as each is designed to run). F1 counts a
detection as correct at IoU 0.5, at the detector's default confidence. Big Broiler F1 is the
same measure on the 15 fully annotated pen videos of the public Big Broiler dataset (other
farms, cameras and bird ages), without further training. Time is the whole detection step
(scaling, model and overlap removal) per 1280×720 frame in batches of 16, on an NVIDIA GB10
and its 20-core Arm CPU, in the format `auto` picks there: FP16 on the GPU, and on the CPU
INT8 ONNX (FP32 ONNX for D-FINE-N and S, where INT8 is no faster).

These figures describe each detector as evaluated. An analysis runs both families with
overlap removal at `nms_threshold` (0.60 by default), including D-FINE, so its detections
can differ slightly from the evaluated ones.

| `KHOROOS_DETECTOR_MODEL` | Model | Parameters | AP | AP50 | F1 | Big Broiler F1 | GPU ms | CPU ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolox-s` | YOLOX-S | 8.9 M | 0.791 | 0.970 | 0.946 | 0.838 | 3.3 | 44 |
| `yolox-m` | YOLOX-M | 25.3 M | 0.802 | 0.967 | 0.941 | 0.830 | 5.8 | 83 |
| `yolox-l` | YOLOX-L | 54.1 M | 0.835 | 0.971 | 0.948 | 0.864 | 7.6 | 137 |
| `dfine-n` | D-FINE-N | 3.7 M | 0.778 | 0.955 | 0.929 | 0.893 | 4.4 | 39 |
| `dfine-s` | D-FINE-S | 10.2 M | 0.826 | 0.958 | 0.925 | 0.847 | 5.8 | 86 |
| `dfine-m` | D-FINE-M | 19.2 M | 0.836 | 0.967 | 0.941 | 0.916 | 9.8 | 105 |
| `dfine-l` (default) | D-FINE-L | 30.7 M | 0.860 | 0.972 | 0.947 | 0.923 | 11.7 | 137 |
| `dfine-x` | D-FINE-X | 61.5 M | 0.860 | 0.972 | 0.942 | 0.955 | 19.7 | 199 |

D-FINE-L is the default. The D-FINE detectors draw tighter boxes (higher AP) and hold up
much better on unfamiliar footage: on Big Broiler, D-FINE-M and larger beat every YOLOX size,
and D-FINE-L does so at 11.7 ms per frame on the GPU. Choose `dfine-x` when accuracy matters
more than time. On a CPU, `dfine-n` is both the fastest detector and better on Big Broiler
than any YOLOX size; `yolox-s` is the fastest on a GPU and close in F1 to the larger
detectors on the ChickenDet test house.

Khoroos 0.3 and earlier used an RT-DETRv2 detector, which is no longer included. Every result
records the detector, revision and format it used.

The detectors are published in these weight formats. Only the selected one is downloaded:

| `KHOROOS_DETECTOR_FORMAT` | File | Runs with | Use on |
| --- | --- | --- | --- |
| `fp32` | `model.safetensors` | PyTorch | Any device |
| `fp16` | `model.fp16.safetensors` | PyTorch | GPUs; the fastest on CUDA |
| `onnx-fp32` | `onnx/model.onnx` | ONNX Runtime | CPU or CUDA |
| `onnx-fp16` | `onnx/model_fp16.onnx` | ONNX Runtime | CUDA |
| `onnx-int8` | `onnx/model_int8.onnx` | ONNX Runtime | CPUs; the fastest there and a quarter of the download |

`auto` chooses as for the action model: `fp16` on CUDA, `onnx-int8` on a CPU when ONNX Runtime
is installed (`onnx-fp32` for D-FINE-N and S), and `fp32` otherwise. On the test set, FP16
and the ONNX float formats match FP32 within 0.002 AP. INT8 loses 0.3 to 1.5 AP points; F1
changes by at most 0.006 (D-FINE-N) and otherwise by under 0.002. There is no 4-bit detector
format: 4-bit quantization applies to matrix multiplications, and most of either detector's
work is in convolutions. Each model card on Hugging Face lists the accuracy, size and speed
of every format.

Each detector declares its default confidence threshold, used when `detection_confidence`
is not set: 0.70 for every YOLOX size, and for D-FINE its best-F1 confidence on the
validation pens rounded down to a multiple of 0.05 (0.55 for S, M and X, 0.65 for N and L). YOLOX's scores (objectness times class probability)
run low, and at 0.30 it keeps marginal boxes that become spurious tracks. 0.70
was chosen on the ChickenDet validation pens, where every YOLOX size reaches its best F1
between 0.7 and 0.8. `khoroos models list` shows each default; results record the threshold
actually used. Lower it with `--detection-confidence` when missing a bird costs more than an
occasional false box.

```bash
khoroos analyze farm.mp4 --detector-model yolox-l
khoroos analyze farm.mp4 --detector-model dfine-l
khoroos analyze farm.mp4 --device cpu --detector-model dfine-n   # onnx-fp32 with ONNX Runtime
khoroos models download --detector-model yolox-m --detector-format all
```

Results record the detector's repository, revision and format.

## Action models and formats

Khoroos classifies behaviour with one of three VideoMAE models fine-tuned on ChickenAct. All
use the same 15-behaviour ethogram. Macro-F1 is measured on the ChickenAct test set; the unseen-farm column averages
five models that were each trained without one farm and tested on it, which is the better
guide to accuracy on a new farm.

| `KHOROOS_ACTION_MODEL` | Model | Input | Macro-F1 | Unseen farms |
| --- | --- | --- | ---: | ---: |
| `videomae-small` | VideoMAE Small, fully fine-tuned | 16 frames, 224 px | 0.865 | 0.616 |
| `videomae-base` (default) | VideoMAE Base, fully fine-tuned | 16 frames, 224 px | 0.911 | 0.731 |
| `videomae-large` | VideoMAE Large, fully fine-tuned | 16 frames, 224 px | 0.921 | 0.756 |

Each model is published in several weight formats. Only the selected one is
downloaded:

| `KHOROOS_ACTION_FORMAT` | File | Runs with | Use on |
| --- | --- | --- | --- |
| `fp32` | `model.safetensors` | PyTorch (BF16 autocast on CUDA) | Any device |
| `fp16` | `model.fp16.safetensors` | PyTorch | GPUs; half the download, the fastest on CUDA |
| `onnx-fp32` | `onnx/model.onnx` | ONNX Runtime | CPU or CUDA |
| `onnx-fp16` | `onnx/model_fp16.onnx` | ONNX Runtime | CUDA |
| `onnx-int8` | `onnx/model_int8.onnx` | ONNX Runtime | CPUs; a quarter of the download |
| `onnx-q4` | `onnx/model_q4.onnx` | ONNX Runtime | CPUs; the smallest download |

`auto`, the default, picks `fp16` on CUDA, `onnx-int8` on a CPU when ONNX Runtime is
installed, and `fp32` otherwise. On the test set every format scores within half a point of FP32 macro-F1,
except 4-bit VideoMAE Small, which loses about one point. Each model card on Hugging Face
lists the accuracy, size and speed of every format.

ONNX formats need ONNX Runtime, which is optional:

```bash
python -m pip install "khoroos[onnx]"      # CPUs
python -m pip install "khoroos[onnx-gpu]"  # NVIDIA GPUs
```

Choose a model and format per run or for the whole environment:

```bash
khoroos models list
khoroos analyze farm.mp4 --action-model videomae-large
KHOROOS_ACTION_MODEL=videomae-base KHOROOS_ACTION_FORMAT=onnx-int8 khoroos analyze farm.mp4 --device cpu
khoroos models download --action-model videomae-large --action-format all
```

Results record the action model's repository, revision and format.

## Trackers

The tracker links each bird's detections across frames into a track. Khoroos has its own
SORT tracker, used by default, and five more from Roboflow's
[trackers](https://github.com/roboflow/trackers) package (Apache-2.0), which is installed
with Khoroos:

| `tracker` | Method | Uses low-confidence boxes |
| --- | --- | --- |
| `sort` (default) | Khoroos's SORT: Kalman filter and IoU matching | No |
| `bytetrack` | ByteTrack: a second matching pass with low-confidence boxes keeps partly hidden birds' tracks alive | Yes |
| `ocsort` | OC-SORT: corrects the motion model when a lost track is found again | No |
| `botsort` | BoT-SORT: ByteTrack-style matching with an improved motion model | Yes |
| `cbiou` | C-BIoU: matches with enlarged boxes, for fast or irregular movement | Yes |
| `mcbyte` | McByte: ByteTrack-style matching that locks in unambiguous matches first | Yes |

```bash
khoroos analyze farm.mp4 --tracker bytetrack
khoroos analyze farm.mp4 --tracker ocsort --set track_max_age_seconds=1
khoroos info    # lists the trackers
```

The tracking settings mean the same for every tracker:

- `track_max_age_seconds` (default 0.6) is how long a track survives without a detection. It
  is in seconds so the tracker behaves the same at any frame rate; each analysis converts it
  to frames of its video (15 at 25 fps, 60 at 100 fps) and records them as `track_max_age`.
  Setting `track_max_age` (frames) directly overrides it.
- `track_min_hits` (default 3) is how many matched detections confirm a new track.
- New tracks start only from detections at `detection_confidence` (by default 0.70 for YOLOX, 0.55 to 0.65 for D-FINE).

For trackers that use low-confidence boxes, the detector also returns boxes down to
`track_low_confidence` (default 0.10). These only extend existing tracks: bird counts, the
region-of-interest summary and new tracks still use `detection_confidence`. The other matching
thresholds keep the values chosen by each method's authors; `tracker_options` passes any
constructor argument of the `trackers` class, for example
`--set tracker_options='{"minimum_iou_threshold": 0.2}'`. Camera motion compensation is off,
because farm cameras are fixed. `track_iou_threshold` applies to `sort` only.

Every tracker records its smoothed (Kalman) estimate of each box, and a track starts at the
bird's first detection. Which windows pass the clip checks still depends on how smoothly a
tracker follows each bird, so trackers can differ in how many clips they classify. The result
records the tracker used in `params.tracker`.

## Analysis parameters

`AnalysisParams` validates confidence thresholds, batch sizes, tracking limits, clip geometry,
and run duration. Use `khoroos info` to inspect the current defaults or see the
[configuration API reference](../reference/config.md).

Named presets establish a starting point. Explicit overrides are applied after the preset, so
they always win.

## Device validation and reusable settings

Device syntax is validated before checkpoint resolution: `auto`, `all`, `cpu`, `mps`, `cuda`,
`cuda:<nonnegative index>`, `cuda:all`, or a comma-separated list of those. Hardware
availability is checked when the selected backend is used.
The [web interface](web-interface.md#choose-a-device) also supports choosing an available
device per job; the process setting supplies the initial selection.
Assignment is validated too. Use `settings.with_overrides(device="cpu")` to create a validated
copy; the CLI uses this approach so overrides do not mutate global defaults.

## Region of interest

`roi` restricts an analysis to part of the frame — a feeder, a drinker, one pen, or a pen
seen at an angle. It is a polygon of three or more `x,y` points, or a rectangle
`x1,y1,x2,y2`, in **fractions of width and height** rather than pixels, so the same setting
survives a change of recording resolution:

```bash
khoroos analyze farm.mp4 --roi 0.1,0.25,0.8,0.9                         # rectangle
khoroos analyze farm.mp4 --roi '0.1,0.2;0.6,0.15;0.8,0.5;0.35,0.95'     # polygon
```

Quote a polygon in the shell, where `;` would otherwise end the command. A rectangle is
kept as its four corners, so `result.json` always records the region as a list of points.

In the web interface, click the corners of the region on the frame under **Preview and
region of interest**, or drag for a rectangle; a detection preview also shows which birds
fall inside it.

The detector still runs on the whole frame at the scale it was trained on; the region
decides which of its findings are kept. **A bird belongs to the region when the centre of
its box falls inside it** — centre rather than any-overlap, so a bird at the boundary counts
for whichever side it is mostly on instead of flickering in and out as its box grows and
shrinks between frames. Everything downstream follows from the filtered detections, so
tracks, tracklets, behaviour predictions, counts and the time budget are all restricted to
the region without any further configuration.

Two consequences worth knowing:

- **It does not make the analysis faster.** The detector's preprocessor resizes every frame
  to a fixed size, so the model does the same work whether or not a region is set. A region
  is for asking a narrower question, not for saving time.
- **A bird that walks out of the region leaves the analysis**, and its track ends there. A
  region that cuts through an area birds move across will fragment tracks.

Every run records the region it used in `result.json` under `params.roi`, and the run
warns how many detections it kept and ignored — or says plainly when the region held none,
which usually means the region is in the wrong place.

## Using several GPUs

A spec naming more than one device splits **each analysis** across them: both models are
loaded once per device, and every batch — detector frames and action clips alike — is cut
into one contiguous share per device, run concurrently, and reassembled in input order.

```bash
khoroos analyze farm.mp4 --device all          # every GPU on the machine
khoroos analyze farm.mp4 --device cuda:0,cuda:1  # two named GPUs
```

`auto` still means *one* best device, so a machine that grows a second GPU does not
silently change what existing configurations do. Using every GPU is always opt-in.

Because shares are cut from the batch rather than each device receiving a whole batch,
`detection_batch_size` and `action_batch_size` stay **totals**: per-device memory matches
what the same configuration uses on one GPU. Two GPUs therefore halve the batch each one
sees. To give each GPU the batch it would have had alone, multiply both by the device count:

```bash
khoroos analyze farm.mp4 --device all --detection-batch-size 32 --action-batch-size 8
```

This matters most for `action_batch_size`, which defaults to 4 and would otherwise leave
each of two GPUs working on two clips at a time.

Both stages benefit. Detection is a straight batch split. In the classify stage the forward
pass is shared out, while one CPU thread cuts the clips from the video, a group of 32
clips at a time, ahead of the GPUs (see [decoding speed](#decoding-speed)). When decoding is
the slower side, a second GPU gains less there than in detection.

## Decoding speed

Decoding the video is CPU work, and on long recordings it can take longer than the models.
Khoroos lets FFmpeg decode on as many threads as it chooses for the CPU (typically up to
16 for H.264). In the classify stage it also:

- orders the clips by time and decodes 32 at a time in a single pass forward, cutting every
  clip from the frames as they go by, so clips that overlap in time share their decoding;
- decodes the next group while the models classify the current one.

This matters most for videos with keyframes far apart. Many security cameras and NVRs put
one every 10 seconds or more, and cutting each clip on its own then means decoding up to
that much video again from the last keyframe. On a 1080p video with a keyframe every 12.5
seconds, extracting 144 clips went from 1.8 clips per second (one thread, one clip at a
time) to 30 per second on a 20-core CPU, with identical clips. The frames are the same
whatever the thread count, so results do not change.

### Decoding on the GPU

`--decode-device cuda` (or `cuda:1`, or `KHOROOS_DECODE_DEVICE`) decodes on the GPU's video
decoder (NVDEC) instead, for both `khoroos analyze` and `khoroos ui`. It is off by default
(`cpu`) because GPU-decoded pixels differ slightly from CPU-decoded ones (by up to 2 of 255
in our tests), and the models were trained on CPU-decoded frames. Scores shift a little, so
a detection or behaviour near its threshold can change. Each result records the setting in
`provenance.decode_device`.

Use it when the CPU, not the GPU, holds an analysis back: few CPU cores beside a large GPU,
or several analyses at once. With a capable CPU it is no faster: on a 20-core machine, 20 s
of 1080p video at 100 fps took 31 s with GPU decoding against 24 s on the CPU, because a GPU
decoder cannot read ahead on a second thread while the models run. In that test 109 of 124
windows matched between the two runs, and 107 of those got the same label: small pixel
differences moved a few detections, and with them some track breaks and windows. Frames come back to the CPU after decoding, so the rest of the
pipeline is unchanged. NVDEC handles fewer codecs and pixel formats than FFmpeg on the CPU,
and an unsupported video fails to open with the decode device named in the error.

To check a video's keyframe spacing:

```bash
ffprobe -v error -select_streams v -skip_frame nokey -show_entries frame=pts_time -of csv=p=0 video.mp4 | head
```

### Reproducibility

Splitting changes no arithmetic of its own: given the same share, a device returns exactly
what it would have returned alone. But each forward pass now sees a smaller batch, and
batched GPU inference is not bit-exact across batch shapes — the same effect you get today
by changing `detection_batch_size`. Scores shift in their last decimal places, which can
flip a detection sitting right on `detection_confidence`. A flipped detection can change
where a track breaks, and so which windows are cut and classified, so results can differ
slightly between device counts; expect small differences, not identical figures.
Reproducing a run exactly requires the same device count as well as the same batch sizes.

A device named twice is used once, and one unavailable device rejects the whole list.
Mixing a CPU into a GPU list is accepted but rarely worth it: every batch waits for its
slowest share.

Behavior groups are configured with `Settings.behaviour_groups` or per-run
`AnalysisParams.behaviour_groups`. An empty mapping disables them. `invalid_boxes` selects
strict geometry validation (`error`, the default) or counted removal (`drop`) for raw detector
outputs. See [Replacing components](extending.md) for normalization and grouping contracts.
