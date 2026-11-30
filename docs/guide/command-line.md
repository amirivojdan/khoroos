# Command line

## Analyze a video

```bash
khoroos analyze VIDEO... [OPTIONS]
```

`VIDEO` is one or more video files or folders of them; a folder stands for the videos directly
in it. With more than one video, the models load once and each video's results go to a
folder named after it inside `--output`, so `khoroos analyze pens/ -o results/` writes
`results/pen1/`, `results/pen2/`, and so on. A video that fails is reported and the rest
continue; the command then exits with status 1. Two videos with the same name are refused,
since their results would share a folder.

Common examples:

```bash
khoroos analyze farm.mp4 --output results/
khoroos analyze farm.mp4 --output results/ --preset thorough --overlay
khoroos analyze farm.mp4 --output results/ --max-seconds 300
khoroos analyze farm.mp4 --device cuda --detection-batch-size 32 --action-batch-size 8
khoroos analyze farm.mp4 --device all --detection-batch-size 32
khoroos analyze farm.mp4 --roi 0.1,0.25,0.8,0.9
khoroos analyze farm.mp4 --roi '0.1,0.2;0.6,0.15;0.8,0.5;0.35,0.95'
khoroos analyze farm.mp4 --action-model videomae-large --action-format fp16
khoroos analyze farm.mp4 --detector-model yolox-l
khoroos analyze farm.mp4 --detector-model dfine-l
khoroos analyze farm.mp4 --device cpu --detector-model yolox-s --action-model videomae-small
khoroos analyze farm.mp4 --tracker bytetrack
khoroos analyze recordings/ --output results/ --max-seconds 600
```

`--tracker` chooses how detections are linked into tracks; see
[trackers](configuration.md#trackers).

`--roi` restricts the analysis to part of the frame: a rectangle `x1,y1,x2,y2` or a polygon
of three or more points `x,y;x,y;x,y` (quoted), in 0-1 fractions of the frame. See
[region of interest](configuration.md#region-of-interest).


`--device` takes one device, `auto`, `all`, or a list such as `cuda:0,cuda:1`. More than
one device splits every batch across them, so the batch-size options stay totals. See
[using several GPUs](configuration.md#using-several-gpus).

The `--overlay` option writes an annotated video in addition to the data exports. It is not
needed for the browser visualization, which draws tracks and behaviour labels live.

## Presets

| Preset | Detection stride | Window step | Detection batch | Action batch | Suggested use |
| --- | ---: | ---: | ---: | ---: | --- |
| `fast` | 4 frames | 2 s | 24 | 6 | First look at long footage |
| `balanced` | 2 frames | 1 s | 16 | 4 | Default analysis |
| `thorough` | 1 frame | 0.5 s | 12 | 4 | Maximum temporal detail |

A preset controls sampling and batching, not how the result is interpreted.

## Override parameters

Frequently changed settings have named options. Every analysis parameter can also be set with
repeatable `--set NAME=VALUE` options:

```bash
khoroos analyze farm.mp4 --output results/ \
  --set window_seconds=3 \
  --set detection_stride=1 \
  --set min_crop_size=120
```

Use `khoroos info` to inspect presets and checkpoint availability.

## Tune memory use

Batch sizes control how much work each model performs in one forward pass. Larger batches can
be faster but require more accelerator memory. Action clips contain 16 frames, and the
large action model dominates peak memory, so `action_batch_size` usually matters most. If a run exhausts memory, halve the action
batch first, then reduce the detection batch:

```bash
khoroos analyze farm.mp4 --action-batch-size 2 --detection-batch-size 8
```

## Model management

```bash
khoroos models list
khoroos models status
khoroos models download
khoroos models download --action-model videomae-large --action-format onnx-int8
khoroos models download --action-model videomae-large --action-format all
khoroos models download --detector-model yolox-m --detector-format all
```

`models list` shows the available detectors and action models and their weight formats,
marking the format `auto` would choose on this machine. `models download` fetches the
configured models; only the selected formats are downloaded unless `--detector-format all`
or `--action-format all` is given. `--detector-model`, `--detector-format`, `--action-model`
and `--action-format` also work with `analyze` and `ui`. See
[detectors and formats](configuration.md#detectors-and-formats) and
[action models and formats](configuration.md#action-models-and-formats).

Downloaded checkpoints are stored in the configured cache directory and reused by later runs.
