# Getting started

## Requirements

Khoroos requires Python 3.12 or newer and FFmpeg. GPU inference requires a supported PyTorch
accelerator; CPU inference is available but the action model is slow on CPU.

## Install

Install the command-line tool and web interface from [PyPI](https://pypi.org/project/khoroos/):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "khoroos[web]"
```

For a source installation, see [Development](development.md).

The default [detector](https://huggingface.co/amirivojdan/khoroos_detector_dfine_l) and
[action classifier](https://huggingface.co/amirivojdan/khoroos_action_videomae_base) are public.
Download the weights before your first analysis; no login is required:

```bash
khoroos models download
khoroos models status
```

Downloads are cached per repository and reused offline.

Other action models, and smaller formats such as FP16 and INT8 ONNX, are described in
[action models and formats](guide/configuration.md#action-models-and-formats); the YOLOX and
D-FINE detectors in [detectors and formats](guide/configuration.md#detectors-and-formats).
On CPU-only machines, D-FINE-N (FP32 ONNX) and VideoMAE Small (INT8 ONNX) are the lightest
option.

## Verify the environment

```bash
khoroos version
khoroos info
```

`khoroos info` reports the selected device, cache location, available checkpoints, presets,
and behaviour groups.

## Run a first analysis

Start with a short section of video while checking the camera view and resource use:

```bash
khoroos analyze farm.mp4 --output results/ --max-seconds 60
```

The default `balanced` preset detects on every second frame and classifies overlapping
two-second windows. When the run finishes, open `results/metrics.json` for the summary,
`results/predictions.csv` for one row per classified window, and `results/heatmap.png` for
where the birds spent their time.

## Next steps

- Use the [command-line guide](guide/command-line.md) for presets, overrides, and batch sizes.
- Use the [web interface](guide/web-interface.md) for interactive review.
- Read [Outputs](guide/outputs.md) before building downstream data processing.
