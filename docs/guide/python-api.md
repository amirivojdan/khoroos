# Python API

## Analyze one video

The high-level function returns an `AnalysisResult` without writing files:

```python
from khoroos import analyze_video

result = analyze_video("farm.mp4", preset="balanced")

print(result.video.duration_seconds)
print(result.metrics["time_budget"])
for prediction in result.predictions[:5]:
    print(prediction.track_id, prediction.label, prediction.confidence)
```

## Configure a run

Build validated parameters from a preset and explicit overrides:

```python
from khoroos import analyze_video, params_for_preset

params = params_for_preset(
    "balanced",
    window_seconds=3.0,
    detection_stride=1,
)

result = analyze_video("farm.mp4", params=params)
```

The tracker is an analysis parameter too (see [trackers](configuration.md#trackers)):

```python
params = params_for_preset("balanced", tracker="bytetrack", track_max_age_seconds=1.0)
result = analyze_video("farm.mp4", params=params)
```

## Choose the behavior model

`action_model` selects one of the published behavior models and `action_format` its weight
format. `khoroos.ACTION_MODELS` lists the models, their formats and test-set macro-F1:

```python
from khoroos import ACTION_MODELS, analyze_video, get_settings

print(list(ACTION_MODELS))  # videomae-small, videomae-base, videomae-large

# Fastest on a GPU: auto picks FP16 weights there.
result = analyze_video("farm.mp4", action_model="videomae-base")

# A CPU-only computer: INT8 ONNX (needs `pip install "khoroos[onnx]"`).
result = analyze_video(
    "farm.mp4", action_model="videomae-small", action_format="onnx-int8",
    settings=get_settings().with_overrides(device="cpu"),
)
print(result.model.action)  # repository@revision [format]
```

`VideoAnalyzer` and `AnalysisRunner` accept the same two arguments. Only the selected format
is downloaded. See [action models and formats](configuration.md#action-models-and-formats)
for the formats and how `auto` chooses one.

## Choose the detector

`detector_model` and `detector_format` choose the detector the same way.
`khoroos.DETECTOR_MODELS` lists the detectors, their formats and their test-set AP:

```python
from khoroos import DETECTOR_MODELS, analyze_video

print(list(DETECTOR_MODELS))  # yolox-s, yolox-m, yolox-l, dfine-n ... dfine-x

result = analyze_video("farm.mp4", detector_model="yolox-l")
print(result.model.detector)  # repository@revision [format]
```

See [detectors and formats](configuration.md#detectors-and-formats). To load a detector on
its own, for example to label images, use `khoroos.models.detector.load_detector`:

```python
from khoroos import get_settings
from khoroos.models.detector import load_detector

settings = get_settings().with_overrides(detector_model="yolox-m")
detector = load_detector(settings=settings)
(detections,) = detector.detect([image], confidence_threshold=detector.default_confidence)
print(detections.boxes, detections.scores)  # xyxy pixels, confidences
```

## Preview detections and tracking

Before a long analysis, `VideoAnalyzer.preview_detections` and `preview_tracking` run the
same detector, tracker and region filtering on one frame or a few seconds. Neither loads
the behaviour model.

```python
from khoroos import VideoAnalyzer, params_for_preset

analyzer = VideoAnalyzer(detector_model="dfine-m")

frame = analyzer.preview_detections("farm.mp4", seconds=30.0)
print(frame.count())      # birds at the detector's default confidence
print(frame.count(0.4))   # at another confidence: boxes are kept down to 0.10
print(frame.count(roi=(0.1, 0.25, 0.8, 0.9)))

params = params_for_preset("balanced", tracker="bytetrack")
clip = analyzer.preview_tracking("farm.mp4", start_seconds=30.0, duration_seconds=5, params=params)
print(clip.summary())     # tracks, birds per frame, tracks that began late
```

`frame.frame` is the RGB frame and `frame.boxes` the boxes in pixels; `clip.frames` holds
the frames (scaled to 800 pixels wide by default) and `clip.tracks` the tracks on them.
Tracking previews are limited to 10 seconds.

## Write the export bundle

`AnalysisRunner` performs the same analyze-and-export sequence as the command line and web
worker. Reusing one runner also reuses the loaded model weights:

```python
from khoroos import AnalysisRunner, params_for_preset

params = params_for_preset("balanced")

with AnalysisRunner() as runner:
    for video in ("monday.mp4", "tuesday.mp4"):
        artifacts = runner.run(
            video,
            output_dir=f"results/{video}",
            params=params,
            render_overlay=False,
            on_progress=lambda event: print(event.stage, f"{event.progress:.0%}"),
        )
        print(artifacts.paths)
```

The context closes loaded models and their worker threads, including on failure.
`VideoAnalyzer` supports the same pattern. For manually managed instances, call `close()`
when finished. Explicit cleanup also closes injected models, so coordinate it with any
other code sharing those objects; an analyzer and its runner are intended for sequential use.

## Cancel long-running work

Library callers can provide a callback that returns `True` when the pipeline should stop:

```python
from threading import Event

from khoroos import AnalysisRunner

cancelled = Event()
runner = AnalysisRunner()
runner.run(
    "farm.mp4",
    output_dir="results/",
    should_cancel=cancelled.is_set,
)
```

See the [API reference](../reference/index.md) for signatures and result types.

For custom detectors, classifiers, trackers, annotation formats, and class selection, see
[Replacing pipeline components](extending.md).
