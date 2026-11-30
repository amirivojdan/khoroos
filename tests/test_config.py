"""The shared configuration layer both surfaces build their parameters from."""

from __future__ import annotations

import pytest

from khoroos.config import (
    PRESETS,
    AnalysisParams,
    params_for_preset,
    parse_overrides,
)


def test_every_preset_builds_valid_params():
    for name in PRESETS:
        assert isinstance(params_for_preset(name), AnalysisParams)


def test_none_overrides_fall_back_to_the_preset():
    """Unset CLI flags and absent form fields arrive as None and must not clobber."""
    params = params_for_preset("fast", min_confidence=None, detection_stride=None)
    assert params.detection_stride == PRESETS["fast"]["detection_stride"]


def test_overrides_beat_the_preset():
    assert params_for_preset("fast", detection_stride=1).detection_stride == 1


def test_unknown_preset_is_rejected():
    with pytest.raises(ValueError, match="Unknown preset"):
        params_for_preset("nonsense")


def test_unknown_parameter_is_rejected_not_ignored():
    """A typo has to fail loudly: silently ignoring it returns default-run results."""
    with pytest.raises(ValueError) as exc:
        params_for_preset("fast", windo_seconds=2.0)

    assert "unknown analysis parameter" in str(exc.value)
    assert "window_seconds" in str(exc.value)  # the valid names are listed


def test_out_of_range_parameter_is_rejected():
    with pytest.raises(ValueError, match="min_confidence"):
        params_for_preset("fast", min_confidence=1.5)


def test_non_positive_duration_limit_is_rejected():
    with pytest.raises(ValueError, match="max_duration_seconds"):
        params_for_preset("fast", max_duration_seconds=0)


def test_string_values_are_coerced():
    """`--set window_seconds=3` arrives as text and must land as a float."""
    assert params_for_preset("fast", window_seconds="3").window_seconds == 3.0


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# name=value parsing
# ---------------------------------------------------------------------------


def test_parse_overrides_reads_pairs():
    assert parse_overrides(["a=1", " b = two "]) == {"a": "1", "b": "two"}


def test_parse_overrides_keeps_values_containing_equals():
    assert parse_overrides(["note=a=b"]) == {"note": "a=b"}


@pytest.mark.parametrize("bad", ["window_seconds", "", "=3"])
def test_parse_overrides_rejects_malformed_input(bad):
    with pytest.raises(ValueError, match="name=value"):
        parse_overrides([bad])


@pytest.mark.parametrize("value", [3, {}, [""], ["feeding", "feeding"], ["uncertain"]])
def test_invalid_action_class_lists_are_validation_errors(value):
    with pytest.raises(ValueError, match="action_classes"):
        AnalysisParams(action_classes=value)


@pytest.mark.parametrize(
    "device", ["banana", "cuda:-1", "cuda:x", "cpu:2", "", "cuda:0,banana", "cuda:0,,", ","]
)
def test_invalid_devices_rejected_at_creation_and_assignment(device):
    from khoroos.config import Settings

    with pytest.raises(ValueError, match="device"):
        Settings(device=device)
    settings = Settings(device="cpu")
    with pytest.raises(ValueError, match="device"):
        settings.device = device
    assert settings.device == "cpu"


@pytest.mark.parametrize(
    "device", ["cpu", "auto", "mps", "cuda", "cuda:1", "all", "cuda:all", "cuda:0,cuda:1"]
)
def test_valid_device_syntax_without_loading_models(device):
    from khoroos.config import Settings

    assert Settings(device=device).device == device


def test_a_device_list_is_normalised_and_reports_its_first_device():
    """Model wrappers load onto one device; the list is the pipeline's business."""
    from khoroos.config import Settings

    assert Settings(device=" cuda:0 , cuda:1 ").device == "cuda:0,cuda:1"
    assert Settings(device="cuda:0,cuda:1").resolved_device() == "cuda:0"
    assert Settings(device="cpu").resolved_device() == "cpu"


def test_settings_overrides_are_validated_copies():
    from khoroos.config import Settings

    original = Settings(device="cpu")
    changed = original.with_overrides(device="cuda:1", behaviour_groups={"custom": ["a"]})
    assert original.device == "cpu"
    assert changed.device == "cuda:1"
    assert "custom" not in original.behaviour_groups
    with pytest.raises(ValueError):
        original.with_overrides(device="banana")


@pytest.mark.parametrize("groups", [{"a": ["x"], "b": ["x"]}, {"a": []}, {"uncertain": ["x"]}])
def test_invalid_behavior_groups_rejected(groups):
    with pytest.raises(ValueError):
        AnalysisParams(behaviour_groups=groups)


def test_group_overrides_parse_cli_json():
    assert AnalysisParams(behaviour_groups='{"activity":["moving"]}').behaviour_groups == {"activity": ["moving"]}


@pytest.mark.parametrize(
    "value",
    [
        "0.1,0.2",                 # not four values
        "0.1,0.2,0.3,0.4,0.5",
        "0.1,0.2,0.3,1.5",         # outside the frame
        "-0.1,0.2,0.3,0.4",
        "0.8,0.2,0.3,0.9",         # x1 >= x2
        "0.1,0.9,0.8,0.2",         # y1 >= y2
        "0.1,0.1,0.1,0.9",         # zero width
        "0.1,0.2,0.3,banana",
        [0.1, 0.2, 0.3],
        "0.1,0.1;0.5,0.5",           # two points
        "0.1,0.1;0.5,0.5;0.9,0.9",   # no area
        "0.1,0.1;1.5,0.2;0.5,0.8",   # outside the frame
        "0.1,0.1;0.9;0.5,0.8",       # a point without y
    ],
)
def test_invalid_regions_of_interest_are_rejected(value):
    from khoroos.config import AnalysisParams

    with pytest.raises(ValueError, match="roi"):
        AnalysisParams(roi=value)


def test_a_region_of_interest_is_accepted_as_text_or_a_sequence():
    """The CLI and an HTTP form send a string; Python and JSON callers send four numbers."""
    from khoroos.config import AnalysisParams

    # A rectangle becomes its four corners.
    expected = ((0.1, 0.25), (0.8, 0.25), (0.8, 0.9), (0.1, 0.9))
    assert AnalysisParams(roi="0.1,0.25,0.8,0.9").roi == expected
    assert AnalysisParams(roi=" 0.1 , 0.25 ,0.8, 0.9 ").roi == expected
    assert AnalysisParams(roi=[0.1, 0.25, 0.8, 0.9]).roi == expected
    assert AnalysisParams(roi=(0, 0, 1, 1)).roi == ((0, 0), (1, 0), (1, 1), (0, 1))
    # A polygon, as text or as points.
    triangle = ((0.1, 0.1), (0.9, 0.2), (0.5, 0.8))
    assert AnalysisParams(roi="0.1,0.1; 0.9,0.2 ;0.5,0.8").roi == triangle
    assert AnalysisParams(roi=[[0.1, 0.1], [0.9, 0.2], [0.5, 0.8]]).roi == triangle
    assert AnalysisParams(roi=triangle).model_dump()["roi"] == triangle
    # No region at all, however it is spelled by a surface that left the field blank.
    assert AnalysisParams().roi is None
    assert AnalysisParams(roi=None).roi is None
    assert AnalysisParams(roi="").roi is None


def test_the_region_shows_up_in_the_parameter_summary():
    from khoroos.config import AnalysisParams

    assert "roi=" not in AnalysisParams().describe()
    summary = AnalysisParams(roi="0.1,0.25,0.8,0.9").describe()
    assert "roi=0.1,0.25;0.8,0.25;0.8,0.9;0.1,0.9" in summary
