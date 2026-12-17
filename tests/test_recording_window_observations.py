"""Simulated pixels, clock and Raw Input; real writer and event-time groups."""

from collections import deque
import json
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from guipilot.capture import (
    GuiInputSnapshot,
    iter_recording_input_events, iter_recording_steps, load_recording_session,
)
from guipilot.capture.session_recording import validate_session_payload
from guipilot.window_samples import build_window_samples
from guipilot.recorder import record_session as recorder
from guipilot.recorder.recording_config import build_launch_config_from_values
from tests.test_record_session import FakeFrameSource, SequenceInputPoller, _args


def _record(root, *, window_ms=500, stamps, controls, events=(), overwrite=False,
            initial_lag_us=0, colors=None):
    now = [0.0]
    pending = deque(controls)
    timelines = []

    class Poller(SequenceInputPoller):
        def wait_for_event(self, timeout):
            return not self.exhausted and self.snapshots[self.index].timestamp_s <= now[0]

    poller = Poller([GuiInputSnapshot(0.0, 0, 0), *events])

    class Sampler:
        def __init__(self, *, timeline, **kwargs):
            timelines.append(timeline)

        def start(self):
            for i, ms in enumerate(stamps, 1):
                t = ms / 1000
                timelines[0].publish_frame(
                    np.full((8, 16, 3), i if colors is None else colors[i-1], dtype=np.uint8),
                    capture_started_s=t - .0001, capture_ended_s=t,
                    input_sample_timestamp_s=t + (initial_lag_us / 1e6 if i == 1 else 0),
                    input_snapshot=GuiInputSnapshot(t, 0, 0),
                )

        def close(self):
            pass

    def command(*args, allowed, **kwargs):
        name, ms, *sent = pending.popleft()
        now[0] = ms / 1000
        if name:
            assert name in allowed
            data = {"boundary_perf_ns": sent[0] * 1_000_000} if sent else {}
            return recorder.RecorderControlCommand(name, data)
        return None

    args = _args(root, overwrite=overwrite)
    args.capture_callback_lateness_ms = 0
    args.prediction_window_ms = window_ms
    with (
        patch.object(recorder, "configure_windows_dpi_awareness", return_value=True),
        patch.object(recorder, "create_recording_source", return_value=FakeFrameSource(width=16, height=8)),
        patch.object(recorder, "_default_input_poller", return_value=poller),
        patch.object(recorder, "ContinuousFrameSampler", Sampler),
        patch.object(recorder, "_consume_control_file_command", side_effect=command),
        patch.object(recorder.time, "perf_counter", side_effect=lambda: now[0]),
    ):
        result = recorder.run_recording_session(args)
    assert timelines[0].live_frame_bytes == 0
    raw = tuple(iter_recording_input_events(root))
    observations = _pictures(raw[result["recording_metrics"]["run_start_event"]:])
    assert result["recording_metrics"]["prediction_observations"] == len(observations)
    assert not (root / "observations").exists()
    return result["recording_metrics"], raw


def _pictures(raw):
    return {e["event_index"]: e["prediction_observation"] for e in raw if "prediction_observation" in e}


@pytest.mark.parametrize("motion", [False, True])
def test_idle_and_pointer_motion_never_trigger_periodic_images(tmp_path, motion):
    events = ([GuiInputSnapshot(i + .05, i, 0, capture_reason="mouse_move") for i in range(1, 6)]
              if motion else [])
    metrics, raw = _record(
        tmp_path, stamps=[5, 500, 1000, 2000, 3000, 4000, 5000, 6005],
        controls=[(None, i * 1000 + 100) for i in range(1, 6)] + [("finish", 6000)],
        events=events,
    )
    assert not _pictures(raw) and len(raw) == len(events)
    assert metrics["prediction_candidates"] == 0
    assert not (tmp_path / "predictions").exists()
    assert [s["input_observation"]["frame_role"] for s in iter_recording_steps(tmp_path)] == [
        "initial", "terminal_snapshot",
    ]
    assert build_window_samples(load_recording_session(tmp_path), tmp_path) == ()


@pytest.mark.parametrize("period", [500, 750, 1000])
def test_group_is_anchored_at_first_edge_and_right_boundary_is_exclusive(tmp_path, period):
    start_ms = 500
    cut = start_ms + period
    metrics, raw = _record(
        tmp_path, window_ms=period,
        stamps=[5, 179, 181, 495, 520, 545, 596, cut-321, cut-319, cut-5, cut+104],
        controls=[("finish", cut + 100)],
        events=[
            GuiInputSnapshot(.500, 0, 0, keys_down=("KEY_A",), capture_reason="key_press"),
            GuiInputSnapshot(.550, 0, 0, keys_down=("KEY_A",), mouse_buttons_down=("MOUSE_LEFT",),
                             capture_reason="mouse_press"),
            GuiInputSnapshot(.555, 5, 0, keys_down=("KEY_A",), mouse_buttons_down=("MOUSE_LEFT",),
                             capture_reason="mouse_drag"),
            GuiInputSnapshot(.600, 10, 0, keys_down=("KEY_A",), wheel_delta_y=1, capture_reason="wheel"),
            GuiInputSnapshot((cut-1)/1000, 10, 0, capture_reason="key_release"),
            GuiInputSnapshot(cut/1000, 10, 0, wheel_delta_y=1, capture_reason="wheel"),
        ],
    )
    assert len(raw) == 6 and metrics["prediction_candidates"] == 2
    pics = _pictures(raw)
    assert list(pics) == [0, 5]
    assert [p["sample_us"] for p in pics.values()] == [180_000, (cut - 320)*1000]
    assert [p["capture_ended_us"] for p in pics.values()] == [179_000, (cut - 321)*1000]
    rows = build_window_samples(load_recording_session(tmp_path), tmp_path, window_ms=period)
    assert [[e["event_index"] for e in row.target_events] for row in rows] == [[0, 1, 2, 3, 4], [5]]
    assert [r.image_path for r in rows] == [p["frame"]["path"] for p in pics.values()]
    assert [r.image_age_us for r in rows] == [1000, 1000]
    with Image.open(tmp_path / rows[0].image_path) as img:
        assert img.getpixel((0, 0)) == (2, 2, 2)


def test_long_hold_has_just_press_and_release_warmup_and_no_periodic_pictures(tmp_path):
    stamps = [5, 95, 199, 203, 1000, 2000, 3000, 4000, 4780, 4790, 5095, 5210]
    metrics, raw = _record(
        tmp_path, initial_lag_us=125, stamps=stamps,
        controls=[(None, 205), (None, 2200), (None, 4300), ("finish", 5200)],
        events=[GuiInputSnapshot(.100, 0, 0, keys_down=("KEY_A",), capture_reason="key_press"),
                GuiInputSnapshot(5.100, 0, 0, capture_reason="key_release")],
    )
    assert len(raw) == 2 and list(_pictures(raw)) == [1]
    assert metrics["prediction_new_images"] == 1
    assert len(tuple(iter_recording_steps(tmp_path))) == 4
    first, last = build_window_samples(load_recording_session(tmp_path), tmp_path)
    assert first.warmup and first.observation_us == 5125 and first.image_timestamp_us == 5000
    assert first.target_end_us - first.target_start_us == 5_000_000
    assert last.image_timestamp_us == 4_780_000


def test_wheel_freeze_rebases_lookback_without_using_covered_pixels(tmp_path):
    _, raw = _record(
        tmp_path, stamps=[5, 295, 504, 506, 1200, 1305, 1504, 1507, 1820, 1905],
        controls=[("wheel_open", 310, 300), ("wheel_close", 1300, 1300), ("finish", 1900)],
        events=[GuiInputSnapshot(1.825, 0, 0, keys_down=("KEY_A",), capture_reason="key_press")],
    )
    assert raw[0]["timestamp_us"] == 825_000
    image = raw[0]["prediction_observation"]
    assert image["sample_us"] == 505_000 and image["capture_ended_us"] == 504_000
    with Image.open(tmp_path / image["frame"]["path"]) as img:
        assert img.getpixel((0, 0)) == (7, 7, 7)  # post-close 1504, not covered 504


def test_replanning_a_shorter_merge_uses_nearest_already_available_review_frame(tmp_path):
    _, raw = _record(
        tmp_path, window_ms=1000, stamps=[5, 179, 495, 678, 995, 1155],
        controls=[("finish", 1150)],
        events=[GuiInputSnapshot(.500, 0, 0, keys_down=("KEY_A",), capture_reason="key_press"),
                GuiInputSnapshot(1., 0, 0, capture_reason="key_release")],
    )
    assert list(_pictures(raw)) == [0]
    session = load_recording_session(tmp_path)
    assert len(build_window_samples(session, tmp_path, window_ms=1000)) == 1
    first, second = build_window_samples(session, tmp_path, window_ms=500)
    assert first.image_timestamp_us == 179000
    # The unsaved 678ms ring frame is gone. The 995ms image is too late.
    assert second.observation_us == 680000
    assert second.image_timestamp_us == 495000 and second.image_age_us == 185000
    assert len(tuple((tmp_path / "predictions").glob("*.png"))) == 1


def test_pre_wheel_lookback_uses_earlier_existing_image_not_frozen_overlay(tmp_path):
    metrics, raw = _record(
        tmp_path, stamps=[5, 295, 504, 1200, 1305, 1395, 1505],
        controls=[("wheel_open", 310, 300), ("wheel_close", 1300, 1300), ("finish", 1500)],
        events=[GuiInputSnapshot(1.400, 0, 0, keys_down=("KEY_A",), capture_reason="key_press")],
    )
    assert not _pictures(raw) and metrics["prediction_new_images"] == 0
    row, = build_window_samples(load_recording_session(tmp_path), tmp_path)
    assert row.target_start_us == 400000 and row.observation_us == 80000
    assert row.image_timestamp_us == 5000 and row.image_age_us == 75000


def test_identical_frames_reuse_existing_keyframe_only_within_segment(tmp_path):
    opts = dict(stamps=[5, 179, 495, 679, 995, 1160], controls=[("finish", 1150)],
                events=[GuiInputSnapshot(.5, 0, 0, keys_down=("KEY_A",), capture_reason="key_press"),
                        GuiInputSnapshot(1., 0, 0, capture_reason="key_release")],
                colors=[1, 1, 2, 1, 3, 4])
    metrics, raw = _record(tmp_path, **opts)
    assert metrics["prediction_new_images"] == 0 and not (tmp_path / "predictions").exists()
    assert {p["frame"]["path"] for p in _pictures(raw).values()} == {"frames/frame_000000.png"}
    assert [p["capture_ended_us"] for p in _pictures(raw).values()] == [179000, 679000]
    _, second = _record(tmp_path, **opts)
    assert {p["frame"]["path"] for p in _pictures(second[2:]).values()} == {"frames/frame_000004.png"}


def test_explicit_overwrite_and_append_keep_segment_ownership_and_restore_width(tmp_path):
    opts = dict(stamps=[5, 500, 700, 999, 1060], controls=[("finish", 1050)],
                events=[GuiInputSnapshot(1., 0, 0, wheel_delta_y=1, capture_reason="wheel")])
    _, raw = _record(tmp_path, **opts)
    _, more = _record(tmp_path, window_ms=750, **opts)
    assert more[0] == raw[0] and more[1]["prediction_observation"]["capture_ended_us"] == 1_561_000
    parser = recorder.build_arg_parser()
    for extra, expected in (([], 750), (["--prediction-window-ms", "500"], 500)):
        args = parser.parse_args(["--output-dir", str(tmp_path), "--system-prompt", "demo", *extra])
        recorder._restore_cli_capture_options(args)
        assert args.prediction_window_ms == expected
    unrelated = tmp_path / "predictions" / "user.txt"
    unrelated.touch()
    _record(tmp_path, overwrite=True, stamps=[5, 10], controls=[("finish", 9)])
    assert unrelated.exists() and not list(unrelated.parent.glob("event_*.png"))


def test_bad_observation_and_annotations_are_rejected(tmp_path):
    _, raw = _record(tmp_path, stamps=[5, 179, 495, 710], controls=[("finish", 700)],
                     events=[GuiInputSnapshot(.500, 0, 0, wheel_delta_y=1, capture_reason="wheel")])
    session = load_recording_session(tmp_path)
    session["window_annotations"] = {"row1": {"mode": "exclude", "task": None, "intent": "补血"}}
    validate_session_payload(session)
    session["window_annotations"]["row1"]["mode"] = "typo"
    with pytest.raises(ValueError, match="window_annotations"):
        validate_session_payload(session)
    picture = raw[0]["prediction_observation"]
    picture["frame"]["path"] = "../wrong.png"
    (tmp_path/"events.jsonl").write_text(json.dumps(raw[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="reference"):
        tuple(iter_recording_input_events(tmp_path))
    picture["capture_ended_us"] = picture["sample_us"] + 1
    (tmp_path/"events.jsonl").write_text(json.dumps(raw[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="noncausal"):
        tuple(iter_recording_input_events(tmp_path))


@pytest.mark.parametrize("value", [True, 320, 501, "750.0", "bad"])
def test_invalid_prediction_window_cannot_launch(tmp_path, value):
    with pytest.raises(ValueError, match="prediction_window_ms|合并窗口"):
        build_launch_config_from_values(dict(
            output_dir=str(tmp_path), system_prompt="test", prediction_window_ms=value,
        ))
