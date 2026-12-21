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
            data = ({"enabled": sent[0]} if name == "set_context_only" else
                    {"boundary_perf_ns": sent[0] * 1_000_000} if sent else {})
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


@pytest.mark.parametrize("drag", [False, True])
def test_high_rate_pointer_edges_share_latest_eligible_picture_and_split_targets(tmp_path, drag):
    from guipilot.window_actions import WINDOW_END_ID, decode_window_actions
    from guipilot.recorder.window_replay import WindowReplay

    stamps = list(range(3, 1830, 8))
    buttons = ("MOUSE_LEFT",) if drag else ()
    events = [GuiInputSnapshot((100+i)/1000, i % 16, (i // 16) % 8,
                mouse_buttons_down=buttons if i < 1670 else (),
                capture_reason=("mouse_move" if not drag else "mouse_press" if not i else
                                "mouse_release" if i == 1670 else "mouse_drag"))
              for i in range(1671)]
    metrics, raw = _record(tmp_path, stamps=stamps, controls=[("finish", 1800)], events=events)
    pics = list(iter_recording_steps(tmp_path))
    assert len(raw) == len(events)
    assert [e["event_index"] for e in raw] == list(range(len(events)))
    expected = [max(t for t in stamps if t < 100+i) for i in range(len(events))]
    assert [s["input_observation"]["capture_ended_us"] // 1000 for s in pics] == sorted(set(expected))
    assert all(s["input_observation"]["capture_ended_us"] < s["input_observation"]["event_timestamp_us"]
               for s in pics)
    assert not raw[0].get("prediction_observation")
    assert 0 < metrics["prediction_observations"] < metrics["prediction_candidates"]
    for ms, starts in ((500, [100, 920, 1420]), (750, [100, 1170]), (1000, [100, 1420])):
        rows = build_window_samples(load_recording_session(tmp_path), tmp_path, window_ms=ms)
        assert [r.target_start_us//1000 for r in rows] == starts
        assert [e["event_index"] for r in rows for e in r.target_events] == list(range(len(events)))
        assert rows[0].duration_ms == ms + 320 and rows[0].observation_us == 100000
        assert not rows[0].prefix_ids and not rows[0].queued_events and rows[0].image_timestamp_us == 99000
        for j, row in enumerate(rows):
            assert row.loss_enabled and row.history_break == (j == 0), row.skip_reason
            assert row.image_timestamp_us <= row.observation_us < row.image_timestamp_us + 9000
            assert WindowReplay(row).lead == (320 if j else 0)
            if j:
                assert len(row.queued_events) == 320
                history = decode_window_actions(rows[j-1].executed_history_ids + (WINDOW_END_ID,),
                                                initial_state=rows[j-1].source_state)
                assert sum(h.duration_ms for h in history) == ms
        assert sum(e.kind == "button_down" for r in rows for e in r.target_changes) == int(drag)
        assert sum(e.kind == "button_up" for r in rows for e in r.target_changes) == int(drag)


@pytest.mark.parametrize("motion", [False, True])
def test_idle_saves_nothing_and_each_raw_move_requests_a_picture(tmp_path, motion):
    events = ([GuiInputSnapshot(i + .05, i, 0, capture_reason="mouse_move") for i in range(1, 6)]
              if motion else [])
    metrics, raw = _record(
        tmp_path, stamps=[5, 500, 1000, 2000, 3000, 4000, 5000, 6005],
        controls=[(None, i * 1000 + 100) for i in range(1, 6)] + [("finish", 6000)],
        events=events,
    )
    steps = list(iter_recording_steps(tmp_path))
    assert len(raw) == len(steps) == len(events)
    assert all(step["input_observation"]["strategy"] == "event_primary" for step in steps)
    assert [step["input_observation"]["event_index"] for step in steps] == list(range(len(events)))
    assert metrics["prediction_candidates"] == (4 if motion else 0)
    assert len(_pictures(raw)) == metrics["prediction_candidates"]
    rows = build_window_samples(load_recording_session(tmp_path), tmp_path)
    assert len(rows) == len(events) and all(row.loss_enabled for row in rows)
    if motion:
        assert not rows[0].prefix_ids and rows[0].image_timestamp_us == 1_000_000
        assert all(r.actual_lead_ms == 320 for r in rows[1:])


@pytest.mark.parametrize("period", [500, 750, 1000])
def test_group_is_anchored_at_first_edge_and_right_boundary_is_exclusive(tmp_path, period):
    start_ms = 500
    cut = start_ms + 320 + period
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
    assert list(pics) == [4]  # Both look-backs select the same physical capture.
    assert pics[4]["sample_us"] == pics[4]["capture_ended_us"] == (cut-321)*1000
    rows = build_window_samples(load_recording_session(tmp_path), tmp_path, window_ms=period)
    assert [[e["event_index"] for e in row.target_events] for row in rows] == [[0, 1, 2, 3, 4], [5]]
    assert rows[0].image_path == "frames/frame_000000.png" and not rows[0].prefix_ids
    assert rows[1].image_path == pics[4]["frame"]["path"] and rows[1].actual_lead_ms == 320
    assert [r.image_age_us for r in rows] == [5000, 1000]
    with Image.open(tmp_path / rows[0].image_path) as img:
        assert img.getpixel((0, 0)) == (4, 4, 4)


def test_long_hold_has_just_press_and_release_direct_start_and_no_periodic_pictures(tmp_path):
    stamps = [5, 95, 199, 203, 1000, 2000, 3000, 4000, 4780, 4790, 5095, 5210]
    metrics, raw = _record(
        tmp_path, initial_lag_us=125, stamps=stamps,
        controls=[(None, 205), (None, 2200), (None, 4300), ("finish", 5200)],
        events=[GuiInputSnapshot(.100, 0, 0, keys_down=("KEY_A",), capture_reason="key_press"),
                GuiInputSnapshot(5.100, 0, 0, capture_reason="key_release")],
    )
    assert len(raw) == 2 and list(_pictures(raw)) == [1]
    assert metrics["prediction_new_images"] == 1
    assert len(tuple(iter_recording_steps(tmp_path))) == 2
    first, last = build_window_samples(load_recording_session(tmp_path), tmp_path)
    assert not first.prefix_ids and first.observation_us == 100000 and first.image_timestamp_us == 95000
    assert first.target_end_us - first.target_start_us == 5_000_000
    assert last.image_timestamp_us == 4_780_000


def test_wheel_freeze_rebases_lookback_without_using_covered_pixels(tmp_path):
    _, raw = _record(
        tmp_path, stamps=[5, 295, 504, 506, 1200, 1305, 1504, 1507, 1820, 1905],
        controls=[("wheel_open", 310, 300), ("wheel_close", 1300, 1300), ("finish", 1900)],
        events=[GuiInputSnapshot(.200, 0, 0, wheel_delta_y=1, capture_reason="wheel"),
                GuiInputSnapshot(1.825, 0, 0, keys_down=("KEY_A",), capture_reason="key_press")],
    )
    assert raw[1]["timestamp_us"] == 825_000
    image = raw[1]["prediction_observation"]
    assert image["sample_us"] == 505_000 and image["capture_ended_us"] == 504_000
    with Image.open(tmp_path / image["frame"]["path"]) as img:
        assert img.getpixel((0, 0)) == (7, 7, 7)  # post-close 1504, not covered 504


def _record_silent_middle(root):
    # All six edges fit within a single normal merge window. Two wheel
    # openings must change supervision, not tasks, recording spans or time.
    return _record(
        root, stamps=[5, 179, 279, 379, 495, 535, 586, 650, 780, 795, 835, 885, 950, 1140, 1195, 1235, 1305],
        controls=[("wheel_open", 590, 590), ("set_context_only", 650, True),
                  ("wheel_close", 790, 790), ("wheel_open", 890, 890),
                  ("set_context_only", 950, False), ("wheel_close", 1190, 1190), ("finish", 1300)],
        events=[GuiInputSnapshot(t/1000, 0, 0, keys_down=keys, capture_reason="key_press" if keys else "key_release")
                for t, keys in [(500, ("KEY_A",)), (540, ()), (800, ("KEY_B",)), (840, ()),
                                (1200, ("KEY_C",)), (1240, ())]])


def test_silent_recording_switches_by_event_without_changing_task_or_clock(tmp_path):
    metrics, events = _record_silent_middle(tmp_path)
    assert metrics["wheel_frozen_us"] == 500000
    assert [e["timestamp_ms"] for e in events] == [500, 540, 600, 640, 700, 740]
    assert [e.get("context_only", False) for e in events] == [False, False, True, True, False, False]
    session = load_recording_session(tmp_path)
    assert len(session["task_segments"]) == len(session["session"]["recorder"]["recording_segments"]) == 1
    for ms in (500, 750, 1000):
        a, b, c = build_window_samples(session, tmp_path, window_ms=ms)
        assert [row.loss_enabled for row in (a, b, c)] == [True, False, True]
        assert [row.history_break for row in (a, b, c)] == [True, False, False]
        assert b.context_only and b.keep_in_context and not b.skip_reason
        assert [len(row.target_events) for row in (a, b, c)] == [2, 2, 2]
        assert [e["event_index"] for e in c.queued_events] == [0, 1, 2, 3]
        assert a.task_id == b.task_id == c.task_id


def test_reopening_wheel_without_changes_does_not_split_window(tmp_path):
    _, events = _record(
        tmp_path, stamps=[5, 179, 495, 570, 650, 790, 795, 905],
        controls=[("wheel_open", 590, 590), ("set_context_only", 650, True),
                  ("set_context_only", 690, False), ("wheel_close", 790, 790), ("finish", 900)],
        events=[GuiInputSnapshot(.500, 0, 0, keys_down=("KEY_A",), capture_reason="key_press"),
                GuiInputSnapshot(.800, 0, 0, capture_reason="key_release")])
    assert not any("context_only" in event for event in events)
    row, = build_window_samples(load_recording_session(tmp_path), tmp_path)
    assert row.loss_enabled and len(row.target_events) == 2


def test_replanning_a_shorter_merge_can_use_every_eligible_edge_lookback(tmp_path):
    _, raw = _record(
        tmp_path, window_ms=1000, stamps=[5, 179, 495, 1078, 1395, 1555],
        controls=[("finish", 1550)],
        events=[GuiInputSnapshot(.500, 0, 0, keys_down=("KEY_A",), capture_reason="key_press"),
                GuiInputSnapshot(1.4, 0, 0, capture_reason="key_release")],
    )
    assert list(_pictures(raw)) == [1]
    session = load_recording_session(tmp_path)
    assert len(build_window_samples(session, tmp_path, window_ms=1000)) == 1
    first, second = build_window_samples(session, tmp_path, window_ms=500)
    assert first.image_timestamp_us == 495000
    # Even though the original width merged the release, its look-back was saved.
    assert second.observation_us == 1080000
    assert second.image_timestamp_us == 1078000 and second.image_age_us == 2000
    assert len(tuple((tmp_path / "predictions").glob("*.png"))) == 1


def test_first_edge_after_wheel_uses_nearest_visible_not_overlay_picture(tmp_path):
    metrics, raw = _record(
        tmp_path, stamps=[5, 295, 504, 1200, 1305, 1395, 1505],
        controls=[("wheel_open", 310, 300), ("wheel_close", 1300, 1300), ("finish", 1500)],
        events=[GuiInputSnapshot(1.400, 0, 0, keys_down=("KEY_A",), capture_reason="key_press")],
    )
    assert not _pictures(raw) and metrics["prediction_new_images"] == 0
    row, = build_window_samples(load_recording_session(tmp_path), tmp_path)
    assert row.target_start_us == row.observation_us == 400000 and not row.prefix_ids
    assert row.image_timestamp_us == 395000 and row.image_age_us == 5000


def test_identical_frames_reuse_existing_keyframe_only_within_segment(tmp_path):
    opts = dict(stamps=[5, 179, 495, 679, 995, 1160], controls=[("finish", 1150)],
                events=[GuiInputSnapshot(.5, 0, 0, keys_down=("KEY_A",), capture_reason="key_press"),
                        GuiInputSnapshot(1., 0, 0, capture_reason="key_release")],
                colors=[1, 1, 2, 2, 3, 4])
    metrics, raw = _record(tmp_path, **opts)
    assert metrics["prediction_new_images"] == 0 and not (tmp_path / "predictions").exists()
    assert {p["frame"]["path"] for p in _pictures(raw).values()} == {"frames/frame_000000.png"}
    assert [p["capture_ended_us"] for p in _pictures(raw).values()] == [679000]
    _, second = _record(tmp_path, **opts)
    assert {p["frame"]["path"] for p in _pictures(second[2:]).values()} == {"frames/frame_000002.png"}


def test_explicit_overwrite_and_append_keep_segment_ownership_and_restore_width(tmp_path):
    opts = dict(stamps=[5, 500, 700, 999, 1060], controls=[("finish", 1050)],
                events=[GuiInputSnapshot(.100, 0, 0, wheel_delta_y=1, capture_reason="wheel"),
                        GuiInputSnapshot(1., 0, 0, wheel_delta_y=1, capture_reason="wheel")])
    _, raw = _record(tmp_path, **opts)
    _, more = _record(tmp_path, window_ms=750, **opts)
    assert more[:2] == raw and "prediction_observation" not in more[2]
    assert more[3]["prediction_observation"]["capture_ended_us"] == 1_551_000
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
                     events=[GuiInputSnapshot(.1, 0, 0, wheel_delta_y=1, capture_reason="wheel"),
                             GuiInputSnapshot(.500, 0, 0, wheel_delta_y=1, capture_reason="wheel")])
    session = load_recording_session(tmp_path)
    session["window_annotations"] = {"row1": {"mode": "exclude", "task": None, "intent": "补血"}}
    validate_session_payload(session)
    session["window_annotations"]["row1"]["mode"] = "typo"
    with pytest.raises(ValueError, match="window_annotations"):
        validate_session_payload(session)
    picture = raw[1]["prediction_observation"]
    picture["frame"]["path"] = "../wrong.png"
    (tmp_path/"events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in raw), encoding="utf-8")
    with pytest.raises(ValueError, match="reference"):
        tuple(iter_recording_input_events(tmp_path))
    picture["capture_ended_us"] = picture["sample_us"] + 1
    (tmp_path/"events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in raw), encoding="utf-8")
    with pytest.raises(ValueError, match="noncausal"):
        tuple(iter_recording_input_events(tmp_path))


@pytest.mark.parametrize("value", [True, 320, 501, "750.0", "bad"])
def test_invalid_prediction_window_cannot_launch(tmp_path, value):
    with pytest.raises(ValueError, match="prediction_window_ms|合并窗口"):
        build_launch_config_from_values(dict(
            output_dir=str(tmp_path), system_prompt="test", prediction_window_ms=value,
        ))
