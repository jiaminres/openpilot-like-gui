"""Simulated pixels, clock and Raw Input; real writer and event-time groups."""

from collections import deque
import json
import threading
import time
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
            initial_lag_us=0, colors=None, move_ms=None):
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
    if move_ms is not None:
        args.mouse_move_interval_ms = move_ms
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


@pytest.mark.parametrize("move_ms,spacing", [(None, 100), (50, 50), (0, 1)])
def test_pointer_sampling_binds_only_kept_events_to_real_pictures(tmp_path, move_ms, spacing):
    events = [GuiInputSnapshot(ms / 1000, i % 15 + 1, i % 7, capture_reason="mouse_move")
              for i, ms in enumerate(range(100, 1771))]
    metrics, raw = _record(tmp_path, stamps=range(3, 1830, 8), controls=[("finish", 1800)],
                           events=events, move_ms=move_ms)
    expected = sorted(set(range(100, 1771, spacing)) | {1770})
    assert [e["timestamp_us"] for e in raw] == [t*1000 for t in expected]
    assert metrics["mouse_motion_coalesced"] == len(events) - len(expected)
    assert metrics["mouse_move_interval_ms"] == (100 if move_ms is None else move_ms)
    steps = list(iter_recording_steps(tmp_path))
    assert len(steps) == len({(ms-4)//8 for ms in expected})
    for s in steps:
        obs = s["input_observation"]
        assert obs["capture_ended_us"] < obs["event_timestamp_us"] <= obs["capture_ended_us"] + 8000
    for window_ms in (500, 750, 1000):
        rows = build_window_samples(load_recording_session(tmp_path), tmp_path, window_ms=window_ms)
        assert [e["event_index"] for r in rows for e in r.target_events] == list(range(len(raw)))
        assert all(r.loss_enabled and not r.skip_reason for r in rows)
        assert [r.history_break for r in rows] == [True] + [False] * (len(rows)-1)
        assert all(r.actual_lead_ms == 320 for r in rows[1:])
        if move_ms is None:
            assert sum(len(r.target_ids) for r in rows) <= 8 * len(raw)


def test_immediate_edges_keep_own_time_position_and_wheel_between_samples(tmp_path):
    held = ("MOUSE_LEFT",)
    events = [GuiInputSnapshot(.010, 1, 1, capture_reason="mouse_move"),
              GuiInputSnapshot(.014, 2, 1, capture_reason="mouse_move"),
              GuiInputSnapshot(.015, 3, 1, mouse_buttons_down=held, capture_reason="mouse_press"),
              GuiInputSnapshot(.020, 4, 1, mouse_buttons_down=held, capture_reason="mouse_drag"),
              GuiInputSnapshot(.023, 5, 1, mouse_buttons_down=held, capture_reason="mouse_drag"),
              GuiInputSnapshot(.024, 6, 1, mouse_buttons_down=held, wheel_delta_y=-1, capture_reason="wheel"),
              GuiInputSnapshot(.025, 7, 1, mouse_buttons_down=held, keys_down=("KEY_A",), capture_reason="key_press"),
              GuiInputSnapshot(.026, 8, 1, mouse_buttons_down=held, capture_reason="key_release"),
              GuiInputSnapshot(.030, 9, 1, mouse_buttons_down=held, capture_reason="mouse_drag"),
              GuiInputSnapshot(.031, 10, 1, capture_reason="mouse_release"),
              GuiInputSnapshot(.032, 11, 1, mouse_buttons_down=held, capture_reason="mouse_press"),
              GuiInputSnapshot(.032, 11, 1, capture_reason="mouse_release")]
    _, raw = _record(tmp_path, stamps=range(1, 62, 2), controls=[("finish", 60)], events=events)
    wanted = [events[i] for i in (0, 2, 3, 5, 6, 7, 9, 10, 11)]
    assert [(e["timestamp_us"], e["event_type"], e["input_state"]["cursor"]["x"]) for e in raw] == [
        (round(s.timestamp_s*1e6), s.capture_reason, round(s.cursor_x*1500/16)) for s in wanted]
    assert raw[3]["input_state"]["wheel_delta"]["dy"] == -1
    assert raw[4]["input_state"]["keys_down"] == ["KEY_A"]
    assert raw[-1]["input_state"]["mouse_buttons_down"] == []


def test_slow_motion_with_short_stroke_idle_and_boundary_keeps_last_real_point(tmp_path):
    events = [GuiInputSnapshot(t/1000, i, 0, capture_reason="mouse_move")
              for i, t in enumerate((20, 25, 30, 190, 196, 205, 210, 220), 1)]
    controls = [(None, 20), (None, 25), (None, 30), (None, 150), ("set_context_only", 200, True),
                ("finish", 250)]
    metrics, raw = _record(tmp_path, stamps=range(5, 260, 5), controls=controls, events=events)
    assert [e["timestamp_us"] for e in raw] == [20000, 30000, 190000, 196000, 205000, 220000]
    assert [e.get("context_only", False) for e in raw] == [False]*4 + [True]*2
    assert metrics["mouse_motion_coalesced"] == 2


@pytest.mark.parametrize("value", [-1, True, 0.1, "bad", ""])
def test_mouse_move_interval_rejects_invalid_input(tmp_path, value):
    with pytest.raises(ValueError, match="鼠标移动间隔"):
        build_launch_config_from_values(dict(output_dir=str(tmp_path), system_prompt="测试",
                                             mouse_move_interval_ms=value))
    args = _args(tmp_path)
    args.mouse_move_interval_ms = value
    with pytest.raises(ValueError, match="鼠标移动间隔"):
        recorder._validate_args(args)


@pytest.mark.parametrize("stall_at", [0, 95])
def test_delayed_commit_at_start_or_mid_recording_keeps_pixels_events_and_append(
        tmp_path, monkeypatch, stall_at):
    original = recorder.RecordingSessionWriter.write_input_event

    def slow(writer, **kwargs):
        if writer.event_count == stall_at:
            time.sleep(.18)  # Longer than the old failure threshold.
        return original(writer, **kwargs)

    monkeypatch.setattr(recorder.RecordingSessionWriter, "write_input_event", slow)
    monkeypatch.setattr(recorder, "_writer_limits", lambda *args: (6, .5))
    events = [GuiInputSnapshot((50+i*8)/1000, i%16, i%8, capture_reason="mouse_move")
              for i in range(145)]
    options = dict(stamps=list(range(1, 1250, 8)), controls=[("finish", 1230)], events=events, move_ms=0)
    metrics, first = _record(tmp_path, **options)
    assert metrics["writer_queue_peak"] == 6
    assert metrics["writer_queue_delay_max_ms"] >= 100
    assert "写入恢复" in (tmp_path/"recording.log").read_text(encoding="utf-8")
    assert [e["timestamp_us"] for e in first] == [(50+i*8)*1000 for i in range(len(events))]
    for step in iter_recording_steps(tmp_path):
        obs = step["input_observation"]
        assert obs["capture_ended_us"] < obs["event_timestamp_us"]
        with Image.open(tmp_path/step["frame"]["path"]) as im:
            assert im.getpixel((0, 0))[0] == (obs["capture_ended_us"]//1000-1)//8+1
    _, second = _record(tmp_path, **options)
    assert second[:len(first)] == first
    assert [e["event_index"] for e in second] == list(range(2*len(events)))
    assert not list(tmp_path.rglob("*.tmp"))


def test_long_stall_keeps_only_the_committed_prefix_and_reports_congestion(tmp_path, monkeypatch):
    original = recorder.RecordingSessionWriter.write_input_event

    def slow(writer, **kwargs):
        if writer.event_count == 3:
            time.sleep(.35)
        return original(writer, **kwargs)

    monkeypatch.setattr(recorder.RecordingSessionWriter, "write_input_event", slow)
    monkeypatch.setattr(recorder, "_writer_limits", lambda *args: (2, .08))
    events = [GuiInputSnapshot(t/1000, n, 0, capture_reason="mouse_move")
              for n, t in enumerate(range(15, 145, 10), 1)]
    with pytest.raises(RuntimeError, match="queue is full.*队列=.*峰值="):
        _record(tmp_path, stamps=range(10, 161, 10), controls=[("finish", 150)], events=events, move_ms=0)
    saved = tuple(iter_recording_input_events(tmp_path))
    frames = tuple(iter_recording_steps(tmp_path))
    assert 3 <= len(saved) < len(events)
    assert [e["event_index"] for e in saved] == list(range(len(saved)))
    assert [f["step_index"] for f in frames] == list(range(len(frames)))
    assert all((tmp_path / f["frame"]["path"]).is_file() for f in frames)
    assert not list(tmp_path.rglob("*.tmp"))
    assert "录制中断" in (tmp_path/"recording.log").read_text(encoding="utf-8")


def test_recovery_log_failure_does_not_reject_an_accepted_item(tmp_path, monkeypatch):
    calls = []

    def bad_log(message):
        calls.append(message)
        raise OSError("log unavailable")

    with recorder.RecordingSessionWriter(tmp_path, system_prompt="测试", overwrite=True) as writer:
        queue = recorder.AsyncRecordingStepWriter(writer, log=bad_log)
        queue.start()
        original_put = queue.queue.put

        def slow_put(item, **kwargs):
            if item is not queue._STOP:
                time.sleep(.09)
            return original_put(item, **kwargs)

        monkeypatch.setattr(queue.queue, "put", slow_put)
        try:
            queue.write_input_event(timestamp_ms=15, event_type="mouse_move",
                                    input_snapshot=GuiInputSnapshot(.015, 1, 0))
        finally:
            queue.close()
        assert writer.event_count == 1
        assert len(calls) == 1 and "写入恢复" in calls[0]


def test_reused_primary_needs_no_second_png_but_distinct_lookback_is_saved(tmp_path, monkeypatch):
    calls = []
    original = recorder.prepare_recording_png

    def counted(frame, level):
        calls.append(int(frame[0, 0, 0]))
        return original(frame, level)

    monkeypatch.setattr(recorder, "prepare_recording_png", counted)
    # 335-320=15 → 第 1 帧也是第一个事件的主图；355-320=35 → 第 2 帧仅供回看。
    _, raw = _record(tmp_path, stamps=[10, 30, 330, 350, 360], controls=[("finish", 359)],
                     events=[GuiInputSnapshot(t/1000, x, 0, capture_reason="mouse_move")
                             for x, t in enumerate((15, 335, 355), 1)])
    main = list(iter_recording_steps(tmp_path))
    assert sorted(calls) == [1, 2, 3, 4]
    assert raw[1]["prediction_observation"]["frame"]["path"] == main[0]["frame"]["path"]
    fresh = raw[2]["prediction_observation"]["frame"]["path"]
    assert fresh not in {s["frame"]["path"] for s in main}
    with Image.open(tmp_path / fresh) as im:
        assert im.getpixel((0, 0)) == (2, 2, 2)


def test_out_of_order_png_completion_is_published_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder.os, "cpu_count", lambda: 8)
    original, barrier = recorder.prepare_recording_png, threading.Event()
    def shuffled(frame, level):
        if frame[0, 0, 0] == 1:
            assert barrier.wait(2)
        result = original(frame, level)
        if frame[0, 0, 0] == 2:
            barrier.set()
        return result
    monkeypatch.setattr(recorder, "prepare_recording_png", shuffled)
    _record(tmp_path, stamps=[10, 20, 30, 40], controls=[("finish", 39)], move_ms=0,
            events=[GuiInputSnapshot(t/1000, t, 0, capture_reason="mouse_move") for t in (15,25,35)])
    frames = tuple(iter_recording_steps(tmp_path))
    assert len(frames) == 3
    for i, step in enumerate(frames):
        with Image.open(tmp_path/step["frame"]["path"]) as im:
            assert im.getpixel((0, 0)) == (i+1,)*3


def test_png_worker_error_surfaces_and_does_not_publish_later_frames(tmp_path, monkeypatch):
    original = recorder.prepare_recording_png
    def broken(frame, level):
        if frame[0, 0, 0] == 2:
            raise OSError("encoder failed")
        return original(frame, level)
    monkeypatch.setattr(recorder, "prepare_recording_png", broken)
    with pytest.raises(RuntimeError, match="background recording writer failed") as error:
        _record(tmp_path, stamps=[10, 20, 30, 40], controls=[("finish", 39)], move_ms=0,
                events=[GuiInputSnapshot(t/1000, t, 0, capture_reason="mouse_move") for t in (15,25,35)])
    assert isinstance(error.value.__cause__, OSError)
    assert [s["step_index"] for s in iter_recording_steps(tmp_path)] == [0]
    assert not list(tmp_path.rglob("*.tmp"))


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
    metrics, raw = _record(tmp_path, stamps=stamps, controls=[("finish", 1800)], events=events, move_ms=0)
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


def test_finish_coincident_edge_survives_raw_review_training_and_quality(tmp_path):
    from guipilot.data.session_training import load_turns, load_window_turns
    from guipilot.decision_review import build_decision_review
    from guipilot.recorder.recording_quality import check_alignment
    from guipilot.recorder.review_steps import load_desktop_review_state
    from guipilot.recorder.window_review import load_window_review

    _, events = _record(tmp_path, stamps=[5, 95, 105], controls=[("finish", 100)], events=[
        GuiInputSnapshot(.100, 0, 0, keys_down=("KEY_A",), capture_reason="key_press"),
        GuiInputSnapshot(.101, 0, 0, capture_reason="key_release")])
    assert [e["timestamp_us"] for e in events] == [100000]
    session = load_recording_session(tmp_path)
    assert session["session"]["recorder"]["recording_segments"][0]["end_us"] == 100000
    assert "段末输入已保留" in (tmp_path / "recording.log").read_text(encoding="utf-8")
    raw, bounds = load_turns((tmp_path,))
    assert bounds[0].omitted_event_count == 0 and raw[0].raw_input_event_indices == (0,)
    assert raw[0].decision_start_us == 100000 and raw[0].dt_ms == 1
    assert not raw[0].result_frame_path
    review = load_window_review(tmp_path, 500)
    assert review.at_action(100000) == 0 and review.at_action(100001) is None
    assert review.row(0).target_text == " A壹"
    trained, _ = load_window_turns((tmp_path,), 500)
    assert len(trained) == 1 and trained[0].action_token_ids == review.row(0).target_ids[:-1]
    report = check_alignment(load_desktop_review_state(tmp_path), build_decision_review(tmp_path))
    assert report.checked == 1 and report.mean_age_us == 5000 and not report.after_last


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


@pytest.mark.parametrize("append", [False, True])
def test_arm_only_after_pixels_and_input_sample_even_on_append(tmp_path, append):
    if append:
        _record(tmp_path, stamps=[5, 55, 105], controls=[("finish", 100)],
                events=[GuiInputSnapshot(.06, 1, 0, capture_reason="mouse_move")])
    metrics, events = _record(
        tmp_path, stamps=[100, 120, 140], initial_lag_us=5000, controls=[("finish", 130)],
        events=[GuiInputSnapshot(t, i+1, 0, capture_reason="mouse_move")
                for i, t in enumerate((.099, .101, .105, .1050001, .105001, .125))])
    assert metrics["capture_warmup_events_discarded"] == 4
    recent = events[int(append):]
    assert len(recent) == 2 and recent[1]["timestamp_us"] - recent[0]["timestamp_us"] == 19999
    steps = list(iter_recording_steps(tmp_path))[int(append):]
    o = steps[0]["input_observation"]
    assert o["event_timestamp_us"] - o["input_sample_timestamp_us"] == 1
    assert all(not r.skip_reason for r in build_window_samples(load_recording_session(tmp_path), tmp_path))
    log = (tmp_path / "recording.log").read_text(encoding="utf-8")
    assert ("续录就绪" if append else "开录就绪") in log


def test_submicrosecond_gap_selects_a_strictly_earlier_stored_picture(tmp_path):
    _, events = _record(tmp_path, stamps=[5, 99.9999, 110], controls=[("finish", 110)],
                        events=[GuiInputSnapshot(.100, 1, 0, capture_reason="mouse_move")])
    step, = iter_recording_steps(tmp_path)
    assert step["input_observation"]["capture_ended_us"] == 5000
    assert events[0]["timestamp_us"] == 100000


def test_wheel_close_does_not_record_unobservable_movements(tmp_path):
    metrics, raw = _record(tmp_path, stamps=[5, 295, 504, 1200, 1305, 1395, 1505],
        controls=[("wheel_open", 310, 300), ("wheel_close", 1300, 1300), ("finish", 1500)],
        events=[GuiInputSnapshot(t, 1, 0, capture_reason="mouse_move") for t in (1.301, 1.305, 1.4)])
    assert [e["timestamp_us"] for e in raw] == [400000]
    assert metrics["capture_warmup_events_discarded"] == 2
    assert len(list(iter_recording_steps(tmp_path))) == 1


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
