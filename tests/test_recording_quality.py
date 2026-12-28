"""Alignment reports use the canonical decision picture, not the next event's PNG."""
from dataclasses import replace
import json

import pytest

from guipilot.capture import GuiInputSnapshot
from guipilot.decision_review import build_decision_review
from guipilot.recorder.recording_quality import AlignmentMeasurement, check_alignment, read_saved_run
from guipilot.recorder.review_steps import load_desktop_review_state
from tests.test_record_session import (
    FakeFrameSource, SequenceInputPoller, _args, run_test_recording_session,
)


def _record(root, generation="first", *, release=.2):
    args = _args(root, overwrite=generation == "first")
    args.control_file = root / "recorder_control.json"
    args.control_generation = generation
    return run_test_recording_session(
        args, frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller([
            GuiInputSnapshot(timestamp_s=0., cursor_x=0, cursor_y=0),
            GuiInputSnapshot(timestamp_s=.1, cursor_x=0, cursor_y=0,
                             keys_down=("KEY_A",), capture_reason="key_press"),
            GuiInputSnapshot(timestamp_s=release, cursor_x=0, cursor_y=0,
                             capture_reason="key_release"),
        ]),
    )


def _receipt(payload, directory, generation):
    text = "driver warning\n" + json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    return read_saved_run(text, directory, generation)


def test_shared_picture_for_simultaneous_edges_counts_once(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    root = tmp_path / "same-time"
    payload = _record(root, release=.1)
    state = load_desktop_review_state(root, allow_locked_read=True)
    projection = build_decision_review(root)
    report = check_alignment(state, projection, _receipt(payload, root, "first"))
    assert report.run is not None and report.supported
    assert (report.frames, report.events, report.checked) == (1, 2, 1)
    assert report.measurements == (AlignmentMeasurement(0, 5_000),)
    assert report.mean_age_us == report.p95_age_us == report.max_age_us == 5_000
    assert report.before_first == report.after_last == 0
    assert report.run.matches(state)


def test_no_input_diagnostics_are_separate_from_alignment_and_do_not_mutate_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    root = tmp_path / "idle"
    args = _args(root, overwrite=True)
    args.control_file = root / "recorder_control.json"
    args.control_generation = "idle"
    payload = run_test_recording_session(
        args, frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller([GuiInputSnapshot(timestamp_s=0., cursor_x=0, cursor_y=0)]),
    )
    state = load_desktop_review_state(root, allow_locked_read=True)
    projection = build_decision_review(root)
    original = {file: file.read_bytes() for file in root.rglob("*") if file.is_file()}
    payload["recording_metrics"].update(
        capture_watermark_timeout_count=2, raw_input_late_control_boundary_events_dropped=1,
        recorder_late_source_boundary_events_discarded=3, terminal_frame_missing=True,
    )
    report = check_alignment(state, projection, _receipt(payload, root, "idle"))
    assert report.events == report.checked == 0 and not report.measurements
    assert report.mean_age_us is report.p95_age_us is report.max_age_us is None
    assert report.run.wait_timeouts == 2 and report.run.boundary_drops == 4
    assert report.run.terminal_missing and report.notes()
    assert "未录到" in report.summary()
    assert {file: file.read_bytes() for file in root.rglob("*") if file.is_file()} == original


def test_receipt_scopes_only_the_new_append_and_rejects_stale_bounds(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    root = tmp_path / "appended"
    first = _receipt(_record(root), root, "first")
    payload = _record(root, "second")
    second = _receipt(payload, root, "second")
    state = load_desktop_review_state(root, allow_locked_read=True)
    projection = build_decision_review(root)
    assert second is not None and first is not None
    assert (second.first_step, second.first_event) == (first.steps, first.events) == (2, 2)
    report = check_alignment(state, projection, second)
    assert report.run == second
    assert (report.frames, report.events, report.checked) == (2, 2, 2)
    assert [i.source for i in report.measurements] == [2, 3]
    assert [i.source for i in report.earlier] == [0, 1]
    whole = check_alignment(state, projection)
    assert whole.run is None and whole.checked == 4 and whole.events == 4
    for invalid in (first, replace(second, session_id="other"), replace(second, first_step=5)):
        assert check_alignment(state, projection, invalid) == whole
    assert _receipt(payload, root, "first") is None
    assert _receipt(payload, root.parent, "second") is None
    assert _receipt({**payload, "ok": False}, root, "second") is None
    assert _receipt({**payload, "event_count": 1}, root, "second") is None
    assert _receipt({**payload, "step_count": True}, root, "second") is None
    assert read_saved_run("partial output {", root, "second") is None


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    root = tmp_path / "pair"
    _record(root)
    return load_desktop_review_state(root, allow_locked_read=True), build_decision_review(root)


def test_actual_source_time_ignores_legacy_targets_and_selection_flags(pair):
    state, projection = pair
    down, up = projection.decisions
    # A canonical turn can use the initial picture instead of the primary
    # frame. Its timing has no per-event metadata.
    down = replace(down, source_step=0, annotation_step=1)
    steps = list(state.steps)
    steps[0] = {**steps[0], "input_observation": {"capture_ended_us": 100}}
    obs = dict(steps[up.source_step]["input_observation"],
               pre_event_target_window_us=5_000, pre_event_window_met=False,
               pre_event_frame_age_us=300_000, capture_watermark_reached=False)
    steps[up.source_step] = {**steps[up.source_step], "input_observation": obs}
    report = check_alignment(replace(state, steps=tuple(steps)),
                             replace(projection, decisions=(down, up)))
    assert report.checked == 2
    assert report.max_age_us == 99_900
    assert report.measurements == (AlignmentMeasurement(0, 99_900), AlignmentMeasurement(1, 5_000))
    assert report.mean_age_us == 52_450 and report.p95_age_us == 99_900
    assert "平均 52.450 ms" in report.summary()
    assert "P95 99.900 ms" in report.summary()
    assert "最大 99.900 ms" in report.summary()
    assert not any(word in report.summary() for word in ("目标", "达标", "超出"))


def test_p95_uses_nearest_rank_not_maximum_or_interpolation(pair):
    state, projection = pair
    steps, events, decisions = [], [], []
    for i in range(20):
        capture_us = i * 100_000
        event_us = capture_us + (20 - i) * 1_000
        steps.append({"input_observation": {"capture_ended_us": capture_us}})
        events.append({"timestamp_us": event_us})
        decisions.append(replace(projection.decisions[0], source_step=i, decision_start_us=event_us))
    steps.append({"input_observation": {"capture_ended_us": 2_000_000}})
    report = check_alignment(replace(state, steps=tuple(steps), input_events=tuple(events)),
                             replace(projection, decisions=tuple(decisions)))
    assert report.checked == 20 and report.mean_age_us == 10_500
    assert report.p95_age_us == 19_000 and report.max_age_us == 20_000
    assert [item.source for item in report.measurements] == list(range(20))


def test_unpaired_events_and_annotations_do_not_count_as_checked_decisions(pair):
    state, projection = pair
    initial = state.steps[0]["input_observation"]["capture_ended_us"]
    terminal = state.session["session"]["recorder"]["recording_segments"][0]["end_us"]
    down, up = state.input_events
    events = (dict(down, timestamp_us=initial), down, up, dict(up, timestamp_us=terminal+1))
    first, second = projection.decisions
    semantic = replace(second, decision_start_us=second.decision_start_us+1)
    metadata = state.session["session"]
    recorder = {**metadata["recorder"], "recording_segments": [
        {**metadata["recorder"]["recording_segments"][0], "end_event": len(events)}]}
    session = {**state.session, "session": {**metadata, "recorder": recorder}}
    report = check_alignment(replace(state, input_events=events, session=session),
                             replace(projection, decisions=(first, semantic)))
    assert (report.before_first, report.after_last) == (1, 1)
    assert report.checked == 1
    assert report.measurements == (AlignmentMeasurement(first.source_step, 5_000),)


@pytest.mark.parametrize("timing", ["post_event", "unspecified", None])
def test_old_material_has_no_pre_event_verdict(pair, timing):
    state, projection = pair
    session = state.session["session"]
    config = {} if timing is None else {"observation_timing": timing}
    recorder = {**session["recorder"], "continuous_capture": config}
    legacy = {**state.session, "session": {**session, "recorder": recorder}}
    report = check_alignment(replace(state, session=legacy), projection)
    assert not report.supported
    assert not report.measurements and report.checked == 0
    assert report.mean_age_us is report.p95_age_us is report.max_age_us is None
    assert "平均" not in report.summary()
    assert report.frames == 2 and report.events == 2


def test_capture_rates_are_measured_per_run_and_never_assumed_for_manual_review(pair):
    state, projection = pair
    metrics = dict(run_start_step=0, run_start_event=0)
    payload = dict(ok=True, control_generation="first", output_dir=str(state.session_dir),
                   session_id=state.session["session"]["session_id"], step_count=2,
                   event_count=2, recording_metrics=metrics)

    def report():
        run = _receipt(payload, state.session_dir, "first")
        assert run is not None
        return check_alignment(state, projection, run)

    assert "采样" not in report().summary()  # No backend in old receipts.
    metrics.update(capture_backend="dxgi", sample_fps=59.84, present_fps=0.0)
    assert "DXGI  ·  采样 59.8 次/秒  ·  桌面更新 0.0 帧/秒（不含复用）" in report().summary()
    assert not report().notes()
    metrics["present_fps"] = 23.57
    assert "桌面更新 23.6 帧/秒" in report().summary()
    assert "采样" not in check_alignment(state, projection).summary()
    metrics.update(capture_backend="pillow", capture_fallback_reason="Traceback: driver failure")
    fallback = report()
    assert "Pillow" in fallback.summary() and "桌面更新" not in fallback.summary()
    assert "已改用 Pillow" in fallback.notes() and "Traceback" not in fallback.notes()
    metrics.update(capture_backend="dxgi+pillow", present_fps=None)
    switched = report()
    assert "DXGI → Pillow" in switched.summary() and "桌面更新" not in switched.summary()
    assert "录制中" in switched.notes()


@pytest.mark.parametrize("invalid", [None, True, -1, "60", float("nan"), float("inf"), 10**400])
def test_invalid_optional_rates_do_not_discard_valid_receipt(tmp_path, invalid):
    payload = dict(ok=True, control_generation="test", output_dir=str(tmp_path),
                   session_id="test", step_count=2, event_count=0,
                   recording_metrics=dict(run_start_step=0, run_start_event=0,
                                          capture_backend="dxgi", sample_fps=invalid, present_fps=invalid))
    run = _receipt(payload, tmp_path, "test")
    assert run is not None and run.capture_summary() == "DXGI"
