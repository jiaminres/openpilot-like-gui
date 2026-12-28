"""Normal review navigates canonical pictures while preserving original edit indices."""
from dataclasses import replace
from concurrent.futures import Future
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guipilot.capture import recording_output_lock
from guipilot.decision_review import build_decision_review, decision_review_cache_key
from guipilot.recorder import decision_review_loader as loader
from guipilot.recorder.review_gallery import ReviewGalleryMixin
from guipilot.recorder.review_loading import ReviewLoadingMixin
from guipilot.recorder.review_player import ReviewPlayerMixin, _PlaybackClock, _PlaybackFrames
from guipilot.recorder.review_steps import (
    load_desktop_review_state, review_adjacent_step, review_annotation_step, review_frame_indices,
    review_nearest_step, review_source_is_locked, review_step_is_read_only, review_visual_state,
)
from tests.test_decision_review import files, held


@pytest.fixture
def state(tmp_path):
    root = held(tmp_path / "recording")
    raw = load_desktop_review_state(root, allow_locked_read=True)
    return replace(raw, decision_projection=build_decision_review(root))


def test_navigation_contains_no_old_middle_hold_frames_and_keeps_raw_positions(state):
    assert len(state.steps) == 8
    assert review_frame_indices(state) == (0, 3, 5, 7)
    assert review_adjacent_step(state, 0, 1) == 3
    assert review_adjacent_step(state, 3, -1) == 0
    assert review_nearest_step(state, 2) == 3
    assert review_nearest_step(state, 4) == 3
    owner = SimpleNamespace(review_state=state, selected_step=0, select_step=Mock())
    ReviewPlayerMixin.next_frame(owner)
    assert owner.select_step.call_args.args == (3,)
    owner.selected_step = 3
    ReviewPlayerMixin.previous_frame(owner)
    assert owner.select_step.call_args.args == (0,)
    assert [item["step_index"] for item in state.steps] == list(range(8))


def test_edit_mapping_uses_annotation_raw_position_and_terminal_is_never_action(state):
    first = replace(state.decision_projection.decisions[0], annotation_step=2)
    projected = replace(state.decision_projection, decisions=(first, *state.decision_projection.decisions[1:]))
    state = replace(state, decision_projection=projected)
    assert review_annotation_step(state, 0) == 2
    assert not review_step_is_read_only(state, 0)
    assert review_step_is_read_only(state, 7)
    assert review_step_is_read_only(replace(state, read_only=True), 0)
    assert review_visual_state(state, 0)["keys_down"] == ["KEY_A"]
    assert review_visual_state(state, 3)["keys_down"] == []  # release is a separate canonical decision


@pytest.mark.parametrize("missing_terminal", [False, True])
def test_appended_review_keeps_each_final_action_and_only_actual_terminal_pictures(tmp_path, missing_terminal):
    from tests.test_recorder_control_boundaries import _run_boundary_session
    from tests.test_recording_quality import _record

    root, _, _ = _run_boundary_session(tmp_path, idle=True, first_event=True, missing_terminal=missing_terminal)
    _record(root, "second")
    raw = load_desktop_review_state(root, allow_locked_read=True)
    projection = build_decision_review(root)
    state = replace(raw, decision_projection=projection)
    first, down, up = projection.decisions
    assert first.task_id and down.task_id == up.task_id and first.task_id != down.task_id
    assert first.source_step == 0 and first.hold_ms == 40
    assert first.decision_start_us == 10_000_000 and first.decision_end_us == 10_040_000
    assert not review_step_is_read_only(state, first.source_step)
    assert review_annotation_step(state, first.source_step) == first.source_step
    assert review_visual_state(state, first.source_step)["keys_down"] == ["KEY_B"]
    assert down.source_step == 1 and up.source_step == 2
    assert down.result_step == up.source_step
    assert first.result_step is None and first.result_image is None and up.result_step is None
    assert review_frame_indices(state) == (0, 1, 2)
    assert all(s.role == "decision_source" for s in projection.screenshots)

    owner = SimpleNamespace(review_state=state, selected_step=first.source_step,
        render_keyboard=Mock(), render_mouse=Mock(), hide_mouse_warning_tooltip=Mock(),
        mouse_label=Mock(), action_text=Mock(), effective_training_label=Mock(),
        effective_intent_label=Mock(), effective_intent_for_step=lambda _: ("", ""))
    ReviewGalleryMixin.render_inspector(owner)
    assert "按键：B" in owner.action_text.insert.call_args.args[1]
    assert first.result_step is None
    owner.effective_training_label.configure.assert_not_called()


@pytest.mark.parametrize("strategy,role", [("initial_snapshot", "initial"),
                                           ("late_interval_observation", "late_interval_observation")])
def test_image_without_an_input_remains_a_read_only_observation(tmp_path, strategy, role):
    import numpy as np
    from guipilot.capture import GuiInputSnapshot, RecordingSessionWriter
    from guipilot.recorder.review_steps import review_action_preview

    root = tmp_path / "idle"
    with RecordingSessionWriter(root, system_prompt="idle", capture_width=16, capture_height=8,
                                continuous_capture={"observation_timing": "pre_event"}) as writer:
        writer.write_step(np.zeros((8, 16, 3), dtype=np.uint8), timestamp_ms=5,
                          input_snapshot=GuiInputSnapshot(.005, 0, 0),
                          input_observation=dict(strategy=strategy, frame_role=role, explicit_no_input=True))
        writer.finish_recording_segment(end_us=100_000)
    raw = load_desktop_review_state(root, allow_locked_read=True)
    projection = build_decision_review(root)
    state = replace(raw, decision_projection=projection)
    assert not projection.decisions and review_frame_indices(state) == (0,)
    assert state.screenshot_by_source[0].role == "observation"
    assert review_step_is_read_only(state, 0)
    assert "观察画面" in review_action_preview(state, 0)[0]


def test_player_tick_and_preload_skip_all_nonprojected_images(state):
    owner = SimpleNamespace(review_state=state, selected_step=0, playing=True,
        _cancel_playback_tick=Mock(), _speed_factor=lambda: 1., _play_tick=Mock(),
        root=SimpleNamespace(after=Mock(return_value="tick"), after_idle=Mock(return_value="idle")),
        player_preload_after_id=None, _preload_neighbor_player_frames=Mock())
    ReviewPlayerMixin._schedule_playback_tick(owner)
    assert owner.root.after.call_args.args[0] == 80  # screenshot0→3, not raw0→1=20ms
    ReviewPlayerMixin._schedule_player_preload(owner)
    assert owner.player_preload_queue == [3, 5]
    owner.select_step = Mock()
    owner._schedule_playback_tick = Mock()
    ReviewPlayerMixin._play_tick(owner)
    assert owner.select_step.call_args.args == (3,)


def test_playback_uses_elapsed_time_and_keeps_position_when_speed_changes(monkeypatch):
    from guipilot.recorder import review_player

    times = (0, 8, 16, 24, 33, 40, 400)
    app = ReviewPlayerMixin()
    app.review_state = SimpleNamespace(steps=[dict(timestamp_ms=t) for t in times], decision_projection=None)
    app.playing, app.playback_after_id, app.selected_step = True, None, 0
    app.root = SimpleNamespace(after=Mock(return_value="tick"), after_cancel=Mock())
    app.speed = SimpleNamespace(get=lambda: "8.0x")
    app._playback_clock = _PlaybackClock(0, 0, 1.)
    monkeypatch.setattr(review_player.time, "perf_counter", lambda: .032)
    app.on_speed_selected()
    assert app._playback_clock.media_ms == 32
    app.select_step = Mock()
    monkeypatch.setattr(review_player.time, "perf_counter", lambda: .035)
    app._play_tick()
    assert app.select_step.call_args.args == (5,)  # 32 + 3 * 8 ms; skip expired motion frames


def test_playback_prefetch_stays_bounded_and_discards_the_previous_page(tmp_path):
    a = SimpleNamespace(session_dir=tmp_path, decision_projection=None,
                        steps=[dict(timestamp_ms=i, frame={"path": f"{i}.png"}) for i in range(700)])
    frames = _PlaybackFrames()
    frames.pool.shutdown()
    frames.pool = Mock()
    frames.pool.submit.side_effect = lambda *_: Future()
    clock, size = _PlaybackClock(0, 0, 8), (1200, 700)
    frames.plan(a, 0, clock, .03, size)
    assert len(frames.jobs) == 5 and min(frames.jobs) == 240
    active = frames.jobs[240]
    active.set_running_or_notify_cancel()
    assert frames.ready(240) is None and frames.take(240, size) is None
    image = Mock()
    pending = list(frames.jobs.values())[1:]
    a.history_page = SimpleNamespace(start_step=410, end_step=430)
    frames.plan(a, 410, clock, .05, size)
    active.set_result(image)
    image.close.assert_called_once()
    assert all(job.cancelled() for job in pending)
    assert set(frames.jobs) == {411, 429}
    last = Mock()
    frames.jobs[429].set_result(last)
    assert frames.ready(428) is None and frames.ready(429) == 429
    assert frames.take(429, (500, 300)) is None
    assert frames.take(429, size) is last
    frames.close()
    assert not frames.jobs and frames.steps is None
    last.close.assert_not_called()  # ownership transferred to the renderer


def test_arbitrary_progress_seek_is_snapped_without_renumbering_original_steps(state):
    owner = SimpleNamespace(review_state=state, selected_step=0, gallery_selection=set(),
        render_selected_step=Mock(), _schedule_gallery_render=Mock())
    ReviewGalleryMixin.select_step(owner, 2, redraw_gallery=False)
    assert owner.selected_step == 3
    ReviewGalleryMixin.select_step(owner, 6, redraw_gallery=False)
    assert owner.selected_step == 5


def test_normal_inspector_shows_merged_hold_release_and_read_only_result_not_raw_events(state):
    owner = SimpleNamespace(review_state=state, selected_step=0, keyboard_canvas=Mock(),
        render_keyboard=Mock(), render_mouse=Mock(), hide_mouse_warning_tooltip=Mock(),
        mouse_label=Mock(), action_text=Mock(), effective_training_label=Mock(), effective_intent_label=Mock(),
        effective_intent_for_step=lambda _step: ("意图", "当前意图"))
    ReviewGalleryMixin.render_inspector(owner)
    preview = owner.action_text.insert.call_args.args[1]
    assert "A" in preview and "保持100毫秒" in preview
    for forbidden in ("记录事件", "轮询观察", "无独立画面", "event_index", "+0"):
        assert forbidden not in preview
    owner.selected_step = 3
    ReviewGalleryMixin.render_inspector(owner)
    assert owner.render_keyboard.call_args.args[0] == set()
    assert "无按下" in owner.action_text.insert.call_args.args[1]
    owner.selected_step = 7
    ReviewGalleryMixin.render_inspector(owner)
    assert "没有待执行动作" in owner.action_text.insert.call_args.args[1]
    owner.effective_training_label.configure.assert_not_called()


def test_read_only_snapshot_works_with_training_lock_without_any_source_write(tmp_path):
    root = held(tmp_path / "active-source")
    def source_files():
        return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*")
            if path.is_file() and path.name != "recording.lock"}
    with recording_output_lock(root, kind="guipilot-training-source"):
        before = source_files()  # Windows correctly denies reads of the locked byte itself.
        lock_version = (root / "recording.lock").stat().st_mtime_ns
        assert review_source_is_locked(root)
        loaded = load_desktop_review_state(root, allow_locked_read=True)
        assert loaded.read_only and len(loaded.steps) == 8
        assert source_files() == before
        assert (root / "recording.lock").stat().st_mtime_ns == lock_version
    assert not review_source_is_locked(root)


def test_projection_cache_is_loaded_without_heavy_child_or_source_mutation(tmp_path, monkeypatch):
    root = held(tmp_path / "recording")
    cache = tmp_path / "appdata"
    monkeypatch.setattr(loader, "review_cache_root", lambda: cache)
    projection = build_decision_review(root)
    output = cache / "decisions" / f"{decision_review_cache_key(root)}.json"
    output.parent.mkdir(parents=True)
    output.write_text(json.dumps(projection.to_dict()), encoding="utf-8")
    before = files(root)
    monkeypatch.setattr(loader.subprocess, "Popen", lambda *_a, **_k: pytest.fail("valid cache must not spawn"))
    assert loader.load_canonical_review(root) == projection
    assert files(root) == before


def test_hidden_child_uses_cpu_and_only_external_cache_and_cancel_targets_only_that_child(tmp_path, monkeypatch):
    root = held(tmp_path / "recording")
    cache = tmp_path / "appdata"
    monkeypatch.setattr(loader, "review_cache_root", lambda: cache)
    token, stopped, created = threading.Event(), [], []
    class Process:
        returncode = None
        def communicate(self, timeout=None):
            if timeout is not None:
                token.set()
                raise subprocess.TimeoutExpired("fake-child", timeout)
            return "", ""
        def poll(self): return self.returncode
    def spawn(argv, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "-1"
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert Path(argv[argv.index("--output") + 1]).is_relative_to(cache)
        child = Process()
        created.append(child)
        return child
    def stop(child):
        stopped.append(child)
        child.returncode = 1
    monkeypatch.setattr(loader.subprocess, "Popen", spawn)
    monkeypatch.setattr(loader, "terminate_process_tree", stop)
    before = files(root)
    with pytest.raises(InterruptedError):
        loader.load_canonical_review(root, cancel_event=token)
    assert stopped == created and len(stopped) == 1
    assert files(root) == before


def test_gallery_cache_location_is_outside_recording_and_loader_never_auto_recovers_sidecar():
    import inspect
    body = inspect.getsource(ReviewLoadingMixin.load_session)
    assert "restore_pending_step_edits(" not in body
    cache = inspect.getsource(ReviewLoadingMixin._start_gallery_cache_build)
    assert 'review_cache_root() / "thumbnails"' in cache
    assert 'session_dir / "thumbnails"' not in cache


def test_projection_loader_cold_import_has_no_torch_models_or_data():
    script = ("import sys; import guipilot.recorder.decision_review_loader; "
        "assert 'torch' not in sys.modules; assert 'guipilot.data' not in sys.modules; "
        "assert 'guipilot.models' not in sys.modules")
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
    assert result.returncode == 0, result.stderr
