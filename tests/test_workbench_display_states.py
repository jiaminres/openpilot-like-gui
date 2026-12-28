"""Rendering must not disrupt the execution worker or extend the capture clock."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guipilot.recorder import execution_page, live_annotation


def test_execution_art_cannot_interrupt_launch_or_cleanup(monkeypatch, tmp_path):
    page = execution_page.ExecutionPageMixin()
    page.root = Mock()
    page.execution_status_shell = Mock()
    page.execution_mode_badge = Mock()
    page.execution_status = Mock()
    page.execution_engine = Mock()
    page.main_chat = Mock()
    page.execution_context = Mock()
    page.execution_close_after_exit = False
    page._status_draw_pending = False
    page._draw_execution_status = Mock(side_effect=MemoryError("art unavailable"))
    page._return_to_setup = Mock()
    page._sync_execution_controls = Mock()
    queue = []
    page.execution_status_shell.after_idle.side_effect = queue.append
    child = Mock()
    worker = Mock()
    monkeypatch.setattr(execution_page, "runtime_cache_environment", lambda _: {})
    monkeypatch.setattr(execution_page, "subprocess", SimpleNamespace(
        Popen=Mock(return_value=child), PIPE=-1, STDOUT=-2))
    monkeypatch.setattr(execution_page, "threading", SimpleNamespace(Thread=Mock(return_value=worker)))
    page._launch_execution_job(tmp_path)
    assert worker.start.call_count == 2
    assert page.execution_process is child
    page._queue_execution_status_draw()
    page._queue_execution_status_draw()
    assert len(queue) == 1
    with pytest.raises(MemoryError, match="art unavailable"):
        queue.pop()()
    child.poll.return_value = 0
    page._finish_execution_job(child, page.execution_generation, 0, None)
    assert page.execution_process is None
    assert not page.worker_ready
    page.main_chat.hide_keys.assert_called_once()


@pytest.mark.parametrize("paused", [True, False])
def test_finishing_recording_stays_visible_and_clock_ignores_flush(monkeypatch, paused):
    overlay = live_annotation.LiveRecordingOverlay.__new__(live_annotation.LiveRecordingOverlay)
    overlay.root = Mock()
    overlay.closed = overlay.finishing = False
    overlay.paused = paused
    overlay.visible_clock_base_ms = 35000
    overlay.visible_clock_anchor_perf = 100.0
    overlay.snapshot = None
    overlay._remember_external_foreground_window = Mock()
    overlay.reader = Mock()
    overlay.reader.refresh.return_value = None
    overlay._stage_text = Mock()
    overlay._stage_dot = Mock()
    overlay.status_label = Mock()
    overlay.elapsed_label = Mock()
    overlay.pause_button = overlay.resume_button = overlay.finish_button = None
    monkeypatch.setattr(live_annotation, "time", SimpleNamespace(perf_counter=lambda: 105.))
    overlay.set_finishing()
    end = 35000 if paused else 40000
    assert overlay._live_end_ms(now_perf=130.) == end
    overlay._refresh()
    overlay.status_label.configure.assert_called_with(text="正在保存录制…")
    overlay.elapsed_label.configure.assert_called_with(text=live_annotation.format_live_duration(end))
    overlay.snapshot = SimpleNamespace(last_timestamp_ms=end+40)
    assert overlay._live_end_ms(now_perf=160.) == end+40


def test_marker_lookup_uses_latest_task_ids_and_does_not_retarget_a_drag():
    overlay = live_annotation.LiveRecordingOverlay.__new__(live_annotation.LiveRecordingOverlay)
    overlay.timeline_boundary_payloads = {"task_boundary_0": ("first", "next")}
    overlay._drag_timeline_boundary = Mock()
    event = SimpleNamespace(widget=Mock())
    event.widget.gettags.return_value = ("task_boundary_0", "task_boundary", "current")
    overlay._press_timeline_marker(event)
    overlay.timeline_boundary_payloads["task_boundary_0"] = ("other", "later")
    assert overlay.timeline_drag_payload == ("first", "next")
    overlay._drag_timeline_boundary.assert_called_once_with(event)
