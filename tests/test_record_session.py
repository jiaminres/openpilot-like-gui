import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from guipilot.capture import (
    GuiInputSnapshot,
    RecordingSessionWriter,
    iter_recording_steps,
    load_recording_session,
)
from guipilot.recorder import record_session as recorder


def test_task_end_without_active_segment_does_not_request_boundary_frame():
    flush_calls = []
    writer = SimpleNamespace(
        finish_active_task=lambda *, status: None,
    )
    async_writer = SimpleNamespace(
        flush=lambda: flush_calls.append(True),
    )

    capture_boundary = recorder.apply_live_task_control_command(
        recorder.RecorderControlCommand(
            "task_end",
            {"status": "achieved"},
        ),
        writer=writer,
        async_writer=async_writer,
        args=SimpleNamespace(),
    )

    assert flush_calls == [True]
    assert capture_boundary is False


def test_record_session_run_with_fake_dependencies_writes_raw_timeline(tmp_path):
    output_dir = tmp_path / "session"

    payload = run_test_recording_session(
        _args(output_dir, system_prompt="你是地下城桌面操作助手。", overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [
                GuiInputSnapshot(timestamp_s=0.00, cursor_x=10, cursor_y=20),
                GuiInputSnapshot(
                    timestamp_s=0.05, cursor_x=12, cursor_y=22, keys_down=("KEY_A",)
                ),
                GuiInputSnapshot(
                    timestamp_s=0.10,
                    cursor_x=18,
                    cursor_y=28,
                    mouse_buttons_down=("MOUSE_LEFT",),
                ),
            ]
        ),
    )

    session = load_recording_session(output_dir)
    steps = tuple(iter_recording_steps(output_dir))

    assert payload["ok"] is True
    assert payload["source"] == "screen"
    assert payload["input"] == "windows"
    assert payload["step_count"] == 3
    assert payload["frame_count"] == 3
    assert payload["thumbnail_count"] == 0
    assert payload["task_segments"] == []
    assert session["session"]["system_prompt"] == "你是地下城桌面操作助手。"
    assert session["session"]["recorder"]["frame_storage"]["format"] == "png"
    assert session["session"]["recorder"]["frame_storage"]["compression_level"] == 0
    assert session["session"]["recorder"]["thumbnail_enabled"] is False
    assert session["session"]["recorder"]["capture_mode"] == "input_events"
    assert "interval_ms" not in session["session"]["recorder"]
    assert [step["timestamp_ms"] for step in steps] == [0, 50, 100]
    assert steps[0]["input_state"]["keys_down"] == []
    assert steps[1]["input_state"]["keys_down"] == ["KEY_A"]
    assert steps[2]["input_state"]["mouse_buttons_down"] == ["MOUSE_LEFT"]
    assert steps[0]["input_observation"]["strategy"] == "initial_snapshot"
    assert steps[1]["input_observation"]["strategy"] == "input_event"
    assert steps[1]["input_observation"]["source_step"] == 0
    assert steps[1]["input_observation"]["latency_ms"] == 50
    assert (
        steps[0]["input_state"]["cursor"]["coordinate"] == "capture_region_normalized"
    )
    assert steps[0]["input_state"]["cursor"]["reference_width"] == 1500
    assert steps[0]["input_state"]["cursor"]["reference_height"] == 1500
    assert (output_dir / "frames" / "frame_000000.png").exists()
    assert (output_dir / "steps.jsonl").exists()


def test_record_session_uses_actual_input_event_timestamps(tmp_path):
    output_dir = tmp_path / "session"

    payload = run_test_recording_session(
        _args(output_dir, overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [
                GuiInputSnapshot(timestamp_s=0.00, cursor_x=0, cursor_y=0),
                GuiInputSnapshot(
                    timestamp_s=0.13,
                    cursor_x=1,
                    cursor_y=1,
                    keys_down=("KEY_A",),
                ),
            ]
        ),
    )

    steps = tuple(iter_recording_steps(output_dir))
    assert [step["timestamp_ms"] for step in steps] == [0, 130]
    assert payload["recording_metrics"]["dt_max_ms"] == 130


def test_record_session_long_key_hold_writes_only_press_and_release_frames(tmp_path):
    output_dir = tmp_path / "session"

    run_test_recording_session(
        _args(output_dir, overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [
                GuiInputSnapshot(timestamp_s=0.00, cursor_x=0, cursor_y=0),
                GuiInputSnapshot(
                    timestamp_s=0.01,
                    cursor_x=0,
                    cursor_y=0,
                    keys_down=("KEY_A",),
                    capture_reason="key_press",
                ),
                GuiInputSnapshot(
                    timestamp_s=8.01,
                    cursor_x=0,
                    cursor_y=0,
                    capture_reason="key_release",
                ),
            ]
        ),
    )

    steps = tuple(iter_recording_steps(output_dir))
    assert [step["timestamp_ms"] for step in steps] == [0, 10, 8_010]
    assert [step["dt_ms"] for step in steps] == [0, 10, 8_000]
    assert [step["input_state"]["keys_down"] for step in steps] == [
        [],
        ["KEY_A"],
        [],
    ]


def test_record_session_does_not_write_annotation_hotkey_edges(tmp_path):
    # F8 按下和释放会驱动实时标注圆盘，但过滤后没有目标应用输入变化，不能生成训练帧。
    output_dir = tmp_path / "session"

    run_test_recording_session(
        _args(output_dir, overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [
                GuiInputSnapshot(
                    timestamp_s=0.0,
                    cursor_x=0,
                    cursor_y=0,
                ),
                GuiInputSnapshot(
                    timestamp_s=0.1,
                    cursor_x=0,
                    cursor_y=0,
                    keys_down=("KEY_F8",),
                    capture_reason="key_press",
                ),
                GuiInputSnapshot(
                    timestamp_s=0.2,
                    cursor_x=0,
                    cursor_y=0,
                    capture_reason="key_release",
                ),
                GuiInputSnapshot(
                    timestamp_s=0.3,
                    cursor_x=0,
                    cursor_y=0,
                    keys_down=("KEY_A",),
                    capture_reason="key_press",
                ),
            ]
        ),
    )

    steps = tuple(iter_recording_steps(output_dir))
    assert len(steps) == 2
    assert [step["timestamp_ms"] for step in steps] == [0, 300]
    assert [step["input_state"]["keys_down"] for step in steps] == [
        [],
        ["KEY_A"],
    ]


def test_record_session_resume_overwrites_session_system_prompt(tmp_path):
    # 续录使用当前 GUI 值覆盖会话旧值，历史和新增 Step 训练时都读取同一字段。
    output_dir = tmp_path / "session"
    with RecordingSessionWriter(
        output_dir,
        system_prompt="旧系统提示词",
        source="screen",
    ):
        pass

    payload = run_test_recording_session(
        _args(output_dir, system_prompt="  新系统提示词  "),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)]
        ),
    )

    session = load_recording_session(output_dir)
    assert payload["task_segments"] == []
    assert session["session"]["system_prompt"] == "新系统提示词"
    recorder_payload = session["session"]["recorder"]
    assert recorder_payload["capture_mode"] == "input_events"
    assert "interval_ms" not in recorder_payload


def test_record_session_normal_finish_closes_existing_active_task(tmp_path):
    # 正常保存必须把仍活动的任务封闭到最终已提交 Step，形成可训练左闭右开区间。
    output_dir = tmp_path / "session"
    with RecordingSessionWriter(
        output_dir,
        system_prompt="旧系统提示词",
        source="screen",
    ) as writer:
        writer.start_task("进图杀怪")

    run_test_recording_session(
        _args(output_dir, system_prompt="新系统提示词"),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)]
        ),
    )

    session = load_recording_session(output_dir)
    assert session["session"]["system_prompt"] == "新系统提示词"
    assert session["task_segments"][0]["status"] == "achieved"
    assert session["task_segments"][0]["end_step"] == 1
    assert len(tuple(iter_recording_steps(output_dir))) == 1


def test_record_session_capture_region_defines_normalized_coordinate_space(tmp_path):
    output_dir = tmp_path / "session"

    payload = run_test_recording_session(
        _args(
            output_dir,
            left=10,
            top=20,
            capture_width=16,
            capture_height=8,
            overwrite=True,
        ),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [GuiInputSnapshot(timestamp_s=0.0, cursor_x=10, cursor_y=20)]
        ),
    )

    session = load_recording_session(output_dir)
    steps = tuple(iter_recording_steps(output_dir))
    assert payload["ok"] is True
    assert session["session"]["capture"]["region"] == {
        "left": 10,
        "top": 20,
        "width": 16,
        "height": 8,
    }
    assert "recording_viewport" not in session["session"]["capture"]
    assert session["session"]["capture"]["coordinate_space"]["reference_width"] == 1500
    assert steps[0]["input_state"]["cursor"] == {
        "mode": "absolute_pointer",
        "x": 0,
        "y": 0,
        "coordinate": "capture_region_normalized",
        "reference_width": 1500,
        "reference_height": 1500,
    }


def test_record_session_append_continues_timestamp_without_process_gap(tmp_path):
    output_dir = tmp_path / "session"

    run_test_recording_session(
        _args(output_dir, overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [
                GuiInputSnapshot(timestamp_s=0.00, cursor_x=0, cursor_y=0),
                GuiInputSnapshot(
                    timestamp_s=0.13,
                    cursor_x=1,
                    cursor_y=1,
                    keys_down=("KEY_A",),
                ),
            ]
        ),
    )
    run_test_recording_session(
        _args(output_dir, overwrite=False),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [
                GuiInputSnapshot(timestamp_s=0.00, cursor_x=3, cursor_y=3),
                GuiInputSnapshot(
                    timestamp_s=0.13,
                    cursor_x=4,
                    cursor_y=4,
                    keys_down=("KEY_B",),
                ),
            ]
        ),
    )

    steps = tuple(iter_recording_steps(output_dir))
    assert [step["step_index"] for step in steps] == [0, 1, 2, 3]
    assert [step["timestamp_ms"] for step in steps] == [0, 130, 131, 261]
    assert [step["dt_ms"] for step in steps] == [0, 130, 1, 130]


def test_next_recording_timestamp_ms_resolves_millisecond_rounding_collisions():
    # 首帧保留真实候选值；后续相同或倒退的取整结果至少前进 1ms。
    assert recorder.next_recording_timestamp_ms(0, previous_timestamp_ms=None) == 0
    assert recorder.next_recording_timestamp_ms(10, previous_timestamp_ms=10) == 11
    assert recorder.next_recording_timestamp_ms(9, previous_timestamp_ms=10) == 11
    assert recorder.next_recording_timestamp_ms(25, previous_timestamp_ms=10) == 25


def test_record_session_closes_internally_created_input_poller(tmp_path):
    output_dir = tmp_path / "session"
    poller = SequenceInputPoller(
        [
            GuiInputSnapshot(timestamp_s=0.00, cursor_x=0, cursor_y=0),
        ]
    )
    run_test_recording_session(
        _args(output_dir, overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=poller,
    )

    assert poller.closed is True


def test_input_poller_close_error_does_not_replace_recording_error():
    class FailingClosePoller:
        def close(self):
            raise OSError("close failed")

    with pytest.raises(ValueError, match="recording failed") as caught:
        with recorder.input_poller_lifetime(FailingClosePoller()):
            raise ValueError("recording failed")

    assert any(
        "input poller close also failed" in note
        for note in getattr(caught.value, "__notes__", ())
    )


def test_recording_output_lock_rejects_a_second_writer_and_releases_kernel_lock(
    tmp_path,
):
    # 同一 session 目录同时只能有一个录制进程，避免 PNG、JSONL 和 metadata 交叉写入。
    output_dir = tmp_path / "session"

    with recorder.recording_output_lock(output_dir):
        assert (output_dir / "recording.lock").exists()
        with pytest.raises(RuntimeError, match="already locked"):
            with recorder.recording_output_lock(output_dir):
                pass

    # 锁文件可长期保留，真正所有权由随文件句柄自动释放的操作系统锁决定。
    assert (output_dir / "recording.lock").exists()

    # 上一个上下文退出后，同一目录可以立即重新取得锁。
    with recorder.recording_output_lock(output_dir):
        pass


def test_recording_output_lock_reuses_unlocked_incomplete_lock_file(tmp_path):
    # 崩溃残留空文件没有内核锁，下一次录制应直接复用，而不是永久阻塞该目录。
    output_dir = tmp_path / "session"
    output_dir.mkdir()
    (output_dir / "recording.lock").write_text("", encoding="utf-8")

    with recorder.recording_output_lock(output_dir):
        # Windows 会阻止第二个文件句柄读取已锁定字节；能够进入上下文本身已经证明残留空文件可复用。
        pass

    # 锁释放后再读取诊断 payload，避免把 Windows 字节锁的共享读取限制误判成实现错误。
    payload = json.loads((output_dir / "recording.lock").read_text(encoding="utf-8"))
    assert payload["kind"] == "guipilot-production-recording"

    assert (output_dir / "recording.lock").exists()


def test_record_session_preserves_loop_error_when_async_writer_close_also_fails(
    tmp_path, monkeypatch
):
    # 清理失败不能覆盖截图线程的原始异常，否则现场只剩次生错误。
    class FailingAsyncWriter:
        def __init__(self, _writer, **_kwargs):
            pass

        def start(self):
            pass

        def close(self):
            raise OSError("异步写入器关闭失败")

    class FailingFrameSource:
        def frame(self, step_index=0):
            raise ValueError(f"截图失败：{step_index}")

    monkeypatch.setattr(recorder, "AsyncRecordingStepWriter", FailingAsyncWriter)

    with pytest.raises(ValueError, match="截图失败") as exc_info:
        run_test_recording_session(
            _args(tmp_path / "session", overwrite=True),
            frame_source=FailingFrameSource(),
            input_poller=SequenceInputPoller(
                [GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)]
            ),
        )

    assert any(
        "异步写入器关闭失败" in note
        for note in getattr(exc_info.value, "__notes__", ())
    )


def test_record_session_control_file_pause_is_control_event_not_input_change(tmp_path):
    control_file = tmp_path / "control.json"
    control_file.write_text('{"command":"pause"}', encoding="utf-8")
    baseline = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)
    poller = SequenceInputPoller(
        [
            GuiInputSnapshot(
                timestamp_s=0.001, cursor_x=5, cursor_y=6, keys_down=("KEY_A",)
            ),
        ]
    )
    args = SimpleNamespace(input_poll_ms=1, control_file=control_file)

    snapshot, observation, control_action = recorder._sample_next_input_state(
        poller,
        baseline=baseline,
        args=args,
        frame_step=3,
        frame_timestamp_ms=30,
    )

    assert snapshot == baseline
    assert control_action == "pause"
    assert observation["strategy"] == "control_pause_after_frame"
    assert not control_file.exists()


def test_record_session_control_file_finish_is_process_control_not_input_change(
    tmp_path,
):
    control_file = tmp_path / "control.json"
    control_file.write_text("finish", encoding="utf-8")
    baseline = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)
    poller = SequenceInputPoller(
        [GuiInputSnapshot(timestamp_s=0.001, cursor_x=5, cursor_y=6)]
    )
    args = SimpleNamespace(input_poll_ms=1, control_file=control_file)

    snapshot, observation, control_action = recorder._sample_next_input_state(
        poller,
        baseline=baseline,
        args=args,
        frame_step=3,
        frame_timestamp_ms=30,
    )

    assert snapshot == baseline
    assert control_action == "finish"
    assert observation["strategy"] == "control_finish_after_frame"
    assert not control_file.exists()


def test_record_session_consumes_queued_control_commands_in_filename_order(tmp_path):
    control_file = tmp_path / "control.json"
    pause_path = tmp_path / "control.json.00000000000000000001.a.command"
    resume_path = tmp_path / "control.json.00000000000000000002.b.command"
    pause_path.write_text('{"command":"pause"}', encoding="utf-8")
    resume_path.write_text('{"command":"resume"}', encoding="utf-8")

    assert (
        recorder._consume_control_file_command(
            control_file, allowed={"pause", "finish"}
        )
        == "pause"
    )
    assert (
        recorder._consume_control_file_command(
            control_file, allowed={"resume", "finish"}
        )
        == "resume"
    )
    assert not pause_path.exists()
    assert not resume_path.exists()


def test_record_session_control_command_survives_claim_cleanup_failure(
    tmp_path, monkeypatch
):
    control_file = tmp_path / "control.json"
    command_path = tmp_path / "control.json.00000000000000000001.a.command"
    command_path.write_text('{"command":"pause"}', encoding="utf-8")
    original_unlink = Path.unlink

    def fail_claim_cleanup(path: Path, *args, **kwargs) -> None:
        # 模拟 Windows 杀毒软件或索引器在读取后短暂占用已经认领的临时文件。
        if path.name.endswith(".consuming"):
            raise PermissionError("claim file is temporarily busy")
        original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_claim_cleanup)

    assert (
        recorder._consume_control_file_command(
            control_file, allowed={"pause", "finish"}
        )
        == "pause"
    )
    assert not command_path.exists()


def test_record_session_preserves_and_consumes_only_current_control_generation(
    tmp_path,
):
    control_file = tmp_path / "control.json"
    stale_path = tmp_path / "control.json.old.0001.a.command"
    current_path = tmp_path / "control.json.current.0002.b.command"
    stale_path.write_text('{"command":"finish","generation":"old"}', encoding="utf-8")
    current_path.write_text(
        '{"command":"pause","generation":"current"}', encoding="utf-8"
    )

    recorder.clear_control_file(control_file, preserve_generation="current")

    assert not stale_path.exists()
    assert current_path.exists()
    assert (
        recorder._consume_control_file_command(
            control_file,
            allowed={"pause", "finish"},
            control_generation="current",
        )
        == "pause"
    )


def test_sample_next_input_state_ignores_cursor_only_change_until_non_cursor_input():
    baseline = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)
    poller = SequenceInputPoller(
        [
            GuiInputSnapshot(timestamp_s=0.001, cursor_x=10, cursor_y=0),
            GuiInputSnapshot(
                timestamp_s=0.002,
                cursor_x=20,
                cursor_y=0,
                mouse_buttons_down=("MOUSE_LEFT",),
            ),
        ]
    )
    args = SimpleNamespace(input_poll_ms=1, control_file=None)

    snapshot, observation, control_action = recorder._sample_next_input_state(
        poller,
        baseline=baseline,
        args=args,
        frame_step=3,
        frame_timestamp_ms=30,
    )

    assert control_action is None
    assert snapshot.cursor_x == 20
    assert snapshot.mouse_buttons_down == ("MOUSE_LEFT",)
    assert observation["strategy"] == "input_event"
    assert observation["changed"] is True


def test_cursor_only_motion_without_held_button_does_not_require_capture():
    baseline = GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)
    moved = GuiInputSnapshot(
        timestamp_s=0.003,
        cursor_x=30,
        cursor_y=0,
    )

    assert recorder._snapshot_requires_capture(baseline, moved) is False


def test_mouse_drag_middle_frames_are_rate_limited_but_release_is_not():
    # press 已经形成上一张严格对齐的事件帧。
    pressed = GuiInputSnapshot(
        timestamp_s=1.0,
        cursor_x=10,
        cursor_y=10,
        mouse_buttons_down=("MOUSE_LEFT",),
        capture_reason="mouse_press",
    )

    # 20ms 后的拖拽中间态过密，不应继续占用 PNG 写盘队列。
    dense_drag = GuiInputSnapshot(
        timestamp_s=1.02,
        cursor_x=20,
        cursor_y=20,
        mouse_buttons_down=("MOUSE_LEFT",),
        capture_reason="mouse_drag",
    )

    # 到达内部 50ms 上限后保留一张轨迹帧。
    sampled_drag = GuiInputSnapshot(
        timestamp_s=1.05,
        cursor_x=40,
        cursor_y=40,
        mouse_buttons_down=("MOUSE_LEFT",),
        capture_reason="mouse_drag",
    )

    # release 是离散边沿，即使紧跟上一帧也必须捕获。
    released = GuiInputSnapshot(
        timestamp_s=1.021,
        cursor_x=21,
        cursor_y=21,
        mouse_buttons_down=(),
        capture_reason="mouse_release",
    )

    assert recorder._snapshot_requires_capture(pressed, dense_drag) is False
    assert recorder._snapshot_requires_capture(pressed, sampled_drag) is True
    assert recorder._snapshot_requires_capture(pressed, released) is True


def test_record_session_pause_until_resume_records_pause_segment(tmp_path):
    frame = np.zeros((8, 16, 3), dtype=np.uint8)
    session_dir = tmp_path / "session"
    control_file = tmp_path / "control.json"
    control_file.write_text("resume", encoding="utf-8")
    poller = SequenceInputPoller(
        [GuiInputSnapshot(timestamp_s=0.001, cursor_x=1, cursor_y=2)]
    )
    args = SimpleNamespace(input_poll_ms=1, control_file=control_file)

    with RecordingSessionWriter(
        session_dir,
        system_prompt="测试系统提示词",
        overwrite=True,
    ) as writer:
        writer.write_step(
            frame,
            input_snapshot=GuiInputSnapshot(timestamp_s=0, cursor_x=0, cursor_y=0),
            timestamp_ms=0,
        )
        snapshot, finish_requested, pause_duration_ms = (
            recorder._pause_until_resume_or_finish(
                writer,
                poller,
                args=args,
            )
        )

    session = load_recording_session(session_dir)
    assert finish_requested is False
    assert pause_duration_ms >= 0
    assert snapshot.cursor_x == 1
    assert len(session["pause_segments"]) == 1


def test_recording_loop_enqueues_current_frame_before_waiting_for_next_event(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "session"
    operation_order: list[str] = []
    original_write_step = recorder.AsyncRecordingStepWriter.write_step

    def record_write_step(self, *args, **kwargs):
        operation_order.append("write")
        return original_write_step(self, *args, **kwargs)

    def request_finish(_poller, *, baseline, **_kwargs):
        operation_order.append("wait")
        return (
            baseline,
            {"strategy": "control_finish_after_frame", "changed": False},
            "finish",
        )

    monkeypatch.setattr(
        recorder.AsyncRecordingStepWriter, "write_step", record_write_step
    )
    monkeypatch.setattr(recorder, "_sample_next_input_state", request_finish)

    run_test_recording_session(
        _args(output_dir, overwrite=True),
        frame_source=FakeFrameSource(width=16, height=8),
        input_poller=SequenceInputPoller(
            [GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)]
        ),
    )

    assert operation_order == ["write", "wait"]
    assert len(tuple(iter_recording_steps(output_dir))) == 1


def test_record_session_parser_no_longer_exposes_test_backend_switches(capsys):
    with pytest.raises(SystemExit) as exc_info:
        recorder.main(["--help"])
    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "--source" not in output
    assert "--input {" not in output
    assert "--input INPUT" not in output
    assert "--action-window-ms" not in output
    assert "--max-steps" not in output


def test_wheel_interval_event_is_detected_only_on_the_new_snapshot():
    consumed = GuiInputSnapshot(
        timestamp_s=1.0,
        cursor_x=10,
        cursor_y=20,
        wheel_delta_y=1,
    )
    idle = GuiInputSnapshot(timestamp_s=1.1, cursor_x=10, cursor_y=20)
    new_wheel = GuiInputSnapshot(
        timestamp_s=1.2,
        cursor_x=10,
        cursor_y=20,
        wheel_delta_y=-1,
    )

    # 已消费增量从 1 回到 0 不是新事件，不能额外生成一帧。
    assert recorder._snapshots_differ(consumed, idle) is False
    assert recorder._snapshot_has_non_cursor_input_change(consumed, idle) is False

    # 新 snapshot 携带非零增量时才触发当前 transition 的滚轮事件。
    assert recorder._snapshots_differ(idle, new_wheel) is True
    assert recorder._snapshot_has_non_cursor_input_change(idle, new_wheel) is True


def test_validate_args_requires_control_file_for_generation(tmp_path):
    # generation 只用于隔离 control file 队列，不能作为孤立 CLI 参数出现。
    args = _args(tmp_path / "session")
    args.control_generation = "generation-1"

    with pytest.raises(ValueError, match="requires control-file"):
        recorder._validate_args(args)


@pytest.mark.parametrize("generation", ("", "bad generation", "../escape", "中文"))
def test_validate_args_rejects_unsafe_control_generation(tmp_path, generation):
    # generation 会进入文件名，生产 CLI 仅接受不会改变目录或 glob 语义的 ASCII 字符。
    args = _args(tmp_path / "session")
    args.control_file = tmp_path / "recording-control.json"
    args.control_generation = generation

    with pytest.raises(ValueError, match="ASCII letters"):
        recorder._validate_args(args)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("input_poll_ms", "5", "input-poll-ms must be an integer"),
        (
            "coordinate_reference_width",
            False,
            "coordinate reference width/height must be integers",
        ),
        ("capture_width", 16.5, "viewport coordinates and dimensions must be integers"),
        (
            "system_prompt",
            None,
            "title, description, and system-prompt must be strings",
        ),
        ("overwrite", 1, "overwrite must be a boolean"),
    ),
)
def test_validate_args_rejects_lossy_type_coercion(tmp_path, field, value, message):
    args = _args(
        tmp_path / "session",
        left=0,
        top=0,
        capture_width=16,
        capture_height=8,
    )
    setattr(args, field, value)

    with pytest.raises(ValueError, match=message):
        recorder._validate_args(args)


def test_record_session_refuses_unconfirmed_dpi_coordinate_mode(tmp_path, monkeypatch):
    # DPI awareness 失败时继续录制会让选框、截图和鼠标坐标使用不同单位，必须在创建 session 前停止。
    monkeypatch.setattr(recorder, "configure_windows_dpi_awareness", lambda: False)

    with pytest.raises(RuntimeError, match="DPI"):
        run_test_recording_session(
            _args(tmp_path / "session"),
            frame_source=FakeFrameSource(width=16, height=8),
            input_poller=SequenceInputPoller(
                [GuiInputSnapshot(timestamp_s=0.0, cursor_x=0, cursor_y=0)]
            ),
        )

    assert not (tmp_path / "session").exists()


@pytest.mark.parametrize("queue_size", (True, 1.5, "4"))
def test_async_recording_writer_rejects_non_integer_queue_capacity(
    tmp_path, queue_size
):
    with RecordingSessionWriter(
        tmp_path / "session",
        system_prompt="测试系统提示词",
        overwrite=True,
    ) as writer:
        with pytest.raises(ValueError, match="must be an integer"):
            recorder.AsyncRecordingStepWriter(writer, max_queue_size=queue_size)


def test_async_recording_writer_fails_when_queue_stays_full_after_recovery_window(
    tmp_path,
):
    # 不启动真实消费者，构造“线程存活且队列持续满载”的状态，验证生产对齐保护分支。
    with RecordingSessionWriter(
        tmp_path / "session",
        system_prompt="测试系统提示词",
        overwrite=True,
    ) as writer:
        async_writer = recorder.AsyncRecordingStepWriter(
            writer,
            max_queue_size=1,
        )
        async_writer.started = True
        async_writer.thread.is_alive = lambda: True
        async_writer.queue.put_nowait(object())

        with pytest.raises(RuntimeError, match="input/frame misalignment"):
            async_writer.write_step(
                frame=np.zeros((8, 16, 3), dtype=np.uint8),
                input_snapshot=GuiInputSnapshot(
                    timestamp_s=0.0, cursor_x=0, cursor_y=0
                ),
                timestamp_ms=0,
                input_observation={"strategy": "input_event", "changed": True},
            )

        # 测试直接操纵内部状态，手工恢复后再离开 writer context。
        async_writer.started = False
        async_writer.closed = True


def test_async_recording_writer_recovers_from_transient_full_queue(
    tmp_path,
    monkeypatch,
):
    # 第一帧写入被短暂挂起，用容量为 1 的队列稳定制造瞬时满载。
    first_write_started = threading.Event()
    release_first_write = threading.Event()

    with RecordingSessionWriter(
        tmp_path / "session",
        system_prompt="测试系统提示词",
        overwrite=True,
    ) as writer:
        original_write_step = writer.write_step

        def delayed_first_write(*args, **kwargs):
            if not first_write_started.is_set():
                first_write_started.set()
                if not release_first_write.wait(timeout=1.0):
                    raise RuntimeError("test writer release timed out")
            return original_write_step(*args, **kwargs)

        monkeypatch.setattr(writer, "write_step", delayed_first_write)

        async_writer = recorder.AsyncRecordingStepWriter(
            writer,
            max_queue_size=1,
        )
        async_writer.start()

        frame = np.zeros((8, 16, 3), dtype=np.uint8)

        # 第一帧由消费者取走后停在测试屏障中。
        async_writer.write_step(
            frame=frame,
            input_snapshot=GuiInputSnapshot(
                timestamp_s=0.0,
                cursor_x=0,
                cursor_y=0,
            ),
            timestamp_ms=0,
            input_observation={"strategy": "input_event", "changed": True},
        )
        assert first_write_started.wait(timeout=1.0)

        # 第二帧占满唯一队列槽。
        async_writer.write_step(
            frame=frame,
            input_snapshot=GuiInputSnapshot(
                timestamp_s=0.001,
                cursor_x=1,
                cursor_y=1,
            ),
            timestamp_ms=1,
            input_observation={"strategy": "input_event", "changed": True},
        )

        # 20ms 后恢复消费者；第三帧应在生产恢复窗口内成功入队，而不是立即终止录制。
        release_timer = threading.Timer(0.02, release_first_write.set)
        release_timer.start()
        try:
            async_writer.write_step(
                frame=frame,
                input_snapshot=GuiInputSnapshot(
                    timestamp_s=0.002,
                    cursor_x=2,
                    cursor_y=2,
                ),
                timestamp_ms=2,
                input_observation={"strategy": "input_event", "changed": True},
            )
        finally:
            release_timer.join(timeout=1.0)

        async_writer.close()

    assert len(tuple(iter_recording_steps(tmp_path / "session"))) == 3


def test_async_recording_writer_cannot_restart_after_close(tmp_path):
    with RecordingSessionWriter(
        tmp_path / "session",
        system_prompt="测试系统提示词",
        overwrite=True,
    ) as writer:
        async_writer = recorder.AsyncRecordingStepWriter(writer)
        async_writer.close()

        with pytest.raises(RuntimeError, match="is closed"):
            async_writer.start()


def run_test_recording_session(
    args,
    *,
    frame_source,
    input_poller,
):
    # 有限测试事件耗尽后模拟 GUI 发送 finish，生产循环本身不包含测试终止分支。
    consume_control_command = recorder._consume_control_file_command

    def consume_control_or_finish(
        control_file,
        *,
        allowed,
        control_generation=None,
    ):
        command = consume_control_command(
            control_file,
            allowed=allowed,
            control_generation=control_generation,
        )
        if command is not None:
            return command
        if input_poller.exhausted and "finish" in allowed:
            return "finish"
        return None

    # 只替换生产依赖的构造结果；run_recording_session 仍执行唯一生产代码路径。
    with (
        patch.object(
            recorder,
            "PillowScreenSource",
            return_value=frame_source,
        ),
        patch.object(
            recorder,
            "_default_input_poller",
            return_value=input_poller,
        ),
        patch.object(
            recorder,
            "_consume_control_file_command",
            side_effect=consume_control_or_finish,
        ),
    ):
        return recorder.run_recording_session(args)


def _args(
    output_dir,
    *,
    input_poll_ms=5,
    left=None,
    top=None,
    capture_width=None,
    capture_height=None,
    system_prompt="测试系统提示词",
    overwrite=False,
):
    return SimpleNamespace(
        output_dir=output_dir,
        input_poll_ms=input_poll_ms,
        control_file=None,
        left=left,
        top=top,
        capture_width=capture_width,
        capture_height=capture_height,
        coordinate_reference_width=1500,
        coordinate_reference_height=1500,
        title="",
        description="",
        system_prompt=system_prompt,
        overwrite=overwrite,
        json_output=False,
    )


class FakeFrameSource:
    def __init__(self, *, width: int, height: int):
        self.width = width
        self.height = height
        self.step_index = 0

    def frame(self):
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:, :, 0] = self.step_index
        self.step_index += 1
        return frame


class SequenceInputPoller:
    def __init__(self, snapshots):
        self.snapshots = list(snapshots)
        self.index = 0
        self.current_snapshot = None
        self.closed = False

    @property
    def exhausted(self):
        return self.index >= len(self.snapshots)

    def wait_for_event(self, _timeout_s):
        return not self.exhausted

    def snapshot(self, *, timestamp_s=None):
        if self.index >= len(self.snapshots):
            raise StopIteration
        snapshot = self.snapshots[self.index]
        self.index += 1
        self.current_snapshot = snapshot
        if timestamp_s is None:
            return snapshot
        return GuiInputSnapshot(
            timestamp_s=timestamp_s,
            cursor_x=snapshot.cursor_x,
            cursor_y=snapshot.cursor_y,
            keys_down=snapshot.keys_down,
            mouse_buttons_down=snapshot.mouse_buttons_down,
            wheel_delta_x=snapshot.wheel_delta_x,
            wheel_delta_y=snapshot.wheel_delta_y,
            capture_reason=snapshot.capture_reason,
        )

    def discard_pending_events(self):
        if not self.exhausted:
            return self.snapshot()
        if self.current_snapshot is None:
            raise StopIteration
        return self.current_snapshot

    def close(self):
        self.closed = True
