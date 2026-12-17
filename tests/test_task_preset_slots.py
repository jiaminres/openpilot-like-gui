"""Task shortcuts are not the editable assistant-intention list."""
from argparse import Namespace
from unittest.mock import Mock, patch

import pytest

from guipilot.capture import RecordingSessionWriter, load_recording_session, validate_session_payload
from guipilot.capture.session_recording import normalize_task_presets
from guipilot.recorder.live_annotation_state import LiveRecordingSessionReader, parse_live_intent_presets
from guipilot.recorder.record_session import RecorderControlCommand, apply_live_task_control_command
from guipilot.recorder.review_metadata import (
    remove_intent_text_preset,
    upsert_intent_text_preset,
    write_recording_session_metadata,
)


def test_new_sessions_keep_four_independent_slots_even_after_history_updates(tmp_path):
    with RecordingSessionWriter(tmp_path, system_prompt="test") as writer:
        reader = LiveRecordingSessionReader(tmp_path)
        assert reader.refresh().intent_text_presets == ("", "", "", "")
        writer.set_intent_text_presets(["标注页文字"])
        assert reader.refresh().intent_text_presets == ("", "", "", "")
        assert writer.set_task_presets(["", " 收集物品 ", "", "进图"]) == ("", "收集物品", "", "进图")
        assert reader.refresh().intent_text_presets == ("", "收集物品", "", "进图")
        assert writer.set_task_presets(["", "", "", "进图"]) == ("", "", "", "进图")
    upsert_intent_text_preset(tmp_path, "逐帧意图")
    remove_intent_text_preset(tmp_path, "标注页文字")
    data = load_recording_session(tmp_path)
    assert data["annotation"]["intent_text_presets"] == ["逐帧意图"]
    assert parse_live_intent_presets(data) == ("", "", "", "进图")


def test_old_session_fallback_is_read_only_and_control_preserves_all_history(tmp_path):
    history = [f"历史文字 {i}" for i in range(100)]
    with RecordingSessionWriter(tmp_path, system_prompt="test") as writer:
        writer.set_intent_text_presets(history)
    old = load_recording_session(tmp_path)
    del old["annotation"]["task_presets"]
    write_recording_session_metadata(tmp_path, old)
    before = (tmp_path / "session.json").read_bytes()
    reader = LiveRecordingSessionReader(tmp_path)
    assert reader.refresh().intent_text_presets == tuple(history[:4])
    assert (tmp_path / "session.json").read_bytes() == before
    with RecordingSessionWriter(tmp_path, system_prompt="test") as writer:
        command = RecorderControlCommand("set_intent_presets", {"values": ["", "补给", "", "清理背包"]})
        queue = Mock()
        assert apply_live_task_control_command(
            command, writer=writer, async_writer=queue, args=Namespace()
        ) is False
        queue.flush.assert_called_once()
        assert reader.refresh().intent_text_presets == ("", "补给", "", "清理背包")
        assert writer.session_payload["annotation"]["intent_text_presets"] == history
        writer.set_task_presets([])
    data = load_recording_session(tmp_path)
    assert data["annotation"]["intent_text_presets"] == history
    assert parse_live_intent_presets(data) == ("", "", "", "")
    assert not data["task_segments"]


def test_normalization_preserves_holes_and_first_occurrence():
    assert normalize_task_presets([" 城镇 ", "城镇", " 摆摊 ", ""]) == ("城镇", "", "摆摊", "")
    assert normalize_task_presets(["", "  "]) == ("", "", "", "")
    assert parse_live_intent_presets({"annotation": {
        "intent_text_presets": ["A", "A ", "B", "C", "D", "E"]}}) == ("A", "B", "C", "D")


@pytest.mark.parametrize("invalid", [None, 1, "single", b"text", {"x": 1}, ["ok", None], ["x"]*5])
def test_bad_slots_rejected_before_writing(tmp_path, invalid):
    with RecordingSessionWriter(tmp_path, system_prompt="test") as writer:
        original = writer.session_payload
        with pytest.raises(ValueError, match="task_presets"):
            writer.set_task_presets(invalid)
        broken = writer.session_payload
        broken["annotation"]["task_presets"] = invalid
        with pytest.raises(ValueError, match="task_presets"):
            validate_session_payload(broken)
        assert writer.session_payload == original


def test_write_failure_does_not_modify_slots_or_history(tmp_path):
    with RecordingSessionWriter(tmp_path, system_prompt="test") as writer:
        writer.set_intent_text_presets(["意图一", "意图二"])
        writer.set_task_presets(["", "", "任务三"])
        original = writer.session_payload
        with patch.object(writer, "write_session", side_effect=OSError("disk full")):
            with pytest.raises(OSError):
                writer.set_task_presets(["其他任务"])
        assert writer.session_payload == load_recording_session(tmp_path) == original
