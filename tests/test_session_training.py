import json
from dataclasses import fields

import numpy as np

import guipilot.data.session_training as session_training_mod
from guipilot.capture import (
  RECORDING_CAPTURE_MODE_INPUT_EVENTS,
  GuiInputSnapshot,
  RecordingSessionWriter,
  load_recording_session,
)
from guipilot.actions.parser import parse_gui_action_tokens
from guipilot.data import (
  QWEN_IM_END_TOKEN_ID,
  QWEN_IM_START_TOKEN_ID,
  QWEN_VISION_END_TOKEN_ID,
  QWEN_VISION_START_TOKEN_ID,
  SessionTrainingBatchCycler,
  SessionTrainingBuildConfig,
  build_continuous_prefix_replay_batch,
  build_continuous_suffix_batch,
  build_session_training_batch,
  build_session_training_cycler,
  build_session_training_samples,
  inspect_session_training_sample_markers,
  inspect_session_training_sequence,
)
from guipilot.capture import QWEN_NATIVE_IMAGE_TOKEN_ID
from guipilot.data.recording_session import normalized_axis_to_1024_bin, relative_delta_to_1024_bin
from guipilot.inference.prompt import GUI_FRAME_MEMORY_PAD, GUI_TASK_BEGIN, GUI_TASK_END
from guipilot.models.gui_tokens import (
  GUI_ACTION_STEP_BEGIN,
  GUI_ACTION_STEP_END,
  INTENTION_BEGIN_TOKEN_ID,
  INTENTION_END_TOKEN_ID,
  QWEN_TOOL_RESPONSE_BEGIN_TEXT,
  QWEN_TOOL_RESPONSE_END_TEXT,
)
from guipilot.data.session_training import (
  HistoryContextEntry,
  HistoryContextEntryKind,
  HistoryTurnAccumulator,
  accumulated_history_action_token_ids,
  history_context_entries,
  history_visual_entries_from_offset,
  load_turns,
  select_retained_history_entries,
  streaming_shared_continuous_prefix_metadata,
  supervision_keyframe_for_transition,
)

TEST_SYSTEM_PROMPT = "你是测试桌面操作助手。"


class DeterministicTextTokenizer:
  """测试专用 tokenizer，生产包不再提供隐式 fallback。"""

  def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
    # 测试 tokenizer 不自动注入特殊 token。
    del add_special_tokens

    # 空文本保持空 token 序列。
    if not text:
      return []

    # 每个字符映射到稳定 id，保证测试不依赖 Qwen 词表文件。
    return [1000 + (ord(char) % 60_000) for char in text]


def _sample_history_entries(sample):
  return history_context_entries(sample.history_state)


def _sample_history_frame_indices(sample):
  return tuple(
    int(entry.frame_index)
    for entry in history_visual_entries_from_offset(sample.history_state, 0)
  )


def test_session_training_reader_concatenates_sessions_and_masks_excluded_loss(tmp_path):
  session_a = _write_session(tmp_path / "a", steps=3, system_prompt="会话 A 系统提示词")
  session_b = _write_session(tmp_path / "b", steps=2, system_prompt="会话 B 系统提示词")
  payload = load_recording_session(session_a)
  payload["training_segments"] = [
    {
      "training_segment_id": "trainseg_000001",
      "start_step": 0,
      "end_step": 1,
      "mode": "exclude",
      "reason": "bad_action",
      "notes": "",
    }
  ]
  (session_a / "session.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  summary = inspect_session_training_sequence([session_a, session_b])

  assert summary.turn_count == 3
  assert summary.included_turn_count == 2
  assert summary.excluded_turn_count == 1
  assert summary.keyframe_included_turn_count <= summary.keyframe_turn_count
  assert len(summary.session_boundaries) == 2
  assert summary.session_boundaries[0].transition_count == 2
  assert summary.session_boundaries[1].transition_count == 1

  turns, _boundaries = load_turns((session_a, session_b))
  assert [turn.system_prompt for turn in turns] == [
    "会话 A 系统提示词",
    "会话 A 系统提示词",
    "会话 B 系统提示词",
  ]

  cycler = build_session_training_cycler(
    [session_a, session_b],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=512),
  )
  assert cycler.supervised_token_count_for_next_batches(2) == len(cycler.samples[1].target_ids)
  excluded_batch = cycler.batch_for_step()
  included_batch = cycler.batch_for_step()

  assert int((excluded_batch.labels != -100).sum().item()) == 0
  assert int((included_batch.labels != -100).sum().item()) == included_batch.target_lengths[0]
  assert included_batch.history_clips is not None
  assert included_batch.history_clips.shape[0:3] == (1, 1, 12)
  assert included_batch.history_clips.shape[-2:] == (384, 672)
  assert included_batch.frame_indices is not None
  assert included_batch.pixel_values is not None
  assert included_batch.image_grid_thw is not None
  assert included_batch.mm_token_type_ids is not None
  assert int((included_batch.mm_token_type_ids == 1).sum().item()) > 0


def test_session_training_samples_require_explicit_tokenizer(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=3)

  try:
    build_session_training_samples(
      [session_dir],
      config=SessionTrainingBuildConfig(max_context_tokens=1024),
    )
  except TypeError as exc:
    assert "tokenizer" in str(exc)
  else:
    raise AssertionError("tokenizer must be required")


def test_session_training_rejects_session_without_system_prompt(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=3)
  payload = load_recording_session(session_dir)
  payload["session"].pop("system_prompt")
  (session_dir / "session.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
  )

  try:
    load_turns((session_dir,))
  except ValueError as exc:
    assert "session.system_prompt" in str(exc)
  else:
    raise AssertionError("training must reject a session without system_prompt")


def test_session_training_samples_keep_action_text_in_history_after_excluded_turn(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=4)
  payload = load_recording_session(session_dir)
  payload["training_segments"] = [{"start_step": 0, "end_step": 1, "mode": "exclude"}]
  (session_dir / "session.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=1024),
  )

  assert samples[0].turn.loss_enabled is False
  assert samples[1].turn.loss_enabled is True
  assert samples[1].history_frame_count > 0
  for token_id in samples[0].target_ids:
    assert token_id in samples[1].context_ids


def test_session_training_keyframe_policy_keeps_buffer_frames_in_history(tmp_path):
  session_dir = _write_hold_session(tmp_path / "session")

  all_samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=4096),
  )
  keyframe_samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=4096, supervision_policy="keyframes"),
  )

  assert [sample.turn.source_step for sample in keyframe_samples] == [0, 3]
  assert keyframe_samples[0].turn.supervision_reason == "key_press+task_boundary"
  assert keyframe_samples[1].turn.supervision_reason == "key_release"
  assert _sample_history_frame_indices(keyframe_samples[1]) == (0, 1, 2)
  assert keyframe_samples[1].context_ids.count(GUI_FRAME_MEMORY_PAD) == 3
  assert _subsequence(keyframe_samples[1].context_ids, all_samples[1].target_ids)
  assert _subsequence(keyframe_samples[1].context_ids, all_samples[2].target_ids)

  batch = _build_production_session_batch(keyframe_samples, max_context_tokens=4096)
  assert int((batch.labels != -100).sum().item()) == sum(len(sample.target_ids) for sample in keyframe_samples)


def test_supervision_keyframe_marks_wheel_transition():
  keyframe, reason = supervision_keyframe_for_transition(
    current_input_state={
      "keys_down": [],
      "mouse_buttons_down": [],
      "wheel_delta": {"dx": 0, "dy": 0},
    },
    target_input_state={
      "keys_down": [],
      "mouse_buttons_down": [],
      "wheel_delta": {"dx": 0, "dy": -1},
    },
    semantic_keyframe_reason="",
  )

  assert keyframe is True
  assert reason == "wheel"


def test_supervision_keyframe_marks_only_moving_mouse_hold_as_drag():
  # 同一按钮持续按住且坐标变化时，拖拽中间轨迹必须参与 keyframes loss。
  keyframe, reason = supervision_keyframe_for_transition(
    current_input_state={
      "keys_down": [],
      "mouse_buttons_down": ["left"],
      "cursor": {"x": 100, "y": 200},
    },
    target_input_state={
      "keys_down": [],
      "mouse_buttons_down": ["left"],
      "cursor": {"x": 112, "y": 196},
    },
    semantic_keyframe_reason="",
  )

  assert keyframe is True
  assert reason == "mouse_drag"

  # 静止按住不属于轨迹关键帧，仍可由 history_turn_sample_ratio 周期压缩。
  stationary_keyframe, stationary_reason = supervision_keyframe_for_transition(
    current_input_state={
      "keys_down": [],
      "mouse_buttons_down": ["left"],
      "cursor": {"x": 100, "y": 200},
    },
    target_input_state={
      "keys_down": [],
      "mouse_buttons_down": ["left"],
      "cursor": {"x": 100, "y": 200},
    },
    semantic_keyframe_reason="",
  )

  assert stationary_keyframe is False
  assert stationary_reason == "buffer"


def test_session_training_keyframe_policy_ignores_legacy_intent_segments(tmp_path):
  session_dir = _write_hold_session(tmp_path / "session")
  payload = load_recording_session(session_dir)
  payload["intent_segments"] = [{"start_step": 0, "end_step": 5, "text": "hold right"}]
  (session_dir / "session.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  keyframe_samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=4096, supervision_policy="keyframes"),
  )

  assert [sample.turn.source_step for sample in keyframe_samples] == [0, 3]
  assert keyframe_samples[0].turn.supervision_reason == "key_press+task_boundary"
  assert keyframe_samples[1].turn.supervision_reason == "key_release"


def test_session_training_cycler_reports_last_batch_metrics(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=3)
  cycler = build_session_training_cycler(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=1024),
  )

  cycler.batch_for_step()
  first = cycler.metrics_for_last_batch()
  second_batch = cycler.batch_for_step()
  second = cycler.metrics_for_last_batch()

  assert first["sample_index"] == 0
  assert first["sequence_index"] == 0
  assert first["source_step"] == 0
  assert first["sequence_position_ms"] == 0
  assert first["loss_enabled"] is True
  assert second["sample_index"] == 1
  assert second["source_step"] == 1
  assert second["sequence_position_ms"] == 130
  assert second["continuous_prefix_tokens"] + second["current_context_suffix_tokens"] == second_batch.context_lengths[0]
  assert second["continuous_suffix_tokens"] == second["current_context_suffix_tokens"] + second_batch.target_lengths[0]
  assert second_batch.continuous_prefix_lengths == (second["continuous_prefix_tokens"],)
  assert second_batch.current_context_suffix_lengths == (second["current_context_suffix_tokens"],)
  assert second_batch.continuous_suffix_lengths == (second["continuous_suffix_tokens"],)


def test_session_training_cycler_micro_batch_does_not_wrap_inside_epoch(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=4)
  cycler = build_session_training_cycler(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=2048),
    micro_batch_size=2,
  )

  first = cycler.batch_for_step()
  first_metrics = cycler.metrics_for_last_batch()
  second = cycler.batch_for_step()
  second_metrics = cycler.metrics_for_last_batch()

  assert first.input_ids.shape[0] == 2
  assert first_metrics["sample_indices"] == (0, 1)
  assert second.input_ids.shape[0] == 1
  assert second_metrics["sample_index"] == 2
  assert "sample_indices" not in second_metrics


def test_session_training_sequence_uses_qwen_tool_response_and_native_current_image_block(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=3)

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=1024),
  )
  sample = samples[0]
  marker_names = [marker.name for marker in inspect_session_training_sample_markers(sample)]
  context_im_starts = [
    marker.position
    for marker in inspect_session_training_sample_markers(sample)
    if marker.section == "context" and marker.token_id == QWEN_IM_START_TOKEN_ID
  ]
  context_im_ends = [
    marker.position
    for marker in inspect_session_training_sample_markers(sample)
    if marker.section == "context" and marker.token_id == QWEN_IM_END_TOKEN_ID
  ]

  assert sample.context_ids[-1] != QWEN_IM_END_TOKEN_ID
  assert context_im_starts[-1] > context_im_ends[-1]
  assert sample.target_ids[-2] == QWEN_IM_END_TOKEN_ID
  assert sample.context_ids.count(QWEN_VISION_START_TOKEN_ID) == 1
  assert sample.context_ids.count(QWEN_VISION_END_TOKEN_ID) == 1
  assert sample.context_ids.count(QWEN_NATIVE_IMAGE_TOKEN_ID) == sample.turn.current_image_token_count
  assert _subsequence(
    sample.context_ids,
    (
      QWEN_VISION_START_TOKEN_ID,
      *((QWEN_NATIVE_IMAGE_TOKEN_ID,) * sample.turn.current_image_token_count),
      QWEN_VISION_END_TOKEN_ID,
    ),
  )
  assert _subsequence(sample.context_ids, _fake_raw_token_ids(QWEN_TOOL_RESPONSE_BEGIN_TEXT))
  assert _subsequence(sample.context_ids, _fake_raw_token_ids(QWEN_TOOL_RESPONSE_END_TEXT))
  assert not _subsequence(
    sample.context_ids,
    (QWEN_IM_START_TOKEN_ID,) + _fake_raw_token_ids("observation\n"),
  )
  assert "<|gui_action_step_begin|>" in marker_names
  assert "<|gui_action_step_end|>" in marker_names


def test_session_training_wraps_intent_text_before_action_tokens(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=3)
  payload = load_recording_session(session_dir)
  payload["frame_intent_overrides"] = {"0": {"mode": "text", "text": "move right"}}
  (session_dir / "session.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  sample = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=1024),
  )[0]
  target = sample.target_ids

  intention_begin = target.index(INTENTION_BEGIN_TOKEN_ID)
  intention_end = target.index(INTENTION_END_TOKEN_ID)
  action_begin = target.index(GUI_ACTION_STEP_BEGIN)
  action_end = target.index(GUI_ACTION_STEP_END)

  assert intention_begin == 0
  assert intention_begin < intention_end < action_begin < action_end
  assert target[action_begin - 1] != GUI_ACTION_STEP_BEGIN
  assert target[action_end + 1] == QWEN_IM_END_TOKEN_ID


def test_session_training_omits_intention_tags_when_intent_is_unset(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=3)

  sample = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=1024),
  )[0]

  assert INTENTION_BEGIN_TOKEN_ID not in sample.target_ids
  assert INTENTION_END_TOKEN_ID not in sample.target_ids
  assert sample.target_ids[0] == GUI_ACTION_STEP_BEGIN


def test_session_training_wraps_empty_intent_when_explicitly_cleared(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=3)
  payload = load_recording_session(session_dir)
  payload["frame_intent_overrides"] = {"0": {}}
  (session_dir / "session.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  sample = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=1024),
  )[0]
  target = sample.target_ids

  assert target[0] == INTENTION_BEGIN_TOKEN_ID
  assert target[1] == INTENTION_END_TOKEN_ID
  assert target.index(GUI_ACTION_STEP_BEGIN) > 1


def test_session_training_history_is_interleaved_before_current_observation(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=4)

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=2048),
  )
  sample = samples[1]
  context = sample.context_ids

  assert sample.history_frame_count > 0
  assert sample.continuous_prefix_token_count + sample.current_context_suffix_token_count == len(sample.context_ids)
  assert sample.continuous_suffix_token_count == sample.current_context_suffix_token_count + len(sample.target_ids)
  assert context.count(GUI_FRAME_MEMORY_PAD) == sample.history_frame_count
  assert context.index(GUI_FRAME_MEMORY_PAD) < context.index(QWEN_VISION_START_TOKEN_ID)
  for token_id in samples[0].target_ids:
    assert token_id in context


def test_session_training_stream_context_inserts_task_only_on_task_boundary(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=5)
  payload = load_recording_session(session_dir)
  payload["task_segments"] = [
    {
      "task_id": "task_000001",
      "start_step": 0,
      "end_step": 2,
      "user_instruction": "任务一",
      "status": "achieved",
      "color": "#2F80ED",
      "notes": "",
    },
    {
      "task_id": "task_000002",
      "start_step": 2,
      "end_step": 5,
      "user_instruction": "任务二",
      "status": "achieved",
      "color": "#27AE60",
      "notes": "",
    },
  ]
  (session_dir / "session.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=4096),
  )
  boundary_sample = samples[2]

  assert boundary_sample.turn.source_step == 2
  assert boundary_sample.context_ids.count(GUI_TASK_BEGIN) == 2
  assert _subsequence(boundary_sample.context_ids, _fake_raw_token_ids("任务一"))
  assert _subsequence(
    boundary_sample.context_ids,
    (GUI_TASK_BEGIN,) + _fake_raw_token_ids("任务二") + (GUI_TASK_END,),
  )
  assert _subsequence(boundary_sample.context_ids, samples[0].target_ids)
  assert _subsequence(boundary_sample.context_ids, samples[1].target_ids)


def test_session_training_history_ratio_does_not_apply_before_context_overflow(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=8)

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=4096, history_context_ratio=0.01),
  )
  late_sample = samples[-1]

  assert _subsequence(late_sample.context_ids, samples[0].target_ids)
  assert _subsequence(
    late_sample.context_ids,
    _fake_raw_token_ids(TEST_SYSTEM_PROMPT),
  )
  assert late_sample.context_ids.count(GUI_TASK_BEGIN) == 1
  assert late_sample.continuous_prefix_token_count + late_sample.current_context_suffix_token_count == len(
    late_sample.context_ids
  )


def test_session_training_non_compressed_segment_grows_from_previous_sample(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=5)

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=4096, history_context_ratio=0.01),
  )

  assert samples[0].base_context_ids == samples[1].base_context_ids == samples[2].base_context_ids
  first_entries = _sample_history_entries(samples[0])
  second_entries = _sample_history_entries(samples[1])
  third_entries = _sample_history_entries(samples[2])
  assert second_entries[:len(first_entries)] == first_entries
  assert third_entries[:len(second_entries)] == second_entries


def test_session_training_history_ratio_applies_after_context_overflow(tmp_path):
  session_dir = _write_buffer_session(tmp_path / "session", steps=12)

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=256, history_context_ratio=0.30),
  )
  late_sample = samples[-1]

  # source_step=0 是任务边界关键帧，本例预算足够所以优先保留；普通旧 turn 不再独立出现。
  assert _subsequence(late_sample.context_ids, samples[0].target_ids)
  assert not _subsequence(late_sample.context_ids, samples[1].target_ids)
  assert _sample_history_frame_indices(late_sample) == (0, 9)
  assert late_sample.continuous_prefix_token_count + late_sample.current_context_suffix_token_count == len(
    late_sample.context_ids
  )


def test_session_training_history_turn_sample_ratio_keeps_complete_aggregated_turns(tmp_path):
  session_dir = _write_buffer_session(tmp_path / "session", steps=9)

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(
      max_context_tokens=4096,
      history_context_ratio=1.0,
      history_turn_sample_ratio=0.25,
    ),
  )

  history_entries = tuple(
    entry
    for entry in _sample_history_entries(samples[-1])
    if entry.entry_kind is HistoryContextEntryKind.TURN
  )

  assert _sample_history_frame_indices(samples[-1]) == (0, 4)
  assert tuple(entry.frame_index for entry in history_entries) == (0, 4)
  assert all(entry.frame_pair is not None for entry in history_entries)


def test_session_training_history_turn_sample_ratio_keeps_marked_intention_history(tmp_path):
  session_dir = _write_buffer_session(tmp_path / "session", steps=8)
  payload = load_recording_session(session_dir)
  payload["frame_intent_overrides"] = {"3": {"mode": "text", "text": "marked intent"}}
  (session_dir / "session.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(
      max_context_tokens=4096,
      history_context_ratio=1.0,
      history_turn_sample_ratio=0.25,
    ),
  )

  assert _sample_history_frame_indices(samples[-1]) == (0, 3)
  marked_entry = next(entry for entry in _sample_history_entries(samples[-1]) if entry.frame_index == 3)
  assert marked_entry.force_keep
  assert _subsequence(marked_entry.ids, (INTENTION_BEGIN_TOKEN_ID,))


def test_session_training_empty_intention_does_not_force_keep_history(tmp_path):
  session_dir = _write_buffer_session(tmp_path / "session", steps=8)
  payload = load_recording_session(session_dir)
  payload["frame_intent_overrides"] = {"3": {"mode": "empty", "text": "ignored"}}
  (session_dir / "session.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(
      max_context_tokens=4096,
      history_context_ratio=1.0,
      history_turn_sample_ratio=0.2,
    ),
  )

  assert _sample_history_frame_indices(samples[-1]) == (0, 5)
  # 显式空 intention 不会打断累计窗口，因此 source_step=3 不会形成独立历史 turn。
  assert all(entry.frame_index != 3 for entry in _sample_history_entries(samples[-1]))


def test_session_training_keyframes_ignore_history_turn_sampling_ratio(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=8)

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(
      max_context_tokens=4096,
      history_context_ratio=1.0,
      history_turn_sample_ratio=0.0,
    ),
  )

  # 最后一个样本尚未把自身写入历史，因此应看到此前全部关键 transition 0..5。
  assert _sample_history_frame_indices(samples[-1]) == tuple(range(6))
  assert all(
    entry.force_keep
    for entry in _sample_history_entries(samples[-1])
    if entry.entry_kind is HistoryContextEntryKind.TURN
  )


def test_session_training_mouse_hold_keeps_periodic_buffer_turns(tmp_path):
  session_dir = _write_mouse_hold_session(tmp_path / "session", move_cursor=False)

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(
      max_context_tokens=4096,
      history_context_ratio=1.0,
      history_turn_sample_ratio=0.25,
    ),
  )

  # 0 是 mouse_press，4 是按住期间周期帧，7 是 mouse_release。
  assert _sample_history_frame_indices(samples[-1]) == (0, 4, 7)
  entries_by_frame = {
    int(entry.frame_index): entry
    for entry in _sample_history_entries(samples[-1])
    if entry.entry_kind is HistoryContextEntryKind.TURN and entry.frame_index is not None
  }
  assert entries_by_frame[0].force_keep
  assert not entries_by_frame[4].force_keep
  assert entries_by_frame[7].force_keep


def test_session_training_keyframe_policy_supervises_complete_mouse_drag_trajectory(tmp_path):
  session_dir = _write_mouse_hold_session(tmp_path / "session", move_cursor=True)

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(
      max_context_tokens=4096,
      history_context_ratio=1.0,
      history_turn_sample_ratio=0.25,
      supervision_policy="keyframes",
    ),
  )

  # press、六个按住移动 transition 和 release 都必须产生监督样本。
  assert [sample.turn.source_step for sample in samples] == list(range(8))
  assert samples[0].turn.supervision_reason == "mouse_press+task_boundary"
  assert all(sample.turn.supervision_reason == "mouse_drag" for sample in samples[1:7])
  assert samples[7].turn.supervision_reason == "mouse_release"


def test_session_training_aggregates_dt_and_relative_mouse_displacement(tmp_path):
  session_dir = _write_buffer_session(tmp_path / "session", steps=26, action_space="relative_mouse")
  turns, _boundaries = load_turns((session_dir,))

  accumulator = HistoryTurnAccumulator.from_turn(turns[1])
  for turn in turns[2:24]:
    accumulator.append(turn)

  action_ids = accumulated_history_action_token_ids(accumulator)
  parsed = parse_gui_action_tokens(action_ids)

  # 23 个 130ms transition 共 2990ms，可由新增 3000ms bucket 用一个 action step 表达。
  assert [step.dt_ms for step in parsed.steps] == [3000]
  assert parsed.steps[0].mode == "relative_mouse"

  initial_cursor = turns[1].current_input_state["cursor"]
  final_cursor = turns[23].target_input_state["cursor"]
  expected_dx = relative_delta_to_1024_bin(
    normalized_axis_to_1024_bin(
      int(final_cursor["x"]), int(final_cursor["reference_width"])
    )
    - normalized_axis_to_1024_bin(
      int(initial_cursor["x"]), int(initial_cursor["reference_width"])
    )
  )
  expected_dy = relative_delta_to_1024_bin(
    normalized_axis_to_1024_bin(
      int(final_cursor["y"]), int(final_cursor["reference_height"])
    )
    - normalized_axis_to_1024_bin(
      int(initial_cursor["y"]), int(initial_cursor["reference_height"])
    )
  )
  assert parsed.steps[0].dx_bin == expected_dx
  assert parsed.steps[0].dy_bin == expected_dy


def test_session_training_preserves_long_event_driven_key_hold_duration(tmp_path):
  session_dir = tmp_path / "session"
  frame = np.zeros((8, 16, 3), dtype=np.uint8)

  with RecordingSessionWriter(
    session_dir,
    system_prompt=TEST_SYSTEM_PROMPT,
    capture_mode=RECORDING_CAPTURE_MODE_INPUT_EVENTS,
    interval_ms=None,
    capture_width=16,
    capture_height=8,
    overwrite=True,
  ) as writer:
    writer.start_task("long hold")
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(
        timestamp_s=0.0,
        cursor_x=0,
        cursor_y=0,
      ),
      timestamp_ms=0,
    )
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(
        timestamp_s=0.01,
        cursor_x=0,
        cursor_y=0,
        keys_down=("KEY_H",),
      ),
      timestamp_ms=10,
    )
    writer.write_step(
      frame,
      input_snapshot=GuiInputSnapshot(
        timestamp_s=8.01,
        cursor_x=0,
        cursor_y=0,
      ),
      timestamp_ms=8_010,
    )
    writer.finish_task(status="achieved")

  turns, _boundaries = load_turns((session_dir,))

  assert [turn.dt_ms for turn in turns] == [10, 8_000]
  assert [turn.supervision_reason for turn in turns] == [
    "key_press+task_boundary",
    "key_release",
  ]

  release_steps = parse_gui_action_tokens(turns[1].action_token_ids).steps
  assert [step.dt_ms for step in release_steps] == [3_000, 3_000, 2_000]
  assert [step.key_down_ids for step in release_steps] == [(7,), (7,), ()]


def test_session_training_truncation_keeps_far_key_history_before_recent_non_key():
  entries = tuple(
    HistoryContextEntry(
      ids=(10_000 + index,),
      frame_pair=(f"previous_{index}.png", f"current_{index}.png"),
      frame_index=index,
      force_keep=index == 1,
    )
    for index in range(6)
  )

  retained_entries = select_retained_history_entries(
    base_context_ids=(1,),
    history_entries=entries,
    current_suffix_ids=(2,),
    max_context_tokens=4,
    history_context_ratio=1.0,
  )
  context_ids = (1,) + tuple(token_id for entry in retained_entries for token_id in entry.ids) + (2,)

  assert tuple(entry.frame_index for entry in retained_entries) == (1, 5)
  assert context_ids == (1, 10_001, 10_005, 2)


def test_session_training_key_history_obeys_strict_history_ratio():
  entries = (
    HistoryContextEntry(ids=(10, 11), force_keep=True),
    HistoryContextEntry(ids=(12, 13), force_keep=True),
    HistoryContextEntry(ids=(14,), force_keep=False),
  )

  retained_entries = select_retained_history_entries(
    base_context_ids=(1,),
    history_entries=entries,
    current_suffix_ids=(2,),
    max_context_tokens=12,
    history_context_ratio=0.25,
  )

  # 3-token 严格预算优先保留最近关键条目，再用剩余 1 token 保留最近非关键条目。
  assert retained_entries == entries[1:]


def test_session_training_oversized_key_history_is_dropped_during_compact():
  entries = (HistoryContextEntry(ids=(10, 11, 12), force_keep=True),)

  retained_entries = select_retained_history_entries(
    base_context_ids=(1, 2),
    history_entries=entries,
    current_suffix_ids=(3, 4),
    max_context_tokens=6,
    history_context_ratio=1.0,
  )

  # 固定上下文只剩 2-token 历史空间，单条 3-token 关键历史不能突破预算。
  assert retained_entries == ()


def test_session_training_sample_does_not_store_expanded_context_ids(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=4)

  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=2048),
  )

  assert "context_ids" not in {field.name for field in fields(samples[1])}
  assert samples[1].history_state is not None
  assert _subsequence(samples[1].context_ids, samples[0].target_ids)


def test_session_training_continuous_suffix_batch_keeps_current_image_and_drops_history(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=4)
  cycler = build_session_training_cycler(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=2048),
  )
  cycler.batch_for_step()
  full_batch = cycler.batch_for_step()
  prefix_len = full_batch.continuous_prefix_lengths[0]
  suffix_len = full_batch.continuous_suffix_lengths[0]

  suffix_batch = build_continuous_suffix_batch(full_batch)

  assert torch_equal(suffix_batch.input_ids, full_batch.input_ids[:, prefix_len : prefix_len + suffix_len])
  assert torch_equal(suffix_batch.labels, full_batch.labels[:, prefix_len : prefix_len + suffix_len])
  assert suffix_batch.context_lengths == full_batch.current_context_suffix_lengths
  assert suffix_batch.target_lengths == full_batch.target_lengths
  assert suffix_batch.history_clips is None
  assert suffix_batch.frame_indices is None
  assert suffix_batch.pixel_values is full_batch.pixel_values
  assert suffix_batch.image_grid_thw is full_batch.image_grid_thw
  assert suffix_batch.mm_token_type_ids is not None
  assert int((suffix_batch.mm_token_type_ids == 1).sum().item()) == int((full_batch.mm_token_type_ids == 1).sum().item())


def test_session_training_continuous_prefix_replay_batch_keeps_history_and_drops_current_image(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=4)
  cycler = build_session_training_cycler(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=2048),
  )
  cycler.batch_for_step()
  full_batch = cycler.batch_for_step()
  prefix_len = full_batch.continuous_prefix_lengths[0]

  prefix_batch = build_continuous_prefix_replay_batch(full_batch)

  assert torch_equal(prefix_batch.input_ids, full_batch.input_ids[:, :prefix_len])
  assert int((prefix_batch.labels != -100).sum().item()) == 0
  assert prefix_batch.context_lengths == (prefix_len,)
  assert prefix_batch.target_lengths == (0,)
  assert prefix_batch.history_clips.untyped_storage().data_ptr() == full_batch.history_clips.untyped_storage().data_ptr()
  assert prefix_batch.frame_indices.untyped_storage().data_ptr() == full_batch.frame_indices.untyped_storage().data_ptr()
  assert prefix_batch.pixel_values is None
  assert prefix_batch.image_grid_thw is None
  assert prefix_batch.mm_token_type_ids is not None
  assert int((prefix_batch.mm_token_type_ids == 1).sum().item()) == 0


def test_session_training_batch_supports_multi_sample_shared_prefix(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=4)
  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=2048),
  )

  batch = _build_production_session_batch(
    samples[:2],
    max_context_tokens=2048,
  )
  suffix_batch = build_continuous_suffix_batch(batch)
  prefix_batch = build_continuous_prefix_replay_batch(batch)

  assert batch.input_ids.shape[0] == 2
  assert batch.continuous_prefix_lengths == (samples[0].continuous_prefix_token_count, samples[0].continuous_prefix_token_count)
  assert batch.current_context_suffix_lengths == (
    len(samples[0].context_ids) - samples[0].continuous_prefix_token_count,
    len(samples[1].context_ids) - samples[0].continuous_prefix_token_count,
  )
  assert batch.target_lengths == (len(samples[0].target_ids), len(samples[1].target_ids))
  assert batch.continuous_prefix_history_lengths == (0, 0)
  assert batch.continuous_suffix_history_lengths == (0, 1)
  assert batch.continuous_safe_commit_lengths == (
    samples[0].continuous_prefix_token_count,
    samples[1].continuous_prefix_token_count,
  )
  assert batch.continuous_safe_commit_history_lengths == (0, 1)
  assert prefix_batch.history_clips is None
  assert suffix_batch.history_clips is not None
  assert suffix_batch.history_clips.shape[0:3] == (2, 1, 12)
  assert suffix_batch.frame_indices is not None
  assert suffix_batch.frame_indices.tolist()[1] == [_sample_history_frame_indices(samples[1])[0]]
  assert batch.pixel_values is not None
  assert batch.image_grid_thw is not None
  assert batch.image_grid_thw.shape[0] == 2
  assert batch.mm_token_type_ids is not None
  assert [int((row == 1).sum().item()) for row in batch.mm_token_type_ids] == [
    samples[0].turn.current_image_token_count,
    samples[1].turn.current_image_token_count,
  ]


def test_session_training_cycler_splits_batch_at_compact_boundary_and_drops_stale_loaded_history(tmp_path):
  session_dir = _write_buffer_session(tmp_path / "session", steps=12)
  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=256, history_context_ratio=0.30),
  )
  boundary_index = next(
    index
    for index in range(1, len(samples))
    if samples[index].continuous_segment_id != samples[index - 1].continuous_segment_id
  )
  cycler = SessionTrainingBatchCycler.from_samples(
    samples,
    max_context_tokens=256,
    micro_batch_size=2,
  )
  cycler._cursor = boundary_index - 1

  before_compact = cycler.batch_for_step()

  assert before_compact.input_ids.shape[0] == 1
  assert cycler.metrics_for_last_batch()["sample_index"] == boundary_index - 1
  assert cycler._cursor == boundary_index

  after_compact = cycler.batch_for_step(loaded_history_start=99)
  after_metrics = cycler.metrics_for_last_batch()
  after_indices = after_metrics.get("sample_indices", (after_metrics["sample_index"],))

  assert all(index >= boundary_index for index in after_indices)
  assert after_compact.loaded_history_start_lengths == tuple(0 for _row in range(after_compact.input_ids.shape[0]))


def test_session_training_batch_can_load_only_tail_history_slots(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=6)
  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=4096),
  )
  selected = samples[2:4]
  loaded_start = selected[0].history_frame_count

  full = _build_production_session_batch(selected, max_context_tokens=4096)
  tail = _build_production_session_batch(
    selected,
    max_context_tokens=4096,
    loaded_history_start=loaded_start,
  )

  assert torch_equal(tail.input_ids, full.input_ids)
  assert tail.continuous_prefix_history_lengths == full.continuous_prefix_history_lengths
  assert tail.continuous_suffix_history_lengths == full.continuous_suffix_history_lengths
  assert tail.loaded_history_start_lengths == (loaded_start, loaded_start)
  assert tail.history_clips is not None
  assert full.history_clips is not None
  assert tail.history_clips.shape[1] == full.history_clips.shape[1] - loaded_start
  assert tail.frame_indices is not None
  assert full.frame_indices is not None
  assert torch_equal(tail.frame_indices[:, : tail.history_clips.shape[1]], full.frame_indices[:, loaded_start:])


def test_history_batch_reuses_shared_frame_pair_conversion(monkeypatch, tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=6)
  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=4096),
  )
  selected = samples[2:4]
  conversion_count = 0

  def fake_load_history_rgb(path, *, height, width):
    del path
    return np.zeros((height, width, 3), dtype=np.uint8)

  def fake_rgb_pair_to_yuv420_12ch(previous, current):
    nonlocal conversion_count
    del previous, current
    conversion_count += 1
    return np.full((12, 384, 672), conversion_count, dtype=np.uint8)

  monkeypatch.setattr(session_training_mod, "load_history_rgb", fake_load_history_rgb)
  monkeypatch.setattr(session_training_mod, "rgb_pair_to_yuv420_12ch", fake_rgb_pair_to_yuv420_12ch)

  history_clips, frame_indices = session_training_mod.build_history_batch_tensors(
    selected,
    loaded_history_start=0,
  )

  assert history_clips is not None
  assert frame_indices is not None
  assert conversion_count == selected[1].history_frame_count
  assert int(history_clips[0, 0, 0, 0, 0]) == 1
  assert int(history_clips[1, 0, 0, 0, 0]) == 1
  assert int(history_clips[1, -1, 0, 0, 0]) == conversion_count


def test_session_training_batch_can_omit_committed_prefix_tokens(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=6)
  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=4096),
  )
  selected = samples[2:4]
  committed_prefix_len = selected[0].continuous_prefix_token_count
  committed_history_count = selected[0].history_frame_count

  full = _build_production_session_batch(selected, max_context_tokens=4096)
  delta = _build_production_session_batch(
    selected,
    max_context_tokens=4096,
    loaded_history_start=committed_history_count,
    loaded_prefix_token_count=committed_prefix_len,
  )

  assert delta.continuous_prefix_lengths == full.continuous_prefix_lengths
  assert delta.continuous_suffix_lengths == full.continuous_suffix_lengths
  assert delta.current_context_suffix_lengths == full.current_context_suffix_lengths
  assert delta.context_lengths == tuple(
    full_context_len - committed_prefix_len
    for full_context_len in full.context_lengths
  )
  for row in range(delta.input_ids.shape[0]):
    full_len = int(full.attention_mask[row].sum().item())
    delta_len = int(delta.attention_mask[row].sum().item())
    assert torch_equal(delta.input_ids[row, :delta_len], full.input_ids[row, committed_prefix_len:full_len])
    assert torch_equal(delta.labels[row, :delta_len], full.labels[row, committed_prefix_len:full_len])
  assert delta.loaded_history_start_lengths == (committed_history_count, committed_history_count)


def test_session_training_cycler_can_omit_committed_prefix_tokens(tmp_path):
  session_dir = _write_session(tmp_path / "session", steps=6)
  samples = build_session_training_samples(
    [session_dir],
    tokenizer=DeterministicTextTokenizer(),
    config=SessionTrainingBuildConfig(max_context_tokens=4096),
  )
  selected = samples[2:4]
  committed_prefix_len = selected[0].continuous_prefix_token_count
  committed_history_count = selected[0].history_frame_count

  full_cycler = SessionTrainingBatchCycler.from_samples(
    selected,
    max_context_tokens=4096,
    micro_batch_size=2,
  )
  full = full_cycler.batch_for_step()

  delta_cycler = SessionTrainingBatchCycler.from_samples(
    selected,
    max_context_tokens=4096,
    micro_batch_size=2,
  )
  delta_cycler._last_batch_segment_id = selected[0].continuous_segment_id
  delta = delta_cycler.batch_for_step(
    loaded_history_start=committed_history_count,
    loaded_prefix_token_count=committed_prefix_len,
  )

  assert delta.continuous_prefix_lengths == full.continuous_prefix_lengths
  assert delta.continuous_suffix_lengths == full.continuous_suffix_lengths
  assert delta.context_lengths == tuple(
    full_context_len - committed_prefix_len
    for full_context_len in full.context_lengths
  )
  for row in range(delta.input_ids.shape[0]):
    full_len = int(full.attention_mask[row].sum().item())
    delta_len = int(delta.attention_mask[row].sum().item())
    assert torch_equal(delta.input_ids[row, :delta_len], full.input_ids[row, committed_prefix_len:full_len])
  assert delta.loaded_history_start_lengths == (committed_history_count, committed_history_count)


def torch_equal(left, right) -> bool:
  return bool((left == right).all().item())


def _build_production_session_batch(samples, *, max_context_tokens: int, **kwargs):
  shared_prefix_len, shared_history_count = streaming_shared_continuous_prefix_metadata(samples)
  return build_session_training_batch(
    samples,
    max_context_tokens=max_context_tokens,
    shared_prefix_token_count=shared_prefix_len,
    shared_prefix_history_count=shared_history_count,
    continuous_segment_id=int(samples[0].continuous_segment_id),
    **kwargs,
  )


def _subsequence(values, expected) -> bool:
  size = len(expected)
  return any(tuple(values[index:index + size]) == tuple(expected) for index in range(0, len(values) - size + 1))


def _fake_raw_token_ids(text: str) -> tuple[int, ...]:
  return tuple(1000 + (ord(char) % 60_000) for char in text)


def _write_session(
  path,
  *,
  steps: int,
  system_prompt: str = TEST_SYSTEM_PROMPT,
):
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  with RecordingSessionWriter(
    path,
    system_prompt=system_prompt,
    capture_width=16,
    capture_height=8,
    recording_viewport={"left": 10, "top": 20, "width": 16, "height": 8},
    overwrite=True,
  ) as writer:
    writer.start_task("完成主线任务")
    for index in range(steps):
      writer.write_step(
        frame,
        input_snapshot=GuiInputSnapshot(
          timestamp_s=index * 0.13,
          cursor_x=10 + index,
          cursor_y=20 + index,
          keys_down=("gui_key_000",) if index % 2 else (),
          mouse_buttons_down=("left",) if index % 2 else (),
        ),
        timestamp_ms=index * 130,
      )
    writer.finish_task(status="achieved")
  return path


def _write_buffer_session(path, *, steps: int, action_space: str = "absolute_pointer"):
  # 该夹具只产生平滑鼠标轨迹，不制造键鼠按压边缘，便于验证非关键 turn 的周期抽样。
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  with RecordingSessionWriter(
    path,
    system_prompt=TEST_SYSTEM_PROMPT,
    capture_width=16,
    capture_height=8,
    recording_viewport={"left": 10, "top": 20, "width": 16, "height": 8},
    overwrite=True,
  ) as writer:
    writer.start_task("buffer test")
    for index in range(steps):
      writer.write_step(
        frame,
        input_snapshot=GuiInputSnapshot(
          timestamp_s=index * 0.13,
          cursor_x=10 + index,
          cursor_y=20 + index,
          keys_down=(),
          mouse_buttons_down=(),
        ),
        timestamp_ms=index * 130,
      )
    writer.finish_task(status="achieved")

  payload = load_recording_session(path)
  payload["training"] = {"action_space": action_space}
  (path / "session.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
  return path


def _write_mouse_hold_session(path, *, move_cursor: bool):
  # press/release 固定为关键帧；move_cursor 控制中间按住帧是静止 buffer 还是拖拽轨迹。
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  mouse_button_sequences = (
    (),
    ("left",),
    ("left",),
    ("left",),
    ("left",),
    ("left",),
    ("left",),
    ("left",),
    (),
    (),
  )
  with RecordingSessionWriter(
    path,
    system_prompt=TEST_SYSTEM_PROMPT,
    capture_width=16,
    capture_height=8,
    recording_viewport={"left": 10, "top": 20, "width": 16, "height": 8},
    overwrite=True,
  ) as writer:
    writer.start_task("mouse hold test")
    for index, mouse_buttons_down in enumerate(mouse_button_sequences):
      writer.write_step(
        frame,
        input_snapshot=GuiInputSnapshot(
          timestamp_s=index * 0.13,
          cursor_x=10 + index if move_cursor else 10,
          cursor_y=20 + index if move_cursor else 20,
          keys_down=(),
          mouse_buttons_down=mouse_buttons_down,
        ),
        timestamp_ms=index * 130,
      )
    writer.finish_task(status="achieved")
  return path


def _write_hold_session(path):
  frame = np.zeros((8, 16, 3), dtype=np.uint8)
  key_sequences = (
    (),
    ("KEY_D",),
    ("KEY_D",),
    ("KEY_D",),
    (),
  )
  with RecordingSessionWriter(
    path,
    system_prompt=TEST_SYSTEM_PROMPT,
    capture_width=16,
    capture_height=8,
    recording_viewport={"left": 10, "top": 20, "width": 16, "height": 8},
    overwrite=True,
  ) as writer:
    writer.start_task("hold test")
    for index, keys_down in enumerate(key_sequences):
      writer.write_step(
        frame,
        input_snapshot=GuiInputSnapshot(
          timestamp_s=index * 0.13,
          cursor_x=10,
          cursor_y=20,
          keys_down=keys_down,
          mouse_buttons_down=(),
        ),
        timestamp_ms=index * 130,
      )
    writer.finish_task(status="achieved")
  return path
