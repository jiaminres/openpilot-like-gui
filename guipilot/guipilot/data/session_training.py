from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from guipilot.capture import iter_recording_steps, load_recording_session
from guipilot.capture.preprocess import (
  QWEN_NATIVE_IMAGE_TOKEN_ID,
  qwen_smart_resize,
  rgb_pair_to_yuv420_12ch,
)
from guipilot.actions.parser import GUI_ACTION_BEGIN, GUI_ACTION_END
from guipilot.data.recording_session import input_state_target_action_token_ids
from guipilot.data.text_pair import GuiTextPairBatch, IGNORE_INDEX
from guipilot.inference.prompt import (
  GUI_CURRENT_IMAGE_BEGIN,
  GUI_CURRENT_IMAGE_END,
  GUI_CONTEXT_BEGIN,
  GUI_CONTEXT_END,
  GUI_FRAME_DT,
  GUI_FRAME_HIDDEN,
  GUI_FRAME_MEMORY_PAD,
  GUI_FRAME_SEP,
  GUI_TASK_BEGIN,
  GUI_TASK_END,
  GUI_VISUAL_MEMORY_BEGIN,
  GUI_VISUAL_MEMORY_END,
  gui_dt_bucket_index_for_ms,
  gui_dt_token_id_for_ms,
)
from guipilot.models.gui_tokens import INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID


DEFAULT_SYSTEM_PROMPT = "You are a GUI action model."
DEFAULT_HISTORY_CONTEXT_RATIO = 0.30
SUPERVISION_POLICY_ALL = "all"
SUPERVISION_POLICY_KEYFRAMES = "keyframes"
SUPERVISION_POLICIES = (SUPERVISION_POLICY_ALL, SUPERVISION_POLICY_KEYFRAMES)
QWEN_IM_START_TOKEN_ID = 248_045
QWEN_IM_END_TOKEN_ID = 248_046
QWEN_VISION_START_TOKEN_ID = 248_053
QWEN_VISION_END_TOKEN_ID = 248_054
QWEN_OBSERVATION_ROLE = "observation"


_SEQUENCE_MARKER_NAMES = {
  QWEN_IM_START_TOKEN_ID: "<|im_start|>",
  QWEN_IM_END_TOKEN_ID: "<|im_end|>",
  QWEN_VISION_START_TOKEN_ID: "<|vision_start|>",
  QWEN_VISION_END_TOKEN_ID: "<|vision_end|>",
  QWEN_NATIVE_IMAGE_TOKEN_ID: "<|image_pad|>",
  GUI_CONTEXT_BEGIN: "<|gui_context_begin|>",
  GUI_CONTEXT_END: "<|gui_context_end|>",
  GUI_TASK_BEGIN: "<|gui_task_begin|>",
  GUI_TASK_END: "<|gui_task_end|>",
  GUI_VISUAL_MEMORY_BEGIN: "<|gui_visual_memory_begin|>",
  GUI_VISUAL_MEMORY_END: "<|gui_visual_memory_end|>",
  GUI_FRAME_HIDDEN: "<|gui_frame_hidden|>",
  GUI_FRAME_DT: "<|gui_frame_dt|>",
  GUI_FRAME_MEMORY_PAD: "<|gui_frame_memory_pad|>",
  GUI_FRAME_SEP: "<|gui_frame_sep|>",
  GUI_CURRENT_IMAGE_BEGIN: "<|gui_current_image_begin|>",
  GUI_CURRENT_IMAGE_END: "<|gui_current_image_end|>",
  INTENTION_BEGIN_TOKEN_ID: "<intention>",
  INTENTION_END_TOKEN_ID: "</intention>",
  GUI_ACTION_BEGIN: "<|gui_action_begin|>",
  GUI_ACTION_END: "<|gui_action_end|>",
}

_TOKENIZER_ENCODE_CACHE: dict[tuple[int, str, str], tuple[int, ...]] = {}


class TextTokenizer(Protocol):
  def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
    ...


@dataclass(frozen=True, slots=True)
class SessionBoundary:
  session_index: int
  session_dir: Path
  session_id: str
  start_ms: int
  end_ms: int
  step_count: int
  transition_count: int


@dataclass(frozen=True, slots=True)
class TrainingMode:
  mode: str
  source: str
  reason: str = ""
  notes: str = ""

  @property
  def loss_enabled(self) -> bool:
    return self.mode != "exclude"


@dataclass(frozen=True, slots=True)
class SessionTrainingTurn:
  sequence_index: int
  session_index: int
  session_dir: Path
  session_id: str
  source_step: int
  target_step: int
  timestamp_ms: int
  sequence_position_ms: int
  dt_ms: int
  task_text: str
  assistant_intent_text: str
  action_token_ids: tuple[int, ...]
  training_mode: TrainingMode
  current_frame_path: str
  previous_frame_path: str
  current_image_token_count: int
  supervision_keyframe: bool = True
  supervision_reason: str = "all"

  @property
  def loss_enabled(self) -> bool:
    return self.training_mode.loss_enabled


@dataclass(frozen=True, slots=True)
class SessionTrainingSample:
  turn: SessionTrainingTurn
  context_ids: tuple[int, ...]
  target_ids: tuple[int, ...]
  continuous_prefix_token_count: int
  current_context_suffix_token_count: int
  continuous_suffix_token_count: int
  history_frame_pairs: tuple[tuple[str, str], ...]
  history_frame_indices: tuple[int, ...]
  history_dt_bucket_indices: tuple[int, ...]
  current_image_path: str
  history_frame_height: int = 768
  history_frame_width: int = 1344
  current_image_token_id: int = QWEN_NATIVE_IMAGE_TOKEN_ID


@dataclass(frozen=True, slots=True)
class SessionTrainingTokenMarker:
  position: int
  section: str
  token_id: int
  name: str


@dataclass(frozen=True, slots=True)
class SessionTrainingSummary:
  session_dirs: tuple[Path, ...]
  session_boundaries: tuple[SessionBoundary, ...]
  turn_count: int
  included_turn_count: int
  excluded_turn_count: int
  total_duration_ms: int
  keyframe_turn_count: int = 0
  keyframe_included_turn_count: int = 0


@dataclass(frozen=True, slots=True)
class SessionTrainingBuildConfig:
  max_context_tokens: int = 32_768
  history_context_ratio: float = DEFAULT_HISTORY_CONTEXT_RATIO
  include_history_visual_memory: bool = True
  supervision_policy: str = SUPERVISION_POLICY_ALL
  system_prompt: str = DEFAULT_SYSTEM_PROMPT
  action_space: str | None = None
  history_frame_height: int = 768
  history_frame_width: int = 1344

  def validate(self) -> None:
    if self.max_context_tokens <= 0:
      raise ValueError("max_context_tokens must be positive")
    if not (0.0 < self.history_context_ratio <= 1.0):
      raise ValueError("history_context_ratio must be in (0, 1]")
    if self.supervision_policy not in SUPERVISION_POLICIES:
      raise ValueError(f"supervision_policy must be one of {SUPERVISION_POLICIES}")
    if self.history_frame_height <= 0 or self.history_frame_width <= 0:
      raise ValueError("history frame size must be positive")


@dataclass(slots=True)
class SessionTrainingBatchCycler:
  samples: tuple[SessionTrainingSample, ...]
  max_context_tokens: int = 32_768
  ignore_index: int = IGNORE_INDEX
  pad_token_id: int = 248_044
  micro_batch_size: int = 1
  root: Path | None = None
  sequential: bool = False
  _cursor: int = 0
  _last_sample_indices: tuple[int, ...] = ()

  @property
  def may_use_visual_memory(self) -> bool:
    return any(bool(sample.history_frame_pairs) for sample in self.samples)

  @classmethod
  def from_samples(
    cls,
    samples: Sequence[SessionTrainingSample],
    *,
    max_context_tokens: int = 32_768,
    micro_batch_size: int = 1,
    pad_token_id: int = 248_044,
    sequential: bool = False,
  ) -> "SessionTrainingBatchCycler":
    if not samples:
      raise ValueError("samples cannot be empty")
    if max_context_tokens <= 0:
      raise ValueError("max_context_tokens must be positive")
    if micro_batch_size <= 0:
      raise ValueError("micro_batch_size must be positive")
    return cls(
      samples=tuple(samples),
      max_context_tokens=max_context_tokens,
      micro_batch_size=micro_batch_size,
      pad_token_id=pad_token_id,
      sequential=sequential,
    )

  def batch_for_step(
    self,
    step: int,
    *,
    loaded_history_start_counts: Sequence[int] | None = None,
    loaded_history_start_count: int | None = None,
  ) -> GuiTextPairBatch:
    if step < 0:
      raise ValueError("step cannot be negative")
    if loaded_history_start_counts is not None and loaded_history_start_count is not None:
      raise ValueError("Use either loaded_history_start_counts or loaded_history_start_count, not both")
    if self.sequential:
      start = self._cursor % len(self.samples)
      take = min(self.micro_batch_size, len(self.samples) - start)
      indices = tuple(range(start, start + take))
      self._cursor += take
    else:
      start = (step * self.micro_batch_size) % len(self.samples)
      take = min(self.micro_batch_size, len(self.samples) - start)
      indices = tuple(range(start, start + take))
    self._last_sample_indices = indices
    effective_loaded_starts = loaded_history_start_counts
    if loaded_history_start_count is not None:
      effective_loaded_starts = tuple(int(loaded_history_start_count) for _index in indices)
    return build_session_training_batch(
      [self.samples[index] for index in indices],
      max_context_tokens=self.max_context_tokens,
      ignore_index=self.ignore_index,
      pad_token_id=self.pad_token_id,
      loaded_history_start_counts=effective_loaded_starts,
    )

  def metrics_for_last_batch(self) -> dict[str, Any]:
    if not self._last_sample_indices:
      return {}
    sample = self.samples[self._last_sample_indices[0]]
    turn = sample.turn
    metrics = {
      "sample_index": int(self._last_sample_indices[0]),
      "sequence_index": int(turn.sequence_index),
      "session_index": int(turn.session_index),
      "session_id": turn.session_id,
      "source_step": int(turn.source_step),
      "target_step": int(turn.target_step),
      "timestamp_ms": int(turn.timestamp_ms),
      "sequence_position_ms": int(turn.sequence_position_ms),
      "dt_ms": int(turn.dt_ms),
      "loss_enabled": bool(turn.loss_enabled),
      "training_mode": turn.training_mode.mode,
      "supervision_keyframe": bool(turn.supervision_keyframe),
      "supervision_reason": turn.supervision_reason,
      "continuous_prefix_tokens": int(sample.continuous_prefix_token_count),
      "current_context_suffix_tokens": int(sample.current_context_suffix_token_count),
      "continuous_suffix_tokens": int(sample.continuous_suffix_token_count),
    }
    if len(self._last_sample_indices) > 1:
      metrics.update(
        {
          "sample_indices": tuple(int(index) for index in self._last_sample_indices),
          "sequence_indices": tuple(int(self.samples[index].turn.sequence_index) for index in self._last_sample_indices),
          "sequence_position_ms_values": tuple(int(self.samples[index].turn.sequence_position_ms) for index in self._last_sample_indices),
          "loss_enabled_values": tuple(bool(self.samples[index].turn.loss_enabled) for index in self._last_sample_indices),
          "supervision_reason_values": tuple(self.samples[index].turn.supervision_reason for index in self._last_sample_indices),
          "continuous_suffix_tokens_values": tuple(int(self.samples[index].continuous_suffix_token_count) for index in self._last_sample_indices),
        }
      )
    return metrics


def load_qwen_tokenizer_for_gui(model_path: str | Path) -> TextTokenizer:
  try:
    from transformers import AutoTokenizer
  except ImportError as exc:
    raise RuntimeError("transformers is required to load the Qwen tokenizer") from exc

  from guipilot.models.gui_tokens import extend_tokenizer_for_gui

  tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
  extend_tokenizer_for_gui(tokenizer)
  return tokenizer


class DeterministicTextTokenizer:
  """Small test tokenizer used for reader and GUI tests when Qwen is unavailable."""

  def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
    del add_special_tokens
    if not text:
      return []
    return [1000 + (ord(char) % 60_000) for char in text]


@dataclass(frozen=True, slots=True)
class _HistoryContextEntry:
  ids: tuple[int, ...]
  frame_pair: tuple[str, str]
  frame_index: int
  dt_bucket_index: int


def inspect_session_training_sequence(session_dirs: Sequence[str | Path]) -> SessionTrainingSummary:
  dirs = _validate_session_dirs(session_dirs)
  turns, boundaries = _load_turns(dirs)
  included = sum(1 for turn in turns if turn.loss_enabled)
  excluded = len(turns) - included
  keyframes = sum(1 for turn in turns if turn.supervision_keyframe)
  included_keyframes = sum(1 for turn in turns if turn.loss_enabled and turn.supervision_keyframe)
  total_duration_ms = boundaries[-1].end_ms if boundaries else 0
  return SessionTrainingSummary(
    session_dirs=dirs,
    session_boundaries=boundaries,
    turn_count=len(turns),
    included_turn_count=included,
    excluded_turn_count=excluded,
    total_duration_ms=total_duration_ms,
    keyframe_turn_count=keyframes,
    keyframe_included_turn_count=included_keyframes,
  )


def inspect_session_training_sample_markers(sample: SessionTrainingSample) -> tuple[SessionTrainingTokenMarker, ...]:
  context_len = len(sample.context_ids)
  token_ids = tuple(sample.context_ids) + tuple(sample.target_ids)
  markers: list[SessionTrainingTokenMarker] = []
  for position, token_id in enumerate(token_ids):
    name = _SEQUENCE_MARKER_NAMES.get(int(token_id))
    if name is None:
      continue
    markers.append(
      SessionTrainingTokenMarker(
        position=position,
        section="context" if position < context_len else "target",
        token_id=int(token_id),
        name=name,
      )
    )
  return tuple(markers)


def build_session_training_cycler(
  session_dirs: Sequence[str | Path],
  *,
  tokenizer: TextTokenizer | None = None,
  config: SessionTrainingBuildConfig = SessionTrainingBuildConfig(),
  limit: int | None = None,
  sequential: bool = False,
  micro_batch_size: int = 1,
) -> SessionTrainingBatchCycler:
  samples = build_session_training_samples(
    session_dirs,
    tokenizer=tokenizer,
    config=config,
    limit=limit,
  )
  return SessionTrainingBatchCycler.from_samples(
    samples,
    max_context_tokens=config.max_context_tokens,
    micro_batch_size=micro_batch_size,
    sequential=sequential,
  )


def build_session_training_samples(
  session_dirs: Sequence[str | Path],
  *,
  tokenizer: TextTokenizer | None = None,
  config: SessionTrainingBuildConfig = SessionTrainingBuildConfig(),
  limit: int | None = None,
) -> tuple[SessionTrainingSample, ...]:
  config.validate()
  if limit is not None and limit <= 0:
    raise ValueError("limit must be positive when provided")
  dirs = _validate_session_dirs(session_dirs)
  turns, _boundaries = _load_turns(dirs, action_space=config.action_space)
  if limit is not None:
    turns = turns[:limit]
  if not turns:
    raise ValueError("selected sessions contain no trainable turns")
  text_tokenizer = tokenizer or DeterministicTextTokenizer()
  system_message_ids = _message_ids(text_tokenizer, "system", _encode_text(text_tokenizer, config.system_prompt))
  samples: list[SessionTrainingSample] = []
  history_entries: list[_HistoryContextEntry] = []
  for turn in turns:
    task_message_ids = _message_ids(text_tokenizer, "user", _task_content_ids(text_tokenizer, turn.task_text))
    target_ids = _assistant_target_ids(text_tokenizer, turn.assistant_intent_text, turn.action_token_ids)
    if _turn_emits_training_sample(turn, config.supervision_policy):
      base_context = tuple(system_message_ids) + tuple(task_message_ids)
      current_suffix_ids = _message_ids(
        text_tokenizer,
        QWEN_OBSERVATION_ROLE,
        _current_observation_content_ids(turn.current_image_token_count),
      ) + _message_start_ids(text_tokenizer, "assistant")
      retained_context, retained_entries = _truncate_context_with_history_entries(
        base_context_ids=base_context,
        history_entries=tuple(history_entries),
        current_suffix_ids=current_suffix_ids,
        max_context_tokens=max(1, config.max_context_tokens - len(target_ids)),
        history_context_ratio=config.history_context_ratio,
      )
      retained_pairs = tuple(entry.frame_pair for entry in retained_entries)
      retained_indices = tuple(entry.frame_index for entry in retained_entries)
      retained_dt = tuple(entry.dt_bucket_index for entry in retained_entries)
      current_context_suffix_token_count = len(current_suffix_ids)
      continuous_prefix_token_count = max(0, len(retained_context) - current_context_suffix_token_count)
      continuous_suffix_token_count = current_context_suffix_token_count + len(target_ids)

      samples.append(
        SessionTrainingSample(
          turn=turn,
          context_ids=retained_context,
          target_ids=target_ids,
          continuous_prefix_token_count=continuous_prefix_token_count,
          current_context_suffix_token_count=current_context_suffix_token_count,
          continuous_suffix_token_count=continuous_suffix_token_count,
          history_frame_pairs=retained_pairs if config.include_history_visual_memory else (),
          history_frame_indices=retained_indices if config.include_history_visual_memory else (),
          history_dt_bucket_indices=retained_dt if config.include_history_visual_memory else (),
          current_image_path=turn.current_frame_path,
          history_frame_height=config.history_frame_height,
          history_frame_width=config.history_frame_width,
        )
      )

    if config.include_history_visual_memory:
      history_entries.append(
        _HistoryContextEntry(
          ids=_message_ids(
            text_tokenizer,
            QWEN_OBSERVATION_ROLE,
            _history_observation_content_ids(turn.dt_ms),
          )
          + _message_start_ids(text_tokenizer, "assistant")
          + target_ids,
          frame_pair=(turn.previous_frame_path, turn.current_frame_path),
          frame_index=turn.source_step,
          dt_bucket_index=gui_dt_bucket_index_for_ms(max(1, turn.dt_ms)),
        )
      )
    else:
      history_entries.append(
        _HistoryContextEntry(
          ids=_message_start_ids(text_tokenizer, "assistant") + target_ids,
          frame_pair=("", ""),
          frame_index=turn.source_step,
          dt_bucket_index=gui_dt_bucket_index_for_ms(max(1, turn.dt_ms)),
        )
      )

  if not samples:
    raise ValueError(f"selected sessions contain no training samples for supervision_policy={config.supervision_policy}")
  return tuple(samples)


def build_session_training_batch(
  samples: Sequence[SessionTrainingSample],
  *,
  max_context_tokens: int,
  ignore_index: int = IGNORE_INDEX,
  pad_token_id: int = 248_044,
  shared_prefix_token_count: int | None = None,
  shared_prefix_history_count: int | None = None,
  loaded_history_start_counts: Sequence[int] | None = None,
) -> GuiTextPairBatch:
  if not samples:
    raise ValueError("samples cannot be empty")
  prefix_len = int(samples[0].continuous_prefix_token_count if shared_prefix_token_count is None else shared_prefix_token_count)
  prefix_history_count = int(len(samples[0].history_frame_pairs) if shared_prefix_history_count is None else shared_prefix_history_count)
  _validate_shared_continuous_prefix(
    samples,
    shared_prefix_token_count=prefix_len,
    shared_prefix_history_count=prefix_history_count,
  )
  packed_inputs: list[list[int]] = []
  packed_labels: list[list[int]] = []
  for sample in samples:
    input_ids = tuple(sample.context_ids) + tuple(sample.target_ids)
    if len(input_ids) > max_context_tokens:
      raise ValueError(f"packed input length {len(input_ids)} exceeds max_context_tokens {max_context_tokens}")
    labels = [ignore_index] * len(sample.context_ids)
    labels.extend(sample.target_ids if sample.turn.loss_enabled else [ignore_index] * len(sample.target_ids))
    packed_inputs.append(list(input_ids))
    packed_labels.append(labels)

  max_len = max(len(row) for row in packed_inputs)
  batch_input_ids: list[list[int]] = []
  batch_labels: list[list[int]] = []
  batch_attention: list[list[int]] = []
  for input_ids, labels in zip(packed_inputs, packed_labels, strict=True):
    pad_count = max_len - len(input_ids)
    batch_input_ids.append(input_ids + [pad_token_id] * pad_count)
    batch_labels.append(labels + [ignore_index] * pad_count)
    batch_attention.append([1] * len(input_ids) + [0] * pad_count)

  tensor_input_ids = torch.tensor(batch_input_ids, dtype=torch.long)
  tensor_labels = torch.tensor(batch_labels, dtype=torch.long)
  attention_mask = torch.tensor(batch_attention, dtype=torch.long)
  loaded_history_starts = _normalize_loaded_history_start_counts(samples, loaded_history_start_counts)
  history_clips, frame_indices, dt_buckets = _build_history_batch_tensors(
    samples,
    loaded_history_start_counts=loaded_history_starts,
  )
  pixel_values, image_grid_thw, mm_token_type_ids = _build_current_image_batch_tensors(samples, tensor_input_ids)
  return GuiTextPairBatch(
    input_ids=tensor_input_ids,
    labels=tensor_labels,
    attention_mask=attention_mask,
    context_lengths=tuple(len(sample.context_ids) for sample in samples),
    target_lengths=tuple(len(sample.target_ids) for sample in samples),
    target_chunk_starts=tuple(0 for _sample in samples),
    history_clips=history_clips,
    frame_indices=frame_indices,
    dt_buckets=dt_buckets,
    pixel_values=pixel_values,
    image_grid_thw=image_grid_thw,
    mm_token_type_ids=mm_token_type_ids,
    continuous_prefix_lengths=tuple(prefix_len for _sample in samples),
    continuous_suffix_lengths=tuple(len(sample.context_ids) - prefix_len + len(sample.target_ids) for sample in samples),
    current_context_suffix_lengths=tuple(len(sample.context_ids) - prefix_len for sample in samples),
    continuous_prefix_history_lengths=tuple(prefix_history_count for _sample in samples),
    continuous_suffix_history_lengths=tuple(len(sample.history_frame_pairs) - prefix_history_count for sample in samples),
    continuous_safe_commit_lengths=tuple(sample.continuous_prefix_token_count for sample in samples),
    continuous_safe_commit_history_lengths=tuple(len(sample.history_frame_pairs) for sample in samples),
    loaded_history_start_lengths=loaded_history_starts,
  )


def _normalize_loaded_history_start_counts(
  samples: Sequence[SessionTrainingSample],
  loaded_history_start_counts: Sequence[int] | None,
) -> tuple[int, ...]:
  if loaded_history_start_counts is None:
    return tuple(0 for _sample in samples)
  if len(loaded_history_start_counts) != len(samples):
    raise ValueError("loaded_history_start_counts must have one entry per sample")
  starts: list[int] = []
  for sample, raw_start in zip(samples, loaded_history_start_counts, strict=True):
    start = int(raw_start)
    if start < 0:
      raise ValueError("loaded_history_start_counts cannot contain negative values")
    if start > len(sample.history_frame_pairs):
      raise ValueError(
        "loaded history start exceeds available history slots: "
        f"start={start} slots={len(sample.history_frame_pairs)}"
      )
    starts.append(start)
  return tuple(starts)


def _turn_emits_training_sample(turn: SessionTrainingTurn, supervision_policy: str) -> bool:
  if supervision_policy == SUPERVISION_POLICY_ALL:
    return True
  if supervision_policy == SUPERVISION_POLICY_KEYFRAMES:
    return bool(turn.loss_enabled and turn.supervision_keyframe)
  raise ValueError(f"unsupported supervision_policy: {supervision_policy}")


def _supervision_keyframe_for_transition(
  *,
  current_input_state: Mapping[str, Any],
  target_input_state: Mapping[str, Any],
  semantic_keyframe_reason: str,
) -> tuple[bool, str]:
  reasons: list[str] = []
  current_keys = _input_state_set(current_input_state, "keys_down")
  target_keys = _input_state_set(target_input_state, "keys_down")
  current_buttons = _input_state_set(current_input_state, "mouse_buttons_down")
  target_buttons = _input_state_set(target_input_state, "mouse_buttons_down")

  if target_keys - current_keys:
    reasons.append("key_press")
  if current_keys - target_keys:
    reasons.append("key_release")
  if target_buttons - current_buttons:
    reasons.append("mouse_press")
  if current_buttons - target_buttons:
    reasons.append("mouse_release")
  if semantic_keyframe_reason:
    reasons.append(semantic_keyframe_reason)
  if not reasons:
    return False, "buffer"
  return True, "+".join(reasons)


def _input_state_set(input_state: Mapping[str, Any], field: str) -> frozenset[str]:
  raw_values = input_state.get(field, ())
  if not isinstance(raw_values, Sequence) or isinstance(raw_values, (str, bytes)):
    return frozenset()
  return frozenset(str(value) for value in raw_values)


def _semantic_keyframe_reason(session: Mapping[str, Any], step_index: int) -> str:
  reasons: list[str] = []
  frame_override = _frame_intent_override_for_step(session, step_index)
  if frame_override is not None and str(frame_override.get("text", "")).strip():
    reasons.append("frame_intent")
  if _step_is_segment_boundary(session.get("intent_segments", ()), step_index):
    reasons.append("intent_boundary")
  if _step_is_segment_boundary(session.get("task_segments", ()), step_index):
    reasons.append("task_boundary")
  return "+".join(reasons)


def _step_is_segment_boundary(segments: Any, step_index: int) -> bool:
  if not isinstance(segments, Sequence):
    return False
  index = int(step_index)
  for segment in segments:
    if not isinstance(segment, Mapping):
      continue
    start = int(segment.get("start_step", 0))
    raw_end = segment.get("end_step", None)
    if raw_end is None:
      continue
    end = int(raw_end)
    if index == start or index == max(start, end - 1):
      return True
  return False


def resolve_training_mode(session: Mapping[str, Any], step_index: int) -> TrainingMode:
  index = int(step_index)
  overrides = session.get("frame_training_overrides", {})
  override = overrides.get(str(index)) if isinstance(overrides, Mapping) else None
  if isinstance(override, Mapping):
    return TrainingMode(
      mode=_validate_training_mode(str(override.get("mode", "include"))),
      source="frame_override",
      reason=str(override.get("reason", "")),
      notes=str(override.get("notes", "")),
    )
  for segment in reversed(tuple(session.get("training_segments", ()))):
    if not isinstance(segment, Mapping):
      continue
    start = int(segment.get("start_step", 0))
    end = int(segment.get("end_step", 0))
    if start <= index < end:
      return TrainingMode(
        mode=_validate_training_mode(str(segment.get("mode", "include"))),
        source="segment",
        reason=str(segment.get("reason", "")),
        notes=str(segment.get("notes", "")),
      )
  return TrainingMode(mode="include", source="default")


def resolve_task_text(session: Mapping[str, Any], step_index: int) -> str:
  segment = _segment_for_step(session.get("task_segments", ()), step_index)
  if segment is None:
    return ""
  return str(segment.get("user_instruction", "")).strip()


def resolve_assistant_intent_text(session: Mapping[str, Any], step_index: int) -> str:
  override = _frame_intent_override_for_step(session, step_index)
  if override is not None:
    return "" if override.get("mode") == "empty" else str(override.get("text", "")).strip()
  segment = _segment_for_step(session.get("intent_segments", ()), step_index)
  if segment is None:
    return ""
  return str(segment.get("text", "")).strip()


def _load_turns(
  session_dirs: tuple[Path, ...],
  *,
  action_space: str | None = None,
) -> tuple[tuple[SessionTrainingTurn, ...], tuple[SessionBoundary, ...]]:
  turns: list[SessionTrainingTurn] = []
  boundaries: list[SessionBoundary] = []
  sequence_position_ms = 0
  sequence_index = 0
  for session_index, session_dir in enumerate(session_dirs):
    session = load_recording_session(session_dir)
    steps = tuple(iter_recording_steps(session_dir))
    if len(steps) < 2:
      boundaries.append(
        SessionBoundary(
          session_index=session_index,
          session_dir=session_dir,
          session_id=_session_id(session),
          start_ms=sequence_position_ms,
          end_ms=sequence_position_ms,
          step_count=len(steps),
          transition_count=0,
        )
      )
      continue
    session_start_ms = sequence_position_ms
    resolved_action_space = _resolve_action_space(session, action_space)
    for current, target in zip(steps, steps[1:]):
      step_index = int(current["step_index"])
      target_step_index = int(target["step_index"])
      dt_ms = max(1, int(target["timestamp_ms"]) - int(current["timestamp_ms"]))
      current_frame = current["frame"]
      previous_frame = current_frame if step_index <= 0 else steps[step_index - 1]["frame"]
      assistant_intent_text = resolve_assistant_intent_text(session, step_index)
      semantic_keyframe_reason = _semantic_keyframe_reason(session, step_index)
      action_ids = input_state_target_action_token_ids(
        target["input_state"],
        current_input_state=current["input_state"],
        dt_ms=dt_ms,
        action_space=resolved_action_space,
      )
      keyframe, keyframe_reason = _supervision_keyframe_for_transition(
        current_input_state=current["input_state"],
        target_input_state=target["input_state"],
        semantic_keyframe_reason=semantic_keyframe_reason,
      )
      turns.append(
        SessionTrainingTurn(
          sequence_index=sequence_index,
          session_index=session_index,
          session_dir=session_dir,
          session_id=_session_id(session),
          source_step=step_index,
          target_step=target_step_index,
          timestamp_ms=int(current["timestamp_ms"]),
          sequence_position_ms=sequence_position_ms,
          dt_ms=dt_ms,
          task_text=resolve_task_text(session, step_index),
          assistant_intent_text=assistant_intent_text,
          action_token_ids=action_ids,
          training_mode=resolve_training_mode(session, step_index),
          current_frame_path=str(current_frame["path"]),
          previous_frame_path=str(previous_frame["path"]),
          current_image_token_count=_current_image_token_count(current_frame),
          supervision_keyframe=keyframe,
          supervision_reason=keyframe_reason,
        )
      )
      sequence_index += 1
      sequence_position_ms += dt_ms
    boundaries.append(
      SessionBoundary(
        session_index=session_index,
        session_dir=session_dir,
        session_id=_session_id(session),
        start_ms=session_start_ms,
        end_ms=sequence_position_ms,
        step_count=len(steps),
        transition_count=max(0, len(steps) - 1),
      )
    )
  return tuple(turns), tuple(boundaries)


def _validate_session_dirs(session_dirs: Sequence[str | Path]) -> tuple[Path, ...]:
  if not session_dirs:
    raise ValueError("session_dirs cannot be empty")
  output = tuple(Path(path) for path in session_dirs)
  for path in output:
    if not path.exists():
      raise FileNotFoundError(f"session directory does not exist: {path}")
    if not (path / "session.json").exists():
      raise FileNotFoundError(f"session directory missing session.json: {path}")
    if not (path / "steps.jsonl").exists():
      raise FileNotFoundError(f"session directory missing steps.jsonl: {path}")
  return output


def _segment_for_step(segments: Any, step_index: int) -> dict[str, Any] | None:
  if not isinstance(segments, Sequence):
    return None
  for segment in segments:
    if not isinstance(segment, Mapping):
      continue
    start = int(segment.get("start_step", 0))
    raw_end = segment.get("end_step", None)
    if raw_end is None:
      continue
    if start <= int(step_index) < int(raw_end):
      return dict(segment)
  return None


def _frame_intent_override_for_step(session: Mapping[str, Any], step_index: int) -> dict[str, Any] | None:
  overrides = session.get("frame_intent_overrides", {})
  if not isinstance(overrides, Mapping):
    return None
  override = overrides.get(str(int(step_index)))
  if not isinstance(override, Mapping):
    return None
  mode = str(override.get("mode", "text"))
  if mode == "empty":
    return {"mode": "empty", "text": ""}
  return {"mode": "text", "text": str(override.get("text", "")).strip()}


def _validate_training_mode(value: str) -> str:
  return value if value in {"include", "exclude"} else "include"


def _resolve_action_space(session: Mapping[str, Any], override: str | None) -> str:
  if override is not None:
    return override
  training = session.get("training", {})
  if not isinstance(training, Mapping):
    return "absolute_pointer"
  return str(training.get("action_space", "absolute_pointer"))


def _session_id(session: Mapping[str, Any]) -> str:
  payload = session.get("session", {})
  if not isinstance(payload, Mapping):
    return ""
  return str(payload.get("session_id", ""))


def _current_image_token_count(frame: Mapping[str, Any]) -> int:
  height = int(frame["height"])
  width = int(frame["width"])
  grid_h, grid_w = _qwen_grid_hw(height=height, width=width)
  return int(grid_h * grid_w // 4)


def _qwen_grid_hw(*, height: int, width: int, patch_size: int = 16, merge_size: int = 2) -> tuple[int, int]:
  resized_height, resized_width = qwen_smart_resize(height, width, factor=patch_size * merge_size)
  return resized_height // patch_size, resized_width // patch_size


def _encode_text(tokenizer: TextTokenizer, text: str) -> tuple[int, ...]:
  text = text.strip()
  if not text:
    return ()
  return _cached_tokenizer_encode(tokenizer, text, mode="strip")


def _encode_raw_text(tokenizer: TextTokenizer, text: str) -> tuple[int, ...]:
  if not text:
    return ()
  return _cached_tokenizer_encode(tokenizer, text, mode="raw")


def _cached_tokenizer_encode(tokenizer: TextTokenizer, text: str, *, mode: str) -> tuple[int, ...]:
  key = (id(tokenizer), mode, text)
  cached = _TOKENIZER_ENCODE_CACHE.get(key)
  if cached is not None:
    return cached
  encoded = tuple(int(token_id) for token_id in tokenizer.encode(text, add_special_tokens=False))
  _TOKENIZER_ENCODE_CACHE[key] = encoded
  return encoded


def _message_start_ids(tokenizer: TextTokenizer, role: str) -> tuple[int, ...]:
  return (QWEN_IM_START_TOKEN_ID,) + _encode_raw_text(tokenizer, f"{role}\n")


def _message_end_ids(tokenizer: TextTokenizer) -> tuple[int, ...]:
  return (QWEN_IM_END_TOKEN_ID,) + _encode_raw_text(tokenizer, "\n")


def _message_ids(tokenizer: TextTokenizer, role: str, content_ids: Sequence[int]) -> tuple[int, ...]:
  return _message_start_ids(tokenizer, role) + tuple(int(token_id) for token_id in content_ids) + _message_end_ids(tokenizer)


def _task_content_ids(tokenizer: TextTokenizer, task_text: str) -> tuple[int, ...]:
  return (GUI_CONTEXT_BEGIN, GUI_TASK_BEGIN) + _encode_text(tokenizer, task_text) + (GUI_TASK_END, GUI_CONTEXT_END)


def _current_observation_content_ids(image_token_count: int) -> tuple[int, ...]:
  if image_token_count <= 0:
    raise ValueError("image_token_count must be positive")
  return (
    GUI_CONTEXT_BEGIN,
    GUI_CURRENT_IMAGE_BEGIN,
    QWEN_VISION_START_TOKEN_ID,
    *((QWEN_NATIVE_IMAGE_TOKEN_ID,) * int(image_token_count)),
    QWEN_VISION_END_TOKEN_ID,
    GUI_CURRENT_IMAGE_END,
    GUI_CONTEXT_END,
  )


def _history_observation_content_ids(dt_ms: int) -> tuple[int, ...]:
  return (GUI_CONTEXT_BEGIN,) + _history_observation_ids(dt_ms) + (GUI_CONTEXT_END,)


def _assistant_target_ids(tokenizer: TextTokenizer, intent_text: str, action_token_ids: Sequence[int]) -> tuple[int, ...]:
  intent_ids = _encode_text(tokenizer, intent_text)
  action_ids = tuple(int(token_id) for token_id in action_token_ids)
  if not intent_ids:
    return action_ids + _message_end_ids(tokenizer)
  intention_ids = (INTENTION_BEGIN_TOKEN_ID,) + tuple(intent_ids) + (INTENTION_END_TOKEN_ID,)
  return intention_ids + _encode_raw_text(tokenizer, "\n") + action_ids + _message_end_ids(tokenizer)


def _history_observation_ids(dt_ms: int) -> tuple[int, ...]:
  return (
    GUI_VISUAL_MEMORY_BEGIN,
    GUI_FRAME_HIDDEN,
    GUI_FRAME_DT,
    gui_dt_token_id_for_ms(max(1, int(dt_ms))),
    GUI_FRAME_MEMORY_PAD,
    GUI_FRAME_SEP,
    GUI_VISUAL_MEMORY_END,
  )


def _truncate_context_with_history_entries(
  *,
  base_context_ids: tuple[int, ...],
  history_entries: tuple[_HistoryContextEntry, ...],
  current_suffix_ids: tuple[int, ...],
  max_context_tokens: int,
  history_context_ratio: float,
) -> tuple[tuple[int, ...], tuple[_HistoryContextEntry, ...]]:
  fixed_budget = len(base_context_ids) + len(current_suffix_ids)
  if fixed_budget > max_context_tokens:
    return tuple(base_context_ids) + tuple(current_suffix_ids), ()
  max_full_history_tokens = max_context_tokens - fixed_budget
  full_history_tokens = 0
  full_history_fits = True
  for entry in reversed(history_entries):
    full_history_tokens += len(entry.ids)
    if full_history_tokens > max_full_history_tokens:
      full_history_fits = False
      break
  if full_history_fits:
    return (
      tuple(base_context_ids)
      + tuple(token_id for entry in history_entries for token_id in entry.ids)
      + tuple(current_suffix_ids),
      history_entries,
    )
  max_history_tokens = max(0, int(max_context_tokens * history_context_ratio))
  available_history = max(0, min(max_history_tokens, max_context_tokens - fixed_budget))
  retained_reversed: list[_HistoryContextEntry] = []
  retained_tokens = 0
  for entry in reversed(history_entries):
    entry_len = len(entry.ids)
    if retained_tokens + entry_len > available_history:
      break
    retained_reversed.append(entry)
    retained_tokens += entry_len
  retained_entries = tuple(reversed(retained_reversed))
  retained_context = (
    tuple(base_context_ids)
    + tuple(token_id for entry in retained_entries for token_id in entry.ids)
    + tuple(current_suffix_ids)
  )
  return retained_context, retained_entries


def _build_history_tensors(
  sample: SessionTrainingSample,
) -> tuple[torch.Tensor | None, torch.LongTensor | None, torch.LongTensor | None]:
  if not sample.history_frame_pairs:
    return None, None, None
  clips = []
  for previous_path, current_path in sample.history_frame_pairs:
    previous = _load_history_rgb(
      sample.turn.session_dir / previous_path,
      height=sample.history_frame_height,
      width=sample.history_frame_width,
    )
    current = _load_history_rgb(
      sample.turn.session_dir / current_path,
      height=sample.history_frame_height,
      width=sample.history_frame_width,
    )
    clips.append(rgb_pair_to_yuv420_12ch(previous, current))
  return (
    torch.from_numpy(np.stack(clips, axis=0)).unsqueeze(0),
    torch.tensor([sample.history_frame_indices], dtype=torch.long),
    torch.tensor([sample.history_dt_bucket_indices], dtype=torch.long),
  )


def _validate_shared_continuous_prefix(
  samples: Sequence[SessionTrainingSample],
  *,
  shared_prefix_token_count: int,
  shared_prefix_history_count: int,
) -> None:
  first = samples[0]
  prefix_len = int(shared_prefix_token_count)
  prefix_history_count = int(shared_prefix_history_count)
  if prefix_len < 0:
    raise ValueError("shared_prefix_token_count cannot be negative")
  if prefix_history_count < 0:
    raise ValueError("shared_prefix_history_count cannot be negative")
  if len(first.context_ids) < prefix_len:
    raise ValueError("first sample context is shorter than shared prefix")
  if len(first.history_frame_pairs) < prefix_history_count:
    raise ValueError("first sample history is shorter than shared history prefix")
  prefix_ids = tuple(first.context_ids[:prefix_len])
  history_pairs = tuple(first.history_frame_pairs[:prefix_history_count])
  history_indices = tuple(first.history_frame_indices[:prefix_history_count])
  history_dt = tuple(first.history_dt_bucket_indices[:prefix_history_count])
  session_dir = first.turn.session_dir
  for index, sample in enumerate(samples):
    if len(sample.context_ids) < prefix_len:
      raise ValueError(f"sample {index} context is shorter than shared prefix")
    if tuple(sample.context_ids[:prefix_len]) != prefix_ids:
      raise ValueError("continuous batch samples must share identical prefix tokens")
    if sample.turn.session_dir != session_dir:
      raise ValueError("continuous batch samples must come from the same session trajectory")
    if len(sample.history_frame_pairs) < prefix_history_count:
      raise ValueError(f"sample {index} history is shorter than shared history prefix")
    if tuple(sample.history_frame_pairs[:prefix_history_count]) != history_pairs:
      raise ValueError("continuous batch samples must share identical prefix history frame references")
    if tuple(sample.history_frame_indices[:prefix_history_count]) != history_indices:
      raise ValueError("continuous batch samples must share identical prefix history frame indices")
    if tuple(sample.history_dt_bucket_indices[:prefix_history_count]) != history_dt:
      raise ValueError("continuous batch samples must share identical prefix history dt buckets")


def _build_history_batch_tensors(
  samples: Sequence[SessionTrainingSample],
  *,
  loaded_history_start_counts: Sequence[int] | None = None,
) -> tuple[torch.Tensor | None, torch.LongTensor | None, torch.LongTensor | None]:
  if not any(sample.history_frame_pairs for sample in samples):
    return None, None, None
  starts = _normalize_loaded_history_start_counts(samples, loaded_history_start_counts)
  max_slots = max(len(sample.history_frame_pairs) - int(start) for sample, start in zip(samples, starts, strict=True))
  if max_slots <= 0:
    return None, None, None
  sample_shape = (
    max_slots,
    12,
    samples[0].history_frame_height // 2,
    samples[0].history_frame_width // 2,
  )
  batch_clips = np.zeros((len(samples), *sample_shape), dtype=np.uint8)
  frame_indices = np.zeros((len(samples), max_slots), dtype=np.int64)
  dt_buckets = np.zeros((len(samples), max_slots), dtype=np.int64)
  for batch_index, sample in enumerate(samples):
    loaded_start = int(starts[batch_index])
    loaded_pairs = sample.history_frame_pairs[loaded_start:]
    for slot_index, (previous_path, current_path) in enumerate(loaded_pairs):
      previous = _load_history_rgb(
        sample.turn.session_dir / previous_path,
        height=sample.history_frame_height,
        width=sample.history_frame_width,
      )
      current = _load_history_rgb(
        sample.turn.session_dir / current_path,
        height=sample.history_frame_height,
        width=sample.history_frame_width,
      )
      batch_clips[batch_index, slot_index] = rgb_pair_to_yuv420_12ch(previous, current)
    loaded_frame_indices = sample.history_frame_indices[loaded_start:]
    loaded_dt_buckets = sample.history_dt_bucket_indices[loaded_start:]
    if loaded_frame_indices:
      frame_indices[batch_index, : len(loaded_frame_indices)] = np.asarray(loaded_frame_indices, dtype=np.int64)
    if loaded_dt_buckets:
      dt_buckets[batch_index, : len(loaded_dt_buckets)] = np.asarray(loaded_dt_buckets, dtype=np.int64)
  return (
    torch.from_numpy(batch_clips),
    torch.from_numpy(frame_indices).to(dtype=torch.long),
    torch.from_numpy(dt_buckets).to(dtype=torch.long),
  )


def _build_current_image_tensors(
  sample: SessionTrainingSample,
  input_ids: torch.LongTensor,
) -> tuple[torch.Tensor, torch.LongTensor, torch.IntTensor]:
  from guipilot.data.gui_action import _load_native_current_image

  payload = _load_native_current_image(
    sample.turn.session_dir / sample.current_image_path,
    image_token_id=sample.current_image_token_id,
  )
  mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
  mm_token_type_ids[input_ids == sample.current_image_token_id] = 1
  expected_image_tokens = int(np.prod(payload["image_grid_thw"]) // 4)
  actual_image_tokens = int((mm_token_type_ids == 1).sum().item())
  if expected_image_tokens != actual_image_tokens:
    raise ValueError(f"current image token count mismatch: expected {expected_image_tokens}, got {actual_image_tokens}")
  return (
    torch.from_numpy(payload["pixel_values"]),
    torch.from_numpy(payload["image_grid_thw"]).to(dtype=torch.long).unsqueeze(0),
    mm_token_type_ids,
  )


def _build_current_image_batch_tensors(
  samples: Sequence[SessionTrainingSample],
  input_ids: torch.LongTensor,
) -> tuple[torch.Tensor, torch.LongTensor, torch.IntTensor]:
  from guipilot.data.gui_action import _load_native_current_image

  mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
  pixel_values: list[torch.Tensor] = []
  image_grid_thw: list[torch.Tensor] = []
  for batch_index, sample in enumerate(samples):
    payload = _load_native_current_image(
      sample.turn.session_dir / sample.current_image_path,
      image_token_id=sample.current_image_token_id,
    )
    mm_token_type_ids[batch_index][input_ids[batch_index] == sample.current_image_token_id] = 1
    expected_image_tokens = int(np.prod(payload["image_grid_thw"]) // 4)
    actual_image_tokens = int((mm_token_type_ids[batch_index] == 1).sum().item())
    if expected_image_tokens != actual_image_tokens:
      raise ValueError(f"current image token count mismatch: expected {expected_image_tokens}, got {actual_image_tokens}")
    pixel_values.append(torch.from_numpy(payload["pixel_values"]))
    image_grid_thw.append(torch.from_numpy(payload["image_grid_thw"]).to(dtype=torch.long))
  return (
    torch.cat(pixel_values, dim=0),
    torch.stack(image_grid_thw, dim=0),
    mm_token_type_ids,
  )


@lru_cache(maxsize=768)
def _load_history_rgb(path: Path, *, height: int = 768, width: int = 1344) -> np.ndarray:
  from PIL import Image

  with Image.open(path) as image:
    resized = image.convert("RGB").resize((width, height), resample=Image.Resampling.BICUBIC)
    frame = np.asarray(resized, dtype=np.uint8)
  if frame.shape[0] % 2:
    frame = frame[:-1, :, :]
  if frame.shape[1] % 2:
    frame = frame[:, :-1, :]
  return frame
