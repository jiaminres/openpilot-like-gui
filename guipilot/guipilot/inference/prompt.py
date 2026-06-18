from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID, GUI_TOKEN_COUNT, gui_token_id


DT_BUCKETS_MS: tuple[int, ...] = (8, 16, 25, 33, 50, 67, 100, 150, 200, 300, 500)
DT_TOKEN_OFFSET_START = 4395

GUI_CONTEXT_BEGIN = gui_token_id(0)
GUI_CONTEXT_END = gui_token_id(1)
GUI_TASK_BEGIN = gui_token_id(2)
GUI_TASK_END = gui_token_id(3)
GUI_VISUAL_MEMORY_BEGIN = gui_token_id(4)
GUI_VISUAL_MEMORY_END = gui_token_id(5)
GUI_FRAME_HIDDEN = gui_token_id(6)
GUI_FRAME_DT = gui_token_id(7)
GUI_ACTION_HISTORY_BEGIN = gui_token_id(9)
GUI_ACTION_HISTORY_END = gui_token_id(10)
GUI_CURRENT_IMAGE_BEGIN = gui_token_id(25)
GUI_CURRENT_IMAGE_END = gui_token_id(26)
GUI_FRAME_MEMORY_PAD = gui_token_id(29)
GUI_FRAME_SEP = gui_token_id(30)


@dataclass(frozen=True, slots=True)
class GuiVisualMemorySlot:
  dt_ms: int = 50
  frame_index: int | None = None


@dataclass(frozen=True, slots=True)
class GuiPrompt:
  token_ids: tuple[int, ...]
  visual_memory_pad_positions: tuple[int, ...]
  frame_indices: tuple[int, ...]
  dt_bucket_indices: tuple[int, ...]
  dt_token_ids: tuple[int, ...]
  task_range: tuple[int, int]
  action_history_range: tuple[int, int]

  @property
  def visual_memory_count(self) -> int:
    return len(self.visual_memory_pad_positions)


def gui_dt_bucket_index_for_ms(dt_ms: int) -> int:
  if isinstance(dt_ms, bool) or not isinstance(dt_ms, int):
    raise TypeError("dt_ms must be an integer millisecond value")
  if dt_ms <= 0:
    raise ValueError("dt_ms must be positive")
  return min(range(len(DT_BUCKETS_MS)), key=lambda index: abs(DT_BUCKETS_MS[index] - dt_ms))


def gui_dt_token_id_for_ms(dt_ms: int) -> int:
  return gui_token_id(DT_TOKEN_OFFSET_START + gui_dt_bucket_index_for_ms(dt_ms))


def build_gui_prompt(
  *,
  task_token_ids: Sequence[int],
  visual_memory_slots: Sequence[GuiVisualMemorySlot] = (),
  action_history_token_ids: Sequence[int] = (),
  current_image_token_ids: Sequence[int] = (),
  include_current_image_block: bool = False,
) -> GuiPrompt:
  task = _validate_token_sequence(task_token_ids, name="task_token_ids", allow_empty=False)
  action_history = _validate_token_sequence(
    action_history_token_ids,
    name="action_history_token_ids",
    allow_empty=True,
    require_gui_tokens=True,
  )
  current_image = _validate_token_sequence(
    current_image_token_ids,
    name="current_image_token_ids",
    allow_empty=True,
  )

  tokens: list[int] = [GUI_CONTEXT_BEGIN, GUI_TASK_BEGIN]
  task_start = len(tokens)
  tokens.extend(task)
  task_end = len(tokens)
  tokens.extend([GUI_TASK_END, GUI_VISUAL_MEMORY_BEGIN])

  memory_pad_positions: list[int] = []
  frame_indices: list[int] = []
  dt_bucket_indices: list[int] = []
  dt_token_ids: list[int] = []
  for ordinal, slot in enumerate(visual_memory_slots):
    frame_index = ordinal if slot.frame_index is None else _validate_non_negative_int(slot.frame_index, "frame_index")
    dt_bucket = gui_dt_bucket_index_for_ms(slot.dt_ms)
    dt_token = gui_token_id(DT_TOKEN_OFFSET_START + dt_bucket)

    tokens.extend([GUI_FRAME_HIDDEN, GUI_FRAME_DT, dt_token])
    memory_pad_positions.append(len(tokens))
    tokens.append(GUI_FRAME_MEMORY_PAD)
    tokens.append(GUI_FRAME_SEP)
    frame_indices.append(frame_index)
    dt_bucket_indices.append(dt_bucket)
    dt_token_ids.append(dt_token)

  tokens.append(GUI_VISUAL_MEMORY_END)

  if include_current_image_block or current_image:
    tokens.append(GUI_CURRENT_IMAGE_BEGIN)
    tokens.extend(current_image)
    tokens.append(GUI_CURRENT_IMAGE_END)

  tokens.append(GUI_ACTION_HISTORY_BEGIN)
  action_history_start = len(tokens)
  tokens.extend(action_history)
  action_history_end = len(tokens)
  tokens.extend([GUI_ACTION_HISTORY_END, GUI_CONTEXT_END])

  return GuiPrompt(
    token_ids=tuple(tokens),
    visual_memory_pad_positions=tuple(memory_pad_positions),
    frame_indices=tuple(frame_indices),
    dt_bucket_indices=tuple(dt_bucket_indices),
    dt_token_ids=tuple(dt_token_ids),
    task_range=(task_start, task_end),
    action_history_range=(action_history_start, action_history_end),
  )


def _validate_token_sequence(
  token_ids: Sequence[int],
  *,
  name: str,
  allow_empty: bool,
  require_gui_tokens: bool = False,
) -> tuple[int, ...]:
  if not token_ids and not allow_empty:
    raise ValueError(f"{name} cannot be empty")
  output: list[int] = []
  for index, token_id in enumerate(token_ids):
    token = _validate_non_negative_int(token_id, f"{name}[{index}]")
    if require_gui_tokens and not (GUI_BASE_TOKEN_ID <= token < GUI_BASE_TOKEN_ID + GUI_TOKEN_COUNT):
      raise ValueError(f"{name}[{index}] must be a GUI token id")
    output.append(token)
  return tuple(output)


def _validate_non_negative_int(value: int, name: str) -> int:
  if isinstance(value, bool) or not isinstance(value, int):
    raise TypeError(f"{name} must be an integer")
  if value < 0:
    raise ValueError(f"{name} must be non-negative")
  return value
