from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


GUI_BASE_TOKEN_ID = 248_320
GUI_TOKEN_COUNT = 4_606
FINAL_VOCAB_SIZE = GUI_BASE_TOKEN_ID + GUI_TOKEN_COUNT
INTENTION_BEGIN_TOKEN = "<intention>"
INTENTION_END_TOKEN = "</intention>"
INTENTION_BEGIN_OFFSET = 4_406
INTENTION_END_OFFSET = 4_407
INTENTION_BEGIN_TOKEN_ID = GUI_BASE_TOKEN_ID + INTENTION_BEGIN_OFFSET
INTENTION_END_TOKEN_ID = GUI_BASE_TOKEN_ID + INTENTION_END_OFFSET

STRUCTURE_TOKENS: tuple[str, ...] = (
  "<|gui_context_begin|>",
  "<|gui_context_end|>",
  "<|gui_task_begin|>",
  "<|gui_task_end|>",
  "<|gui_visual_memory_begin|>",
  "<|gui_visual_memory_end|>",
  "<|gui_frame_hidden|>",
  "<|gui_frame_dt|>",
  "<|gui_frame_index|>",
  "<|gui_action_history_begin|>",
  "<|gui_action_history_end|>",
  "<|gui_action_begin|>",
  "<|gui_action_end|>",
  "<|gui_keys_begin|>",
  "<|gui_keys_end|>",
  "<|gui_keys_none|>",
  "<|gui_mouse_buttons_begin|>",
  "<|gui_mouse_buttons_end|>",
  "<|gui_mouse_buttons_none|>",
  "<|gui_noop|>",
  "<|gui_release_all|>",
  "<|gui_exec_commit|>",
  "<|gui_exec_cancel|>",
  "<|gui_exec_pause|>",
  "<|gui_exec_resume|>",
  "<|gui_current_image_begin|>",
  "<|gui_current_image_end|>",
  "<|gui_action_step_begin|>",
  "<|gui_action_step_end|>",
  "<|gui_frame_memory_pad|>",
  "<|gui_frame_sep|>",
  "<|gui_reserved_struct_00|>",
)

MODE_TOKENS: tuple[str, ...] = (
  "<|gui_mode_idle|>",
  "<|gui_mode_abs_pointer|>",
  "<|gui_mode_rel_mouse|>",
  "<|gui_mode_wheel|>",
)

MOUSE_BUTTON_TOKENS: tuple[str, ...] = (
  "<|gui_mb_left|>",
  "<|gui_mb_right|>",
  "<|gui_mb_middle|>",
  "<|gui_mb_x1|>",
  "<|gui_mb_x2|>",
)

DT_TOKENS: tuple[str, ...] = (
  "<|gui_dt_008ms|>",
  "<|gui_dt_016ms|>",
  "<|gui_dt_025ms|>",
  "<|gui_dt_033ms|>",
  "<|gui_dt_050ms|>",
  "<|gui_dt_067ms|>",
  "<|gui_dt_100ms|>",
  "<|gui_dt_150ms|>",
  "<|gui_dt_200ms|>",
  "<|gui_dt_300ms|>",
  "<|gui_dt_500ms|>",
)

GUI_FRAME_MEMORY_PAD_ID = GUI_BASE_TOKEN_ID + 29


@dataclass(frozen=True, slots=True)
class GuiTokenRange:
  name: str
  start_offset: int
  count: int

  @property
  def end_offset(self) -> int:
    return self.start_offset + self.count - 1

  @property
  def start_id(self) -> int:
    return GUI_BASE_TOKEN_ID + self.start_offset

  @property
  def end_id(self) -> int:
    return GUI_BASE_TOKEN_ID + self.end_offset


GUI_TOKEN_RANGES: tuple[GuiTokenRange, ...] = (
  GuiTokenRange("structure", 0, 32),
  GuiTokenRange("mode", 32, 4),
  GuiTokenRange("keyboard", 36, 128),
  GuiTokenRange("mouse_button", 164, 5),
  GuiTokenRange("abs_x", 169, 1024),
  GuiTokenRange("abs_y", 1193, 1024),
  GuiTokenRange("dx", 2217, 1024),
  GuiTokenRange("dy", 3241, 1024),
  GuiTokenRange("wheel_x", 4265, 65),
  GuiTokenRange("wheel_y", 4330, 65),
  GuiTokenRange("dt", 4395, 11),
  GuiTokenRange("reserved", 4406, 200),
)


def gui_token_id(offset: int) -> int:
  if offset < 0 or offset >= GUI_TOKEN_COUNT:
    raise ValueError(f"GUI token offset out of range: {offset}")
  return GUI_BASE_TOKEN_ID + offset


def _numbered(prefix: str, count: int, width: int = 4) -> Iterable[str]:
  for index in range(count):
    yield f"<|{prefix}_{index:0{width}d}|>"


def build_gui_added_tokens() -> list[str]:
  tokens: list[str] = []
  tokens.extend(STRUCTURE_TOKENS)
  tokens.extend(MODE_TOKENS)
  tokens.extend(f"<|gui_key_{index:03d}|>" for index in range(128))
  tokens.extend(MOUSE_BUTTON_TOKENS)
  tokens.extend(_numbered("gui_abs_x", 1024))
  tokens.extend(_numbered("gui_abs_y", 1024))
  tokens.extend(_numbered("gui_dx", 1024))
  tokens.extend(_numbered("gui_dy", 1024))
  tokens.extend(f"<|gui_wheel_x_{value:+03d}|>" for value in range(-32, 33))
  tokens.extend(f"<|gui_wheel_y_{value:+03d}|>" for value in range(-32, 33))
  tokens.extend(DT_TOKENS)
  tokens.extend((INTENTION_BEGIN_TOKEN, INTENTION_END_TOKEN))
  tokens.extend(f"<|gui_reserved_{index:03d}|>" for index in range(2, 200))
  if len(tokens) != GUI_TOKEN_COUNT:
    raise AssertionError(f"GUI token table has {len(tokens)} entries, expected {GUI_TOKEN_COUNT}")
  return tokens


def build_token_id_map() -> dict[str, int]:
  return {token: GUI_BASE_TOKEN_ID + offset for offset, token in enumerate(build_gui_added_tokens())}


def empty_intention_token_ids() -> tuple[int, int]:
  return (INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID)


def extend_tokenizer_for_gui(tokenizer) -> int:
  """Append gap filler tokens plus GUI tokens so GUI ids start at 248320.

  Qwen3.6 config reserves text vocab rows up to 248320, while the tokenizer may
  expose fewer concrete tokens. The filler tokens are inert placeholders; GUI
  semantics start exactly at GUI_BASE_TOKEN_ID.
  """
  current_len = len(tokenizer)
  if current_len > GUI_BASE_TOKEN_ID:
    first_gui_id = tokenizer.convert_tokens_to_ids(STRUCTURE_TOKENS[0])
    if first_gui_id == GUI_BASE_TOKEN_ID:
      return 0
    raise ValueError(f"Tokenizer length {current_len} already passed GUI base {GUI_BASE_TOKEN_ID}")

  added = 0
  if current_len < GUI_BASE_TOKEN_ID:
    gap_tokens = [f"<|gui_reserved_qwen_gap_{index:03d}|>" for index in range(GUI_BASE_TOKEN_ID - current_len)]
    added += tokenizer.add_special_tokens({"additional_special_tokens": gap_tokens})

  gui_tokens = build_gui_added_tokens()
  added += tokenizer.add_special_tokens({"additional_special_tokens": gui_tokens})

  token_map = build_token_id_map()
  for token, expected_id in token_map.items():
    actual_id = tokenizer.convert_tokens_to_ids(token)
    if actual_id != expected_id:
      raise ValueError(f"Token id mismatch for {token}: got {actual_id}, expected {expected_id}")

  if len(tokenizer) != FINAL_VOCAB_SIZE:
    raise ValueError(f"Tokenizer length {len(tokenizer)} != final vocab size {FINAL_VOCAB_SIZE}")
  return added
