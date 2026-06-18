from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from guipilot.actions.parser import (
  ABS_X_START,
  ABS_Y_START,
  DX_START,
  DY_START,
  GUI_ACTION_BEGIN,
  GUI_ACTION_END,
  GUI_ACTION_STEP_BEGIN,
  GUI_ACTION_STEP_END,
  GUI_EXEC_COMMIT,
  GUI_KEYS_BEGIN,
  GUI_KEYS_END,
  GUI_KEYS_NONE,
  GUI_MOUSE_BUTTONS_BEGIN,
  GUI_MOUSE_BUTTONS_END,
  GUI_MOUSE_BUTTONS_NONE,
  KEY_START,
)
from guipilot.capture import iter_recording_steps, load_recording_session
from guipilot.capture.preprocess import QWEN_NATIVE_IMAGE_TOKEN_ID, qwen_smart_resize
from guipilot.data.gui_action import GuiActionSupervisedSample
from guipilot.inference.prompt import gui_dt_token_id_for_ms
from guipilot.models.gui_tokens import gui_token_id


@dataclass(frozen=True, slots=True)
class RecordingSessionActionRecord:
  step_index: int
  target_step_index: int
  task_token_ids: tuple[int, ...]
  target_action_ids: tuple[int, ...]
  action_history_ids: tuple[int, ...]
  metadata: dict[str, Any]
  current_image_ids: tuple[int, ...] = ()
  native_current_image: dict[str, Any] | None = None

  def to_jsonl_payload(self) -> dict[str, Any]:
    payload: dict[str, Any] = {
      "task_ids": list(self.task_token_ids),
      "action_history_ids": list(self.action_history_ids),
      "target_action_ids": list(self.target_action_ids),
      "metadata": self.metadata,
    }
    if self.native_current_image is not None:
      payload["current_image_ids"] = list(self.current_image_ids)
      payload["include_current_image_block"] = True
      payload["native_current_image"] = self.native_current_image
    return payload

  def to_gui_action_sample(self) -> GuiActionSupervisedSample:
    native_path = "" if self.native_current_image is None else str(self.native_current_image["path"])
    native_token_id = None if self.native_current_image is None else int(self.native_current_image["image_token_id"])
    return GuiActionSupervisedSample.from_sequences(
      task_token_ids=self.task_token_ids,
      action_history_token_ids=self.action_history_ids,
      current_image_token_ids=self.current_image_ids,
      include_current_image_block=self.native_current_image is not None,
      native_current_image_path=native_path,
      native_image_token_id=native_token_id,
      target_action_ids=self.target_action_ids,
    )


def iter_recording_session_action_records(
  session_dir: str | Path,
  *,
  task_token_ids: Sequence[int] = (101,),
  include_action_history: bool = True,
  include_native_current_image: bool = True,
  max_history_token_count: int = 2048,
  action_space: str | None = None,
) -> Iterable[RecordingSessionActionRecord]:
  root = Path(session_dir)
  session = load_recording_session(root)
  steps = tuple(iter_recording_steps(root))
  if len(steps) < 2:
    return
  task_ids = _validate_task_token_ids(task_token_ids)
  resolved_action_space = _resolve_action_space(session, action_space)
  history: list[int] = []
  for current, target in zip(steps, steps[1:]):
    step_index = int(current["step_index"])
    target_step_index = int(target["step_index"])
    training_validity = _training_validity_for_step(session, step_index)
    target_action_ids = input_state_target_action_token_ids(
      target["input_state"],
      current_input_state=current["input_state"],
      dt_ms=max(1, int(target["timestamp_ms"]) - int(current["timestamp_ms"])),
      action_space=resolved_action_space,
    )
    native_current_image = (
      _native_current_image_metadata(current["frame"])
      if include_native_current_image
      else None
    )
    current_image_ids = (
      (QWEN_NATIVE_IMAGE_TOKEN_ID,) * int(native_current_image["image_token_count"])
      if native_current_image is not None
      else ()
    )
    intent_segment = _segment_for_step(session["intent_segments"], step_index)
    frame_intent_override = _frame_intent_override_for_step(session, step_index)
    record = RecordingSessionActionRecord(
      step_index=step_index,
      target_step_index=target_step_index,
      task_token_ids=task_ids,
      target_action_ids=target_action_ids,
      action_history_ids=tuple(history) if include_action_history else (),
      current_image_ids=current_image_ids,
      native_current_image=native_current_image,
      metadata={
        "recording_schema": session["schema"],
        "recording_session_id": session["session"]["session_id"],
        "step_index": step_index,
        "target_step_index": target_step_index,
        "frame_path": current["frame"]["path"],
        "target_frame_path": target["frame"]["path"],
        "task_segment": _segment_for_step(session["task_segments"], step_index),
        "intent_segment": intent_segment,
        "frame_intent_override": frame_intent_override,
        "assistant_intent": _resolved_assistant_intent(
          intent_segment=intent_segment,
          frame_intent_override=frame_intent_override,
        ),
        "training_validity": training_validity,
        "exclude_from_loss": training_validity["exclude_from_loss"],
        "keep_in_context": True,
        "training_action_space": resolved_action_space,
        "input_state": current["input_state"],
        "target_input_state": target["input_state"],
      },
    )
    yield record
    if include_action_history:
      history.extend(target_action_ids)
      if max_history_token_count > 0 and len(history) > max_history_token_count:
        history = history[-max_history_token_count:]


def export_recording_session_gui_action_jsonl(
  session_dir: str | Path,
  output_path: str | Path,
  *,
  task_token_ids: Sequence[int] = (101,),
  include_action_history: bool = True,
  include_native_current_image: bool = True,
  max_history_token_count: int = 2048,
  action_space: str | None = None,
) -> int:
  output = Path(output_path)
  output.parent.mkdir(parents=True, exist_ok=True)
  count = 0
  with output.open("w", encoding="utf-8") as handle:
    for record in iter_recording_session_action_records(
      session_dir,
      task_token_ids=task_token_ids,
      include_action_history=include_action_history,
      include_native_current_image=include_native_current_image,
      max_history_token_count=max_history_token_count,
      action_space=action_space,
    ):
      handle.write(json.dumps(record.to_jsonl_payload(), ensure_ascii=False, sort_keys=True) + "\n")
      count += 1
  if count <= 0:
    raise ValueError("recording session must contain at least two steps")
  return count


def input_state_target_action_token_ids(
  input_state: Mapping[str, Any],
  *,
  dt_ms: int,
  current_input_state: Mapping[str, Any] | None = None,
  action_space: str = "absolute_pointer",
) -> tuple[int, ...]:
  cursor = input_state.get("cursor")
  if not isinstance(cursor, Mapping):
    raise ValueError("input_state.cursor must be an object")
  action_space = _validate_action_space(action_space)
  keys_down = tuple(str(key) for key in input_state.get("keys_down", ()))
  mouse_buttons_down = tuple(str(button) for button in input_state.get("mouse_buttons_down", ()))
  reference_width = int(cursor.get("reference_width", 1500))
  reference_height = int(cursor.get("reference_height", 1500))

  token_ids: list[int] = [
    GUI_ACTION_BEGIN,
    GUI_ACTION_STEP_BEGIN,
    gui_dt_token_id_for_ms(int(dt_ms)),
    ABSOLUTE_POINTER_MODE if action_space == "absolute_pointer" else RELATIVE_MOUSE_MODE,
  ]
  token_ids.extend(_key_block_tokens(keys_down))
  token_ids.extend(_mouse_button_block_tokens(mouse_buttons_down))
  if action_space == "absolute_pointer":
    abs_x_bin = _normalized_axis_to_1024_bin(int(cursor["x"]), reference_width)
    abs_y_bin = _normalized_axis_to_1024_bin(int(cursor["y"]), reference_height)
    token_ids.append(ABS_X_START + abs_x_bin)
    token_ids.append(ABS_Y_START + abs_y_bin)
  else:
    if current_input_state is None:
      raise ValueError("current_input_state is required for relative_mouse action space")
    current_cursor = current_input_state.get("cursor")
    if not isinstance(current_cursor, Mapping):
      raise ValueError("current_input_state.cursor must be an object")
    dx = int(cursor["x"]) - int(current_cursor["x"])
    dy = int(cursor["y"]) - int(current_cursor["y"])
    token_ids.append(DX_START + _relative_delta_to_1024_bin(dx))
    token_ids.append(DY_START + _relative_delta_to_1024_bin(dy))
  token_ids.extend([GUI_EXEC_COMMIT, GUI_ACTION_STEP_END, GUI_ACTION_END])
  return tuple(token_ids)


ABSOLUTE_POINTER_MODE = gui_token_id(33)
RELATIVE_MOUSE_MODE = gui_token_id(34)
ACTION_SPACES = ("absolute_pointer", "relative_mouse")


def _key_block_tokens(keys_down: Sequence[str]) -> tuple[int, ...]:
  if not keys_down:
    return (GUI_KEYS_NONE,)
  return (GUI_KEYS_BEGIN,) + tuple(KEY_START + _canonical_key_index(key) for key in sorted(set(keys_down))) + (GUI_KEYS_END,)


def _mouse_button_block_tokens(buttons_down: Sequence[str]) -> tuple[int, ...]:
  if not buttons_down:
    return (GUI_MOUSE_BUTTONS_NONE,)
  return (
    (GUI_MOUSE_BUTTONS_BEGIN,)
    + tuple(_mouse_button_token(button) for button in _ordered_mouse_buttons(buttons_down))
    + (GUI_MOUSE_BUTTONS_END,)
  )


def _ordered_mouse_buttons(buttons_down: Sequence[str]) -> tuple[str, ...]:
  order = ("MOUSE_LEFT", "MOUSE_RIGHT", "MOUSE_MIDDLE", "MOUSE_X1", "MOUSE_X2")
  button_set = set(buttons_down)
  return tuple(button for button in order if button in button_set)


def _mouse_button_token(button: str) -> int:
  mapping = {
    "MOUSE_LEFT": gui_token_id(164),
    "MOUSE_RIGHT": gui_token_id(165),
    "MOUSE_MIDDLE": gui_token_id(166),
    "MOUSE_X1": gui_token_id(167),
    "MOUSE_X2": gui_token_id(168),
  }
  if button not in mapping:
    raise ValueError(f"unsupported mouse button: {button}")
  return mapping[button]


def _canonical_key_index(key: str) -> int:
  if len(key) == 5 and key.startswith("KEY_") and "A" <= key[-1] <= "Z":
    return ord(key[-1]) - ord("A")
  if len(key) == 5 and key.startswith("KEY_") and "0" <= key[-1] <= "9":
    return 26 + int(key[-1])
  if key.startswith("KEY_F"):
    index = int(key.removeprefix("KEY_F"))
    if 1 <= index <= 12:
      return 35 + index
  named = {
    "KEY_CTRL": 48,
    "KEY_ALT": 49,
    "KEY_SHIFT": 50,
    "KEY_ENTER": 51,
    "KEY_ESC": 52,
    "KEY_TAB": 53,
    "KEY_SPACE": 54,
    "KEY_BACKSPACE": 55,
    "KEY_UP": 56,
    "KEY_DOWN": 57,
    "KEY_LEFT": 58,
    "KEY_RIGHT": 59,
    "KEY_DELETE": 60,
    "KEY_INSERT": 61,
    "KEY_HOME": 62,
    "KEY_END": 63,
    "KEY_PAGE_UP": 64,
    "KEY_PAGE_DOWN": 65,
    "KEY_CAPSLOCK": 66,
  }
  if key in named:
    return named[key]
  if key.startswith("KEY_NUMPAD_"):
    digit = int(key.removeprefix("KEY_NUMPAD_"))
    if 0 <= digit <= 9:
      return 67 + digit
  raise ValueError(f"unsupported key name: {key}")


def _normalized_axis_to_1024_bin(value: int, reference: int) -> int:
  if reference <= 0:
    raise ValueError("cursor reference size must be positive")
  clamped = max(0, min(int(reference), int(value)))
  return max(0, min(1023, int(round(clamped * 1023 / reference))))


def _relative_delta_to_1024_bin(value: int) -> int:
  return max(0, min(1023, int(value) + 512))


def _resolve_action_space(session: Mapping[str, Any], override: str | None) -> str:
  if override is not None:
    return _validate_action_space(override)
  training = session.get("training", {})
  if not isinstance(training, Mapping):
    return "absolute_pointer"
  return _validate_action_space(str(training.get("action_space", "absolute_pointer")))


def _validate_action_space(value: str) -> str:
  if value not in ACTION_SPACES:
    raise ValueError(f"action_space must be one of {ACTION_SPACES}, got {value!r}")
  return value


def _segment_for_step(segments: Sequence[Mapping[str, Any]], step_index: int) -> dict[str, Any] | None:
  for segment in segments:
    start = int(segment.get("start_step", 0))
    end = segment.get("end_step", None)
    if end is None:
      continue
    if start <= step_index < int(end):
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
    return {"mode": "empty", "source": "frame_override", "text": ""}
  text = str(override.get("text", "")).strip()
  if not text:
    return {"mode": "empty", "source": "frame_override", "text": ""}
  return {"mode": "text", "source": "frame_override", "text": text}


def _resolved_assistant_intent(
  *,
  intent_segment: Mapping[str, Any] | None,
  frame_intent_override: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
  if frame_intent_override is not None:
    if str(frame_intent_override.get("mode", "text")) == "empty":
      return None
    return {
      "mode": "text",
      "source": "frame_override",
      "text": str(frame_intent_override.get("text", "")),
    }
  if intent_segment is None:
    return None
  text = str(intent_segment.get("text", "")).strip()
  if not text:
    return None
  output = {
    "mode": "text",
    "source": "intent_segment",
    "text": text,
  }
  if "intent_id" in intent_segment:
    output["intent_id"] = str(intent_segment["intent_id"])
  return output


def _training_validity_for_step(session: Mapping[str, Any], step_index: int) -> dict[str, Any]:
  index = int(step_index)
  overrides = session.get("frame_training_overrides", {})
  override = overrides.get(str(index)) if isinstance(overrides, Mapping) else None
  if isinstance(override, Mapping):
    mode = _validate_training_mode(str(override.get("mode", "include")))
    return {
      "mode": mode,
      "source": "frame_override",
      "exclude_from_loss": mode == "exclude",
      "keep_in_context": True,
      "reason": str(override.get("reason", "")),
      "notes": str(override.get("notes", "")),
    }
  for segment in reversed(tuple(session.get("training_segments", ()))):
    if not isinstance(segment, Mapping):
      continue
    start = int(segment.get("start_step", 0))
    end = int(segment.get("end_step", 0))
    if start <= index < end:
      mode = _validate_training_mode(str(segment.get("mode", "include")))
      return {
        "mode": mode,
        "source": "segment",
        "exclude_from_loss": mode == "exclude",
        "keep_in_context": True,
        "reason": str(segment.get("reason", "")),
        "notes": str(segment.get("notes", "")),
      }
  return {
    "mode": "include",
    "source": "default",
    "exclude_from_loss": False,
    "keep_in_context": True,
    "reason": "",
    "notes": "",
  }


def _validate_training_mode(value: str) -> str:
  if value not in {"include", "exclude"}:
    return "include"
  return value


def _validate_task_token_ids(task_token_ids: Sequence[int]) -> tuple[int, ...]:
  if not task_token_ids:
    raise ValueError("task_token_ids cannot be empty")
  output = []
  for token_id in task_token_ids:
    if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
      raise ValueError("task_token_ids must be non-negative integers")
    output.append(int(token_id))
  return tuple(output)


def _native_current_image_metadata(frame: Mapping[str, Any]) -> dict[str, Any]:
  width = _positive_int(frame.get("width"), "frame.width")
  height = _positive_int(frame.get("height"), "frame.height")
  grid_h, grid_w = _qwen_grid_hw(height=height, width=width)
  image_token_count = int(grid_h * grid_w // 4)
  return {
    "path": str(frame["path"]),
    "image_token_id": QWEN_NATIVE_IMAGE_TOKEN_ID,
    "image_token_count": image_token_count,
    "image_grid_thw": [1, grid_h, grid_w],
    "source_format": str(frame.get("format", "png")),
  }


def _qwen_grid_hw(*, height: int, width: int, patch_size: int = 16, merge_size: int = 2) -> tuple[int, int]:
  resized_height, resized_width = qwen_smart_resize(
    height,
    width,
    factor=patch_size * merge_size,
  )
  return resized_height // patch_size, resized_width // patch_size


def _positive_int(value: Any, name: str) -> int:
  if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
    raise ValueError(f"{name} must be a positive integer")
  return int(value)
