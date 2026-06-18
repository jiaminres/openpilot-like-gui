from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import inf
from typing import Any

from guipilot.actions.adapter import GuiActionControlPlan, GuiActionTokenController
from guipilot.actions.parser import (
  ABS_X_END,
  ABS_X_START,
  ABS_Y_END,
  ABS_Y_START,
  DT_MS_BY_ID,
  DX_END,
  DX_START,
  DY_END,
  DY_START,
  GUI_ACTION_BEGIN,
  GUI_ACTION_END,
  GUI_ACTION_STEP_BEGIN,
  GUI_ACTION_STEP_END,
  GUI_EXEC_CANCEL,
  GUI_EXEC_COMMIT,
  GUI_EXEC_PAUSE,
  GUI_EXEC_RESUME,
  GUI_KEYS_BEGIN,
  GUI_KEYS_END,
  GUI_KEYS_NONE,
  GUI_MOUSE_BUTTONS_BEGIN,
  GUI_MOUSE_BUTTONS_END,
  GUI_MOUSE_BUTTONS_NONE,
  GUI_NOOP,
  GUI_RELEASE_ALL,
  KEY_END,
  KEY_START,
  MODE_BY_ID,
  MOUSE_BUTTON_BY_ID,
  WHEEL_X_END,
  WHEEL_X_START,
  WHEEL_Y_END,
  WHEEL_Y_START,
)


LogitLike = Mapping[int | str, float] | Sequence[float] | Any
GuiActionLogitsProvider = Callable[["GuiActionLogitsRequest"], LogitLike]


@dataclass(frozen=True, slots=True)
class GuiActionDecodeConfig:
  max_steps: int = 1
  max_keys_per_step: int = 4
  max_mouse_buttons_per_step: int = 2
  stop_on_cancel_or_pause: bool = True
  pre_action_token_ids: tuple[int, ...] = ()

  def validate(self) -> None:
    if self.max_steps <= 0:
      raise ValueError("max_steps must be positive")
    if self.max_keys_per_step < 0:
      raise ValueError("max_keys_per_step cannot be negative")
    if self.max_mouse_buttons_per_step < 0:
      raise ValueError("max_mouse_buttons_per_step cannot be negative")
    pre_action = tuple(_validate_token_id(token_id, f"pre_action_token_ids[{index}]") for index, token_id in enumerate(self.pre_action_token_ids))
    if GUI_ACTION_BEGIN in pre_action or GUI_ACTION_END in pre_action:
      raise ValueError("pre_action_token_ids cannot contain GUI action begin/end tokens")


@dataclass(frozen=True, slots=True)
class GuiActionDecodeTrace:
  state: str
  selected_token_id: int
  selected_token_offset: int
  allowed_count: int
  forced: bool = False


@dataclass(frozen=True, slots=True)
class GuiActionLogitsRequest:
  state: str
  prefix_token_ids: tuple[int, ...]
  allowed_token_ids: tuple[int, ...]

  @property
  def allowed_token_offsets(self) -> tuple[int, ...]:
    return tuple(_token_offset(token_id) for token_id in self.allowed_token_ids)


@dataclass(frozen=True, slots=True)
class GuiActionDecodeResult:
  token_ids: tuple[int, ...]
  traces: tuple[GuiActionDecodeTrace, ...]
  control_plan: GuiActionControlPlan

  @property
  def token_offsets(self) -> tuple[int, ...]:
    from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID

    return tuple(token_id - GUI_BASE_TOKEN_ID for token_id in self.token_ids)


class GuiActionConstrainedDecoder:
  def __init__(self, config: GuiActionDecodeConfig | None = None, controller: GuiActionTokenController | None = None):
    self.config = config or GuiActionDecodeConfig()
    self.config.validate()
    self.controller = controller or GuiActionTokenController()

  def decode(self, logits_by_position: Sequence[LogitLike]) -> GuiActionDecodeResult:
    cursor = _LogitCursor(logits_by_position)
    return self._decode_with_cursor(cursor, token_ids=_pre_action_token_ids(self.config))

  def decode_from_provider(self, logits_provider: GuiActionLogitsProvider) -> GuiActionDecodeResult:
    token_ids = _pre_action_token_ids(self.config)
    cursor = _ProviderLogitCursor(logits_provider, prefix_token_ids=lambda: tuple(token_ids))
    return self._decode_with_cursor(cursor, token_ids=token_ids)

  def _decode_with_cursor(self, cursor, token_ids: list[int] | None = None) -> GuiActionDecodeResult:
    token_ids = token_ids if token_ids is not None else []
    token_ids.append(GUI_ACTION_BEGIN)
    traces: list[GuiActionDecodeTrace] = [
      _forced_trace("action_begin", GUI_ACTION_BEGIN),
    ]

    for step_index in range(self.config.max_steps):
      token_ids.append(GUI_ACTION_STEP_BEGIN)
      traces.append(_forced_trace(f"step_{step_index}.begin", GUI_ACTION_STEP_BEGIN))

      dt_token = cursor.pick(f"step_{step_index}.dt", DT_MS_BY_ID)
      token_ids.append(dt_token.selected_token_id)
      traces.append(dt_token)

      mode_or_operation = cursor.pick(
        f"step_{step_index}.mode_or_operation",
        tuple(MODE_BY_ID) + (GUI_NOOP, GUI_RELEASE_ALL, GUI_EXEC_RESUME),
      )
      token_ids.append(mode_or_operation.selected_token_id)
      traces.append(mode_or_operation)

      if mode_or_operation.selected_token_id in (GUI_NOOP, GUI_RELEASE_ALL, GUI_EXEC_RESUME):
        exec_token = cursor.pick(f"step_{step_index}.exec", _EXEC_TOKENS)
        token_ids.append(exec_token.selected_token_id)
        traces.append(exec_token)
      else:
        mode = MODE_BY_ID[mode_or_operation.selected_token_id]
        _decode_keys(cursor, token_ids, traces, self.config, step_index)
        _decode_mouse_buttons(cursor, token_ids, traces, self.config, step_index)
        _decode_motion(cursor, token_ids, traces, mode, step_index)
        exec_token = cursor.pick(f"step_{step_index}.exec", _EXEC_TOKENS)
        token_ids.append(exec_token.selected_token_id)
        traces.append(exec_token)

      token_ids.append(GUI_ACTION_STEP_END)
      traces.append(_forced_trace(f"step_{step_index}.end", GUI_ACTION_STEP_END))
      if self.config.stop_on_cancel_or_pause and exec_token.selected_token_id in (GUI_EXEC_CANCEL, GUI_EXEC_PAUSE):
        break

    token_ids.append(GUI_ACTION_END)
    traces.append(_forced_trace("action_end", GUI_ACTION_END))
    control_plan = self.controller.plan_tokens(_action_block_token_ids(token_ids), strict=True, require_commit=True)
    return GuiActionDecodeResult(token_ids=tuple(token_ids), traces=tuple(traces), control_plan=control_plan)


def decode_gui_action_logits(
  logits_by_position: Sequence[LogitLike],
  config: GuiActionDecodeConfig | None = None,
  controller: GuiActionTokenController | None = None,
) -> GuiActionDecodeResult:
  return GuiActionConstrainedDecoder(config=config, controller=controller).decode(logits_by_position)


def decode_gui_action_from_provider(
  logits_provider: GuiActionLogitsProvider,
  config: GuiActionDecodeConfig | None = None,
  controller: GuiActionTokenController | None = None,
) -> GuiActionDecodeResult:
  return GuiActionConstrainedDecoder(config=config, controller=controller).decode_from_provider(logits_provider)


_EXEC_TOKENS = (GUI_EXEC_COMMIT, GUI_EXEC_CANCEL, GUI_EXEC_PAUSE)


class _LogitCursor:
  def __init__(self, logits_by_position: Sequence[LogitLike]):
    self.logits_by_position = logits_by_position
    self.index = 0

  def pick(self, state: str, allowed_token_ids: Mapping[int, object] | Sequence[int]) -> GuiActionDecodeTrace:
    if self.index >= len(self.logits_by_position):
      raise ValueError(f"Not enough logits to decode {state}")
    logits = self.logits_by_position[self.index]
    self.index += 1
    allowed = tuple(int(token_id) for token_id in allowed_token_ids)
    if not allowed:
      raise ValueError(f"{state}: allowed token set is empty")
    selected = max(allowed, key=lambda token_id: _score_token(logits, token_id))
    return GuiActionDecodeTrace(
      state=state,
      selected_token_id=selected,
      selected_token_offset=_token_offset(selected),
      allowed_count=len(allowed),
    )


class _ProviderLogitCursor:
  def __init__(self, logits_provider: GuiActionLogitsProvider, *, prefix_token_ids: Callable[[], tuple[int, ...]]):
    self.logits_provider = logits_provider
    self.prefix_token_ids = prefix_token_ids

  def pick(self, state: str, allowed_token_ids: Mapping[int, object] | Sequence[int]) -> GuiActionDecodeTrace:
    allowed = tuple(int(token_id) for token_id in allowed_token_ids)
    if not allowed:
      raise ValueError(f"{state}: allowed token set is empty")
    logits = self.logits_provider(
      GuiActionLogitsRequest(
        state=state,
        prefix_token_ids=self.prefix_token_ids(),
        allowed_token_ids=allowed,
      )
    )
    selected = max(allowed, key=lambda token_id: _score_token(logits, token_id))
    return GuiActionDecodeTrace(
      state=state,
      selected_token_id=selected,
      selected_token_offset=_token_offset(selected),
      allowed_count=len(allowed),
    )


def _decode_keys(
  cursor: _LogitCursor,
  token_ids: list[int],
  traces: list[GuiActionDecodeTrace],
  config: GuiActionDecodeConfig,
  step_index: int,
) -> None:
  open_or_none = cursor.pick(f"step_{step_index}.keys.open_or_none", (GUI_KEYS_NONE, GUI_KEYS_BEGIN))
  token_ids.append(open_or_none.selected_token_id)
  traces.append(open_or_none)
  if open_or_none.selected_token_id == GUI_KEYS_NONE:
    return

  selected_keys: set[int] = set()
  for key_index in range(config.max_keys_per_step):
    allowed = tuple(token_id for token_id in range(KEY_START, KEY_END + 1) if token_id not in selected_keys) + (GUI_KEYS_END,)
    key_token = cursor.pick(f"step_{step_index}.keys.item_{key_index}", allowed)
    token_ids.append(key_token.selected_token_id)
    traces.append(key_token)
    if key_token.selected_token_id == GUI_KEYS_END:
      return
    selected_keys.add(key_token.selected_token_id)

  token_ids.append(GUI_KEYS_END)
  traces.append(_forced_trace(f"step_{step_index}.keys.forced_end", GUI_KEYS_END))


def _decode_mouse_buttons(
  cursor: _LogitCursor,
  token_ids: list[int],
  traces: list[GuiActionDecodeTrace],
  config: GuiActionDecodeConfig,
  step_index: int,
) -> None:
  open_or_none = cursor.pick(f"step_{step_index}.mouse.open_or_none", (GUI_MOUSE_BUTTONS_NONE, GUI_MOUSE_BUTTONS_BEGIN))
  token_ids.append(open_or_none.selected_token_id)
  traces.append(open_or_none)
  if open_or_none.selected_token_id == GUI_MOUSE_BUTTONS_NONE:
    return

  selected_buttons: set[int] = set()
  for button_index in range(config.max_mouse_buttons_per_step):
    allowed = tuple(token_id for token_id in MOUSE_BUTTON_BY_ID if token_id not in selected_buttons) + (GUI_MOUSE_BUTTONS_END,)
    button_token = cursor.pick(f"step_{step_index}.mouse.item_{button_index}", allowed)
    token_ids.append(button_token.selected_token_id)
    traces.append(button_token)
    if button_token.selected_token_id == GUI_MOUSE_BUTTONS_END:
      return
    selected_buttons.add(button_token.selected_token_id)

  token_ids.append(GUI_MOUSE_BUTTONS_END)
  traces.append(_forced_trace(f"step_{step_index}.mouse.forced_end", GUI_MOUSE_BUTTONS_END))


def _decode_motion(
  cursor: _LogitCursor,
  token_ids: list[int],
  traces: list[GuiActionDecodeTrace],
  mode: str,
  step_index: int,
) -> None:
  if mode == "absolute_pointer":
    _append_pick(cursor, token_ids, traces, f"step_{step_index}.abs_x", range(ABS_X_START, ABS_X_END + 1))
    _append_pick(cursor, token_ids, traces, f"step_{step_index}.abs_y", range(ABS_Y_START, ABS_Y_END + 1))
  elif mode == "relative_mouse":
    _append_pick(cursor, token_ids, traces, f"step_{step_index}.dx", range(DX_START, DX_END + 1))
    _append_pick(cursor, token_ids, traces, f"step_{step_index}.dy", range(DY_START, DY_END + 1))
  elif mode == "wheel":
    _append_pick(cursor, token_ids, traces, f"step_{step_index}.wheel_x", range(WHEEL_X_START, WHEEL_X_END + 1))
    _append_pick(cursor, token_ids, traces, f"step_{step_index}.wheel_y", range(WHEEL_Y_START, WHEEL_Y_END + 1))
  elif mode == "idle":
    return
  else:
    raise ValueError(f"Unsupported GUI action mode: {mode}")


def _append_pick(
  cursor: _LogitCursor,
  token_ids: list[int],
  traces: list[GuiActionDecodeTrace],
  state: str,
  allowed_token_ids: Sequence[int],
) -> None:
  token = cursor.pick(state, allowed_token_ids)
  token_ids.append(token.selected_token_id)
  traces.append(token)


def _score_token(logits: LogitLike, token_id: int) -> float:
  if isinstance(logits, Mapping):
    value = logits.get(token_id, logits.get(str(token_id), -inf))
  else:
    value = logits[token_id]
  if hasattr(value, "item"):
    value = value.item()
  return float(value)


def _pre_action_token_ids(config: GuiActionDecodeConfig) -> list[int]:
  return [int(token_id) for token_id in config.pre_action_token_ids]


def _action_block_token_ids(token_ids: Sequence[int]) -> tuple[int, ...]:
  try:
    start = tuple(token_ids).index(GUI_ACTION_BEGIN)
  except ValueError as exc:
    raise ValueError("decoded action is missing GUI action begin token") from exc
  return tuple(int(token_id) for token_id in token_ids[start:])


def _validate_token_id(token_id: object, name: str) -> int:
  if isinstance(token_id, bool) or not isinstance(token_id, int):
    raise ValueError(f"{name} must be an integer token id")
  if token_id < 0:
    raise ValueError(f"{name} cannot be negative")
  return int(token_id)


def _forced_trace(state: str, token_id: int) -> GuiActionDecodeTrace:
  return GuiActionDecodeTrace(
    state=state,
    selected_token_id=token_id,
    selected_token_offset=_token_offset(token_id),
    allowed_count=1,
    forced=True,
  )


def _token_offset(token_id: int) -> int:
  from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID

  return token_id - GUI_BASE_TOKEN_ID
