from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID, GUI_TOKEN_COUNT, gui_token_id


class GuiActionParseError(ValueError):
  pass


GUI_CONTEXT_BEGIN = gui_token_id(0)
GUI_ACTION_BEGIN = gui_token_id(11)
GUI_ACTION_END = gui_token_id(12)
GUI_KEYS_BEGIN = gui_token_id(13)
GUI_KEYS_END = gui_token_id(14)
GUI_KEYS_NONE = gui_token_id(15)
GUI_MOUSE_BUTTONS_BEGIN = gui_token_id(16)
GUI_MOUSE_BUTTONS_END = gui_token_id(17)
GUI_MOUSE_BUTTONS_NONE = gui_token_id(18)
GUI_NOOP = gui_token_id(19)
GUI_RELEASE_ALL = gui_token_id(20)
GUI_EXEC_COMMIT = gui_token_id(21)
GUI_EXEC_CANCEL = gui_token_id(22)
GUI_EXEC_PAUSE = gui_token_id(23)
GUI_EXEC_RESUME = gui_token_id(24)
GUI_ACTION_STEP_BEGIN = gui_token_id(27)
GUI_ACTION_STEP_END = gui_token_id(28)

MODE_BY_ID = {
  gui_token_id(32): "idle",
  gui_token_id(33): "absolute_pointer",
  gui_token_id(34): "relative_mouse",
  gui_token_id(35): "wheel",
}

DT_MS_BY_ID = {
  gui_token_id(4395): 8,
  gui_token_id(4396): 16,
  gui_token_id(4397): 25,
  gui_token_id(4398): 33,
  gui_token_id(4399): 50,
  gui_token_id(4400): 67,
  gui_token_id(4401): 100,
  gui_token_id(4402): 150,
  gui_token_id(4403): 200,
  gui_token_id(4404): 300,
  gui_token_id(4405): 500,
}

MOUSE_BUTTON_BY_ID = {
  gui_token_id(164): "left",
  gui_token_id(165): "right",
  gui_token_id(166): "middle",
  gui_token_id(167): "x1",
  gui_token_id(168): "x2",
}

KEY_START = gui_token_id(36)
KEY_END = gui_token_id(163)
ABS_X_START = gui_token_id(169)
ABS_X_END = gui_token_id(1192)
ABS_Y_START = gui_token_id(1193)
ABS_Y_END = gui_token_id(2216)
DX_START = gui_token_id(2217)
DX_END = gui_token_id(3240)
DY_START = gui_token_id(3241)
DY_END = gui_token_id(4264)
WHEEL_X_START = gui_token_id(4265)
WHEEL_X_END = gui_token_id(4329)
WHEEL_Y_START = gui_token_id(4330)
WHEEL_Y_END = gui_token_id(4394)


@dataclass(frozen=True, slots=True)
class GuiActionStep:
  dt_ms: int | None = None
  mode: str | None = None
  key_down_ids: tuple[int, ...] = ()
  mouse_buttons_down: tuple[str, ...] = ()
  abs_x_bin: int | None = None
  abs_y_bin: int | None = None
  dx_bin: int | None = None
  dy_bin: int | None = None
  wheel_x: int = 0
  wheel_y: int = 0
  commit: bool = False
  cancel: bool = False
  pause: bool = False
  resume: bool = False
  noop: bool = False
  release_all: bool = False

  @property
  def abs_x_norm(self) -> float | None:
    return None if self.abs_x_bin is None else self.abs_x_bin / 1023.0

  @property
  def abs_y_norm(self) -> float | None:
    return None if self.abs_y_bin is None else self.abs_y_bin / 1023.0

  @property
  def dx_units(self) -> int | None:
    return None if self.dx_bin is None else self.dx_bin - 512

  @property
  def dy_units(self) -> int | None:
    return None if self.dy_bin is None else self.dy_bin - 512


@dataclass(frozen=True, slots=True)
class GuiActionParse:
  steps: tuple[GuiActionStep, ...]
  stopped_by_action_end: bool
  warnings: tuple[str, ...] = ()


@dataclass(slots=True)
class _StepBuilder:
  dt_ms: int | None = None
  mode: str | None = None
  key_down_ids: list[int] | None = None
  mouse_buttons_down: list[str] | None = None
  abs_x_bin: int | None = None
  abs_y_bin: int | None = None
  dx_bin: int | None = None
  dy_bin: int | None = None
  wheel_x: int = 0
  wheel_y: int = 0
  commit: bool = False
  cancel: bool = False
  pause: bool = False
  resume: bool = False
  noop: bool = False
  release_all: bool = False

  def build(self) -> GuiActionStep:
    return GuiActionStep(
      dt_ms=self.dt_ms,
      mode=self.mode,
      key_down_ids=tuple(sorted(set(self.key_down_ids or []))),
      mouse_buttons_down=tuple(dict.fromkeys(self.mouse_buttons_down or ())),
      abs_x_bin=self.abs_x_bin,
      abs_y_bin=self.abs_y_bin,
      dx_bin=self.dx_bin,
      dy_bin=self.dy_bin,
      wheel_x=self.wheel_x,
      wheel_y=self.wheel_y,
      commit=self.commit,
      cancel=self.cancel,
      pause=self.pause,
      resume=self.resume,
      noop=self.noop,
      release_all=self.release_all,
    )


def parse_gui_action_tokens(
  token_ids: Iterable[int],
  *,
  strict: bool = True,
  require_commit: bool = False,
) -> GuiActionParse:
  ids = [int(token_id) for token_id in token_ids]
  index = 0
  steps: list[GuiActionStep] = []
  warnings: list[str] = []
  stopped_by_action_end = False

  while index < len(ids):
    token_id = ids[index]
    if token_id == GUI_ACTION_BEGIN:
      index += 1
      continue
    if token_id == GUI_ACTION_END:
      stopped_by_action_end = True
      break
    if token_id != GUI_ACTION_STEP_BEGIN:
      _handle_problem(strict, warnings, f"Expected action step begin, got token {token_id}")
      index += 1
      continue

    step_tokens: list[int] = []
    index += 1
    while index < len(ids) and ids[index] not in (GUI_ACTION_STEP_END, GUI_ACTION_END):
      step_tokens.append(ids[index])
      index += 1

    if index >= len(ids):
      _handle_problem(strict, warnings, "Unterminated action step")
    elif ids[index] == GUI_ACTION_END:
      stopped_by_action_end = True
    else:
      index += 1

    step = _parse_step(step_tokens, strict=strict, warnings=warnings)
    if require_commit and not (step.commit or step.cancel or step.pause):
      _handle_problem(strict, warnings, "Action step has no commit/cancel/pause token")
    steps.append(step)

    if stopped_by_action_end:
      break

  return GuiActionParse(steps=tuple(steps), stopped_by_action_end=stopped_by_action_end, warnings=tuple(warnings))


def _parse_step(token_ids: list[int], *, strict: bool, warnings: list[str]) -> GuiActionStep:
  builder = _StepBuilder()
  block: str | None = None

  for token_id in token_ids:
    if token_id == GUI_KEYS_BEGIN:
      block = "keys"
      builder.key_down_ids = []
      continue
    if token_id == GUI_KEYS_END:
      if block != "keys":
        _handle_problem(strict, warnings, "keys_end without keys_begin")
      block = None
      continue
    if token_id == GUI_KEYS_NONE:
      builder.key_down_ids = []
      continue

    if token_id == GUI_MOUSE_BUTTONS_BEGIN:
      block = "mouse_buttons"
      builder.mouse_buttons_down = []
      continue
    if token_id == GUI_MOUSE_BUTTONS_END:
      if block != "mouse_buttons":
        _handle_problem(strict, warnings, "mouse_buttons_end without mouse_buttons_begin")
      block = None
      continue
    if token_id == GUI_MOUSE_BUTTONS_NONE:
      builder.mouse_buttons_down = []
      continue

    if token_id in DT_MS_BY_ID:
      builder.dt_ms = _set_once(builder.dt_ms, DT_MS_BY_ID[token_id], "dt", strict, warnings)
    elif token_id in MODE_BY_ID:
      builder.mode = _set_once(builder.mode, MODE_BY_ID[token_id], "mode", strict, warnings)
    elif KEY_START <= token_id <= KEY_END:
      if block != "keys":
        _handle_problem(strict, warnings, f"key token outside key block: {token_id}")
      if builder.key_down_ids is None:
        builder.key_down_ids = []
      builder.key_down_ids.append(token_id - KEY_START)
    elif token_id in MOUSE_BUTTON_BY_ID:
      if block != "mouse_buttons":
        _handle_problem(strict, warnings, f"mouse button token outside mouse block: {token_id}")
      if builder.mouse_buttons_down is None:
        builder.mouse_buttons_down = []
      builder.mouse_buttons_down.append(MOUSE_BUTTON_BY_ID[token_id])
    elif ABS_X_START <= token_id <= ABS_X_END:
      builder.abs_x_bin = _set_once(builder.abs_x_bin, token_id - ABS_X_START, "abs_x", strict, warnings)
    elif ABS_Y_START <= token_id <= ABS_Y_END:
      builder.abs_y_bin = _set_once(builder.abs_y_bin, token_id - ABS_Y_START, "abs_y", strict, warnings)
    elif DX_START <= token_id <= DX_END:
      builder.dx_bin = _set_once(builder.dx_bin, token_id - DX_START, "dx", strict, warnings)
    elif DY_START <= token_id <= DY_END:
      builder.dy_bin = _set_once(builder.dy_bin, token_id - DY_START, "dy", strict, warnings)
    elif WHEEL_X_START <= token_id <= WHEEL_X_END:
      builder.wheel_x = _set_once(builder.wheel_x if builder.wheel_x else None, token_id - WHEEL_X_START - 32, "wheel_x", strict, warnings) or 0
    elif WHEEL_Y_START <= token_id <= WHEEL_Y_END:
      builder.wheel_y = _set_once(builder.wheel_y if builder.wheel_y else None, token_id - WHEEL_Y_START - 32, "wheel_y", strict, warnings) or 0
    elif token_id == GUI_EXEC_COMMIT:
      builder.commit = True
    elif token_id == GUI_EXEC_CANCEL:
      builder.cancel = True
    elif token_id == GUI_EXEC_PAUSE:
      builder.pause = True
    elif token_id == GUI_EXEC_RESUME:
      builder.resume = True
    elif token_id == GUI_NOOP:
      builder.noop = True
    elif token_id == GUI_RELEASE_ALL:
      builder.release_all = True
    else:
      _handle_problem(strict, warnings, f"Unsupported token in action step: {token_id}")

  if block is not None:
    _handle_problem(strict, warnings, f"Unclosed action block: {block}")

  return builder.build()


def _set_once(current, value, name: str, strict: bool, warnings: list[str]):
  if current is not None:
    _handle_problem(strict, warnings, f"Duplicate {name}; using latest value")
  return value


def _handle_problem(strict: bool, warnings: list[str], message: str) -> None:
  if strict:
    raise GuiActionParseError(message)
  warnings.append(message)


def is_gui_token_id(token_id: int) -> bool:
  return GUI_BASE_TOKEN_ID <= token_id < GUI_BASE_TOKEN_ID + GUI_TOKEN_COUNT
