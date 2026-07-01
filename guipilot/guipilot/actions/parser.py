from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from guipilot.models.gui_tokens import (
  GUI_ABS_X_OFFSET_START,
  GUI_ABS_Y_OFFSET_START,
  GUI_ACTION_STEP_BEGIN_OFFSET,
  GUI_ACTION_STEP_END_OFFSET,
  GUI_BASE_TOKEN_ID,
  GUI_DT_OFFSET_START,
  GUI_DX_OFFSET_START,
  GUI_DY_OFFSET_START,
  GUI_KEY_OFFSET_START,
  GUI_MODE_OFFSET_START,
  GUI_MOUSE_BUTTON_OFFSET_START,
  GUI_TOKEN_COUNT,
  GUI_WHEEL_X_OFFSET_START,
  GUI_WHEEL_Y_OFFSET_START,
  gui_token_id,
)


class GuiActionParseError(ValueError):
  # strict=True 时，token 协议错误统一抛这个异常，方便调用方区分解析失败。
  pass


# step begin/end 是当前 action 序列唯一结构边界；没有额外 action begin/end 包裹层。
GUI_ACTION_STEP_BEGIN = gui_token_id(GUI_ACTION_STEP_BEGIN_OFFSET)
GUI_ACTION_STEP_END = gui_token_id(GUI_ACTION_STEP_END_OFFSET)

# mode token 只在坐标或滚轮变化时出现；没有 mode 表示本 step 只等待或更新键鼠保持态。
MODE_BY_ID = {
  gui_token_id(GUI_MODE_OFFSET_START): "absolute_pointer",
  gui_token_id(GUI_MODE_OFFSET_START + 1): "relative_mouse",
  gui_token_id(GUI_MODE_OFFSET_START + 2): "wheel",
}

# dt token 把动作间隔离散为固定毫秒 bucket，用于表示两个 step 之间的停留时间。
DT_MS_BY_ID = {
  gui_token_id(GUI_DT_OFFSET_START): 8,
  gui_token_id(GUI_DT_OFFSET_START + 1): 16,
  gui_token_id(GUI_DT_OFFSET_START + 2): 25,
  gui_token_id(GUI_DT_OFFSET_START + 3): 33,
  gui_token_id(GUI_DT_OFFSET_START + 4): 50,
  gui_token_id(GUI_DT_OFFSET_START + 5): 67,
  gui_token_id(GUI_DT_OFFSET_START + 6): 100,
  gui_token_id(GUI_DT_OFFSET_START + 7): 150,
  gui_token_id(GUI_DT_OFFSET_START + 8): 200,
  gui_token_id(GUI_DT_OFFSET_START + 9): 300,
  gui_token_id(GUI_DT_OFFSET_START + 10): 500,
}

# 鼠标按钮 token 到执行层按钮名的映射。
MOUSE_BUTTON_BY_ID = {
  gui_token_id(GUI_MOUSE_BUTTON_OFFSET_START): "left",
  gui_token_id(GUI_MOUSE_BUTTON_OFFSET_START + 1): "right",
  gui_token_id(GUI_MOUSE_BUTTON_OFFSET_START + 2): "middle",
  gui_token_id(GUI_MOUSE_BUTTON_OFFSET_START + 3): "x1",
  gui_token_id(GUI_MOUSE_BUTTON_OFFSET_START + 4): "x2",
}

# 键盘 token 范围：token_id - KEY_START 得到内部键位编号。
KEY_START = gui_token_id(GUI_KEY_OFFSET_START)
KEY_END = gui_token_id(GUI_KEY_OFFSET_START + 127)

# 绝对坐标 token 范围：x/y 各 1024 桶，对应归一化屏幕坐标 [0, 1]。
ABS_X_START = gui_token_id(GUI_ABS_X_OFFSET_START)
ABS_X_END = gui_token_id(GUI_ABS_X_OFFSET_START + 1023)
ABS_Y_START = gui_token_id(GUI_ABS_Y_OFFSET_START)
ABS_Y_END = gui_token_id(GUI_ABS_Y_OFFSET_START + 1023)

# 相对鼠标位移 token 范围：dx/dy 各 1024 桶，中心桶 512 表示 0 位移。
DX_START = gui_token_id(GUI_DX_OFFSET_START)
DX_END = gui_token_id(GUI_DX_OFFSET_START + 1023)
DY_START = gui_token_id(GUI_DY_OFFSET_START)
DY_END = gui_token_id(GUI_DY_OFFSET_START + 1023)

# 滚轮 token 范围：x/y 各覆盖 -32..32。
WHEEL_X_START = gui_token_id(GUI_WHEEL_X_OFFSET_START)
WHEEL_X_END = gui_token_id(GUI_WHEEL_X_OFFSET_START + 64)
WHEEL_Y_START = gui_token_id(GUI_WHEEL_Y_OFFSET_START)
WHEEL_Y_END = gui_token_id(GUI_WHEEL_Y_OFFSET_START + 64)


@dataclass(frozen=True, slots=True)
class GuiActionStep:
  # dt_ms 是本 step 与前一状态之间的时间间隔；None 表示 token 中未显式给出。
  dt_ms: int | None = None

  # mode 是动作空间语义，例如 absolute_pointer、relative_mouse 或 wheel。
  mode: str | None = None

  # key_down_ids 保存当前 step 中处于按下状态的键位编号。
  key_down_ids: tuple[int, ...] = ()

  # mouse_buttons_down 保存当前 step 中处于按下状态的鼠标按钮名。
  mouse_buttons_down: tuple[str, ...] = ()

  # abs_x_bin/abs_y_bin 是 1024 桶绝对坐标。
  abs_x_bin: int | None = None
  abs_y_bin: int | None = None

  # dx_bin/dy_bin 是 1024 桶相对位移，中心 512 表示 0。
  dx_bin: int | None = None
  dy_bin: int | None = None

  # wheel_x/wheel_y 是离散滚轮值，范围通常是 -32..32。
  wheel_x: int = 0
  wheel_y: int = 0

  @property
  def abs_x_norm(self) -> float | None:
    # 绝对 x 桶归一化到 [0, 1]，供执行层映射到屏幕像素。
    return None if self.abs_x_bin is None else self.abs_x_bin / 1023.0

  @property
  def abs_y_norm(self) -> float | None:
    # 绝对 y 桶归一化到 [0, 1]。
    return None if self.abs_y_bin is None else self.abs_y_bin / 1023.0

  @property
  def dx_units(self) -> int | None:
    # 相对 dx 桶还原为以 0 为中心的整数位移。
    return None if self.dx_bin is None else self.dx_bin - 512

  @property
  def dy_units(self) -> int | None:
    # 相对 dy 桶还原为以 0 为中心的整数位移。
    return None if self.dy_bin is None else self.dy_bin - 512


@dataclass(frozen=True, slots=True)
class GuiActionParse:
  # steps 是解析出的动作 step 序列。
  steps: tuple[GuiActionStep, ...]

  # strict=False 时，协议问题记录到 warnings 而不是抛异常。
  warnings: tuple[str, ...] = ()


@dataclass(slots=True)
class _StepBuilder:
  # _StepBuilder 是可变中间态，解析完成后再 build 成不可变 GuiActionStep。
  dt_ms: int | None = None
  mode: str | None = None

  # list 形态便于解析时追加；build 时会去重并转成 tuple。
  key_down_ids: list[int] | None = None
  mouse_buttons_down: list[str] | None = None

  # 以下字段与 GuiActionStep 一一对应。
  abs_x_bin: int | None = None
  abs_y_bin: int | None = None
  dx_bin: int | None = None
  dy_bin: int | None = None
  wheel_x: int | None = None
  wheel_y: int | None = None

  def build(self) -> GuiActionStep:
    # key_down_ids 使用 sorted(set(...))，保证重复键位只保留一次且顺序稳定。
    return GuiActionStep(
      dt_ms=self.dt_ms,
      mode=self.mode,
      key_down_ids=tuple(sorted(set(self.key_down_ids or []))),
      mouse_buttons_down=tuple(dict.fromkeys(self.mouse_buttons_down or ())),
      abs_x_bin=self.abs_x_bin,
      abs_y_bin=self.abs_y_bin,
      dx_bin=self.dx_bin,
      dy_bin=self.dy_bin,
      wheel_x=0 if self.wheel_x is None else self.wheel_x,
      wheel_y=0 if self.wheel_y is None else self.wheel_y,
    )


def parse_gui_action_tokens(
  token_ids: Iterable[int],
  *,
  strict: bool = True,
) -> GuiActionParse:
  # token_ids 可能来自 tensor/list/生成器，先转成 int list 便于游标解析。
  ids = [int(token_id) for token_id in token_ids]

  # index 是当前读取位置，steps/warnings 收集解析结果和非 strict 警告。
  index = 0
  steps: list[GuiActionStep] = []
  warnings: list[str] = []

  # 外层循环按 <action_step_begin> ... <action_step_end> 逐段解析。
  while index < len(ids):
    token_id = ids[index]

    # 每个真实 step 必须以 GUI_ACTION_STEP_BEGIN 开始。
    if token_id != GUI_ACTION_STEP_BEGIN:
      _handle_problem(strict, warnings, f"Expected action step begin, got token {token_id}")
      index += 1
      continue

    # 收集当前 step 内部 token，直到 step_end。
    step_tokens: list[int] = []
    index += 1
    while index < len(ids) and ids[index] != GUI_ACTION_STEP_END:
      step_tokens.append(ids[index])
      index += 1

    # 输入耗尽仍未遇到 step_end，说明 step 未闭合。
    if index >= len(ids):
      _handle_problem(strict, warnings, "Unterminated action step")
    else:
      # 正常消费 step_end。
      index += 1

    # 解析 step 内容 token。
    steps.append(_parse_step(step_tokens, strict=strict, warnings=warnings))

  # 返回不可变解析结果。
  return GuiActionParse(steps=tuple(steps), warnings=tuple(warnings))


def _parse_step(token_ids: list[int], *, strict: bool, warnings: list[str]) -> GuiActionStep:
  # builder 保存本 step 的可变解析状态。
  builder = _StepBuilder()

  for token_id in token_ids:
    # 以下分支按 token 所在范围写入 builder 字段。
    if token_id in DT_MS_BY_ID:
      builder.dt_ms = _set_once(builder.dt_ms, DT_MS_BY_ID[token_id], "dt", strict, warnings)
    elif token_id in MODE_BY_ID:
      builder.mode = _set_once(builder.mode, MODE_BY_ID[token_id], "mode", strict, warnings)
    elif KEY_START <= token_id <= KEY_END:
      if builder.key_down_ids is None:
        builder.key_down_ids = []
      builder.key_down_ids.append(token_id - KEY_START)
    elif token_id in MOUSE_BUTTON_BY_ID:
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
      builder.wheel_x = _set_once(builder.wheel_x, token_id - WHEEL_X_START - 32, "wheel_x", strict, warnings)
    elif WHEEL_Y_START <= token_id <= WHEEL_Y_END:
      builder.wheel_y = _set_once(builder.wheel_y, token_id - WHEEL_Y_START - 32, "wheel_y", strict, warnings)
    else:
      # 未知 token 由 strict 决定抛错或记录 warning。
      _handle_problem(strict, warnings, f"Unsupported token in action step: {token_id}")

  # mode 与坐标 token 必须匹配；没有坐标变化时 mode 可以缺省。
  _validate_motion_fields(builder, strict=strict, warnings=warnings)

  # 构造不可变 step。
  return builder.build()


def _validate_motion_fields(builder: _StepBuilder, *, strict: bool, warnings: list[str]) -> None:
  # 坐标或滚轮 token 出现时，必须显式给出对应 mode，避免执行层猜测语义。
  has_abs = builder.abs_x_bin is not None or builder.abs_y_bin is not None
  has_rel = builder.dx_bin is not None or builder.dy_bin is not None
  has_wheel = builder.wheel_x is not None or builder.wheel_y is not None

  if builder.mode is None:
    if has_abs or has_rel or has_wheel:
      _handle_problem(strict, warnings, "Motion tokens require an explicit mode token")
    return

  if builder.mode == "absolute_pointer":
    if builder.abs_x_bin is None or builder.abs_y_bin is None:
      _handle_problem(strict, warnings, "absolute_pointer step requires abs_x and abs_y")
    if has_rel or has_wheel:
      _handle_problem(strict, warnings, "absolute_pointer step cannot contain relative or wheel tokens")
  elif builder.mode == "relative_mouse":
    if builder.dx_bin is None or builder.dy_bin is None:
      _handle_problem(strict, warnings, "relative_mouse step requires dx and dy")
    if has_abs or has_wheel:
      _handle_problem(strict, warnings, "relative_mouse step cannot contain absolute or wheel tokens")
  elif builder.mode == "wheel":
    if builder.wheel_x is None or builder.wheel_y is None:
      _handle_problem(strict, warnings, "wheel step requires wheel_x and wheel_y")
    if has_abs or has_rel:
      _handle_problem(strict, warnings, "wheel step cannot contain pointer motion tokens")


def _set_once(current, value, name: str, strict: bool, warnings: list[str]):
  # 同一字段重复出现时，按最新值覆盖；strict=True 会直接报错。
  if current is not None:
    _handle_problem(strict, warnings, f"Duplicate {name}; using latest value")
  return value


def _handle_problem(strict: bool, warnings: list[str], message: str) -> None:
  # strict 模式用于训练/执行前校验，非 strict 模式用于尽量解析并返回 warning。
  if strict:
    raise GuiActionParseError(message)
  warnings.append(message)


def is_gui_token_id(token_id: int) -> bool:
  # GUI token id 必须落在统一扩展词表区间内。
  return GUI_BASE_TOKEN_ID <= token_id < GUI_BASE_TOKEN_ID + GUI_TOKEN_COUNT
