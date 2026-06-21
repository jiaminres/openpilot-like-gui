from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

# GUI token 范围和 offset->id helper 来自统一词表定义，parser 只消费最终 token id。
from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID, GUI_TOKEN_COUNT, gui_token_id


class GuiActionParseError(ValueError):
  # strict=True 时，token 协议错误统一抛这个异常，方便调用方区分解析失败和其它 ValueError。
  pass


# 以下常量是结构 token 的固定 id，offset 必须与 gui_tokens.py 中 STRUCTURE_TOKENS 顺序一致。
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

# mode token 描述本 step 的动作空间：空闲、绝对鼠标、相对鼠标或滚轮。
MODE_BY_ID = {
  gui_token_id(32): "idle",
  gui_token_id(33): "absolute_pointer",
  gui_token_id(34): "relative_mouse",
  gui_token_id(35): "wheel",
}

# dt token 把动作间隔离散为固定毫秒 bucket，用于表示关键帧之间的停留时间。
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

# 鼠标按钮 token 到执行层按钮名的映射。
MOUSE_BUTTON_BY_ID = {
  gui_token_id(164): "left",
  gui_token_id(165): "right",
  gui_token_id(166): "middle",
  gui_token_id(167): "x1",
  gui_token_id(168): "x2",
}

# 键盘 token 范围：token_id - KEY_START 得到内部键位编号。
KEY_START = gui_token_id(36)
KEY_END = gui_token_id(163)

# 绝对坐标 token 范围：x/y 各 1024 桶，对应归一化屏幕坐标 [0, 1]。
ABS_X_START = gui_token_id(169)
ABS_X_END = gui_token_id(1192)
ABS_Y_START = gui_token_id(1193)
ABS_Y_END = gui_token_id(2216)

# 相对鼠标位移 token 范围：dx/dy 各 1024 桶，中心桶 512 表示 0 位移。
DX_START = gui_token_id(2217)
DX_END = gui_token_id(3240)
DY_START = gui_token_id(3241)
DY_END = gui_token_id(4264)

# 滚轮 token 范围：x/y 各覆盖 -32..32。
WHEEL_X_START = gui_token_id(4265)
WHEEL_X_END = gui_token_id(4329)
WHEEL_Y_START = gui_token_id(4330)
WHEEL_Y_END = gui_token_id(4394)


@dataclass(frozen=True, slots=True)
class GuiActionStep:
  # dt_ms 是本 step 与前一状态之间的时间间隔；None 表示 token 中未显式给出。
  dt_ms: int | None = None

  # mode 是动作空间语义，例如 absolute_pointer 或 relative_mouse。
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

  # 执行控制 token；commit/cancel/pause/resume 用于约束动作是否真正提交。
  commit: bool = False
  cancel: bool = False
  pause: bool = False
  resume: bool = False

  # noop 表示没有实际动作；release_all 表示释放所有键鼠状态。
  noop: bool = False
  release_all: bool = False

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

  # stopped_by_action_end 表示解析是否遇到 <|gui_action_end|> 正常结束。
  stopped_by_action_end: bool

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
  wheel_x: int = 0
  wheel_y: int = 0
  commit: bool = False
  cancel: bool = False
  pause: bool = False
  resume: bool = False
  noop: bool = False
  release_all: bool = False

  def build(self) -> GuiActionStep:
    # key_down_ids 使用 sorted(set(...))，保证同一步重复键位只保留一次且顺序稳定。
    return GuiActionStep(
      dt_ms=self.dt_ms,
      mode=self.mode,
      key_down_ids=tuple(sorted(set(self.key_down_ids or []))),
      # mouse_buttons_down 用 dict.fromkeys 去重并保留首次出现顺序。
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
  # token_ids 可能来自 tensor/list/生成器，先转成 int list 便于游标解析。
  ids = [int(token_id) for token_id in token_ids]

  # index 是当前读取位置，steps/warnings 收集解析结果和非 strict 警告。
  index = 0
  steps: list[GuiActionStep] = []
  warnings: list[str] = []

  # stopped_by_action_end 记录是否看到动作结束 token。
  stopped_by_action_end = False

  # 外层循环按 <action_step_begin> ... <action_step_end> 逐段解析。
  while index < len(ids):
    token_id = ids[index]

    # action_begin 只是动作序列边界，遇到后继续读下一 token。
    if token_id == GUI_ACTION_BEGIN:
      index += 1
      continue

    # action_end 表示完整动作输出结束。
    if token_id == GUI_ACTION_END:
      stopped_by_action_end = True
      break

    # 每个真实 step 必须以 GUI_ACTION_STEP_BEGIN 开始。
    if token_id != GUI_ACTION_STEP_BEGIN:
      _handle_problem(strict, warnings, f"Expected action step begin, got token {token_id}")
      index += 1
      continue

    # 收集当前 step 内部 token，直到 step_end 或 action_end。
    step_tokens: list[int] = []
    index += 1
    while index < len(ids) and ids[index] not in (GUI_ACTION_STEP_END, GUI_ACTION_END):
      step_tokens.append(ids[index])
      index += 1

    # 输入耗尽仍未遇到结束 token，说明 step 未闭合。
    if index >= len(ids):
      _handle_problem(strict, warnings, "Unterminated action step")
    elif ids[index] == GUI_ACTION_END:
      # 允许 action_end 直接结束当前 step，同时停止外层解析。
      stopped_by_action_end = True
    else:
      # 正常消费 step_end。
      index += 1

    # 解析 step 内容 token。
    step = _parse_step(step_tokens, strict=strict, warnings=warnings)

    # require_commit 用于执行/评测场景，要求 step 必须显式 commit/cancel/pause。
    if require_commit and not (step.commit or step.cancel or step.pause):
      _handle_problem(strict, warnings, "Action step has no commit/cancel/pause token")
    steps.append(step)

    # 如果当前 step 被 action_end 终止，整个动作序列也结束。
    if stopped_by_action_end:
      break

  # 返回不可变解析结果。
  return GuiActionParse(steps=tuple(steps), stopped_by_action_end=stopped_by_action_end, warnings=tuple(warnings))


def _parse_step(token_ids: list[int], *, strict: bool, warnings: list[str]) -> GuiActionStep:
  # builder 保存本 step 的可变解析状态。
  builder = _StepBuilder()

  # block 表示当前是否位于 keys 或 mouse_buttons 子块内。
  block: str | None = None

  for token_id in token_ids:
    # keys_begin 开始收集键盘按下列表。
    if token_id == GUI_KEYS_BEGIN:
      block = "keys"
      builder.key_down_ids = []
      continue

    # keys_end 关闭键盘块。
    if token_id == GUI_KEYS_END:
      if block != "keys":
        _handle_problem(strict, warnings, "keys_end without keys_begin")
      block = None
      continue

    # keys_none 显式声明没有键盘按下。
    if token_id == GUI_KEYS_NONE:
      builder.key_down_ids = []
      continue

    # mouse_buttons_begin 开始收集鼠标按钮按下列表。
    if token_id == GUI_MOUSE_BUTTONS_BEGIN:
      block = "mouse_buttons"
      builder.mouse_buttons_down = []
      continue

    # mouse_buttons_end 关闭鼠标按钮块。
    if token_id == GUI_MOUSE_BUTTONS_END:
      if block != "mouse_buttons":
        _handle_problem(strict, warnings, "mouse_buttons_end without mouse_buttons_begin")
      block = None
      continue

    # mouse_buttons_none 显式声明没有鼠标按钮按下。
    if token_id == GUI_MOUSE_BUTTONS_NONE:
      builder.mouse_buttons_down = []
      continue

    # 以下分支按 token 所在范围写入 builder 字段。
    if token_id in DT_MS_BY_ID:
      builder.dt_ms = _set_once(builder.dt_ms, DT_MS_BY_ID[token_id], "dt", strict, warnings)
    elif token_id in MODE_BY_ID:
      builder.mode = _set_once(builder.mode, MODE_BY_ID[token_id], "mode", strict, warnings)
    elif KEY_START <= token_id <= KEY_END:
      # key token 必须出现在 keys 子块内部。
      if block != "keys":
        _handle_problem(strict, warnings, f"key token outside key block: {token_id}")
      if builder.key_down_ids is None:
        builder.key_down_ids = []
      builder.key_down_ids.append(token_id - KEY_START)
    elif token_id in MOUSE_BUTTON_BY_ID:
      # 鼠标按钮 token 必须出现在 mouse_buttons 子块内部。
      if block != "mouse_buttons":
        _handle_problem(strict, warnings, f"mouse button token outside mouse block: {token_id}")
      if builder.mouse_buttons_down is None:
        builder.mouse_buttons_down = []
      builder.mouse_buttons_down.append(MOUSE_BUTTON_BY_ID[token_id])
    elif ABS_X_START <= token_id <= ABS_X_END:
      # 绝对 x 桶：token_id - ABS_X_START。
      builder.abs_x_bin = _set_once(builder.abs_x_bin, token_id - ABS_X_START, "abs_x", strict, warnings)
    elif ABS_Y_START <= token_id <= ABS_Y_END:
      # 绝对 y 桶：token_id - ABS_Y_START。
      builder.abs_y_bin = _set_once(builder.abs_y_bin, token_id - ABS_Y_START, "abs_y", strict, warnings)
    elif DX_START <= token_id <= DX_END:
      # 相对 dx 桶：token_id - DX_START，后续通过 dx_units 减 512。
      builder.dx_bin = _set_once(builder.dx_bin, token_id - DX_START, "dx", strict, warnings)
    elif DY_START <= token_id <= DY_END:
      # 相对 dy 桶：token_id - DY_START，后续通过 dy_units 减 512。
      builder.dy_bin = _set_once(builder.dy_bin, token_id - DY_START, "dy", strict, warnings)
    elif WHEEL_X_START <= token_id <= WHEEL_X_END:
      # 滚轮 x 直接还原为 -32..32；0 是默认值，因此重复检测时用 None 表示尚未设置。
      builder.wheel_x = _set_once(builder.wheel_x if builder.wheel_x else None, token_id - WHEEL_X_START - 32, "wheel_x", strict, warnings) or 0
    elif WHEEL_Y_START <= token_id <= WHEEL_Y_END:
      # 滚轮 y 直接还原为 -32..32。
      builder.wheel_y = _set_once(builder.wheel_y if builder.wheel_y else None, token_id - WHEEL_Y_START - 32, "wheel_y", strict, warnings) or 0
    elif token_id == GUI_EXEC_COMMIT:
      # commit 表示该 step 可以提交给执行器。
      builder.commit = True
    elif token_id == GUI_EXEC_CANCEL:
      # cancel 表示取消当前执行。
      builder.cancel = True
    elif token_id == GUI_EXEC_PAUSE:
      # pause 表示暂停执行循环。
      builder.pause = True
    elif token_id == GUI_EXEC_RESUME:
      # resume 表示恢复执行循环。
      builder.resume = True
    elif token_id == GUI_NOOP:
      # noop 表示本 step 无实际动作。
      builder.noop = True
    elif token_id == GUI_RELEASE_ALL:
      # release_all 表示释放全部键盘和鼠标按钮状态。
      builder.release_all = True
    else:
      # 未知 token 由 strict 决定抛错或记录 warning。
      _handle_problem(strict, warnings, f"Unsupported token in action step: {token_id}")

  # 子块未闭合说明 token 序列结构错误。
  if block is not None:
    _handle_problem(strict, warnings, f"Unclosed action block: {block}")

  # 构造不可变 step。
  return builder.build()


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
