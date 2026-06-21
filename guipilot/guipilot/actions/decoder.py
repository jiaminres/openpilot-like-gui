from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import inf
from typing import Any

# adapter 把解析后的 action step 转成执行层控制计划。
from guipilot.actions.adapter import GuiActionControlPlan, GuiActionTokenController

# parser 中定义了 GUI action token 协议、范围和固定结构 token。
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


# LogitLike 兼容三类输入：稀疏 dict、完整 logits 序列，以及 torch/numpy 这类可按 token_id 索引的对象。
LogitLike = Mapping[int | str, float] | Sequence[float] | Any

# provider 模式下，解码器每需要一个 token 就调用一次模型或外部 logits 提供器。
GuiActionLogitsProvider = Callable[["GuiActionLogitsRequest"], LogitLike]


@dataclass(frozen=True, slots=True)
class GuiActionDecodeConfig:
  # max_steps 限制一次 assistant 输出最多包含多少个 GUI action step。
  max_steps: int = 1

  # max_keys_per_step 限制单个 step 最多采样多少个键盘按键 token。
  max_keys_per_step: int = 4

  # max_mouse_buttons_per_step 限制单个 step 最多采样多少个鼠标按钮 token。
  max_mouse_buttons_per_step: int = 2

  # stop_on_cancel_or_pause=True 时，模型输出 cancel/pause 后立即结束后续 step。
  stop_on_cancel_or_pause: bool = True

  # pre_action_token_ids 放在 action_begin 前，当前通常用于 <intention></intention> 前缀。
  pre_action_token_ids: tuple[int, ...] = ()

  def validate(self) -> None:
    # 至少要允许一个 step，否则无法生成可执行 action。
    if self.max_steps <= 0:
      raise ValueError("max_steps must be positive")

    # 键盘和鼠标按钮上限可以为 0，表示强制不生成该列表内容。
    if self.max_keys_per_step < 0:
      raise ValueError("max_keys_per_step cannot be negative")
    if self.max_mouse_buttons_per_step < 0:
      raise ValueError("max_mouse_buttons_per_step cannot be negative")

    # pre_action 只允许普通前置 token，不允许包含 action block 自身边界。
    pre_action = tuple(_validate_token_id(token_id, f"pre_action_token_ids[{index}]") for index, token_id in enumerate(self.pre_action_token_ids))
    if GUI_ACTION_BEGIN in pre_action or GUI_ACTION_END in pre_action:
      raise ValueError("pre_action_token_ids cannot contain GUI action begin/end tokens")


@dataclass(frozen=True, slots=True)
class GuiActionDecodeTrace:
  # state 是解码状态名，方便 debug 哪一步选择了哪个 token。
  state: str

  # selected_token_id 是最终选择的 token id。
  selected_token_id: int

  # selected_token_offset 是相对 GUI_BASE_TOKEN_ID 的 offset，方便人工查看。
  selected_token_offset: int

  # allowed_count 是该状态下允许候选 token 数。
  allowed_count: int

  # forced=True 表示该 token 不是模型选择，而是结构协议强制插入。
  forced: bool = False


@dataclass(frozen=True, slots=True)
class GuiActionLogitsRequest:
  # state 标识当前请求哪个解码位置的 logits。
  state: str

  # prefix_token_ids 是模型目前已经看到/生成的 token 前缀。
  prefix_token_ids: tuple[int, ...]

  # allowed_token_ids 是本状态允许模型竞争的 token 集。
  allowed_token_ids: tuple[int, ...]

  @property
  def allowed_token_offsets(self) -> tuple[int, ...]:
    # offset 视图用于日志和调试，不改变真实 token id。
    return tuple(_token_offset(token_id) for token_id in self.allowed_token_ids)


@dataclass(frozen=True, slots=True)
class GuiActionDecodeResult:
  # token_ids 是完整生成结果，包含 pre_action、action_begin/end 和所有 step token。
  token_ids: tuple[int, ...]

  # traces 保存每个位置的选择记录。
  traces: tuple[GuiActionDecodeTrace, ...]

  # control_plan 是把 action block 解析后得到的执行计划。
  control_plan: GuiActionControlPlan

  @property
  def token_offsets(self) -> tuple[int, ...]:
    # 延迟 import 避免模块加载时产生不必要依赖。
    from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID

    # 返回全部 token 相对 GUI_BASE_TOKEN_ID 的 offset。
    return tuple(token_id - GUI_BASE_TOKEN_ID for token_id in self.token_ids)


class GuiActionConstrainedDecoder:
  def __init__(self, config: GuiActionDecodeConfig | None = None, controller: GuiActionTokenController | None = None):
    # config 控制最大 step 数和子块长度限制。
    self.config = config or GuiActionDecodeConfig()
    self.config.validate()

    # controller 负责把最终 token 序列转换成可执行控制计划。
    self.controller = controller or GuiActionTokenController()

  def decode(self, logits_by_position: Sequence[LogitLike]) -> GuiActionDecodeResult:
    # 离线模式：调用方已经准备好每个可选位置的 logits。
    cursor = _LogitCursor(logits_by_position)

    # pre_action_token_ids 会在 action_begin 之前写入。
    return self._decode_with_cursor(cursor, token_ids=_pre_action_token_ids(self.config))

  def decode_from_provider(self, logits_provider: GuiActionLogitsProvider) -> GuiActionDecodeResult:
    # provider 模式：每次 pick 都根据当前 prefix 请求模型输出下一 token logits。
    token_ids = _pre_action_token_ids(self.config)
    cursor = _ProviderLogitCursor(logits_provider, prefix_token_ids=lambda: tuple(token_ids))
    return self._decode_with_cursor(cursor, token_ids=token_ids)

  def _decode_with_cursor(self, cursor, token_ids: list[int] | None = None) -> GuiActionDecodeResult:
    # token_ids 可以预先带 intention 等前缀；没有则从空列表开始。
    token_ids = token_ids if token_ids is not None else []

    # action_begin 是结构 token，强制插入。
    token_ids.append(GUI_ACTION_BEGIN)
    traces: list[GuiActionDecodeTrace] = [
      _forced_trace("action_begin", GUI_ACTION_BEGIN),
    ]

    # 按 step 逐段受限解码。
    for step_index in range(self.config.max_steps):
      # 每个 step 以 step_begin 强制开始。
      token_ids.append(GUI_ACTION_STEP_BEGIN)
      traces.append(_forced_trace(f"step_{step_index}.begin", GUI_ACTION_STEP_BEGIN))

      # 第一个可选位置是 dt bucket。
      dt_token = cursor.pick(f"step_{step_index}.dt", DT_MS_BY_ID)
      token_ids.append(dt_token.selected_token_id)
      traces.append(dt_token)

      # 第二个可选位置可以是 mode，也可以是 noop/release_all/resume 这类不需要坐标的操作。
      mode_or_operation = cursor.pick(
        f"step_{step_index}.mode_or_operation",
        tuple(MODE_BY_ID) + (GUI_NOOP, GUI_RELEASE_ALL, GUI_EXEC_RESUME),
      )
      token_ids.append(mode_or_operation.selected_token_id)
      traces.append(mode_or_operation)

      # noop/release_all/resume 不需要 keys/mouse/motion 子块，直接选择执行控制 token。
      if mode_or_operation.selected_token_id in (GUI_NOOP, GUI_RELEASE_ALL, GUI_EXEC_RESUME):
        exec_token = cursor.pick(f"step_{step_index}.exec", _EXEC_TOKENS)
        token_ids.append(exec_token.selected_token_id)
        traces.append(exec_token)
      else:
        # 普通 mode 需要继续解码 keys、mouse buttons、motion 和 exec token。
        mode = MODE_BY_ID[mode_or_operation.selected_token_id]
        _decode_keys(cursor, token_ids, traces, self.config, step_index)
        _decode_mouse_buttons(cursor, token_ids, traces, self.config, step_index)
        _decode_motion(cursor, token_ids, traces, mode, step_index)
        exec_token = cursor.pick(f"step_{step_index}.exec", _EXEC_TOKENS)
        token_ids.append(exec_token.selected_token_id)
        traces.append(exec_token)

      # step_end 是结构 token，强制插入。
      token_ids.append(GUI_ACTION_STEP_END)
      traces.append(_forced_trace(f"step_{step_index}.end", GUI_ACTION_STEP_END))

      # cancel/pause 后通常不应继续生成后续 step。
      if self.config.stop_on_cancel_or_pause and exec_token.selected_token_id in (GUI_EXEC_CANCEL, GUI_EXEC_PAUSE):
        break

    # action_end 是完整 action block 的结束 token。
    token_ids.append(GUI_ACTION_END)
    traces.append(_forced_trace("action_end", GUI_ACTION_END))

    # 只把 action_begin 之后的 block 交给 controller 解析和安全约束。
    control_plan = self.controller.plan_tokens(_action_block_token_ids(token_ids), strict=True, require_commit=True)

    # 返回完整 token、trace 和执行计划。
    return GuiActionDecodeResult(token_ids=tuple(token_ids), traces=tuple(traces), control_plan=control_plan)


def decode_gui_action_logits(
  logits_by_position: Sequence[LogitLike],
  config: GuiActionDecodeConfig | None = None,
  controller: GuiActionTokenController | None = None,
) -> GuiActionDecodeResult:
  # 简单函数入口：用预先给出的 logits 序列完成受限解码。
  return GuiActionConstrainedDecoder(config=config, controller=controller).decode(logits_by_position)


def decode_gui_action_from_provider(
  logits_provider: GuiActionLogitsProvider,
  config: GuiActionDecodeConfig | None = None,
  controller: GuiActionTokenController | None = None,
) -> GuiActionDecodeResult:
  # provider 入口：边生成边请求模型下一位置 logits。
  return GuiActionConstrainedDecoder(config=config, controller=controller).decode_from_provider(logits_provider)


# exec token 只允许提交、取消或暂停；resume 是 mode_or_operation 级别的动作。
_EXEC_TOKENS = (GUI_EXEC_COMMIT, GUI_EXEC_CANCEL, GUI_EXEC_PAUSE)


class _LogitCursor:
  def __init__(self, logits_by_position: Sequence[LogitLike]):
    # logits_by_position 是离线模式下按解码位置排列的 logits。
    self.logits_by_position = logits_by_position

    # index 指向下一次 pick 应消费的位置。
    self.index = 0

  def pick(self, state: str, allowed_token_ids: Mapping[int, object] | Sequence[int]) -> GuiActionDecodeTrace:
    # 每个可选位置必须有一份 logits。
    if self.index >= len(self.logits_by_position):
      raise ValueError(f"Not enough logits to decode {state}")

    # 取当前 logits 并推进游标。
    logits = self.logits_by_position[self.index]
    self.index += 1

    # allowed_token_ids 可能是 dict，取 key 作为候选 token。
    allowed = tuple(int(token_id) for token_id in allowed_token_ids)
    if not allowed:
      raise ValueError(f"{state}: allowed token set is empty")

    # 在合法 token 集中按 score 取最大值。
    selected = max(allowed, key=lambda token_id: _score_token(logits, token_id))
    return GuiActionDecodeTrace(
      state=state,
      selected_token_id=selected,
      selected_token_offset=_token_offset(selected),
      allowed_count=len(allowed),
    )


class _ProviderLogitCursor:
  def __init__(self, logits_provider: GuiActionLogitsProvider, *, prefix_token_ids: Callable[[], tuple[int, ...]]):
    # logits_provider 根据当前 prefix 和 allowed set 返回下一 token logits。
    self.logits_provider = logits_provider

    # prefix_token_ids 是闭包，确保 provider 请求时拿到最新已生成前缀。
    self.prefix_token_ids = prefix_token_ids

  def pick(self, state: str, allowed_token_ids: Mapping[int, object] | Sequence[int]) -> GuiActionDecodeTrace:
    # provider 模式同样先规范化 allowed set。
    allowed = tuple(int(token_id) for token_id in allowed_token_ids)
    if not allowed:
      raise ValueError(f"{state}: allowed token set is empty")

    # 构造请求，让模型知道当前 prefix 和本状态允许 token。
    logits = self.logits_provider(
      GuiActionLogitsRequest(
        state=state,
        prefix_token_ids=self.prefix_token_ids(),
        allowed_token_ids=allowed,
      )
    )

    # 只在 allowed token 中选择最大 logits。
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
  # 先让模型选择“无按键”还是打开 keys 子块。
  open_or_none = cursor.pick(f"step_{step_index}.keys.open_or_none", (GUI_KEYS_NONE, GUI_KEYS_BEGIN))
  token_ids.append(open_or_none.selected_token_id)
  traces.append(open_or_none)

  # 无按键时直接返回，不生成 keys_end。
  if open_or_none.selected_token_id == GUI_KEYS_NONE:
    return

  # selected_keys 用于防止同一步重复采样同一个 key token。
  selected_keys: set[int] = set()
  for key_index in range(config.max_keys_per_step):
    # 允许尚未选择过的 key token，或 keys_end 关闭子块。
    allowed = tuple(token_id for token_id in range(KEY_START, KEY_END + 1) if token_id not in selected_keys) + (GUI_KEYS_END,)
    key_token = cursor.pick(f"step_{step_index}.keys.item_{key_index}", allowed)
    token_ids.append(key_token.selected_token_id)
    traces.append(key_token)

    # 模型选择 keys_end 时正常结束 keys 子块。
    if key_token.selected_token_id == GUI_KEYS_END:
      return
    selected_keys.add(key_token.selected_token_id)

  # 达到上限仍未结束时，强制插入 keys_end，保证 token 结构闭合。
  token_ids.append(GUI_KEYS_END)
  traces.append(_forced_trace(f"step_{step_index}.keys.forced_end", GUI_KEYS_END))


def _decode_mouse_buttons(
  cursor: _LogitCursor,
  token_ids: list[int],
  traces: list[GuiActionDecodeTrace],
  config: GuiActionDecodeConfig,
  step_index: int,
) -> None:
  # 先让模型选择“无鼠标按钮”还是打开 mouse_buttons 子块。
  open_or_none = cursor.pick(f"step_{step_index}.mouse.open_or_none", (GUI_MOUSE_BUTTONS_NONE, GUI_MOUSE_BUTTONS_BEGIN))
  token_ids.append(open_or_none.selected_token_id)
  traces.append(open_or_none)

  # 无鼠标按钮时直接返回。
  if open_or_none.selected_token_id == GUI_MOUSE_BUTTONS_NONE:
    return

  # selected_buttons 用于防止同一步重复采样同一个鼠标按钮。
  selected_buttons: set[int] = set()
  for button_index in range(config.max_mouse_buttons_per_step):
    # 允许尚未选择过的鼠标按钮，或 mouse_buttons_end 关闭子块。
    allowed = tuple(token_id for token_id in MOUSE_BUTTON_BY_ID if token_id not in selected_buttons) + (GUI_MOUSE_BUTTONS_END,)
    button_token = cursor.pick(f"step_{step_index}.mouse.item_{button_index}", allowed)
    token_ids.append(button_token.selected_token_id)
    traces.append(button_token)

    # 模型选择 mouse_buttons_end 时正常结束鼠标按钮子块。
    if button_token.selected_token_id == GUI_MOUSE_BUTTONS_END:
      return
    selected_buttons.add(button_token.selected_token_id)

  # 达到上限仍未结束时，强制插入 mouse_buttons_end。
  token_ids.append(GUI_MOUSE_BUTTONS_END)
  traces.append(_forced_trace(f"step_{step_index}.mouse.forced_end", GUI_MOUSE_BUTTONS_END))


def _decode_motion(
  cursor: _LogitCursor,
  token_ids: list[int],
  traces: list[GuiActionDecodeTrace],
  mode: str,
  step_index: int,
) -> None:
  # absolute_pointer 需要 x/y 两个绝对坐标桶。
  if mode == "absolute_pointer":
    _append_pick(cursor, token_ids, traces, f"step_{step_index}.abs_x", range(ABS_X_START, ABS_X_END + 1))
    _append_pick(cursor, token_ids, traces, f"step_{step_index}.abs_y", range(ABS_Y_START, ABS_Y_END + 1))
  # relative_mouse 需要 dx/dy 两个相对位移桶。
  elif mode == "relative_mouse":
    _append_pick(cursor, token_ids, traces, f"step_{step_index}.dx", range(DX_START, DX_END + 1))
    _append_pick(cursor, token_ids, traces, f"step_{step_index}.dy", range(DY_START, DY_END + 1))
  # wheel 需要 x/y 两个滚轮值。
  elif mode == "wheel":
    _append_pick(cursor, token_ids, traces, f"step_{step_index}.wheel_x", range(WHEEL_X_START, WHEEL_X_END + 1))
    _append_pick(cursor, token_ids, traces, f"step_{step_index}.wheel_y", range(WHEEL_Y_START, WHEEL_Y_END + 1))
  # idle 不需要额外 motion token。
  elif mode == "idle":
    return
  else:
    # 未知 mode 说明 MODE_BY_ID 与解码逻辑不一致。
    raise ValueError(f"Unsupported GUI action mode: {mode}")


def _append_pick(
  cursor: _LogitCursor,
  token_ids: list[int],
  traces: list[GuiActionDecodeTrace],
  state: str,
  allowed_token_ids: Sequence[int],
) -> None:
  # pick 后同时写入 token_ids 和 traces，减少 motion 分支重复代码。
  token = cursor.pick(state, allowed_token_ids)
  token_ids.append(token.selected_token_id)
  traces.append(token)


def _score_token(logits: LogitLike, token_id: int) -> float:
  # 稀疏 dict 支持 int key 或 str key；缺失 token 视为 -inf。
  if isinstance(logits, Mapping):
    value = logits.get(token_id, logits.get(str(token_id), -inf))
  else:
    # dense logits 支持按 token id 直接索引。
    value = logits[token_id]

  # torch/numpy scalar 通过 item() 转成 Python 数字。
  if hasattr(value, "item"):
    value = value.item()
  return float(value)


def _pre_action_token_ids(config: GuiActionDecodeConfig) -> list[int]:
  # 返回可变 list，后续解码会继续 append action token。
  return [int(token_id) for token_id in config.pre_action_token_ids]


def _action_block_token_ids(token_ids: Sequence[int]) -> tuple[int, ...]:
  # controller 只需要从 action_begin 开始的 action block。
  try:
    start = tuple(token_ids).index(GUI_ACTION_BEGIN)
  except ValueError as exc:
    raise ValueError("decoded action is missing GUI action begin token") from exc

  # 返回 action_begin 到末尾的 token。
  return tuple(int(token_id) for token_id in token_ids[start:])


def _validate_token_id(token_id: object, name: str) -> int:
  # bool 是 int 子类，但不能作为 token id。
  if isinstance(token_id, bool) or not isinstance(token_id, int):
    raise ValueError(f"{name} must be an integer token id")

  # token id 不能为负。
  if token_id < 0:
    raise ValueError(f"{name} cannot be negative")
  return int(token_id)


def _forced_trace(state: str, token_id: int) -> GuiActionDecodeTrace:
  # forced trace 表示结构 token 由解码器插入，不来自模型 logits 选择。
  return GuiActionDecodeTrace(
    state=state,
    selected_token_id=token_id,
    selected_token_offset=_token_offset(token_id),
    allowed_count=1,
    forced=True,
  )


def _token_offset(token_id: int) -> int:
  # 延迟 import 避免 action decoder 初始化时直接加载 models 包。
  from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID

  # offset 便于人工对照 gui_tokens.py 的分段表。
  return token_id - GUI_BASE_TOKEN_ID
