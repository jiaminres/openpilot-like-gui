from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import inf, isfinite
from typing import Any

from guipilot.actions.adapter import GuiActionTokenController
from guipilot.actions.control import GuiControl
from guipilot.models.gui_tokens import (
  ABS_X_END,
  ABS_X_START,
  ABS_Y_END,
  ABS_Y_START,
  DT_MS_BY_ID,
  DX_END,
  DX_START,
  DY_END,
  DY_START,
  GUI_ACTION_STEP_BEGIN,
  GUI_ACTION_STEP_END,
  KEY_END,
  KEY_START,
  MODE_BY_ID,
  MOUSE_BUTTON_BY_ID,
  QWEN_IM_END_TOKEN_ID,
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
  # Production plans stop at im_end; max_steps is a cap, not a fixed count.
  stop_at_message_end: bool = False

  # max_keys_per_step 限制单个 step 最多采样多少个键盘按键 token。
  max_keys_per_step: int = 4

  # max_mouse_buttons_per_step 限制单个 step 最多采样多少个鼠标按键 token。
  max_mouse_buttons_per_step: int = 2

  # pre_action_token_ids 放在第一个 step 前，当前通常用于 <intention></intention> 前缀。
  pre_action_token_ids: tuple[int, ...] = ()

  def validate(self) -> None:
    # 至少要允许一个 step，否则无法生成可执行 action。
    if self.max_steps <= 0:
      raise ValueError("max_steps must be positive")
    if type(self.stop_at_message_end) is not bool:
      raise TypeError("stop_at_message_end must be a boolean")

    # 键盘和鼠标按钮上限可以为 0，表示禁止生成该类状态 token。
    if self.max_keys_per_step < 0:
      raise ValueError("max_keys_per_step cannot be negative")
    if self.max_mouse_buttons_per_step < 0:
      raise ValueError("max_mouse_buttons_per_step cannot be negative")

    # pre_action 只允许普通前缀 token，不允许提前写入 step 边界。
    pre_action = tuple(
      _validate_token_id(token_id, f"pre_action_token_ids[{index}]")
      for index, token_id in enumerate(self.pre_action_token_ids)
    )
    if GUI_ACTION_STEP_BEGIN in pre_action or GUI_ACTION_STEP_END in pre_action:
      raise ValueError("pre_action_token_ids cannot contain GUI action step boundary tokens")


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
  # token_ids 是完整生成结果，包含可选 pre_action 和 step-only action token。
  token_ids: tuple[int, ...]

  # traces 保存每个位置的选择记录。
  traces: tuple[GuiActionDecodeTrace, ...]

  # controls 是 step token 解析后得到的可执行控制序列。
  controls: tuple[GuiControl, ...]

  @property
  def token_offsets(self) -> tuple[int, ...]:
    # 延迟 import 避免模块加载时产生不必要依赖。
    from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID

    # 返回全部 token 相对 GUI_BASE_TOKEN_ID 的 offset。
    return tuple(token_id - GUI_BASE_TOKEN_ID for token_id in self.token_ids)


class GuiActionConstrainedDecoder:
  def __init__(self, config: GuiActionDecodeConfig | None = None, controller: GuiActionTokenController | None = None):
    # config 控制最大 step 数和可选键鼠状态长度。
    self.config = config or GuiActionDecodeConfig()
    self.config.validate()

    # controller 负责把最终 token 序列转换成可执行控制计划。
    self.controller = controller or GuiActionTokenController()

  def decode(self, logits_by_position: Sequence[LogitLike]) -> GuiActionDecodeResult:
    # 离线模式：调用方已经准备好每个可选位置的 logits。
    cursor = _LogitCursor(logits_by_position)
    return self._decode_with_cursor(cursor, token_ids=_pre_action_token_ids(self.config))

  def decode_from_provider(self, logits_provider: GuiActionLogitsProvider) -> GuiActionDecodeResult:
    # provider 模式：每次 pick 都根据当前 prefix 请求模型输出下一 token logits。
    token_ids = _pre_action_token_ids(self.config)
    cursor = _ProviderLogitCursor(logits_provider, prefix_token_ids=lambda: tuple(token_ids))
    return self._decode_with_cursor(cursor, token_ids=token_ids)

  def _decode_with_cursor(self, cursor, token_ids: list[int] | None = None) -> GuiActionDecodeResult:
    # token_ids 可以预先带 intention 等前缀；没有则从空列表开始。
    token_ids = token_ids if token_ids is not None else []

    # action_start 记录第一个 step 的位置，control_plan 只消费 step token，不消费 pre_action。
    action_start = len(token_ids)

    # 按 step 逐段受限解码。
    traces: list[GuiActionDecodeTrace] = []
    next_begin_trace = None
    for step_index in range(self.config.max_steps):
      # 每个 step 以 step_begin 强制开始。
      token_ids.append(GUI_ACTION_STEP_BEGIN)
      traces.append(next_begin_trace or _forced_trace(f"step_{step_index}.begin", GUI_ACTION_STEP_BEGIN))

      # 第一个可选位置是 dt bucket。
      dt_token = cursor.pick(f"step_{step_index}.dt", DT_MS_BY_ID)
      token_ids.append(dt_token.selected_token_id)
      traces.append(dt_token)

      # step 内部稀疏生成：模型直接选择 mode/key/mouse button/step_end。
      _decode_sparse_step_items(cursor, token_ids, traces, self.config, step_index)
      if self.config.stop_at_message_end:
        continuation = cursor.pick(
          f"step_{step_index}.continuation", (GUI_ACTION_STEP_BEGIN, QWEN_IM_END_TOKEN_ID),
        )
        if continuation.selected_token_id == QWEN_IM_END_TOKEN_ID:
          traces.append(continuation)
          token_ids.append(QWEN_IM_END_TOKEN_ID)
          break
        if step_index + 1 >= self.config.max_steps:
          raise ValueError("Action trajectory exceeded max_steps before message end")
        next_begin_trace = replace(continuation, state=f"step_{step_index + 1}.begin")

    # 控制器只解析 step-only action 片段；DecodeResult 不继续传播仅供解析调试使用的 Plan。
    action_ids = tuple(token_ids[action_start:])
    if action_ids and action_ids[-1] == QWEN_IM_END_TOKEN_ID:
      action_ids = action_ids[:-1]
    control_plan = self.controller.plan_tokens(action_ids, strict=True)

    # 返回完整 token、trace 和可执行控制序列。
    return GuiActionDecodeResult(
      token_ids=tuple(token_ids),
      traces=tuple(traces),
      controls=control_plan.controls,
    )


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
  # provider 入口：边生成边请求模型下一个位置 logits。
  return GuiActionConstrainedDecoder(config=config, controller=controller).decode_from_provider(logits_provider)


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
    selected = _select_finite_allowed_token(logits, allowed, state)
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
    selected = _select_finite_allowed_token(logits, allowed, state)
    return GuiActionDecodeTrace(
      state=state,
      selected_token_id=selected,
      selected_token_offset=_token_offset(selected),
      allowed_count=len(allowed),
    )


def _decode_sparse_step_items(
  cursor: _LogitCursor,
  token_ids: list[int],
  traces: list[GuiActionDecodeTrace],
  config: GuiActionDecodeConfig,
  step_index: int,
) -> None:
  # selected_keys/selected_buttons 防止同一 step 重复输出同一个保持态 token。
  selected_keys: set[int] = set()
  selected_buttons: set[int] = set()

  # motion_seen 保证每个 step 最多只有一组坐标或滚轮动作。
  motion_seen = False

  # max_items 给可选内容一个硬上限；到达上限仍未选择 step_end 时由解码器强制闭合。
  max_items = 1 + config.max_keys_per_step + config.max_mouse_buttons_per_step + 1
  for item_index in range(max_items):
    allowed = _allowed_sparse_step_tokens(
      motion_seen=motion_seen,
      selected_keys=selected_keys,
      selected_buttons=selected_buttons,
      config=config,
    )
    item = cursor.pick(f"step_{step_index}.item_{item_index}", allowed)
    token_ids.append(item.selected_token_id)
    traces.append(item)

    # step_end 是模型选择的停止符，选择后当前 step 立即完成。
    if item.selected_token_id == GUI_ACTION_STEP_END:
      return

    if item.selected_token_id in MODE_BY_ID:
      # mode 后必须紧跟该空间语义需要的两个坐标/滚轮 token。
      mode = MODE_BY_ID[item.selected_token_id]
      _decode_motion(cursor, token_ids, traces, mode, step_index)
      motion_seen = True
    elif KEY_START <= item.selected_token_id <= KEY_END:
      # 记录已选 key，后续 allowed set 会排除它。
      selected_keys.add(item.selected_token_id)
    elif item.selected_token_id in MOUSE_BUTTON_BY_ID:
      # 记录已选 mouse button，后续 allowed set 会排除它。
      selected_buttons.add(item.selected_token_id)

  # 达到上限仍未闭合时强制插入 step_end，保证 token 结构完整。
  token_ids.append(GUI_ACTION_STEP_END)
  traces.append(_forced_trace(f"step_{step_index}.forced_end", GUI_ACTION_STEP_END))


def _allowed_sparse_step_tokens(
  *,
  motion_seen: bool,
  selected_keys: set[int],
  selected_buttons: set[int],
  config: GuiActionDecodeConfig,
) -> tuple[int, ...]:
  # mode 只在当前 step 尚未出现运动 token 时允许。
  modes = () if motion_seen else tuple(MODE_BY_ID)

  # key token 直接表达当前按下状态，不再需要 keys_begin/keys_end/none。
  keys = (
    tuple(token_id for token_id in range(KEY_START, KEY_END + 1) if token_id not in selected_keys)
    if len(selected_keys) < config.max_keys_per_step
    else ()
  )

  # 鼠标按键 token 同样直接出现，不再需要 mouse_buttons_begin/end/none。
  buttons = (
    tuple(token_id for token_id in MOUSE_BUTTON_BY_ID if token_id not in selected_buttons)
    if len(selected_buttons) < config.max_mouse_buttons_per_step
    else ()
  )

  # step_end 始终允许，模型可用它表示本 step 内容已经结束。
  return modes + keys + buttons + (GUI_ACTION_STEP_END,)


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


def _select_finite_allowed_token(logits: LogitLike, allowed: tuple[int, ...], state: str) -> int:
  scored = tuple((token_id, _score_token(logits, token_id)) for token_id in allowed)
  finite = tuple(item for item in scored if isfinite(item[1]))
  if not finite:
    raise ValueError(f"{state}: logits contain no finite allowed token score")
  return max(finite, key=lambda item: item[1])[0]


def _pre_action_token_ids(config: GuiActionDecodeConfig) -> list[int]:
  # 返回可变 list，后续解码会继续 append step token。
  return [int(token_id) for token_id in config.pre_action_token_ids]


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
