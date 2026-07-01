from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

# parser 负责把 GUI action token 序列解析为结构化 step。
from guipilot.actions.parser import GuiActionParse, GuiActionStep, parse_gui_action_tokens

# GuiControl 是执行层消费的统一控制结构，ActionMode 描述执行模式。
from guipilot.common.datatypes import ActionMode, GuiControl

# NativeActionGuard 负责执行前的安全裁剪，例如限制鼠标位移和滚轮幅度。
from guipilot.controls.safety import NativeActionGuard, SafetyLimits


# GUI_KEY_NAMES 把内部键位编号转成执行层可读的稳定键名。
GUI_KEY_NAMES: tuple[str, ...] = tuple(f"gui_key_{index:03d}" for index in range(128))


@dataclass(frozen=True, slots=True)
class GuiActionControlPlan:
  # parse 保存原始 token 解析结果，便于调试 token->control 的全过程。
  parse: GuiActionParse

  # controls 是每个 action step 对应的执行控制。
  controls: tuple[GuiControl, ...]

  @property
  def committed_controls(self) -> tuple[GuiControl, ...]:
    # safety_stop=True 的控制不会真正提交给执行器。
    return tuple(control for control in self.controls if not control.safety_stop)


class GuiActionTokenController:
  def __init__(self, *, native_library: str | None = None, limits: SafetyLimits | None = None):
    # limits 是安全限制配置，默认使用项目内安全阈值。
    self.limits = limits or SafetyLimits()

    # guard 可以调用 native 库做安全裁剪；没有 native_library 时使用 Python 侧逻辑。
    self.guard = NativeActionGuard(native_library, self.limits)

  def plan_tokens(
    self,
    token_ids: Iterable[int],
    *,
    strict: bool = True,
  ) -> GuiActionControlPlan:
    # 先把 token 序列解析成 action steps。
    parsed = parse_gui_action_tokens(token_ids, strict=strict)

    # 每个 step 独立转换成 GuiControl。
    controls = tuple(self.plan_step(step) for step in parsed.steps)

    # 返回解析结果和控制计划，供执行器或测试检查。
    return GuiActionControlPlan(parse=parsed, controls=controls)

  def plan_step(self, step: GuiActionStep) -> GuiControl:
    # 从单个 action step 构造执行控制。
    control = control_from_action_step(step)

    # 当前精简 action 协议不再生成 safety_stop；保留检查以兼容执行层控制结构。
    if control.safety_stop:
      return control

    # 普通动作进入 NativeActionGuard，裁剪到安全范围。
    return self.guard.clamp(control)


def control_from_action_step(step: GuiActionStep) -> GuiControl:
  # 未显式给 dt 时使用 50ms 默认停留时间。
  duration_ms = step.dt_ms if step.dt_ms is not None else 50

  # 普通 step 映射到 GuiControl；坐标、位移、滚轮和按键都来自 parser 还原后的字段。
  return GuiControl(
    abs_x_norm=step.abs_x_norm,
    abs_y_norm=step.abs_y_norm,
    mouse_dx=step.dx_units or 0,
    mouse_dy=step.dy_units or 0,
    scroll_x=step.wheel_x,
    scroll_y=step.wheel_y,
    duration_ms=duration_ms,
    keys_down=[_key_name(key_id) for key_id in step.key_down_ids],
    mouse_buttons_down=list(step.mouse_buttons_down),
    mode=_control_mode(step),
    reason=_control_reason(step),
  )


def _control_mode(step: GuiActionStep) -> ActionMode:
  # 当前指针、相对鼠标和滚轮都归为 POINT 执行动作。
  if step.mode in ("absolute_pointer", "relative_mouse", "wheel"):
    return ActionMode.POINT

  # 缺失 mode 表示没有坐标/滚轮变化，但仍可能携带键鼠保持态。
  return ActionMode.NOOP


def _control_reason(step: GuiActionStep) -> str:
  # reason 用于执行日志和安全调试。
  return "action_token"


def _key_name(key_id: int) -> str:
  # key_id 必须落在 0..127 的 GUI 键位范围内。
  if key_id < 0 or key_id >= len(GUI_KEY_NAMES):
    raise ValueError(f"GUI key id out of range: {key_id}")

  # 返回稳定键名，执行层再负责映射到系统键位。
  return GUI_KEY_NAMES[key_id]
