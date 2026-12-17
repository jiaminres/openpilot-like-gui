from __future__ import annotations

from guipilot.actions.control import GuiControl
from guipilot.executor.plan import validate_control_plan


class DryRunKeyboardMouseExecutor:
  def __init__(self):
    # events 保存模拟执行产生的文本事件，测试通过 drain 读取。
    self.events: list[str] = []

    # keys_down 保存 dry-run 视角下当前按住的键。
    self.keys_down: set[str] = set()

    # mouse_buttons_down 保存 dry-run 视角下当前按住的鼠标按钮。
    self.mouse_buttons_down: set[str] = set()

  def execute(self, control: GuiControl) -> None:
    # safety_stop 表示上层要求立即停止，不再执行后续动作字段。
    if control.safety_stop:
      self._release_all()
      self.events.append("STOP")
      return

    # release_all 会释放所有保持态按键/鼠标按钮。
    if control.release_all:
      self._release_all()
      return

    # abs_x_norm/abs_y_norm 表示绝对坐标移动，None 的轴保持不变。
    if control.abs_x_norm is not None or control.abs_y_norm is not None:
      self.events.append(
        f"MOVE_ABS x={control.abs_x_norm if control.abs_x_norm is not None else '-'} "
        f"y={control.abs_y_norm if control.abs_y_norm is not None else '-'} "
        f"duration={control.duration_ms}ms"
      )

    # mouse_dx/mouse_dy 表示相对鼠标移动。
    if control.mouse_dx or control.mouse_dy:
      self.events.append(f"MOVE dx={control.mouse_dx} dy={control.mouse_dy} duration={control.duration_ms}ms")

    # scroll_x/scroll_y 表示滚轮增量。
    if control.scroll_x or control.scroll_y:
      self.events.append(f"SCROLL x={control.scroll_x} y={control.scroll_y}")

    # keys_down 是状态目标，执行器会生成从当前状态到目标状态的 down/up 事件。
    self._sync_keys(control.keys_down)

    # mouse_buttons_down 同样是状态目标，而不是一次性点击。
    self._sync_mouse_buttons(control.mouse_buttons_down)

    # keys 是离散按键点击事件，不改变 keys_down 状态。
    for key in control.keys:
      self.events.append(f"KEY {key}")

    # left/right/middle_click 是离散鼠标点击事件。
    if control.left_click:
      self.events.append("CLICK left")
    if control.right_click:
      self.events.append("CLICK right")
    if control.middle_click:
      self.events.append("CLICK middle")

  def drain(self) -> list[str]:
    # drain 返回当前事件并清空缓存，模拟真实 executor 的事件消费语义。
    events, self.events = self.events, []
    return events

  def validate_plan(self, controls) -> tuple[GuiControl, ...]:
    return validate_control_plan(controls)

  def release_all(self) -> None:
    self._release_all()

  def release_all_best_effort(self) -> None:
    if self.keys_down or self.mouse_buttons_down:
      self._release_all()

  def close(self) -> None:
    self.release_all_best_effort()

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc, traceback) -> None:
    del exc_type, exc, traceback
    self.close()

  def _sync_keys(self, desired_keys: list[str]) -> None:
    # desired 是本次控制希望最终保持按下的键集合。
    desired = set(desired_keys)

    # 新增键生成 KEY_DOWN。
    for key in sorted(desired - self.keys_down):
      self.events.append(f"KEY_DOWN {key}")

    # 不再需要保持的键生成 KEY_UP。
    for key in sorted(self.keys_down - desired):
      self.events.append(f"KEY_UP {key}")

    # 更新 dry-run 内部保持态。
    self.keys_down = desired

  def _sync_mouse_buttons(self, desired_buttons: list[str]) -> None:
    # desired 是本次控制希望最终保持按下的鼠标按钮集合。
    desired = set(desired_buttons)

    # 新增按钮生成 MOUSE_DOWN。
    for button in sorted(desired - self.mouse_buttons_down):
      self.events.append(f"MOUSE_DOWN {button}")

    # 释放按钮生成 MOUSE_UP。
    for button in sorted(self.mouse_buttons_down - desired):
      self.events.append(f"MOUSE_UP {button}")

    # 更新 dry-run 内部鼠标保持态。
    self.mouse_buttons_down = desired

  def _release_all(self) -> None:
    # 释放所有当前保持的键盘按键。
    for key in sorted(self.keys_down):
      self.events.append(f"KEY_UP {key}")

    # 释放所有当前保持的鼠标按钮。
    for button in sorted(self.mouse_buttons_down):
      self.events.append(f"MOUSE_UP {button}")

    # 清空保持态后记录 RELEASE_ALL 事件。
    self.keys_down.clear()
    self.mouse_buttons_down.clear()
    self.events.append("RELEASE_ALL")
