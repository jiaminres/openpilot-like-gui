from __future__ import annotations

from guipilot.common.datatypes import GuiControl


class DryRunKeyboardMouseExecutor:
  def __init__(self):
    self.events: list[str] = []
    self.keys_down: set[str] = set()
    self.mouse_buttons_down: set[str] = set()

  def execute(self, control: GuiControl) -> None:
    if control.safety_stop:
      self.events.append("STOP")
      return
    if control.release_all:
      self._release_all()
      return
    if control.abs_x_norm is not None or control.abs_y_norm is not None:
      self.events.append(
        f"MOVE_ABS x={control.abs_x_norm if control.abs_x_norm is not None else '-'} "
        f"y={control.abs_y_norm if control.abs_y_norm is not None else '-'} "
        f"duration={control.duration_ms}ms"
      )
    if control.mouse_dx or control.mouse_dy:
      self.events.append(f"MOVE dx={control.mouse_dx} dy={control.mouse_dy} duration={control.duration_ms}ms")
    if control.scroll_x or control.scroll_y:
      self.events.append(f"SCROLL x={control.scroll_x} y={control.scroll_y}")
    self._sync_keys(control.keys_down)
    self._sync_mouse_buttons(control.mouse_buttons_down)
    for key in control.keys:
      self.events.append(f"KEY {key}")
    if control.left_click:
      self.events.append("CLICK left")
    if control.right_click:
      self.events.append("CLICK right")
    if control.middle_click:
      self.events.append("CLICK middle")

  def drain(self) -> list[str]:
    events, self.events = self.events, []
    return events

  def _sync_keys(self, desired_keys: list[str]) -> None:
    desired = set(desired_keys)
    for key in sorted(desired - self.keys_down):
      self.events.append(f"KEY_DOWN {key}")
    for key in sorted(self.keys_down - desired):
      self.events.append(f"KEY_UP {key}")
    self.keys_down = desired

  def _sync_mouse_buttons(self, desired_buttons: list[str]) -> None:
    desired = set(desired_buttons)
    for button in sorted(desired - self.mouse_buttons_down):
      self.events.append(f"MOUSE_DOWN {button}")
    for button in sorted(self.mouse_buttons_down - desired):
      self.events.append(f"MOUSE_UP {button}")
    self.mouse_buttons_down = desired

  def _release_all(self) -> None:
    for key in sorted(self.keys_down):
      self.events.append(f"KEY_UP {key}")
    for button in sorted(self.mouse_buttons_down):
      self.events.append(f"MOUSE_UP {button}")
    self.keys_down.clear()
    self.mouse_buttons_down.clear()
    self.events.append("RELEASE_ALL")
