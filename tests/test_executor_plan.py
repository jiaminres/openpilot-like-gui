import threading

import pytest

from guipilot.actions.control import GuiControl
from guipilot.executor import ControlPlanScheduler, ExecutionViewport
from guipilot.executor.windows import (
  REAL_INPUT_ARMING_PHRASE,
  WindowsKeyboardMouseExecutor,
  WindowsKeyboardMouseExecutorConfig,
)


class FakeClock:
  def __init__(self, now: float = 0.0):
    self.value = now
    self.sleeps = []

  def monotonic(self):
    return self.value

  def sleep(self, seconds):
    self.sleeps.append(seconds)
    self.value += seconds


class FakeBackend:
  def __init__(self, *, fail_on_key_down: int | None = None):
    self.calls = []
    self.fail_on_key_down = fail_on_key_down
    self.key_down_count = 0

  def key_down(self, vk):
    self.key_down_count += 1
    self.calls.append(("key_down", vk))
    if self.key_down_count == self.fail_on_key_down:
      raise OSError("injected key failure")

  def key_up(self, vk):
    self.calls.append(("key_up", vk))

  def mouse_button_down(self, button):
    self.calls.append(("mouse_down", button))

  def mouse_button_up(self, button):
    self.calls.append(("mouse_up", button))

  def move_relative(self, dx, dy):
    self.calls.append(("move_relative", dx, dy))

  def move_absolute(self, x_norm, y_norm):
    self.calls.append(("move_absolute", x_norm, y_norm))

  def wheel(self, x_units, y_units):
    self.calls.append(("wheel", x_units, y_units))

  def current_x_norm(self):
    return 0.5

  def current_y_norm(self):
    return 0.5

  def virtual_desktop_bounds(self):
    return (-1920, 0, 3840, 1080)


def armed_config(**kwargs):
  return WindowsKeyboardMouseExecutorConfig(
    allow_real_input=True,
    arming_phrase=REAL_INPUT_ARMING_PHRASE,
    **kwargs,
  )


def test_scheduler_holds_after_applying_state_without_subtracting_inference_time():
  clock = FakeClock(now=0.040)
  scheduler = ControlPlanScheduler(monotonic=clock.monotonic, sleep=clock.sleep)
  backend = FakeBackend()
  executor = WindowsKeyboardMouseExecutor(armed_config(), backend=backend)

  result = scheduler.execute_plan(
    executor,
    (GuiControl(duration_ms=100, keys_down=["gui_key_000"]),),
    observation_started_at=0.0,
  )

  assert clock.sleeps == pytest.approx([0.100])
  assert result.inference_elapsed_ms == pytest.approx(40.0)
  assert result.waited_ms == pytest.approx(100.0)
  assert backend.calls[0][0] == "key_down"


def test_scheduler_applies_release_before_its_own_hold():
  clock = FakeClock()

  class TimedBackend(FakeBackend):
    def key_up(self, vk):
      self.calls.append(("key_up", vk, clock.value))

  backend = TimedBackend()
  executor = WindowsKeyboardMouseExecutor(armed_config(), backend=backend)
  executor.execute(GuiControl(keys_down=["gui_key_000"]))
  scheduler = ControlPlanScheduler(monotonic=clock.monotonic, sleep=clock.sleep)

  scheduler.execute_plan(
    executor,
    (
      GuiControl(duration_ms=3000, keys_down=["gui_key_000"]),
      GuiControl(duration_ms=3000, keys_down=["gui_key_000"]),
      GuiControl(duration_ms=2000, keys_down=[]),
    ),
    observation_started_at=0.0,
  )

  assert backend.calls[-1][0] == "key_up"
  assert backend.calls[-1][2] == pytest.approx(6.0)
  assert clock.value == pytest.approx(8.0)


def test_trajectory_applies_each_point_before_its_hold_without_repressing():
  clock = FakeClock(now=0.8)

  class TimedBackend(FakeBackend):
    def move_absolute(self, x, y):
      self.calls.append(("move", x, y, clock.value))

    def key_down(self, vk):
      self.calls.append(("key_down", vk, clock.value))

    def mouse_button_down(self, button):
      self.calls.append(("mouse_down", button, clock.value))

  backend = TimedBackend()
  executor = WindowsKeyboardMouseExecutor(armed_config(), backend=backend)
  result = ControlPlanScheduler(monotonic=clock.monotonic, sleep=clock.sleep).execute_plan(
    executor,
    tuple(GuiControl(duration_ms=50, abs_x_norm=x, abs_y_norm=y,
                     keys_down=["gui_key_000"], mouse_buttons_down=["left"])
          for x, y in ((0.1, 0.1), (0.2, 0.1), (0.2, 0.2))),
    observation_started_at=0.0,
  )
  assert [call[-1] for call in backend.calls if call[0] == "move"] == pytest.approx([0.8, 0.85, 0.9])
  assert sum(call[0] == "key_down" for call in backend.calls) == 1
  assert sum(call[0] == "mouse_down" for call in backend.calls) == 1
  assert result.waited_ms == pytest.approx(150)
  assert result.inference_elapsed_ms == pytest.approx(800)
  assert clock.value == pytest.approx(0.95)


def test_unknown_key_fails_entire_plan_before_mouse_side_effect():
  backend = FakeBackend()
  executor = WindowsKeyboardMouseExecutor(armed_config(), backend=backend)
  scheduler = ControlPlanScheduler(monotonic=lambda: 0.0, sleep=lambda _seconds: None)

  with pytest.raises(ValueError, match="No Windows VK mapping"):
    scheduler.execute_plan(
      executor,
      (GuiControl(mouse_dx=7, keys_down=["gui_key_077"]),),
      observation_started_at=0.0,
    )

  assert backend.calls == []


def test_partial_backend_failure_best_effort_releases_successful_key():
  backend = FakeBackend(fail_on_key_down=2)
  executor = WindowsKeyboardMouseExecutor(armed_config(), backend=backend)

  with pytest.raises(OSError, match="injected key failure"):
    executor.execute(GuiControl(keys_down=["gui_key_000", "gui_key_001"]))

  assert backend.calls[0][0] == "key_down"
  assert backend.calls[1][0] == "key_down"
  assert backend.calls[-1][0] == "key_up"
  assert executor.keys_down == set()


def test_viewport_maps_local_coordinates_into_virtual_desktop():
  viewport = ExecutionViewport(left=-1920, top=100, width=960, height=540)
  backend = FakeBackend()
  executor = WindowsKeyboardMouseExecutor(armed_config(viewport=viewport), backend=backend)

  executor.execute(GuiControl(abs_x_norm=1.0, abs_y_norm=0.5))

  _, x_norm, y_norm = backend.calls[-1]
  assert x_norm == pytest.approx(((-1920 + 959) - (-1920)) / 3839)
  assert y_norm == pytest.approx((100 + 0.5 * 539) / 1079)


def test_logical_viewport_applies_dpi_scale_before_virtual_mapping():
  viewport = ExecutionViewport(
    left=10,
    top=20,
    width=100,
    height=50,
    dpi_scale=2.0,
    coordinates_are_logical=True,
  )
  assert viewport.physical_bbox == (20.0, 40.0, 200.0, 100.0)


def test_relative_pointer_grid_is_scaled_to_viewport_pixels():
  viewport = ExecutionViewport(left=0, top=0, width=1024, height=512)
  backend = FakeBackend()
  executor = WindowsKeyboardMouseExecutor(armed_config(viewport=viewport), backend=backend)

  executor.execute(GuiControl(mouse_dx=50, mouse_dy=-50))

  assert backend.calls[-1] == ("move_relative", 50, -25)


def test_cancelled_plan_releases_preexisting_held_state():
  backend = FakeBackend()
  executor = WindowsKeyboardMouseExecutor(armed_config(), backend=backend)
  executor.execute(GuiControl(keys_down=["gui_key_000"]))
  cancel = threading.Event()
  cancel.set()
  scheduler = ControlPlanScheduler(monotonic=lambda: 0.0, sleep=lambda _seconds: None)

  with pytest.raises(RuntimeError, match="cancelled"):
    scheduler.execute_plan(
      executor,
      (GuiControl(duration_ms=10),),
      observation_started_at=0.0,
      cancel_event=cancel,
    )

  assert executor.keys_down == set()
  assert backend.calls[-1][0] == "key_up"
