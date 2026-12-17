import pytest

from guipilot.actions.control import GuiControl
from guipilot.executor import ControlPlanScheduler, ExecutionViewport
from guipilot.executor.window_guard import (
  WindowGuard,
  WindowGuardViolation,
  WindowGuardWatchdog,
  WindowSnapshot,
)
from guipilot.executor.windows import (
  REAL_INPUT_ARMING_PHRASE,
  WindowsKeyboardMouseExecutor,
  WindowsKeyboardMouseExecutorConfig,
)


class FakeWindowBackend:
  def __init__(self):
    self.hwnd = 42
    self.process_id = 9001
    self.bbox = (100, 100, 900, 700)
    self.foreground = 42

  def snapshot(self, hwnd):
    return WindowSnapshot(int(hwnd), self.process_id, self.bbox, self.foreground)


class FakeClock:
  def __init__(self, on_sleep=None):
    self.value = 0.0
    self.on_sleep = on_sleep

  def monotonic(self): return self.value

  def sleep(self, seconds):
    self.value += seconds
    if self.on_sleep is not None:
      self.on_sleep(self.value)


class FakeInputBackend:
  def __init__(self, on_move=None):
    self.calls = []
    self.on_move = on_move

  def key_down(self, vk): self.calls.append(("key_down", vk))
  def key_up(self, vk): self.calls.append(("key_up", vk))
  def mouse_button_down(self, button): self.calls.append(("mouse_down", button))
  def mouse_button_up(self, button): self.calls.append(("mouse_up", button))

  def move_relative(self, dx, dy):
    self.calls.append(("move_relative", dx, dy))
    if self.on_move is not None:
      self.on_move()

  def move_absolute(self, x, y): self.calls.append(("move_absolute", x, y))
  def wheel(self, x, y): self.calls.append(("wheel", x, y))
  def current_x_norm(self): return 0.5
  def current_y_norm(self): return 0.5
  def virtual_desktop_bounds(self): return (0, 0, 1920, 1080)


def make_executor(window_backend, input_backend):
  guard = WindowGuard.bind(42, backend=window_backend)
  return WindowsKeyboardMouseExecutor(
    WindowsKeyboardMouseExecutorConfig(
      allow_real_input=True,
      arming_phrase=REAL_INPUT_ARMING_PHRASE,
      window_guard=guard,
    ),
    backend=input_backend,
  )


def test_window_move_is_rejected_before_any_input_side_effect():
  windows = FakeWindowBackend()
  guard = WindowGuard.bind(42, backend=windows)
  windows.bbox = (101, 100, 901, 700)

  with pytest.raises(WindowGuardViolation, match="moved or resized"):
    guard.assert_safe()


def test_capture_viewport_must_be_inside_bound_window():
  windows = FakeWindowBackend()
  guard = WindowGuard.bind(42, backend=windows)
  executor = WindowsKeyboardMouseExecutor(
    WindowsKeyboardMouseExecutorConfig(
      allow_real_input=True,
      arming_phrase=REAL_INPUT_ARMING_PHRASE,
      window_guard=guard,
      viewport=ExecutionViewport(left=0, top=0, width=50, height=50),
    ),
    backend=FakeInputBackend(),
  )

  with pytest.raises(ValueError, match="inside the bound target window"):
    executor.validate_plan((GuiControl(),))


def test_focus_loss_during_post_action_hold_releases_state_before_next_control():
  windows = FakeWindowBackend()
  input_backend = FakeInputBackend()
  executor = make_executor(windows, input_backend)
  executor.execute(GuiControl(keys_down=["gui_key_000"]))

  def lose_focus(now):
    if now >= 0.05:
      windows.foreground = 99

  clock = FakeClock(on_sleep=lose_focus)
  scheduler = ControlPlanScheduler(monotonic=clock.monotonic, sleep=clock.sleep)
  with pytest.raises(WindowGuardViolation, match="lost foreground"):
    scheduler.execute_plan(
      executor,
      (GuiControl(duration_ms=200, mouse_dx=4, keys_down=["gui_key_000"]),
       GuiControl(duration_ms=200, mouse_dx=9, keys_down=["gui_key_000"])),
      observation_started_at=0.0,
    )

  assert executor.keys_down == set()
  assert input_backend.calls[-1][0] == "key_up"
  assert [call for call in input_backend.calls if call[0] == "move_relative"] == [("move_relative", 4, 0)]


def test_focus_is_rechecked_between_move_and_key_down():
  windows = FakeWindowBackend()
  input_backend = FakeInputBackend(on_move=lambda: setattr(windows, "foreground", 99))
  executor = make_executor(windows, input_backend)

  with pytest.raises(WindowGuardViolation, match="lost foreground"):
    executor.execute(GuiControl(mouse_dx=3, keys_down=["gui_key_000"]))

  assert input_backend.calls == [("move_relative", 3, 0)]
  assert executor.keys_down == set()


def test_watchdog_reports_focus_loss_during_model_compute_window():
  windows = FakeWindowBackend()
  guard = WindowGuard.bind(42, backend=windows)
  released = []
  watchdog = WindowGuardWatchdog(
    guard,
    on_violation=lambda: released.append(True),
    poll_interval_s=0.001,
  )
  watchdog.start()
  windows.foreground = 99
  assert watchdog.cancel_event.wait(0.5)
  watchdog.close()

  with pytest.raises(WindowGuardViolation, match="lost foreground"):
    watchdog.raise_if_failed()
  assert released == [True]
