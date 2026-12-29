import numpy as np
import pytest

from guipilot.actions import GuiActionTokenController, parse_gui_action_tokens
from guipilot.capture import (
  GuiInputSnapshot,
  RecordingSessionWriter,
)
from guipilot.data import iter_recording_session_action_records
from guipilot.executor import ControlPlanScheduler, ExecutionViewport
from guipilot.executor.windows import (
  REAL_INPUT_ARMING_PHRASE,
  WindowsKeyboardMouseExecutor,
  WindowsKeyboardMouseExecutorConfig,
)


class FakeClock:
  def __init__(self):
    self.value = 0.0

  def monotonic(self):
    return self.value

  def sleep(self, seconds):
    self.value += seconds


class TimedBackend:
  def __init__(self, clock):
    self.clock = clock
    self.calls = []

  def _record(self, name, *values):
    self.calls.append((name, *values, self.clock.value))

  def key_down(self, vk): self._record("key_down", vk)
  def key_up(self, vk): self._record("key_up", vk)
  def mouse_button_down(self, button): self._record("mouse_down", button)
  def mouse_button_up(self, button): self._record("mouse_up", button)
  def move_absolute(self, x_norm, y_norm): self._record("move_absolute", x_norm, y_norm)
  def wheel(self, x_units, y_units): self._record("wheel", x_units, y_units)
  def current_x_norm(self): return 0.0
  def current_y_norm(self): return 0.0
  def virtual_desktop_bounds(self): return (0, 0, 1920, 1080)


def test_canonical_observation_events_parse_and_execute_post_action_holds(tmp_path):
  session_dir = tmp_path / "event-online"
  frame = np.zeros((512, 1024, 3), dtype=np.uint8)
  capture_region = {"left": 100, "top": 200, "width": 1024, "height": 512}
  continuous = {
    "frames_per_second": 60.0,
    "main_frame_window_ms": 10,
    "observation_timing": "pre_event",
    "callback_lateness_ms": 100,
    "ring_seconds": 2.0,
  }
  with RecordingSessionWriter(
    session_dir,
    system_prompt="system",
    overwrite=True,
    continuous_capture=continuous,
    capture_width=1024,
    capture_height=512,
    capture_region=capture_region,
  ) as writer:
    writer.write_input_event(
      timestamp_ms=105,
      timestamp_us=105_000,
      event_type="key_press",
      input_snapshot=GuiInputSnapshot(
        0.105,
        612,
        456,
        keys_down=("KEY_A",),
      ),
    )
    writer.write_input_event(
      timestamp_ms=121,
      timestamp_us=121_000,
      event_type="key_release",
      input_snapshot=GuiInputSnapshot(0.121, 612, 456),
    )
    writer.write_step(
      frame,
      timestamp_ms=5,
      input_snapshot=GuiInputSnapshot(0.005, 100, 200),
      input_observation={
        "strategy": "initial_snapshot",
        "frame_role": "initial",
        "observation_timestamp_us": 5_000,
        "changed": False,
      },
    )
    writer.write_step(
      frame,
      timestamp_ms=130,
      input_snapshot=GuiInputSnapshot(0.130, 612, 456),
      input_observation={
        "strategy": "event_primary",
        "frame_role": "event_primary",
        "observation_timestamp_us": 130_000,
        "changed": True,
      },
    )

  record = next(
    iter(iter_recording_session_action_records(session_dir, include_native_current_image=False))
  )
  parsed = parse_gui_action_tokens(record.target_action_ids, strict=True)
  assert [step.dt_ms for step in parsed.steps] == [16, 8]
  assert parsed.steps[0].key_down_ids == (0,)
  assert parsed.steps[1].key_down_ids == ()
  assert record.metadata["raw_input_event_indices"] == [0, 1]

  controls = GuiActionTokenController().plan_tokens(record.target_action_ids).controls
  clock = FakeClock()
  backend = TimedBackend(clock)
  executor = WindowsKeyboardMouseExecutor(
    WindowsKeyboardMouseExecutorConfig(
      allow_real_input=True,
      arming_phrase=REAL_INPUT_ARMING_PHRASE,
      viewport=ExecutionViewport(**capture_region),
    ),
    backend=backend,
  )
  scheduler = ControlPlanScheduler(monotonic=clock.monotonic, sleep=clock.sleep)
  scheduler.execute_plan(executor, controls, observation_started_at=0.0)

  key_down = next(call for call in backend.calls if call[0] == "key_down")
  key_up = next(call for call in backend.calls if call[0] == "key_up")
  absolute = next(call for call in backend.calls if call[0] == "move_absolute")
  assert key_down[-1] == pytest.approx(0.0)
  assert key_up[-1] == pytest.approx(0.016)
  assert clock.value == pytest.approx(0.024)
  assert executor.keys_down == set()

  assert (controls[0].abs_x_norm, controls[0].abs_y_norm) == (.5, .5)
  # Compare with the original desktop position, not an implementation formula.
  expected_x = 612 / 1919
  expected_y = 456 / 1079
  assert absolute[1] == pytest.approx(expected_x)
  assert absolute[2] == pytest.approx(expected_y)
