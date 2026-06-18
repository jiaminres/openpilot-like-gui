from __future__ import annotations

import argparse

from guipilot.capture import DemoScreenSource
from guipilot.common.bus import MessageBus
from guipilot.common.datatypes import GuiIntent, GuiState, IntentId
from guipilot.controls import GuiController
from guipilot.executor import DryRunKeyboardMouseExecutor
from guipilot.modeld import GuiModel


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", required=True)
  parser.add_argument("--native", default=None)
  parser.add_argument("--steps", type=int, default=5)
  args = parser.parse_args()

  bus = MessageBus()
  screen_source = DemoScreenSource()
  model = GuiModel(args.model)
  controller = GuiController(args.native)
  executor = DryRunKeyboardMouseExecutor()
  state = GuiState(cursor_x=0.2, cursor_y=0.2)
  intent = GuiIntent(IntentId.CLICK_TARGET, target_x=0.75, target_y=0.65)

  for frame_id in range(args.steps):
    state.step_index = float(frame_id)
    screen = screen_source.frame(intent, state)
    bus.publish("screenState", screen, frame_id)
    bus.publish("guiIntent", intent, frame_id)

    pred = model.run(screen, state, intent)
    bus.publish("guiModel", pred, frame_id)
    control = controller.plan(pred)
    bus.publish("guiControl", control, frame_id)
    executor.execute(control)

    state.cursor_x = min(1.0, max(0.0, state.cursor_x + control.mouse_dx / 800.0))
    state.cursor_y = min(1.0, max(0.0, state.cursor_y + control.mouse_dy / 800.0))
    state.last_left_click = 1.0 if control.left_click else 0.0
    state.last_right_click = 1.0 if control.right_click else 0.0
    state.last_keypress = 1.0 if control.keys else 0.0

    print(f"frame={frame_id} {control.summary()}")
    for event in executor.drain():
      print(f"  exec: {event}")

  print("guipilot demo completed")


if __name__ == "__main__":
  main()
