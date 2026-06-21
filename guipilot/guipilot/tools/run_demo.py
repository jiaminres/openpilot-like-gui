from __future__ import annotations

import argparse

from guipilot.capture import DemoScreenSource
from guipilot.common.bus import MessageBus
from guipilot.common.datatypes import GuiIntent, GuiState, IntentId
from guipilot.controls import GuiController
from guipilot.executor import DryRunKeyboardMouseExecutor
from guipilot.modeld import GuiModel


def main() -> None:
  # 解析旧 tinygrad demo 模型路径和运行步数。
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", required=True)
  parser.add_argument("--native", default=None)
  parser.add_argument("--steps", type=int, default=5)
  args = parser.parse_args()

  # bus 用于模拟 openpilot 风格的模块间消息传递。
  bus = MessageBus()

  # screen_source 生成确定性 demo 屏幕。
  screen_source = DemoScreenSource()

  # model/controller/executor 构成 demo 推理和执行链路。
  model = GuiModel(args.model)
  controller = GuiController(args.native)
  executor = DryRunKeyboardMouseExecutor()

  # 初始状态和目标意图。
  state = GuiState(cursor_x=0.2, cursor_y=0.2)
  intent = GuiIntent(IntentId.CLICK_TARGET, target_x=0.75, target_y=0.65)

  # 按固定步数循环：截图 -> 模型 -> 控制 -> dry-run 执行 -> 更新模拟状态。
  for frame_id in range(args.steps):
    state.step_index = float(frame_id)

    # 根据当前 intent/state 生成 demo 屏幕。
    screen = screen_source.frame(intent, state)
    bus.publish("screenState", screen, frame_id)
    bus.publish("guiIntent", intent, frame_id)

    # 模型输出旧版 GuiModelOutput。
    pred = model.run(screen, state, intent)
    bus.publish("guiModel", pred, frame_id)

    # controller 把模型输出转为 GuiControl。
    control = controller.plan(pred)
    bus.publish("guiControl", control, frame_id)

    # dry-run executor 记录动作事件，不发送真实输入。
    executor.execute(control)

    # 简单模拟执行后鼠标状态变化。
    state.cursor_x = min(1.0, max(0.0, state.cursor_x + control.mouse_dx / 800.0))
    state.cursor_y = min(1.0, max(0.0, state.cursor_y + control.mouse_dy / 800.0))
    state.last_left_click = 1.0 if control.left_click else 0.0
    state.last_right_click = 1.0 if control.right_click else 0.0
    state.last_keypress = 1.0 if control.keys else 0.0

    # 输出本帧控制摘要和 executor 事件。
    print(f"frame={frame_id} {control.summary()}")
    for event in executor.drain():
      print(f"  exec: {event}")

  # demo 正常结束提示。
  print("guipilot demo completed")


if __name__ == "__main__":
  # 直接运行该文件时启动 demo CLI。
  main()
