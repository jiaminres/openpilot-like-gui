from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from tinygrad.engine.jit import TinyJit
from tinygrad.tensor import Tensor

from guipilot.modeld.schema import ACTION_DIM, INTENT_DIM, LAST_ACTION_DIM, STATE_DIM, VISION_FEATURE_DIM, GuiModelMetadata


def _make_policy_weights() -> tuple[Tensor, Tensor]:
  # 输入由 vision features、GUI state、intent one-hot 和上一动作拼接而成。
  input_dim = VISION_FEATURE_DIM + STATE_DIM + INTENT_DIM + LAST_ACTION_DIM

  # w/b 是线性策略头权重，输出 ACTION_DIM 维 action 向量。
  w = np.zeros((input_dim, ACTION_DIM), dtype=np.float32)
  b = np.zeros((ACTION_DIM,), dtype=np.float32)

  # 各输入块在拼接向量中的起始位置。
  feature_base = 0
  state_base = VISION_FEATURE_DIM
  intent_base = VISION_FEATURE_DIM + STATE_DIM

  # 目标点和当前鼠标位置显式编码，让 demo policy 表现为简单 GUI 控制器。
  w[feature_base + 0, 0] += 55.0
  w[feature_base + 1, 1] += 55.0
  w[state_base + 0, 0] += -55.0
  w[state_base + 1, 1] += -55.0
  w[intent_base + 1, 4] += 3.0    # CLICK_TARGET -> left click score
  w[intent_base + 2, 8 + 8] += 2.0 # NAVIGATE -> up key score
  w[intent_base + 2, 8 + 9] += 2.0 # NAVIGATE -> down key score
  w[intent_base + 3, 8 + 3] += 2.0 # TYPE -> enter key score
  w[intent_base + 4, 2] += 6.0     # SCROLL -> scroll
  w[intent_base + 5, 28] += 4.0    # DRAG -> drag score
  w[intent_base + 6, 25] += 4.0    # RECOVER -> recovery
  w[intent_base + 7, 24] += 8.0    # STOP -> safety stop
  w[intent_base + 1, 22] += 4.0    # CLICK_TARGET -> CLICK mode
  w[intent_base + 2, 21] += 3.0    # NAVIGATE -> POINT mode
  w[intent_base + 3, 23] += 3.0    # TYPE -> HOTKEY mode
  w[intent_base + 0, 20] += 2.0    # NOOP -> NOOP mode
  b[3] = 60.0
  b[7] = 0.8
  b[26] = 0.5
  b[27] = 0.5
  b[30] = 0.9

  # 返回 tinygrad Tensor，并立即 realize 捕获固定权重。
  return Tensor(w).realize(), Tensor(b).realize()


# POLICY_W/POLICY_B 是 demo 模型的固定策略参数。
POLICY_W, POLICY_B = _make_policy_weights()


@TinyJit
def run_vision(screen: Tensor) -> Tensor:
  # screen: [1, 1, 16, 16] -> 分块平均池化为 [1, 16]。
  pooled = screen.reshape(1, 1, 4, 4, 4, 4).mean(axis=(3, 5)).reshape(1, VISION_FEATURE_DIM)
  return pooled.realize()


@TinyJit
def run_policy(features: Tensor, state: Tensor, intent: Tensor, last_action: Tensor) -> Tensor:
  # x: [1, VISION+STATE+INTENT+LAST_ACTION]。
  x = features.cat(state, intent, last_action, dim=1)

  # 线性策略头输出 [1, ACTION_DIM]。
  out = x.matmul(POLICY_W) + POLICY_B
  return out.realize()


def capture_jit() -> None:
  # 构造固定形状 dummy 输入，用于触发 TinyJit 捕获。
  screen = Tensor(np.zeros((1, 1, 16, 16), dtype=np.float32)).realize()
  state = Tensor(np.zeros((1, STATE_DIM), dtype=np.float32)).realize()
  intent = Tensor(np.zeros((1, INTENT_DIM), dtype=np.float32)).realize()
  last_action = Tensor(np.zeros((1, LAST_ACTION_DIM), dtype=np.float32)).realize()

  # 多跑几次保证 tinygrad JIT 完成 capture。
  for _ in range(3):
    features = run_vision(screen)
    run_policy(features, state, intent, last_action)


def main() -> None:
  # 命令行只需要指定输出 pickle 路径。
  parser = argparse.ArgumentParser()
  parser.add_argument("--output", required=True)
  args = parser.parse_args()

  # 先捕获 JIT，再把函数和 metadata 打包。
  capture_jit()
  artifact = {
    "metadata": GuiModelMetadata(),
    "run_vision": run_vision,
    "run_policy": run_policy,
  }

  # 写入 pickle artifact，供 modeld.GuiModel 加载。
  out = Path(args.output)
  out.parent.mkdir(parents=True, exist_ok=True)
  with out.open("wb") as f:
    pickle.dump(artifact, f)
  print(f"saved GUI tinygrad model to {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
  # 直接运行该文件时执行编译入口。
  main()
