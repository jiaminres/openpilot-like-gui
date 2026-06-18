from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from tinygrad.engine.jit import TinyJit
from tinygrad.tensor import Tensor

from guipilot.modeld.schema import ACTION_DIM, INTENT_DIM, LAST_ACTION_DIM, STATE_DIM, VISION_FEATURE_DIM, GuiModelMetadata


def _make_policy_weights() -> tuple[Tensor, Tensor]:
  input_dim = VISION_FEATURE_DIM + STATE_DIM + INTENT_DIM + LAST_ACTION_DIM
  w = np.zeros((input_dim, ACTION_DIM), dtype=np.float32)
  b = np.zeros((ACTION_DIM,), dtype=np.float32)

  feature_base = 0
  state_base = VISION_FEATURE_DIM
  intent_base = VISION_FEATURE_DIM + STATE_DIM

  # Target/cursor relation is encoded explicitly, so the demo policy behaves like a GUI controller.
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
  return Tensor(w).realize(), Tensor(b).realize()


POLICY_W, POLICY_B = _make_policy_weights()


@TinyJit
def run_vision(screen: Tensor) -> Tensor:
  pooled = screen.reshape(1, 1, 4, 4, 4, 4).mean(axis=(3, 5)).reshape(1, VISION_FEATURE_DIM)
  return pooled.realize()


@TinyJit
def run_policy(features: Tensor, state: Tensor, intent: Tensor, last_action: Tensor) -> Tensor:
  x = features.cat(state, intent, last_action, dim=1)
  out = x.matmul(POLICY_W) + POLICY_B
  return out.realize()


def capture_jit() -> None:
  screen = Tensor(np.zeros((1, 1, 16, 16), dtype=np.float32)).realize()
  state = Tensor(np.zeros((1, STATE_DIM), dtype=np.float32)).realize()
  intent = Tensor(np.zeros((1, INTENT_DIM), dtype=np.float32)).realize()
  last_action = Tensor(np.zeros((1, LAST_ACTION_DIM), dtype=np.float32)).realize()
  for _ in range(3):
    features = run_vision(screen)
    run_policy(features, state, intent, last_action)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--output", required=True)
  args = parser.parse_args()

  capture_jit()
  artifact = {
    "metadata": GuiModelMetadata(),
    "run_vision": run_vision,
    "run_policy": run_policy,
  }
  out = Path(args.output)
  out.parent.mkdir(parents=True, exist_ok=True)
  with out.open("wb") as f:
    pickle.dump(artifact, f)
  print(f"saved GUI tinygrad model to {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
  main()
