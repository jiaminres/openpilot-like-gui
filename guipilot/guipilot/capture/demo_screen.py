from __future__ import annotations

import math

import numpy as np

from guipilot.common.datatypes import GuiIntent, GuiState


class DemoScreenSource:
  """Small deterministic screen source for offline model/control tests."""

  def __init__(self, width: int = 16, height: int = 16):
    self.width = width
    self.height = height

  def frame(self, intent: GuiIntent, state: GuiState) -> np.ndarray:
    img = np.zeros((1, 1, self.height, self.width), dtype=np.float32)
    tx = max(0, min(self.width - 1, int(round(intent.target_x * (self.width - 1)))))
    ty = max(0, min(self.height - 1, int(round(intent.target_y * (self.height - 1)))))

    for y in range(self.height):
      for x in range(self.width):
        dist = math.sqrt((x - tx) ** 2 + (y - ty) ** 2)
        cursor_dist = math.sqrt((x / (self.width - 1) - state.cursor_x) ** 2 + (y / (self.height - 1) - state.cursor_y) ** 2)
        img[0, 0, y, x] = max(0.0, 1.0 - dist / 8.0) + max(0.0, 0.5 - cursor_dist)
    return np.clip(img, 0.0, 1.0)
