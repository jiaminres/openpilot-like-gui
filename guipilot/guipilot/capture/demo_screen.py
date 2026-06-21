from __future__ import annotations

import math

import numpy as np

from guipilot.common.datatypes import GuiIntent, GuiState


class DemoScreenSource:
  """用于离线模型和控制测试的小型确定性屏幕源。"""

  def __init__(self, width: int = 16, height: int = 16):
    # width/height 是输出灰度图的空间尺寸。
    self.width = width
    self.height = height

  def frame(self, intent: GuiIntent, state: GuiState) -> np.ndarray:
    # img 形状为 [B=1, C=1, H, W]，兼容旧版小模型输入。
    img = np.zeros((1, 1, self.height, self.width), dtype=np.float32)

    # intent.target_x/y 是归一化坐标，先映射到离散像素点。
    tx = max(0, min(self.width - 1, int(round(intent.target_x * (self.width - 1)))))
    ty = max(0, min(self.height - 1, int(round(intent.target_y * (self.height - 1)))))

    # 每个像素叠加目标热力图和当前鼠标位置热力图。
    for y in range(self.height):
      for x in range(self.width):
        # dist 表示当前像素到目标点的欧氏距离。
        dist = math.sqrt((x - tx) ** 2 + (y - ty) ** 2)

        # cursor_dist 使用归一化坐标计算当前像素到鼠标位置的距离。
        cursor_dist = math.sqrt((x / (self.width - 1) - state.cursor_x) ** 2 + (y / (self.height - 1) - state.cursor_y) ** 2)

        # 目标区域权重更大，鼠标区域权重较小。
        img[0, 0, y, x] = max(0.0, 1.0 - dist / 8.0) + max(0.0, 0.5 - cursor_dist)

    # 输出值裁剪到 [0, 1]。
    return np.clip(img, 0.0, 1.0)
