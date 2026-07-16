from __future__ import annotations

from numbers import Integral

import numpy as np

from guipilot.common.datatypes import GuiIntent, GuiState


class DemoScreenSource:
  """用于离线模型和控制测试的小型确定性屏幕源。"""

  def __init__(self, width: int = 16, height: int = 16):
    # demo 尺寸必须是真实整数，不能通过 int(...) 静默截断浮点输入。
    if (
      isinstance(width, bool)
      or not isinstance(width, Integral)
      or isinstance(height, bool)
      or not isinstance(height, Integral)
    ):
      raise ValueError("demo screen width and height must be integers")

    # 归一化网格需要除以 width-1/height-1，因此两个尺寸都必须至少为 2。
    if width < 2 or height < 2:
      raise ValueError("demo screen width and height must be at least 2")
    self.width = int(width)
    self.height = int(height)

    # 像素网格与画面尺寸固定，构造时一次生成，避免每个推理 step 重复分配相同 mgrid。
    self.y_grid, self.x_grid = np.mgrid[0:self.height, 0:self.width]

    # 归一化网格同样可跨帧复用，后续只需减去当前 cursor 坐标。
    self.normalized_x_grid = self.x_grid / (self.width - 1)
    self.normalized_y_grid = self.y_grid / (self.height - 1)

  def frame(self, intent: GuiIntent, state: GuiState) -> np.ndarray:
    # intent.target_x/y 是归一化坐标，先映射到离散像素点。
    tx = max(0, min(self.width - 1, int(round(intent.target_x * (self.width - 1)))))
    ty = max(0, min(self.height - 1, int(round(intent.target_y * (self.height - 1)))))

    # target_distance 是每个像素到离散目标点的欧氏距离。
    target_distance = np.hypot(self.x_grid - tx, self.y_grid - ty)

    # cursor_distance 在 [0, 1] 归一化坐标系中计算当前鼠标热力图。
    cursor_distance = np.hypot(
      self.normalized_x_grid - float(state.cursor_x),
      self.normalized_y_grid - float(state.cursor_y),
    )

    # 目标区域权重更大，鼠标区域权重较小；最后补回 [B=1, C=1, H, W]。
    heatmap = np.maximum(0.0, 1.0 - target_distance / 8.0) + np.maximum(0.0, 0.5 - cursor_distance)
    return np.clip(heatmap, 0.0, 1.0).astype(np.float32, copy=False)[None, None, :, :]
