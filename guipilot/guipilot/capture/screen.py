from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class ScreenCaptureRegion:
  # left/top 是屏幕捕获区域左上角坐标。
  left: int
  top: int

  # width/height 是捕获区域尺寸，必须为正。
  width: int
  height: int

  def __post_init__(self) -> None:
    # 捕获区域不能是空区域或反向区域。
    if self.width <= 0 or self.height <= 0:
      raise ValueError("screen capture region width and height must be positive")

  @property
  def bbox(self) -> tuple[int, int, int, int]:
    # Pillow ImageGrab 使用 (left, top, right, bottom) bbox。
    return (self.left, self.top, self.left + self.width, self.top + self.height)


class PillowScreenSource:
  """通过 Pillow ImageGrab 从本机桌面捕获 RGB 帧。"""

  def __init__(
    self,
    *,
    region: ScreenCaptureRegion | None = None,
    target_size: tuple[int, int] | None = None,
    grabber: Callable[[tuple[int, int, int, int] | None], Any] | None = None,
  ):
    # region=None 表示捕获整个屏幕。
    self.region = region

    # target_size 用于把捕获帧缩放到训练/推理期望尺寸。
    self.target_size = _validate_target_size(target_size)

    # grabber 允许测试注入假的 ImageGrab 函数。
    self._grabber = grabber or _pillow_grab

  def frame(self) -> np.ndarray:
    # 根据 region 决定传给 ImageGrab 的 bbox。
    image = self._grabber(self.region.bbox if self.region is not None else None)

    # 强制转为 RGB，避免截图源返回 RGBA/P 模式。
    image = image.convert("RGB")

    # 如果指定 target_size，则使用双线性缩放。
    if self.target_size is not None:
      image = image.resize(self.target_size, _pillow_bilinear_resample())

    # 输出 numpy uint8，形状为 [H, W, 3]。
    frame = np.asarray(image, dtype=np.uint8)
    _validate_rgb_frame(frame)
    return frame


class SyntheticRgbScreenSource:
  """用于测试和离线诊断的确定性 RGB 源。"""

  def __init__(self, *, width: int, height: int):
    # 复用 target_size 校验，保证宽高为正且为偶数。
    self.width, self.height = _validate_target_size((width, height))

  def frame(self, step_index: int = 0) -> np.ndarray:
    # x/y 生成稳定渐变背景。
    x = np.linspace(0, 255, self.width, dtype=np.uint8)
    y = np.linspace(0, 255, self.height, dtype=np.uint8)[:, None]

    # red/blue 随 step_index 改变，用于测试连续帧变化。
    red = np.broadcast_to((x.astype(np.uint16) + step_index * 17) % 256, (self.height, self.width)).astype(np.uint8)
    green = np.broadcast_to(y, (self.height, self.width)).astype(np.uint8)
    blue = np.full((self.height, self.width), (32 + step_index * 40) % 256, dtype=np.uint8)

    # 输出 [H, W, 3] RGB 图像。
    return np.stack([red, green, blue], axis=2)


def _pillow_grab(bbox: tuple[int, int, int, int] | None):
  # 延迟导入 Pillow，避免无截图需求的路径强依赖 ImageGrab。
  from PIL import ImageGrab

  return ImageGrab.grab(bbox=bbox)


def _pillow_bilinear_resample() -> int:
  # 延迟导入 Pillow Image，返回双线性重采样枚举。
  from PIL import Image

  return Image.Resampling.BILINEAR


def _validate_target_size(target_size: tuple[int, int] | None) -> tuple[int, int] | None:
  # None 表示不缩放。
  if target_size is None:
    return None

  # target_size 的顺序是 (width, height)。
  width, height = target_size

  # 尺寸必须为正。
  if width <= 0 or height <= 0:
    raise ValueError("target_size width and height must be positive")

  # openpilot_like YUV420 预处理要求最终高宽为偶数。
  if width % 2 or height % 2:
    raise ValueError("target_size width and height must be even")
  return (int(width), int(height))


def _validate_rgb_frame(frame: np.ndarray) -> None:
  # 截图帧必须是 [H, W, 3] RGB。
  if frame.ndim != 3 or frame.shape[2] != 3:
    raise ValueError("screen capture frame must have shape H x W x 3")
