from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class ScreenCaptureRegion:
  left: int
  top: int
  width: int
  height: int

  def __post_init__(self) -> None:
    if self.width <= 0 or self.height <= 0:
      raise ValueError("screen capture region width and height must be positive")

  @property
  def bbox(self) -> tuple[int, int, int, int]:
    return (self.left, self.top, self.left + self.width, self.top + self.height)


class PillowScreenSource:
  """Capture RGB frames from the local desktop through Pillow ImageGrab."""

  def __init__(
    self,
    *,
    region: ScreenCaptureRegion | None = None,
    target_size: tuple[int, int] | None = None,
    grabber: Callable[[tuple[int, int, int, int] | None], Any] | None = None,
  ):
    self.region = region
    self.target_size = _validate_target_size(target_size)
    self._grabber = grabber or _pillow_grab

  def frame(self) -> np.ndarray:
    image = self._grabber(self.region.bbox if self.region is not None else None)
    image = image.convert("RGB")
    if self.target_size is not None:
      image = image.resize(self.target_size, _pillow_bilinear_resample())
    frame = np.asarray(image, dtype=np.uint8)
    _validate_rgb_frame(frame)
    return frame


class SyntheticRgbScreenSource:
  """Deterministic RGB source for tests and offline smoke commands."""

  def __init__(self, *, width: int, height: int):
    self.width, self.height = _validate_target_size((width, height))

  def frame(self, step_index: int = 0) -> np.ndarray:
    x = np.linspace(0, 255, self.width, dtype=np.uint8)
    y = np.linspace(0, 255, self.height, dtype=np.uint8)[:, None]
    red = np.broadcast_to((x.astype(np.uint16) + step_index * 17) % 256, (self.height, self.width)).astype(np.uint8)
    green = np.broadcast_to(y, (self.height, self.width)).astype(np.uint8)
    blue = np.full((self.height, self.width), (32 + step_index * 40) % 256, dtype=np.uint8)
    return np.stack([red, green, blue], axis=2)


def _pillow_grab(bbox: tuple[int, int, int, int] | None):
  from PIL import ImageGrab

  return ImageGrab.grab(bbox=bbox)


def _pillow_bilinear_resample() -> int:
  from PIL import Image

  return Image.Resampling.BILINEAR


def _validate_target_size(target_size: tuple[int, int] | None) -> tuple[int, int] | None:
  if target_size is None:
    return None
  width, height = target_size
  if width <= 0 or height <= 0:
    raise ValueError("target_size width and height must be positive")
  if width % 2 or height % 2:
    raise ValueError("target_size width and height must be even")
  return (int(width), int(height))


def _validate_rgb_frame(frame: np.ndarray) -> None:
  if frame.ndim != 3 or frame.shape[2] != 3:
    raise ValueError("screen capture frame must have shape H x W x 3")
