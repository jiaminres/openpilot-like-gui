from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np


QWEN_NATIVE_IMAGE_TOKEN_ID = 248_056


@dataclass(frozen=True, slots=True)
class QwenNativeImageFeatures:
  pixel_values: np.ndarray
  image_grid_thw: np.ndarray
  image_token_id: int = QWEN_NATIVE_IMAGE_TOKEN_ID

  @property
  def image_token_count(self) -> int:
    return int(np.prod(self.image_grid_thw) // (2 * 2))


def rgb_to_yuv420_6ch(frame: np.ndarray) -> np.ndarray:
  """Convert an RGB frame to openpilot-style 6-channel YUV420 layout.

  Input shape is H x W x 3 with even H/W.
  Output shape is 6 x H/2 x W/2:
    Y00, Y01, Y10, Y11, U, V
  """
  rgb = _validate_rgb_frame(frame)
  height, width, _ = rgb.shape
  if height % 2 or width % 2:
    raise ValueError("RGB frame height and width must be even for YUV420 conversion")

  rgb_f = rgb.astype(np.float32, copy=False)
  r = rgb_f[:, :, 0]
  g = rgb_f[:, :, 1]
  b = rgb_f[:, :, 2]

  y = 0.299 * r + 0.587 * g + 0.114 * b
  u = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
  v = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0

  y00 = y[0::2, 0::2]
  y01 = y[0::2, 1::2]
  y10 = y[1::2, 0::2]
  y11 = y[1::2, 1::2]
  u420 = _downsample_2x2(u)
  v420 = _downsample_2x2(v)
  return _clip_uint8(np.stack([y00, y01, y10, y11, u420, v420], axis=0))


def rgb_pair_to_yuv420_12ch(previous_frame: np.ndarray, current_frame: np.ndarray) -> np.ndarray:
  previous = rgb_to_yuv420_6ch(previous_frame)
  current = rgb_to_yuv420_6ch(current_frame)
  if previous.shape != current.shape:
    raise ValueError(f"frame pair converted shapes differ: {previous.shape} != {current.shape}")
  return np.concatenate([previous, current], axis=0)


def rgb_frames_to_yuv420_history_clips(frames: Sequence[np.ndarray]) -> np.ndarray:
  if not frames:
    raise ValueError("frames cannot be empty")
  clips: list[np.ndarray] = []
  previous = frames[0]
  for frame in frames:
    clips.append(rgb_pair_to_yuv420_12ch(previous, frame))
    previous = frame
  return np.stack(clips, axis=0)


def rgb_frame_to_qwen_native_image_features(
  frame: np.ndarray,
  *,
  patch_size: int = 16,
  temporal_patch_size: int = 2,
  merge_size: int = 2,
  min_pixels: int = 32 * 32,
  max_pixels: int = 32 * 32 * 768,
  image_token_id: int = QWEN_NATIVE_IMAGE_TOKEN_ID,
) -> QwenNativeImageFeatures:
  rgb = _validate_rgb_frame(frame)
  if patch_size <= 0:
    raise ValueError("patch_size must be positive")
  if temporal_patch_size <= 0:
    raise ValueError("temporal_patch_size must be positive")
  if merge_size <= 0:
    raise ValueError("merge_size must be positive")
  height, width, _ = rgb.shape
  resized_height, resized_width = qwen_smart_resize(
    height,
    width,
    factor=patch_size * merge_size,
    min_pixels=min_pixels,
    max_pixels=max_pixels,
  )
  resized = _resize_rgb_frame(rgb, resized_height, resized_width)
  patches = resized.astype(np.float32, copy=False) / 255.0
  patches = (patches - 0.5) / 0.5
  patches = np.transpose(patches, (2, 0, 1))
  channel = patches.shape[0]
  grid_h = resized_height // patch_size
  grid_w = resized_width // patch_size
  patches = patches.reshape(
    channel,
    grid_h // merge_size,
    merge_size,
    patch_size,
    grid_w // merge_size,
    merge_size,
    patch_size,
  )
  patches = np.transpose(patches, (1, 4, 2, 5, 0, 3, 6))
  flatten_patches = (
    np.expand_dims(patches, axis=5)
    .repeat(temporal_patch_size, axis=5)
    .reshape(grid_h * grid_w, channel * temporal_patch_size * patch_size * patch_size)
  )
  return QwenNativeImageFeatures(
    pixel_values=flatten_patches.astype(np.float32, copy=False),
    image_grid_thw=np.array([1, grid_h, grid_w], dtype=np.int64),
    image_token_id=image_token_id,
  )


def qwen_smart_resize(
  height: int,
  width: int,
  *,
  factor: int = 32,
  min_pixels: int = 32 * 32,
  max_pixels: int = 32 * 32 * 768,
) -> tuple[int, int]:
  if factor <= 0:
    raise ValueError("factor must be positive")
  if height <= 0 or width <= 0:
    raise ValueError("height and width must be positive")
  if min_pixels <= 0 or max_pixels <= 0:
    raise ValueError("min_pixels and max_pixels must be positive")
  if min_pixels > max_pixels:
    raise ValueError("min_pixels cannot exceed max_pixels")
  if max(height, width) / min(height, width) > 200:
    raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
  h_bar = max(factor, round(height / factor) * factor)
  w_bar = max(factor, round(width / factor) * factor)
  if h_bar * w_bar > max_pixels:
    beta = math.sqrt((height * width) / max_pixels)
    h_bar = max(factor, math.floor(height / beta / factor) * factor)
    w_bar = max(factor, math.floor(width / beta / factor) * factor)
  elif h_bar * w_bar < min_pixels:
    beta = math.sqrt(min_pixels / (height * width))
    h_bar = math.ceil(height * beta / factor) * factor
    w_bar = math.ceil(width * beta / factor) * factor
  return h_bar, w_bar


def _validate_rgb_frame(frame: np.ndarray) -> np.ndarray:
  array = np.asarray(frame)
  if array.ndim != 3 or array.shape[2] != 3:
    raise ValueError("RGB frame must have shape H x W x 3")
  if not np.issubdtype(array.dtype, np.integer) and not np.issubdtype(array.dtype, np.floating):
    raise ValueError("RGB frame dtype must be numeric")
  return array


def _resize_rgb_frame(frame: np.ndarray, height: int, width: int) -> np.ndarray:
  if frame.shape[0] == height and frame.shape[1] == width:
    return frame
  try:
    from PIL import Image
  except ImportError as exc:
    raise RuntimeError("Pillow is required to resize Qwen native image inputs") from exc
  image = Image.fromarray(_clip_uint8(frame))
  resized = image.resize((width, height), resample=Image.Resampling.BICUBIC)
  return np.asarray(resized, dtype=np.uint8)


def _downsample_2x2(channel: np.ndarray) -> np.ndarray:
  return (
    channel[0::2, 0::2]
    + channel[0::2, 1::2]
    + channel[1::2, 0::2]
    + channel[1::2, 1::2]
  ) * 0.25


def _clip_uint8(values: np.ndarray) -> np.ndarray:
  return np.rint(np.clip(values, 0.0, 255.0)).astype(np.uint8)
