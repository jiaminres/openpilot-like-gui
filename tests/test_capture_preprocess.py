import numpy as np
import pytest

from guipilot.capture import (
  QWEN_NATIVE_IMAGE_TOKEN_ID,
  qwen_smart_resize,
  rgb_frame_to_qwen_native_image_features,
  rgb_frames_to_yuv420_history_clips,
  rgb_pair_to_yuv420_12ch,
  rgb_to_yuv420_6ch,
)


def test_rgb_to_yuv420_6ch_splits_luma_and_downsamples_chroma():
  frame = np.array(
    [
      [[0, 0, 0], [10, 10, 10]],
      [[20, 20, 20], [30, 30, 30]],
    ],
    dtype=np.uint8,
  )

  yuv = rgb_to_yuv420_6ch(frame)

  assert yuv.shape == (6, 1, 1)
  np.testing.assert_array_equal(yuv[:, 0, 0], np.array([0, 10, 20, 30, 128, 128], dtype=np.uint8))


def test_rgb_pair_to_yuv420_12ch_concatenates_previous_and_current():
  previous = np.full((2, 2, 3), 10, dtype=np.uint8)
  current = np.full((2, 2, 3), 20, dtype=np.uint8)

  clip = rgb_pair_to_yuv420_12ch(previous, current)

  assert clip.shape == (12, 1, 1)
  np.testing.assert_array_equal(clip[:6, 0, 0], np.array([10, 10, 10, 10, 128, 128], dtype=np.uint8))
  np.testing.assert_array_equal(clip[6:, 0, 0], np.array([20, 20, 20, 20, 128, 128], dtype=np.uint8))


def test_rgb_frames_to_yuv420_history_clips_pairs_each_frame_with_previous():
  frames = [
    np.full((2, 2, 3), 10, dtype=np.uint8),
    np.full((2, 2, 3), 20, dtype=np.uint8),
    np.full((2, 2, 3), 30, dtype=np.uint8),
  ]

  clips = rgb_frames_to_yuv420_history_clips(frames)

  assert clips.shape == (3, 12, 1, 1)
  np.testing.assert_array_equal(clips[0, :6, 0, 0], clips[0, 6:, 0, 0])
  np.testing.assert_array_equal(clips[1, :6, 0, 0], np.array([10, 10, 10, 10, 128, 128], dtype=np.uint8))
  np.testing.assert_array_equal(clips[1, 6:, 0, 0], np.array([20, 20, 20, 20, 128, 128], dtype=np.uint8))
  np.testing.assert_array_equal(clips[2, :6, 0, 0], np.array([20, 20, 20, 20, 128, 128], dtype=np.uint8))
  np.testing.assert_array_equal(clips[2, 6:, 0, 0], np.array([30, 30, 30, 30, 128, 128], dtype=np.uint8))


def test_rgb_to_yuv420_6ch_rejects_bad_shapes():
  with pytest.raises(ValueError, match="H x W x 3"):
    rgb_to_yuv420_6ch(np.zeros((2, 2), dtype=np.uint8))
  with pytest.raises(ValueError, match="must be even"):
    rgb_to_yuv420_6ch(np.zeros((3, 2, 3), dtype=np.uint8))
  with pytest.raises(ValueError, match="frames cannot be empty"):
    rgb_frames_to_yuv420_history_clips([])

  # 生产视觉协议固定接收 uint8；float [0, 1] 不能被误当成 [0, 255] 再次归一化。
  with pytest.raises(ValueError, match="dtype must be uint8"):
    rgb_to_yuv420_6ch(np.zeros((2, 2, 3), dtype=np.float32))


def test_qwen_smart_resize_rejects_non_integer_dimensions():
  with pytest.raises(ValueError, match="height must be an integer"):
    qwen_smart_resize(32.5, 64)
  with pytest.raises(ValueError, match="factor must be an integer"):
    qwen_smart_resize(32, 64, factor=True)


def test_rgb_frame_to_qwen_native_image_features_builds_patch_tensor():
  frame = np.zeros((32, 32, 3), dtype=np.uint8)

  features = rgb_frame_to_qwen_native_image_features(frame)

  assert features.image_token_id == QWEN_NATIVE_IMAGE_TOKEN_ID
  assert features.image_grid_thw.tolist() == [1, 2, 2]
  assert features.image_token_count == 1
  assert features.pixel_values.shape == (4, 1536)
  assert features.pixel_values.dtype == np.float32
  assert np.isfinite(features.pixel_values).all()
  assert features.pixel_values.min() >= -1.0
  assert features.pixel_values.max() <= 1.0


def test_qwen_native_image_features_upscales_small_test_frames():
  frame = np.full((4, 8, 3), 128, dtype=np.uint8)

  features = rgb_frame_to_qwen_native_image_features(frame)

  assert qwen_smart_resize(4, 8) == (32, 32)
  assert features.image_grid_thw.tolist() == [1, 2, 2]
  assert features.pixel_values.shape == (4, 1536)
