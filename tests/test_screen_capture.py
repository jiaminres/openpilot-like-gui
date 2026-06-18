import numpy as np
import pytest
from PIL import Image

from guipilot.capture import PillowScreenSource, ScreenCaptureRegion


def test_screen_capture_region_bbox():
  region = ScreenCaptureRegion(left=10, top=20, width=30, height=40)

  assert region.bbox == (10, 20, 40, 60)


def test_pillow_screen_source_returns_rgb_uint8_frame_and_passes_bbox():
  seen_bboxes = []

  def grabber(bbox):
    seen_bboxes.append(bbox)
    return Image.fromarray(np.full((8, 16, 4), [1, 2, 3, 255], dtype=np.uint8), mode="RGBA")

  source = PillowScreenSource(region=ScreenCaptureRegion(1, 2, 16, 8), grabber=grabber)

  frame = source.frame()

  assert seen_bboxes == [(1, 2, 17, 10)]
  assert frame.shape == (8, 16, 3)
  assert frame.dtype == np.uint8
  np.testing.assert_array_equal(frame[0, 0], np.array([1, 2, 3], dtype=np.uint8))


def test_pillow_screen_source_resizes_to_even_target_size():
  def grabber(bbox):
    assert bbox is None
    return Image.fromarray(np.zeros((4, 8, 3), dtype=np.uint8), mode="RGB")

  source = PillowScreenSource(target_size=(16, 8), grabber=grabber)

  assert source.frame().shape == (8, 16, 3)


def test_pillow_screen_source_rejects_odd_target_size_but_allows_raw_odd_capture():
  with pytest.raises(ValueError, match="must be even"):
    PillowScreenSource(target_size=(15, 8), grabber=lambda bbox: None)

  source = PillowScreenSource(grabber=lambda bbox: Image.fromarray(np.zeros((7, 16, 3), dtype=np.uint8), mode="RGB"))

  assert source.frame().shape == (7, 16, 3)
