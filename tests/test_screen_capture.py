import numpy as np
import pytest
from PIL import Image, ImageGrab

from guipilot.capture import PillowScreenSource, ScreenCaptureRegion
import guipilot.capture.screen as screen_module


def test_screen_capture_region_bbox():
  region = ScreenCaptureRegion(left=10, top=20, width=30, height=40)

  assert region.bbox == (10, 20, 40, 60)


@pytest.mark.parametrize(
  "kwargs",
  (
    {"left": 1.5, "top": 0, "width": 10, "height": 10},
    {"left": 0, "top": False, "width": 10, "height": 10},
    {"left": 0, "top": 0, "width": "10", "height": 10},
  ),
)
def test_screen_capture_region_rejects_non_integer_coordinates(kwargs):
  with pytest.raises(ValueError, match="must be an integer"):
    ScreenCaptureRegion(**kwargs)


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

  with pytest.raises(ValueError, match="must be integers"):
    PillowScreenSource(target_size=(16.0, 8), grabber=lambda bbox: None)

  source = PillowScreenSource(grabber=lambda bbox: Image.fromarray(np.zeros((7, 16, 3), dtype=np.uint8), mode="RGB"))

  assert source.frame().shape == (7, 16, 3)


def test_pillow_screen_source_closes_grabbed_image_after_copy():
  class TrackedImage:
    def __init__(self):
      self.array = np.zeros((8, 16, 3), dtype=np.uint8)
      self.closed = False

    def convert(self, mode):
      assert mode == "RGB"
      return self

    def __array__(self, dtype=None, copy=None):
      return np.array(self.array, dtype=dtype, copy=True if copy is None else copy)

    def close(self):
      self.closed = True

  image = TrackedImage()
  source = PillowScreenSource(grabber=lambda _bbox: image)

  frame = source.frame()

  assert image.closed is True
  assert frame.shape == (8, 16, 3)


def test_default_pillow_grabber_includes_negative_coordinate_windows_monitors(monkeypatch):
  # Windows 虚拟桌面的副屏可能位于主屏左侧，ImageGrab 必须显式启用 all_screens。
  captured: dict[str, object] = {}
  image = Image.fromarray(np.zeros((8, 16, 3), dtype=np.uint8), mode="RGB")

  def fake_grab(**kwargs):
    captured.update(kwargs)
    return image

  monkeypatch.setattr(screen_module.sys, "platform", "win32")
  monkeypatch.setattr(ImageGrab, "grab", fake_grab)

  result = screen_module._pillow_grab((-10, 2, 6, 10))

  assert result is image
  assert captured == {"bbox": (-10, 2, 6, 10), "all_screens": True}
