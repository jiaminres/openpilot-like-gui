import numpy as np
import pytest

from guipilot.capture import DemoScreenSource
from guipilot.common.datatypes import GuiIntent, GuiState, IntentId


def test_demo_screen_reuses_fixed_coordinate_grids_between_frames():
  source = DemoScreenSource(width=16, height=8)
  x_grid = source.x_grid
  y_grid = source.y_grid
  intent = GuiIntent(IntentId.CLICK_TARGET, target_x=0.75, target_y=0.25)

  first = source.frame(intent, GuiState(cursor_x=0.1, cursor_y=0.2))
  second = source.frame(intent, GuiState(cursor_x=0.8, cursor_y=0.7))

  assert source.x_grid is x_grid
  assert source.y_grid is y_grid
  assert first.shape == (1, 1, 8, 16)
  assert first.dtype == np.float32
  assert not np.array_equal(first, second)


@pytest.mark.parametrize("width,height", ((16.5, 8), (16, True), ("16", 8)))
def test_demo_screen_rejects_non_integer_dimensions(width, height):
  with pytest.raises(ValueError, match="must be integers"):
    DemoScreenSource(width=width, height=height)
