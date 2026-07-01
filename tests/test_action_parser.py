import pytest

from guipilot.actions import GuiActionParseError, parse_gui_action_tokens
from guipilot.models.gui_tokens import gui_token_id


def test_parse_committed_relative_mouse_step():
  parsed = parse_gui_action_tokens(
    [
      gui_token_id(4),
      gui_token_id(4373),
      gui_token_id(8),
      gui_token_id(2191 + 540),
      gui_token_id(3215 + 490),
      gui_token_id(10 + 26),
      gui_token_id(10 + 7),
      gui_token_id(138),
      gui_token_id(5),
    ],
  )

  assert len(parsed.steps) == 1
  step = parsed.steps[0]
  assert step.dt_ms == 50
  assert step.mode == "relative_mouse"
  assert step.key_down_ids == (7, 26)
  assert step.mouse_buttons_down == ("left",)
  assert step.dx_bin == 540
  assert step.dy_bin == 490
  assert step.dx_units == 28
  assert step.dy_units == -22


def test_strict_parser_accepts_direct_key_token():
  parsed = parse_gui_action_tokens([gui_token_id(4), gui_token_id(10), gui_token_id(5)])

  assert parsed.steps[0].key_down_ids == (0,)


def test_strict_parser_rejects_motion_without_mode():
  with pytest.raises(GuiActionParseError):
    parse_gui_action_tokens([gui_token_id(4), gui_token_id(2191 + 512), gui_token_id(3215 + 512), gui_token_id(5)])


def test_nonstrict_parser_records_warning():
  parsed = parse_gui_action_tokens([gui_token_id(4), 123, gui_token_id(5)], strict=False)

  assert parsed.steps[0].key_down_ids == ()
  assert parsed.warnings
