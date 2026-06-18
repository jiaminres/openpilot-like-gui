import pytest

from guipilot.actions import GuiActionParseError, parse_gui_action_tokens
from guipilot.models.gui_tokens import gui_token_id


def test_parse_committed_relative_mouse_step():
  parsed = parse_gui_action_tokens(
    [
      gui_token_id(11),
      gui_token_id(27),
      gui_token_id(4399),
      gui_token_id(34),
      gui_token_id(13),
      gui_token_id(36 + 26),
      gui_token_id(36 + 7),
      gui_token_id(14),
      gui_token_id(16),
      gui_token_id(164),
      gui_token_id(17),
      gui_token_id(2217 + 540),
      gui_token_id(3241 + 490),
      gui_token_id(21),
      gui_token_id(28),
      gui_token_id(12),
    ],
    require_commit=True,
  )

  assert parsed.stopped_by_action_end is True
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
  assert step.commit is True


def test_strict_parser_rejects_key_outside_block():
  with pytest.raises(GuiActionParseError):
    parse_gui_action_tokens([gui_token_id(27), gui_token_id(36), gui_token_id(28)])


def test_nonstrict_parser_records_warning():
  parsed = parse_gui_action_tokens([gui_token_id(27), gui_token_id(36), gui_token_id(28)], strict=False)

  assert parsed.steps[0].key_down_ids == (0,)
  assert parsed.warnings
