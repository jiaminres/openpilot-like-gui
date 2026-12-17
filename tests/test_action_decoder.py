from guipilot.actions import GuiActionDecodeConfig, decode_gui_action_from_provider, decode_gui_action_logits
import pytest

from guipilot.models.gui_tokens import (
  GUI_BASE_TOKEN_ID,
  INTENTION_BEGIN_TOKEN_ID,
  INTENTION_END_TOKEN_ID,
  gui_token_id,
)


def test_constrained_decoder_outputs_valid_relative_mouse_action():
  result = decode_gui_action_logits(
    [
      _scores(4373),  # dt 50ms
      _scores(8, 999),  # relative mouse, ignores non-GUI token
      _scores(2191 + 540),
      _scores(3215 + 490),
      _scores(10 + 7),
      _scores(138),
      _scores(5),
    ]
  )

  assert result.token_offsets == (
    4,
    4373,
    8,
    2191 + 540,
    3215 + 490,
    10 + 7,
    138,
    5,
  )
  assert len(result.controls) == 1
  control = result.controls[0]
  assert control.mouse_dx == 28
  assert control.mouse_dy == -22
  assert control.keys_down == ["gui_key_007"]
  assert control.mouse_buttons_down == ["left"]


def test_constrained_decoder_can_emit_empty_wait_step():
  result = decode_gui_action_logits(
    [
      _scores(4373),
      _scores(5),
    ]
  )

  assert result.token_offsets == (4, 4373, 5)
  control = result.controls[0]
  assert control.mouse_dx == 0
  assert control.mouse_dy == 0
  assert control.keys_down == []
  assert control.mouse_buttons_down == []


def test_constrained_decoder_respects_key_limit():
  result = decode_gui_action_logits(
    [
      _scores(4373),
      _scores(10 + 7),
      _scores(5),
    ],
    config=GuiActionDecodeConfig(max_keys_per_step=1, max_mouse_buttons_per_step=0),
  )

  assert result.token_offsets == (4, 4373, 10 + 7, 5)
  assert result.controls[0].keys_down == ["gui_key_007"]


def test_constrained_decoder_rejects_short_logits_sequence():
  try:
    decode_gui_action_logits([_scores(4373)])
  except ValueError as exc:
    assert "Not enough logits" in str(exc)
  else:
    raise AssertionError("decoder should reject incomplete logits")


def test_constrained_decoder_rejects_sparse_position_without_finite_allowed_score():
  with pytest.raises(ValueError, match="no finite allowed token score"):
    decode_gui_action_logits([{}])


def test_constrained_decoder_can_pull_logits_from_incremental_provider():
  calls = []
  best_by_state = {
    "step_0.dt": 4373,
    "step_0.item_0": 8,
    "step_0.dx": 2191 + 512,
    "step_0.dy": 3215 + 520,
    "step_0.item_1": 5,
  }

  def provider(request):
    calls.append(request)
    assert gui_token_id(best_by_state[request.state]) in request.allowed_token_ids
    return _scores(best_by_state[request.state])

  result = decode_gui_action_from_provider(provider)

  assert result.token_offsets == (4, 4373, 8, 2191 + 512, 3215 + 520, 5)
  assert [call.state for call in calls] == list(best_by_state)
  assert calls[0].prefix_token_ids == (gui_token_id(4),)
  assert calls[1].prefix_token_ids == (gui_token_id(4), gui_token_id(4373))
  assert calls[-1].prefix_token_ids[-1] == gui_token_id(3215 + 520)
  assert {7, 8, 9, 5}.issubset(set(calls[1].allowed_token_offsets))
  assert result.controls[0].mouse_dy == 8


def test_constrained_decoder_keeps_pre_action_prefix_out_of_control_plan():
  calls = []
  best_by_state = {
    "step_0.dt": 4373,
    "step_0.item_0": 5,
  }

  def provider(request):
    calls.append(request)
    return _scores(best_by_state[request.state])

  result = decode_gui_action_from_provider(
    provider,
    config=GuiActionDecodeConfig(pre_action_token_ids=(INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID)),
  )

  assert result.token_offsets == (
    INTENTION_BEGIN_TOKEN_ID - GUI_BASE_TOKEN_ID,
    INTENTION_END_TOKEN_ID - GUI_BASE_TOKEN_ID,
    4,
    4373,
    5,
  )
  assert calls[0].prefix_token_ids == (
    INTENTION_BEGIN_TOKEN_ID,
    INTENTION_END_TOKEN_ID,
    gui_token_id(4),
  )
  assert result.controls[0].mouse_dx == 0
  assert result.controls[0].mouse_dy == 0


def _scores(best_offset: int, *extra_offsets: int) -> dict[int, float]:
  scores = {gui_token_id(best_offset): 10.0}
  for offset in extra_offsets:
    token_id = offset if offset >= 248_320 else gui_token_id(offset)
    scores[token_id] = 20.0
  return scores
