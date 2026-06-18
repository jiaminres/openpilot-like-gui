from guipilot.actions import GuiActionDecodeConfig, decode_gui_action_from_provider, decode_gui_action_logits
from guipilot.models.gui_tokens import INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID, gui_token_id


def test_constrained_decoder_outputs_valid_relative_mouse_action():
  result = decode_gui_action_logits(
    [
      _scores(4399),  # dt 50ms
      _scores(34, 999),  # relative mouse, ignores non-GUI token
      _scores(13),  # keys begin
      _scores(36 + 7),
      _scores(14),
      _scores(16),  # mouse buttons begin
      _scores(164),
      _scores(17),
      _scores(2217 + 540),
      _scores(3241 + 490),
      _scores(21),  # commit
    ]
  )

  assert result.token_offsets == (
    11,
    27,
    4399,
    34,
    13,
    36 + 7,
    14,
    16,
    164,
    17,
    2217 + 540,
    3241 + 490,
    21,
    28,
    12,
  )
  assert len(result.control_plan.controls) == 1
  control = result.control_plan.controls[0]
  assert control.mouse_dx == 28
  assert control.mouse_dy == -22
  assert control.keys_down == ["gui_key_007"]
  assert control.mouse_buttons_down == ["left"]


def test_constrained_decoder_release_all_skips_motion_fields():
  result = decode_gui_action_logits(
    [
      _scores(4399),
      _scores(20),
      _scores(21),
    ]
  )

  assert result.token_offsets == (11, 27, 4399, 20, 21, 28, 12)
  control = result.control_plan.controls[0]
  assert control.release_all is True
  assert control.reason == "action_release_all"


def test_constrained_decoder_forces_key_block_close_at_limit():
  result = decode_gui_action_logits(
    [
      _scores(4399),
      _scores(34),
      _scores(13),
      _scores(36 + 7),
      _scores(18),
      _scores(2217 + 512),
      _scores(3241 + 512),
      _scores(21),
    ],
    config=GuiActionDecodeConfig(max_keys_per_step=1),
  )

  assert result.token_offsets[4:7] == (13, 36 + 7, 14)
  assert any(trace.state == "step_0.keys.forced_end" and trace.forced for trace in result.traces)
  assert result.control_plan.controls[0].keys_down == ["gui_key_007"]


def test_constrained_decoder_stops_after_cancel():
  result = decode_gui_action_logits(
    [
      _scores(4399),
      _scores(32),
      _scores(15),
      _scores(18),
      _scores(22),
    ],
    config=GuiActionDecodeConfig(max_steps=3),
  )

  assert result.token_offsets == (11, 27, 4399, 32, 15, 18, 22, 28, 12)
  assert result.control_plan.controls[0].safety_stop is True
  assert result.control_plan.controls[0].reason == "action_cancel"


def test_constrained_decoder_rejects_short_logits_sequence():
  try:
    decode_gui_action_logits([_scores(4399)])
  except ValueError as exc:
    assert "Not enough logits" in str(exc)
  else:
    raise AssertionError("decoder should reject incomplete logits")


def test_constrained_decoder_can_pull_logits_from_incremental_provider():
  calls = []
  best_by_state = {
    "step_0.dt": 4399,
    "step_0.mode_or_operation": 34,
    "step_0.keys.open_or_none": 15,
    "step_0.mouse.open_or_none": 18,
    "step_0.dx": 2217 + 512,
    "step_0.dy": 3241 + 520,
    "step_0.exec": 21,
  }

  def provider(request):
    calls.append(request)
    assert gui_token_id(best_by_state[request.state]) in request.allowed_token_ids
    return _scores(best_by_state[request.state])

  result = decode_gui_action_from_provider(provider)

  assert result.token_offsets == (11, 27, 4399, 34, 15, 18, 2217 + 512, 3241 + 520, 21, 28, 12)
  assert [call.state for call in calls] == list(best_by_state)
  assert calls[0].prefix_token_ids == (gui_token_id(11), gui_token_id(27))
  assert calls[1].prefix_token_ids == (gui_token_id(11), gui_token_id(27), gui_token_id(4399))
  assert calls[-1].prefix_token_ids[-1] == gui_token_id(3241 + 520)
  assert calls[1].allowed_token_offsets == (32, 33, 34, 35, 19, 20, 24)
  assert result.control_plan.controls[0].mouse_dy == 8


def test_constrained_decoder_keeps_pre_action_prefix_out_of_control_plan():
  calls = []
  best_by_state = {
    "step_0.dt": 4399,
    "step_0.mode_or_operation": 34,
    "step_0.keys.open_or_none": 15,
    "step_0.mouse.open_or_none": 18,
    "step_0.dx": 2217 + 512,
    "step_0.dy": 3241 + 512,
    "step_0.exec": 21,
  }

  def provider(request):
    calls.append(request)
    return _scores(best_by_state[request.state])

  result = decode_gui_action_from_provider(
    provider,
    config=GuiActionDecodeConfig(pre_action_token_ids=(INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID)),
  )

  assert result.token_offsets[:4] == (4406, 4407, 11, 27)
  assert calls[0].prefix_token_ids == (
    INTENTION_BEGIN_TOKEN_ID,
    INTENTION_END_TOKEN_ID,
    gui_token_id(11),
    gui_token_id(27),
  )
  assert result.control_plan.controls[0].mouse_dx == 0
  assert result.control_plan.controls[0].mouse_dy == 0


def _scores(best_offset: int, *extra_offsets: int) -> dict[int, float]:
  scores = {gui_token_id(best_offset): 10.0}
  for offset in extra_offsets:
    token_id = offset if offset < 248_320 else gui_token_id(offset)
    scores[token_id] = 20.0
  return scores
