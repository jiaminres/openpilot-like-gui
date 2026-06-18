from types import SimpleNamespace

import pytest
import torch

from guipilot.inference import (
  GuiVisualMemorySlot,
  QwenActionLogitsProvider,
  build_gui_prompt,
  generate_gui_action_from_model,
  generate_gui_action_from_prompt,
)
from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE, INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID, gui_token_id


def test_generate_gui_action_from_model_uses_prompt_plus_generated_prefix():
  prompt = (101, 102, 103)
  model = ScriptedLogitModel(
    [
      4399,
      34,
      15,
      18,
      2217 + 520,
      3241 + 512,
      21,
    ]
  )

  result = generate_gui_action_from_model(model, prompt, device="cpu")

  assert result.token_offsets == (4406, 4407, 11, 27, 4399, 34, 15, 18, 2217 + 520, 3241 + 512, 21, 28, 12)
  assert model.input_id_history[0] == [
    101,
    102,
    103,
    INTENTION_BEGIN_TOKEN_ID,
    INTENTION_END_TOKEN_ID,
    gui_token_id(11),
    gui_token_id(27),
  ]
  assert model.input_id_history[1] == [
    101,
    102,
    103,
    INTENTION_BEGIN_TOKEN_ID,
    INTENTION_END_TOKEN_ID,
    gui_token_id(11),
    gui_token_id(27),
    gui_token_id(4399),
  ]
  assert model.input_id_history[-1][-1] == gui_token_id(3241 + 512)
  assert result.control_plan.controls[0].mouse_dx == 8
  assert result.control_plan.controls[0].mouse_dy == 0


def test_generate_gui_action_from_prompt_uses_structured_prefix():
  prompt = build_gui_prompt(task_token_ids=[101, 102, 103], include_current_image_block=True)
  model = ScriptedLogitModel([4399, 34, 15, 18, 2217 + 512, 3241 + 512, 21])

  result = generate_gui_action_from_prompt(model, prompt, device="cpu")

  assert result.token_offsets == (4406, 4407, 11, 27, 4399, 34, 15, 18, 2217 + 512, 3241 + 512, 21, 28, 12)
  assert model.input_id_history[0][:2] == [gui_token_id(0), gui_token_id(2)]
  assert model.input_id_history[0][2:5] == [101, 102, 103]
  assert model.input_id_history[0][-4:] == [
    INTENTION_BEGIN_TOKEN_ID,
    INTENTION_END_TOKEN_ID,
    gui_token_id(11),
    gui_token_id(27),
  ]


def test_generate_gui_action_from_prompt_passes_visual_memory_metadata():
  prompt = build_gui_prompt(
    task_token_ids=[101],
    visual_memory_slots=[GuiVisualMemorySlot(dt_ms=50, frame_index=3), GuiVisualMemorySlot(dt_ms=100, frame_index=4)],
  )
  history_clips = torch.zeros((1, 2, 12, 4, 4), dtype=torch.uint8)
  pixel_values = torch.ones((1, 3, 2, 2), dtype=torch.float32)
  model = MemoryAwareScriptedLogitModel([4399, 34, 15, 18, 2217 + 512, 3241 + 512, 21])

  result = generate_gui_action_from_prompt(
    model,
    prompt,
    history_clips=history_clips,
    model_kwargs={"pixel_values": pixel_values},
    device="cpu",
  )

  assert result.control_plan.controls[0].mouse_dx == 0
  assert model.memory_call_count == 7
  assert model.last_frame_indices == [[3, 4]]
  assert model.last_dt_buckets == [[4, 6]]
  assert model.last_history_shape == (1, 2, 12, 4, 4)
  assert model.last_pixel_values_shape == (1, 3, 2, 2)


def test_qwen_action_logits_provider_rejects_history_clip_slot_mismatch():
  prompt = build_gui_prompt(task_token_ids=[101], visual_memory_slots=[GuiVisualMemorySlot(dt_ms=50)])
  provider = QwenActionLogitsProvider.from_prompt(
    ScriptedLogitModel([4399]),
    prompt,
    history_clips=torch.zeros((1, 2, 12, 4, 4), dtype=torch.uint8),
  )

  with pytest.raises(ValueError, match="history_clips memory slots 2 != prompt visual memory slots 1"):
    provider(SimpleNamespace(prefix_token_ids=(gui_token_id(11),), state="x", allowed_token_ids=(gui_token_id(12),)))


def test_qwen_action_logits_provider_rejects_managed_model_kwargs_override():
  prompt = build_gui_prompt(task_token_ids=[101])
  provider = QwenActionLogitsProvider.from_prompt(
    ScriptedLogitModel([4399]),
    prompt,
    model_kwargs={"input_ids": torch.zeros((1, 1), dtype=torch.long)},
  )

  with pytest.raises(ValueError, match="cannot override provider-managed arguments"):
    provider(SimpleNamespace(prefix_token_ids=(gui_token_id(11),), state="x", allowed_token_ids=(gui_token_id(12),)))


def test_qwen_action_logits_provider_rejects_empty_prompt():
  try:
    QwenActionLogitsProvider.from_sequences(object(), [])
  except ValueError as exc:
    assert "prompt_token_ids cannot be empty" in str(exc)
  else:
    raise AssertionError("empty prompt should be rejected")


def test_qwen_action_logits_provider_rejects_bad_logits_shape():
  provider = QwenActionLogitsProvider.from_sequences(BadShapeModel(), [1])

  try:
    provider(SimpleNamespace(prefix_token_ids=(gui_token_id(11),), state="x", allowed_token_ids=(gui_token_id(12),)))
  except ValueError as exc:
    assert "logits must have shape" in str(exc)
  else:
    raise AssertionError("bad logits shape should be rejected")


class ScriptedLogitModel:
  def __init__(self, best_offsets):
    self.best_offsets = list(best_offsets)
    self.input_id_history = []
    self.call_index = 0

  def __call__(self, *, input_ids, attention_mask, logits_to_keep):
    assert logits_to_keep == 1
    assert attention_mask.shape == input_ids.shape
    self.input_id_history.append(input_ids[0].detach().cpu().tolist())
    logits = torch.full((1, 1, FINAL_VOCAB_SIZE), -1000.0, dtype=torch.float32)
    logits[0, 0, 0] = 1000.0
    logits[0, 0, gui_token_id(self.best_offsets[self.call_index])] = 10.0
    self.call_index += 1
    return SimpleNamespace(logits=logits)


class MemoryAwareScriptedLogitModel(ScriptedLogitModel):
  def __init__(self, best_offsets):
    super().__init__(best_offsets)
    self.memory_call_count = 0
    self.last_frame_indices = None
    self.last_dt_buckets = None
    self.last_history_shape = None
    self.last_pixel_values_shape = None

  def __call__(self, *, input_ids, attention_mask, logits_to_keep, history_clips, frame_indices, dt_buckets, pixel_values):
    self.memory_call_count += 1
    self.last_frame_indices = frame_indices.detach().cpu().tolist()
    self.last_dt_buckets = dt_buckets.detach().cpu().tolist()
    self.last_history_shape = tuple(history_clips.shape)
    self.last_pixel_values_shape = tuple(pixel_values.shape)
    return super().__call__(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep)


class BadShapeModel:
  def __call__(self, *, input_ids, attention_mask, logits_to_keep):
    return SimpleNamespace(logits=torch.zeros((FINAL_VOCAB_SIZE,), dtype=torch.float32))
