from types import SimpleNamespace

import pytest
import torch

from guipilot.inference import (
  QwenActionLogitsProvider,
  build_gui_prompt,
  generate_gui_action_from_model,
  generate_gui_action_from_prompt,
)
from guipilot.models.gui_tokens import (
  FINAL_VOCAB_SIZE,
  GUI_ACTION_STEP_BEGIN,
  INTENTION_BEGIN_TOKEN_ID,
  INTENTION_END_TOKEN_ID,
  gui_token_id,
)


def test_generate_gui_action_from_model_uses_prompt_plus_generated_prefix():
  prompt = (101, 102, 103)
  model = ScriptedLogitModel(
    [
      4,
      4373,
      8,
      2191 + 520,
      3215 + 512,
      5,
    ]
  )

  result = generate_gui_action_from_model(model, prompt, device="cpu")

  assert result.token_offsets == (
    4,
    4373,
    8,
    2191 + 520,
    3215 + 512,
    5,
  )
  assert model.input_id_history[0] == [101, 102, 103]
  assert model.input_id_history[1] == [
    101,
    102,
    103,
    gui_token_id(4),
  ]
  assert model.input_id_history[-1][-1] == gui_token_id(3215 + 512)
  assert result.controls[0].mouse_dx == 8
  assert result.controls[0].mouse_dy == 0


def test_generate_gui_action_from_prompt_uses_structured_prefix():
  prompt = build_gui_prompt(task_token_ids=[101, 102, 103], include_current_image_block=True)
  model = ScriptedLogitModel([4, 4373, 8, 2191 + 512, 3215 + 512, 5])

  result = generate_gui_action_from_prompt(model, prompt, device="cpu")

  assert result.token_offsets == (
    4,
    4373,
    8,
    2191 + 512,
    3215 + 512,
    5,
  )
  assert model.input_id_history[0][0] == gui_token_id(0)
  assert model.input_id_history[0][1:4] == [101, 102, 103]
  assert model.input_id_history[0][-1] != gui_token_id(4)
  assert model.input_id_history[1][-1] == gui_token_id(4)


def test_generate_gui_action_from_prompt_passes_visual_memory_metadata():
  prompt = build_gui_prompt(
    task_token_ids=[101],
    visual_memory_frame_indices=[3, 4],
  )
  history_clips = torch.zeros((1, 2, 12, 4, 4), dtype=torch.uint8)
  pixel_values = torch.ones((1, 3, 2, 2), dtype=torch.float32)
  model = MemoryAwareScriptedLogitModel([4, 4373, 8, 2191 + 512, 3215 + 512, 5])

  result = generate_gui_action_from_prompt(
    model,
    prompt,
    history_clips=history_clips,
    model_kwargs={"pixel_values": pixel_values},
    device="cpu",
  )

  assert result.controls[0].mouse_dx == 0
  assert model.memory_call_count == 6
  assert model.last_frame_indices == [[3, 4]]
  assert model.last_history_shape == (1, 2, 12, 4, 4)
  assert model.last_pixel_values_shape == (1, 3, 2, 2)


def test_qwen_action_logits_provider_rejects_history_clip_slot_mismatch():
  prompt = build_gui_prompt(task_token_ids=[101], visual_memory_frame_indices=[None])
  provider = QwenActionLogitsProvider.from_prompt(
    ScriptedLogitModel([4373]),
    prompt,
    history_clips=torch.zeros((1, 2, 12, 4, 4), dtype=torch.uint8),
  )

  with pytest.raises(ValueError, match="history_clips memory slots 2 != prompt visual memory slots 1"):
    provider(SimpleNamespace(prefix_token_ids=(gui_token_id(4),), state="x", allowed_token_ids=(gui_token_id(5),)))


def test_qwen_action_logits_provider_rejects_managed_model_kwargs_override():
  prompt = build_gui_prompt(task_token_ids=[101])
  provider = QwenActionLogitsProvider.from_prompt(
    ScriptedLogitModel([4373]),
    prompt,
    model_kwargs={"input_ids": torch.zeros((1, 1), dtype=torch.long)},
  )

  with pytest.raises(ValueError, match="cannot override provider-managed arguments"):
    provider(SimpleNamespace(prefix_token_ids=(gui_token_id(4),), state="x", allowed_token_ids=(gui_token_id(5),)))


def test_qwen_action_logits_provider_rejects_empty_prompt():
  try:
    QwenActionLogitsProvider.from_sequences(object(), [])
  except ValueError as exc:
    assert "prompt_token_ids cannot be empty" in str(exc)
  else:
    raise AssertionError("empty prompt should be rejected")


def test_incremental_provider_sends_visual_inputs_once_and_then_single_token_deltas():
  prompt = build_gui_prompt(
    task_token_ids=[101],
    visual_memory_frame_indices=[3],
    current_image_token_ids=[248_056],
    include_current_image_block=True,
  )
  model = CacheAwareScriptedLogitModel([4, 4373, 8, 2191 + 512, 3215 + 512, 5])
  mm_types = torch.zeros((1, len(prompt.token_ids)), dtype=torch.int32)
  mm_types[0, prompt.token_ids.index(248_056)] = 1

  result = generate_gui_action_from_prompt(
    model,
    prompt,
    model_kwargs={
      "pixel_values": torch.ones((4, 1536)),
      "image_grid_thw": torch.tensor([[1, 2, 2]]),
    },
    history_clips=torch.zeros((1, 1, 12, 4, 4), dtype=torch.uint8),
    mm_token_type_ids=mm_types,
    use_incremental_cache=True,
  )

  assert result.controls[0].mouse_dx == 0
  assert model.input_lengths[0] > 1
  assert model.input_lengths[1:] == [1] * (len(model.input_lengths) - 1)
  assert model.visual_presence[0] is True
  assert model.visual_presence[1:] == [False] * (len(model.visual_presence) - 1)
  assert model.history_presence[0] is True
  assert model.history_presence[1:] == [False] * (len(model.history_presence) - 1)

  reference = CacheAwareScriptedLogitModel([4, 4373, 8, 2191 + 512, 3215 + 512, 5])
  reference_result = generate_gui_action_from_prompt(
    reference,
    prompt,
    model_kwargs={
      "pixel_values": torch.ones((4, 1536)),
      "image_grid_thw": torch.tensor([[1, 2, 2]]),
    },
    history_clips=torch.zeros((1, 1, 12, 4, 4), dtype=torch.uint8),
    mm_token_type_ids=mm_types,
    use_incremental_cache=False,
  )
  assert result.token_ids == reference_result.token_ids
  assert model.full_sequences == reference.full_sequences


def test_incremental_native_inputs_are_removed_before_any_hidden_cuda_transfer(monkeypatch):
  values = {name: torch.ones((2, 3)) for name in (
    "pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw")}
  identities = {id(value): name for name, value in values.items()}
  attempted_transfers = []
  original = torch.Tensor.to

  def fake_to(value, *args, **kwargs):
    if id(value) in identities:
      # Observe the real CUDA destination request, but do not initialize CUDA.
      attempted_transfers.append((identities[id(value)], str(args[0])))
      return value
    return original(value, *args, **kwargs)

  monkeypatch.setattr(torch.Tensor, "to", fake_to)
  provider = QwenActionLogitsProvider.from_prompt(object(), build_gui_prompt(task_token_ids=[101]),
    model_kwargs=values, device="cuda:0")
  full = provider._build_model_kwargs(generated_prefix_length=0, incremental=False, incremental_token_count=1)
  assert attempted_transfers == [(name, "cuda:0") for name in values]
  assert all(full[name] is value and full[name].data_ptr() == value.data_ptr() for name, value in values.items())
  attempted_transfers.clear()
  delta = provider._build_model_kwargs(generated_prefix_length=1, incremental=True, incremental_token_count=1)
  assert delta == {} and attempted_transfers == []


def test_incremental_does_not_retransfer_full_prompt_mm_types(monkeypatch):
  mask = torch.zeros((1, 5), dtype=torch.int32)
  original = torch.Tensor.to
  calls = []

  def observe(value, *args, **kwargs):
    if value is mask:
      calls.append(True)
    return original(value, *args, **kwargs)

  monkeypatch.setattr(torch.Tensor, "to", observe)
  provider = QwenActionLogitsProvider(model=object(), prompt_token_ids=(1, 2, 3, 4, 5),
    device=torch.device("cpu"), base_mm_token_type_ids=mask)
  provider._build_model_kwargs(generated_prefix_length=0, incremental=False, incremental_token_count=5)
  assert calls == [True]
  calls.clear()
  delta = provider._build_model_kwargs(generated_prefix_length=1, incremental=True, incremental_token_count=1)
  assert calls == [] and delta["mm_token_type_ids"].shape == (1, 1)


@pytest.mark.parametrize("capability", [True, False, None, "yes"])
def test_cpu_history_stays_on_original_storage_only_with_explicit_model_capability(monkeypatch, capability):
  history = torch.zeros((1, 2, 12, 4, 4), dtype=torch.uint8)
  transferred = history.clone()
  original, calls = torch.Tensor.to, []

  def fake_to(value, *args, **kwargs):
    if value is history:
      calls.append(True)
      return transferred
    return original(value, *args, **kwargs)

  monkeypatch.setattr(torch.Tensor, "to", fake_to)
  model = SimpleNamespace(supports_cpu_history_clips=capability)
  prompt = build_gui_prompt(task_token_ids=[101], visual_memory_frame_indices=[3, 4])
  provider = QwenActionLogitsProvider.from_prompt(model, prompt, history_clips=history, device="cpu")
  kwargs = provider._build_model_kwargs(generated_prefix_length=0, incremental=False, incremental_token_count=1)
  expected = history if capability is True else transferred
  assert kwargs["history_clips"] is expected
  assert kwargs["history_clips"].data_ptr() == expected.data_ptr()
  assert calls == ([] if capability is True else [True])
  calls.clear()
  delta = provider._build_model_kwargs(generated_prefix_length=1, incremental=True, incremental_token_count=1)
  assert "history_clips" not in delta and calls == []


def test_production_runtime_explicitly_advertises_cpu_history_chunk_ownership():
  from guipilot.inference.runtime_models import GuiVLARuntimeModel

  assert GuiVLARuntimeModel.supports_cpu_history_clips is True


def test_offline_trace_cpu_history_capability_reaches_real_provider_and_incremental_cache(monkeypatch):
  from guipilot.inference.inspect_cli import _TraceCachedModel

  history = torch.zeros((1, 1, 12, 4, 4), dtype=torch.uint8)
  original = torch.Tensor.to

  def forbid_history_upload(value, *args, **kwargs):
    if value is history:
      pytest.fail("capable offline runtime eagerly transferred complete CPU history")
    return original(value, *args, **kwargs)

  class HostHistoryModel(CacheAwareScriptedLogitModel):
    supports_cpu_history_clips = True

    def __call__(self, **kwargs):
      if not self.call_index:
        assert kwargs["history_clips"] is history
        assert kwargs["history_clips"].data_ptr() == history.data_ptr()
      else:
        assert "history_clips" not in kwargs
      return super().__call__(**kwargs)

  monkeypatch.setattr(torch.Tensor, "to", forbid_history_upload)
  model = HostHistoryModel([4, 5])
  trace = _TraceCachedModel(model)
  prompt = build_gui_prompt(task_token_ids=[101], visual_memory_frame_indices=[3])
  provider = QwenActionLogitsProvider.from_prompt(trace, prompt, history_clips=history,
    device="cpu", use_incremental_cache=True)
  provider(SimpleNamespace(prefix_token_ids=()))
  provider(SimpleNamespace(prefix_token_ids=(gui_token_id(4),)))
  assert model.input_lengths == [len(prompt.token_ids), 1]
  assert model.history_presence == [True, False]


def test_qwen_action_logits_provider_rejects_bad_logits_shape():
  provider = QwenActionLogitsProvider.from_sequences(BadShapeModel(), [1])

  try:
    provider(SimpleNamespace(prefix_token_ids=(gui_token_id(4),), state="x", allowed_token_ids=(gui_token_id(5),)))
  except ValueError as exc:
    assert "logits must have shape" in str(exc)
  else:
    raise AssertionError("bad logits shape should be rejected")


def test_optional_intention_can_choose_direct_action_without_inserting_tags():
  model = AbsoluteTokenScriptedModel(
    [GUI_ACTION_STEP_BEGIN, gui_token_id(4373), gui_token_id(5)]
  )
  result = generate_gui_action_from_model(model, [101])
  assert result.token_ids == (
    GUI_ACTION_STEP_BEGIN,
    gui_token_id(4373),
    gui_token_id(5),
  )


def test_optional_intention_can_emit_explicit_empty_block_and_separator():
  model = AbsoluteTokenScriptedModel(
    [
      INTENTION_BEGIN_TOKEN_ID,
      INTENTION_END_TOKEN_ID,
      gui_token_id(4373),
      gui_token_id(5),
    ]
  )
  result = generate_gui_action_from_model(
    model,
    [101],
    intention_separator_token_ids=(10,),
  )
  assert result.token_ids[:4] == (
    INTENTION_BEGIN_TOKEN_ID,
    INTENTION_END_TOKEN_ID,
    10,
    GUI_ACTION_STEP_BEGIN,
  )


def test_optional_intention_allows_bounded_ordinary_text_before_action():
  model = AbsoluteTokenScriptedModel(
    [
      INTENTION_BEGIN_TOKEN_ID,
      42,
      INTENTION_END_TOKEN_ID,
      gui_token_id(4373),
      gui_token_id(5),
    ]
  )
  result = generate_gui_action_from_model(model, [101], max_intention_tokens=2)
  assert result.token_ids[:4] == (
    INTENTION_BEGIN_TOKEN_ID,
    42,
    INTENTION_END_TOKEN_ID,
    GUI_ACTION_STEP_BEGIN,
  )


def test_optional_intention_fails_when_text_does_not_close_within_bound():
  model = AbsoluteTokenScriptedModel([INTENTION_BEGIN_TOKEN_ID, 42, 43])
  with pytest.raises(ValueError, match="exceeded max_intention_tokens"):
    generate_gui_action_from_model(model, [101], max_intention_tokens=1)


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
    self.last_history_shape = None
    self.last_pixel_values_shape = None

  def __call__(self, *, input_ids, attention_mask, logits_to_keep, history_clips, frame_indices, pixel_values):
    self.memory_call_count += 1
    self.last_frame_indices = frame_indices.detach().cpu().tolist()
    self.last_history_shape = tuple(history_clips.shape)
    self.last_pixel_values_shape = tuple(pixel_values.shape)
    return super().__call__(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep)


class BadShapeModel:
  def __call__(self, *, input_ids, attention_mask, logits_to_keep):
    return SimpleNamespace(logits=torch.zeros((FINAL_VOCAB_SIZE,), dtype=torch.float32))


class CacheAwareScriptedLogitModel:
  def __init__(self, best_offsets):
    self.best_offsets = list(best_offsets)
    self.call_index = 0
    self.input_lengths = []
    self.visual_presence = []
    self.history_presence = []
    self.full_sequences = []

  def __call__(self, *, input_ids, attention_mask, logits_to_keep, **kwargs):
    assert logits_to_keep == 1
    assert attention_mask.shape[1] >= input_ids.shape[1]
    self.input_lengths.append(int(input_ids.shape[1]))
    self.visual_presence.append("pixel_values" in kwargs)
    self.history_presence.append("history_clips" in kwargs)
    past = kwargs.get("past_key_values")
    prefix = [] if past is None else list(past.tokens)
    full = prefix + input_ids[0].detach().cpu().tolist()
    self.full_sequences.append(full)
    logits = torch.full((1, 1, FINAL_VOCAB_SIZE), -1000.0)
    logits[0, 0, gui_token_id(self.best_offsets[self.call_index])] = 10.0
    self.call_index += 1
    return SimpleNamespace(logits=logits, past_key_values=SimpleNamespace(tokens=full))


class AbsoluteTokenScriptedModel:
  def __init__(self, token_ids):
    self.token_ids = list(token_ids)
    self.call_index = 0

  def __call__(self, *, input_ids, attention_mask, logits_to_keep):
    assert logits_to_keep == 1
    assert attention_mask.shape == input_ids.shape
    logits = torch.full((1, 1, FINAL_VOCAB_SIZE), -1000.0)
    logits[0, 0, self.token_ids[self.call_index]] = 10.0
    self.call_index += 1
    return SimpleNamespace(logits=logits)
