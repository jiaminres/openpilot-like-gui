import torch
from types import SimpleNamespace
from types import MethodType

import guipilot.training.layerwise_forward as layerwise_forward_mod
from guipilot.models import build_tiny_gui_vla_model
from guipilot.models.gui_tokens import GUI_FRAME_MEMORY_PAD_ID
from guipilot.models.qwen_gui_vla import GuiVLAModel
from guipilot.training import gui_vla_layerwise_forward
from guipilot.training.layerwise_forward import prepare_qwen_layerwise_inputs_embeds


def test_tiny_layerwise_forward_matches_regular_forward():
  torch.manual_seed(123)
  model = build_tiny_gui_vla_model()
  input_ids = torch.randint(0, 512, (2, 7), dtype=torch.long)
  labels = input_ids.clone()
  labels[:, :4] = -100

  regular = model(input_ids=input_ids, labels=labels, logits_to_keep=3)
  layerwise = gui_vla_layerwise_forward(model, input_ids=input_ids, labels=labels, logits_to_keep=3)

  assert torch.allclose(layerwise.logits, regular.logits)
  assert torch.allclose(layerwise.loss, regular.loss)
  assert torch.allclose(layerwise.hidden_states, regular.hidden_states)


def test_tiny_layerwise_forward_supports_visual_memory_injection():
  torch.manual_seed(123)
  model = build_tiny_gui_vla_model()
  input_ids = torch.randint(0, 512, (1, 6), dtype=torch.long)
  input_ids[0, 2] = GUI_FRAME_MEMORY_PAD_ID
  history_clips = torch.randint(0, 255, (1, 1, 12, 32, 64), dtype=torch.uint8)

  regular = model(input_ids=input_ids, history_clips=history_clips)
  layerwise = gui_vla_layerwise_forward(model, input_ids=input_ids, history_clips=history_clips)

  assert torch.allclose(layerwise.logits, regular.logits)


def test_layerwise_forward_notifies_resident_controller_per_layer():
  model = build_tiny_gui_vla_model()
  controller = RecordingResidentController()
  input_ids = torch.randint(0, 512, (1, 4), dtype=torch.long)

  with torch.inference_mode():
    gui_vla_layerwise_forward(model, input_ids=input_ids, resident_controller=controller)

  assert controller.layer_indices == [0, 1, 2, 3]


def test_layerwise_forward_rejects_resident_controller_with_autograd():
  model = build_tiny_gui_vla_model()
  controller = RecordingResidentController()
  input_ids = torch.randint(0, 512, (1, 4), dtype=torch.long)

  try:
    gui_vla_layerwise_forward(model, input_ids=input_ids, resident_controller=controller)
  except RuntimeError as exc:
    assert "checkpointed recompute training" in str(exc)
  else:
    raise AssertionError("Expected resident layerwise forward to reject autograd mode")


def test_layerwise_forward_requires_qwen_native_visual_methods_for_pixels():
  model = build_tiny_gui_vla_model()
  input_ids = torch.randint(0, 512, (1, 4), dtype=torch.long)

  try:
    gui_vla_layerwise_forward(
      model,
      input_ids=input_ids,
      pixel_values=torch.zeros(4, 3, 16, 16),
      image_grid_thw=torch.tensor([[1, 4, 4]], dtype=torch.long),
    )
  except NotImplementedError as exc:
    assert "qwen.get_image_features" in str(exc)
  else:
    raise AssertionError("Expected tiny layerwise forward to require Qwen native visual methods")


def test_prepare_qwen_layerwise_inputs_embeds_injects_native_image_features():
  model = build_tiny_gui_vla_model()
  image_token_id = 123
  input_ids = torch.tensor([[11, image_token_id, 12]], dtype=torch.long)
  original = model.qwen.get_input_embeddings()(input_ids)
  image_feature = torch.full((1, original.shape[-1]), 3.25, dtype=original.dtype)

  def fake_get_image_features(pixel_values, image_grid_thw, **kwargs):
    assert pixel_values.shape == (4, 3, 16, 16)
    assert image_grid_thw.tolist() == [[1, 2, 2]]
    return SimpleNamespace(pooler_output=(image_feature,))

  def fake_get_placeholder_mask(input_ids, *, inputs_embeds, image_features=None, video_features=None):
    assert image_features is not None
    image_mask = (input_ids == image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
    video_mask = torch.zeros_like(image_mask)
    return image_mask, video_mask

  def fake_compute_3d_position_ids(**kwargs):
    assert kwargs["mm_token_type_ids"].tolist() == [[0, 1, 0]]
    return torch.arange(3, dtype=torch.long).view(1, 1, 3).expand(4, 1, 3)

  model.qwen.get_image_features = fake_get_image_features
  model.qwen.model.get_placeholder_mask = fake_get_placeholder_mask
  model.qwen.model.compute_3d_position_ids = fake_compute_3d_position_ids

  inputs_embeds, position_ids = prepare_qwen_layerwise_inputs_embeds(
    model,
    input_ids=input_ids,
    attention_mask=torch.ones_like(input_ids),
    pixel_values=torch.zeros(4, 3, 16, 16),
    image_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
    mm_token_type_ids=torch.tensor([[0, 1, 0]], dtype=torch.int32),
  )

  assert torch.allclose(inputs_embeds[0, 0], original[0, 0])
  assert torch.allclose(inputs_embeds[0, 1], image_feature[0])
  assert torch.allclose(inputs_embeds[0, 2], original[0, 2])
  assert position_ids.shape == (4, 1, 3)


def test_prepare_qwen_layerwise_inputs_embeds_skips_redundant_visual_to():
  model = build_tiny_gui_vla_model()
  image_token_id = 123
  input_ids = torch.tensor([[11, image_token_id, 12]], dtype=torch.long)
  original = model.qwen.get_input_embeddings()(input_ids)
  image_feature = torch.full((1, original.shape[-1]), 2.5, dtype=original.dtype)
  visual = torch.nn.Linear(2, 2)
  visual.to_calls = 0
  original_to = visual.to

  def counting_to(self, *args, **kwargs):
    self.to_calls += 1
    return original_to(*args, **kwargs)

  visual.to = MethodType(counting_to, visual)
  model.qwen.model.visual = visual
  model.qwen.get_image_features = lambda *args, **kwargs: SimpleNamespace(pooler_output=(image_feature,))
  model.qwen.model.get_placeholder_mask = lambda input_ids, *, inputs_embeds, image_features=None, video_features=None: (
    (input_ids == image_token_id).unsqueeze(-1).expand_as(inputs_embeds),
    torch.zeros_like(inputs_embeds, dtype=torch.bool),
  )
  model.qwen.model.compute_3d_position_ids = lambda **kwargs: torch.arange(3, dtype=torch.long).view(1, 1, 3).expand(4, 1, 3)

  prepare_qwen_layerwise_inputs_embeds(
    model,
    input_ids=input_ids,
    attention_mask=torch.ones_like(input_ids),
    pixel_values=torch.zeros(4, 3, 16, 16),
    image_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
    mm_token_type_ids=torch.tensor([[0, 1, 0]], dtype=torch.int32),
  )

  assert visual.to_calls == 0


def test_qwen_moe_layerwise_forward_uses_project_owned_loss(monkeypatch):
  qwen = FakeQwenMoeForLayerwiseLoss()
  model = GuiVLAModel(qwen=qwen, resize_qwen_vocab=False)
  input_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
  labels = torch.tensor([[-100, -100, -100, 2]], dtype=torch.long)

  monkeypatch.setattr(layerwise_forward_mod, "require_qwen3_5_moe_runtime", lambda: FakeQwenRuntime)

  output = gui_vla_layerwise_forward(model, input_ids=input_ids, labels=labels, logits_to_keep=2)

  assert output.logits.shape == (1, 2, qwen.vocab_size)
  assert torch.isfinite(output.loss)


def test_gui_vla_forward_routes_through_project_layerwise_forward(monkeypatch):
  qwen = FakeQwenMoeForLayerwiseLoss()
  model = GuiVLAModel(qwen=qwen, resize_qwen_vocab=False)
  input_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
  labels = torch.tensor([[-100, -100, -100, 2]], dtype=torch.long)

  monkeypatch.setattr(layerwise_forward_mod, "require_qwen3_5_moe_runtime", lambda: FakeQwenRuntime)

  output = model(input_ids=input_ids, labels=labels, logits_to_keep=2)

  assert output.logits.shape == (1, 2, qwen.vocab_size)
  assert torch.isfinite(output.loss)


class RecordingResidentController:
  def __init__(self):
    self.layer_indices = []

  def ensure_layer_resident(self, layer_index):
    self.layer_indices.append(layer_index)


class FakeQwenRuntime:
  DynamicCache = object

  @staticmethod
  def create_causal_mask(**kwargs):
    del kwargs
    return None

  @staticmethod
  def apply_mask_to_padding_states(hidden_states, attention_mask):
    del attention_mask
    return hidden_states

  @staticmethod
  def update_linear_attention_mask(text_model, attention_mask, past_key_values=None):
    return text_model._update_linear_attn_mask(attention_mask, past_key_values)

  @staticmethod
  def rotary_position_embeddings(text_model, hidden_states, rope_position_ids):
    return text_model.rotary_emb(hidden_states, rope_position_ids)

  @staticmethod
  def decoder_layer_forward(layer, hidden_states, **kwargs):
    return layer(
      hidden_states,
      position_embeddings=kwargs["position_embeddings"],
      attention_mask=kwargs["attention_mask"],
      position_ids=kwargs["text_position_ids"],
      past_key_values=kwargs["past_key_values"],
      use_cache=kwargs.get("use_cache"),
    )

  @staticmethod
  def final_norm(text_model, hidden_states):
    return text_model.norm(hidden_states)


class FakeQwenMoeTextModel(torch.nn.Module):
  def __init__(self, *, vocab_size: int, hidden_size: int):
    super().__init__()
    self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
    self.layers = torch.nn.ModuleList()
    self.norm = torch.nn.Identity()
    self.config = SimpleNamespace(layer_types=(), num_hidden_layers=0)

  def rotary_emb(self, hidden_states, position_ids):
    del hidden_states, position_ids
    return None, None

  def _update_linear_attn_mask(self, attention_mask, past_key_values):
    del past_key_values
    return attention_mask


class FakeQwenMoeForLayerwiseLoss(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.vocab_size = 8
    hidden_size = 5
    text_model = FakeQwenMoeTextModel(vocab_size=self.vocab_size, hidden_size=hidden_size)
    self.model = torch.nn.Module()
    self.model.language_model = text_model
    self.lm_head = torch.nn.Linear(hidden_size, self.vocab_size, bias=False)
    self.config = SimpleNamespace(text_config=SimpleNamespace(vocab_size=self.vocab_size))

  def get_input_embeddings(self):
    return self.model.language_model.embed_tokens

  def loss_function(self, *args, **kwargs):
    del args, kwargs
    raise AssertionError("layerwise forward must not call qwen.loss_function")

  def forward(self, *args, **kwargs):
    del args, kwargs
    raise AssertionError("GuiVLAModel.forward must not call qwen.forward")
