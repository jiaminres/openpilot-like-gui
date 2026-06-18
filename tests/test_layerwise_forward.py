import torch
from types import SimpleNamespace
from types import MethodType

from guipilot.models import build_tiny_gui_vla_model
from guipilot.models.gui_tokens import GUI_FRAME_MEMORY_PAD_ID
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


class RecordingResidentController:
  def __init__(self):
    self.layer_indices = []

  def ensure_layer_resident(self, layer_index):
    self.layer_indices.append(layer_index)
