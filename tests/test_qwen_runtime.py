from types import SimpleNamespace

import pytest
import torch

from guipilot.models.qwen3_5_moe_runtime import (
  qwen_decoder_layer_forward,
  qwen_final_norm,
  qwen_apply_mask_to_padding_states,
  qwen_compute_3d_position_ids,
  qwen_create_causal_mask,
  qwen_layer_type,
  qwen_layer_types,
  qwen_native_image_embeds,
  qwen_native_video_embeds,
  qwen_placeholder_mask,
  qwen_rotary_position_embeddings,
  qwen_update_linear_attention_mask,
  require_qwen3_5_moe_runtime,
)


def test_qwen_apply_mask_to_padding_states_matches_qwen_batch_semantics():
  hidden_states = torch.ones((2, 3, 4))
  attention_mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.long)

  masked = qwen_apply_mask_to_padding_states(hidden_states, attention_mask)

  assert torch.equal(masked[0, 0], torch.ones(4))
  assert torch.equal(masked[0, 2], torch.zeros(4))
  assert torch.equal(masked[1, 1], torch.zeros(4))


def test_qwen_apply_mask_to_padding_states_keeps_single_batch_unchanged():
  hidden_states = torch.ones((1, 3, 4))
  attention_mask = torch.tensor([[1, 0, 0]], dtype=torch.long)

  masked = qwen_apply_mask_to_padding_states(hidden_states, attention_mask)

  assert torch.equal(masked, hidden_states)


def test_qwen_create_causal_mask_flash_returns_none_without_padding():
  config = SimpleNamespace(_attn_implementation="flash_attention_2", is_causal=True)
  inputs_embeds = torch.zeros((2, 4, 8))
  attention_mask = torch.ones((2, 4), dtype=torch.long)

  mask = qwen_create_causal_mask(
    config=config,
    inputs_embeds=inputs_embeds,
    attention_mask=attention_mask,
    past_key_values=None,
  )

  assert mask is None


def test_qwen_create_causal_mask_flash_returns_2d_padding_mask_when_needed():
  config = SimpleNamespace(_attn_implementation="flash_attention_2", is_causal=True)
  inputs_embeds = torch.zeros((2, 3, 8))
  attention_mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.long)

  mask = qwen_create_causal_mask(
    config=config,
    inputs_embeds=inputs_embeds,
    attention_mask=attention_mask,
    past_key_values=None,
  )

  assert mask.dtype == torch.bool
  assert mask.tolist() == [[True, True, True], [True, True, False]]


def test_qwen_create_causal_mask_eager_builds_additive_causal_padding_mask():
  config = SimpleNamespace(_attn_implementation="eager", is_causal=True)
  inputs_embeds = torch.zeros((1, 4, 8), dtype=torch.float32)
  attention_mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.long)

  mask = qwen_create_causal_mask(
    config=config,
    inputs_embeds=inputs_embeds,
    attention_mask=attention_mask,
    past_key_values=None,
  )

  assert mask.shape == (1, 1, 4, 4)
  assert mask[0, 0, 2, 0].item() == 0.0
  assert mask[0, 0, 0, 2].item() < -1e20
  assert mask[0, 0, 3, 3].item() < -1e20


def test_qwen_create_causal_mask_eager_blocks_packed_segments():
  config = SimpleNamespace(_attn_implementation="eager", is_causal=True)
  inputs_embeds = torch.zeros((1, 4, 8), dtype=torch.float32)
  position_ids = torch.tensor([[0, 1, 0, 1]], dtype=torch.long)

  mask = qwen_create_causal_mask(
    config=config,
    inputs_embeds=inputs_embeds,
    attention_mask=None,
    past_key_values=None,
    position_ids=position_ids,
  )

  assert mask[0, 0, 1, 0].item() == 0.0
  assert mask[0, 0, 2, 1].item() < -1e20


def test_qwen_create_causal_mask_flash_rejects_packed_segments():
  config = SimpleNamespace(_attn_implementation="flash_attention_2", is_causal=True)
  inputs_embeds = torch.zeros((1, 4, 8), dtype=torch.float32)
  position_ids = torch.tensor([[0, 1, 0, 1]], dtype=torch.long)

  with pytest.raises(NotImplementedError, match="packed position_ids"):
    qwen_create_causal_mask(
      config=config,
      inputs_embeds=inputs_embeds,
      attention_mask=None,
      past_key_values=None,
      position_ids=position_ids,
    )


def test_require_qwen_runtime_exposes_project_owned_mask_helpers():
  runtime = require_qwen3_5_moe_runtime()

  assert runtime.create_causal_mask is qwen_create_causal_mask
  assert runtime.apply_mask_to_padding_states is qwen_apply_mask_to_padding_states
  assert runtime.update_linear_attention_mask is qwen_update_linear_attention_mask
  assert runtime.rotary_position_embeddings is qwen_rotary_position_embeddings
  assert runtime.decoder_layer_forward is qwen_decoder_layer_forward
  assert runtime.final_norm is qwen_final_norm
  assert runtime.native_image_embeds is qwen_native_image_embeds
  assert runtime.native_video_embeds is qwen_native_video_embeds
  assert runtime.placeholder_mask is qwen_placeholder_mask
  assert runtime.compute_3d_position_ids is qwen_compute_3d_position_ids


def test_qwen_runtime_native_visual_helpers_call_project_boundary_methods():
  class FakeInner(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.visual = torch.nn.Linear(1, 1)

    def get_placeholder_mask(self, input_ids, *, inputs_embeds, image_features=None, video_features=None):
      assert input_ids.tolist() == [[1, 2, 3]]
      assert inputs_embeds.shape == (1, 3, 2)
      assert image_features is not None
      assert video_features is None
      return torch.tensor([[True, False, False]]), torch.zeros((1, 3), dtype=torch.bool)

    def compute_3d_position_ids(self, **kwargs):
      assert kwargs["image_grid_thw"].tolist() == [[1, 1, 1]]
      assert kwargs["video_grid_thw"] is None
      assert kwargs["mm_token_type_ids"].tolist() == [[0, 1, 0]]
      return torch.arange(12, dtype=torch.long).view(4, 1, 3)

  class FakeQwen(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.model = FakeInner()

    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
      assert pixel_values.tolist() == [[1.0]]
      assert image_grid_thw.tolist() == [[1, 1, 1]]
      assert kwargs["return_dict"] is True
      return SimpleNamespace(pooler_output=(torch.tensor([[1.0, 2.0]]),))

    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
      assert pixel_values_videos.tolist() == [[3.0]]
      assert video_grid_thw.tolist() == [[1, 1, 1]]
      assert kwargs["return_dict"] is True
      return SimpleNamespace(pooler_output=(torch.tensor([[4.0, 5.0]]),))

  qwen = FakeQwen()
  input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
  inputs_embeds = torch.zeros((1, 3, 2), dtype=torch.float64)
  image_grid_thw = torch.tensor([[1, 1, 1]], dtype=torch.long)

  image_embeds = qwen_native_image_embeds(qwen, torch.tensor([[1.0]]), image_grid_thw, inputs_embeds)
  video_embeds = qwen_native_video_embeds(qwen, torch.tensor([[3.0]]), image_grid_thw, inputs_embeds)
  image_mask, video_mask = qwen_placeholder_mask(
    qwen.model,
    input_ids,
    inputs_embeds,
    image_features=image_embeds,
  )
  position_ids = qwen_compute_3d_position_ids(
    qwen.model,
    input_ids=input_ids,
    inputs_embeds=inputs_embeds,
    image_grid_thw=image_grid_thw,
    video_grid_thw=None,
    attention_mask=torch.ones((1, 3), dtype=torch.long),
    past_key_values=None,
    mm_token_type_ids=torch.tensor([[0, 1, 0]], dtype=torch.int),
  )

  assert image_embeds.dtype == torch.float64
  assert video_embeds.dtype == torch.float64
  assert image_mask.tolist() == [[True, False, False]]
  assert video_mask.tolist() == [[False, False, False]]
  assert position_ids.shape == (4, 1, 3)


def test_qwen_runtime_layer_helpers_call_project_boundary_methods():
  class FakeLayer(torch.nn.Module):
    layer_type = "linear_attention"

    def forward(self, hidden_states, **kwargs):
      assert kwargs["position_ids"].tolist() == [[0, 1]]
      assert kwargs["past_key_values"] == "cache"
      assert kwargs["use_cache"] is True
      return hidden_states + 1

  class FakeTextModel(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.layers = torch.nn.ModuleList([FakeLayer()])
      self.norm = torch.nn.LayerNorm(2)
      self.config = SimpleNamespace()

    def _update_linear_attn_mask(self, attention_mask, past_key_values):
      assert past_key_values == "cache"
      return attention_mask + 1

    def rotary_emb(self, hidden_states, position_ids):
      assert hidden_states.shape == (1, 2, 2)
      return "rope", position_ids

  text_model = FakeTextModel()
  hidden_states = torch.zeros((1, 2, 2))
  attention_mask = torch.ones((1, 2), dtype=torch.long)
  position_ids = torch.tensor([[0, 1]], dtype=torch.long)

  assert qwen_layer_type(text_model, 0) == "linear_attention"
  assert qwen_layer_types(text_model) == ("linear_attention",)
  assert torch.equal(qwen_update_linear_attention_mask(text_model, attention_mask, "cache"), attention_mask + 1)
  assert qwen_rotary_position_embeddings(text_model, hidden_states, position_ids) == ("rope", position_ids)
  assert torch.equal(
    qwen_decoder_layer_forward(
      text_model.layers[0],
      hidden_states,
      position_embeddings=("rope", None),
      attention_mask=attention_mask,
      text_position_ids=position_ids,
      past_key_values="cache",
    ),
    hidden_states + 1,
  )
  assert qwen_final_norm(text_model, hidden_states).shape == hidden_states.shape
