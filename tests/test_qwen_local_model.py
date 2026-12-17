from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

import guipilot.models.qwen_gui_vla as qwen_gui_vla
import guipilot.models.qwen3_5_moe_local as qwen_local
from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE
from guipilot.models.qwen3_5_moe_local import (
  build_local_qwen3_5_moe_for_conditional_generation,
  LocalQwen3_5MoeConfig,
  load_local_qwen3_5_moe_config,
  load_qwen3_5_moe_config_from_local_json,
  local_qwen3_5_moe_model_class,
  _apply_rotary_pos_emb,
  _expand_flash_attention_mask_for_cached_kv,
  _qwen_vision_bilinear_indices_and_weights,
  _qwen_vision_cu_seqlens,
  _qwen_vision_position_ids,
)
from guipilot.models.qwen_gui_vla import GuiVLAModel, GuiVLAModelConfig
from guipilot.models.openpilot_like_vision import VisualMemoryBridgeConfig
from guipilot.models.qwen_vision_ops import (
  apply_flash_attn_vision_rotary,
  qwen_vision_position_embedding,
  qwen_vision_position_embedding_native,
)


def test_causal_conv_module_forward_triggers_parameter_pre_hook(monkeypatch):
  kernel_calls = []

  def chunk_kernel(*, x, weight, bias, activation, seq_idx):
    kernel_calls.append(("chunk", weight, bias, activation, seq_idx))
    return x

  def update_kernel(hidden_states, state, weight, bias, activation):
    kernel_calls.append(("update", weight, bias, activation, state))
    return hidden_states

  monkeypatch.setattr(qwen_local, "causal_conv1d_fn", chunk_kernel)
  monkeypatch.setattr(qwen_local, "causal_conv1d_update", update_kernel)

  convolution = qwen_local.GuiPilotQwen3_5MoeCausalConv1d(
    channels=3,
    kernel_size=2,
    activation="silu",
  )
  pre_hook_calls = []
  convolution.register_forward_pre_hook(
    lambda module, inputs: pre_hook_calls.append((module, inputs))
  )

  hidden_states = torch.ones((1, 3, 4), dtype=torch.float32)
  convolution(hidden_states)
  convolution(
    hidden_states[:, :, -1:],
    state=torch.zeros((1, 3, 2), dtype=torch.float32),
  )

  assert len(pre_hook_calls) == 2
  assert [call[0] for call in kernel_calls] == ["chunk", "update"]
  assert all(call[1].untyped_storage().data_ptr() == convolution.weight.untyped_storage().data_ptr()
             for call in kernel_calls)


class _FakeLocalQwenForTest(torch.nn.Module):
  def __init__(self, vocab_size: int, hidden_size: int, num_layers: int = 1) -> None:
    super().__init__()
    self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
    self.model = torch.nn.Module()
    self.model.language_model = torch.nn.Module()
    self.model.language_model.layers = torch.nn.ModuleList(
      [torch.nn.Identity() for _ in range(num_layers)]
    )
    self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
    self.config = type(
      "FakeConfig",
      (),
      {
        "vocab_size": vocab_size,
        "text_config": type("FakeTextConfig", (), {"vocab_size": vocab_size})(),
      },
    )()

  def get_input_embeddings(self) -> torch.nn.Embedding:
    return self.embed_tokens

  def resize_token_embeddings(self, new_num_tokens: int, **kwargs) -> torch.nn.Embedding:
    del kwargs
    old_embed = self.embed_tokens
    old_head = self.lm_head
    hidden_size = old_embed.embedding_dim
    device = old_embed.weight.device
    self.embed_tokens = torch.nn.Embedding(new_num_tokens, hidden_size, device=device)
    self.lm_head = torch.nn.Linear(hidden_size, new_num_tokens, bias=False, device=device)
    rows = min(old_embed.num_embeddings, new_num_tokens)
    if old_embed.weight.device.type != "meta":
      with torch.no_grad():
        self.embed_tokens.weight[:rows].copy_(old_embed.weight[:rows])
        self.lm_head.weight[:rows].copy_(old_head.weight[:rows])
    self.config.vocab_size = new_num_tokens
    self.config.text_config.vocab_size = new_num_tokens
    return self.embed_tokens


class _FakeLinearAttentionStateCache:
  def __init__(self, has_previous_state: bool) -> None:
    self._has_previous_state = has_previous_state

  def has_previous_state(self, layer_idx: int | None = None) -> bool:
    del layer_idx
    return self._has_previous_state


def test_linear_attention_cached_mask_keeps_current_query_padding() -> None:
  attention_mask = torch.tensor(
    [
      [0, 0, 1, 1],
      [0, 1, 1, 0],
    ],
    dtype=torch.long,
  )
  cache = _FakeLinearAttentionStateCache(has_previous_state=True)

  linear_mask = qwen_local.GuiPilotQwen3_5MoeTextModel._update_linear_attn_mask(
    None,
    attention_mask,
    cache,
    query_length=2,
  )

  assert torch.equal(
    linear_mask,
    torch.tensor(
      [
        [1, 1],
        [1, 0],
      ],
      dtype=torch.long,
    ),
  )


def test_linear_attention_cached_mask_is_omitted_when_current_query_is_fully_valid() -> None:
  attention_mask = torch.tensor([[0, 0, 1, 1]], dtype=torch.long)
  cache = _FakeLinearAttentionStateCache(has_previous_state=True)

  linear_mask = qwen_local.GuiPilotQwen3_5MoeTextModel._update_linear_attn_mask(
    None,
    attention_mask,
    cache,
    query_length=2,
  )

  assert linear_mask is None


def test_load_qwen3_5_moe_config_from_local_json_sets_training_backends(tmp_path: Path) -> None:
  config_dir = tmp_path / "qwen"
  config_dir.mkdir()
  (config_dir / "config.json").write_text(json.dumps(_small_qwen_config()), encoding="utf-8")

  config = load_qwen3_5_moe_config_from_local_json(config_dir)

  assert config.model_type == "qwen3_5_moe"
  assert isinstance(config, LocalQwen3_5MoeConfig)
  assert isinstance(config, PretrainedConfig)
  assert config.text_config.num_hidden_layers == 2
  assert config.text_config.layer_types == ("linear_attention", "full_attention")
  assert config._attn_implementation == "flash_attention_2"
  assert config.text_config._attn_implementation == "flash_attention_2"
  assert config.vision_config._attn_implementation == "flash_attention_2"
  assert config._experts_implementation == "grouped_mm"
  assert config.text_config._experts_implementation == "grouped_mm"
  assert config.vision_config._experts_implementation == "grouped_mm"


def test_local_qwen_config_normalizes_runtime_dtype_and_does_not_import_hf_qwen_config(tmp_path: Path) -> None:
  config_dir = tmp_path / "qwen"
  config_dir.mkdir()
  payload = _small_qwen_config()
  payload["text_config"]["dtype"] = "bfloat16"
  (config_dir / "config.json").write_text(json.dumps(payload), encoding="utf-8")

  config = load_qwen3_5_moe_config_from_local_json(config_dir)

  assert config.text_config.dtype is torch.bfloat16
  assert "configuration_qwen3_5_moe" not in Path(qwen_local.__file__).read_text(encoding="utf-8")


def test_local_qwen_vision_position_helpers_do_not_depend_on_hf_vision_utils() -> None:
  grid_thw = torch.tensor([[1, 2, 2], [2, 2, 2]], dtype=torch.long)

  bilinear_indices, bilinear_weights = _qwen_vision_bilinear_indices_and_weights(
    grid_thw,
    num_grid_per_side=2,
    spatial_merge_size=1,
  )
  position_ids = _qwen_vision_position_ids(grid_thw, 1)
  cu_seqlens = _qwen_vision_cu_seqlens(grid_thw)

  assert "vision_utils" not in Path(qwen_local.__file__).read_text(encoding="utf-8")
  assert bilinear_indices.shape == (4, 12)
  assert bilinear_weights.shape == (4, 12)
  assert torch.equal(bilinear_indices[0, :4], torch.tensor([0, 1, 2, 3]))
  assert torch.allclose(bilinear_weights[0, :4], torch.ones(4))
  assert torch.allclose(bilinear_weights[1:, :4], torch.zeros(3, 4))
  assert torch.equal(
    position_ids[:4],
    torch.tensor(
      [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
      ],
      dtype=torch.long,
    ),
  )
  assert torch.equal(cu_seqlens, torch.tensor([0, 4, 8, 12], dtype=torch.int32))


def test_text_rope_rotates_only_partial_head_dim() -> None:
  q = torch.arange(1 * 2 * 3 * 8, dtype=torch.float32).reshape(1, 2, 3, 8)
  k = q + 100
  cos = torch.ones((1, 3, 4), dtype=torch.float32)
  sin = torch.zeros((1, 3, 4), dtype=torch.float32)

  q_rotated, k_rotated = _apply_rotary_pos_emb(q, k, cos, sin)

  assert q_rotated.shape == q.shape
  assert k_rotated.shape == k.shape
  assert torch.equal(q_rotated[..., :4], q[..., :4])
  assert torch.equal(k_rotated[..., :4], k[..., :4])
  assert torch.equal(q_rotated[..., 4:], q[..., 4:])
  assert torch.equal(k_rotated[..., 4:], k[..., 4:])


def test_local_qwen_vision_position_embedding_cpu_matches_reference() -> None:
  grid_thw = torch.tensor([[1, 2, 2], [2, 2, 2]], dtype=torch.long)
  bilinear_indices, bilinear_weights = _qwen_vision_bilinear_indices_and_weights(
    grid_thw,
    num_grid_per_side=2,
    spatial_merge_size=1,
  )
  pos_weight = torch.randn(4, 8, dtype=torch.float32, requires_grad=True)
  ref_weight = pos_weight.detach().clone().requires_grad_(True)

  output = qwen_vision_position_embedding(pos_weight, bilinear_indices, bilinear_weights)
  reference = qwen_vision_position_embedding_native(ref_weight, bilinear_indices, bilinear_weights)

  assert torch.allclose(output, reference)
  output.square().sum().backward()
  reference.square().sum().backward()
  assert torch.allclose(pos_weight.grad, ref_weight.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton vision position embedding")
def test_local_qwen_vision_position_embedding_triton_backward_matches_reference() -> None:
  grid_thw = torch.tensor([[1, 4, 4], [1, 2, 4]], dtype=torch.long, device="cuda")
  bilinear_indices, bilinear_weights = _qwen_vision_bilinear_indices_and_weights(
    grid_thw,
    num_grid_per_side=4,
    spatial_merge_size=2,
  )
  pos_weight = torch.randn(16, 32, device="cuda", dtype=torch.float32, requires_grad=True)
  ref_weight = pos_weight.detach().clone().requires_grad_(True)

  output = qwen_vision_position_embedding(pos_weight, bilinear_indices, bilinear_weights)
  reference = qwen_vision_position_embedding_native(ref_weight, bilinear_indices, bilinear_weights)

  assert torch.allclose(output, reference, atol=1e-5, rtol=1e-5)
  output.square().sum().backward()
  reference.square().sum().backward()
  assert torch.allclose(pos_weight.grad, ref_weight.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton vision position embedding")
def test_local_qwen_vision_position_embedding_triton_supports_training_dtypes() -> None:
  grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long, device="cuda")
  bilinear_indices, bilinear_weights = _qwen_vision_bilinear_indices_and_weights(
    grid_thw,
    num_grid_per_side=4,
    spatial_merge_size=2,
  )

  for dtype in (torch.float16, torch.bfloat16):
    pos_weight = torch.randn(16, 32, device="cuda", dtype=dtype, requires_grad=True)
    output = qwen_vision_position_embedding(pos_weight, bilinear_indices, bilinear_weights)

    output.float().square().mean().backward()

    assert output.dtype is dtype
    assert pos_weight.grad is not None
    assert pos_weight.grad.dtype is dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for flash-attn vision RoPE")
def test_local_qwen_vision_rope_uses_flash_attn_backward() -> None:
  seq_len, num_heads, head_dim = 7, 3, 8
  query = torch.randn(seq_len, num_heads, head_dim, device="cuda", dtype=torch.float32, requires_grad=True)
  key = torch.randn(seq_len, num_heads, head_dim, device="cuda", dtype=torch.float32, requires_grad=True)
  ref_query = query.detach().clone().requires_grad_(True)
  ref_key = key.detach().clone().requires_grad_(True)
  cos_half = torch.randn(seq_len, head_dim // 2, device="cuda", dtype=torch.float32)
  sin_half = torch.randn(seq_len, head_dim // 2, device="cuda", dtype=torch.float32)

  query_rotated, key_rotated = apply_flash_attn_vision_rotary(query, key, cos_half, sin_half)

  cos = torch.cat((cos_half, cos_half), dim=-1).unsqueeze(-2)
  sin = torch.cat((sin_half, sin_half), dim=-1).unsqueeze(-2)
  ref_query_rotated = (ref_query * cos) + (qwen_local._rotate_half(ref_query) * sin)
  ref_key_rotated = (ref_key * cos) + (qwen_local._rotate_half(ref_key) * sin)

  assert torch.allclose(query_rotated, ref_query_rotated, atol=1e-5, rtol=1e-5)
  assert torch.allclose(key_rotated, ref_key_rotated, atol=1e-5, rtol=1e-5)

  (query_rotated.square().sum() + key_rotated.square().sum()).backward()
  (ref_query_rotated.square().sum() + ref_key_rotated.square().sum()).backward()

  assert query_rotated.grad_fn is not None
  assert key_rotated.grad_fn is not None
  assert torch.allclose(query.grad, ref_query.grad, atol=1e-5, rtol=1e-5)
  assert torch.allclose(key.grad, ref_key.grad, atol=1e-5, rtol=1e-5)


def test_load_local_qwen3_5_moe_config_exposes_project_owned_fields(tmp_path: Path) -> None:
  config_dir = tmp_path / "qwen"
  config_dir.mkdir()
  (config_dir / "config.json").write_text(json.dumps(_small_qwen_config()), encoding="utf-8")

  local_config = load_local_qwen3_5_moe_config(config_dir)

  assert local_config.model_path == config_dir
  assert local_config.model_type == "qwen3_5_moe"
  assert local_config.text_config.hidden_size == 16
  assert local_config.text_config.num_hidden_layers == 2
  assert local_config.text_config.layer_types == ("linear_attention", "full_attention")
  assert local_config.text_config.vocab_size == 64
  assert local_config.vision_config.hidden_size == 16
  assert local_config.vision_config.out_hidden_size == 16
  assert local_config.vision_config.depth == 1
  assert local_config.image_token_id == 30
  assert local_config.video_token_id == 31
  assert local_config.vision_start_token_id == 32
  assert local_config.vision_end_token_id == 33
  assert local_config.to_dict()["text_config"]["hidden_size"] == local_config.text_config.hidden_size
  assert local_config.to_dict()["vision_config"]["out_hidden_size"] == local_config.vision_config.out_hidden_size


def test_load_qwen3_5_moe_config_from_local_json_rejects_other_model_type(tmp_path: Path) -> None:
  config_dir = tmp_path / "qwen"
  config_dir.mkdir()
  payload = _small_qwen_config()
  payload["model_type"] = "not_qwen"
  (config_dir / "config.json").write_text(json.dumps(payload), encoding="utf-8")

  with pytest.raises(ValueError, match="Unsupported Qwen model_type"):
    load_qwen3_5_moe_config_from_local_json(config_dir)


def test_build_local_qwen3_5_moe_keeps_training_attribute_paths(tmp_path: Path) -> None:
  config_dir = tmp_path / "qwen"
  config_dir.mkdir()
  (config_dir / "config.json").write_text(json.dumps(_small_qwen_config()), encoding="utf-8")
  config = load_qwen3_5_moe_config_from_local_json(config_dir)

  model = build_local_qwen3_5_moe_for_conditional_generation(config)
  names = set(dict(model.named_parameters()))

  assert hasattr(model, "lm_head")
  assert hasattr(model.model, "visual")
  assert hasattr(model.model, "language_model")
  assert isinstance(model, local_qwen3_5_moe_model_class())
  assert type(model).__name__ == "GuiPilotQwen3_5MoeForConditionalGeneration"
  assert model.__class__.__bases__ == (torch.nn.Module,)
  assert type(model.model).__name__ == "GuiPilotQwen3_5MoeModel"
  assert type(model.model.language_model).__name__ == "GuiPilotQwen3_5MoeTextModel"
  assert type(model.model.language_model.norm).__name__ == "GuiPilotQwen3_5MoeRMSNorm"
  assert type(model.model.language_model.rotary_emb).__name__ == "GuiPilotQwen3_5MoeTextRotaryEmbedding"
  assert type(model.model.visual).__name__ == "GuiPilotQwen3_5MoeVisionModel"
  assert type(model.model.visual.patch_embed).__name__ == "GuiPilotQwen3_5MoeVisionPatchEmbed"
  assert type(model.model.visual.rotary_pos_emb).__name__ == "GuiPilotQwen3_5MoeVisionRotaryEmbedding"
  assert type(model.model.visual.merger).__name__ == "GuiPilotQwen3_5MoeVisionPatchMerger"
  assert type(model.model.visual.blocks[0]).__name__ == "GuiPilotQwen3_5MoeVisionBlock"
  assert type(model.model.visual.blocks[0].attn).__name__ == "GuiPilotQwen3_5MoeVisionAttention"
  assert type(model.model.visual.blocks[0].mlp).__name__ == "GuiPilotQwen3_5MoeVisionMLP"
  assert type(model.model.language_model.layers[0]).__name__ == "GuiPilotQwen3_5MoeDecoderLayer"
  assert type(model.model.language_model.layers[1].self_attn).__name__ == "GuiPilotQwen3_5MoeAttention"
  assert type(model.model.language_model.layers[0].mlp).__name__ == "GuiPilotQwen3_5MoeSparseMoeBlock"
  assert type(model.model.language_model.layers[0].mlp.gate).__name__ == "GuiPilotQwen3_5MoeTopKRouter"
  assert type(model.model.language_model.layers[0].mlp.experts).__name__ == "GuiPilotQwen3_5MoeExperts"
  assert type(model.model.language_model.layers[0].mlp.shared_expert).__name__ == "GuiPilotQwen3_5MoeMLP"
  local_source = Path(qwen_local.__file__).read_text(encoding="utf-8")
  assert "transformers.models.qwen3_5_moe" not in local_source
  assert len(model.model.language_model.layers) == 2
  assert "model.language_model.embed_tokens.weight" in names
  assert "model.language_model.layers.0.linear_attn.in_proj_qkv.weight" in names
  assert "model.language_model.layers.1.self_attn.q_proj.weight" in names
  assert "lm_head.weight" in names


def test_local_qwen_model_classes_own_forward_methods(tmp_path: Path) -> None:
  config_dir = tmp_path / "qwen"
  config_dir.mkdir()
  payload = _small_qwen_config()
  payload["text_config"]["num_hidden_layers"] = 0
  payload["text_config"]["layer_types"] = []
  (config_dir / "config.json").write_text(json.dumps(payload), encoding="utf-8")
  config = load_qwen3_5_moe_config_from_local_json(config_dir)
  model = build_local_qwen3_5_moe_for_conditional_generation(config)
  input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
  labels = torch.tensor([[-100, -100, 3]], dtype=torch.long)

  text_output = model.model.language_model(input_ids=input_ids)
  model_output = model.model(input_ids=input_ids)
  lm_output = model(input_ids=input_ids, labels=labels, logits_to_keep=2)

  assert text_output.last_hidden_state.shape == (1, 3, config.text_config.hidden_size)
  assert model_output.last_hidden_state.shape == (1, 3, config.text_config.hidden_size)
  assert lm_output.logits.shape == (1, 2, config.text_config.vocab_size)
  assert torch.isfinite(lm_output.loss)


def test_local_qwen_model_root_computes_placeholder_mask_and_3d_positions(tmp_path: Path) -> None:
  config_dir = tmp_path / "qwen"
  config_dir.mkdir()
  (config_dir / "config.json").write_text(json.dumps(_small_qwen_config()), encoding="utf-8")
  config = load_qwen3_5_moe_config_from_local_json(config_dir)
  model = build_local_qwen3_5_moe_for_conditional_generation(config)
  input_ids = torch.tensor([[11, config.image_token_id, 12]], dtype=torch.long)
  inputs_embeds = torch.zeros((1, 3, config.text_config.hidden_size), dtype=torch.float32)
  image_features = torch.zeros((1, config.text_config.hidden_size), dtype=torch.float32)

  image_mask, video_mask = model.model.get_placeholder_mask(
    input_ids,
    inputs_embeds=inputs_embeds,
    image_features=image_features,
  )
  position_ids = model.model.compute_3d_position_ids(
    input_ids=input_ids,
    inputs_embeds=inputs_embeds,
    image_grid_thw=torch.tensor([[1, 1, 1]], dtype=torch.long),
    video_grid_thw=None,
    attention_mask=torch.ones((1, 3), dtype=torch.long),
    past_key_values=None,
    mm_token_type_ids=torch.tensor([[0, 1, 0]], dtype=torch.int),
  )

  assert image_mask.shape == inputs_embeds.shape
  assert image_mask[0, 1].all()
  assert not video_mask.any()
  assert position_ids.shape == (3, 1, 3)
  assert position_ids[:, 0, 0].tolist() == [0, 0, 0]
  assert position_ids[:, 0, 2].tolist() == [2, 2, 2]


def test_local_qwen_mrope_delta_is_isolated_per_cache_and_slices_incremental_mask(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  config_dir = tmp_path / "qwen"
  config_dir.mkdir()
  (config_dir / "config.json").write_text(json.dumps(_small_qwen_config()), encoding="utf-8")
  config = load_qwen3_5_moe_config_from_local_json(config_dir)
  model = build_local_qwen3_5_moe_for_conditional_generation(config)

  class FakeCache:
    def __init__(self) -> None:
      self.sequence_length = 0

    def get_seq_length(self) -> int:
      return self.sequence_length

  def fake_get_rope_index(input_ids: torch.Tensor, **kwargs):
    del kwargs
    batch_size, sequence_length = input_ids.shape
    positions = torch.zeros((3, batch_size, sequence_length), dtype=torch.long)
    return positions, input_ids[:, :1].clone()

  monkeypatch.setattr(model.model, "get_rope_index", fake_get_rope_index)
  cache_a = FakeCache()
  cache_b = FakeCache()
  inputs_embeds = torch.zeros((1, 2, config.text_config.hidden_size))
  multimodal_kwargs = {
    "inputs_embeds": inputs_embeds,
    "image_grid_thw": torch.tensor([[1, 1, 1]], dtype=torch.long),
    "video_grid_thw": None,
    "attention_mask": torch.ones((1, 2), dtype=torch.long),
    "mm_token_type_ids": torch.tensor([[0, 1]], dtype=torch.int),
  }

  model.model.compute_3d_position_ids(
    input_ids=torch.tensor([[5, 6]], dtype=torch.long),
    past_key_values=cache_a,
    **multimodal_kwargs,
  )
  model.model.compute_3d_position_ids(
    input_ids=torch.tensor([[20, 21]], dtype=torch.long),
    past_key_values=cache_b,
    **multimodal_kwargs,
  )
  cache_a.sequence_length = 2
  cache_b.sequence_length = 2
  incremental_embeds = torch.zeros((1, 1, config.text_config.hidden_size))
  full_attention_mask = torch.ones((1, 3), dtype=torch.long)

  positions_a = model.model.compute_3d_position_ids(
    input_ids=None,
    inputs_embeds=incremental_embeds,
    attention_mask=full_attention_mask,
    past_key_values=cache_a,
  )
  positions_b = model.model.compute_3d_position_ids(
    input_ids=None,
    inputs_embeds=incremental_embeds,
    attention_mask=full_attention_mask,
    past_key_values=cache_b,
  )

  assert positions_a.shape == (3, 1, 1)
  assert positions_b.shape == (3, 1, 1)
  assert positions_a[:, 0, 0].tolist() == [7, 7, 7]
  assert positions_b[:, 0, 0].tolist() == [22, 22, 22]


def test_flash_attention_mask_expands_suffix_mask_for_cached_kv() -> None:
  suffix_mask = torch.tensor([[1, 0, 1]], dtype=torch.long)

  mask = _expand_flash_attention_mask_for_cached_kv(
    suffix_mask,
    batch_size=1,
    query_length=3,
    key_value_length=5,
    device=torch.device("cpu"),
  )

  assert mask.dtype == torch.bool
  assert mask.tolist() == [[True, True, True, False, True]]


def test_local_qwen_native_visual_container_hard_requires_flash_attention(tmp_path: Path) -> None:
  config_dir = tmp_path / "qwen"
  config_dir.mkdir()
  (config_dir / "config.json").write_text(json.dumps(_small_qwen_config()), encoding="utf-8")
  config = load_qwen3_5_moe_config_from_local_json(config_dir)
  model = build_local_qwen3_5_moe_for_conditional_generation(config)

  assert type(model.model.visual).__name__ == "GuiPilotQwen3_5MoeVisionModel"
  assert config._attn_implementation == "flash_attention_2"
  assert config.text_config._attn_implementation == "flash_attention_2"
  assert config.vision_config._attn_implementation == "flash_attention_2"
  assert model.model.visual.config._attn_implementation == "flash_attention_2"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Qwen native visual flash path")
def test_local_qwen_native_visual_container_uses_flash_rope_and_triton_pos_backward(tmp_path: Path) -> None:
  config_dir = tmp_path / "qwen"
  config_dir.mkdir()
  (config_dir / "config.json").write_text(json.dumps(_small_qwen_config()), encoding="utf-8")
  config = load_qwen3_5_moe_config_from_local_json(config_dir)
  model = build_local_qwen3_5_moe_for_conditional_generation(config).to(device="cuda", dtype=torch.float16)
  pixel_values = torch.randn((4, 3 * 1 * 2 * 2), device="cuda", dtype=torch.float16, requires_grad=True)
  image_grid_thw = torch.tensor([[1, 2, 2]], dtype=torch.long, device="cuda")

  output = model.get_image_features(pixel_values, image_grid_thw, return_dict=True)
  loss = output.last_hidden_state.float().square().mean()
  loss = loss + sum(item.float().square().mean() for item in output.pooler_output)
  loss.backward()

  assert output.last_hidden_state.shape == (4, config.vision_config.hidden_size)
  assert output.pooler_output[0].shape == (4, config.text_config.hidden_size)
  assert model.model.visual.pos_embed.weight.grad is not None
  assert model.model.visual.blocks[0].attn.qkv.weight.grad is not None
  assert pixel_values.grad is not None


def test_local_qwen_native_visual_metadata_cache_reuses_same_grid(monkeypatch, tmp_path: Path) -> None:
  config_dir = tmp_path / "qwen"
  config_dir.mkdir()
  (config_dir / "config.json").write_text(json.dumps(_small_qwen_config()), encoding="utf-8")
  config = load_qwen3_5_moe_config_from_local_json(config_dir)
  model = build_local_qwen3_5_moe_for_conditional_generation(config)
  calls = {"bilinear": 0, "position": 0, "cu": 0}
  original_bilinear = qwen_local._qwen_vision_bilinear_indices_and_weights
  original_position = qwen_local._qwen_vision_position_ids
  original_cu = qwen_local._qwen_vision_cu_seqlens

  def wrapped_bilinear(*args, **kwargs):
    calls["bilinear"] += 1
    return original_bilinear(*args, **kwargs)

  def wrapped_position(*args, **kwargs):
    calls["position"] += 1
    return original_position(*args, **kwargs)

  def wrapped_cu(*args, **kwargs):
    calls["cu"] += 1
    return original_cu(*args, **kwargs)

  monkeypatch.setattr(qwen_local, "_qwen_vision_bilinear_indices_and_weights", wrapped_bilinear)
  monkeypatch.setattr(qwen_local, "_qwen_vision_position_ids", wrapped_position)
  monkeypatch.setattr(qwen_local, "_qwen_vision_cu_seqlens", wrapped_cu)
  grid_thw = torch.tensor([[1, 2, 2]], dtype=torch.long)

  metadata_a = model.model.visual._get_or_build_metadata(grid_thw, target_device=torch.device("cpu"))
  metadata_b = model.model.visual._get_or_build_metadata(grid_thw.clone(), target_device=torch.device("cpu"))

  assert metadata_a[0] is metadata_b[0]
  assert metadata_a[1] is metadata_b[1]
  assert metadata_a[2] is metadata_b[2]
  assert metadata_a[3] is metadata_b[3]
  assert calls == {"bilinear": 1, "position": 1, "cu": 1}

def test_gui_vla_from_config_on_meta_uses_project_local_qwen_builder(monkeypatch, tmp_path: Path) -> None:
  captured: dict[str, object] = {}
  # This is a builder-isolation fixture, not a file-backed source migration.
  monkeypatch.setattr(GuiVLAModelConfig, "from_model_path", classmethod(
    lambda cls, path: GuiVLAModelConfig(qwen_model_path=path,
      bridge=VisualMemoryBridgeConfig(qwen_hidden_dim=2))))

  def fake_build_local_qwen(model_path, *, local_files_only):
    captured["model_path"] = model_path
    captured["local_files_only"] = local_files_only
    return _FakeLocalQwenForTest(vocab_size=8, hidden_size=2, num_layers=1)

  monkeypatch.setattr(qwen_gui_vla, "build_local_qwen3_5_moe_from_model_path", fake_build_local_qwen)

  model = GuiVLAModel.from_config_on_meta(
    tmp_path,
    local_files_only=True,
  )

  assert captured == {
    "model_path": tmp_path,
    "local_files_only": True,
  }
  assert isinstance(model.qwen, _FakeLocalQwenForTest)
  assert model.qwen.config.vocab_size == FINAL_VOCAB_SIZE


def test_gui_vla_from_pretrained_uses_local_builder_and_safetensors(monkeypatch, tmp_path: Path) -> None:
  monkeypatch.setattr(GuiVLAModelConfig, "from_model_path", classmethod(
    lambda cls, path: GuiVLAModelConfig(qwen_model_path=path,
      bridge=VisualMemoryBridgeConfig(qwen_hidden_dim=2))))
  source = _FakeLocalQwenForTest(vocab_size=8, hidden_size=2, num_layers=1)
  with torch.no_grad():
    source.embed_tokens.weight.fill_(1.25)
    source.lm_head.weight.fill_(2.5)
  save_file(
    {name: tensor.detach().clone() for name, tensor in source.state_dict().items()},
    tmp_path / "model.safetensors",
    metadata={"format": "pt"},
  )
  captured: dict[str, object] = {}

  def fake_build_local_qwen(model_path, *, local_files_only):
    captured["model_path"] = model_path
    captured["local_files_only"] = local_files_only
    return _FakeLocalQwenForTest(vocab_size=8, hidden_size=2, num_layers=1)

  monkeypatch.setattr(qwen_gui_vla, "build_local_qwen3_5_moe_from_model_path", fake_build_local_qwen)

  model = GuiVLAModel.from_pretrained(
    tmp_path,
    torch_dtype=torch.float32,
    local_files_only=True,
  )

  assert captured == {
    "model_path": tmp_path,
    "local_files_only": True,
  }
  assert model.qwen.config.vocab_size == FINAL_VOCAB_SIZE
  assert torch.allclose(model.qwen.embed_tokens.weight[:8], source.embed_tokens.weight)
  assert torch.allclose(model.qwen.lm_head.weight[:8], source.lm_head.weight)


def _small_qwen_config() -> dict:
  return {
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    "image_token_id": 30,
    "model_type": "qwen3_5_moe",
    "text_config": {
      "attention_bias": False,
      "attention_dropout": 0.0,
      "attn_output_gate": True,
      "bos_token_id": 1,
      "eos_token_id": 2,
      "full_attention_interval": 2,
      "head_dim": 4,
      "hidden_act": "silu",
      "hidden_size": 16,
      "initializer_range": 0.02,
      "layer_types": ["linear_attention", "full_attention"],
      "linear_conv_kernel_dim": 4,
      "linear_key_head_dim": 4,
      "linear_num_key_heads": 2,
      "linear_num_value_heads": 2,
      "linear_value_head_dim": 4,
      "max_position_embeddings": 64,
      "model_type": "qwen3_5_moe_text",
      "moe_intermediate_size": 8,
      "mtp_num_hidden_layers": 1,
      "mtp_use_dedicated_embeddings": False,
      "num_attention_heads": 4,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "num_hidden_layers": 2,
      "num_key_value_heads": 2,
      "output_router_logits": False,
      "pad_token_id": None,
      "partial_rotary_factor": 0.25,
      "rms_norm_eps": 1e-6,
      "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [1, 1, 2],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000,
        "rope_type": "default",
      },
      "router_aux_loss_coef": 0.001,
      "shared_expert_intermediate_size": 8,
      "tie_word_embeddings": False,
      "use_cache": True,
      "vocab_size": 64,
    },
    "tie_word_embeddings": False,
    "video_token_id": 31,
    "vision_config": {
      "deepstack_visual_indexes": [],
      "depth": 1,
      "hidden_act": "gelu_pytorch_tanh",
      "hidden_size": 16,
      "in_channels": 3,
      "initializer_range": 0.02,
      "intermediate_size": 32,
      "model_type": "qwen3_5_moe",
      "num_heads": 4,
      "num_position_embeddings": 64,
      "out_hidden_size": 16,
      "patch_size": 2,
      "spatial_merge_size": 1,
      "temporal_patch_size": 1,
    },
    "vision_end_token_id": 33,
    "vision_start_token_id": 32,
  }
