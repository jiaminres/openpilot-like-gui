import json

import torch
from safetensors.torch import save_file
from torch import nn

from guipilot.models.qwen_lora import LoRALinear
from guipilot.models.qwen_weight_mapping import QwenWeightNameMapping
from guipilot.training import build_safetensors_manifest, load_resident_parameters_from_manifest


class FakeLanguageModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.embed_tokens = nn.Embedding(5, 2, device="meta")
    self.layers = nn.ModuleList([nn.Linear(2, 2, bias=False, device="meta")])
    self.norm = nn.LayerNorm(2, elementwise_affine=True, device="meta")


class FakeQwenModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.language_model = FakeLanguageModel()


class FakeGuiRoot(nn.Module):
  def __init__(self):
    super().__init__()
    self.qwen = nn.Module()
    self.qwen.model = FakeQwenModel()
    self.qwen.lm_head = nn.Linear(2, 5, bias=False, device="meta")


class FakeGuiLocalRoot(FakeGuiRoot):
  def __init__(self):
    super().__init__()
    self.memory_encoder = nn.Linear(2, 3, bias=True, device="meta")
    self.memory_bridge = nn.Linear(3, 2, bias=False, device="meta")


class FakeLocalRoot(nn.Module):
  def __init__(self):
    super().__init__()
    self.local = nn.Module()
    self.local.model = FakeQwenModel()
    self.local.lm_head = nn.Linear(2, 5, bias=False, device="meta")


def write_fake_model(tmp_path):
  tensors = {
    "model.language_model.embed_tokens.weight": torch.arange(6, dtype=torch.float32).reshape(3, 2),
    "model.language_model.layers.0.input_layernorm.weight": torch.ones(2, dtype=torch.float32),
    "model.language_model.norm.weight": torch.ones(2, dtype=torch.float32),
    "model.language_model.norm.bias": torch.zeros(2, dtype=torch.float32),
    "lm_head.weight": torch.arange(6, dtype=torch.float32).reshape(3, 2),
  }
  save_file(tensors, tmp_path / "model-00001-of-00001.safetensors", metadata={"format": "pt"})
  with (tmp_path / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
    json.dump(
      {
        "metadata": {"total_size": 0},
        "weight_map": {name: "model-00001-of-00001.safetensors" for name in tensors},
      },
      f,
    )


def test_load_non_backbone_resident_pads_extended_vocab_and_skips_layers(tmp_path):
  write_fake_model(tmp_path)
  manifest = build_safetensors_manifest(tmp_path)
  model = FakeGuiRoot()

  resident = load_resident_parameters_from_manifest(
    model,
    manifest=manifest,
    device="cpu",
    dtype=torch.float32,
  )

  assert "qwen.model.language_model.layers.0.input_layernorm.weight" not in resident.store.names
  assert resident.stats.tensor_count == 4
  assert resident.stats.padded_tensor_count == 2
  assert resident.stats.skipped_tensor_count == 0
  assert resident.stats.materialized_params == 24
  assert model.qwen.model.language_model.embed_tokens.weight.is_meta is False
  assert model.qwen.lm_head.weight.is_meta is False
  assert torch.allclose(model.qwen.model.language_model.embed_tokens.weight[:3], torch.arange(6).reshape(3, 2).float())
  assert torch.allclose(model.qwen.model.language_model.embed_tokens.weight[3:], torch.zeros(2, 2))


def test_load_non_backbone_resident_uses_qwen_name_mapping(tmp_path):
  write_fake_model(tmp_path)
  manifest = build_safetensors_manifest(tmp_path)
  model = FakeLocalRoot()

  resident = load_resident_parameters_from_manifest(
    model,
    manifest=manifest,
    device="cpu",
    dtype=torch.float32,
    name_mapping=QwenWeightNameMapping(model_prefix="local."),
  )

  assert "local.model.language_model.embed_tokens.weight" in resident.store.names
  assert "local.lm_head.weight" in resident.store.names
  assert model.local.model.language_model.embed_tokens.weight.is_meta is False
  assert model.local.lm_head.weight.is_meta is False


def test_load_non_backbone_resident_initializes_missing_gui_local_modules(tmp_path):
  write_fake_model(tmp_path)
  manifest = build_safetensors_manifest(tmp_path)
  model = FakeGuiLocalRoot()

  resident = load_resident_parameters_from_manifest(
    model,
    manifest=manifest,
    device="cpu",
    dtype=torch.float32,
  )

  assert "memory_encoder.weight" in resident.store.names
  assert "memory_encoder.bias" in resident.store.names
  assert "memory_bridge.weight" in resident.store.names
  assert model.memory_encoder.weight.is_meta is False
  assert model.memory_encoder.bias.is_meta is False
  assert model.memory_bridge.weight.is_meta is False
  assert tuple(resident.store.tensor("memory_encoder.weight").shape) == (3, 2)
  assert tuple(resident.store.tensor("memory_bridge.weight").shape) == (2, 3)


def test_load_non_backbone_resident_initializes_missing_meta_lora(tmp_path):
  write_fake_model(tmp_path)
  manifest = build_safetensors_manifest(tmp_path)
  model = FakeGuiRoot()

  layer = nn.Module()
  layer.self_attn = nn.Module()
  layer.self_attn.q_proj = LoRALinear(nn.Linear(2, 2, bias=False, device="meta"), rank=1)
  model.qwen.model.language_model.layers = nn.ModuleList([layer])

  resident = load_resident_parameters_from_manifest(
    model,
    manifest=manifest,
    device="cpu",
    dtype=torch.float32,
  )

  lora_a_name = "qwen.model.language_model.layers.0.self_attn.q_proj.lora_a"
  lora_b_name = "qwen.model.language_model.layers.0.self_attn.q_proj.lora_b"
  assert lora_a_name in resident.store.names
  assert lora_b_name in resident.store.names
  assert model.qwen.model.language_model.layers[0].self_attn.q_proj.lora_a.is_meta is False
  assert model.qwen.model.language_model.layers[0].self_attn.q_proj.lora_b.is_meta is False
  assert tuple(resident.store.tensor(lora_a_name).shape) == (1, 2)
  assert torch.allclose(resident.store.tensor(lora_b_name), torch.zeros((2, 1)))
