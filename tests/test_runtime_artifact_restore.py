import json

import pytest
import torch
from safetensors.torch import save_file

from guipilot.inference.runtime_models import (
  GuiVLARuntimeModel,
  _configure_runtime_training_modules,
  _load_runtime_resident_parameters,
)
from guipilot.models.openpilot_like_vision import VisualMemoryBridgeConfig
from guipilot.models.gui_tokens import GuiTokenSchema
from guipilot.models.qwen3_5_moe_local import (
  LocalQwen3_5MoeConfig,
  build_local_qwen3_5_moe_for_conditional_generation,
)
from guipilot.models.qwen_gui_vla import GuiVLAModel, GuiVLAModelConfig
from guipilot.training.non_backbone import load_qwen_resident_parameters


def tiny_payload():
  return {
    "model_type": "qwen3_5",
    "text_config": {
      "model_type": "qwen3_5_text",
      "hidden_size": 8,
      "num_hidden_layers": 0,
      "vocab_size": 64,
      "num_attention_heads": 2,
      "num_key_value_heads": 1,
      "head_dim": 4,
      "layer_types": [],
      "intermediate_size": 16,
      "rms_norm_eps": 1e-6,
      "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 1.0,
        "mrope_interleaved": True,
        "mrope_section": [1, 1, 0],
      },
    },
    "vision_config": {
      "out_hidden_size": 8,
      "depth": 0,
      "hidden_size": 8,
      "num_heads": 2,
      "intermediate_size": 16,
      "patch_size": 2,
      "spatial_merge_size": 1,
      "temporal_patch_size": 1,
      "num_position_embeddings": 16,
    },
    "guipilot_training": {
      "version": 1,
      "lora_recipe": {
        "attention_rank": 2,
        "shared_mlp_rank": 2,
        "expert_rank": 2,
        "dense_mlp_rank": 2,
        "head_rank": 3,
        "version": 1,
      },
      "input_embedding": {"kind": "partitioned", "base_vocab_size": 64},
      "token_schema": GuiTokenSchema().to_dict(),
      "gui_config": {"vision": {}, "bridge": {}},
    },
  }


def build_tiny_gui_model():
  qwen = build_local_qwen3_5_moe_for_conditional_generation(
    LocalQwen3_5MoeConfig(tiny_payload())
  )
  config = GuiVLAModelConfig(
    training_mode="joint",
    gui_base_vocab_size=64,
    final_vocab_size=GuiTokenSchema().final_vocab_size,
    bridge=VisualMemoryBridgeConfig(
      memory_hidden_dim=8,
      qwen_hidden_dim=8,
      bridge_hidden_dim=8,
    ),
  )
  return GuiVLAModel(
    qwen=qwen,
    config=config,
    memory_encoder=torch.nn.Linear(8, 8),
    memory_bridge=torch.nn.Linear(8, 8),
  )


def artifact_logits(model, token_ids):
  return model.qwen(
    input_ids=token_ids,
    use_cache=False,
    logits_to_keep=0,
  ).logits


def write_tiny_artifact(path, model, *, omitted_names=()):
  payload = tiny_payload()
  (path / "config.json").write_text(json.dumps(payload), encoding="utf-8")
  omitted = set(omitted_names)
  state = {
    name: tensor.detach().contiguous()
    for name, tensor in model.state_dict().items()
    if name not in omitted
  }
  weights_path = path / "model.safetensors"
  save_file(state, weights_path)
  (path / "model.safetensors.index.json").write_text(
    json.dumps(
      {
        "metadata": {},
        "weight_map": {name: weights_path.name for name in state},
      }
    ),
    encoding="utf-8",
  )


def test_self_describing_micro_artifact_restores_real_input_and_head_lora_logits(tmp_path):
  torch.manual_seed(11)
  source = build_tiny_gui_model()
  (tmp_path / "config.json").write_text(json.dumps(tiny_payload()), encoding="utf-8")
  _configure_runtime_training_modules(source, tmp_path)
  with torch.no_grad():
    source.qwen.get_input_embeddings().trainable_rows.fill_(0.125)
    source.qwen.lm_head.lora_a.fill_(0.25)
    source.qwen.lm_head.lora_b.fill_(0.5)
  token_ids = torch.tensor([[1, 64, 7, 95]], dtype=torch.long)
  expected = artifact_logits(source, token_ids).detach()

  write_tiny_artifact(tmp_path, source)

  torch.manual_seed(99)
  restored = build_tiny_gui_model()
  _configure_runtime_training_modules(restored, tmp_path)
  load_qwen_resident_parameters(
    restored,
    model_path=tmp_path,
    device="cpu",
    dtype=torch.float32,
    include_qwen_visual=True,
  )
  actual = artifact_logits(restored, token_ids).detach()

  torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  assert restored.qwen.get_input_embeddings().base_vocab_size == 64
  assert restored.qwen.lm_head.rank == 3


@pytest.mark.parametrize(
  "missing_name",
  (
    "qwen.lm_head.lora_b",
    "memory_encoder.weight",
    "memory_bridge.bias",
    "qwen.lm_head.weight",
  ),
)
def test_self_describing_artifact_rejects_each_missing_resident_tensor(tmp_path, missing_name):
  (tmp_path / "config.json").write_text(json.dumps(tiny_payload()), encoding="utf-8")
  source = build_tiny_gui_model()
  _configure_runtime_training_modules(source, tmp_path)
  write_tiny_artifact(tmp_path, source, omitted_names=(missing_name,))

  restored = build_tiny_gui_model()
  _configure_runtime_training_modules(restored, tmp_path)
  with pytest.raises(RuntimeError) as error:
    _load_runtime_resident_parameters(
      restored,
      model_path=tmp_path,
      device=torch.device("cpu"),
      dtype=torch.float32,
    )

  assert "resident" in str(error.value).lower()
  assert missing_name in str(error.value)


def test_runtime_close_evicts_trainable_and_frozen_resident_parameters(tmp_path):
  (tmp_path / "config.json").write_text(json.dumps(tiny_payload()), encoding="utf-8")
  source = build_tiny_gui_model()
  _configure_runtime_training_modules(source, tmp_path)
  write_tiny_artifact(tmp_path, source)

  restored = build_tiny_gui_model()
  _configure_runtime_training_modules(restored, tmp_path)
  load_result = _load_runtime_resident_parameters(
    restored,
    model_path=tmp_path,
    device=torch.device("cpu"),
    dtype=torch.float32,
  )

  class ClosedResidentManager:
    def __init__(self):
      self.closed = False

    def close(self):
      self.closed = True

  manager = ClosedResidentManager()
  runtime = GuiVLARuntimeModel.__new__(GuiVLARuntimeModel)
  runtime.model = restored
  runtime.resident_manager = manager
  runtime.resident_parameter_store = load_result.store
  runtime.frozen_resident_parameter_store = load_result.frozen_store
  runtime._closed = False

  runtime.close()

  assert manager.closed is True
  assert restored.get_parameter("qwen.lm_head.weight").is_meta
  assert restored.get_parameter("qwen.model.language_model.embed_tokens.weight").is_meta
  assert all(restored.get_parameter(name).is_meta for name in load_result.store.names)
  assert load_result.frozen_store is not None
  assert all(restored.get_parameter(name).is_meta for name in load_result.frozen_store.names)
  runtime.close()
