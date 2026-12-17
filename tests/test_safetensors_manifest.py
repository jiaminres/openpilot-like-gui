import json

import torch
from safetensors.torch import save_file

from guipilot.models.qwen_weight_mapping import QwenWeightNameMapping
from guipilot.training import ParameterSpec, build_safetensors_manifest, load_cpu_master_store_from_safetensors


def write_fake_sharded_model(tmp_path):
  shard1 = {
    "model.language_model.layers.0.input_layernorm.weight": torch.ones(4, dtype=torch.float32),
    "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.arange(16, dtype=torch.float32).reshape(2, 2, 4),
  }
  shard2 = {
    "lm_head.weight": torch.zeros(3, 4, dtype=torch.float32),
    "model.language_model.layers.1.linear_attn.out_proj.weight": torch.full((2, 2), 5.0, dtype=torch.float32),
  }
  save_file(shard1, tmp_path / "model-00001-of-00002.safetensors", metadata={"format": "pt"})
  save_file(shard2, tmp_path / "model-00002-of-00002.safetensors", metadata={"format": "pt"})
  weight_map = {
    name: "model-00001-of-00002.safetensors" for name in shard1
  } | {
    name: "model-00002-of-00002.safetensors" for name in shard2
  }
  with (tmp_path / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
    json.dump({"metadata": {"total_size": 144}, "weight_map": weight_map}, f)
  return tmp_path


def test_build_safetensors_manifest_reads_shapes_layers_and_qat_targets(tmp_path):
  model_path = write_fake_sharded_model(tmp_path)

  manifest = build_safetensors_manifest(model_path)
  summary = manifest.summary()
  expert = manifest.entry("model.language_model.layers.0.mlp.experts.gate_up_proj")
  lm_head = manifest.entry("lm_head.weight")

  assert summary.tensor_count == 4
  assert summary.shard_count == 2
  assert summary.total_params == 36
  assert summary.backbone_params == 24
  assert summary.qat_target_tensors == 1
  assert summary.qat_target_params == 16
  assert expert.shape == (2, 2, 4)
  assert expert.dtype == "F32"
  assert expert.layer_index == 0
  assert expert.is_qat_target is True
  assert lm_head.layer_index is None


def test_build_safetensors_manifest_orders_backbone_by_execution(tmp_path):
  tensors = {
    "model.language_model.layers.10.mlp.experts.down_proj": torch.zeros(1, dtype=torch.float32),
    "model.language_model.layers.2.mlp.experts.down_proj": torch.zeros(1, dtype=torch.float32),
    "model.language_model.layers.2.self_attn.q_proj.weight": torch.zeros((1, 1), dtype=torch.float32),
    "model.language_model.layers.2.input_layernorm.weight": torch.ones(1, dtype=torch.float32),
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

  manifest = build_safetensors_manifest(tmp_path)

  assert manifest.names == (
    "model.language_model.layers.2.input_layernorm.weight",
    "model.language_model.layers.2.self_attn.q_proj.weight",
    "model.language_model.layers.2.mlp.experts.down_proj",
    "model.language_model.layers.10.mlp.experts.down_proj",
  )


def test_build_safetensors_manifest_orders_attention_and_moe_by_real_forward(tmp_path):
  ordered_names = (
    "model.language_model.layers.0.input_layernorm.weight",
    "model.language_model.layers.0.self_attn.q_proj.weight",
    "model.language_model.layers.0.self_attn.q_norm.weight",
    "model.language_model.layers.0.self_attn.k_proj.weight",
    "model.language_model.layers.0.self_attn.k_norm.weight",
    "model.language_model.layers.0.self_attn.v_proj.weight",
    "model.language_model.layers.0.self_attn.o_proj.weight",
    "model.language_model.layers.0.post_attention_layernorm.weight",
    "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
    "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
    "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
    "model.language_model.layers.0.mlp.gate.weight",
    "model.language_model.layers.0.mlp.experts.gate_up_proj",
    "model.language_model.layers.0.mlp.experts.down_proj",
    "model.language_model.layers.0.mlp.shared_expert_gate.weight",
  )
  tensors = {
    name: torch.zeros(1, dtype=torch.float32)
    for name in reversed(ordered_names)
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

  manifest = build_safetensors_manifest(tmp_path)

  assert manifest.names == ordered_names


def test_manifest_selects_entries_by_layer_and_shard(tmp_path):
  manifest = build_safetensors_manifest(write_fake_sharded_model(tmp_path))

  entries = manifest.entries_for_layers([0])
  grouped = manifest.entries_by_shard(entries)

  assert {entry.name for entry in entries} == {
    "model.language_model.layers.0.input_layernorm.weight",
    "model.language_model.layers.0.mlp.experts.gate_up_proj",
  }
  assert list(grouped) == ["model-00001-of-00002.safetensors"]


def test_dense_mlp_manifest_and_cpu_buckets_follow_gate_up_down_execution(tmp_path):
  ordered = tuple("model.language_model.layers.0.mlp." + name + ".weight"
                  for name in ("gate_proj", "up_proj", "down_proj"))
  tensors = {name: torch.ones(4, 4) for name in reversed(ordered)}
  save_file(tensors, tmp_path / "model.safetensors")
  (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
    "weight_map": {name: "model.safetensors" for name in tensors},
  }), encoding="utf-8")
  manifest = build_safetensors_manifest(tmp_path)
  assert manifest.names == ordered
  loaded = load_cpu_master_store_from_safetensors(
    manifest, dtype=torch.float32, model_name_prefix="qwen.")
  from guipilot.training import CpuMasterParameterStore
  store = CpuMasterParameterStore(
    {name: loaded.tensor(name) for name in loaded.names},
    {name: loaded.spec(name) for name in loaded.names}, bucket_max_bytes=64)
  expected = tuple("qwen." + name for name in ordered)
  assert store.names == expected
  assert tuple(store.bucket_names(i) for i in range(3)) == tuple((name,) for name in expected)

  from torch import nn
  from guipilot.models.qwen3_5_moe_local import LocalQwen3_5MoeTextConfig, GuiPilotQwen3_5MoeMLP
  from guipilot.training import LayerParameterTransferPool, ParameterBucketResidentManager, TrainingScheduleConfig
  target = nn.Module()
  target.qwen = nn.Module()
  target.qwen.model = nn.Module()
  target.qwen.model.language_model = nn.Module()
  target.qwen.model.language_model.layers = nn.ModuleList([nn.Module()])
  with torch.device('meta'):
    target.qwen.model.language_model.layers[0].mlp = GuiPilotQwen3_5MoeMLP(
      LocalQwen3_5MoeTextConfig({'hidden_size': 4, 'hidden_act': 'silu'}), 4)
  target.requires_grad_(False)
  pool = LayerParameterTransferPool(target, bucket_slot_count=1, max_bucket_bytes=64, device='cpu')
  manager = ParameterBucketResidentManager(target, TrainingScheduleConfig(
    num_layers=1, layer_types=('full_attention',), resident_bucket_slots=1),
    store, device='cpu', parameter_transfer_pool=pool)
  try:
    with torch.no_grad(), manager.parameter_execution((0,), retain_for_backward=False):
      actual = target.qwen.model.language_model.layers[0].mlp(torch.eye(4))
    expected_value = torch.nn.functional.silu(torch.ones(4, 4)) @ torch.ones(4, 4)
    torch.testing.assert_close(actual, expected_value)
    assert pool.free_parameter_slots == 1
    assert all(p.is_meta for p in target.parameters())
  finally:
    manager.close()


def test_manifest_load_plan_for_layers(tmp_path):
  manifest = build_safetensors_manifest(write_fake_sharded_model(tmp_path))

  plan = manifest.load_plan_for_layers([0, 1])

  assert plan.layer_indices == (0, 1)
  assert plan.tensor_count == 3
  assert plan.shard_files == ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
  assert plan.total_params == 24
  assert plan.qat_target_tensors == 1
  assert plan.qat_target_params == 16


def test_load_cpu_master_store_from_safetensors_by_layer(tmp_path):
  manifest = build_safetensors_manifest(write_fake_sharded_model(tmp_path))

  store = load_cpu_master_store_from_safetensors(
    manifest,
    layer_indices=[0],
    dtype=torch.float32,
    model_name_prefix="qwen.",
  )

  assert store.names == (
    "qwen.model.language_model.layers.0.input_layernorm.weight",
    "qwen.model.language_model.layers.0.mlp.experts.gate_up_proj",
  )
  tensor = store.tensor("qwen.model.language_model.layers.0.mlp.experts.gate_up_proj")
  assert torch.equal(tensor, torch.arange(16, dtype=torch.float32).reshape(2, 2, 4))
  assert store.spec("qwen.model.language_model.layers.0.mlp.experts.gate_up_proj").layer_index == 0


def test_load_cpu_master_store_from_safetensors_uses_qwen_name_mapping(tmp_path):
  manifest = build_safetensors_manifest(write_fake_sharded_model(tmp_path))
  mapping = QwenWeightNameMapping(model_prefix="local_qwen.")

  store = load_cpu_master_store_from_safetensors(
    manifest,
    names=["lm_head.weight"],
    dtype=torch.float32,
    name_mapping=mapping,
  )

  assert store.names == ("local_qwen.lm_head.weight",)
  assert torch.equal(store.tensor("local_qwen.lm_head.weight"), torch.zeros(3, 4, dtype=torch.float32))


def test_load_cpu_master_store_from_safetensors_pads_to_target_shape(tmp_path):
  manifest = build_safetensors_manifest(write_fake_sharded_model(tmp_path))

  store = load_cpu_master_store_from_safetensors(
    manifest,
    names=["lm_head.weight"],
    dtype=torch.float32,
    target_shapes_by_model_name={"qwen.lm_head.weight": (5, 4)},
  )

  tensor = store.tensor("qwen.lm_head.weight")
  assert tuple(tensor.shape) == (5, 4)
  assert torch.equal(tensor[:3], torch.zeros(3, 4, dtype=torch.float32))
  assert torch.equal(tensor[3:], torch.zeros(2, 4, dtype=torch.float32))


def test_load_cpu_master_store_from_safetensors_accepts_extra_model_specs_and_loaders(tmp_path):
  manifest = build_safetensors_manifest(write_fake_sharded_model(tmp_path))

  store = load_cpu_master_store_from_safetensors(
    manifest,
    names=["lm_head.weight"],
    dtype=torch.float32,
    extra_model_specs={
      "memory_encoder.weight": ParameterSpec(
        name="memory_encoder.weight",
        shape=(2, 3),
        dtype=torch.float32,
        numel=6,
        layer_index=None,
        pinned=False,
      ),
      "memory_bridge.weight": ParameterSpec(
        name="memory_bridge.weight",
        shape=(3, 2),
        dtype=torch.float32,
        numel=6,
        layer_index=None,
        pinned=False,
      ),
    },
    extra_model_loaders={
      "memory_encoder.weight": lambda: torch.ones((2, 3), dtype=torch.float32),
      "memory_bridge.weight": lambda: torch.full((3, 2), 2.0, dtype=torch.float32),
    },
  )

  assert store.names == (
    "memory_encoder.weight",
    "memory_bridge.weight",
    "qwen.lm_head.weight",
  )
  assert torch.equal(store.tensor("memory_encoder.weight"), torch.ones((2, 3), dtype=torch.float32))
  assert torch.equal(store.tensor("memory_bridge.weight"), torch.full((3, 2), 2.0, dtype=torch.float32))
  assert any("memory_encoder.weight" in bucket.names for bucket in store.bucket_layout.buckets)


def test_qwen_weight_name_mapping_round_trips_external_and_resident_names():
  mapping = QwenWeightNameMapping(model_prefix="qwen.")

  assert mapping.model_parameter_name("model.language_model.layers.0.self_attn.q_proj.weight") == (
    "qwen.model.language_model.layers.0.self_attn.q_proj.weight"
  )
  assert mapping.external_name_from_model_parameter("qwen.lm_head.weight") == "lm_head.weight"
  assert mapping.resident_qwen_visual_name_to_model_parameter("qwen_visual.patch_embed.proj.weight") == (
    "qwen.model.visual.patch_embed.proj.weight"
  )
  assert mapping.resident_qwen_visual_name_to_model_parameter("memory_bridge.weight") is None


def test_load_cpu_master_store_from_safetensors_rejects_ambiguous_selection(tmp_path):
  manifest = build_safetensors_manifest(write_fake_sharded_model(tmp_path))

  try:
    load_cpu_master_store_from_safetensors(
      manifest,
      names=["lm_head.weight"],
      layer_indices=[0],
    )
  except ValueError as exc:
    assert "either names or layer_indices" in str(exc)
  else:
    raise AssertionError("Expected ambiguous selection error")
