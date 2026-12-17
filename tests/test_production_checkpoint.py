import json
from pathlib import Path

import pytest
import torch
from torch import nn

from guipilot.models.qwen_weight_mapping import QwenWeightNameMapping
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.production_checkpoint import (
  FULL_EPOCH_CHECKPOINT,
  FULL_PRODUCTION_MODEL,
  FULL_STEP_CHECKPOINT,
  find_latest_verified_production_checkpoint,
  load_named_tensor_state_hf_folder,
  production_checkpoint_dir,
  prune_previous_verified_epoch_checkpoints,
  prune_previous_verified_step_checkpoints,
  save_named_tensor_state_hf_folder,
  save_parameter_store_hf_folder,
  save_production_checkpoint_manifest,
  verify_production_checkpoint_manifest,
)
from guipilot.training.safetensors_manifest import (
  build_safetensors_manifest,
  load_cpu_master_store_from_safetensors,
)


class TinyBackbone(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.qwen = nn.Module()
    self.qwen.model = nn.Module()
    self.qwen.model.language_model = nn.Module()
    self.qwen.model.language_model.layers = nn.ModuleList([nn.Linear(2, 2, bias=False)])


def test_production_checkpoint_manifest_verifies_full_weight_files(tmp_path):
  model = TinyBackbone()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  artifact_dir = production_checkpoint_dir(tmp_path, completed_epochs=1)
  weight_files = save_parameter_store_hf_folder(artifact_dir, store, max_shard_bytes=32)

  manifest = save_production_checkpoint_manifest(
    artifact_dir,
    artifact_type=FULL_EPOCH_CHECKPOINT,
    completed_epochs=1,
    target_epochs=3,
    weight_files=weight_files,
    full_weight_coverage=True,
    training_state={
      "current_epoch_step": 0,
      "lora_rank": 1024,
      "resident_bucket_slots": 2,
      "checkpoint_recompute_layers": 1,
      "optimizer_state_location": "cpu",
    },
    tokenizer={
      "final_vocab_size": 252926,
      "tokenizer_vocab_hash": "hash",
      "added_tokens_hash": "added",
      "gui_token_schema_version": "v0.1",
      "openpilot_like_visual_token_schema_version": "v0.1",
      "qwen_chat_multimodal_token_compatibility": "unchecked",
    },
  )

  payload = json.loads(manifest.read_text(encoding="utf-8"))
  assert payload["artifact_type"] == FULL_EPOCH_CHECKPOINT
  assert payload["completed_epochs"] == 1
  assert payload["global_step"] == 0
  assert payload["verified"] is True
  assert verify_production_checkpoint_manifest(manifest.parent) is True
  restored = load_cpu_master_store_from_safetensors(
    build_safetensors_manifest(artifact_dir),
    dtype=torch.float32,
    model_name_prefix="",
  )
  assert restored.names == store.names
  assert torch.equal(restored.tensor(store.names[0]), store.tensor(store.names[0]))


def test_save_parameter_store_hf_folder_can_export_external_qwen_names(tmp_path):
  model = nn.Module()
  model.qwen = nn.Module()
  model.qwen.lm_head = nn.Linear(2, 3, bias=False)
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)

  model_dir = tmp_path / "qwen-external"
  save_parameter_store_hf_folder(
    model_dir,
    store,
    name_mapping=QwenWeightNameMapping(model_prefix="qwen."),
  )
  restored = load_cpu_master_store_from_safetensors(
    build_safetensors_manifest(model_dir),
    dtype=torch.float32,
    model_name_prefix="",
  )

  assert restored.names == ("lm_head.weight",)
  assert torch.equal(restored.tensor("lm_head.weight"), store.tensor("qwen.lm_head.weight"))


def test_production_checkpoint_manifest_normalizes_relative_weight_paths(monkeypatch, tmp_path):
  monkeypatch.chdir(tmp_path)
  model = TinyBackbone()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  artifact_dir = production_checkpoint_dir(Path("outputs/train/relative"), completed_epochs=1)
  weight_files = save_parameter_store_hf_folder(artifact_dir, store)

  manifest = save_production_checkpoint_manifest(
    artifact_dir,
    artifact_type=FULL_EPOCH_CHECKPOINT,
    completed_epochs=1,
    target_epochs=1,
    weight_files=weight_files,
    full_weight_coverage=True,
    training_state={"current_epoch_step": 0},
    tokenizer={},
  )

  payload = json.loads(manifest.read_text(encoding="utf-8"))
  assert payload["weight_files"] == [
    "model.safetensors.index.json",
    "model-00001-of-00001.safetensors",
  ]
  assert payload["verified"] is True
  assert verify_production_checkpoint_manifest(manifest.parent) is True
  restored = load_cpu_master_store_from_safetensors(
    build_safetensors_manifest(artifact_dir),
    dtype=torch.float32,
    model_name_prefix="",
  )
  assert restored.names == store.names


def test_named_tensor_state_hf_folder_roundtrip(tmp_path):
  model_dir = tmp_path / "resident"
  save_named_tensor_state_hf_folder(
    model_dir,
    {
      "memory_encoder.weight": torch.ones((2,), dtype=torch.float32),
      "memory_bridge.weight": torch.arange(3, dtype=torch.float32),
    },
    index_filename="optimizer.safetensors.index.json",
    shard_prefix="optimizer",
    metadata={"optimizer_step": 7},
  )

  restored = {
    "memory_encoder.weight": torch.empty((2,), dtype=torch.bfloat16),
    "memory_bridge.weight": torch.empty((3,), dtype=torch.bfloat16),
  }
  metadata = load_named_tensor_state_hf_folder(
    model_dir,
    restored,
    index_filename="optimizer.safetensors.index.json",
  )

  assert set(restored) == {"memory_encoder.weight", "memory_bridge.weight"}
  assert metadata["optimizer_step"] == 7
  assert restored["memory_encoder.weight"].dtype == torch.bfloat16
  assert torch.equal(restored["memory_encoder.weight"].float(), torch.ones((2,), dtype=torch.float32))
  assert torch.equal(restored["memory_bridge.weight"].float(), torch.arange(3, dtype=torch.float32))


def test_named_tensor_state_rejects_metadata_before_opening_shards(tmp_path):
  model_dir = tmp_path / "resident"
  index_path, shard_path = save_named_tensor_state_hf_folder(
    model_dir,
    {"weight": torch.ones((2,), dtype=torch.float32)},
    index_filename="optimizer.safetensors.index.json",
    shard_prefix="optimizer",
    metadata={"optimizer_format": "old-format", "optimizer_version": 1},
  )[:2]
  del index_path
  shard_path.write_bytes(b"corrupt shard that must not be opened")
  target = torch.zeros((2,), dtype=torch.float32)

  with pytest.raises(ValueError, match="optimizer_format"):
    load_named_tensor_state_hf_folder(
      model_dir,
      {"weight": target},
      index_filename="optimizer.safetensors.index.json",
      expected_metadata={"optimizer_format": "current-format", "optimizer_version": 1},
    )

  assert torch.equal(target, torch.zeros_like(target))


def test_named_tensor_state_rejects_shard_path_outside_artifact(tmp_path):
  model_dir = tmp_path / "resident"
  model_dir.mkdir()
  (model_dir / "optimizer.safetensors.index.json").write_text(
    json.dumps({
      "metadata": {},
      "weight_map": {"weight": "../outside.safetensors"},
    }),
    encoding="utf-8",
  )

  with pytest.raises(ValueError, match="escapes artifact directory"):
    load_named_tensor_state_hf_folder(
      model_dir,
      {"weight": torch.zeros((2,), dtype=torch.float32)},
      index_filename="optimizer.safetensors.index.json",
    )


def test_production_checkpoint_manifest_rejects_missing_or_partial_weights(tmp_path):
  missing_manifest = save_production_checkpoint_manifest(
    tmp_path / "missing",
    artifact_type=FULL_EPOCH_CHECKPOINT,
    completed_epochs=1,
    target_epochs=1,
    weight_files=["model.safetensors.index.json"],
    full_weight_coverage=True,
    training_state={"current_epoch_step": 0},
    tokenizer={},
  )
  partial_dir = tmp_path / "partial"
  model = TinyBackbone()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  partial_weight_files = save_parameter_store_hf_folder(partial_dir, store)
  partial_manifest = save_production_checkpoint_manifest(
    partial_dir,
    artifact_type=FULL_EPOCH_CHECKPOINT,
    completed_epochs=1,
    target_epochs=1,
    weight_files=partial_weight_files,
    full_weight_coverage=False,
    training_state={"current_epoch_step": 0},
    tokenizer={},
  )

  assert verify_production_checkpoint_manifest(missing_manifest.parent) is False
  assert verify_production_checkpoint_manifest(partial_manifest.parent) is False


def test_production_checkpoint_manifest_rejects_corrupt_safetensors_header(tmp_path):
  artifact_dir = tmp_path / "corrupt"
  model = TinyBackbone()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  weight_files = save_parameter_store_hf_folder(artifact_dir, store)
  shard_path = next(path for path in weight_files if path.suffix == ".safetensors")
  shard_path.write_bytes(b"corrupt")

  manifest = save_production_checkpoint_manifest(
    artifact_dir,
    artifact_type=FULL_EPOCH_CHECKPOINT,
    completed_epochs=1,
    target_epochs=1,
    weight_files=weight_files,
    full_weight_coverage=True,
    training_state={"current_epoch_step": 0},
    tokenizer={},
  )

  assert json.loads(manifest.read_text(encoding="utf-8"))["verified"] is False
  assert verify_production_checkpoint_manifest(artifact_dir) is False


def test_production_checkpoint_manifest_rejects_index_tensor_mismatch(tmp_path):
  artifact_dir = tmp_path / "index-mismatch"
  model = TinyBackbone()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  weight_files = save_parameter_store_hf_folder(artifact_dir, store)
  index_path = artifact_dir / "model.safetensors.index.json"
  index_payload = json.loads(index_path.read_text(encoding="utf-8"))
  shard_name = next(iter(index_payload["weight_map"].values()))
  index_payload["weight_map"]["unexpected.weight"] = shard_name
  index_path.write_text(json.dumps(index_payload), encoding="utf-8")

  manifest = save_production_checkpoint_manifest(
    artifact_dir,
    artifact_type=FULL_EPOCH_CHECKPOINT,
    completed_epochs=1,
    target_epochs=1,
    weight_files=weight_files,
    full_weight_coverage=True,
    training_state={"current_epoch_step": 0},
    tokenizer={},
  )

  assert verify_production_checkpoint_manifest(manifest.parent) is False


def test_production_checkpoint_manifest_requires_artifact_directory(tmp_path):
  manifest = _write_verified_artifact(tmp_path, completed_epochs=1, artifact_type=FULL_EPOCH_CHECKPOINT)

  try:
    verify_production_checkpoint_manifest(manifest)
  except ValueError as exc:
    assert "artifact directory" in str(exc)
  else:
    raise AssertionError("manifest file path should be rejected")


def test_find_latest_verified_production_checkpoint_and_prune_epochs(tmp_path):
  first = _write_verified_artifact(tmp_path, completed_epochs=1, artifact_type=FULL_EPOCH_CHECKPOINT)
  second = _write_verified_artifact(tmp_path, completed_epochs=2, artifact_type=FULL_EPOCH_CHECKPOINT)
  final = _write_verified_artifact(tmp_path, completed_epochs=2, artifact_type=FULL_PRODUCTION_MODEL)

  latest_epoch = find_latest_verified_production_checkpoint(tmp_path, artifact_types=(FULL_EPOCH_CHECKPOINT,))
  latest_any = find_latest_verified_production_checkpoint(tmp_path)

  assert latest_epoch is not None
  assert latest_epoch.manifest_path == second
  assert latest_any is not None
  assert latest_any.manifest_path in {second, final}

  removed = prune_previous_verified_epoch_checkpoints(tmp_path, keep=latest_epoch)

  assert removed == (first.parent.resolve(),)
  assert not first.parent.exists()
  assert second.parent.exists()
  assert final.parent.exists()


def test_find_latest_verified_production_checkpoint_and_prune_step_artifacts(tmp_path):
  first = _write_verified_artifact(
    tmp_path,
    completed_epochs=1,
    current_epoch_step=100,
    artifact_type=FULL_STEP_CHECKPOINT,
    global_step=600,
  )
  second = _write_verified_artifact(
    tmp_path,
    completed_epochs=1,
    current_epoch_step=120,
    artifact_type=FULL_STEP_CHECKPOINT,
    global_step=620,
  )
  older_higher_global = _write_verified_artifact(
    tmp_path,
    completed_epochs=1,
    current_epoch_step=90,
    artifact_type=FULL_STEP_CHECKPOINT,
    global_step=900,
  )

  latest = find_latest_verified_production_checkpoint(tmp_path, artifact_types=(FULL_STEP_CHECKPOINT,))

  assert latest is not None
  assert latest.manifest_path == second
  assert latest.training_state["current_epoch_step"] == 120

  removed = prune_previous_verified_step_checkpoints(tmp_path, keep=latest)

  assert set(removed) == {first.parent.resolve()}
  assert not first.parent.exists()
  assert older_higher_global.parent.exists()  # Never prune a higher global step.
  assert second.parent.exists()


def test_production_step_checkpoint_dir_requires_global_step(tmp_path):
  try:
    production_checkpoint_dir(tmp_path, completed_epochs=1, artifact_type=FULL_STEP_CHECKPOINT)
  except ValueError as exc:
    assert "requires global_step" in str(exc)
  else:
    raise AssertionError("step checkpoint dir should require global_step")

  assert production_checkpoint_dir(tmp_path, completed_epochs=1, artifact_type=FULL_STEP_CHECKPOINT, global_step=10).name == "step-000000010"


def _write_verified_artifact(
  tmp_path,
  *,
  completed_epochs: int,
  artifact_type: str,
  global_step: int = 0,
  current_epoch_step: int = 0,
):
  artifact_dir = production_checkpoint_dir(
    tmp_path,
    completed_epochs=completed_epochs,
    artifact_type=artifact_type,
    global_step=global_step if artifact_type == FULL_STEP_CHECKPOINT else None,
  )
  artifact_dir.mkdir(parents=True, exist_ok=True)
  model = TinyBackbone()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  weight_files = save_parameter_store_hf_folder(artifact_dir, store)
  return save_production_checkpoint_manifest(
    artifact_dir,
    artifact_type=artifact_type,
    completed_epochs=completed_epochs,
    global_step=global_step,
    target_epochs=max(1, completed_epochs),
    weight_files=weight_files,
    full_weight_coverage=True,
    training_state={"current_epoch_step": current_epoch_step,
                    "training_run_id": "fixture-run", "dataset_fingerprint": "fixture-data",
                    "lora_recipe": {"attention_rank": 8}, "epoch_steps_at_save": 500,
                    "micro_batch_size": 1, "max_context_tokens": 128,
                    "supervision_policy": "all", "history_turn_sample_ratio": 1.0,
                    "gradient_accumulation_steps": 1},
    tokenizer={},
  )
