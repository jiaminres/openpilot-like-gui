import json

import pytest
import torch
from torch import nn

from guipilot.training.cpu_adamw import CpuAdamWConfig, CpuAdamWStateStore
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.qwen_window_checkpoint import (
  find_latest_qwen_window_training_checkpoint,
  list_qwen_window_training_checkpoints,
  load_qwen_window_training_checkpoint,
  load_qwen_window_training_checkpoint_metadata,
  prune_qwen_window_training_checkpoints,
  qwen_window_training_checkpoint_metadata_path,
  save_qwen_window_training_checkpoint,
)


class TinyWindowModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.weight = nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32))


class TinyResidentModule(nn.Module):
  def __init__(self):
    super().__init__()
    self.proj = nn.Linear(2, 2, bias=False)


def test_qwen_window_checkpoint_roundtrip_restores_store_and_optimizer(tmp_path):
  model = TinyWindowModel()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  optimizer = CpuAdamWStateStore(store, ["weight"], CpuAdamWConfig(learning_rate=1e-3))
  optimizer.apply_gradients({"weight": torch.ones((2, 2), dtype=torch.float32)})
  expected_weight = store.tensor("weight").clone()
  path = tmp_path / "checkpoint.pt"

  saved = save_qwen_window_training_checkpoint(
    path,
    parameter_store=store,
    optimizer=optimizer,
    model_path="model",
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
    layer_types=("full_attention",),
    global_step=7,
    losses=(1.5, 1.0),
    dtype="torch.bfloat16",
    batch_source="jsonl",
  )
  metadata_path = qwen_window_training_checkpoint_metadata_path(saved)

  with torch.no_grad():
    store.tensor("weight").zero_()
  restored_optimizer = CpuAdamWStateStore(store, ["weight"], CpuAdamWConfig(learning_rate=1e-3))
  loaded = load_qwen_window_training_checkpoint(
    saved,
    parameter_store=store,
    optimizer=restored_optimizer,
    expected_train_window_index=3,
    expected_window_size=1,
    expected_layer_indices=(3,),
  )

  assert loaded.global_step == 7
  assert loaded.losses == (1.5, 1.0)
  assert loaded.layer_types == ("full_attention",)
  assert torch.allclose(store.tensor("weight"), expected_weight)
  assert restored_optimizer.step == 1
  sidecar = json.loads(metadata_path.read_text(encoding="utf-8"))
  assert sidecar["format"] == "guipilot.qwen_window_training"
  assert sidecar["metadata"]["global_step"] == 7
  assert sidecar["metadata"]["layer_indices"] == [3]
  assert sidecar["metadata"]["parameter_count"] == 4
  assert sidecar["metadata"]["optimizer_state_tensors"] == 2
  assert sidecar["metadata"]["optimizer_state_numel"] == 8
  metadata = load_qwen_window_training_checkpoint_metadata(saved)
  assert metadata.checkpoint_path == saved
  assert metadata.metadata_path == metadata_path
  assert metadata.global_step == 7
  assert metadata.train_window_index == 3
  assert metadata.window_size == 1
  assert metadata.layer_indices == (3,)


def test_qwen_window_checkpoint_roundtrip_restores_resident_module_and_optimizer(tmp_path):
  model = TinyWindowModel()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  optimizer = CpuAdamWStateStore(store, ["weight"], CpuAdamWConfig(learning_rate=1e-3))
  resident = TinyResidentModule()
  resident_optimizer = torch.optim.AdamW(resident.parameters(), lr=1e-3)
  loss = resident.proj.weight.sum()
  loss.backward()
  resident_optimizer.step()
  resident_optimizer.zero_grad(set_to_none=True)
  expected_resident = {name: tensor.clone() for name, tensor in resident.state_dict().items()}

  saved = save_qwen_window_training_checkpoint(
    tmp_path / "checkpoint.pt",
    parameter_store=store,
    optimizer=optimizer,
    resident_module_state=resident.state_dict(),
    resident_optimizer_state=resident_optimizer.state_dict(),
    resident_parameter_names=tuple(name for name, _ in resident.named_parameters()),
    resident_parameter_count=sum(parameter.numel() for parameter in resident.parameters()),
    model_path="model",
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
    layer_types=("full_attention",),
    global_step=2,
    losses=(1.0,),
    dtype="torch.bfloat16",
    batch_source="jsonl",
  )

  with torch.no_grad():
    resident.proj.weight.zero_()
  restored_optimizer = torch.optim.AdamW(resident.parameters(), lr=1e-3)
  load_qwen_window_training_checkpoint(
    saved,
    parameter_store=store,
    optimizer=optimizer,
    resident_module=resident,
    resident_optimizer=restored_optimizer,
    expected_train_window_index=3,
    expected_window_size=1,
    expected_layer_indices=(3,),
  )

  assert torch.allclose(resident.proj.weight, expected_resident["proj.weight"])
  assert restored_optimizer.state_dict()["state"]
  sidecar = json.loads(qwen_window_training_checkpoint_metadata_path(saved).read_text(encoding="utf-8"))
  assert sidecar["version"] == 2
  assert sidecar["metadata"]["resident_parameter_names"] == ["proj.weight"]
  assert sidecar["metadata"]["resident_parameter_count"] == 4


def test_qwen_window_checkpoint_rejects_resident_checkpoint_without_active_resident_module(tmp_path):
  model = TinyWindowModel()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  optimizer = CpuAdamWStateStore(store, ["weight"], CpuAdamWConfig(learning_rate=1e-3))
  resident = TinyResidentModule()
  resident_optimizer = torch.optim.AdamW(resident.parameters(), lr=1e-3)
  path = save_qwen_window_training_checkpoint(
    tmp_path / "checkpoint.pt",
    parameter_store=store,
    optimizer=optimizer,
    resident_module_state=resident.state_dict(),
    resident_optimizer_state=resident_optimizer.state_dict(),
    resident_parameter_names=tuple(name for name, _ in resident.named_parameters()),
    resident_parameter_count=sum(parameter.numel() for parameter in resident.parameters()),
    model_path="model",
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
    layer_types=("full_attention",),
    global_step=1,
    losses=(1.0,),
    dtype="torch.bfloat16",
    batch_source="jsonl",
  )

  with pytest.raises(ValueError, match="contains resident module parameters"):
    load_qwen_window_training_checkpoint(
      path,
      parameter_store=store,
      optimizer=optimizer,
      expected_train_window_index=3,
      expected_window_size=1,
      expected_layer_indices=(3,),
    )


def test_qwen_window_checkpoint_rejects_visual_resume_from_nonresident_checkpoint(tmp_path):
  model = TinyWindowModel()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  optimizer = CpuAdamWStateStore(store, ["weight"], CpuAdamWConfig(learning_rate=1e-3))
  path = save_qwen_window_training_checkpoint(
    tmp_path / "checkpoint.pt",
    parameter_store=store,
    optimizer=optimizer,
    model_path="model",
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
    layer_types=("full_attention",),
    global_step=1,
    losses=(1.0,),
    dtype="torch.bfloat16",
    batch_source="jsonl",
  )
  resident = TinyResidentModule()
  resident_optimizer = torch.optim.AdamW(resident.parameters(), lr=1e-3)

  with pytest.raises(ValueError, match="does not contain resident module parameters"):
    load_qwen_window_training_checkpoint(
      path,
      parameter_store=store,
      optimizer=optimizer,
      resident_module=resident,
      resident_optimizer=resident_optimizer,
      expected_train_window_index=3,
      expected_window_size=1,
      expected_layer_indices=(3,),
    )


def test_qwen_window_checkpoint_rejects_window_mismatch(tmp_path):
  model = TinyWindowModel()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  optimizer = CpuAdamWStateStore(store, ["weight"])
  path = save_qwen_window_training_checkpoint(
    tmp_path / "checkpoint.pt",
    parameter_store=store,
    optimizer=optimizer,
    model_path="model",
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
    layer_types=("full_attention",),
    global_step=1,
    losses=(1.0,),
    dtype="torch.bfloat16",
    batch_source="unit-test",
  )

  with pytest.raises(ValueError, match="train_window_index"):
    load_qwen_window_training_checkpoint(
      path,
      parameter_store=store,
      optimizer=optimizer,
      expected_train_window_index=4,
      expected_window_size=1,
      expected_layer_indices=(3,),
    )


def test_find_latest_qwen_window_checkpoint_uses_sidecars(tmp_path):
  model = TinyWindowModel()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  optimizer = CpuAdamWStateStore(store, ["weight"])
  first = save_qwen_window_training_checkpoint(
    tmp_path / "qwen-window-03-step-00000001.pt",
    parameter_store=store,
    optimizer=optimizer,
    model_path="model",
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
    layer_types=("full_attention",),
    global_step=1,
    losses=(1.0,),
    dtype="torch.bfloat16",
    batch_source="jsonl",
  )
  second = save_qwen_window_training_checkpoint(
    tmp_path / "qwen-window-03-step-00000004.pt",
    parameter_store=store,
    optimizer=optimizer,
    model_path="model",
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
    layer_types=("full_attention",),
    global_step=4,
    losses=(1.0, 0.5),
    dtype="torch.bfloat16",
    batch_source="jsonl",
  )
  save_qwen_window_training_checkpoint(
    tmp_path / "qwen-window-04-step-00000009.pt",
    parameter_store=store,
    optimizer=optimizer,
    model_path="model",
    train_window_index=4,
    window_size=1,
    layer_indices=(4,),
    layer_types=("linear_attention",),
    global_step=9,
    losses=(1.0,),
    dtype="torch.bfloat16",
    batch_source="jsonl",
  )

  latest = find_latest_qwen_window_training_checkpoint(
    tmp_path,
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
  )

  assert latest is not None
  assert latest.checkpoint_path == second
  assert latest.global_step == 4
  assert first.exists()


def test_prune_qwen_window_checkpoints_keeps_latest_matching_window_only(tmp_path):
  model = TinyWindowModel()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  optimizer = CpuAdamWStateStore(store, ["weight"])
  first = save_qwen_window_training_checkpoint(
    tmp_path / "qwen-window-03-step-00000001.pt",
    parameter_store=store,
    optimizer=optimizer,
    model_path="model",
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
    layer_types=("full_attention",),
    global_step=1,
    losses=(1.0,),
    dtype="torch.bfloat16",
    batch_source="jsonl",
  )
  second = save_qwen_window_training_checkpoint(
    tmp_path / "qwen-window-03-step-00000002.pt",
    parameter_store=store,
    optimizer=optimizer,
    model_path="model",
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
    layer_types=("full_attention",),
    global_step=2,
    losses=(1.0, 0.5),
    dtype="torch.bfloat16",
    batch_source="jsonl",
  )
  third = save_qwen_window_training_checkpoint(
    tmp_path / "qwen-window-03-step-00000003.pt",
    parameter_store=store,
    optimizer=optimizer,
    model_path="model",
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
    layer_types=("full_attention",),
    global_step=3,
    losses=(1.0, 0.5, 0.25),
    dtype="torch.bfloat16",
    batch_source="jsonl",
  )
  other_window = save_qwen_window_training_checkpoint(
    tmp_path / "qwen-window-04-step-00000009.pt",
    parameter_store=store,
    optimizer=optimizer,
    model_path="model",
    train_window_index=4,
    window_size=1,
    layer_indices=(4,),
    layer_types=("linear_attention",),
    global_step=9,
    losses=(1.0,),
    dtype="torch.bfloat16",
    batch_source="jsonl",
  )

  removed = prune_qwen_window_training_checkpoints(
    tmp_path,
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
    keep_last=2,
  )
  remaining = list_qwen_window_training_checkpoints(
    tmp_path,
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
  )

  assert removed == (first,)
  assert not first.exists()
  assert not qwen_window_training_checkpoint_metadata_path(first).exists()
  assert second.exists()
  assert third.exists()
  assert other_window.exists()
  assert [item.global_step for item in remaining] == [2, 3]


def test_find_latest_qwen_window_checkpoint_rejects_orphan_sidecar(tmp_path):
  model = TinyWindowModel()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  optimizer = CpuAdamWStateStore(store, ["weight"])
  checkpoint = save_qwen_window_training_checkpoint(
    tmp_path / "qwen-window-03-step-00000001.pt",
    parameter_store=store,
    optimizer=optimizer,
    model_path="model",
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
    layer_types=("full_attention",),
    global_step=1,
    losses=(1.0,),
    dtype="torch.bfloat16",
    batch_source="jsonl",
  )
  checkpoint.unlink()

  with pytest.raises(FileNotFoundError, match="checkpoint file is missing"):
    find_latest_qwen_window_training_checkpoint(
      tmp_path,
      train_window_index=3,
      window_size=1,
      layer_indices=(3,),
    )


def test_checkpoint_metadata_resolves_stale_relative_path_to_sibling_checkpoint(tmp_path):
  model = TinyWindowModel()
  store = CpuMasterParameterStore.from_model(model, dtype=torch.float32)
  optimizer = CpuAdamWStateStore(store, ["weight"])
  checkpoint = save_qwen_window_training_checkpoint(
    tmp_path / "qwen-window-03-step-00000001.pt",
    parameter_store=store,
    optimizer=optimizer,
    model_path="model",
    train_window_index=3,
    window_size=1,
    layer_indices=(3,),
    layer_types=("full_attention",),
    global_step=1,
    losses=(1.0,),
    dtype="torch.bfloat16",
    batch_source="jsonl",
  )
  metadata_path = qwen_window_training_checkpoint_metadata_path(checkpoint)
  payload = json.loads(metadata_path.read_text(encoding="utf-8"))
  payload["checkpoint_path"] = "stale/relative/" + checkpoint.name
  metadata_path.write_text(json.dumps(payload), encoding="utf-8")

  metadata = load_qwen_window_training_checkpoint_metadata(metadata_path)

  assert metadata.checkpoint_path == checkpoint
