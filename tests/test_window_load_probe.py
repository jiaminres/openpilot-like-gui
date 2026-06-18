import json

import torch
from safetensors.torch import save_file

from guipilot.training.window_load_probe import probe_qwen_window_load


def write_fake_model(tmp_path):
  tensors = {
    "model.language_model.layers.0.input_layernorm.weight": torch.ones(4, dtype=torch.float32),
    "model.language_model.layers.0.linear_attn.out_proj.weight": torch.ones(2, 2, dtype=torch.float32),
    "model.language_model.layers.1.input_layernorm.weight": torch.ones(4, dtype=torch.float32),
    "lm_head.weight": torch.ones(3, 4, dtype=torch.float32),
  }
  save_file(tensors, tmp_path / "model-00001-of-00001.safetensors", metadata={"format": "pt"})
  with (tmp_path / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
    json.dump(
      {
        "metadata": {"total_size": 48},
        "weight_map": {name: "model-00001-of-00001.safetensors" for name in tensors},
      },
      f,
    )
  return tmp_path


def test_probe_qwen_window_load_plan_only(tmp_path):
  result = probe_qwen_window_load(model_path=write_fake_model(tmp_path), window_index=0, load=False)

  assert result.loaded is False
  assert result.plan.layer_indices == (0, 1, 2, 3, 4, 5)
  assert result.plan.tensor_count == 3
  assert result.plan.total_params == 12
  assert result.store_tensor_count == 0


def test_probe_qwen_window_load_actual_load(tmp_path):
  result = probe_qwen_window_load(model_path=write_fake_model(tmp_path), window_index=0, load=True, dtype=torch.float32)

  assert result.loaded is True
  assert result.plan.tensor_count == 3
  assert result.store_tensor_count == 3
  assert result.store_total_params == 12
  assert result.store_backbone_params == 12
  assert result.load_seconds >= 0


def test_probe_qwen_window_materialize_cpu_reports_expected_bytes(tmp_path):
  from pathlib import Path

  from guipilot.training.safetensors_manifest import LayerWindowLoadPlan
  from guipilot.training.window_load_probe import CudaMemorySnapshot, ProcessMemorySnapshot, WindowMaterializeProbeResult

  result = WindowMaterializeProbeResult(
    model_path=Path("fake"),
    window_index=0,
    plan=LayerWindowLoadPlan(
      layer_indices=(0,),
      tensor_count=1,
      shard_files=("fake.safetensors",),
      total_params=12,
      total_bytes=24,
      qat_target_tensors=0,
      qat_target_params=0,
    ),
    device="cuda",
    cpu_load_seconds=0.0,
    materialize_seconds=0.0,
    store_tensor_count=1,
    materialized_tensor_count=1,
    materialized_params=12,
    expected_materialized_bytes=24,
    memory_before=ProcessMemorySnapshot(0),
    memory_after=ProcessMemorySnapshot(0),
    cuda_before=CudaMemorySnapshot(allocated_bytes=0, reserved_bytes=0, max_allocated_bytes=0, max_reserved_bytes=0),
    cuda_after=CudaMemorySnapshot(allocated_bytes=24, reserved_bytes=1024, max_allocated_bytes=24, max_reserved_bytes=1024),
  )

  assert result.cuda_allocated_matches_plan is True


def test_window_lifecycle_result_reports_matching_and_eviction():
  from pathlib import Path

  from guipilot.training.window_load_probe import (
    CudaMemorySnapshot,
    ProcessMemorySnapshot,
    WindowLifecycleEvent,
    WindowLifecycleProbeResult,
  )

  event = WindowLifecycleEvent(
    window_index=0,
    layer_indices=(0, 1),
    tensor_count=2,
    total_params=12,
    expected_materialized_bytes=24,
    cpu_load_seconds=0.0,
    materialize_seconds=0.0,
    evict_seconds=0.0,
    store_tensor_count=2,
    materialized_tensor_count=2,
    materialized_params=12,
    evicted_tensor_count=2,
    memory_before=ProcessMemorySnapshot(0),
    memory_after_load=ProcessMemorySnapshot(100),
    memory_after_evict=ProcessMemorySnapshot(10),
    cuda_before=CudaMemorySnapshot(allocated_bytes=0, reserved_bytes=0, max_allocated_bytes=0, max_reserved_bytes=0),
    cuda_after_materialize=CudaMemorySnapshot(allocated_bytes=24, reserved_bytes=1024, max_allocated_bytes=24, max_reserved_bytes=1024),
    cuda_after_evict=CudaMemorySnapshot(allocated_bytes=0, reserved_bytes=0, max_allocated_bytes=24, max_reserved_bytes=1024),
  )
  result = WindowLifecycleProbeResult(model_path=Path("fake"), device="cuda", window_indices=(0,), events=(event,))

  assert event.cuda_allocated_matches_plan is True
  assert event.evicted_to_meta is True
  assert event.cuda_allocated_released is True
  assert result.all_allocated_matches_plan is True
  assert result.all_evicted_to_meta is True
  assert result.no_cuda_allocated_leak is True
