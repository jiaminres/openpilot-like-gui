from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.models.qwen_weight_mapping import QwenWeightNameMapping
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.safetensors_manifest import (
  SafetensorsModelManifest,
  build_safetensors_manifest,
  load_cpu_master_store_from_safetensors,
)


@dataclass(frozen=True, slots=True)
class NonBackboneLoadStats:
  # tensor_count 是实际加载到 CpuMasterParameterStore 的 tensor 数量。
  tensor_count: int

  # source_params 是 safetensors 源 tensor 的参数元素数。
  source_params: int

  # materialized_params 是按目标模型形状实际 materialize 的参数元素数。
  materialized_params: int

  # padded_tensor_count 统计因扩展词表等原因需要首维 padding 的 tensor 数量。
  padded_tensor_count: int

  # skipped_tensor_count 是 manifest 中无法映射到当前模型参数的非主干 tensor 数量。
  skipped_tensor_count: int

  # expected_materialized_bytes 是按 dtype 估算的设备侧常驻字节数。
  expected_materialized_bytes: int

  # load_seconds 是从 safetensors 读取到 CPU store 的耗时。
  load_seconds: float

  # materialize_seconds 是从 CPU store 加载到模型设备的耗时。
  materialize_seconds: float

  @property
  def expected_materialized_gb(self) -> float:
    # 以十进制 GB 展示预期 materialize 体积。
    return self.expected_materialized_bytes / 1_000_000_000


@dataclass(slots=True)
class NonBackboneResidentStore:
  # store 保存非主干参数的 CPU master copy。
  store: CpuMasterParameterStore

  # stats 保存本次加载/常驻统计。
  stats: NonBackboneLoadStats

  @property
  def names(self) -> tuple[str, ...]:
    # names 透传 store 中的参数名。
    return self.store.names


def load_qwen_non_backbone_resident(
  model: nn.Module,
  *,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  device: torch.device | str = "cuda",
  dtype: torch.dtype = torch.bfloat16,
  include_visual: bool = True,
  model_name_prefix: str = "qwen.",
  name_mapping: QwenWeightNameMapping | None = None,
  max_materialized_bytes: int | None = None,
  cuda_safety_margin_bytes: int = 1 * 1024**3,
) -> NonBackboneResidentStore:
  # 从本地 Qwen safetensors index 构建 manifest。
  manifest = build_safetensors_manifest(model_path)

  # 复用 manifest 版本的加载逻辑。
  return load_non_backbone_resident_from_manifest(
    model,
    manifest=manifest,
    device=device,
    dtype=dtype,
    include_visual=include_visual,
    model_name_prefix=model_name_prefix,
    name_mapping=name_mapping,
    max_materialized_bytes=max_materialized_bytes,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
  )


def load_non_backbone_resident_from_manifest(
  model: nn.Module,
  *,
  manifest: SafetensorsModelManifest,
  device: torch.device | str = "cuda",
  dtype: torch.dtype = torch.bfloat16,
  include_visual: bool = True,
  model_name_prefix: str = "qwen.",
  name_mapping: QwenWeightNameMapping | None = None,
  max_materialized_bytes: int | None = None,
  cuda_safety_margin_bytes: int = 1 * 1024**3,
) -> NonBackboneResidentStore:
  # 当前模型参数名用于筛掉 manifest 中不属于本模型的 tensor。
  model_parameter_names = set(dict(model.named_parameters()))

  # mapping 将 safetensors 原始权重名映射到 GuiVLAModel 参数名。
  mapping = name_mapping if name_mapping is not None else QwenWeightNameMapping(model_prefix=model_name_prefix)

  # selected 保存需要加载的 safetensors 原始 tensor 名。
  selected: list[str] = []
  skipped_tensor_count = 0

  # 只选择非 decoder layer 参数；主干 layer 参数由 resident manager 按需加载。
  for entry in manifest.entries.values():
    if entry.layer_index is not None:
      continue

    # include_visual=False 时跳过 Qwen 原生视觉塔参数。
    if not include_visual and ".visual" in entry.name:
      continue

    # manifest 名必须能映射到当前模型参数。
    if mapping.model_parameter_name(entry.name) not in model_parameter_names:
      skipped_tensor_count += 1
      continue
    selected.append(entry.name)

  # 解析目标设备。
  resolved_device = _resolve_device(device)

  # 从 safetensors 读取 selected 参数到 CPU master store。
  load_started = perf_counter()
  store = load_cpu_master_store_from_safetensors(
    manifest,
    names=selected,
    dtype=dtype,
    model_name_prefix=model_name_prefix,
    name_mapping=mapping,
  )
  load_seconds = perf_counter() - load_started

  # 预估 materialize 到目标模型设备时的字节数和 padding 情况。
  expected_bytes, materialized_params, padded_count = _materialization_plan(model, store, dtype)

  # 在真正加载到设备前先做预算检查。
  _assert_materialization_budget(
    expected_bytes,
    device=resolved_device,
    max_materialized_bytes=max_materialized_bytes,
    cuda_safety_margin_bytes=cuda_safety_margin_bytes,
  )

  # 把 CPU store 中的非主干参数加载到模型对象。
  materialize_started = perf_counter()
  store.load_to_model(
    model,
    store.names,
    device=resolved_device,
    dtype=dtype,
    allow_first_dim_padding=True,
  )

  # CUDA 路径同步后再统计 materialize_seconds。
  if resolved_device.type == "cuda":
    torch.cuda.synchronize(resolved_device)
  materialize_seconds = perf_counter() - materialize_started

  # 汇总加载统计并返回 resident store。
  stats = NonBackboneLoadStats(
    tensor_count=len(store.names),
    source_params=store.summary().total_params,
    materialized_params=materialized_params,
    padded_tensor_count=padded_count,
    skipped_tensor_count=skipped_tensor_count,
    expected_materialized_bytes=expected_bytes,
    load_seconds=load_seconds,
    materialize_seconds=materialize_seconds,
  )
  return NonBackboneResidentStore(store=store, stats=stats)


def _materialization_plan(model: nn.Module, store: CpuMasterParameterStore, dtype: torch.dtype) -> tuple[int, int, int]:
  # params 用于查询目标模型参数形状。
  params = dict(model.named_parameters())

  # element_size 按目标 dtype 计算单元素字节数。
  element_size = torch.empty((), dtype=dtype).element_size()
  total_params = 0
  padded_count = 0

  # 遍历 store 中每个参数，确认能装入模型目标形状。
  for name in store.names:
    if name not in params:
      raise KeyError(f"Model has no parameter named {name}")

    # target_shape 是当前模型参数形状，source_shape 是 checkpoint tensor 形状。
    target_shape = tuple(params[name].shape)
    source_shape = tuple(store.tensor(name).shape)
    target_numel = params[name].numel()
    total_params += target_numel

    # 形状不同只允许首维 padding，例如扩展 GUI token 后 embedding/lm_head 变长。
    if source_shape != target_shape:
      if not _can_pad_first_dim(source_shape, target_shape):
        raise ValueError(f"Cannot load {name}: source={source_shape} target={target_shape}")
      padded_count += 1

  # 返回预期设备字节数、目标参数元素数和 padding tensor 数量。
  return total_params * element_size, total_params, padded_count


def _assert_materialization_budget(
  expected_bytes: int,
  *,
  device: torch.device,
  max_materialized_bytes: int | None,
  cuda_safety_margin_bytes: int,
) -> None:
  # max_materialized_bytes 是显式上限，主要用于测试或保守运行。
  if max_materialized_bytes is not None and expected_bytes > max_materialized_bytes:
    raise RuntimeError(
      "Non-backbone parameters exceed configured materialized limit: "
      f"expected={expected_bytes} limit={max_materialized_bytes}"
    )

  # 非 CUDA 设备不做显存检查。
  if device.type != "cuda":
    return

  # CUDA 路径检查当前 free memory 是否能容纳 expected + safety margin。
  free_bytes, _ = torch.cuda.mem_get_info(device)
  required_bytes = expected_bytes + max(cuda_safety_margin_bytes, 0)
  if required_bytes > free_bytes:
    raise RuntimeError(
      "Non-backbone parameters do not fit current CUDA free memory: "
      f"expected={expected_bytes} safety_margin={cuda_safety_margin_bytes} free={free_bytes}"
    )


def _can_pad_first_dim(source_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> bool:
  # 只允许 rank 相同、首维 source<=target、其它维度完全一致的 padding。
  return (
    len(source_shape) == len(target_shape)
    and len(source_shape) > 0
    and source_shape[0] <= target_shape[0]
    and source_shape[1:] == target_shape[1:]
  )


def _resolve_device(device: torch.device | str) -> torch.device:
  # 统一解析 torch.device。
  resolved = torch.device(device)

  # 明确请求 CUDA 但当前 torch 无 CUDA 时直接失败。
  if resolved.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA device was requested, but this Python environment has CPU-only torch")
  return resolved
