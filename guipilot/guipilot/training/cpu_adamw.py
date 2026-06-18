from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Iterable

import torch

from guipilot.training.parameter_store import CpuMasterParameterStore


@dataclass(frozen=True, slots=True)
class CpuAdamWConfig:
  learning_rate: float = 1e-4
  beta1: float = 0.9
  beta2: float = 0.999
  eps: float = 1e-8
  weight_decay: float = 0.0
  update_chunk_numel: int = 16_777_216
  validate_gradients: bool = False

  def validate(self) -> None:
    if self.learning_rate <= 0:
      raise ValueError("learning_rate must be positive")
    if not 0 <= self.beta1 < 1:
      raise ValueError("beta1 must be in [0, 1)")
    if not 0 <= self.beta2 < 1:
      raise ValueError("beta2 must be in [0, 1)")
    if self.eps <= 0:
      raise ValueError("eps must be positive")
    if self.weight_decay < 0:
      raise ValueError("weight_decay cannot be negative")
    if self.update_chunk_numel <= 0:
      raise ValueError("update_chunk_numel must be positive")


@dataclass(frozen=True, slots=True)
class CpuAdamWUpdateSummary:
  updated_tensors: int
  updated_params: int
  step: int
  task_count: int = 0
  worker_count: int = 0
  update_chunk_numel: int = 0


@dataclass(slots=True)
class _CpuAdamWScratch:
  capacity_numel: int
  grad_fp32: torch.Tensor
  param_fp32: torch.Tensor
  denom: torch.Tensor


@dataclass(frozen=True, slots=True)
class _CpuAdamWStepScalars:
  step_size: float
  bias_correction2_sqrt: float
  weight_decay_scale: float | None


class CpuAdamWStateStore:
  """CPU AdamW optimizer state keyed by parameter name."""

  def __init__(
    self,
    parameter_store: CpuMasterParameterStore,
    names: Iterable[str],
    config: CpuAdamWConfig = CpuAdamWConfig(),
  ) -> None:
    config.validate()
    self.parameter_store = parameter_store
    self.names = tuple(names)
    if not self.names:
      raise ValueError("CpuAdamWStateStore requires at least one parameter name")
    self._name_set = frozenset(self.names)
    self._parameter_tensors: dict[str, torch.Tensor] = {}
    self._parameter_shapes: dict[str, tuple[int, ...]] = {}
    self._parameter_numels: dict[str, int] = {}
    for name in self.names:
      tensor = parameter_store.tensor(name)
      self._parameter_tensors[name] = tensor
      self._parameter_shapes[name] = tuple(tensor.shape)
      self._parameter_numels[name] = int(tensor.numel())
    self.config = config
    self._step = 0
    self._exp_avg = {name: torch.zeros_like(self._parameter_tensors[name], dtype=torch.float32, device="cpu") for name in self.names}
    self._exp_avg_sq = {name: torch.zeros_like(self._parameter_tensors[name], dtype=torch.float32, device="cpu") for name in self.names}
    self._parallel_executor: ThreadPoolExecutor | None = None
    self._parallel_executor_workers = 0
    self._parallel_executor_lock = threading.Lock()
    self._thread_local = threading.local()

  @property
  def step(self) -> int:
    return self._step

  @property
  def state_tensor_count(self) -> int:
    return len(self._exp_avg) * 2

  @property
  def state_numel(self) -> int:
    return sum(tensor.numel() for tensor in self._exp_avg.values()) * 2

  def apply_gradients(self, gradients: dict[str, torch.Tensor], *, advance_step: bool = True) -> CpuAdamWUpdateSummary:
    self._validate_gradient_names(gradients)
    if not gradients:
      return CpuAdamWUpdateSummary(
        updated_tensors=0,
        updated_params=0,
        step=self._step,
        update_chunk_numel=self.config.update_chunk_numel,
      )
    if not advance_step and self._step <= 0:
      raise ValueError("advance_step=False requires an existing optimizer step")
    if self.config.validate_gradients:
      _validate_finite_gradients(gradients)

    if advance_step:
      self._step += 1
    scalars = self._step_scalars()
    updated_tensors = 0
    updated_params = 0
    task_count = 0
    for name, gradient in gradients.items():
      expected_shape = self._parameter_shapes[name]
      if tuple(gradient.shape) != expected_shape:
        raise ValueError(f"Gradient shape mismatch for {name}: grad={tuple(gradient.shape)} param={expected_shape}")
      self._apply_one(name, gradient, scalars)
      updated_tensors += 1
      updated_params += self._parameter_numels[name]
      task_count += _chunk_count(self._parameter_numels[name], self.config.update_chunk_numel)

    return CpuAdamWUpdateSummary(
      updated_tensors=updated_tensors,
      updated_params=updated_params,
      step=self._step,
      task_count=task_count,
      worker_count=1,
      update_chunk_numel=self.config.update_chunk_numel,
    )

  def apply_gradients_parallel(
    self,
    gradients: dict[str, torch.Tensor],
    *,
    advance_step: bool = True,
    max_workers: int | None = None,
    update_chunk_numel: int | None = None,
  ) -> CpuAdamWUpdateSummary:
    self._validate_gradient_names(gradients)
    if not gradients:
      return CpuAdamWUpdateSummary(
        updated_tensors=0,
        updated_params=0,
        step=self._step,
        update_chunk_numel=self.config.update_chunk_numel,
      )
    if not advance_step and self._step <= 0:
      raise ValueError("advance_step=False requires an existing optimizer step")
    if self.config.validate_gradients:
      _validate_finite_gradients(gradients)

    prepared: dict[str, torch.Tensor] = {}
    updated_params = 0
    for name, gradient in gradients.items():
      expected_shape = self._parameter_shapes[name]
      if tuple(gradient.shape) != expected_shape:
        raise ValueError(f"Gradient shape mismatch for {name}: grad={tuple(gradient.shape)} param={expected_shape}")
      grad = gradient.detach()
      if grad.device.type != "cpu":
        grad = grad.to(device="cpu", non_blocking=True)
      prepared[name] = grad
      updated_params += self._parameter_numels[name]

    if advance_step:
      self._step += 1
    scalars = self._step_scalars()

    chunk = update_chunk_numel if update_chunk_numel is not None else self.config.update_chunk_numel
    if chunk <= 0:
      raise ValueError("update_chunk_numel must be positive")
    tasks: list[tuple[str, int, int]] = []
    for name in prepared:
      parameter_numel = self._parameter_numels[name]
      for start in range(0, parameter_numel, chunk):
        tasks.append((name, start, min(start + chunk, parameter_numel)))

    worker_count = _choose_cpu_adam_workers(len(tasks), max_workers=max_workers)
    if worker_count <= 1:
      for name, start, end in tasks:
        self._apply_chunk(name, prepared[name], start, end, scalars)
    else:
      executor = self._executor_for_workers(worker_count)
      task_groups = _partition_tasks(tasks, worker_count)
      futures = [executor.submit(self._apply_task_group, group, prepared, scalars) for group in task_groups if group]
      for future in futures:
        future.result()

    return CpuAdamWUpdateSummary(
      updated_tensors=len(prepared),
      updated_params=updated_params,
      step=self._step,
      task_count=len(tasks),
      worker_count=worker_count,
      update_chunk_numel=chunk,
    )

  def close(self) -> None:
    with self._parallel_executor_lock:
      executor = self._parallel_executor
      self._parallel_executor = None
      self._parallel_executor_workers = 0
    if executor is not None:
      executor.shutdown(wait=True)
    self._thread_local = threading.local()

  def _executor_for_workers(self, worker_count: int) -> ThreadPoolExecutor:
    if worker_count <= 1:
      raise ValueError("worker_count must be greater than one")
    with self._parallel_executor_lock:
      if self._parallel_executor is not None and self._parallel_executor_workers >= worker_count:
        return self._parallel_executor
      old_executor = self._parallel_executor
      new_executor = ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="gui-cpu-adam")
      self._parallel_executor = new_executor
      self._parallel_executor_workers = worker_count
    if old_executor is not None:
      old_executor.shutdown(wait=True)
    return new_executor

  def _validate_gradient_names(self, gradients: dict[str, torch.Tensor]) -> None:
    unexpected = [name for name in gradients if name not in self._name_set]
    if unexpected:
      raise KeyError(f"Gradient names are not managed by this optimizer: {sorted(unexpected)}")

  def _step_scalars(self) -> _CpuAdamWStepScalars:
    cfg = self.config
    bias_correction1 = 1 - cfg.beta1**self._step
    bias_correction2 = 1 - cfg.beta2**self._step
    return _CpuAdamWStepScalars(
      step_size=cfg.learning_rate / bias_correction1,
      bias_correction2_sqrt=bias_correction2**0.5,
      weight_decay_scale=(1 - cfg.learning_rate * cfg.weight_decay) if cfg.weight_decay else None,
    )

  def state_dict(self) -> dict[str, object]:
    return {
      "step": self._step,
      "config": {
        "learning_rate": self.config.learning_rate,
        "beta1": self.config.beta1,
        "beta2": self.config.beta2,
        "eps": self.config.eps,
        "weight_decay": self.config.weight_decay,
        "update_chunk_numel": self.config.update_chunk_numel,
        "validate_gradients": self.config.validate_gradients,
      },
      "exp_avg": {name: tensor.clone() for name, tensor in self._exp_avg.items()},
      "exp_avg_sq": {name: tensor.clone() for name, tensor in self._exp_avg_sq.items()},
    }

  def load_state_dict(self, state: dict[str, object]) -> None:
    self._step = int(state["step"])
    exp_avg = state["exp_avg"]
    exp_avg_sq = state["exp_avg_sq"]
    if not isinstance(exp_avg, dict) or not isinstance(exp_avg_sq, dict):
      raise ValueError("Invalid CpuAdamW state tensors")
    missing = self._name_set - set(exp_avg)
    missing_sq = self._name_set - set(exp_avg_sq)
    if missing or missing_sq:
      raise ValueError(f"CpuAdamW state missing tensors: exp_avg={sorted(missing)} exp_avg_sq={sorted(missing_sq)}")
    for name in self.names:
      self._exp_avg[name].copy_(exp_avg[name].to(dtype=torch.float32, device="cpu"))
      self._exp_avg_sq[name].copy_(exp_avg_sq[name].to(dtype=torch.float32, device="cpu"))

  def _apply_one(self, name: str, gradient: torch.Tensor, scalars: _CpuAdamWStepScalars) -> None:
    grad = gradient.detach()
    if grad.device.type != "cpu":
      grad = grad.to(device="cpu", non_blocking=True)
    chunk = self.config.update_chunk_numel
    parameter_numel = self._parameter_numels[name]
    for start in range(0, parameter_numel, chunk):
      self._apply_chunk(name, grad, start, min(start + chunk, parameter_numel), scalars)

  def _apply_task_group(
    self,
    tasks: tuple[tuple[str, int, int], ...],
    gradients: dict[str, torch.Tensor],
    scalars: _CpuAdamWStepScalars,
  ) -> None:
    for name, start, end in tasks:
      self._apply_chunk(name, gradients[name], start, end, scalars)

  def _apply_chunk(
    self,
    name: str,
    gradient: torch.Tensor,
    start: int,
    end: int,
    scalars: _CpuAdamWStepScalars,
  ) -> None:
    cfg = self.config
    parameter_cpu = self._parameter_tensors[name]
    exp_avg = self._exp_avg[name]
    exp_avg_sq = self._exp_avg_sq[name]

    param_flat = parameter_cpu.view(-1)
    grad_flat = gradient.view(-1)
    exp_avg_flat = exp_avg.view(-1)
    exp_avg_sq_flat = exp_avg_sq.view(-1)
    chunk_numel = int(end - start)
    grad_fp32, param_fp32, denom = self._scratch_views(chunk_numel)
    grad_fp32.copy_(grad_flat[start:end])
    param_fp32.copy_(param_flat[start:end])
    if scalars.weight_decay_scale is not None:
      param_fp32.mul_(scalars.weight_decay_scale)

    exp_avg_chunk = exp_avg_flat[start:end]
    exp_avg_sq_chunk = exp_avg_sq_flat[start:end]
    exp_avg_chunk.mul_(cfg.beta1).add_(grad_fp32, alpha=1 - cfg.beta1)
    exp_avg_sq_chunk.mul_(cfg.beta2).addcmul_(grad_fp32, grad_fp32, value=1 - cfg.beta2)

    torch.sqrt(exp_avg_sq_chunk, out=denom)
    denom.div_(scalars.bias_correction2_sqrt).add_(cfg.eps)
    param_fp32.addcdiv_(exp_avg_chunk, denom, value=-scalars.step_size)
    param_flat[start:end].copy_(param_fp32)

  def _scratch_views(self, numel: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if numel <= 0:
      raise ValueError("scratch numel must be positive")
    scratch = getattr(self._thread_local, "adam_scratch", None)
    if scratch is None or int(scratch.capacity_numel) < numel:
      scratch = _CpuAdamWScratch(
        capacity_numel=int(numel),
        grad_fp32=torch.empty(int(numel), dtype=torch.float32, device="cpu"),
        param_fp32=torch.empty(int(numel), dtype=torch.float32, device="cpu"),
        denom=torch.empty(int(numel), dtype=torch.float32, device="cpu"),
      )
      self._thread_local.adam_scratch = scratch
    return (
      scratch.grad_fp32[:numel],
      scratch.param_fp32[:numel],
      scratch.denom[:numel],
    )


def _choose_cpu_adam_workers(task_count: int, *, max_workers: int | None = None) -> int:
  if task_count <= 1:
    return 1
  if max_workers is not None:
    if max_workers <= 0:
      raise ValueError("max_workers must be positive")
    return min(max_workers, task_count)
  worker_limit = _default_cpu_adam_worker_limit()
  return max(1, min(task_count, worker_limit))


def _default_cpu_adam_worker_limit() -> int:
  logical_count = os.cpu_count() or 1
  try:
    import psutil

    physical_count = psutil.cpu_count(logical=False)
  except Exception:
    physical_count = None
  if physical_count is not None and physical_count > 0:
    return max(1, int(physical_count))
  return max(1, min(int(logical_count), 16))


def _chunk_count(numel: int, chunk: int) -> int:
  if numel < 0:
    raise ValueError("numel cannot be negative")
  if chunk <= 0:
    raise ValueError("chunk must be positive")
  if numel == 0:
    return 0
  return (int(numel) + int(chunk) - 1) // int(chunk)


def _partition_tasks(
  tasks: list[tuple[str, int, int]],
  worker_count: int,
) -> tuple[tuple[tuple[str, int, int], ...], ...]:
  if worker_count <= 0:
    raise ValueError("worker_count must be positive")
  groups: list[list[tuple[str, int, int]]] = [[] for _index in range(min(worker_count, len(tasks)))]
  for index, task in enumerate(tasks):
    groups[index % len(groups)].append(task)
  return tuple(tuple(group) for group in groups)


def _validate_finite_gradients(gradients: dict[str, torch.Tensor]) -> None:
  for name, gradient in gradients.items():
    if not bool(torch.isfinite(gradient.detach()).all().item()):
      raise RuntimeError(f"Non-finite gradient for {name}")
