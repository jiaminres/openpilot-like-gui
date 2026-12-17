"""Tiny, opt-in gradient samples around deferred prefix replay.

These are diagnostic samples, not full-role norms. A nonzero delta proves a
sampled parameter element changed during replay; zero is inconclusive. No
whole gradient is cloned, flattened, transferred or reduced on the GPU.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import nn

_PARAMETERS_PER_ROLE = 4
_ELEMENTS_PER_PARAMETER = 8


@dataclass(frozen=True)
class _Target:
    role: str
    name: str
    parameter: nn.Parameter
    indices: tuple[int, ...]


@dataclass(frozen=True)
class _Sample:
    values: torch.Tensor | None
    grad_present: bool
    dtype: str | None
    device: str | None
    status: str


def _module_at(value: Any, *path: str) -> nn.Module | None:
    for name in path:
        value = getattr(value, name, None)
    return value if isinstance(value, nn.Module) else None


def _flat_indices(numel: int) -> tuple[int, ...]:
    count = min(_ELEMENTS_PER_PARAMETER, numel)
    if count <= 0:
        return ()
    if count == 1:
        return (0,)
    return tuple(index * (numel - 1) // (count - 1) for index in range(count))


def _sample_gradient(target: _Target, gradient_present: Callable[[nn.Parameter], bool] | None) -> _Sample:
    gradient = target.parameter.grad
    if gradient is None or (gradient_present is not None and not gradient_present(target.parameter)):
        return _Sample(torch.zeros(len(target.indices), dtype=torch.float64), False, None, None, "missing")
    dtype, device = str(gradient.dtype), str(gradient.device)
    if gradient.layout != torch.strided or gradient.device.type == "meta":
        return _Sample(None, True, dtype, device, "unsupported_layout_or_meta")
    # Index scalar views before stacking: reshape(-1) could copy a complete
    # non-contiguous gradient, violating the bounded diagnostic budget.
    scalars = []
    for flat in target.indices:
        remainder = flat
        coordinates = []
        for width in reversed(gradient.shape):
            coordinates.append(remainder % int(width))
            remainder //= int(width)
        scalars.append(gradient[tuple(reversed(coordinates))])
    values = torch.stack(scalars).detach().to(device="cpu", dtype=torch.float64, copy=True)
    return _Sample(values, True, dtype, device, "sampled")


class GradientProbe:
    """At most 128 float64 values per snapshot (1 KiB), held on CPU."""

    def __init__(self, model: Any, *, gradient_present: Callable[[nn.Parameter], bool] | None = None) -> None:
        self.gradient_present = gradient_present
        modules = {
            "history_encoder": _module_at(model, "memory_encoder"),
            "history_bridge": _module_at(model, "memory_bridge"),
            "native_vision": _module_at(model, "qwen", "model", "visual"),
            "text_lora": _module_at(model, "qwen", "model", "language_model"),
        }
        self.module_found = {role: module is not None for role, module in modules.items()}
        targets = []
        for role, module in modules.items():
            if module is None:
                continue
            first: list[tuple[str, nn.Parameter]] = []
            tail: deque[tuple[str, nn.Parameter]] = deque(maxlen=_PARAMETERS_PER_ROLE // 2)
            for name, parameter in module.named_parameters():
                if not parameter.requires_grad or parameter.numel() == 0:
                    continue
                if role == "text_lora" and "lora_" not in name.lower():
                    continue
                if len(first) < _PARAMETERS_PER_ROLE // 2:
                    first.append((name, parameter))
                else:
                    tail.append((name, parameter))
            for name, parameter in (*first, *tail):
                targets.append(_Target(role, name, parameter, _flat_indices(parameter.numel())))
        self.targets = tuple(targets)

    def capture(self) -> tuple[_Sample, ...]:
        with torch.no_grad():
            return tuple(_sample_gradient(target, self.gradient_present) for target in self.targets)

    def compare(self, before: tuple[_Sample, ...], after: tuple[_Sample, ...]) -> dict[str, Any]:
        if len(before) != len(self.targets) or len(after) != len(self.targets):
            raise ValueError("gradient probe snapshot does not match its parameter targets")
        roles: dict[str, Any] = {}
        for role, found in self.module_found.items():
            rows = []
            before_values, after_values, deltas = [], [], []
            for target, previous, current in zip(self.targets, before, after, strict=True):
                if target.role != role:
                    continue
                valid = previous.values is not None and current.values is not None
                delta = current.values - previous.values if valid else None
                rows.append({
                    "parameter": target.name, "shape": list(target.parameter.shape),
                    "flat_indices": list(target.indices),
                    "before": _summary(previous), "after": _summary(current),
                    "delta_norm": None if delta is None else float(delta.norm()),
                    "sampled_delta_nonzero": None if delta is None else bool(torch.count_nonzero(delta)),
                })
                if valid:
                    before_values.append(previous.values)
                    after_values.append(current.values)
                    deltas.append(delta)
            roles[role] = {
                "module_found": found, "parameter_count_sampled": len(rows),
                "before": _role_summary(rows, before_values, "before"),
                "after": _role_summary(rows, after_values, "after"),
                "delta_norm": float(torch.cat(deltas).norm()) if deltas else None,
                "sampled_delta_nonzero": bool(torch.count_nonzero(torch.cat(deltas))) if deltas else None,
                "parameters": rows,
            }
        return {
            "scope": "sampled_parameter_elements_only",
            "zero_sample_is_inconclusive": True,
            "comparison": "before_vs_after_prefix_vjp_before_optimizer",
            "snapshot_value_bytes_upper_bound": sum(len(target.indices) for target in self.targets) * 8,
            "roles": roles,
        }


def _summary(sample: _Sample) -> dict[str, Any]:
    return {
        "grad_present": sample.grad_present, "dtype": sample.dtype, "device": sample.device,
        "status": sample.status,
        "sampled_norm": None if sample.values is None else float(sample.values.norm()),
        "sampled_nonzero": None if sample.values is None else bool(torch.count_nonzero(sample.values)),
    }


def _role_summary(rows: list[dict[str, Any]], values: list[torch.Tensor], phase: str) -> dict[str, Any]:
    joined = torch.cat(values) if values else None
    return {
        "grad_presence_count": sum(bool(row[phase]["grad_present"]) for row in rows),
        "sampled_norm": None if joined is None else float(joined.norm()),
        "sampled_nonzero": None if joined is None else bool(torch.count_nonzero(joined)),
    }


def make_gradient_probe(
    model: Any, *, enabled: bool, gradient_present: Callable[[nn.Parameter], bool] | None = None,
) -> GradientProbe | None:
    """Disabled means no model inspection, gradient access or allocation."""
    return GradientProbe(model, gradient_present=gradient_present) if enabled else None


def cuda_host_allocator_stats(*, enabled: bool, device: torch.device) -> dict[str, Any] | None:
    """Read process-wide pinned allocator telemetry, without initializing CUDA.

    Rounded allocated blocks include allocator caches; these are not the CLI
    frozen-weight budget, total RAM usage, or an exact system-wide pin count.
    """
    if not enabled or device.type != "cuda":
        return None
    getter = getattr(getattr(torch.cuda, "memory", None), "host_memory_stats", None)
    if not callable(getter):
        return {"status": "unsupported"}
    try:
        raw = getter()
        keys = (
            "allocated_bytes.current", "allocated_bytes.peak",
            "active_bytes.current", "active_bytes.peak",
            "allocations.current", "allocations.peak",
            "active_requests.current", "active_requests.peak",
            "num_host_alloc", "num_host_free",
            *(f"host_{kind}_time.{stat}" for kind in ("alloc", "free")
              for stat in ("total", "max", "min", "count", "avg")),
        )
        values = {key: raw[key] for key in keys if key in raw
                  and isinstance(raw[key], (int, float)) and not isinstance(raw[key], bool)
                  and math.isfinite(raw[key])}
        return {"status": "ok" if values else "empty", "stats": values,
                "timing_unit": "microseconds",
                "scope": "process_pytorch_pinned_allocator_including_cached_rounded_blocks"}
    except Exception as error:
        # Auxiliary instrumentation must not replace the actual training error.
        return {"status": "error", "error_type": type(error).__name__}


def cuda_device_allocator_stats(*, enabled: bool, device: torch.device) -> dict[str, Any] | None:
    """Distinguish live storage, cached blocks and split-block fragmentation.

    No synchronization, allocation, cache flushing, or lazy CUDA initialization.
    Reserved-minus-allocated is NOT by itself evidence of a tensor leak.
    """
    if not enabled or device.type != "cuda":
        return None
    if not torch.cuda.is_initialized():
        return {"status": "not_initialized"}
    keys = (
        "allocated_bytes.all.current", "allocated_bytes.all.peak",
        "active_bytes.all.current", "active_bytes.all.peak",
        "reserved_bytes.all.current", "reserved_bytes.all.peak",
        "inactive_split_bytes.all.current", "inactive_split_bytes.all.peak",
        "requested_bytes.all.current", "segment.all.current",
        "allocation.all.current", "num_alloc_retries", "num_ooms",
        "max_split_size",
    )
    try:
        raw = torch.cuda.memory_stats(device)
        values = {key: int(raw[key]) for key in keys if key in raw
                  and isinstance(raw[key], int) and not isinstance(raw[key], bool)}
        return {"status": "ok" if values else "empty", "stats": values,
                "scope": "process_pytorch_device_allocator"}
    except Exception as error:
        return {"status": "error", "error_type": type(error).__name__}
