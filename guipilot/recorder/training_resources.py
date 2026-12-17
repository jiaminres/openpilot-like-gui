"""Read-only whole-machine resource samples, independent of training metrics."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os


@dataclass(frozen=True, slots=True)
class ResourceUsage:
    name: str
    used: int | None = None
    total: int | None = None
    unit: str = "bytes"

    @property
    def fraction(self) -> float:
        return min(1.0, max(0.0, self.used / self.total)) if self.used is not None and self.total else 0.0

    @property
    def display(self) -> str:
        if self.used is None or not self.total:
            return "—"
        if self.unit == "percent":
            return f"{self.used:g}%"
        gib = 1024**3
        return (f"{self.used/gib:.2f} / {self.total/gib:.2f} GiB"
                f"  ·  余 {max(0, self.total-self.used)/gib:.2f} GiB")


class _PerformanceInfo(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
            "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize",
        )
    ] + [(name, wintypes.DWORD) for name in ("HandleCount", "ProcessCount", "ThreadCount")]


def sample_system_resources() -> tuple[ResourceUsage, ...]:
    # NVML is the driver's read-only interface. It creates no CUDA context.
    gpus: list[ResourceUsage] = []
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            count = pynvml.nvmlDeviceGetCount()
            for index in range(count):
                prefix = "GPU" if count == 1 else f"GPU {index}"
                utilization, memory = ResourceUsage(f"{prefix} 利用率", unit="percent"), ResourceUsage(f"{prefix} 显存")
                try:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                except pynvml.NVMLError:
                    handle = None
                if handle is not None:
                    # One failed query must not turn the other measurement
                    # into zero or hide an otherwise readable GPU.
                    try:
                        value = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
                        if type(value) is int and 0 <= value <= 100:
                            utilization = ResourceUsage(utilization.name, value, 100, unit="percent")
                    except pynvml.NVMLError:
                        pass
                    try:
                        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                        memory = ResourceUsage(memory.name, int(mem.used), int(mem.total))
                    except pynvml.NVMLError:
                        pass
                gpus.extend((utilization, memory))
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        # Missing driver, optional package, or failed initialization: show unavailable.
        pass

    ram, commit = ResourceUsage("物理内存"), ResourceUsage("系统提交")
    if os.name == "nt":
        try:
            query = ctypes.WinDLL("psapi", use_last_error=True).GetPerformanceInfo
            query.argtypes = [ctypes.POINTER(_PerformanceInfo), wintypes.DWORD]
            query.restype = wintypes.BOOL
            info = _PerformanceInfo()
            info.cb = ctypes.sizeof(info)
            if query(ctypes.byref(info), info.cb):
                page = info.PageSize
                ram = ResourceUsage(ram.name, (info.PhysicalTotal - info.PhysicalAvailable) * page,
                                    info.PhysicalTotal * page)
                commit = ResourceUsage(commit.name, info.CommitTotal * page, info.CommitLimit * page)
        except (OSError, AttributeError):
            pass
    else:
        try:
            import psutil

            vm = psutil.virtual_memory()
            ram = ResourceUsage(ram.name, vm.total - vm.available, vm.total)
        except (ImportError, OSError):
            pass
    return (*(gpus or [ResourceUsage("GPU 利用率", unit="percent"), ResourceUsage("GPU 显存")]), ram, commit)
