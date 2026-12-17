"""Read-only CMD dashboard: fixed-position refresh, no CUDA/model context.

Run with the project's .venv Python. Ctrl+C closes only this dashboard.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime
import math
import os
import sys
import time

import psutil
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

GIB = 1024**3


@contextmanager
def modern_console():
    """Enable VT only for this CMD session; restore its original mode on exit."""
    restore = None
    if os.name == "nt" and sys.stdout.isatty():
        try:
            api = ctypes.WinDLL("kernel32", use_last_error=True)
            api.GetStdHandle.argtypes = [wintypes.DWORD]
            api.GetStdHandle.restype = wintypes.HANDLE
            api.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            api.GetConsoleMode.restype = wintypes.BOOL
            api.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            api.SetConsoleMode.restype = wintypes.BOOL
            handle = api.GetStdHandle(wintypes.DWORD(-11))
            mode = wintypes.DWORD()
            if api.GetConsoleMode(handle, ctypes.byref(mode)) and api.SetConsoleMode(handle, mode.value | 5):
                restore = api, handle, mode.value
        except (OSError, AttributeError):
            pass
    try:
        yield restore is not None
    finally:
        if restore is not None:
            api, handle, original = restore
            api.SetConsoleMode(handle, original)


@dataclass(frozen=True)
class Memory:
    total: int
    used: int

    @property
    def available(self) -> int:
        return max(0, self.total-self.used)

    @property
    def percent(self) -> float:
        return 0.0 if not self.total else 100*self.used/self.total


class PerformanceInfo(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
            "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize",
        )
    ] + [(name, wintypes.DWORD) for name in ("HandleCount", "ProcessCount", "ThreadCount")]


class Reader:
    def __init__(self, gpu_index: int):
        self.nvml = self.handle = self.commit_query = None
        self.nvml_initialized = False
        self.gpu_name = f"GPU {gpu_index}"
        self.gpu_error = None
        try:
            import pynvml
            self.nvml = pynvml
            pynvml.nvmlInit()
            self.nvml_initialized = True
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            name = pynvml.nvmlDeviceGetName(self.handle)
            self.gpu_name = name.decode() if isinstance(name, bytes) else str(name)
        except Exception as error:
            self.gpu_error = f"显存读取不可用：{error}"
        if os.name == "nt":
            try:
                self.psapi = ctypes.WinDLL("psapi", use_last_error=True)
                self.commit_query = self.psapi.GetPerformanceInfo
                self.commit_query.argtypes = [ctypes.POINTER(PerformanceInfo), wintypes.DWORD]
                self.commit_query.restype = wintypes.BOOL
            except (OSError, AttributeError):
                pass

    def sample(self):
        vm = psutil.virtual_memory()
        ram = Memory(int(vm.total), int(vm.total-vm.available))
        gpu, utilization, temperature = None, None, None
        if self.handle is not None:
            try:
                values = self.nvml.nvmlDeviceGetMemoryInfo(self.handle)
                gpu = Memory(int(values.total), int(values.used))
                self.gpu_error = None
            except Exception as error:
                self.gpu_error = f"显存读取不可用：{error}"
            try:
                utilization = self.nvml.nvmlDeviceGetUtilizationRates(self.handle).gpu
            except Exception:
                pass
            try:
                temperature = self.nvml.nvmlDeviceGetTemperature(self.handle, self.nvml.NVML_TEMPERATURE_GPU)
            except Exception:
                pass
        commit = None
        if self.commit_query is not None:
            info = PerformanceInfo()
            info.cb = ctypes.sizeof(info)
            if self.commit_query(ctypes.byref(info), info.cb):
                commit = Memory(int(info.CommitLimit*info.PageSize), int(info.CommitTotal*info.PageSize))
        return dict(ram=ram, gpu=gpu, commit=commit, utilization=utilization, temperature=temperature,
                    gpu_name=self.gpu_name, gpu_error=self.gpu_error, time=datetime.now().strftime("%H:%M:%S"))

    def close(self):
        if self.nvml_initialized:
            self.nvml_initialized = False
            try:
                self.nvml.nvmlShutdown()
            except Exception:
                pass


def color(memory: Memory) -> str:
    return "red" if memory.percent >= 95 else "yellow" if memory.percent >= 80 else "green"


def render(snapshot, *, width: int, interval: float):
    wide = width >= 88
    table = Table(box=box.SIMPLE_HEAD, expand=True, padding=(0, 1), show_edge=False)
    table.add_column("资源", no_wrap=True)
    for heading in ("已用 GiB", "总量 GiB", "可用 GiB", "占用率"):
        table.add_column(heading, justify="right", no_wrap=True)
    if wide:
        table.add_column("使用情况", no_wrap=True)
    for name, memory in (("GPU 显存", snapshot["gpu"]), ("物理内存", snapshot["ram"]),
                         ("系统提交", snapshot["commit"])):
        if memory is None:
            cells = [name, "—", "—", "—", "—"]
            if wide:
                cells.append("不可读取")
        else:
            style = color(memory)
            cells = [name, f"{memory.used/GIB:,.2f}", f"{memory.total/GIB:,.2f}",
                     Text(f"{memory.available/GIB:,.2f}", style=style),
                     Text(f"{memory.percent:5.1f}%", style=style)]
            if wide:
                fill = min(16, max(0, round(memory.percent*16/100)))
                bar = Text("━"*fill, style=style)
                bar.append("─"*(16-fill), style="bright_black")
                cells.append(bar)
        table.add_row(*cells)
    meta = Text(snapshot["gpu_name"], style="bold cyan")
    if snapshot["utilization"] is not None:
        meta.append(f"  ·  GPU {snapshot['utilization']:3d}%")
    if snapshot["temperature"] is not None:
        meta.append(f"  ·  {snapshot['temperature']}°C")
    footer = Text(f"{snapshot['time']}  ·  每 {interval:g} 秒刷新  ·  Ctrl+C 退出（不影响训练）", style="dim")
    explanation = Text("整机统计；系统提交 ≠ 已占用物理内存；GPU显存 ≠ PyTorch活跃张量。", style="dim")
    content = [meta, Text(""), table, explanation, Text(""), footer]
    if snapshot["gpu_error"]:
        content.append(Text(snapshot["gpu_error"], style="yellow"))
    return Panel(Group(*content), title="实时显存 / 内存", border_style="cyan",
                 width=min(width, 100), padding=(1, 1))


def _run(args, vt):
    console = Console(legacy_windows=False if vt else None)
    reader = Reader(args.gpu)
    try:
        if args.once or not console.is_terminal:
            console.print(render(reader.sample(), width=max(60, console.size.width), interval=args.interval))
            return 0
        # Alternate screen + cursor redraw, not cls and not repeated print.
        # One buffered refresh per sample; no auto-refresh/background thread.
        with Live(console=console, screen=True, auto_refresh=False, redirect_stdout=False,
                  redirect_stderr=False, vertical_overflow="crop") as live:
            while True:
                started = time.monotonic()
                live.update(render(reader.sample(), width=max(60, console.size.width), interval=args.interval),
                            refresh=True)
                time.sleep(max(.01, args.interval-(time.monotonic()-started)))
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()
    console.print("监视已退出，训练未受影响。", style="dim")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0, help="GPU index, default 0")
    parser.add_argument("--interval", type=float, default=1.0, help="Refresh seconds, minimum 0.2")
    parser.add_argument("--once", action="store_true", help="Print one snapshot and exit")
    args = parser.parse_args(argv)
    if args.gpu < 0 or not math.isfinite(args.interval) or not .2 <= args.interval <= 60:
        parser.error("GPU index must be nonnegative; interval must be 0.2..60 seconds")
    with modern_console() as vt:
        return _run(args, vt)


if __name__ == "__main__":
    raise SystemExit(main())
