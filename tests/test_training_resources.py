"""Read-only NVML snapshots: no driver, CUDA or model access in these tests."""
from __future__ import annotations

import ctypes
from types import SimpleNamespace
import sys

import pytest

from guipilot.recorder import training_resources as resources


class Unavailable(Exception):
    pass


def nvml_fixture(monkeypatch, *, count=2, utilization=None, missing_memory=(), missing_handle=()):
    calls = []
    utilization = {0: 0, 1: 97} if utilization is None else utilization
    def handle(index):
        if index in missing_handle:
            raise Unavailable("handle")
        return index
    def memory(index):
        calls.append(("memory", index))
        if index in missing_memory:
            raise Unavailable("memory")
        return SimpleNamespace(used=(index+1)*2**30, total=32*2**30)
    def utilization_rates(index):
        calls.append(("utilization", index))
        value = utilization.get(index)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(gpu=value)
    monkeypatch.setitem(sys.modules, "pynvml", SimpleNamespace(NVMLError=Unavailable,
        nvmlInit=lambda: calls.append("init"), nvmlShutdown=lambda: calls.append("shutdown"),
        nvmlDeviceGetCount=lambda: count, nvmlDeviceGetHandleByIndex=handle,
        nvmlDeviceGetMemoryInfo=memory, nvmlDeviceGetUtilizationRates=utilization_rates))
    def performance(pointer, _size):
        info = ctypes.cast(pointer, ctypes.POINTER(resources._PerformanceInfo)).contents
        info.PageSize, info.PhysicalTotal, info.PhysicalAvailable = 4096, 100, 40
        info.CommitTotal, info.CommitLimit = 140, 200
        return True
    monkeypatch.setattr(resources, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(resources.ctypes, "WinDLL", lambda *_a, **_kw: SimpleNamespace(GetPerformanceInfo=performance), raising=False)
    return calls


def test_each_gpu_utilization_is_distinct_from_memory_and_host_commit(monkeypatch):
    calls = nvml_fixture(monkeypatch)
    rows = resources.sample_system_resources()
    assert [row.name for row in rows] == ["GPU 0 利用率", "GPU 0 显存", "GPU 1 利用率", "GPU 1 显存", "物理内存", "系统提交"]
    assert rows[0].display == "0%" and rows[2].display == "97%"
    assert rows[0].fraction == 0 and rows[2].fraction == .97
    assert rows[1].used == 2**30 and rows[3].used == 2*2**30
    assert rows[-2].used == 60*4096 and rows[-1].used == 140*4096
    assert calls.count("init") == calls.count("shutdown") == 1
    assert ("utilization", 0) in calls and ("utilization", 1) in calls


def test_gpu_memory_and_utilization_fail_independently_without_false_zero(monkeypatch):
    nvml_fixture(monkeypatch, utilization={0: Unavailable("not supported"), 1: 73}, missing_memory=(1,))
    rows = resources.sample_system_resources()
    assert rows[0].display == "—" and rows[0].used is None
    assert rows[1].used == 2**30
    assert rows[2].display == "73%" and rows[3].display == "—"


@pytest.mark.parametrize("value", [None, -1, 101, True, float("nan"), float("inf")])
def test_invalid_or_missing_utilization_is_dash_not_a_measured_zero(monkeypatch, value):
    nvml_fixture(monkeypatch, count=1, utilization={0: value})
    rows = resources.sample_system_resources()
    assert rows[0].name == "GPU 利用率" and rows[0].display == "—"
    assert rows[1].name == "GPU 显存" and rows[1].used is not None


def test_one_missing_gpu_handle_does_not_hide_other_devices(monkeypatch):
    calls = nvml_fixture(monkeypatch, missing_handle=(0,))
    rows = resources.sample_system_resources()
    assert rows[0].display == rows[1].display == "—"
    assert rows[2].display == "97%" and rows[3].used is not None
    assert calls[-1] == "shutdown"


def test_unavailable_driver_still_has_explicit_unreadable_gpu_and_readable_ram(monkeypatch):
    nvml_fixture(monkeypatch)
    def unavailable():
        raise Unavailable("driver missing")
    monkeypatch.setattr(sys.modules["pynvml"], "nvmlInit", unavailable)
    rows = resources.sample_system_resources()
    assert [row.name for row in rows] == ["GPU 利用率", "GPU 显存", "物理内存", "系统提交"]
    assert rows[0].display == rows[1].display == "—"
    assert rows[-2].used == 60*4096


def test_resource_render_reuses_existing_poll_and_never_overlaps_sampler_workers(monkeypatch):
    from guipilot.recorder import training_page
    workers, timers = [], []
    class Thread:
        def __init__(self, *, target, **_kw):
            self.target = target
        def start(self):
            workers.append(self.target)  # Deliberately keep the sample in flight.
    class Canvas:
        height = 128
        def winfo_width(self): return 280
        def winfo_height(self): return self.height
        def cget(self, _name): return self.height
        def configure(self, **kw): self.height = kw.get("height", self.height)
        def delete(self, *_a): pass
        def create_text(self, *_a, **_kw): pass
        def create_rectangle(self, *_a, **_kw): pass
    monkeypatch.setattr(training_page.threading, "Thread", Thread)
    app = training_page.TrainingPageMixin()
    app.training_memory_canvas = Canvas()
    app._closing, app.current_page = False, "training"
    app._training_resource_usage = (resources.ResourceUsage("GPU 利用率", 81, 100, unit="percent"),)
    app.root = SimpleNamespace(after=lambda delay, callback: timers.append((delay, callback)) or "scheduled")
    app.render_training_memory_canvas()
    app.render_training_memory_canvas()
    assert len(workers) == len(timers) == 1 and timers[0][0] == 1500
    app._poll_system_resource_view()  # Still in flight: poll does not launch another sampler.
    assert len(workers) == 1 and len(timers) == 2 and timers[1][0] == 1500
