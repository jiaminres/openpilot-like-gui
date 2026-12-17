from io import StringIO
from types import SimpleNamespace
import ctypes

import pytest
from rich.cells import cell_len
from rich.console import Console

from tools import live_memory_dashboard as dashboard


def snapshot():
    return dict(gpu=dashboard.Memory(32*dashboard.GIB, 10*dashboard.GIB),
        ram=dashboard.Memory(128*dashboard.GIB, 60*dashboard.GIB),
        commit=dashboard.Memory(168*dashboard.GIB, 140*dashboard.GIB),
        utilization=95, temperature=60, gpu_name="NVIDIA GeForce RTX 5090", gpu_error=None, time="12:34:56")


@pytest.mark.parametrize("width", [72, 80, 100])
def test_readable_aligned_render_has_no_overflow(width):
    output = StringIO()
    console = Console(file=output, width=width, legacy_windows=False, color_system=None)
    console.print(dashboard.render(snapshot(), width=width, interval=1))
    text = output.getvalue()
    assert all(cell_len(line) <= width for line in text.splitlines())
    assert all(label in text for label in ("GPU 显存", "物理内存", "系统提交", "Ctrl+C"))
    assert "22.00" in text and "68.00" in text and "28.00" in text
    assert "使用情况" in text if width >= 88 else "使用情况" not in text


def test_ram_available_and_commit_pages_are_separate(monkeypatch):
    monkeypatch.setattr(dashboard.psutil, "virtual_memory", lambda: SimpleNamespace(total=100*dashboard.GIB, available=40*dashboard.GIB))
    reader = dashboard.Reader.__new__(dashboard.Reader)
    reader.handle = None
    reader.gpu_name, reader.gpu_error = "GPU 0", "unavailable"

    def query(pointer, size):
        info = ctypes.cast(pointer, ctypes.POINTER(dashboard.PerformanceInfo)).contents
        info.CommitLimit, info.CommitTotal, info.PageSize = 200, 190, 4096
        return True

    reader.commit_query = query
    result = reader.sample()
    assert result["ram"].available == 40*dashboard.GIB
    assert result["ram"].used == 60*dashboard.GIB
    assert result["commit"].available == 10*4096
    assert result["gpu"] is None


def test_nvml_close_is_idempotent():
    calls = []
    reader = dashboard.Reader.__new__(dashboard.Reader)
    reader.nvml_initialized = True
    reader.nvml = SimpleNamespace(nvmlShutdown=lambda: calls.append("shutdown"))
    reader.close()
    reader.close()
    assert calls == ["shutdown"]


@pytest.mark.parametrize("value", ["nan", "inf", "0", "-1", "61"])
def test_bad_interval_refuses_before_reader(monkeypatch, value):
    def forbidden(*args):
        raise AssertionError("must not open NVML")
    monkeypatch.setattr(dashboard, "Reader", forbidden)
    with pytest.raises(SystemExit):
        dashboard.main(["--interval", value])


def test_ctrl_c_closes_only_dashboard_and_restores_live(monkeypatch):
    calls = []
    reader = SimpleNamespace(sample=snapshot, close=lambda: calls.append("close_reader"))
    console = SimpleNamespace(is_terminal=True, size=SimpleNamespace(width=100),
                              print=lambda *args, **kwargs: calls.append("print_exit"))
    class Live:
        def __init__(self, **kwargs):
            assert kwargs["screen"] and not kwargs["auto_refresh"]
        def __enter__(self):
            return self
        def __exit__(self, *args):
            calls.append("close_live")
        def update(self, *args, **kwargs):
            raise KeyboardInterrupt
    monkeypatch.setattr(dashboard, "Console", lambda **kwargs: console)
    monkeypatch.setattr(dashboard, "Reader", lambda _: reader)
    monkeypatch.setattr(dashboard, "Live", Live)
    assert dashboard._run(SimpleNamespace(gpu=0, interval=1, once=False), False) == 0
    assert calls == ["close_live", "close_reader", "print_exit"]
