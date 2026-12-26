"""One OS-owned writer per training directory, independent of the PID marker."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path


class TrainingOutputBusy(RuntimeError):
    """The output directory may still have a live writer."""


@contextlib.contextmanager
def output_writer_guard(root: Path):
    """Hold the guard across stale-marker recovery, training and marker cleanup."""
    if os.name != "nt":
        import fcntl

        fd = os.open(root, os.O_RDONLY)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise TrainingOutputBusy(f"训练输出目录正在使用：{root}") from None
            yield
        finally:
            os.close(fd)
        return

    import ctypes
    from ctypes import wintypes

    # 同一目录的别名应互斥。只持有命名对象的句柄，不依赖线程的递归加锁语义。
    # 即使 GUI 强制终止训练，Windows 也会在最后一个句柄关闭时释放对象。
    stat = root.stat()
    name = f"Global\\GuiPilot.Training.{stat.st_dev:x}.{stat.st_ino:x}"
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateMutexW
    create.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL
    ctypes.set_last_error(0)
    handle = create(None, False, name)
    error = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(error)
    try:
        if error == 183:  # ERROR_ALREADY_EXISTS
            raise TrainingOutputBusy(f"训练输出目录正在使用：{root}")
        yield
    finally:
        close(handle)
