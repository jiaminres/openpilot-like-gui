"""Read-only integrity probes; mock all Win32 calls except the own-process smoke test."""

import ctypes as ct
from ctypes import wintypes as wt
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guipilot.recorder import windows_integrity as integrity


@pytest.fixture
def win(monkeypatch):
    process = (1 << 34) + 61 if ct.sizeof(wt.HANDLE) == 8 else 61
    token = process + 2
    closed = []

    def open_token(handle, access, output):
        assert handle == process and access == 8
        ct.cast(output, ct.POINTER(wt.HANDLE))[0] = token
        return True

    def get_info(handle, kind, data, capacity, returned):
        assert handle.value == token and kind == 25
        assert capacity == ct.sizeof(data)
        size = ct.sizeof(integrity._MandatoryLabel)
        integrity._MandatoryLabel.from_buffer(data).sid = ct.addressof(data) + size
        data[size:size+12] = b"\x01\x01" + (16).to_bytes(6, "big") + (0x3000).to_bytes(4, "little")
        ct.cast(returned, ct.POINTER(wt.DWORD))[0] = size + 12
        return True

    kernel = SimpleNamespace(
        OpenProcess=Mock(return_value=process),
        CloseHandle=Mock(side_effect=lambda h: closed.append(h if isinstance(h, int) else h.value)),
    )
    security = SimpleNamespace(OpenProcessToken=Mock(side_effect=open_token), GetTokenInformation=Mock(side_effect=get_info))
    libraries = {"kernel32": kernel, "advapi32": security}
    monkeypatch.setattr(integrity, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ct, "WinDLL", lambda name, **kwargs: libraries[name], raising=False)
    return SimpleNamespace(kernel=kernel, security=security, closed=closed, token=token, process=process)


def test_uses_query_only_access_and_pointer_sized_handles(win):
    assert integrity.process_integrity(123) == 0x3000
    win.kernel.OpenProcess.assert_called_once_with(0x1000, False, 123)
    assert win.kernel.OpenProcess.restype is wt.HANDLE
    assert win.security.OpenProcessToken.call_count == win.security.GetTokenInformation.call_count == 1
    assert win.closed == [win.token, win.process]


@pytest.mark.parametrize("stage", ("process", "token", "query", "exception"))
def test_denied_or_exited_returns_unknown_and_releases_opened_handles(win, stage):
    if stage == "process":
        win.kernel.OpenProcess.return_value = None
    if stage == "token":
        win.security.OpenProcessToken.side_effect = lambda *_: False
    if stage == "query":
        win.security.GetTokenInformation.side_effect = lambda *_: False
    if stage == "exception":
        win.security.GetTokenInformation.side_effect = OSError("access denied")
    assert integrity.process_integrity(123) is None
    assert win.closed == {"process": [], "token": [win.process]}.get(stage, [win.token, win.process])


def test_unsupported_platform_and_invalid_pid_do_not_open_any_process(win):
    for invalid in (None, True, 0, -1, 2**32, "123"):
        assert integrity.process_integrity(invalid) is None
    integrity.sys.platform = "linux"
    assert integrity.process_integrity(123) is None
    win.kernel.OpenProcess.assert_not_called()


def test_malformed_sid_is_not_treated_as_normal_integrity():
    offset = ct.sizeof(integrity._MandatoryLabel)
    buf = ct.create_string_buffer(offset + 16)
    label = integrity._MandatoryLabel.from_buffer(buf)
    for address in (None, 1, ct.addressof(buf), ct.addressof(buf) + ct.sizeof(buf) + 1):
        label.sid = address
        assert integrity._integrity_rid(buf, ct.sizeof(buf)) is None
    label.sid = ct.addressof(buf) + offset
    buf[offset:] = b"\x01\x02" + (16).to_bytes(6, "big") + bytes(4) + (0x2100).to_bytes(4, "little")
    assert integrity._integrity_rid(buf, ct.sizeof(buf)) == 0x2100
    assert integrity._integrity_rid(buf, ct.sizeof(buf) - 1) is None
    assert integrity._integrity_rid(buf, ct.sizeof(buf) + 1) is None
    buf[offset + 1] = 1
    assert integrity._integrity_rid(buf, ct.sizeof(buf)) == 0
    buf[offset + 7] = 5
    assert integrity._integrity_rid(buf, ct.sizeof(buf)) is None


@pytest.mark.skipif(sys.platform != "win32", reason="requires Windows")
def test_can_measure_current_process():
    assert integrity.process_integrity(os.getpid()) is not None
