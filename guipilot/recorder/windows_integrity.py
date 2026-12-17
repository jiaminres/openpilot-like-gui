"""Read a Windows process's mandatory integrity RID without changing its token."""

from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
import sys


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TOKEN_QUERY = 0x0008
_TOKEN_INTEGRITY_LEVEL = 25
_MAX_SID_SIZE = 8 + 15 * 4  # SID header and at most 15 DWORD subauthorities.


class _MandatoryLabel(ct.Structure):
    _fields_ = (("sid", ct.c_void_p), ("attributes", wt.DWORD))


def _integrity_rid(buffer, length: int) -> int | None:
    """Read the final SID subauthority, never dereferencing an untrusted pointer."""
    if not ct.sizeof(_MandatoryLabel) <= length <= ct.sizeof(buffer):
        return None
    address = _MandatoryLabel.from_buffer(buffer).sid
    if not address:
        return None
    start = address - ct.addressof(buffer)
    if not ct.sizeof(_MandatoryLabel) <= start <= length - 8:
        return None
    sid = buffer.raw[start:length]
    # S-1-16-* is the mandatory label authority. The SID authority is big
    # endian, whereas each subauthority is a little-endian DWORD.
    if sid[0] != 1 or int.from_bytes(sid[2:8], "big") != 16:
        return None
    count = sid[1]
    end = 8 + 4 * count
    if not 1 <= count <= 15 or end > len(sid):
        return None
    return int.from_bytes(sid[end - 4:end], "little")


def process_integrity(pid: int) -> int | None:
    """Return the process integrity RID, or None when it cannot be verified."""
    if sys.platform != "win32" or type(pid) is not int or not 0 < pid <= 0xFFFFFFFF:
        return None
    try:
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        security = ct.WinDLL("advapi32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
        kernel.OpenProcess.restype = wt.HANDLE
        kernel.CloseHandle.argtypes = (wt.HANDLE,)
        kernel.CloseHandle.restype = wt.BOOL
        security.OpenProcessToken.argtypes = (wt.HANDLE, wt.DWORD, ct.POINTER(wt.HANDLE))
        security.OpenProcessToken.restype = wt.BOOL
        security.GetTokenInformation.argtypes = (
            wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD, ct.POINTER(wt.DWORD))
        security.GetTokenInformation.restype = wt.BOOL

        process = kernel.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not process:
            return None
        try:
            token = wt.HANDLE()
            if not security.OpenProcessToken(process, _TOKEN_QUERY, ct.byref(token)) or not token.value:
                return None
            try:
                buffer = ct.create_string_buffer(ct.sizeof(_MandatoryLabel) + _MAX_SID_SIZE)
                length = wt.DWORD()
                if not security.GetTokenInformation(
                    token, _TOKEN_INTEGRITY_LEVEL, buffer, ct.sizeof(buffer), ct.byref(length)
                ):
                    return None
                return _integrity_rid(buffer, length.value)
            finally:
                kernel.CloseHandle(token)
        finally:
            kernel.CloseHandle(process)
    except (AttributeError, OSError, ct.ArgumentError, ValueError, OverflowError):
        return None
