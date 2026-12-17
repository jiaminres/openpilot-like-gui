"""Recorder-only desktop source. Native resources live on the sampling thread."""
from __future__ import annotations

import ctypes
import sys

import numpy as np

from .screen import PillowScreenSource, ScreenCaptureRegion


def _desktop_region() -> ScreenCaptureRegion:
    # Match Pillow all_screens, including desktops with a negative origin.
    metric = ctypes.windll.user32.GetSystemMetrics
    return ScreenCaptureRegion(*(metric(i) for i in (76, 77, 78, 79)))


def create_recording_source(*, region: ScreenCaptureRegion | None):
    native = None
    if sys.platform == "win32":
        try:
            from guipilot import _desktop_dxgi as native
        except (ImportError, OSError):
            pass
    return RecordingSource(region, native, PillowScreenSource(region=region))


class RecordingSource:
    def __init__(self, region, native, fallback):
        self._region = region
        self._native = native
        self._fallback = fallback
        self._session = None
        self._pixels = None
        self.backend = "dxgi" if native else "pillow"
        self.fallback_reason = "" if native else "extension_unavailable"
        self.present_time_s: float | None = None
        self.unchanged = False
        self._used_dxgi = False

    def _read_dxgi(self):
        if self._session is None:
            rect = self._region or _desktop_region()
            self._shape = (rect.height, rect.width, 3)
            self._session = self._native.open(*rect.bbox)
        # Permit a short wait for a refresh arriving just after our sample tick.
        # Never accept an empty texture as a real startup image.
        result = self._native.read(self._session, 80 if self._pixels is None else 2)
        if result is None:
            if self._pixels is None:
                raise OSError("DXGI did not provide an initial image")
            self.unchanged = True
        else:
            data, stamp = result
            # The extension returns fresh immutable bytes, not a mapped GPU buffer.
            self._pixels = np.frombuffer(data, dtype=np.uint8).reshape(self._shape)
            self.unchanged = False
            self.present_time_s = stamp if stamp > 0 else None
        self._used_dxgi = True
        return self._pixels

    def frame(self) -> np.ndarray:
        if self._native is not None:
            try:
                return self._read_dxgi()
            except OSError as exc:
                # Never replay the last good frame on device loss, display
                # rotation or a failed GPU transfer. Keep the original region.
                self.close()
                self._native = None
                self.backend = "dxgi+pillow" if self._used_dxgi else "pillow"
                self.fallback_reason = str(exc)
        return self._fallback.frame()

    def close(self):
        self._session = self._pixels = self.present_time_s = None
        self.unchanged = False
