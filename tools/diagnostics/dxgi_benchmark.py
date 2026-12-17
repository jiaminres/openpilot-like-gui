"""Bounded DXGI-only smoke test. Samples its own test card, never user input or files."""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import time
import tkinter as tk

import numpy as np

from guipilot import _desktop_dxgi
from guipilot.capture import (
    ContinuousCaptureConfig, ContinuousFrameSampler, ContinuousFrameTimeline,
    GuiInputSnapshot, ScreenCaptureRegion, configure_windows_dpi_awareness,
)
from guipilot.capture.recording_source import RecordingSource


class NoFallback:
    def frame(self):
        raise RuntimeError("DXGI unavailable; desktop-wide fallback disabled in benchmark")


class CardSource(RecordingSource):
    def __init__(self, region, hwnd):
        super().__init__(region, _desktop_dxgi, NoFallback())
        self.hwnd = hwnd
        self.times = []
        self.ages = []
        self.changes = 0
        self.previous = None
        self.points = [wintypes.POINT(x, y)
                       for x in (region.left, region.left + region.width // 2, region.left + region.width - 1)
                       for y in (region.top, region.top + region.height // 2, region.top + region.height - 1)]
        self.hit = ctypes.windll.user32.WindowFromPoint
        self.hit.argtypes = [wintypes.POINT]
        self.hit.restype = wintypes.HWND
        self.ancestor = ctypes.windll.user32.GetAncestor
        self.ancestor.argtypes = [wintypes.HWND, wintypes.UINT]
        self.ancestor.restype = wintypes.HWND
        self.owner = self.ancestor(self.hwnd, 2)

    def guard(self):
        hits = [self.hit(p) for p in self.points]
        if not self.owner or not all(hits):
            raise RuntimeError("Test card is not on an accessible desktop; no capture attempted")
        if not all(self.ancestor(hwnd, 2) == self.owner for hwnd in hits):
            visible = sum(self.ancestor(hwnd, 2) == self.owner for hwnd in hits)
            raise RuntimeError(f"Test card not fully visible ({visible}/9); measurement stopped")

    def frame(self):
        self.guard()
        start = time.perf_counter()
        result = super().frame()
        end = time.perf_counter()
        self.guard()
        if not (np.allclose(result[5, 5], [205, 65, 41], atol=6)
                and np.allclose(result[-6, -6], [19, 101, 205], atol=6)):
            raise RuntimeError(f"Unexpected RGB markers at sample {len(self.times)}: "
                               f"{result[5, 5].tolist()}, {result[-6, -6].tolist()}; "
                               f"timestamp={self.present_time_s is not None}")
        y = result.shape[0] // 2
        # Only compare the moving stripe within the board; never save pixels.
        stripe = int(result[y, :, 1].argmax())
        if self.previous is not None:
            self.changes += int(stripe != self.previous)
            if not self.unchanged:
                self.times.append((end - start) * 1000)
                if self.present_time_s:
                    self.ages.append((end - self.present_time_s) * 1000)
        self.previous = stripe
        return result


def measure(root, card, fps, width, height, duration):
    region = ScreenCaptureRegion(card.winfo_rootx() + 8, card.winfo_rooty() + 8, width, height)
    source = CardSource(region, card.winfo_id())
    config = ContinuousCaptureConfig(frames_per_second=fps, max_buffer_bytes=64 * 1024**2)
    timeline = ContinuousFrameTimeline(config)
    sampler = ContinuousFrameSampler(source=source, timeline=timeline, config=config,
        state_sampler=lambda timestamp_s: GuiInputSnapshot(timestamp_s=timestamp_s, cursor_x=0, cursor_y=0))
    sampler.start()
    start = time.perf_counter()
    try:
        while time.perf_counter() - start < duration:
            x = 23 + (time.perf_counter() * 400) % (width - 46)
            card.coords("stripe", x, 36, x + 9, height - 20)
            root.update()
            if not sampler._thread.is_alive():
                # Surface driver/visibility errors immediately.
                timeline.wait_for_capture_watermark(float("inf"), timeout_s=0.01)
                raise RuntimeError("capture stopped")
            time.sleep(.003)
    finally:
        sampler.close()
        timeline.close()
    result = {"target": fps, "region": [width, height], **sampler.capture_metrics(),
              "pattern_changes": source.changes}
    if source.times:
        result["read_ms_p50_p95"] = np.percentile(source.times, [50, 95]).tolist()
    if source.ages:
        result["present_to_cpu_ms_p50_p95"] = np.percentile(source.ages, [50, 95]).tolist()
    print(json.dumps(result), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    width, height = (1280, 720) if args.wide else (460, 186)
    configure_windows_dpi_awareness()
    root = tk.Tk()
    root.title("GuiPilot · DXGI test")
    try:
        root.attributes("-topmost", True)
        root.geometry("+48+70")
        card = tk.Canvas(root, width=width + 16, height=height + 16, highlightthickness=0,
                         background="#141C3A")
        card.pack()
        card.create_rectangle(8, 8, 28, 28, fill="#cd4129", outline="")
        card.create_rectangle(width - 12, height - 12, width+8, height+8, fill="#1365cd", outline="")
        card.create_text(width // 2, 24, fill="#cedef5", text="GuiPilot   /   DXGI    60 + 120 Hz")
        card.create_rectangle(25, 36, 34, height-20, fill="#45edc0", outline="", tags="stripe")
        root.update()
        time.sleep(.25)
        for fps in (60, 120):
            measure(root, card, fps, width, height, duration=3)
    finally:
        root.destroy()


if __name__ == "__main__":
    main()
