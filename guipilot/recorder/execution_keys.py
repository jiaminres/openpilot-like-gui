"""Transient held-key display. Never receives screenshots, model text or pointer coordinates."""
from __future__ import annotations

import ctypes
import math
import sys
import time
import tkinter as tk
from ctypes import wintypes

from PIL import Image, ImageDraw, ImageTk

from .theme import FONT, SUBTLE


def passthrough(window):
    """Make the running, display-only HUD incapable of intercepting clicks or focus."""
    if sys.platform != "win32":
        return False
    user = ctypes.WinDLL("user32", use_last_error=True)
    user.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
    user.GetAncestor.restype = wintypes.HWND
    hwnd = user.GetAncestor(window.winfo_id(), 2)
    if not hwnd:
        return False
    get = user.GetWindowLongW
    get.argtypes, get.restype = (wintypes.HWND, ctypes.c_int), wintypes.LONG
    put = user.SetWindowLongW
    put.argtypes, put.restype = (wintypes.HWND, ctypes.c_int, wintypes.LONG), wintypes.LONG
    flags = 0x00080000 | 0x20 | 0x08000000 | 0x80  # layered, transparent, noactivate, toolwindow
    put(hwnd, -20, get(hwnd, -20) | flags)
    return (get(hwnd, -20) & flags) == flags


class HeldKeys:
    """A slot stays where it started until its own release, including during chords."""
    def __init__(self):
        self.entries = {}

    def apply(self, keys, buttons, wheel, now):
        wanted = tuple(keys) + tuple("mouse:" + key for key in buttons)
        for item, (slot, start, end) in tuple(self.entries.items()):
            if end is not None and end + .12 <= now:
                del self.entries[item]
            elif end is None and item not in wanted:
                self.entries[item] = (slot, start, now)
        if wheel:
            dx, dy = wheel
            wanted += tuple("wheel:" + key for value, key in (
                (dx, "右" if dx > 0 else "左"), (dy, "上" if dy > 0 else "下")) if value)
        occupied = {v[0] for v in self.entries.values()}
        for item in wanted:
            old = self.entries.get(item)
            if old and old[2] is None:
                continue
            slot = old[0] if old else next(i for i in range(32) if i not in occupied)
            occupied.add(slot)
            self.entries[item] = (slot, now, now+.13 if item.startswith("wheel:") else None)

    def visible(self, now):
        for item, (slot, start, end) in tuple(self.entries.items()):
            if end is not None and now >= end+.12:
                del self.entries[item]
                continue
            yield item, slot, now-start, 0 if end is None else max(0, (now-end)/.12)


class Keycaps(tk.Canvas):
    def __init__(self, parent, *, compact=False):
        super().__init__(parent, width=1, height=48 if compact else 68, bg=SUBTLE,
                         bd=0, highlightthickness=0)
        self.compact = compact
        self.keys = HeldKeys()
        self._pending = None
        self._positions = {}
        self._sprites = {}
        self.bind("<Configure>", lambda _: self._redraw())

    def reset(self):
        if self._pending is not None:
            self.after_cancel(self._pending)
            self._pending = None
        self.keys.entries.clear()
        self._positions.clear()
        self.delete("all")

    def destroy(self):
        self.reset()
        self._sprites.clear()
        super().destroy()

    def update_state(self, event):
        self.keys.apply(event["keys"], event["buttons"], event.get("wheel"), time.monotonic())
        if self._pending is None:
            self._redraw()

    def _sprite(self, key, size):
        sprite = self._sprites.get((key, size))
        if sprite:
            return sprite
        arrow = {"RIGHT": 0, "UP": 90, "LEFT": 180, "DOWN": 270}
        mouse = key.startswith(("mouse:", "wheel:"))
        tone = "#BD5A17" if mouse else "#06837F" if key in arrow else "#574CD8"
        image = Image.new("RGBA", (160, 172))
        p = ImageDraw.Draw(image)
        p.rounded_rectangle((1, 8, 158, 170), radius=36, fill=tone)
        p.rounded_rectangle((1, 1, 158, 158), radius=36, fill="#FFF8EF" if mouse else tone,
                            outline=tone, width=4)
        if key in arrow:
            icon = Image.new("RGBA", (160, 160))
            d = ImageDraw.Draw(icon)
            d.line((40, 79, 119, 79), fill="white", width=10)
            d.line((84, 44, 119, 79, 84, 114), fill="white", width=10, joint="curve")
            image.alpha_composite(icon.rotate(arrow[key]))
        elif mouse:
            p.rounded_rectangle((43, 29, 117, 131), radius=35, outline=tone, width=7)
            p.line((46, 75, 114, 75), fill=tone, width=5)
            p.line((80, 32, 80, 75), fill=tone, width=4)
            if key in ("mouse:left", "mouse:right"):
                x = 46 if key == "mouse:left" else 82
                p.rounded_rectangle((x, 36, x+32, 73), radius=12, fill=tone)
            p.rounded_rectangle((73, 43, 87, 64), radius=7, fill=tone if key == "mouse:middle" else "#28314D")
        sprite = ImageTk.PhotoImage(image.resize((size, round(size*1.075)), Image.Resampling.LANCZOS), master=self)
        if len(self._sprites) >= 128:
            self._sprites.clear()
        self._sprites[key, size] = sprite
        return sprite

    def _redraw(self):
        if self._pending is not None:
            self.after_cancel(self._pending)
            self._pending = None
        active = list(self.keys.visible(time.monotonic()))
        self.delete("all")
        if not active:
            self._positions.clear()
            return
        width = self.winfo_width()
        # An embedded Text window has width 1 until Tk lays out its first
        # line. Do not lock a whole chord into those provisional positions.
        if width < 32:
            self._positions.clear()
            return
        count = max(item[1] for item in active)+1
        pitch = min(40 if self.compact else 55, max(14, (width-8)//count))
        if not self._positions or any(abs(x) > (width-pitch)/2 for x in self._positions.values()):
            self._positions = {i:(i-(count-1)/2)*pitch for i in range(count)}
        for slot in range(count):
            if slot not in self._positions:
                center = max(self._positions.values())+pitch
                if center+pitch/2 > width/2:
                    center = min(self._positions.values())-pitch
                self._positions[slot] = center
        if any(abs(x) > (width-pitch)/2 for x in self._positions.values()):
            self._positions = {i:(i-(count-1)/2)*pitch for i in range(count)}
        animated = False
        self._visible_images = []
        for key, slot, age, out in active:
            p = min(1, age/.16)
            animated |= p < 1 or out > 0 or key.startswith("wheel:")
            x = width/2 + self._positions[slot] + 2*math.sin(p*math.pi*4)*(1-p)
            y = self.winfo_height()/2 - out*4
            size = max(10, round((pitch-7)*(1+.09*math.sin(p*math.pi))*(1-.35*out)))
            icon = self._sprite(key, size)
            self._visible_images.append(icon)
            self.create_image(x, y, image=icon)
            if key not in ("LEFT", "RIGHT", "UP", "DOWN", "mouse:left", "mouse:right", "mouse:middle"):
                label = {"BACKSPACE": "Bksp", "DELETE": "Del", "CTRL": "Ctrl", "SHIFT": "Shift",
                         "mouse:x1": "1", "mouse:x2": "2"}.get(key, key.replace("NUMPAD_", "N").replace("wheel:", ""))
                pointer = ":" in key
                self.create_text(x, y+(size*.13 if pointer else -1), text=label,
                                 fill="#A74500" if pointer else "white",
                                 font=(FONT, -max(8, int(size * min(.5, 1.28/len(label)))), "bold"))
        if animated:
            self._pending = self.after(16, self._frame)

    def _frame(self):
        self._pending = None
        self._redraw()
