"""Determinate progress over the viewer; interpolation never invents completed work."""
import math
import time
import tkinter as tk
from contextlib import ExitStack

from PIL import Image, ImageDraw, ImageTk

from .theme import FONT

_BG = "#172442"
_SIZE = 76


def _ring_image(percent, phase):
    # Draw the small dial only. High-resolution round caps avoid Tk's jagged arcs.
    scale = 3
    image = Image.new("RGB", (_SIZE * scale,) * 2, _BG)
    pen = ImageDraw.Draw(image)
    bounds = (15, 15, 213, 213)
    pen.ellipse(bounds, outline="#344664", width=13)
    angle = -90 + percent * 3.6
    if percent > 0:
        pen.arc(bounds, -90, angle, fill="#57E4CB", width=13)
        pen.ellipse((108, 15, 120, 27), fill="#57E4CB")
    # A pulse at the end of the measured arc keeps waiting distinct from progress.
    x, y = (114 + round(93 * f(math.radians(angle))) for f in (math.cos, math.sin))
    radius = 7 + round(2 * math.sin(phase))
    pen.ellipse((x-radius, y-radius, x+radius, y+radius), fill="#B8FFED")
    return image.resize((_SIZE, _SIZE), Image.Resampling.LANCZOS)


class ReviewProgress(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=_BG, highlightthickness=1, highlightbackground="#415577")
        self.ring = tk.Canvas(self, width=_SIZE, height=_SIZE, bg=_BG, bd=0, highlightthickness=0)
        self.ring.pack(side="left", padx=(16, 14), pady=14)
        self._image = ImageTk.PhotoImage(_ring_image(0, 0), master=self.ring)
        self.ring.create_image(38, 38, image=self._image)
        self.counter = self.ring.create_text(38, 38, text="0%", fill="white", font=("Segoe UI", -17, "bold"))
        text = tk.Frame(self, bg=_BG)
        text.pack(side="left", padx=(0, 20))
        self.stage = tk.Label(text, bg=_BG, fg="#F3F8FF", anchor="w", font=(FONT, -16, "bold"))
        self.stage.pack(fill="x")
        self.note = tk.Label(text, bg=_BG, fg="#BFCCE7", width=28, anchor="w", font=(FONT, -13))
        self.note.pack(fill="x", pady=(5, 0))
        self._timer = self._dismiss = None
        self._resources = ExitStack()
        self._value = self._target = 0
        self.bind("<Destroy>", lambda _: self.stop())

    def start(self, scheduling=None):
        self.stop()
        self._value = self._target = 0
        self._last = time.monotonic()
        self.show(0, "载入录制素材", "准备读取…")
        self.place(relx=.5, rely=.5, anchor="center")
        self.lift()
        self._tick()
        if scheduling:
            self._resources.enter_context(scheduling)

    def show(self, percent, heading, note):
        self.stage.configure(text=heading)
        self.note.configure(text=note)
        self._target = max(self._target, min(99., percent))

    def _paint(self, now):
        self._image.paste(_ring_image(self._value, now * 5))
        self.ring.itemconfigure(self.counter, text=f"{int(self._value)}%")

    def _tick(self):
        now = time.monotonic()
        gap = self._target - self._value
        self._value += gap if gap < .05 else gap * -math.expm1(-(now-self._last) / .15)
        self._last = now
        self._paint(now)
        self._timer = self.after(16, self._tick)

    def finish(self):
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = None
            self._value = self._target = 100
            self.stage.configure(text="载入完成")
            self.note.configure(text="画面和操作组已就绪")
            self._paint(time.monotonic())
            self._dismiss = self.after(170, self.stop)

    def stop(self):
        self._resources.close()
        for token in (self._timer, self._dismiss):
            if token is not None:
                self.after_cancel(token)
        self._timer = self._dismiss = None
        if self.winfo_exists():
            self.place_forget()
