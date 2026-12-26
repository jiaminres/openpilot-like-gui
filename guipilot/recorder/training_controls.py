"""Training-specific adapters over the workbench's shared rounded controls."""
from __future__ import annotations

import math
from itertools import groupby
import tkinter as tk
from tkinter import font as tkfont

from PIL import Image, ImageDraw, ImageTk

from .desktop_widgets import RoundedDropdown
from .aurora import pill
from .theme import ACCENT, BORDER, CANVAS, FONT, INK, MUTED, SURFACE, TEXT


VIOLET = "#7159D7"
VIOLET_DEEP = "#4A46B7"
VIOLET_SOFT = "#EFEFFF"
MINT = "#008A80"
LOSS_RAW = "#806CD8"


def _soft_corners(image, radius, background):
    """Supersample just the edge of this otherwise opaque decorative layer."""
    width, height = image.size
    mask = Image.new("L", (width * 2, height * 2))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, width * 2 - 1, height * 2 - 1),
                                          radius=radius * 2, fill=255)
    return Image.composite(image, Image.new("RGB", image.size, background),
                           mask.resize(image.size, Image.Resampling.LANCZOS))


def ui_px(widget, base):
    """Device-pixel sizes with conservative scaling on a narrow, high-DPI rail."""
    return round(base * max(1., min(1.22, widget.winfo_fpixels("1i") / 96)))


class TrainingSegments(tk.Canvas):
    """A shared-background range picker, operable via Tab and arrow keys."""

    def __init__(self, parent, variable, entries, *, command, width=160):
        self._variable, self._entries, self._command = variable, tuple(entries), command
        self._focused = False
        self._photos = ()
        super().__init__(parent, width=width, height=ui_px(parent, 34), bd=0, highlightthickness=0,
                         takefocus=1, cursor="hand2", background=parent.cget("background"))
        self._trace = variable.trace_add("write", self._redraw)
        self.bind("<Configure>", self._redraw)
        self.bind("<Button-1>", self._pick)
        self.bind("<FocusIn>", lambda _: self._focus(True))
        self.bind("<FocusOut>", lambda _: self._focus(False))
        for key, delta in (("Left", -1), ("Right", 1), ("space", 1)):
            self.bind(f"<{key}>", lambda _e, d=delta: self._select(self._index() + d))
        self.bind("<Home>", lambda _: self._select(0))
        self.bind("<End>", lambda _: self._select(-1))

    def destroy(self):
        self._variable.trace_remove("write", self._trace)
        super().destroy()

    def _index(self):
        return next((i for i, (value, _) in enumerate(self._entries) if value == self._variable.get()), 0)

    def _focus(self, focused):
        self._focused = focused
        self._redraw()

    def _pick(self, event):
        self.focus_set()
        return self._select(min(len(self._entries)-1, event.x*len(self._entries)//max(1, self.winfo_width())))

    def _select(self, index):
        value = self._entries[index % len(self._entries)][0]
        if self._variable.get() != value:
            self._variable.set(value)
            self._command()
        return "break"

    def _redraw(self, *_args):
        width, height = self.winfo_width(), self.winfo_height()
        if width < 40 or height < 12:
            return
        self.delete("all")
        selected = self._index()
        cell = width / len(self._entries)
        key = (width, height, self._focused)
        if getattr(self, "_key", None) != key:
            track = pill(width, height, "#F0F3FB", "#F0F3FB", radius=10,
                         edge=ACCENT if self._focused else None)
            thumb = pill(round(cell)-6, height-6, SURFACE, SURFACE, radius=7, edge="#D6DDF1")
            self._photos = tuple(ImageTk.PhotoImage(layer, master=self) for layer in (track, thumb))
            self._key = key
        self.create_image(0, 0, anchor="nw", image=self._photos[0])
        self.create_image(round(selected*cell)+3, 3, anchor="nw", image=self._photos[1])
        for i, (_, label) in enumerate(self._entries):
            self.create_text(round((i+.5)*cell), height//2, text=label,
                             font=(FONT, -ui_px(self, 13), "bold" if i == selected else "normal"),
                             fill=ACCENT if i == selected else MUTED)


def draw_empty_loss(canvas, width, height):
    """A quiet, empty plot. No simulated samples or decorative trend line."""
    if not isinstance(canvas, tk.Canvas) or height < 120:
        canvas.create_text(width/2, height/2, text="尚无有效监督损失", fill=MUTED, font=(FONT, 10))
        return
    if getattr(canvas, "_idle_size", None) != (width, height):
        field = Image.new("RGB", (width, height), "#F8FAFF")
        dot = ImageDraw.Draw(field)
        for x in range(16, width-8, 20):
            for y in range(15, height-8, 20):
                if abs(x-width/2) > 125 or abs(y-height/2) > 68:
                    dot.ellipse((x, y, x+1, y+1), fill="#DFE5F5")
        badge = Image.new("RGBA", (228, 180))
        pen = ImageDraw.Draw(badge)
        for x, y, upper, edge in ((32, 102, "#DCF4F4", "#6ABEB8"),
                                  (32, 69, "#D5DEFE", "#8A9DED"),
                                  (32, 36, "#8880FA", "#5349D7")):
            pen.polygon([(x,y), (x+164,y), (x+164,y+11), (114,y+46), (x,y+11)], fill=edge)
            pen.polygon([(x,y), (114,y-35), (x+164,y), (114,y+35)], fill=upper)
            pen.line([(x,y), (114,y+35), (x+164,y)], fill="white", width=3)
        pen.line([(90,34),(106,43),(141,29)], fill="white", width=6)
        badge = badge.resize((76, 60), Image.Resampling.LANCZOS)
        field.paste(badge, ((width-76)//2, height//2-48), badge)
        canvas._idle_background = ImageTk.PhotoImage(_soft_corners(field, 11, SURFACE), master=canvas)
        canvas._idle_size = (width, height)
    canvas.create_image(0, 0, image=canvas._idle_background, anchor="nw")
    canvas.create_text(width/2, height/2+33, text="等待首个有效损失", fill=MUTED,
                       font=(FONT, -ui_px(canvas, 15)))


def draw_training_progress(canvas, title, primary, secondary, percentage, fraction):
    """One compact, measured progress strip; no duplicate progress counters."""
    w, h = canvas.winfo_width(), canvas.winfo_height()-5
    if w < 300 or h < 90:
        return False
    inset = ui_px(canvas, 19)
    if getattr(canvas, "_banner_key", None) != (w, h):
        # Restrict the translucent topography to the right edge. Leave a
        # plain white field under the text to preserve contrast at all sizes.
        surface = Image.new("RGB", (w, h), SURFACE)
        art_w = min(w//2, 490)
        art = Image.new("RGB", (art_w*2, h*2), "#F4F2FF")
        pen = ImageDraw.Draw(art, "RGBA")
        for i in range(20):
            points = [(x, int(2*h*(.18+i*.052+.26*math.sin(5*x/(art_w*2)+i*.095))))
                      for x in range(0, art_w*2+3, 3)]
            pen.line(points, fill=(111, 116, 235, 30), width=2)
        alpha = Image.new("L", (4, 1))
        alpha.putdata((0, 185, 168, 126))
        surface.paste(art.resize((art_w, h), Image.Resampling.LANCZOS), (w-art_w, 0),
                      alpha.resize((art_w, h), Image.Resampling.BILINEAR))
        canvas._banner_image = ImageTk.PhotoImage(_soft_corners(surface, 15, CANVAS), master=canvas)
        canvas._banner_key = (w, h)
    canvas.create_image(0, 0, anchor="nw", image=canvas._banner_image)
    title_y = round(h*.19)
    canvas.create_window(inset, title_y, anchor="w", window=title)
    right = w-inset
    pct = canvas.create_text(right, round(h*.42), text=percentage, anchor="e", fill=ACCENT,
                             font=("Segoe UI", -ui_px(canvas, 33 if w >= 480 else 24), "bold"))
    limit = canvas.bbox(pct)[0] - 12
    primary = primary.removeprefix("最近日志 · ")
    value = canvas.create_text(inset, round(h*.45), text=primary, anchor="w", fill=INK,
                               font=(FONT, -ui_px(canvas, 21), "bold"))
    for px in (20, 18, 16, 14):
        if canvas.bbox(value)[2] <= limit:
            break
        canvas.itemconfigure(value, font=(FONT, -px, "bold"))
    canvas.create_text(inset, round(h*.69), text=secondary, anchor="w", fill=MUTED,
                       font=(FONT, -ui_px(canvas, 13)))
    y = h-14
    canvas.create_line(inset, y, right, y, fill="#E6EAF7", width=6, capstyle="round")
    if fraction > 0:
        canvas.create_line(inset, y, inset+(right-inset)*fraction, y,
                           fill=ACCENT, width=6, capstyle="round")
    return True


def draw_resource_tiles(canvas, width, rows):
    """Two columns of compact readings. All four bars show utilization."""
    pad, gap = 8, ui_px(canvas, 20)
    tile_w = (width-2*pad-gap)//2
    size = ui_px(canvas, 13)
    line = size + 5
    tile_h = 2*line + 22
    value_font = tkfont.Font(root=canvas, font=("Segoe UI", -ui_px(canvas, 16), "bold"))
    canvas._tile_font = value_font
    canvas._tile_readings = []
    for i, row in enumerate(rows):
        left = pad + (i%2)*(tile_w+gap)
        right = left + tile_w
        top = 2 + (i//2)*tile_h
        is_percent = row.unit == "percent"
        accent = (MINT if is_percent else "#CF4255" if row.fraction >= .95 else "#BD6B18" if row.fraction >= .8
                  else ACCENT if "GPU" in row.name else "#3478CD" if "物理" in row.name else VIOLET)
        canvas.create_text(left, top, text=row.name, anchor="nw", font=(FONT, -size), fill=MUTED)
        if not is_percent and row.used is not None and row.total:
            canvas.create_text(right, top, text=f"{row.fraction:.0%}", anchor="ne",
                               font=("Segoe UI", -size), fill=accent)
        if is_percent or row.used is None or not row.total:
            main, suffix = row.display, ""
        else:
            gib = 2**30
            main = f"{row.used/gib:.1f}"
            suffix = f" / {row.total/gib:.0f} GiB"
            if "GPU" not in row.name:
                main = f"{max(0, row.total-row.used)/gib:.1f}"
                suffix = " GiB 可用" if "物理" in row.name else " GiB 剩余"
        value_x = left
        value_y = top+line+2
        canvas.create_text(value_x, value_y, text=main, anchor="nw", font=value_font, fill=INK)
        if suffix:
            tail_x = value_x + value_font.measure(main) + 3
            suffix_label = canvas.create_text(tail_x, value_y+3, text=suffix, anchor="nw",
                                              font=(FONT, -size), fill=TEXT)
            if canvas.bbox(suffix_label)[2] > right:
                canvas.itemconfigure(suffix_label, text=" GiB")
        bar_y = top + 2*line + 11
        canvas.create_line(left, bar_y, right, bar_y, width=5, fill="#E9EDF8", capstyle="round")
        if row.fraction > 0:
            canvas.create_line(left, bar_y, left+tile_w*row.fraction, bar_y,
                               width=5, fill=accent, capstyle="round")
        canvas._tile_readings.append(((left-4, top, right+4, top+tile_h), row))
    return (len(rows)+1)//2 * tile_h + 2


def show_resource_reading(event):
    """The compact grid leaves exact used/total/remaining bytes on demand."""
    canvas = event.widget
    canvas.delete("hover")
    for (left, top, right, bottom), row in getattr(canvas, "_tile_readings", ()):
        if left <= event.x <= right and top <= event.y < bottom:
            if row.unit == "percent" or row.used is None or not row.total:
                return
            y = canvas.winfo_height()-22 if top < canvas.winfo_height()/2 else 22
            label = canvas.create_text(canvas.winfo_width()/2, y, text=row.display, fill=SURFACE,
                                       font=(FONT, -ui_px(canvas, 12)), tags="hover")
            if canvas.bbox(label)[2] > canvas.winfo_width()-8:
                canvas.itemconfigure(label, font=(FONT, -12))
            bg = canvas.create_rectangle(1, y-18, canvas.winfo_width()-1, y+18, fill=INK, outline="", tags="hover")
            canvas.tag_lower(bg, label)
            return


def draw_loss_series(canvas, bounds, raw, trend):
    """Render antialiased CE traces in one Tk image; never connect distinct runs."""
    left, top, right, bottom = bounds
    width, height = right-left+16, bottom-top+16
    # Windows Tk builds a very expensive transparency region for a large,
    # sparse RGBA plot. Blend the curves over the grid before the Tk upload.
    scale = 2 if width*height < 1_500_000 else 1
    image = Image.new("RGB", (width*scale, height*scale), SURFACE)
    pen = ImageDraw.Draw(image, "RGBA")
    for index in range(5):
        y = round((8 + index*(bottom-top)/4)*scale)
        pen.line((8*scale, y, (width-8)*scale, y),
                 fill=BORDER if index == 4 else "#EBEFF5", width=scale)

    def segments(points):
        for _segment, items in groupby(points, key=lambda p: p[2]):
            yield [(round((x-left+8)*scale), round((y-top+8)*scale)) for x,y,_ in items]

    def marker(point, color):
        x, y = point
        r = 4*scale
        pen.ellipse((x-r, y-r, x+r, y+r), fill=color, outline=SURFACE, width=scale)

    for group in segments(trend):
        if len(group) > 1:
            baseline = (height-8)*scale
            pen.polygon([(group[0][0],baseline), *group, (group[-1][0],baseline)], fill=(0,150,139,13))
    for group in segments(raw):
        if len(group) == 1:
            marker(group[0], LOSS_RAW)
        else:
            pen.line(group, fill=(123,100,225,104) if trend else LOSS_RAW,
                     width=max(1, round(1.25*scale)) if trend else 2*scale, joint="curve")
            if not trend or len(group) <= 12:
                marker(group[-1], LOSS_RAW)
    for group in segments(trend):
        if len(group) > 1:
            pen.line(group, fill=MINT, width=round(2.75*scale), joint="curve")
        marker(group[-1], MINT)
    if scale > 1:
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    canvas._loss_series = ImageTk.PhotoImage(image, master=canvas)
    canvas.create_image(left-8, top-8, anchor="nw", image=canvas._loss_series)


def show_loss_at_cursor(event):
    """Paint the first point immediately, then keep only the newest motion per frame."""
    canvas = event.widget
    canvas._hover_xy = (event.x, event.y)
    if getattr(canvas, "_hover_after", None) is not None:
        return
    if getattr(canvas, "_hover_items", None) is None:
        refresh_loss_hover(canvas)
        return

    def paint():
        canvas._hover_after = None
        refresh_loss_hover(canvas)

    canvas._hover_after = canvas.after(16, paint)


def _remove_loss_hover(canvas):
    if getattr(canvas, "_hover_items", None) is not None:
        canvas.delete("hover")
        canvas._hover_items = None
    canvas._hover_index = None


def clear_loss_hover(event):
    canvas = event.widget
    if getattr(canvas, "_hover_after", None) is not None:
        canvas.after_cancel(canvas._hover_after)
        canvas._hover_after = None
    canvas._hover_xy = None
    _remove_loss_hover(canvas)


def refresh_loss_hover(canvas):
    """Inspect original records and keep the readout across live redraws."""
    series = getattr(canvas, "_inspect_points", None)
    cursor = getattr(canvas, "_hover_xy", None)
    if not series or not cursor:
        _remove_loss_hover(canvas)
        return
    bounds, values = series
    left, top, right, bottom = bounds
    cursor_x, cursor_y = cursor
    if not (left <= cursor_x <= right and top <= cursor_y <= bottom):
        _remove_loss_hover(canvas)
        return
    index = round((cursor_x-left)*(len(values)-1)/max(1, right-left))
    if getattr(canvas, "_hover_index", None) == index:
        return
    x, y, step, loss, ema, seconds = values[index]
    parts = [f"步数  {step}", f"损失  {loss:.4f}"]
    if ema is not None:
        parts.append(f"CE EMA  {ema:.4f}")
    if isinstance(seconds, (float, int)) and math.isfinite(seconds) and seconds >= 0:
        parts.append(f"整步  {seconds:.2f} s")
    # Reuse four native items. The popup changes size with the numbers, but
    # its background does not need a new gradient bitmap on every mouse event.
    if getattr(canvas, "_hover_items", None) is None:
        canvas._hover_items = (
            canvas.create_line(0, 0, 0, 0, fill="#A8AFD6", dash=(3, 3), tags="hover"),
            canvas.create_oval(0, 0, 0, 0, width=2, outline=SURFACE, fill=ACCENT, tags="hover"),
            canvas.create_polygon(0, 0, 0, 0, 0, 0, fill="#252D4C", smooth=True, tags="hover"),
            canvas.create_text(0, 0, anchor="nw", fill=SURFACE,
                               font=(FONT, -ui_px(canvas, 13)), tags="hover"),
        )
    line, dot, bg, label = canvas._hover_items
    canvas.coords(line, x, top, x, bottom)
    canvas.coords(dot, x-4, y-4, x+4, y+4)
    canvas.itemconfigure(label, text="\n".join(parts))
    x0, y0, x1, y1 = canvas.bbox(label)
    w, h = x1-x0, y1-y0
    tx = x + 22 if x + w + 34 <= right else max(12, x - 22 - w)
    ty = max(8, min(max(top+8, y - h/2), bottom - h - 8))
    canvas.coords(label, tx, ty)
    a, b, c, d = tx-11, ty-7, tx+w+11, ty+h+7
    canvas.coords(bg, a+9,b, c-9,b, c,b, c,b+9, c,d-9, c,d, c-9,d, a+9,d, a,d, a,d-9, a,b+9, a,b)
    canvas._hover_index = index


def choice_control(parent, text, variable, *, value=None, command=None):
    """Keep Tk's checkbox/radio keyboard behavior, using one clear selected mark."""
    radio = value is not None
    size = max(16, parent.winfo_pixels("11p"))
    icons = []
    for selected in (False, True):
        img = Image.new("RGBA", (80, 80))
        draw = ImageDraw.Draw(img)
        edge = VIOLET if selected else "#9294B3"
        if radio:
            draw.ellipse((5, 5, 75, 75), fill=SURFACE, outline=edge, width=7 if selected else 5)
            if selected:
                draw.ellipse((20, 20, 60, 60), fill=VIOLET)
        else:
            draw.rounded_rectangle((5, 5, 75, 75), radius=17, fill=VIOLET if selected else SURFACE,
                                   outline=edge, width=5)
            if selected:
                draw.line((20, 40, 34, 54, 60, 26), fill=SURFACE, width=9, joint="curve")
        icons.append(ImageTk.PhotoImage(img.resize((size, size), Image.Resampling.LANCZOS), master=parent))
    widget = tk.Radiobutton if radio else tk.Checkbutton
    option = widget(parent, text=text, variable=variable, command=command, **({"value": value} if radio else {}),
                    image=icons[0], selectimage=icons[1], compound="left", padx=5, pady=2,
                    indicatoron=False, background=SURFACE, activebackground=SURFACE, selectcolor=SURFACE,
                    foreground=TEXT, activeforeground=VIOLET_DEEP, disabledforeground=MUTED,
                    font=(FONT, 10), relief="flat", borderwidth=0, highlightthickness=1,
                    highlightbackground=SURFACE, highlightcolor=VIOLET, takefocus=True, cursor="hand2")
    option._indicator_images = icons
    return option


class TrainingScopeDropdown(RoundedDropdown):
    """Menu-only selector with explicit readonly/disabled lifecycle support."""

    def __init__(self, *args, **kwargs):
        self._scope_state = "readonly"
        super().__init__(*args, **kwargs)

    def configure(self, cnf=None, **kwargs):
        if isinstance(cnf, str):
            return super().configure(cnf, **kwargs)
        options = {**(cnf or {}), **kwargs}
        state = options.pop("state", None)
        if state is not None:
            if state not in ("normal", "readonly", "disabled"):
                raise ValueError("unsupported supervision selector state")
            self._scope_state = state
            self._hovered = False
            options.update(cursor="arrow" if state == "disabled" else "hand2",
                           takefocus=0 if state == "disabled" else 1)
            if state == "disabled":
                self._menu.unpost()
        result = super().configure(**options) if options else None
        if state is not None:
            self._redraw()
        return result

    config = configure

    def cget(self, key):
        if key == "state":
            return self._scope_state
        if key == "values":
            return self._choices
        return super().cget(key)

    __getitem__ = cget

    def _show_menu(self, event=None):
        if self._scope_state == "disabled":
            return "break"
        return super()._show_menu(event)

    def _select(self, value):
        if self._scope_state != "disabled":
            super()._select(value)

    def _redraw(self):
        super()._redraw()
        if self._scope_state == "disabled":
            for item in self.find_all():
                if self.type(item) in {"text", "line"}:
                    self.itemconfigure(item, fill=MUTED)
