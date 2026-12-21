"""Recording-only shortcut views. Drafts and drag previews never publish recorder events."""
from __future__ import annotations

from dataclasses import dataclass
import tkinter as tk
from tkinter import font as tkfont

from PIL import ImageTk

from guipilot.capture.session_recording import TASK_PRESET_COUNT
from .aurora import pill, silk
from .desktop_widgets import AutoHideScrollbar, RoundedButton
from .intent_wheel import fit
from .theme import ACCENT, BORDER, FONT, INK, MUTED, SUBTLE, SURFACE, glyph


SLOT_COLORS = ("#077B77", "#6C49C5", "#2C65BE", "#BE5266")
SLOT_TINTS = ("#EBF9F6", "#F3F0FF", "#EDF4FF", "#FFF1F3")
SLOT_ENDS = ("#099E93", "#9561DB", "#4F8CD9", "#E77874")


class DeckHeader(tk.Canvas):
    """The editor expands toward the desktop margin. Artwork stays inside the recorder window."""

    def __init__(self, parent, hotkey, edit):
        super().__init__(parent, height=58, width=1, bd=0, highlightthickness=0, background="#131C42")
        self.editing = False
        self.hotkey = hotkey
        self.edit = RoundedButton(self, "编辑", edit, primary=False)
        self.edit.configure(width=56, height=30, background="#F0F2FF", foreground="#403BA7",
                            activebackground="#D7DEFF", highlightbackground="#D7DEFF")
        self.bind("<Configure>", self.redraw)

    def redraw(self, _event=None):
        w = self.winfo_width()
        if w < 100:
            return
        self.delete("all")
        if getattr(self, "_art_width", 0) != w:
            self._art_width = w
            self._art = ImageTk.PhotoImage(silk(w, 58, "header"), master=self)
        self.create_image(0, 0, anchor="nw", image=self._art)
        title = "编辑快捷任务" if self.editing else "快捷任务"
        self.create_text(15, 29, anchor="w", text=title, fill=SURFACE, font=(FONT, -17, "bold"))
        if not self.editing:
            self._key = ImageTk.PhotoImage(pill(37, 23, "#364268", "#414886", radius=7, edge="#6975A8"),
                                          master=self)
            self.create_image(113, 29, image=self._key)
            self.create_text(113, 29, text=self.hotkey, fill="#F3F5FF", font=("Segoe UI", -12, "bold"))
            self.edit.place(x=w-68, y=14)
        else:
            self.edit.place_forget()


def quick_panel_bounds(bounds, monitors, *, editing=False):
    x, y, w, h = bounds
    if not editing:
        return bounds
    for left, top, right, bottom in monitors:
        if left <= x + w - 1 < right and top <= y + h//2 < bottom:
            extra = max(0, min(x-left, 478-w))
            return x-extra, y, w+extra, h
    return bounds


@dataclass
class Slot:
    text: str = ""
    active: bool = False


class QuickTaskDeck(tk.Canvas):
    """One canvas keeps the floating card and all hit regions in the same coordinate space."""

    GAP = 8
    FOOT = 35

    def __init__(self, parent, *, activate, edit, swap):
        super().__init__(parent, background=SURFACE, bd=0, highlightthickness=0,
                         width=1, height=1, takefocus=False)
        self.activate, self.edit, self.swap = activate, edit, swap
        self.slots = [Slot() for _ in range(TASK_PRESET_COUNT)]
        self._font = tkfont.Font(root=self, family=FONT, size=-14)
        self._small = tkfont.Font(root=self, family=FONT, size=-12)
        self._art = {}
        self._size = (0, 0)
        self._hover = None
        self._pressed = None
        self._ghost_y = 0
        self._flash = self._timer = None
        self.source = self.target = None
        self._original = None
        self.bind("<Configure>", self._resize)
        self.bind("<Motion>", self._move)
        self.bind("<Leave>", self._leave)
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._move)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Escape>", self.cancel)
        self.bind("<FocusOut>", self.cancel)
        self.bind("<Unmap>", self.cancel)

    def _resize(self, event):
        if self._size == (event.width, event.height):
            return
        self._size = event.width, event.height
        self._art.clear()
        self._pressed = self.source = self.target = self._original = self._hover = None
        self.draw()

    def set_slots(self, values, active):
        changed = False
        for i, slot in enumerate(self.slots):
            text = values[i] if i < len(values) else ""
            selected = bool(text) and text == active
            if (slot.text, slot.active) != (text, selected):
                slot.text, slot.active = text, selected
                changed = True
        if changed:
            if self.source is not None and self._original != self.values():
                self.cancel()
            else:
                self.draw()

    def values(self):
        return tuple(s.text for s in self.slots)

    def _artwork(self, key, build):
        if key not in self._art:
            self._art[key] = ImageTk.PhotoImage(build(), master=self)
        return self._art[key]

    def _pill(self, x, y, w, h, a, b, r, *, edge=None, tag="slots"):
        photo = self._artwork((w, h, a, b, r, edge),
                              lambda: pill(w, h, a, b, radius=r, edge=edge))
        self.create_image(x, y, image=photo, anchor="nw", tags=tag)

    @property
    def row_height(self):
        return min(134, max(1, (self._size[1] - self.FOOT) // TASK_PRESET_COUNT - self.GAP))

    def top(self, i):
        return 2 + i * (self.row_height + self.GAP)

    def _hit(self, x, y, *, dropping=False):
        width, _ = self._size
        if not 0 <= x < width or not self.top(0) <= y < self.top(len(self.slots)-1) + self.row_height:
            return None
        pitch = self.row_height + self.GAP
        index = (y - self.top(0) + (self.GAP//2 if dropping else 0)) // pitch
        if not dropping and y >= self.top(index) + self.row_height:
            return None
        if self.row_height >= 65 and y - self.top(index) >= (36 if self.row_height < 90 else 42):
            return index, "task"
        area = "grip" if x >= width - 31 else "edit" if x >= width - 61 else "task"
        return index, area

    def _draw_slot(self, i, slot):
        w, h, y = self._size[0], self.row_height, self.top(i)
        color, tint = SLOT_COLORS[i], SLOT_TINTS[i]
        hovered = self._hover and self._hover[0] == i and self.source is None
        dest = self.source is not None and self.target == i and self.source != i
        origin = self.source == i
        focus = dest or self._flash == i or slot.active
        if dest:
            color, tint = SLOT_COLORS[self.source], SLOT_TINTS[self.source]
        fill = SUBTLE if origin else tint if focus or hovered else SURFACE
        self._pill(1, y, w-2, h, fill, fill if origin or not slot.text else tint, 12,
                   edge=BORDER if origin else color if focus or hovered else BORDER)
        mid = y + h//2
        if origin:
            self.create_rectangle(9, y+8, w-10, y+h-9, dash=(4, 4), outline="#ABB6D2")
            swapping = self.target not in (None, i) and self.slots[self.target].text
            if swapping:
                self.create_text(w//2, mid-11, text=f"{self.target+1}  →  {i+1}",
                                 fill=SLOT_COLORS[self.target], font=(FONT, -14, "bold"))
                self.create_text(w//2, mid+11, text=fit(self.slots[self.target].text, self._small, w-35),
                                 fill=MUTED, font=self._small, tags="return-task")
            else:
                self.create_text(w//2, mid, text=f"原位置  {i+1}", fill=MUTED, font=(FONT, -13, "bold"))
            return
        if dest:
            self._pill(w-57, mid-21, 46, 42, color, color, 10)
            self.create_text(w-34, mid-9, text=str(i+1), fill=SURFACE, font=("Segoe UI", -14, "bold"))
            self.create_text(w-34, mid+8, text="交换" if slot.text else "移入", fill=SURFACE, font=self._small)
            return
        stacked = h >= 65
        compact = stacked and h < 90
        mid = y+18 if compact else y+24 if stacked else mid
        self._pill(12, mid-12, 26, 24, color if slot.text else "#DFE5F4",
                   SLOT_ENDS[i] if slot.text else "#EDF0FA", 8)
        self.create_text(25, mid, text=str(i+1), font=("Segoe UI", -14, "bold"),
                         fill=SURFACE if slot.text else MUTED)
        if stacked and slot.active:
            self.create_text(47, mid, anchor="w", text="当前任务", font=(FONT, -12, "bold"), fill=color)
        label = slot.text or "添加快捷任务"
        font = self._small if compact else self._font
        space = h - (36 if compact else 50 if stacked else 10)
        lines = max(1, min(4, space//font.metrics("linespace")))
        width = w-(30 if stacked else 106)
        caption = fit(label, font, width, lines)
        if stacked and "\n" in caption and len(caption.rsplit("\n", 1)[-1]) < 3:
            # Give a final word some room rather than orphaning a single glyph.
            balanced = fit(label, font, width-30, lines)
            if "…" not in balanced:
                caption = balanced
        self.create_text(14 if stacked else 44, y+33 if compact else y+45 if stacked else mid,
                         text=caption, anchor="nw" if stacked else "w",
                         fill=INK if slot.text else MUTED, font=font, tags=f"label{i}")
        icon_ink = color if hovered and self._hover[1] == "edit" else MUTED
        pencil = self._artwork(("edit", icon_ink), lambda: glyph("review", icon_ink, 17))
        if hovered and self._hover[1] == "edit":
            self._pill(w-59, mid-14, 28, 28, SURFACE, SURFACE, 8)
        self.create_image(w-45, mid, image=pencil, tags=f"edit{i}")
        if slot.text:
            grip = color if hovered and self._hover[1] == "grip" else "#8E9BBC"
            if hovered and self._hover[1] == "grip":
                self._pill(w-30, mid-15, 25, 30, SURFACE, SURFACE, 8)
            for dx in (-3, 3):
                for dy in (-6, 0, 6):
                    x, cy = w-18+dx, mid+dy
                    self.create_oval(x-1, cy-1, x+1, cy+1, fill=grip, outline=grip)
        if slot.active and not stacked:
            self.create_oval(30, mid+6, 38, mid+14, fill="#15AD8C", outline=SURFACE, width=2)

    def _draw_ghost(self):
        i, w = self.source, self._size[0]
        top = self._ghost_y
        # The grip and destination badge remain visible to the right of the card.
        self._pill(7, top+3, w-70, 37, "#C7CDE5", "#DCE1F5", 10, tag="ghost")
        self._pill(4, top, w-70, 37, SLOT_COLORS[i], SLOT_ENDS[i], 10, tag="ghost")
        self.create_text(20, top+18, text=str(i+1), font=("Segoe UI", -14, "bold"),
                         fill=SURFACE, tags="ghost")
        self.create_text(35, top+18, anchor="w", fill=SURFACE, font=self._small,
                         text=fit(self.slots[i].text, self._small, w-111), tags="ghost")

    def draw(self):
        self.delete("all")
        width, height = self._size
        if width < 124 or self.row_height < 32:
            return
        for i, slot in enumerate(self.slots):
            self._draw_slot(i, slot)
        color = MUTED
        if self.source is not None:
            self._draw_ghost()
            if self.target is None:
                tip, color = "松开取消", "#AD414D"
            elif self.target == self.source:
                tip = "拖到其他槽位  ·  Esc 取消"
            else:
                verb = "交换" if self.slots[self.target].text else "移入"
                tip = f"{self.source+1}  →  {self.target+1}    松开{verb}"
                color = SLOT_COLORS[self.source]
        elif self._flash is not None:
            tip, color = "已调整快捷任务顺序", SLOT_COLORS[self._flash]
        else:
            tip = "点铅笔编辑   ·   拖动六点换位"
        self.create_text(width//2, min(height-15, self.top(len(self.slots))+10),
                         text=fit(tip, self._small, width-6), font=self._small, fill=color, tags="hint")

    def _hover_at(self, hit):
        if self._hover == hit:
            return
        self._hover = hit
        cursor = "hand2"
        if hit is None:
            cursor = "arrow"
        elif hit[1] == "grip":
            cursor = "sb_v_double_arrow" if self.slots[hit[0]].text else "arrow"
        self.configure(cursor=cursor)
        self.draw()

    def _leave(self, event):
        if self.source is None:
            self._hover_at(None)
        else:
            self._move(event)

    def _move(self, event):
        if self.source is None:
            self._hover_at(self._hit(event.x, event.y))
            return
        hit = self._hit(event.x, event.y, dropping=True)
        target = hit[0] if hit else None
        old_y = self._ghost_y
        self._ghost_y = min(self.top(len(self.slots))-self.GAP-41, max(1, event.y-18))
        if target != self.target:
            self.target = target
            self.draw()
        else:
            # Move existing items. No image allocation or session write per mouse event.
            self.move("ghost", 0, self._ghost_y - old_y)

    def _press(self, event):
        self._end_flash()
        hit = self._hit(event.x, event.y)
        self._pressed = hit
        if not hit:
            return
        i, area = hit
        if area != "grip" or not self.slots[i].text:
            return
        self.focus_set()
        self.source = self.target = i
        self._original = self.values()
        self._ghost_y = min(self.top(len(self.slots))-self.GAP-41, max(1, event.y-18))
        self.configure(cursor="fleur")
        self.draw()

    def _release(self, event):
        hit = self._hit(event.x, event.y, dropping=self.source is not None)
        if self.source is None:
            pressed, self._pressed = self._pressed, None
            if hit and hit == pressed and hit[1] != "grip":
                (self.edit if hit[1] == "edit" else self.activate)(hit[0])
            return
        i, values = self.source, self._original
        self.cancel()
        if hit and hit[0] != i and values == self.values() and self.swap(i, hit[0], values):
            self._flash = hit[0]
            self.draw()
            self._timer = self.after(650, self._end_flash)

    def cancel(self, _event=None):
        self._pressed = None
        if self.source is not None:
            self.source = self.target = self._original = self._hover = None
            self.configure(cursor="arrow")
            self.draw()
            return "break"

    def _end_flash(self):
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = self._flash = None
            self.draw()

    def destroy(self):
        if self._timer is not None:
            self.after_cancel(self._timer)
        super().destroy()


class TaskTextField(tk.Canvas):
    """Native IME, multi-line editing and undo, shared by the sidebar and the wheel."""

    def __init__(self, parent, value, save, *, dark=False, changed=None):
        bg = "#222C50" if dark else "#F7F8FF"
        self.edge = "#465379" if dark else BORDER
        self.focus_color = "#7ADCD1" if dark else "#878AE6"
        super().__init__(parent, bg=parent.cget("bg"), bd=0, highlightthickness=0,
                         width=1, height=1, takefocus=False)
        self.changed = changed
        self._body = tk.Frame(self, bg=bg)
        self._inner = self.create_window(7, 7, anchor="nw", window=self._body)
        self._focused = False
        self.bind("<Configure>", self._redraw)
        self.text = tk.Text(
            self._body, wrap="char", undo=True, maxundo=150, autoseparators=True,
            font=(FONT, -16 if dark else -15), relief="flat", bd=0, highlightthickness=0,
            bg=bg, fg=SURFACE if dark else INK, insertbackground="#86F2D5" if dark else ACCENT,
            selectbackground="#575AB0" if dark else "#D8D7FF", selectforeground=SURFACE if dark else INK,
            insertwidth=2, padx=7, pady=5, spacing1=2, spacing2=5, spacing3=4,
            width=1, height=1, exportselection=False,
        )
        self.text.pack(side="left", fill="both", expand=True)
        bar = AutoHideScrollbar(self._body, orient="vertical", width=9, command=self.text.yview,
                                bd=0, highlightthickness=0)
        bar.pack(side="right", fill="y", before=self.text)
        self.text.configure(yscrollcommand=bar.set)
        self.text.insert("1.0", value)
        self.text.mark_set("insert", "1.0")
        self.text.edit_reset()
        self.text.edit_modified(False)
        self.text.bind("<<Modified>>", self._modified)
        self.text.bind("<FocusIn>", lambda _: self._focus(True))
        self.text.bind("<FocusOut>", lambda _: self._focus(False))
        self.text.bind("<Control-a>", self._select_all)
        self.text.bind("<Tab>", lambda _: self._traverse(1))
        self.text.bind("<Shift-Tab>", lambda _: self._traverse(-1))

        def submit(_event):
            save()
            return "break"

        for key in ("<Control-s>", "<Control-Return>", "<Control-KP_Enter>"):
            self.text.bind(key, submit)

    def _focus(self, focused):
        self._focused = focused
        self._redraw()

    def _redraw(self, _event=None):
        w, h = self.winfo_width(), self.winfo_height()
        if w < 16 or h < 16:
            return
        self.delete("frame")
        fill = self._body.cget("bg")
        self._shape = ImageTk.PhotoImage(
            pill(w, h, fill, fill, radius=12, edge=self.focus_color if self._focused else self.edge),
            master=self)
        self.create_image(0, 0, anchor="nw", image=self._shape, tags="frame")
        self.tag_lower("frame")
        self.itemconfigure(self._inner, width=w-14, height=h-14)

    def _modified(self, _event):
        if self.text.edit_modified():
            self.text.edit_modified(False)
            if self.changed is not None:
                self.changed()

    def _select_all(self, _event):
        self.text.tag_add("sel", "1.0", "end-1c")
        self.text.mark_set("insert", "end-1c")
        return "break"

    def _traverse(self, direction):
        (self.text.tk_focusNext() if direction > 0 else self.text.tk_focusPrev()).focus_set()
        return "break"

    def value(self) -> str:
        return self.text.get("1.0", "end-1c").strip()


class QuickTaskEditor(tk.Frame):
    """Switch slots without losing drafts, selection, scroll position or undo stacks."""

    def __init__(self, parent, values, *, save, cancel, choose, changed):
        super().__init__(parent, bg=SURFACE)
        self.saved = tuple(values)
        self.changed = changed
        self.dirty = False
        self.index = 0
        self.buttons = []
        tabs = tk.Frame(self, bg=SURFACE)
        tabs.pack(fill="x", pady=(1, 14))
        for i in range(len(values)):
            tabs.columnconfigure(i, weight=1, uniform="slot")
            button = RoundedButton(tabs, str(i+1), lambda n=i: choose(n), primary=False)
            button.configure(width=1, height=34)
            button.grid(row=0, column=i, sticky="ew", padx=(0 if not i else 3, 0 if i==len(values)-1 else 3))
            self.buttons.append(button)
        actions = tk.Frame(self, bg=SURFACE)
        actions.pack(fill="x", side="bottom", pady=(8, 1))
        actions.columnconfigure(0, weight=2)
        actions.columnconfigure(1, weight=3)
        self.cancel_button = RoundedButton(actions, "取消", cancel, primary=False)
        self.save_button = RoundedButton(actions, "保存", save, primary=True)
        for col, button in enumerate((self.cancel_button, self.save_button)):
            button.configure(width=1, height=36)
            button.grid(column=col, row=0, sticky="ew", padx=(0, 4) if not col else (4, 0))
        self.status = tk.Label(self, bg=SURFACE, anchor="w", justify="left", fg=MUTED,
                               font=(FONT, -12), bd=0)
        self.status.pack(side="bottom", fill="x", pady=(8, 0))
        bar = tk.Frame(self, bg=SURFACE)
        bar.pack(fill="x", pady=(0, 8))
        self.title = tk.Label(bar, bg=SURFACE, font=(FONT, -14, "bold"), bd=0)
        self.title.pack(side="left")
        self.count = tk.Label(bar, bg=SURFACE, fg=MUTED, font=(FONT, -12), bd=0)
        self.count.pack(side="right")
        self.fields = [TaskTextField(self, text, save, changed=self._refresh) for text in values]

    def values(self):
        return tuple(field.value() for field in self.fields)

    def _refresh(self):
        values = self.values()
        dirty = 0
        for i, (value, saved) in enumerate(zip(values, self.saved, strict=True)):
            dirty += value != saved
            label = str(i+1) + (" •" if value != saved else "")
            if self.buttons[i].cget("text") != label:
                self.buttons[i].configure(text=label)
        self.count.configure(text=f"{len(values[self.index])} 字")
        self.status.configure(text="Ctrl+S 保存全部修改" if dirty else "回车换行  ·  Ctrl+S 保存", fg=MUTED)
        if self.dirty != bool(dirty):
            self.dirty = bool(dirty)
            self.changed()

    def select(self, index):
        self.fields[self.index].pack_forget()
        self.index = index
        for i, button in enumerate(self.buttons):
            tint = SLOT_COLORS[i] if i == index else SLOT_TINTS[i]
            button.configure(background=tint, foreground=SURFACE if i == index else SLOT_COLORS[i],
                             activebackground=SLOT_ENDS[i], activeforeground=SURFACE, highlightbackground=tint)
        field = self.fields[index]
        field.pack(fill="both", expand=True)
        self.title.configure(text=f"快捷任务  {index+1:02}", fg=SLOT_COLORS[index])
        self._refresh()
        field.text.focus_set()
        return field.text

    def error(self, message):
        self.status.configure(text=message, fg="#AF3449")
