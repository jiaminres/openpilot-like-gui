"""Shared conversation pane for the workbench and the independent game-side window."""
from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont, messagebox, simpledialog

from PIL import Image, ImageDraw, ImageTk

from .desktop_widgets import RoundedButton, antialiased_rounded_rectangle_photo
from .execution_keys import Keycaps
from .theme import ACCENT, BORDER, FONT, INK, MUTED, SUBTLE, SURFACE, TEAL, TEXT, TINT, glyph


class ComposerButton(RoundedButton):
    """One keyboard-accessible control, one action per press, independent of pane width."""
    def __init__(self, parent, owner):
        self.owner = owner
        self._faces = {}
        super().__init__(parent, "发送", self._invoke, primary=True)
        side = max(36, min(44, self.winfo_pixels("27p")))
        self.configure(width=side, height=side, bg=SUBTLE, state="disabled")

    def set_mode(self, *, running, enabled):
        label = "暂停" if running else "发送"
        state = "normal" if enabled else "disabled"
        if (label, state) != (self._text, self._state):
            # Mode changes invalidate a mouse-down or space-down in progress.
            self.configure(text=label, state=state)

    def _invoke(self):
        if self._text == "暂停":
            self.owner.stop_execution()
        elif not self.owner.turn_active:
            self.owner.start_execution()

    def _redraw(self):
        size = min(self.winfo_width(), self.winfo_height())
        if size < 6:
            return
        enabled, pause = self._state == "normal", self._text == "暂停"
        key = size, enabled, pause, self._hovered, self._pressed, self._focused
        if key not in self._faces:
            fill = ("#14385E" if self._hovered else "#254368") if pause else (
                "#383CBD" if self._hovered else ACCENT)
            if self._pressed:
                fill = INK
            if not enabled:
                fill = "#DFE5F3"
            ink = SURFACE if enabled else "#7283A5"
            image = Image.new("RGBA", (160, 160))
            pen = ImageDraw.Draw(image)
            if self._focused and enabled:
                pen.ellipse((0, 0, 159, 159), outline="#7380E4", width=5)
            pen.ellipse((10, 10, 149, 149), fill=fill)
            if pause:
                for x in (55, 90):
                    pen.rounded_rectangle((x, 51, x+14, 109), radius=5, fill=ink)
            else:
                pen.line((80, 111, 80, 50), fill=ink, width=10)
                pen.line((51, 78, 80, 49, 109, 78), fill=ink, width=10, joint="curve")
                for x,y in ((51,78),(109,78),(80,111)):
                    pen.ellipse((x-5,y-5,x+5,y+5),fill=ink)
            self._faces[key] = ImageTk.PhotoImage(image.resize((size, size), Image.Resampling.LANCZOS), master=self)
        self.delete("all")
        self.create_image(size//2, size//2, image=self._faces[key])


class ChatPane(tk.Frame):
    def __init__(self, parent, owner, *, detached=False):
        super().__init__(parent, bg=SURFACE)
        self.app = owner
        self.detached = detached
        # The game-side pane is a fixed physical width, even at 150–200% DPI.
        # Cap its typography to leave room for shortcuts and the action icon.
        self._text_font = (FONT, -min(17, self.winfo_pixels("10p")) if detached else 10)
        self._small_font = (FONT, -min(14, self.winfo_pixels("9p")) if detached else 9)
        bar = tk.Frame(self, bg=SURFACE)
        bar.pack(fill="x", pady=(1, 10))
        self._header_button(bar, "☰", self.open_list).pack(side="left", padx=(0, 9))
        self._header_button(bar, "＋", owner.new_conversation).pack(side="right", padx=(6, 0))
        heading = tk.Frame(bar, bg=SURFACE)
        heading.pack(side="left", fill="x", expand=True)
        self.title = tk.Label(heading, textvariable=owner.chat_title, fg=INK, bg=SURFACE,
                              font=(FONT, -min(19, self.winfo_pixels("11p")) if detached else 11, "bold"),
                              anchor="w", width=1, bd=0, padx=0)
        self.title.pack(fill="x")
        self.status = tk.Label(heading, textvariable=owner.execution_status, fg=MUTED, bg=SURFACE,
                               font=self._small_font, anchor="w", width=1, bd=0, padx=0)
        self.status.pack(fill="x", pady=(1, 0))
        tk.Frame(self, height=1, bg=BORDER).pack(fill="x")

        self.input_shell = tk.Canvas(self, width=1, height=1, highlightthickness=0, bd=0, bg=SURFACE)
        self.input_shell.pack(side="bottom", fill="x", pady=(9, 1))
        self._has_focus = False
        self._resize_job = None
        self._follow_job = None
        self._line_height = tkfont.Font(root=self, font=self._text_font).metrics("linespace") + 3
        self.composer = tk.Text(self.input_shell, width=1, height=1, font=self._text_font, fg=INK, bg=SUBTLE,
                                undo=True, wrap="char", relief="flat", bd=0, padx=0, pady=0,
                                spacing2=3, spacing3=3, insertbackground=ACCENT, highlightthickness=0)
        self.action = ComposerButton(self.input_shell, owner)
        self.action.place(relx=1, rely=1, anchor="se", x=-8, y=-8)
        self.composer.place(x=14, y=12, relwidth=1, width=-self.action.winfo_reqwidth()-32,
                            relheight=1, height=-22)
        self.placeholder = tk.Label(self.input_shell, text="输入任务或补充指令…", fg=MUTED, bg=SUBTLE,
                                    font=self._text_font, anchor="nw", bd=0, padx=0, pady=0, cursor="xterm")
        self.placeholder.bind("<Button-1>", lambda _: self.composer.focus_set())
        self.input_shell.bind("<Configure>", self._draw_input)
        self.input_shell.bind("<Button-1>", lambda _: self.composer.focus_set())
        self.composer.bind("<Configure>", self._queue_resize)
        self.composer.bind("<<Modified>>", self._change)
        self.composer.bind("<FocusIn>", self._input_focus)
        self.composer.bind("<FocusOut>", self._input_blur)
        self.composer.bind("<Return>", self._enter)
        self.composer.bind("<Shift-Return>", self._newline)
        self.composer.edit_modified(False)
        self.choice_box = tk.Frame(self, bg=SURFACE)
        self.choice_box.pack(side="bottom", fill="x")
        messages = tk.Frame(self, bg=SURFACE)
        messages.pack(fill="both", expand=True)
        self.scroll = tk.Scrollbar(messages, orient="vertical", width=8, bd=0, highlightthickness=0)
        self.log = tk.Text(messages, wrap="char", width=1, height=1, bg=SURFACE, fg=TEXT,
                           font=self._text_font, padx=5, pady=6, bd=0, highlightthickness=0, spacing2=5,
                           state="disabled", yscrollcommand=self._scroll_changed)
        self.scroll.configure(command=self.log.yview)
        self.log.pack(fill="both", expand=True, padx=(0, 9))
        # This is a transient child of the transcript, not a second input
        # field. Only the first visible action needs a new line of layout.
        self.keys = Keycaps(self.log)
        self.keys.configure(bg=SURFACE)
        self._keys_inline = False
        self.log.bind("<Configure>", self._size_keys, add="+")
        self.keys.bind("<MouseWheel>", self._scroll_from_keys)
        self._brand = ImageTk.PhotoImage(glyph("brand", ACCENT, min(24, self.winfo_pixels("14p"))), master=self)
        for name, color in (("assistant", TEAL), ("user", ACCENT), ("rule", "#A34C13")):
            self.log.tag_configure(name, foreground=color, spacing1=13, spacing3=5,
                                   font=(*self._small_font, "bold"))
        self.log.tag_configure("mine", foreground=INK, justify="right",
                               lmargin1=28, lmargin2=28, rmargin=4, spacing1=0, spacing3=0)
        self.log.tag_configure("request", foreground=INK, lmargin1=32, lmargin2=32,
                               rmargin=8, justify="right", spacing2=4, spacing3=7)
        self.log.tag_configure("user", justify="right", rmargin=8)
        self.log.tag_configure("bubble", background=TINT)
        self.log.tag_configure("body", foreground=TEXT, rmargin=8, spacing3=7)
        self.log.tag_configure("note", foreground=MUTED, font=self._small_font, spacing3=6)
        self._body_font = tkfont.Font(root=self.log, font=self.log.cget("font"))
        self._bubble_edges = self._make_edges()
        self.empty = tk.Frame(messages, bg=SURFACE)
        self._empty_logo = ImageTk.PhotoImage(glyph("brand", ACCENT, 44), master=self)
        tk.Label(self.empty, image=self._empty_logo, bg=SURFACE, bd=0).pack()
        tk.Label(self.empty, text="想让 GuiPilot 做什么？", fg=INK, bg=SURFACE,
                 font=(FONT, -min(20, self.winfo_pixels("12p")), "bold")).pack(pady=(9, 4))
        tk.Label(self.empty, text="发送指令开始，按 F10 暂停", fg=MUTED, bg=SURFACE,
                 font=(FONT, -min(16, self.winfo_pixels("9p")))).pack()
        self._skip = False
        self.populate()
        self.sync_draft()
        self._resize_input()

    @staticmethod
    def _header_button(parent, text, command):
        return tk.Button(parent, text=text, command=command, relief="flat", bd=0, font=(FONT, -19),
                         bg=SURFACE, fg=TEXT, activebackground=TINT, activeforeground=ACCENT,
                         padx=6, pady=4, cursor="hand2")

    def _make_edges(self):
        height = self._body_font.metrics("linespace") + 10
        edge = min(height//2, 14)
        image = Image.new("RGBA", (edge*8, height*4))
        ImageDraw.Draw(image).rounded_rectangle((0, 0, edge*8-1, height*4-1), radius=edge*4, fill=TINT)
        image = image.resize((edge*2, height), Image.Resampling.LANCZOS)
        return tuple(ImageTk.PhotoImage(image.crop((x, 0, x+edge, height)), master=self)
                     for x in (0, edge))

    def sync_controls(self, ready):
        active = self.app.turn_active
        enabled = (not self.app._pausing and not self.app.execution_stop_requested) if active else bool(ready)
        self.action.set_mode(running=active, enabled=enabled)
        self.status.configure(fg=TEAL if active else MUTED)
        self._sync_placeholder()

    def _sync_placeholder(self):
        if self._has_focus or self.app.execution_task.get():
            self.placeholder.place_forget()
            return
        hint = "点击暂停并输入…" if self.app.turn_active else "输入任务或补充指令…"
        self.placeholder.configure(text=hint)
        self.placeholder.place(x=14, y=12, relwidth=1, width=-self.action.winfo_reqwidth()-32)

    def _draw_input(self, _event=None):
        shell = self.input_shell
        width, height = shell.winfo_width(), shell.winfo_height()
        if min(width, height) < 5:
            return
        self._input_bg = antialiased_rounded_rectangle_photo(
            shell, width=width, height=height, radius=16, fill=SUBTLE,
            outline=ACCENT if self._has_focus else BORDER)
        shell.delete("surface")
        shell.create_image(0, 0, anchor="nw", image=self._input_bg, tags="surface")

    def _input_focus(self, _event):
        self._has_focus = True
        self._sync_placeholder()
        self._draw_input()
        self.app.pause_for_typing()

    def _input_blur(self, _event):
        self._has_focus = False
        self._sync_placeholder()
        self._draw_input()

    def _queue_resize(self, _event=None):
        if self._resize_job is None:
            self._resize_job = self.after_idle(self._resize_input)

    def _resize_input(self):
        self._resize_job = None
        lines = 1
        if self.composer.winfo_width() > 1:
            count = self.composer.count("1.0", "end-1c", "displaylines")
            lines += count[0] if count else 0
        # Text wraps at the button's left edge. Large pastes scroll inside
        # the editor once the pane's maximum composer height is reached.
        limit = 4 if self.detached else 6
        height = max(self.action.winfo_reqheight()+16, min(limit, max(2, lines))*self._line_height+24)
        if int(self.input_shell.cget("height")) != height:
            self.input_shell.configure(height=height)
            self.composer.see("insert")

    def destroy(self):
        for job in (self._resize_job, self._follow_job):
            if job is not None:
                self.after_cancel(job)
        super().destroy()

    def _follow_latest(self):
        # Recheck after Tk measures wrapped lines and the inline key canvas;
        # see("end") alone can leave the bottom half of a large chord clipped.
        if self._follow_job is not None:
            self.after_cancel(self._follow_job)
        def follow():
            self._follow_job = None
            self.log.yview("end")
        self.log.see("end")
        self._follow_job = self.after_idle(follow)

    def _scroll_changed(self, first, last):
        # Reserve a slim gutter even when hidden. Changing the text width
        # here would wrap a second time and push inline keys below the fold.
        self.scroll.set(first, last)
        if float(first) <= 0 and float(last) >= 1:
            self.scroll.place_forget()
        elif not self.scroll.winfo_manager():
            self.scroll.place(relx=1, rely=0, anchor="ne", width=8, relheight=1)

    @staticmethod
    def button(parent, text, cmd):
        return tk.Button(parent, text=text, command=cmd, relief="flat", bd=0, font=(FONT, 10),
                         fg=ACCENT, bg=SUBTLE, activebackground=TINT, activeforeground=INK,
                         padx=9, pady=5, cursor="hand2", wraplength=235)

    def _newline(self, _event):
        self.composer.insert("insert", "\n")
        return "break"

    def _enter(self, _event):
        self._change()
        if not self.app.turn_active and self.action.cget("state") == "normal":
            self.app.start_execution()
        return "break"

    def _change(self, _event=None):
        if not self._skip and self.composer.edit_modified():
            self.composer.edit_modified(False)
            self._queue_resize()
            value = self.composer.get("1.0", "end-1c")
            if self.app.execution_task.get() != value:
                self.app.execution_task.set(value)

    def sync_draft(self):
        value = self.app.execution_task.get()
        if self.composer.get("1.0", "end-1c") == value:
            return
        self._skip = True
        try:
            self.composer.delete("1.0", "end")
            self.composer.insert("1.0", value)
            self.composer.edit_modified(False)
            self._queue_resize()
            if not value:
                self.composer.edit_reset()
        finally:
            self._skip = False

    def _size_keys(self, event):
        follow = self.log.yview()[1] >= .99 or self._follow_job is not None
        self.keys.configure(width=max(1, event.width-2*self.log.winfo_pixels(self.log.cget("padx"))-2))
        if follow:
            self._follow_latest()

    def _scroll_from_keys(self, event):
        self.log.event_generate("<MouseWheel>", delta=event.delta)
        return "break"

    def show_keys(self, event):
        if not self._keys_inline:
            if not (event["keys"] or event["buttons"] or event.get("wheel")):
                return
            follow = self.log.yview()[1] >= .99 or self._follow_job is not None
            self.log.configure(state="normal")
            try:
                self.log.window_create("end-1c", window=self.keys, align="center")
                self._keys_inline = True
            finally:
                self.log.configure(state="disabled")
            if follow:
                self._follow_latest()
        self.keys.update_state(event)

    def hide_keys(self):
        self.keys.reset()
        if self._keys_inline:
            self.log.configure(state="normal")
            try:
                index = self.log.index(str(self.keys))
                # Detach before deleting the embedded character. Otherwise
                # Tk destroys the canvas, breaking the next user turn.
                self.log.window_configure(index, window="")
                self.log.delete(index)
                self._keys_inline = False
            finally:
                self.log.configure(state="disabled")

    def _line(self, msg):
        # Inserting the next intention *before* the same embedded window
        # carries a held chord forward without replaying its press animation.
        at = str(self.keys) if self._keys_inline else "end"
        kind = "user" if msg.user else "rule" if msg.kind in ("rule", "rule_question") else "assistant"
        label = msg.label
        if msg.user:
            # Bound bubble width by the narrowest supported pane, including
            # padding and the scrollbar, so resizing cannot split its caps.
            bubble_limit = 185 if self.detached else 216
            if ("\n" in msg.text or self._body_font.measure(msg.text) > bubble_limit
                    or msg.kind in ("grant", "once", "deny")):
                self.log.insert(at, label + "\n", kind)
                self.log.insert(at, msg.text + "\n", "request")
                return
            self.log.insert(at, " ", "mine")
            self.log.image_create(at, image=self._bubble_edges[0], align="center")
            self.log.insert(at, msg.text, ("mine", "bubble"))
            self.log.image_create(at, image=self._bubble_edges[1], align="center")
            self.log.insert(at, "\n", ())
        else:
            self.log.insert(at, " ", kind)
            self.log.image_create(at, image=self._brand, align="center", padx=2)
            label = " GuiPilot" + (f"  ·  {label}" if label != "GuiPilot" else "")
            self.log.insert(at, label + "\n", kind)
            self.log.insert(at, msg.text + "\n", "body")
        if msg.options:
            self.log.insert(at, " · ".join(msg.options) + "\n", "note")

    def populate(self):
        self.hide_keys()
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        if self.app.chat.messages:
            self.empty.place_forget()
        else:
            self.empty.place(relx=.5, rely=.46, anchor="center", relwidth=1)
        for msg in self.app.chat.messages:
            self._line(msg)
        self.log.configure(state="disabled")
        self.choices()
        self._follow_latest()

    def append(self, msg):
        if len(self.app.chat.messages) == 1:
            self.populate()
            return
        follow = self.log.yview()[1] >= .99
        if msg.kind != "intent":
            self.hide_keys()
        self.log.configure(state="normal")
        self._line(msg)
        self.log.configure(state="disabled")
        self.choices()
        if follow or msg.user:
            self._follow_latest()

    def choices(self):
        for child in self.choice_box.winfo_children():
            child.destroy()
        last = self.app.chat.last
        if not last or last.kind not in ("question", "rule_question"):
            return
        # A model choice only fills a draft. It cannot select or grant its own scope.
        if last.options:
            options = tk.Menubutton(self.choice_box, text="选择回复  ▾", font=self._small_font,
                                    bg=TINT, fg=ACCENT, padx=9, pady=5, relief="flat")
            menu = tk.Menu(options, tearoff=False, font=self._small_font)
            for value in last.options:
                menu.add_command(label=value[:42]+("…" if len(value)>42 else ""),
                                 command=lambda text=value: self.app.execution_task.set(text))
            options.configure(menu=menu)
            options.pack(side="left")
        if last.kind == "rule_question":
            tk.Label(self.choice_box, text="发送时确认范围", fg="#A34C13",
                     bg=SURFACE, font=self._small_font).pack(side="right")

    def open_list(self):
        self.app.pause_for_typing()
        if self.app.turn_active:
            self.app.execution_status.set("正在释放键鼠，请稍后打开会话")
            return
        root = self.winfo_toplevel()
        try:
            self.app._save_scene()
        except Exception as exc:
            messagebox.showerror("会话未保存", str(exc), parent=root)
            return
        win = tk.Toplevel(root)
        win.title("会话列表 · GuiPilot")
        win.transient(root)
        win.configure(bg=SURFACE)
        win.geometry("410x410")
        win.grab_set()
        rows = tk.Listbox(win, width=1, height=1, font=(FONT, 11), bg=SUBTLE, fg=INK,
                          bd=0, highlightthickness=0, selectbackground=TINT, selectforeground=ACCENT,
                          activestyle="none", exportselection=False)
        rows.pack(fill="both", expand=True, padx=12, pady=12)
        ids = []

        def refresh():
            ids.clear()
            rows.delete(0, "end")
            for uid, title in self.app.chat_store.listing():
                ids.append(uid)
                rows.insert("end", "  " + title)
                if uid == self.app.chat.uid:
                    rows.selection_set(len(ids)-1)
                    rows.see(len(ids)-1)

        def act(what):
            if not rows.curselection():
                return
            try:
                item = self.app.chat_store.load(ids[rows.curselection()[0]])
                if what == "open":
                    win.destroy()
                    self.app.show_conversation(item)
                elif what == "delete":
                    if messagebox.askyesno("删除会话", "删除「"+item.title+"」的本地文字和规则记录？",
                                           default="no", parent=win):
                        self.app.chat_store.delete(item)
                        if item.uid == self.app.chat.uid:
                            win.destroy()
                            self.app.new_conversation()
                        else:
                            refresh()
                else:
                    title = simpledialog.askstring("重命名会话", "会话名称", initialvalue=item.title, parent=win)
                    if title and title.strip():
                        item.title = title.strip()[:100]
                        self.app.chat_store.save(item)
                        if item.uid == self.app.chat.uid:
                            self.app.chat = item
                            self.app.chat_title.set(item.title)
                        refresh()
            except Exception as exc:
                messagebox.showerror("会话操作失败", str(exc), parent=root)
        rows.bind("<Double-Button-1>", lambda _: act("open"))
        rows.bind("<Return>", lambda _: act("open"))
        footer = tk.Frame(win, bg=SURFACE)
        footer.pack(fill="x", padx=12, pady=(0, 12))
        for text, action in (("打开", "open"), ("重命名", "rename"), ("删除", "delete")):
            self.button(footer, text, lambda op=action: act(op)).pack(side="left", padx=(0, 8))
        self.button(footer, "关闭", win.destroy).pack(side="right")
        refresh()
