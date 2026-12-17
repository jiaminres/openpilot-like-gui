"""Prediction-window inspector, alongside the original timeline editor."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from guipilot.config_defaults import resolve_gui_path
from guipilot.window_policy import PREDICTION_WINDOWS_MS, validate_prediction_window
from .aurora import set_panel_heading
from .desktop_widgets import RoundedDropdown
from .theme import ACCENT, ACCENT_HOVER, BORDER, CANVAS, FONT, INK, MUTED, SUBTLE, SURFACE, TEAL, TEXT
from .window_review import describe_actions, load_window_review, save_window_annotation, window_clock


def _preview(root, relative, width, height):
    if not relative:
        raise ValueError("没有可用的操作前截图")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("画面路径超出素材目录")
    with Image.open(path) as source:
        source.thumbnail((width, height), Image.Resampling.LANCZOS)
        return source.convert("RGB")


_NIGHT = "#101C34"
_KNOWN = "#07695F"
_KNOWN_BG = "#E6F7F2"
_TARGET = "#4337AC"
_TARGET_BG = "#EFEEFF"
_WARN = "#99500B"
_WARN_BG = "#FFF3DF"


def _label(parent, text="", *, color=TEXT, bold=False, size=10):
    return tk.Label(parent, text=text, anchor="w", bg=parent.cget("background"), fg=color,
                    font=(FONT, size, "bold" if bold else "normal"), bd=0, padx=0, pady=0)


class _CodeStrip:
    """One read-only view of the real BPE spelling, including leading spaces."""

    def __init__(self, app, parent, column, heading, ink, tint):
        height = max(66, parent.winfo_pixels("28p")+20)
        shell, card = app._rounded_container(parent, height=height, fill=tint, bg=SURFACE, border=tint,
                                              radius=10, pad=7)
        shell.grid(row=0, column=column, sticky="ew", padx=(0, 4) if not column else (4, 0))
        title = tk.Frame(card, bg=tint)
        title.pack(fill="x")
        self.heading = _label(title, heading, color=ink, bold=True, size=9)
        self.heading.pack(side="left", padx=3)
        self.button = tk.Label(title, text="复制", relief="flat", cursor="hand2", takefocus=True,
                               bg=tint, fg=ink, disabledforeground=MUTED, bd=0, highlightthickness=1,
                               highlightbackground=tint, highlightcolor=ink, font=(FONT, 9), padx=4, pady=0)
        self.button.pack(side="right")
        self.expand = tk.Label(title, text="展开", cursor="hand2", bg=tint, fg=ink, bd=0,
                               takefocus=True, highlightthickness=1, highlightbackground=tint,
                               highlightcolor=ink, font=(FONT, 9), padx=4, pady=0)
        self.expand.pack(side="right")
        self._detail = None
        for sequence in ("<Button-1>", "<Return>", "<space>"):
            self.expand.bind(sequence, lambda _e: self.show_detail())
        for sequence in ("<Button-1>", "<Return>", "<space>"):
            self.button.bind(sequence, lambda _e: self.copy())
        self.button.bind("<Destroy>", lambda _e: self._cancel_reset())
        self.value = tk.StringVar(master=parent)
        self.entry = tk.Entry(card, textvariable=self.value, state="readonly", readonlybackground=tint,
                              foreground=ink, font=("Consolas", 11, "bold"), relief="flat", bd=0,
                              exportselection=False, selectbackground=ink, selectforeground=SURFACE,
                              highlightthickness=0, width=1)
        self.entry.pack(fill="x", expand=True, padx=3)
        self.entry.bind("<MouseWheel>", self._scroll)
        self.entry.bind("<Control-a>", self._select_all)
        self.entry.bind("<Double-Button-1>", lambda _e: self.show_detail())
        self._reset = None
        self.ink, self.text = ink, ""

    def _select_all(self, _event):
        self.entry.selection_range(0, "end")
        return "break"

    def _scroll(self, event):
        self.entry.xview_scroll(-4 if event.delta > 0 else 4, "units")
        return "break"

    def set(self, text, placeholder):
        self._cancel_reset()
        if self._detail is not None and self._detail.winfo_exists():
            self._detail.destroy()
        self.text = text
        self.expand.configure(state="normal" if text else "disabled", takefocus=bool(text),
                              cursor="hand2" if text else "arrow")
        self.value.set(text or placeholder)
        self.entry.configure(fg=self.ink if text else MUTED, takefocus=bool(text),
                             font=("Consolas", 11, "bold") if text else (FONT, 9))
        self.entry.xview_moveto(0)
        self.entry.selection_clear()
        self.button.configure(text="复制", state="normal" if text else "disabled", takefocus=bool(text),
                              cursor="hand2" if text else "arrow")

    def show_detail(self):
        if not self.text:
            return "break"
        if self._detail is not None and self._detail.winfo_exists():
            self._detail.lift()
            return "break"
        owner = self.entry.winfo_toplevel()
        popup = self._detail = tk.Toplevel(owner, bg=SURFACE)
        popup.title(self.heading.cget("text"))
        popup.transient(owner)
        popup.bind("<Escape>", lambda _e: popup.destroy())
        popup.withdraw()
        field = tk.Text(popup, wrap="char", bg=self.entry.cget("readonlybackground"), fg=self.ink,
                        font=("Consolas", 12), padx=14, pady=12, spacing3=5, bd=0, relief="flat")
        scrollbar = ttk.Scrollbar(popup, command=field.yview)
        field.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        field.pack(fill="both", expand=True)
        field.insert("1.0", self.text)
        field.configure(state="disabled")
        from tkinter.font import Font
        font = Font(root=popup, font=field.cget("font"))
        width = min(640, max(340, font.measure(self.text) + 56), owner.winfo_width() - 30)
        lines = 1 + font.measure(self.text) // max(1, width - 56)
        height = min(310, max(76, 33 + lines * (font.metrics("linespace") + 5)))
        left = owner.winfo_rootx() + (owner.winfo_width() - width)//2
        top = owner.winfo_rooty() + (owner.winfo_height() - height)//2
        popup.geometry(f"{width}x{height}+{left}+{top}")
        popup.deiconify()
        field.focus_set()
        return "break"

    def copy(self):
        if not self.text:
            return
        self.entry.clipboard_clear()
        self.entry.clipboard_append(self.text)
        self.button.configure(text="已复制")
        self._cancel_reset()
        self._reset = self.button.after(1200, self._copied)

    def _cancel_reset(self):
        if self._reset is not None:
            self.button.after_cancel(self._reset)
            self._reset = None

    def _copied(self):
        self._reset = None
        self.button.configure(text="复制")


class WindowReviewPanel:
    """Tk widgets live on the UI thread. Workers publish via the app callback queue."""

    def __init__(self, app):
        self.app = app
        self.notice = tk.StringVar(master=app.root, value="请选择要标注的录制素材")
        self.active = True
        self._closed = False
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="window-review")
        self._loading = self._saving = self._reading = None
        self._resize = self._photo = self._displayed = None
        self._message = ""
        self._overview = None
        self._requested_window = None
        self.doc = None
        self.index = 0
        self.width = app.recording_prediction_window_ms
        self._restoring_width = False
        self._position = tk.StringVar(master=app.root, value="1")
        tab = app.review_tab
        bar = tk.Frame(tab, bg=CANVAS)
        bar.pack(fill="x", padx=20, pady=(14, 0))
        self.windows_button = self._button(bar, "操作组", lambda: self.switch(True))
        self.source_button = self._button(bar, "原始素材", lambda: self.switch(False))
        self.windows_button.pack(side="left", padx=(0, 6))
        self.source_button.pack(side="left")
        self.toolbar = tk.Frame(bar, bg=CANVAS)
        self.toolbar.pack(side="left", fill="x", expand=True, padx=(18, 0))
        load = self._button(self.toolbar, "载入", self.load)
        load.configure(background=ACCENT, activebackground=ACCENT_HOVER, foreground=SURFACE,
                       activeforeground=SURFACE, highlightbackground=ACCENT)
        load.pack(side="right")
        self._button(self.toolbar, "选择目录", app.choose_session_dir).pack(side="right", padx=6)
        _label(self.toolbar, "密集操作合并 · ms", color=MUTED).pack(side="left")
        self.dropdown = RoundedDropdown(self.toolbar, self.width, choices=tuple(map(str, PREDICTION_WINDOWS_MS)))
        self.dropdown.pack(side="left", padx=(6, 18))
        app._record_entry(self.toolbar, app.session_dir, path_field=True).pack(side="left", fill="x", expand=True)
        self.legacy = tk.Frame(tab, bg=CANVAS)
        self.body = tk.Frame(tab, bg=CANVAS)
        self.body.pack(fill="both", expand=True, padx=20, pady=14)
        self._style_tabs()
        self._build()
        self._width_trace = self.width.trace_add("write", self._width_changed)
        self._path_trace = app.session_dir.trace_add("write", self._path_changed)
        self.body.bind("<Unmap>", self._unmap)
        self.body.bind("<Map>", lambda _event: self.activate())
        self.body.bind("<Destroy>", self._destroy)
        self._empty("等待载入素材")

    def _button(self, parent, label, command, primary=False):
        return self.app.record_button(parent, label, command, primary=primary)

    def _style_tabs(self):
        for widget, selected in ((self.windows_button, self.active), (self.source_button, not self.active)):
            widget.configure(background=ACCENT if selected else SURFACE,
                             foreground=SURFACE if selected else MUTED,
                             activebackground=ACCENT_HOVER if selected else _TARGET_BG,
                             activeforeground=SURFACE if selected else ACCENT,
                             highlightbackground=ACCENT if selected else BORDER)

    def _build(self):
        shell, side = self.app._rounded_container(self.body, width=424, pad=16)
        shell.pack(side="right", fill="y", padx=(14, 0))
        shell, stage = self.app._rounded_container(self.body, pad=16)
        shell.pack(side="left", fill="both", expand=True)
        header = tk.Frame(stage, bg=SURFACE)
        header.pack(fill="x")
        set_panel_heading(header, "观测画面", "monitor").pack(side="left")
        self.age = _label(header, color=MUTED, size=9)
        self.age.pack(side="right")
        self.clock = _label(stage, color=TEXT, size=9)
        self.clock.pack(fill="x", pady=(6, 8))
        controls = tk.Frame(stage, bg=SURFACE)
        controls.pack(side="bottom", fill="x", pady=(6, 0))
        self.back = self._button(controls, "←  上一组", lambda: self.move(-1))
        self.back.pack(side="left")
        self.forward = self._button(controls, "下一组  →", lambda: self.move(1))
        self.forward.pack(side="left", padx=6)
        self.count = _label(controls, color=INK, bold=True)
        self.count.pack(side="left", padx=6)
        self.jump = self._button(controls, "跳转", self._jump)
        self.jump.pack(side="right")
        seek = self.app._record_entry(controls, self._position)
        seek.configure(width=80)
        seek.pack(side="right", padx=6)
        seek.entry.bind("<Return>", self._jump)
        self.track = tk.Canvas(stage, height=35, bg=SURFACE, highlightthickness=0, cursor="hand2")
        self.track.pack(side="bottom", fill="x", pady=(5, 0))
        self.track.bind("<Configure>", lambda _e: self._timeline())
        self.track.bind("<Button-1>", self._seek)
        self.track.bind("<Motion>", self._hover_timeline)
        self.track.bind("<Leave>", lambda _: self.track.delete("hover"))
        codes = tk.Frame(stage, bg=SURFACE)
        codes.pack(fill="x", side="bottom", pady=(10, 0))
        codes.columnconfigure((0, 1), weight=1, uniform="short-code")
        self.prefix = _CodeStrip(self.app, codes, 0, "已知前缀 · 不计损失", _KNOWN, _KNOWN_BG)
        self.target = _CodeStrip(self.app, codes, 1, "预测输出 · 训练目标", _TARGET, _TARGET_BG)
        self.canvas = tk.Canvas(stage, bg=_NIGHT, highlightthickness=0, bd=0, takefocus=True)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._schedule_preview)
        self.canvas.bind("<Destroy>", lambda _e: self._cancel_preview())
        self.canvas.bind("<Button-1>", lambda _e: self.canvas.focus_set())

        heading = tk.Frame(side, bg=SURFACE)
        heading.pack(fill="x")
        set_panel_heading(heading, "操作组标注", "review").pack(side="left")
        self.status = _label(heading, color=MUTED, size=9)
        self.status.pack(side="right")
        self.reason = _label(side, color=TEAL)
        self.reason.configure(padx=10, pady=6, wraplength=365, justify="left", font=(FONT, 9, "bold"))
        self.reason.pack(fill="x", pady=(10, 6))
        actions = tk.Frame(side, bg=SURFACE)
        actions.pack(fill="x", side="bottom", pady=(10, 0))
        self.save = self._button(actions, "保存标注", self._save)
        self.save.configure(background=ACCENT, activebackground=ACCENT_HOVER, foreground=SURFACE,
                            activeforeground=SURFACE, highlightbackground=ACCENT, width=120)
        self.save.pack(side="right")
        self.toggle = self._button(actions, "排除训练", lambda: self._save(toggle=True))
        self.toggle.configure(width=100, background=_WARN_BG, foreground=_WARN,
                              activebackground="#FFE6BB", activeforeground=_WARN, highlightbackground="#F4D5A2")
        self.toggle.pack(side="left")
        self.reset = self._button(actions, "沿用原标注", lambda: self._save(reset=True))
        self.reset.pack(side="left", padx=6)
        self.intent = self._field(side, "意图备注", "仅作标注")
        self.task = self._field(side, "任务指令", "Ctrl + S 保存")
        tk.Frame(side, bg=BORDER, height=1).pack(side="bottom", fill="x", pady=(9, 1))
        details = tk.Frame(side, bg=SURFACE)
        details.pack(fill="both", expand=True)
        scroll = ttk.Scrollbar(details)
        scroll.pack(side="right", fill="y")
        self.details = tk.Text(details, wrap="char", width=1, height=2, relief="flat", borderwidth=0,
                               font=(FONT, 10), fg=TEXT, bg=SURFACE, spacing2=3, spacing3=3,
                               yscrollcommand=scroll.set, takefocus=False, padx=2, highlightthickness=0)
        self.details.pack(fill="both", expand=True)
        self.details.tag_configure("heading", font=(FONT, 10, "bold"), foreground=INK, spacing1=6)
        self.details.tag_configure("predicted", foreground=_TARGET)
        self.details.tag_configure("known", foreground=_KNOWN)
        self.details.tag_configure("time", foreground=MUTED, font=("Consolas", 10))
        self.details.tag_configure("hint", foreground=MUTED, font=(FONT, 9))
        self.details.tag_configure("warning", foreground=_WARN, font=(FONT, 9))
        scroll.configure(command=self.details.yview)

    def _field(self, side, name, hint):
        field = tk.Text(side, height=2, width=1, padx=7, pady=5, wrap="char", bg=SUBTLE, fg=INK,
                        highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT,
                        relief="flat", font=(FONT, 10), undo=True)
        field.pack(side="bottom", fill="x")
        row = tk.Frame(side, bg=SURFACE)
        row.pack(side="bottom", fill="x", pady=(8, 5))
        _label(row, name, color=INK, bold=True).pack(side="left")
        _label(row, hint, color=MUTED, size=9).pack(side="right")
        field.bind("<Control-s>", self._key_save)
        field.bind("<<Modified>>", lambda _event: self._dirty(field))
        return field

    def _key_save(self, _event):
        self._save()
        return "break"

    def _dirty(self, field):
        if field.edit_modified():
            field.edit_modified(False)
            if self.can_navigate and not self.doc.read_only and self._same_source():
                edited = self._fields() != self._original
                self.status.configure(text="有未保存的修改" if edited else self._saved_status(),
                                      fg=_WARN if edited else MUTED)

    def _saved_status(self):
        return "只读" if self.doc.read_only else "独立标注" if self.doc.annotation(self.index) else "沿用素材"

    @property
    def can_navigate(self):
        return bool(self.active and self.doc and self.doc.rows and not self._loading and not self._saving)

    def _same_source(self):
        return bool(self.doc and self.app.session_dir.get().strip()
                    and self.doc.root == resolve_gui_path(self.app.session_dir.get())
                    and self.width.get() == str(self.doc.window_ms))

    def _path_changed(self, *_):
        if self.active and self.doc:
            self._controls()
            if not self._same_source():
                self.status.configure(text="目录已更改 · 请载入")

    def _width_changed(self, *_):
        if (not self._restoring_width and self.active and self.app.current_page == "review"
                and (self.doc or self._loading)):
            self.load()

    def activate(self):
        if not self.active or self._closed or self._loading or self._saving:
            return
        if self.app.initial_review_load_pending:
            self.app.initial_review_load_pending = False
            self.load()
        elif (getattr(self.app, "review_state", None) is not None
              and self.app.review_state.session_dir == resolve_gui_path(self.app.session_dir.get())
              and (not self.doc or self.doc.root != self.app.review_state.session_dir)):
            # A finished recording may already have loaded the raw quality report.
            self.load()
        elif self.doc:
            if self.width.get() != str(self.doc.window_ms):
                self.load()
            else:
                self._schedule_preview()

    def switch(self, windows, *, reuse_loaded=False):
        if windows == self.active or self._saving or not self._leave_ok():
            return
        self.active = windows
        if hasattr(self.app, "_bind_page_status"):
            self.app._bind_page_status()
        self._style_tabs()
        if windows:
            self.app.suspend_review_visual_work()
            if self.app.review_load_cancel_event is not None:
                self.app.review_load_cancel_event.set()
            self.app.review_load_generation += 1
            self.app.review_load_pending_dir = None
            self.legacy.pack_forget()
            self.toolbar.pack(side="left", fill="x", expand=True, padx=(18, 0))
            self.body.pack(fill="both", expand=True, padx=20, pady=14)
            if self.app.review_state or self.doc:
                self.load()
        else:
            self._cancel("_loading")
            self.toolbar.pack_forget()
            self.body.pack_forget()
            self.legacy.pack(fill="both", expand=True)
            if not reuse_loaded and (self.doc or self.app.review_state):
                if self.doc and self.doc.rows:
                    self.app.selected_step = self.doc.rows[self.index].source_step
                self.app.load_session(preserve_step=True, force=True)

    def _cancel(self, name):
        job = getattr(self, name)
        if job is not None:
            setattr(self, name, None)
            job.cancel()

    def _cancel_preview(self):
        self._cancel("_reading")
        if self._resize is not None:
            self.canvas.after_cancel(self._resize)
            self._resize = None

    def _unmap(self, _event):
        self._cancel_preview()
        if self._photo is not None:
            self._photo = None
            self.canvas.delete("all")

    def _destroy(self, _event):
        self._closed = True
        self.width.trace_remove("write", self._width_trace)
        self.app.session_dir.trace_remove("write", self._path_trace)
        self._cancel("_loading")
        self._cancel("_reading")
        # Never cancel a save already accepted by the user.
        self._workers.shutdown(wait=False)

    def _submit(self, name, run, done):
        self._cancel(name)
        job = self._workers.submit(run)
        setattr(self, name, job)

        def publish():
            if self._closed or getattr(self, name) is not job:
                return
            setattr(self, name, None)
            error = job.exception()
            if error:
                if name == "_reading":
                    self._placeholder("画面读取失败 · " + str(error))
                    return
                self._controls()
                self.status.configure(text="载入失败" if name == "_loading" else "保存失败")
                messagebox.showerror("操作组标注", str(error), parent=self.app.root)
                return
            done(job.result())
        job.add_done_callback(lambda _: self.app._post_ui_callback(publish))

    def open_window(self, root, identity):
        if self._saving or root != resolve_gui_path(self.app.session_dir.get()):
            return
        # load() owns the only unsaved-edits prompt. A cancelled jump must
        # never silently take effect during a later manual reload.
        self._requested_window = (root, self.width.get(), identity)
        if not self.active:
            self.switch(True)
        if not self.active:
            self._requested_window = None
            return
        self.app.switch_page("review")
        if self._requested_window and not self._loading:
            self.load()

    def load(self):
        if self._saving:
            return
        target, self._requested_window = self._requested_window, None
        if not self._leave_ok():
            if self.doc and self.width.get() != str(self.doc.window_ms):
                self._restoring_width = True
                try:
                    self.width.set(str(self.doc.window_ms))
                finally:
                    self._restoring_width = False
            return
        if not self.app.session_dir.get().strip():
            self.notice.set("请先选择录制目录")
            return
        with self.app.steps_write_lock:
            if self.app.steps_write_running or self.app.pending_step_replacements:
                self.notice.set("素材修改正在保存，请稍后载入")
                return
        root = resolve_gui_path(self.app.session_dir.get())
        width = validate_prediction_window(int(self.width.get()))
        old = self.doc
        old_time = old.rows[self.index].observation_us if old and old.rows and old.root == root else 0
        self.doc = None
        self._empty("正在整理操作组…")

        def loaded(doc):
            if root != resolve_gui_path(self.app.session_dir.get()) or str(width) != self.width.get():
                self._empty("目录或时长已变更，请重新载入")
                return
            self.doc = doc
            if not doc.rows:
                self._empty("当前素材没有可标注的操作组")
                return
            self.index = min(range(len(doc.rows)), key=lambda i: abs(doc.rows[i].observation_us-old_time))
            requested, self._requested_window = self._requested_window or target, None
            if requested and requested[:2] == (root, str(width)):
                match = next((i for i, row in enumerate(doc.rows) if row.window_id == requested[2]), None)
                if match is None:
                    self._empty("素材已变化，请返回录制页重新检查")
                    return
                self.index = match
            self._show()
            if self.app.current_page == "review":
                self.notice.set(f"{len(doc.rows):,} 个操作组  |  密集操作合并 {width} ms  |  {root}")
        self._submit("_loading", lambda: load_window_review(root, width), loaded)

    def _fields(self):
        return tuple(field.get("1.0", "end-1c").strip() for field in (self.task, self.intent))

    def _leave_ok(self):
        if not self.can_navigate or self._fields() == self._original:
            return True
        return messagebox.askyesno("未保存的标注", "放弃当前操作组尚未保存的修改？", parent=self.app.root)

    def _save(self, *, toggle=False, reset=False):
        if not self.can_navigate or self.doc.read_only or not self._same_source():
            return
        doc, index = self.doc, self.index
        patch = dict(doc.annotation(index))
        if reset:
            if not messagebox.askyesno("沿用原标注", "清除本组的任务、意图和训练覆盖？", parent=self.app.root):
                return
            patch = {}
        else:
            for name, field, original in zip(("task", "intent"), self._fields(), self._original):
                if field != original:
                    patch[name] = field
            if toggle:
                patch["mode"] = "include" if patch.get("mode") == "exclude" else "exclude"
        if patch == doc.annotation(index):
            self.notice.set("当前操作组没有未保存的改动")
            return

        def saved(result):
            self.doc = result
            quality = getattr(self.app, "quality_panel", None)
            if quality and quality.directory == result.root:
                quality.invalidate_training_review()
            self._show()
            self.notice.set(f"第 {index + 1} 组标注已保存")
            if self.width.get() != str(result.window_ms):
                self.load()

        self._submit("_saving", lambda: save_window_annotation(doc, index, patch), saved)
        self._controls()
        self.status.configure(text="正在保存…")

    def move(self, delta, *, changed_only=False):
        if not self.can_navigate:
            return
        index = self.index + delta
        while 0 <= index < len(self.doc.rows):
            if not changed_only or self.doc.rows[index].target_changes:
                self._select(index)
                return
            index += delta

    def _select(self, index):
        if self.can_navigate and 0 <= index < len(self.doc.rows) and self._leave_ok():
            self.index = index
            self._show()
            self.canvas.focus_set()

    def _seek(self, event):
        if self.can_navigate:
            self._select(self._seek_index(event.x))

    def _seek_index(self, x):
        ratio = (x-9) / max(1, self.track.winfo_width()-18)
        return round(min(1., max(0., ratio)) * (len(self.doc.rows)-1))

    def _hover_timeline(self, event):
        if not self.can_navigate:
            return
        self.track.delete("hover")
        index = self._seek_index(event.x)
        row = self.doc.row(index)
        width = self.track.winfo_width()
        x = max(9, min(width - 9, event.x))
        status = "排除" if not row.loss_enabled else "已标注" if self.doc.annotation(index) else ""
        text = f"{index+1:,}  ·  {window_clock(row.target_start_us)}" + (f"  {status}" if status else "")
        self.track.create_line(x, 4, x, 31, width=1, fill=_TARGET, tags="hover")
        caption = self.track.create_text(x, 17, text=text, font=(FONT, 9), fill=SURFACE, tags="hover")
        x0, _, x1, _ = self.track.bbox(caption)
        self.track.move(caption, max(0, 6-x0) + min(0, width-6-x1), 0)
        x0, y0, x1, y1 = self.track.bbox(caption)
        wrap = self.track.create_rectangle(x0-5, y0-2, x1+5, y1+2, fill=_NIGHT, outline="", tags="hover")
        self.track.tag_lower(wrap, caption)

    def _jump(self, _event=None):
        try:
            index = int(self._position.get())-1
        except ValueError:
            self.notice.set("请输入操作组序号")
        else:
            if self.can_navigate and 0 <= index < len(self.doc.rows):
                self._select(index)
            elif self.can_navigate:
                self.notice.set(f"操作组序号范围：1 – {len(self.doc.rows)}")
        self._position.set(str(self.index + 1))

    def _controls(self):
        ready = self.can_navigate
        editable = ready and not self.doc.read_only and self._same_source()
        for control, enabled in ((self.back, ready and self.index > 0),
                                 (self.forward, ready and self.index+1 < len(self.doc.rows)),
                                 (self.jump, ready), (self.save, editable),
                                 (self.reset, editable and self.doc.annotation(self.index)),
                                 (self.toggle, editable and self.doc.rows[self.index].loss_enabled),
                                 (self.task, editable), (self.intent, editable)):
            control.configure(state="normal" if enabled else "disabled")

    def _texts(self, task, intent, sections):
        self._original = task.strip(), intent.strip()
        for field, value in ((self.task, task), (self.intent, intent)):
            field.configure(state="normal")
            field.delete("1.0", "end")
            field.insert("1.0", value)
            field.edit_reset()
            field.edit_modified(False)
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        for title, text, tag in sections:
            self.details.insert("end", title + "\n", ("heading", tag))
            for line in text.splitlines():
                if line.startswith("+") and "    " in line:
                    stamp, action = line.split("    ", 1)
                    self.details.insert("end", stamp.rjust(8) + "  ", "time")
                    self.details.insert("end", action + "\n")
                elif line.startswith("编码 "):
                    self.details.insert("end", line + "\n", "warning")
                else:
                    self.details.insert("end", line + "\n", "hint" if tag == "hint" else "")
        self.details.yview_moveto(0)
        self.details.configure(state="disabled")
        self._controls()

    def _empty(self, message):
        self._cancel("_reading")
        self.clock.configure(text="观测  --:--.---       操作  --:--.---   —   --:--.---")
        self.age.configure(text="图龄  —")
        self.reason.configure(text="等待选择操作组", bg=SUBTLE, fg=MUTED)
        self.status.configure(text="未载入", fg=MUTED)
        self.count.configure(text="—  /  —")
        self._position.set("")
        self.prefix.set("", "暂无前缀")
        self.target.set("", "暂无输出")
        self._texts("", "", (("操作释义", "载入后可核对每个动作的发生时间和持续时长。", "hint"),))
        self._timeline()
        self._placeholder(message)

    def _show(self):
        row = self.doc.row(self.index)
        self._position.set(str(self.index + 1))
        self.count.configure(text=f"{self.index+1:,} / {len(self.doc.rows):,}")
        self.clock.configure(text=f"观测  {window_clock(row.observation_us)}      "
                             f"操作  {window_clock(row.target_start_us)} — {window_clock(row.target_end_us)}")
        age = f"{row.image_age_us/1000:,.1f} ms" if row.image_age_us is not None else "未知"
        self.age.configure(text=f"第 {row.recording_segment_index+1} 段    ·    图龄 {age}")
        self.status.configure(text=self._saved_status(), fg=_WARN if self.doc.read_only else MUTED)
        self.reason.configure(text=("跳过训练  ·  " + row.skip_reason) if row.skip_reason else (
                                  "参与训练  ·  新历史起点" if row.history_break else "参与训练"),
                              fg=_WARN if row.skip_reason else _KNOWN, bg=_WARN_BG if row.skip_reason else _KNOWN_BG)
        excluded = self.doc.annotation(self.index).get("mode") == "exclude"
        self.toggle.configure(text="恢复训练" if excluded else "排除训练",
                              background=_KNOWN_BG if excluded else _WARN_BG, foreground=_KNOWN if excluded else _WARN,
                              activebackground="#D2F3E9" if excluded else "#FFE6BB",
                              activeforeground=_KNOWN if excluded else _WARN,
                              highlightbackground="#ABDECB" if excluded else "#F4D5A2")
        lead = f"{row.actual_lead_us/1000:.3f}".rstrip("0").rstrip(".")
        warmup = "预热中 · " if row.warmup else ""
        self.prefix.set(row.prefix_text, "无已知前缀")
        self.target.set(row.target_text, "无可用目标")
        self._texts(row.task_text, row.intention_text or "", (
            (f"预测动作释义  ·  {row.duration_ms:,} ms  ·  {len(row.target_ids)} 词元", describe_actions(row), "predicted"),
            (f"已排队  ·  {warmup}{lead} ms  ·  {len(row.prefix_ids)} 词元不计损失", row.queued_text, "known"),
            ("起点状态  ·  供人工核对", row.initial_state_text, ""),
        ))
        self._timeline()
        # Adjacent decisions can share a real observation. A metadata save
        # or another label for that frame needn't blank and reload the image.
        if self._photo is None or self._displayed != (self.doc.root, row.image_path):
            self._placeholder("读取画面…")
            self._schedule_preview()

    def _timeline(self):
        track = self.track
        width = max(1, track.winfo_width()-18)
        loaded = bool(self.doc and self.doc.rows)
        key = (id(self.doc), width)
        if self._overview != key:
            self._overview = key
            track.delete("all")
            track.configure(cursor="hand2" if loaded else "arrow")
            track.create_line(9, 19, width+9, 19, width=5, fill=BORDER, capstyle="round")
            ticks = max(1, min(48, width//14))
            for i in range(ticks+1):
                x = 9 + width*i/ticks
                track.create_line(x, 11 if i % 4 else 6, x, 13, fill=BORDER)
            if loaded:
                # Aggregate dense sessions per display column. Only a new
                # session, a committed edit or a resize rebuilds this layer.
                marks = {}
                edits = self.doc.session.get("window_annotations", {})
                for i, row in enumerate(self.doc.rows):
                    edit = edits.get(row.window_id)
                    if row.loss_enabled and not edit:
                        continue
                    x = 9 + round(width*i/max(1, len(self.doc.rows)-1))
                    if not row.loss_enabled or (edit and edit.get("mode") == "exclude"):
                        marks[x] = "#DA8722"
                    else:
                        marks.setdefault(x, TEAL)
                for x, color in marks.items():
                    track.create_line(x, 25, x, 30, width=2, fill=color)
        track.delete("cursor")
        track.delete("hover")
        if loaded:
            x = 9 + width*self.index/max(1, len(self.doc.rows)-1)
            track.create_line(9, 19, x, 19, width=5, fill=ACCENT, capstyle="round", tags="cursor")
            track.create_oval(x-7, 12, x+7, 26, outline=ACCENT, width=2, fill=SURFACE, tags="cursor")
            track.create_oval(x-3, 16, x+3, 22, outline="", fill=ACCENT, tags="cursor")

    def _placeholder(self, message):
        canvas = self.canvas
        canvas.delete("all")
        self._photo = None
        self._message = message
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if min(width, height) < 40:
            return
        x, y = width//2, height//2
        if message == "读取画面…":
            canvas.create_text(x, y, text=message, fill="#C6D3EF", font=(FONT, 10))
            return
        # A quiet, deliberately abstract viewfinder. Never show invented
        # game pixels or retain the previous screenshot under new labels.
        for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            a, b = x + sx*(x-17), y + sy*(y-17)
            canvas.create_line(a-16*sx, b, a, b, a, b-16*sy, width=2, fill="#314360")
        if height > 168:
            cy = y-35
            canvas.create_oval(x-37, cy-37, x+37, cy+37, fill="#192C49", outline="#284567")
            canvas.create_rectangle(x-18, cy-12, x+18, cy+12, outline="#B3BBFF", width=2)
            canvas.create_line(x-13, cy+7, x-4, cy-3, x+2, cy+3, x+7, cy-1, x+13, cy+7,
                               width=2, fill="#7EE3D4")
            canvas.create_oval(x+6, cy-8, x+10, cy-4, fill="#BDD3FF", outline="")
            y += 26
        canvas.create_text(x, y, text=message, fill="#EDF3FF", font=(FONT, 12, "bold"),
                           justify="center", width=max(120, width-55))
        if message == "等待载入素材" and height > 168:
            canvas.create_text(x, y+31, text="在上方选择录制目录，点击「载入」", fill="#A9BBD5", font=(FONT, 10))

    def _schedule_preview(self, _event=None):
        self._cancel_preview()
        if self._photo is None and self._message:
            self._placeholder(self._message)
        if self.active and self.doc and self.doc.rows and self.canvas.winfo_ismapped():
            self._resize = self.canvas.after(50, self._read_image)

    def _read_image(self):
        self._resize = None
        if not self.active or not self.doc or not self.doc.rows or not self.canvas.winfo_ismapped():
            return
        root, path = self.doc.root, self.doc.rows[self.index].image_path
        if not path:
            self._placeholder("没有可用的操作前画面")
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()

        def display(image):
            self._photo = ImageTk.PhotoImage(image, master=self.canvas)
            self._displayed = (root, path)
            self.canvas.delete("all")
            self.canvas.create_image(width/2, height/2, image=self._photo)
        self._submit("_reading", lambda: _preview(root, path, width, height), display)
