"""Training groups and replay on the original recording timeline."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import replace
from threading import Event
import time
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from guipilot.config_defaults import resolve_gui_path
from guipilot.window_policy import PREDICTION_WINDOWS_MS, validate_prediction_window
from guipilot.supervision_scope import MOUSE_COORDINATES_ONLY
from .desktop_widgets import RoundedDropdown
from .window_replay import WindowReplay
from .theme import ACCENT, FONT, INK, MUTED, SUBTLE, SURFACE, TEAL, TEXT
from .task_plan_dialog import TaskPlanDialog
from .window_review import (
    load_window_review, save_task_boundaries, save_task_plan, save_supervision_ranges, window_clock,
)
from .review_timeline import ReviewTimeline, SILENT_BG, SILENT_INK, boundary_at
from .history_pages import clock_label, history_pages, removal_blocker, step_bounds
from .review_steps import review_source_is_locked, review_nearest_step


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
_START = "#C35412"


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
    """One training projection attached to the raw gallery, player and inspector."""

    def __init__(self, app):
        self.app = app
        self.width = app.recording_prediction_window_ms
        self.doc = self.index = self.replay = None
        self.timeline = None
        self._requested_window = self._pin = None
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="review-plan")
        self._loading = self._saving = self._audit = None
        self._thumbnails = None
        self._audit_cancel = None
        self._closed = self._view_model = False
        self._show_action_hint = False
        self._timer = None
        self._time = 0
        self._shown = self._last_state = None
        self._codes_open = False
        self._traces = []
        self._compact = {}
        self._prefixes = {}
        self._marker_hits = {}
        self._marker_key = None
        self._silent_runs = []
        self.pages = ()
        self.page = None
        self._page_root = None
        self._page_choices = {}
        self._removing = False

    def _btn(self, parent, text, cmd, *, primary=False, width=None):
        b = self.app.record_button(parent, text, cmd, primary=primary)
        if width:
            b.configure(width=width, height=30)
        return b

    def build_history_picker(self, parent):
        bar = tk.Frame(parent, bg=parent.cget("background"))
        bar.pack(side="left", padx=(0, 10))
        self.page_label = tk.StringVar(parent, "全部录制")
        self.page_picker = RoundedDropdown(bar, self.page_label, choices=("全部录制",),
                                           command=self._pick_page)
        self.page_picker.configure(width=225, height=33)
        self.page_picker.pack(side="left")
        self.delete_page = self._btn(bar, "删除此段", self.confirm_delete, width=86)
        self.delete_page.configure(height=33, background="#FFF4F5", activebackground="#FFE8EC",
                                   foreground="#AA2848", activeforeground="#9F153A",
                                   highlightbackground="#F3C5CF", state="disabled")
        self.delete_page.pack(side="left", padx=(6, 0))

    @property
    def visible_groups(self):
        if not self.doc:
            return range(0)
        return self.page.row_range(self.doc.rows) if self.page else range(len(self.doc.rows))

    def display_time(self, us):
        return max(0, us-self.page.start_us) if self.page else us

    def build_silent_nav(self, canvas):
        # Keep these controls fixed above the scrolling thumbnails.
        self.silent_bar = tk.Frame(canvas, bg=SILENT_BG)
        self.silent_count = _label(self.silent_bar, color=SILENT_INK, size=-12, bold=True)
        self.silent_count.pack(side="left", padx=(8, 5))
        for direction, title in ((-1, "‹ 上一处"), (1, "下一处 ›")):
            tk.Button(self.silent_bar, text=title, command=lambda d=direction: self.move_silent(d),
                      bg=SILENT_BG, fg=SILENT_INK, activebackground="#DED0FF",
                      activeforeground=SILENT_INK, cursor="hand2", relief="flat", bd=0,
                      padx=6, pady=0, font=(FONT, -12)).pack(side="left")

    def move_silent(self, direction):
        if not self.can_navigate or not self._silent_runs:
            return
        index = self.index
        if index is None:
            step = self.app.selected_step
            index = bisect_left(self.doc.rows, step, key=lambda r: r.annotation_step)
            if direction > 0:
                index -= 1
        runs = self._silent_runs
        if direction > 0:
            pos = next((i for i, (start, _) in enumerate(runs) if start > index), 0)
        else:
            pos = next((i for i in reversed(range(len(runs))) if runs[i][1] <= index), len(runs)-1)
        start, end = runs[pos]
        self._select(start)
        label = f"第 {start+1:,} 组" if end == start+1 else f"第 {start+1:,}–{end:,} 组"
        self.app.status.set(f"静默 {pos+1}/{len(runs)}  ·  {label}  ·  仅保留历史，不计损失")

    def _page_options(self, state, pages=None):
        retained = self.page if self._page_root == state.session_dir else None
        self._page_root = state.session_dir
        self.pages = pages if pages is not None else history_pages(state.session, state.steps, state.input_events)
        self._page_choices = {f"全部录制  ·  {len(self.pages)} 个历史段": None}
        for page in self.pages:
            length = clock_label(page.end_us-page.start_us)
            suffix = f"接续 {page.parts-1} 次" if page.parts > 1 else f"{page.frames:,} 帧"
            if not page.sealed:
                suffix = "未封口"
            self._page_choices[f"第 {page.number} 段  ·  {length}  ·  {suffix}"] = page
        self.page_picker.set_choices(tuple(self._page_choices))
        self.page = retained if retained in self.pages and not self._requested_window else None
        self._set_page_label()
        return replace(state, history_page=self.page) if state.history_page != self.page else state

    def _set_page_label(self):
        self.page_label.set(next((k for k, v in self._page_choices.items() if v == self.page), "全部录制"))

    def _pick_page(self):
        self.choose_page(self._page_choices.get(self.page_label.get()))

    def choose_page(self, page):
        if (not self.doc or self.busy or not self._same_source() or page == self.page
                or (page and page not in self.pages)):
            self._set_page_label()
            return
        state = replace(self.app.review_state, history_page=page)
        if page and not state.navigation_steps:
            self._set_page_label()
            self.app.status.set("此段暂无可查看的画面")
            return
        self._stop_both()
        self.reset_view()
        self._marker_key = None
        self.page = page
        self._set_page_label()
        self.app.review_state = state
        self.app.gallery_selection.clear()
        self.app._end_gallery_drag()
        self.timeline = ReviewTimeline(state, self.doc.rows)
        self._scope_input_navigation(state)
        self._update_summary()
        self.app.gallery_canvas.xview_moveto(0)
        step = (next(iter(self.app.review_input_down_steps), state.navigation_steps[0])
                if page else self.app.selected_step)
        self.app.gallery_keyframes = list(state.navigation_steps)
        if self.app.current_page == "review" and not self.app.review_visuals_suspended:
            self.app._start_gallery_cache_build()
        self.app.select_step(step, sync_gallery_view=True, clear_gallery_selection=True)
        self.app.status.set(self.page_label.get() + "  ·  " + (f"原图 {page.frames:,} 张" if page else "查看完整会话"))

    def _scope_input_navigation(self, state):
        if state.decision_projection:
            self.app.review_input_down_steps = tuple(i for i in state.navigation_steps if i in state.decision_by_source)

    def confirm_delete(self):
        from .history_edit import remove_history_page
        from .review_loading import _responsive_review_load
        doc, page, app = self.doc, self.page, self.app
        if not doc or not self._same_source() or self.busy or self._audit or self._removing:
            return
        blocked = removal_blocker(doc.session, self.pages, page)
        if blocked or doc.read_only or app.review_state.read_only or review_source_is_locked(doc.root):
            app.status.set(blocked or "素材正被占用或只读，请结束录制或训练后重新载入")
            return
        if app.steps_write_running or app.pending_step_replacements:
            app.status.set("有待写入的标注，请保存完成后重试")
            return
        self._stop_both()
        tasks = page.task_indices(doc.session["task_segments"])
        groups = self.visible_groups
        detail = (f"第 {page.number} 个历史段  ·  {clock_label(page.start_us)} 至 {clock_label(page.end_us)}\n"
                  f"包含 {page.parts} 个录制片段（含 {page.parts-1} 次接续）\n"
                  f"原图 {page.frames:,} 张  ·  输入 {page.events:,} 条  ·  操作组 {len(groups):,} 个\n"
                  f"涉及 {len(tasks)} 个任务段。删除后不再用于训练。\n\n"
                  f"目录：{doc.root}\n本段及接续片段将直接从磁盘删除，不进回收站，无法撤销。")
        if not messagebox.askyesno("永久删除历史段", f"确定永久删除第 {page.number} 个历史段吗？",
                                   detail=detail, icon="warning", default="no", parent=app.root):
            return
        if self.doc is not doc or self.page != page or not self._same_source() or self.busy:
            app.status.set("录制范围已变化，未删除。请重新选择并确认。")
            return
        self._removing = True
        app.suspend_review_visual_work()
        indicator = app.review_load_progress
        indicator.start(_responsive_review_load(), deleting=page.number)
        app.status.set(f"正在删除第 {page.number} 段  ·  等待缩略图读取结束")
        workers = list(app.gallery_cache_threads)
        thumbs = self._thumbnails
        self._cancel("_thumbnails")

        last_update, last_stage = 0., None

        def progress(percent, title, detail):
            # Coalesce fast I/O bursts before they reach Tk's event queue.
            nonlocal last_update, last_stage
            now = time.monotonic()
            if title == last_stage and now - last_update < .04:
                return
            last_update, last_stage = now, title
            def update():
                if self._removing and not self._closed:
                    indicator.show_deletion(percent, title, detail)
                    app.status.set(f"删除第 {page.number} 段  ·  {title}  ·  {detail}")
            app._post_ui_callback(update)

        def run():
            for worker in workers:
                worker.join(timeout=5)
                if worker.is_alive():
                    raise RuntimeError("缩略图仍在读取，请稍后重试")
            if thumbs and not thumbs.cancelled():
                thumbs.result(timeout=5)
            return remove_history_page(doc, page, progress=progress)

        def discard_view():
            self._clear_audit()
            self.page = self.doc = self.timeline = None
            self.pages = ()
            self._page_choices = {"全部录制": None}
            self.page_picker.set_choices(tuple(self._page_choices))
            self._set_page_label()
            app.review_state = None
            app.gallery_selection.clear()
            app.quality_panel.clear()
            app._refresh_review_edit_controls()

        def done(_):
            self._removing = False
            discard_view()
            self._empty("已永久删除 · 正在重新载入")
            if app.session_dir.get().strip() and resolve_gui_path(app.session_dir.get()) == doc.root:
                app.load_session(force=True, deleted_page=page)
            else:
                indicator.stop()
                app.status.set(f"第 {page.number} 段已永久删除，请载入新目录")

        def failed(error):
            self._removing = False
            indicator.stop()
            app.status.set(f"删除未完成：{error}")
            from guipilot.capture.history_transaction import JOURNAL
            if (doc.root / JOURNAL).exists():
                # The switch may have committed. Do not open stale image paths.
                discard_view()
                self._empty("操作中断，请重新载入原目录")
            elif app.current_page == "review":
                app.review_visuals_suspended = False
                app.rebuild_gallery()
                app.render_selected_step(redraw_gallery=False)
            messagebox.showerror("删除未完成", str(error), parent=app.root)

        try:
            self._submit("_saving", run, done, failed=failed)
        except RuntimeError as error:
            if self._saving:
                raise
            failed(error)

    def build_navigation(self, parent):
        bar = tk.Frame(parent, bg=SURFACE)
        bar.pack(fill="x", pady=(9, 5))
        _label(bar, "密集操作合并 · ms", bold=True, color=INK, size=9).pack(side="left")
        self.dropdown = RoundedDropdown(bar, self.width, choices=tuple(map(str, PREDICTION_WINDOWS_MS)))
        self.dropdown.configure(width=82, height=30)
        self.dropdown.pack(side="right")
        self.summary = _label(parent, "等待载入训练组", size=9)
        self.summary.configure(bg=SUBTLE, padx=8, pady=7, justify="left", wraplength=245)
        self.summary.pack(fill="x")
        nav = tk.Frame(parent, bg=SURFACE)
        nav.pack(fill="x", pady=(6, 6))
        self.prev = self._btn(nav, "上一组", lambda: self.move(-1), width=64)
        self.next = self._btn(nav, "下一组", lambda: self.move(1), width=64)
        self.prev.pack(side="left")
        self.next.pack(side="right")
        self.position = tk.StringVar(parent)
        seek = self.app._record_entry(nav, self.position)
        seek.configure(width=65)
        seek.pack(fill="x", expand=True, padx=6)
        seek.entry.bind("<Return>", self._jump)
        self.jump_field = seek.entry
        self.plan_button = self._btn(parent, "任务编排", self.open_plan, primary=True)
        self.plan_button.pack(fill="x", pady=(0, 8))
        self.audit_button = self._btn(parent, "按训练设置核对历史压缩", self.audit)
        self.audit_button.pack(fill="x", pady=(0, 4))
        self.audit_text = _label(parent, "预算压缩未核对", size=9, color=MUTED)
        self.audit_text.configure(wraplength=252, justify="left")
        self.audit_text.pack(fill="x", pady=(0, 6))

    def build_player(self, parent):
        self.player = tk.Frame(parent, bg=SURFACE)
        self.player.pack(side="bottom", fill="x", pady=(4, 0))
        self.codes = tk.Frame(self.player, bg=SURFACE)
        self.codes.columnconfigure((0, 1), weight=1, uniform="codes")
        self.prefix = _CodeStrip(self.app, self.codes, 0, "已知短码", _KNOWN, _KNOWN_BG)
        self.target = _CodeStrip(self.app, self.codes, 1, "预测短码", _TARGET, _TARGET_BG)
        self.bar = bar = tk.Frame(self.player, bg=SURFACE)
        bar.pack(fill="x")
        self.play = self._btn(bar, "播放本组", self.play_pause, primary=True, width=85)
        self.play.pack(side="left")
        self.back_tick = self._btn(bar, "‹", lambda: self.tick_action(-1), width=31)
        self.back_tick.pack(side="left", padx=(5, 2))
        self.forward_tick = self._btn(bar, "›", lambda: self.tick_action(1), width=31)
        self.forward_tick.pack(side="left")
        self.image_button = self._btn(bar, "看训练图", self.toggle_image, width=82)
        self.image_button.pack(side="right")
        self.code_button = self._btn(bar, "短码 ▾", self.toggle_codes, width=74)
        self.code_button.pack(side="right", padx=5)
        self.readout = tk.Frame(bar, bg=SURFACE, width=1, height=30)
        self.readout.pack(side="left", padx=5, fill="x", expand=True)
        self.readout.pack_propagate(False)
        rail = tk.Frame(self.player, bg=SURFACE, height=26)
        rail.pack(fill="x")
        rail.pack_propagate(False)
        self.phase = _label(rail, size=-12, bold=True, color=_KNOWN)
        self.phase.pack(side="left")
        self.new_duration = _label(rail, size=-12, bold=True, color=_TARGET)
        self.new_duration.pack(side="right")
        self.play_clock = _label(self.readout, size=-12, color=MUTED)
        # A fixed-height action line lives inside the transport, never above
        # it. A gallery click may show details; stepping must not reflow video.
        self.now = _label(parent=self.readout, size=-12, bold=True, color=_TARGET)
        self.now.configure(anchor="w", padx=6, pady=2, bg=_TARGET_BG, width=1)
        self.track = tk.Canvas(rail, highlightthickness=0, bg=SURFACE,
                               width=1, height=26, cursor="hand2")
        self.track.pack(side="left", fill="x", expand=True)
        self.track.bind("<Configure>", lambda _: self._track())
        self.readout.bind("<Configure>", lambda _: self._hint_visibility())
        self.app.progress_canvas.bind("<Motion>", self._hover_progress, add="+")
        self.app.progress_canvas.bind("<Leave>", lambda _: self.app.progress_canvas.delete("hint"), add="+")
        self.track.bind("<Button-1>", self._seek)
        self.track.bind("<B1-Motion>", self._seek)
        self.player.bind("<Destroy>", self._destroy)

    def build_inspector(self, parent):
        self.status = _label(parent, size=10, color=_KNOWN, bold=True)
        self.status.configure(anchor="w", padx=8, pady=6, bg=_KNOWN_BG, justify="left", wraplength=281)
        self.status.pack(fill="x", pady=(9, 4))
        _, self.instruction = self._task_card(parent, "当前用户指令", "#F1F2FF", "#4943A8")
        self.intent_heading, self.intention = self._task_card(parent, "当前任务意图", "#EAF7F4", "#087268")
        parent.bind("<Configure>", self._fit_info, add="+")
        self.group_details = tk.Frame(parent, bg=SURFACE)
        line = tk.Frame(self.group_details, bg=SURFACE)
        line.pack(fill="x", pady=(13, 7))
        _label(line, "本组释义", color=INK, bold=True, size=9).pack(side="left")
        listing = tk.Frame(self.group_details, bg=SUBTLE, padx=5, pady=6)
        listing.pack(fill="x", pady=(0, 4))
        self.details = tk.Text(listing, height=7, width=1, wrap="char", bg=SUBTLE, relief="flat",
                               font=(FONT, -13), spacing3=3, fg=TEXT, insertwidth=0, bd=0,
                               highlightthickness=0, padx=3, cursor="arrow", state="disabled")
        scroll = ttk.Scrollbar(listing, command=self.details.yview)
        self.details.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.details.pack(fill="x", expand=True)
        self.details.tag_configure("known", foreground=_KNOWN)
        self.details.tag_configure("new", foreground=_TARGET)
        self.details.tag_configure("at", background="#DADFFE")
        self.details.bind("<Button-1>", self._line_seek)
        self.details.bind("<MouseWheel>", self._scroll)

    @staticmethod
    def _task_card(parent, title, bg, accent):
        card = tk.Frame(parent, bg=bg, padx=12, pady=10)
        card.pack(fill="x", pady=(7, 1))
        heading = _label(card, title, bold=True, color=accent, size=9)
        heading.pack(fill="x")
        body = _label(card, "—", color=TEXT, size=10)
        body.configure(justify="left", wraplength=250)
        body.pack(fill="x", pady=(5, 0))
        return heading, body

    def _task_context(self, task_id=None):
        role = self.doc.roles.get(task_id) if self.doc and task_id else None
        source = None
        title = "当前任务意图"
        if role:
            source = self.doc.intent_source(task_id, group=self.index if self._view_model else None,
                                            step=self.app.selected_step)
            if source and source.task_id != task_id:
                title += f"  ·  沿用第 {self.doc.task_numbers[source.task_id]} 段"
        if self.intent_heading.cget("text") != title:
            self.intent_heading.configure(text=title)
        for label, value in (
                (self.instruction, role.instruction if role else ""),
                (self.intention, source.public_intent if source else "")):
            value = value.strip()
            if label.cget("text") != (value or "—"):
                label.configure(text=value or "—", fg=INK if value else MUTED)

    def _fit_info(self, event):
        for label in (self.instruction, self.intention, self.status):
            width = max(80, event.width - (20 if label is self.status else 26))
            if label.winfo_pixels(label.cget("wraplength")) != width:
                label.configure(wraplength=width)

    def connect(self):
        for variable, callback in (
            (self.width, self._width_changed), (self.app.session_dir, self._path_changed),
            (getattr(self.app, "training_supervision_scope_label", None), self._scope_changed),
            (getattr(self.app, "training_max_context_tokens", None), self._policy_changed),
            (getattr(self.app, "training_model_path", None), self._policy_changed),
        ):
            if variable is not None:
                self._traces.append((variable, variable.trace_add("write", callback)))
        self._empty("请选择录制目录")

    @property
    def can_navigate(self):
        return bool(self.visible_groups and not self._saving and not self._loading
                    and not self.app.review_load_pending_dir and self._same_source())

    @property
    def current(self):
        if (self.index is not None and self.doc and self.index in self.visible_groups
                and self._same_source()):
            return self.doc.row(self.index)
        return None

    @property
    def training_image(self):
        row = self.current if self._view_model else None
        return row.image_path if row and row.image_path else None

    @property
    def ready(self):
        return self.replay is not None and bool(self.replay.moments)

    def _same_source(self):
        return bool(self.doc and self.app.session_dir.get().strip()
                    and self.doc.root == resolve_gui_path(self.app.session_dir.get())
                    and self.width.get() == str(self.doc.window_ms))

    def _scope_changed(self, *_):
        if self.doc:
            self._update_summary()
            self._refresh_projection()
            if self.app.current_page == "review":
                self.app.render_gallery()

    def _policy_changed(self, *_):
        self._clear_audit()
        if self.doc:
            self._labels()
            self.app.render_progress()

    def _path_changed(self, *_):
        self.app._end_gallery_drag()
        self.reset_view()
        self._clear_audit()
        self._cancel("_loading")
        if self.doc and not self._same_source():
            self._empty("目录已更改，请重新载入")
            self.doc = None
            self.timeline = None
            self.page = None
            self.pages = ()
            self._page_choices = {"全部录制": None}
            self.page_picker.set_choices(("全部录制",))
            self._set_page_label()
            self.app.gallery_selection.clear()
            self._controls()

    def _width_changed(self, *_):
        self.app._end_gallery_drag()
        self.reset_view()
        self._clear_audit()
        if self._saving:
            return
        if self.app.review_load_pending_dir:
            return  # attach() checks the current width before publishing
        if self.app.review_state:
            self.rebuild()

    def activate(self):
        if self.app.review_state and not self._same_source() and not self.app.review_load_pending_dir:
            self.rebuild()
        elif self.doc:
            self._controls()

    def rebuild(self):
        state = self.app.review_state
        if not state or not self.app.session_dir.get().strip() or self._saving or self._closed:
            return
        if resolve_gui_path(self.app.session_dir.get()) != state.session_dir:
            return
        ms = validate_prediction_window(int(self.width.get()))
        self._empty("正在按合并时间重建…")
        self.doc = None
        self.timeline = None
        self.app.gallery_selection.clear()
        self._controls()
        def ready(doc):
            if self.app.review_state is not state or self.width.get() != str(ms):
                return
            self.attach(replace(state, window_review=doc))
            self.app._sync_gallery_view_to_selected_step()
            self.app.render_selected_step()
        self._submit("_loading", lambda: load_window_review(state.session_dir, ms, state=state), ready)

    def attach(self, state, *, timeline=None, pages=None):
        self._cancel("_loading")
        self._clear_audit()
        self.reset_view()
        self._shown = None
        self.doc = state.window_review
        self.timeline = None
        if not self.doc or not self._same_source():
            self.doc = None
            self.rebuild()
            return
        initial_page = state.history_page
        state = self._page_options(state, pages)
        self._scope_input_navigation(state)
        if self.page:
            self.app.selected_step = review_nearest_step(state, self.app.selected_step)
        self.timeline = timeline if timeline and initial_page == self.page else ReviewTimeline(state, self.doc.rows)
        # A loaded snapshot already carries the training metrics. Only a
        # regroup or label edit must compute them on the foreground path.
        if timeline is None or state is not self.app.review_state:
            self._publish_state(state)
            self.app.refresh_review_range_cache()
        self._update_summary()
        target, self._requested_window = self._requested_window, None
        if target and target[:2] == (self.doc.root, self.doc.window_ms):
            index = self.doc.positions.get(target[2])
            if index is not None:
                self._pin_group(index)
                self.app.selected_step = self._pin[0]
            else:
                self.app.status.set("该训练组已变化，请重新核对")
        self.sync()

    def _publish_state(self, state):
        from .recording_quality import training_pictures
        alignment = state.alignment
        if alignment:
            alignment = replace(alignment, training=training_pictures(
                self.doc.effective, self.doc.window_ms, first_step=alignment.run.first_step if alignment.run else 0))
            state = replace(state, alignment=alignment)
        self.app.review_state = state
        quality = getattr(self.app, "quality_panel", None)
        if quality and alignment:
            quality.publish(state)

    def sync(self):
        if not self.doc or not self.app.review_state or not self._same_source():
            return
        step = self.app.selected_step
        if self._pin and self._pin[0] == step:
            index = self._pin[1]
        else:
            self._pin = None
            index = self.doc.for_source(self.app.review_state, step)
        if index is not None and index not in self.visible_groups:
            index = None
        # 原图仍能定位对应组，但不创建组回放，也不展示该组的短码。
        shown = (id(self.doc), step, index)
        if self._shown == shown:
            return
        if (index is not None and self.app.playing and not self._view_model and self._shown
                and self._shown[0] == id(self.doc) and self._shown[2] == index):
            self._shown = shown
            return
        self.pause()
        self._shown = shown
        self.index = index
        self._time = 0
        self._last_state = None
        self._show()

    def _cancel(self, name):
        job = getattr(self, name)
        if job is not None:
            setattr(self, name, None)
            job.cancel()

    def _destroy(self, event):
        if event.widget is not self.player:
            return
        self._closed = True
        self.pause()
        self._clear_audit()
        self._cancel("_loading")
        self._cancel("_thumbnails")
        for var, trace in self._traces:
            var.trace_remove("write", trace)
        self._workers.shutdown(wait=False)

    def load_thumbnails(self, keys):
        """Bound additional work to one viewport, even during a long drag."""
        if self._thumbnails is not None or self._closed or not self.doc:
            return
        timeline, root = self.timeline, self.doc.root
        cache = self.app.gallery_photo_cache

        def decode():
            images = {}
            for key in dict.fromkeys(keys):
                if self._closed or self.timeline is not timeline:
                    break
                try:
                    images[key] = _preview(root, *key)
                except (ValueError, OSError, Image.DecompressionBombError):
                    images[key] = None
            return images

        def publish():
            if self._closed or self._thumbnails is not job:
                return
            self._thumbnails = None
            if self.app.current_page != "review" or self.app.review_visuals_suspended:
                return
            if self.timeline is timeline and cache is self.app.gallery_photo_cache:
                try:
                    for key, picture in job.result().items():
                        cache[key] = ImageTk.PhotoImage(picture, master=self.app.root) if picture else None
                    while len(cache) > self.app.gallery_photo_cache_limit:
                        cache.popitem(last=False)
                except MemoryError:
                    self.app.handle_image_memory_pressure(source="训练图缩略图")
                    return
            self.app._schedule_gallery_render(10)

        job = self._workers.submit(decode)
        self._thumbnails = job
        job.add_done_callback(lambda _: self.app._post_ui_callback(publish) if not self._closed else None)

    def _submit(self, name, run, done, *, failed=None):
        self._cancel(name)
        job = self._workers.submit(run)
        setattr(self, name, job)
        def publish():
            if self._closed or getattr(self, name) is not job:
                return
            setattr(self, name, None)
            self._controls()
            if name in ("_saving", "_loading"):
                self.app._refresh_review_edit_controls()
            error = job.exception()
            if error:
                if failed:
                    failed(error)
                else:
                    if name == "_loading":
                        self._empty(f"重建失败：{error}")
                    messagebox.showerror("训练组", str(error), parent=self.app.root)
                return
            done(job.result())
        job.add_done_callback(lambda _: self.app._post_ui_callback(publish) if not self._closed else None)
        self._controls()
        if name in ("_saving", "_loading"):
            self.app._refresh_review_edit_controls()

    def _pin_group(self, index):
        step = self.doc.source_for_group(self.app.review_state, index)
        self._pin = (step, index)
        self._view_model = True

    def open_window(self, root, identity):
        if self._saving or root != resolve_gui_path(self.app.session_dir.get()):
            return
        self.app.switch_page("review")
        if self.page:
            self.choose_page(None)
        if self.can_navigate and identity in self.doc.positions:
            self._select(self.doc.positions[identity])
        else:
            self._requested_window = (root, int(self.width.get()), identity)
            if not self.app.review_load_pending_dir:
                self.app.load_session(force=True)

    def move(self, delta):
        if not self.can_navigate:
            return
        i = self.index
        if i is None:
            us = self.app.review_state.steps[self.app.selected_step]["timestamp_ms"] * 1000
            i = bisect_left(self.doc.starts, us) - (1 if delta > 0 else 0)
        self._select(i + delta)

    def card_position(self):
        if not self.timeline:
            return None
        if self._view_model:
            group = self._pin[1] if self._pin else self.index
            if group in self.timeline.by_group:
                return self.timeline.by_group[group]
        return self.timeline.by_step.get(self.app.selected_step)

    def select_card(self, position, *, from_gallery=False):
        if not self.timeline or not 0 <= position < len(self.timeline.cards):
            return
        card = self.timeline.cards[position]
        group = self.gallery_group(card)
        if group is not None:
            self._select(group, from_gallery=from_gallery)
        else:
            self.app.select_step(card.raw_step, redraw_gallery=False, clear_gallery_selection=not from_gallery,
                                 sync_gallery_view=not from_gallery)

    def _select(self, index, *, from_gallery=False):
        if not self.can_navigate or index not in self.visible_groups:
            return
        if self.app.playing:
            self.app.pause_playback()
        self.pause()
        self._shown = None
        self._pin_group(index)
        self._show_action_hint = from_gallery
        self._selecting = True
        try:
            self.app.select_step(self._pin[0], sync_gallery_view=not from_gallery,
                                 redraw_gallery=not from_gallery, clear_gallery_selection=not from_gallery)
        finally:
            self._selecting = False
        self.app.player_canvas.focus_set()

    def _jump(self, _event=None):
        try:
            index = int(self.position.get().strip().replace(",", ""))-1
            if index not in self.visible_groups:
                raise ValueError
        except ValueError:
            visible = self.visible_groups
            self.app.status.set(f"当前范围：第 {visible.start+1}–{visible.stop} 组" if visible else "暂无操作组")
        else:
            self._select(index)
        return "break"

    def open_plan(self):
        doc = self.doc
        if not doc or not doc.session["task_segments"] or not self._same_source() or self.busy:
            return
        self._stop_both()
        field = getattr(self.app, "review_task_field", None)
        draft = None
        if field and not doc.read_only and field.task_id in doc.roles and field.dirty:
            draft = (field.task_id, field.value(), field.supervise_think_open)

        def apply(dialog, edits, index):
            if self.doc is not doc or not self._same_source():
                dialog.failed("目录或素材已变化，请先重新载入")
                return
            def saved(result):
                destination = dialog.page
                dialog.window.destroy()
                if draft:
                    field.reload_after_plan()
                if edits:
                    self._publish_edits(doc, result, "已保存任务编排", tasks=True)
                elif draft:
                    self.app.update_current_task_field()
                if self.page and destination and self.page != destination:
                    self.choose_page(destination)
                task_id = dialog.tasks[dialog.selected]["task_id"]
                first = result.first_supervised.get(task_id)
                if first is None and index is not None:
                    first = next((j for j, row in enumerate(result.rows) if row.task_id == task_id), None)
                if first is not None:
                    self._select(first)
                else:
                    step = dialog.tasks[dialog.selected]["start_step"]
                    self.app.select_step(step, sync_gallery_view=True, clear_gallery_selection=True)
                    self.app.status.set("该任务段没有有效操作，已定位到段首附近")
            if not edits:
                saved(doc)
                return
            self._submit("_saving", lambda: save_task_plan(doc, edits), saved, failed=dialog.failed)

        return TaskPlanDialog(self.app, doc, self.index, apply, pages=self.pages, page=self.page, draft=draft)

    def _reload_after_save(self, result):
        if result.root != resolve_gui_path(self.app.session_dir.get()):
            return
        self.app.load_session(preserve_step=True, force=True)

    @property
    def busy(self):
        return self._saving or self._loading or self.app.review_load_pending_dir

    def _publish_edits(self, doc, result, message, *, tasks=False):
        """Changing a user boundary regroups actions; label-only edits keep the current view."""
        if self.doc is not doc or not self._same_source():
            self._reload_after_save(result)
            return
        state = self.app.review_state
        if not state or state.session_dir != result.root:
            return
        if result is doc:
            self.app.status.set(message)
            return
        state = replace(state, session=result.session, window_review=result,
                        source_versions={name: list(v) for name, v in result.versions.items()})
        regrouped = (doc.starts != result.starts or
                     any((a.source_step, a.observation_us) != (b.source_step, b.observation_us)
                         for a, b in zip(doc.rows, result.rows)))
        if regrouped or (tasks and any(r.is_child != doc.roles[k].is_child for k, r in result.roles.items())):
            self.app.gallery_selection.clear()
            self.attach(state)
            self.app.update_current_task_field()
            self.app.render_progress()
            self.app.render_gallery()
            self.app.status.set(message)
            return
        self._clear_audit()
        self.doc = result
        self._publish_state(state)
        self.app.refresh_review_range_cache()
        self._update_summary()
        if self.current is not None:
            # 修改意图或监督范围不改变动作，保留回放位置。
            self._shown = (id(result), self.app.selected_step, self.index)
            self._refresh_projection()
        else:
            # 原图没有关联操作组时，静默范围的变化也可能改变此前生效的意图。
            task = self.app._task_for_step(self.app.selected_step)
            self._task_context(task.get("task_id"))
        # 范围监督也会改变本段是否存在可用的首监督组。
        self.app.update_current_task_field()
        self.app.render_progress()
        self.app.render_gallery()
        self._controls()
        self.app._refresh_review_edit_controls()
        self.app.status.set(message)

    def paint_supervision(self, spans, mode):
        doc = self.doc
        if not doc or not self._same_source() or doc.read_only or self.busy:
            return
        self._stop_both()
        state = self.app.review_state
        def saved(result):
            label = "参与监督" if mode == "include" else "设为静默"
            self._publish_edits(doc, result, f"{label} · 已保存 {len(spans)} 段操作时间范围 · 现有 {len(result.rows)} 组")
        self._submit("_saving", lambda: save_supervision_ranges(doc, spans, mode, state=state), saved)

    def save_boundaries(self, ranges, status):
        doc = self.doc
        if not doc or not self._same_source() or doc.read_only or self.busy:
            return
        self._stop_both()
        count = len(self.app.review_state.steps)
        def saved(_):
            self._reload_after_save(doc)
            self.app.status.set(status + " · 正在按新边界重新分组")
        self._submit("_saving", lambda: save_task_boundaries(doc, ranges, count), saved)

    def save_task_text(self, task, text):
        doc = self.doc
        if not doc or not self._same_source() or doc.read_only or self.busy:
            return
        self._stop_both()
        edits = {task["task_id"]: (text, bool(task.get("is_parent")), task.get("supervise_think_open", True))}
        self._submit("_saving", lambda: save_task_plan(doc, edits),
                     lambda result: self._publish_edits(doc, result, "当前任务已保存", tasks=True))

    def _controls(self):
        ready = self.can_navigate
        row = self.current
        visible = self.visible_groups
        if hasattr(self, "delete_page"):
            editable = (self.doc and self.page and not self.doc.read_only and not self.busy and not self._audit
                        and self._same_source() and not removal_blocker(self.doc.session, self.pages, self.page))
            for widget, enable in ((self.delete_page, editable), (self.page_picker, self.doc and not self.busy)):
                desired = "normal" if enable else "disabled"
                if str(widget.cget("state")) != desired:
                    widget.configure(state=desired)
        enabled = bool(ready and row and self.ready)
        for button, ok in (
            (self.plan_button, self.doc and self.doc.session["task_segments"] and not self.busy and self._same_source()),
            (self.prev, ready and self.index != visible.start), (self.next, ready and self.index != visible.stop-1),
            (self.jump_field, ready), (self.image_button, ready and row and row.image_path),
            (self.play, enabled), (self.back_tick, enabled), (self.forward_tick, enabled),
            (self.code_button, ready and self._has_prediction()),
            (self.audit_button, ready and self._audit is None),
        ):
            desired = "normal" if ok else "disabled"
            if str(button.cget("state")) != desired:
                button.configure(state=desired)
        caption = "看原图" if self._view_model else "看训练图"
        if self.image_button.cget("text") != caption:
            self.image_button.configure(text=caption)

    def _coordinate_only(self):
        return (hasattr(self.app, "training_supervision_scope_label") and
                self.app._selected_supervision_scope() == MOUSE_COORDINATES_ONLY)

    def _has_prediction(self):
        row = self.current
        return bool(self._view_model and row and row.loss_enabled and
                    (not self._coordinate_only() or any(row.coordinate_mask)))

    def _refresh_projection(self):
        # 切换监督范围或静默状态可能让当前图失去/获得预测目标。
        if self._has_prediction() == (self.replay is not None):
            self._labels()
            return
        self.pause()
        self._show()
        self.app.render_inspector()

    def _sync_codes(self):
        # 普通原图和实际决策图可以关联同一组。不能仅凭组号显示训练目标。
        row = self.current if self._has_prediction() else None
        if not row:
            self.codes.pack_forget()
            self.prefix.set("", "无已知动作")
            self.target.set("", "无新增动作")
        else:
            self.prefix.set(row.prefix_text, "无已知动作")
            self.target.set(row.target_text, "无新增动作")
            if self._codes_open and not self.codes.winfo_manager():
                self.codes.pack(fill="x", before=self.bar, pady=(0, 4))
        self.code_button.configure(text="短码 ▴" if row and self._codes_open else "短码 ▾")

    def gallery_group(self, card):
        """Prefer a group that actually carries loss when a picture is reused."""
        if not self.doc or not card.groups:
            return None
        coords = self._coordinate_only()
        return next((i for i in card.groups if self.doc.row(i).loss_enabled
                     and (not coords or any(self.doc.row(i).coordinate_mask))), card.groups[0])

    def gallery_status(self, index):
        row = self.doc.row(index)
        if row.skip_reason:
            return "不可用", "#A55217"
        if row.context_only:
            return "静默", "#6244A1"
        if self._coordinate_only() and not any(row.coordinate_mask):
            return "无坐标", "#626D85"
        return "决策", _KNOWN

    def _update_summary(self):
        visible = self.visible_groups
        rows = self.doc.effective[visible.start:visible.stop]
        runs = []
        silent = 0
        for i in self.doc.silent_indices:
            if i not in visible:
                continue
            silent += 1
            if runs and i == runs[-1][1]:
                runs[-1] = (runs[-1][0], i + 1)
            else:
                runs.append((i, i + 1))
        self._silent_runs = runs
        if runs:
            self.silent_count.configure(text=f"静默 {silent:,} 组 · {len(runs)} 处")
            self.silent_bar.place(x=111, y=5, height=24)
        else:
            self.silent_bar.place_forget()
        invalid = sum(bool(r.skip_reason) for r in rows)
        masked = sum(r.loss_enabled and not any(r.coordinate_mask) for r in rows) if self._coordinate_only() else 0
        supervised = len(rows) - silent - invalid - masked
        detail = f"  ·  {masked} 无坐标" if masked else ""
        starts = sum(i in visible for i in self.doc.history_starts)
        scope = f"第 {visible.start+1:,}–{visible.stop:,} 组  ·  " if self.page and visible else ""
        self.summary.configure(text=f"{len(rows):,} 组  ·  {supervised:,} 监督  ·  {silent} 静默\n"
                                    f"{scope}{invalid} 不可用  ·  {starts} 历史起点{detail}",
                               fg=_WARN if invalid else _KNOWN)

    def _empty(self, text):
        self.pause()
        self._silent_runs = []
        self.silent_bar.place_forget()
        self.index = self.replay = self._shown = None
        self.position.set("")
        self.summary.configure(text=text, fg=MUTED)
        self.status.configure(text=text, fg=MUTED, bg=SUBTLE)
        self._task_context()
        self._clear_details()
        self.now.pack_forget()
        self._controls()

    def _clear_details(self, *, clear_labels=True):
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        if clear_labels:
            self.details.configure(state="disabled")
            for label in (self.phase, self.new_duration, self.play_clock):
                label.configure(text="")
            self._sync_codes()
            self.group_details.pack_forget()
            self._hint_visibility()
        self._line_times = {}
        self._moment_lines = {}
        self.track.delete("all")

    def _labels(self):
        row = self.current
        if not row:
            return
        if not self._view_model:
            self.status.configure(text="原图  ·  当前帧键鼠状态", fg=MUTED, bg=SUBTLE)
            task = self.app._task_for_step(self.app.selected_step)
            self._task_context(task.get("task_id"))
            self._hint_visibility()
            return
        n = self.index
        order = self.doc.samples[n]
        coords = self._coordinate_only()
        color, bg = _KNOWN, _KNOWN_BG
        if row.skip_reason:
            status = f"不可用  ·  {row.skip_reason}"
            color, bg = _WARN, _WARN_BG
        elif row.context_only:
            status = "静默  ·  只留上下文"
            color, bg = _TARGET, _TARGET_BG
        elif coords and not any(row.coordinate_mask):
            status = "无坐标目标  ·  本组无损失"
            color, bg = _WARN, _WARN_BG
        else:
            status = ("坐标监督" if coords else "参与监督") + f"  ·  样本 {order:,}"
            if not coords and (row.subtask_intent or "").lstrip().startswith("<think>"):
                status += "  ·  鼓励思考" if row.supervise_think_open else "  ·  抑制思考"
        self.status.configure(text=f"组 {n+1:,}  ·  {status}", fg=color, bg=bg)
        self._task_context(row.task_id)
        self._hint_visibility()

    def _show(self):
        row = self.current
        show_group = self._has_prediction()
        if not show_group:
            self.replay = None
        self._clear_details(clear_labels=not show_group)
        if not row:
            self.now.pack_forget()
            self.position.set("")
            self.status.configure(text="原图  ·  无关联操作组", fg=MUTED, bg=SUBTLE)
            task = self.app._task_for_step(self.app.selected_step)
            self._task_context(task.get("task_id"))
            self.replay = None
            self._view_model = False
            self._track()
            self._controls()
            return
        self.position.set(str(self.index+1))
        if not show_group:
            self._labels()
            self._controls()
            return
        if not self.group_details.winfo_manager():
            self.group_details.pack(fill="x", after=self.intention.master)
        self.replay = WindowReplay(row)
        self._sync_codes()
        self._labels()
        for m in self.replay.moments:
            line = len(self._line_times) + 1
            self._line_times[line] = m.ms
            self._moment_lines[m.ms] = line
            phase = "已知" if m.known else "新增"
            self.details.insert("end", f"{phase}  +{m.ms} ms   {m.description} · {m.duration} ms\n",
                                "known" if m.known else "new")
        if not self.ready:
            self.details.insert("end", row.skip_reason)
        self.details.configure(state="disabled")
        self.details.yview_moveto(0)
        self._controls()
        self._track()

    def toggle_codes(self):
        if not self._has_prediction():
            return
        self._codes_open = not self._codes_open
        if not self._codes_open:
            self.codes.pack_forget()
        self._sync_codes()

    def _hint_visibility(self):
        self.now.pack_forget()
        self.play_clock.pack_forget()
        if not self.ready:
            return
        # These two values are fixed for the whole replay, even while the
        # playhead crosses the split or the gallery shows an action hint.
        lead, total = self.replay.lead, self.replay.duration
        self.phase.configure(text=f"已知前缀 {lead} ms")
        self.new_duration.configure(text=f"新增 {total-lead} ms")
        hint = self._show_action_hint and self._view_model
        if not hint or self.readout.winfo_width() >= 210:
            self.play_clock.pack(side="left", padx=(0, 5))
            self._clock_text()
        if hint:
            self.now.pack(side="left", fill="x", expand=True)

    def toggle_image(self):
        if not self.current or not self.current.image_path:
            return
        self._stop_both()
        self._view_model = not self._view_model
        self._show_action_hint = self._view_model
        self._show()
        self.app.render_player()
        self.app.render_inspector()
        self.app.update_current_task_field()
        self.app._refresh_review_edit_controls()
        self.app._schedule_gallery_render(0, sync_to_selected=True)

    def _track(self):
        if self._closed:
            return
        self.track.delete("all")
        if not self.ready:
            return
        w = max(1, self.track.winfo_width()-18)
        x = 9+w*self.replay.lead/self.replay.duration
        self.track.create_line(9, 13, 9+w, 13, fill="#DAD7FA", width=7, capstyle="round")
        if self.replay.lead:
            self.track.create_line(9, 13, x, 13, fill="#54C7AF", width=7, capstyle="round")
            self.track.create_line(x, 3, x, 23, fill=_KNOWN, width=2, tags="split")
        for pos in {round(w*t/self.replay.duration) for t in self.replay.times}:
            self.track.create_line(9+pos, 11, 9+pos, 15, fill=SURFACE)
        self.track.create_oval(0, 0, 0, 0, fill=ACCENT, outline=SURFACE, width=2, tags="clock")
        self._clock()

    def _clock(self):
        x = 9+max(1, self.track.winfo_width()-18)*self._time/self.replay.duration
        self.track.coords("clock", x-6, 7, x+6, 19)
        self._clock_text()

    def _clock_text(self):
        text = (f"播放 {self._time} / {self.replay.duration} ms" if self.readout.winfo_width() >= 145
                else f"播放 {self._time}ms")
        self.play_clock.configure(text=text)

    def _stop_both(self):
        self.pause()
        if self.app.playing:
            self.app.pause_playback()

    def reset_view(self):
        self.pause()
        self._pin = None
        self._view_model = False
        self._show_action_hint = False
        self._hint_visibility()
        self._shown = None

    def pause(self):
        if self._timer is not None:
            self.player.after_cancel(self._timer)
            self._timer = None
        if not self._closed:
            self.play.configure(text="播放本组")

    def _start_view(self):
        if not self.ready or not self.can_navigate:
            return False
        if self.app.playing:
            self.app.pause_playback()
        if not self._view_model:
            self.toggle_image()
        elif not self._show_action_hint:
            self._show_action_hint = True
            self._hint_visibility()
            self.paint(force=True)
        return True

    def play_pause(self):
        if self._timer is not None:
            self.pause()
            return
        if not self._start_view():
            return
        if self._time >= self.replay.duration:
            self._time = 0
        self._anchor = time.perf_counter()
        self._elapsed = float(self._time)
        self.play.configure(text="暂停本组")
        self._advance()

    def _advance(self):
        self._timer = None
        if self._closed or not self.can_navigate or self.app.current_page != "review" or not self.ready:
            self.pause()
            return
        now = time.perf_counter()
        self._elapsed += (now-self._anchor)*1000*self.app._speed_factor()
        self._anchor = now
        self.set_time(round(self._elapsed))
        if self._time < self.replay.duration:
            self._timer = self.player.after(15, self._advance)
        else:
            self.pause()

    def _line_seek(self, event):
        line = int(self.details.index(f"@{event.x},{event.y}").split(".")[0])
        if line in self._line_times:
            self._jump_time(self._line_times[line])
        return "break"

    def _scroll(self, event):
        self.details.yview_scroll(-2 if event.delta > 0 else 2, "units")
        return "break"

    def _seek(self, event):
        if self.ready:
            ratio = (event.x-9)/max(1, self.track.winfo_width()-18)
            self._jump_time(round(ratio*self.replay.duration))

    def tick_action(self, direction):
        if self.ready:
            self._jump_time(self.replay.adjacent(self._time, direction))

    def _jump_time(self, ms):
        self.pause()
        if self._start_view():
            self.set_time(ms)

    def set_time(self, ms):
        self._time = max(0, min(ms, self.replay.duration))
        self._clock()
        self.paint()

    def paint(self, *, force=False):
        if not self._view_model or not self.ready or not self.current:
            return
        m = self.replay.at(self._time)
        last = self._last_state
        if not force and m is last:
            return
        self._last_state = m
        app = self.app
        held = " + ".join(m.state.keys_down) or "无"
        self.now.configure(text=f"{m.description}  ·  {m.duration} ms     |     按住：{held}",
                           fg=_KNOWN if m.known else _TARGET,
                           bg=_KNOWN_BG if m.known else _TARGET_BG)
        if force or not last or m.state.keys_down != last.state.keys_down:
            app.render_keyboard({"KEY_"+key for key in m.state.keys_down})
        if force or not last or m.state.mouse_buttons_down != last.state.mouse_buttons_down:
            app.render_mouse({"MOUSE_"+btn.upper() for btn in m.state.mouse_buttons_down})
        if force or not last or m.cursor != last.cursor or m.state.mouse_buttons_down != last.state.mouse_buttons_down:
            self.paint_cursor()
        cursor = "未知" if m.cursor is None else f"[{m.cursor[0]},{m.cursor[1]}] / 1000"
        wheel = f" · 滚轮 {m.wheel}" if any(m.wheel) else ""
        app.mouse_label.configure(text="训练坐标  " + cursor + wheel, foreground=_KNOWN, background=_KNOWN_BG)
        app.mouse_warning_text = ""
        self.details.tag_remove("at", "1.0", "end")
        line = self._moment_lines[m.ms]
        self.details.tag_add("at", f"{line}.0", f"{line}.end")
        self.details.see(f"{line}.0")

    def paint_cursor(self):
        if not self._view_model or not self.ready or not self.app.player_image_bounds:
            return
        app = self.app
        m = self.replay.at(self._time)
        app.player_canvas.delete("cursor_marker")
        app.player_cursor_marker = None
        if m.cursor:
            raw = dict(x=m.cursor[0], y=m.cursor[1], reference_width=1000, reference_height=1000)
            app.player_cursor_marker = app._draw_player_cursor_marker(
                app.player_canvas, dict(cursor=raw, mouse_buttons_down=m.state.mouse_buttons_down),
                app.player_image_bounds)

    def _clear_audit(self):
        if self._audit_cancel is not None:
            self._audit_cancel.set()
            self._audit_cancel = None
        self._cancel("_audit")
        self._compact.clear()
        self._marker_key = None
        self._prefixes.clear()
        if not self._closed:
            self.audit_text.configure(text="预算压缩未核对", fg=MUTED)
            self._controls()

    def audit(self):
        if not self.can_navigate or self._audit is not None:
            return
        from .history_audit import audit_training_history
        try:
            budget = int(self.app.training_max_context_tokens.get())
            model = resolve_gui_path(self.app.training_model_path.get())
            if budget <= 0:
                raise ValueError("历史预算须为正数")
        except (OSError, ValueError) as error:
            self.audit_text.configure(text=str(error), fg=_WARN)
            return
        doc = self.doc
        self._clear_audit()
        cancel = self._audit_cancel = Event()
        self.audit_text.configure(text="正在核对分词与历史预算…", fg=_KNOWN)
        def ready(details):
            if self.doc is not doc or cancel.is_set():
                return
            self._compact = {index: count for index, _, count in details if count is not None}
            self._marker_key = None
            self._prefixes = {index: tokens for index, tokens, _ in details}
            self.audit_text.configure(text=f"预算 {budget:,}  ·  蓝标为压缩点（{len(self._compact)} 处）", fg=_KNOWN)
            self._labels()
            self.app.render_progress()
        self._submit("_audit", lambda: audit_training_history(doc, model, budget, cancel), ready,
                     failed=lambda e: self.audit_text.configure(text=f"未核对：{e}", fg=_WARN))

    def progress_marker_key(self):
        # 审核预算可能在不更换素材的情况下完成或清空。
        if not self.doc or not self._same_source():
            return None
        return id(self.doc), self.page, id(self._compact), len(self._compact)

    def draw_history(self, canvas, left, right):
        if not self.doc or not self._same_source():
            return False
        state = self.app.review_state
        origin, end = step_bounds(state)
        visible = self.visible_groups
        scale = (right-left)/max(1, end-origin-1)
        def x_for(i):
            return left + round((self.doc.rows[i].annotation_step-origin)*scale)
        key = id(self.doc), left, right, self.page
        if key != self._marker_key:
            self._marker_key = key
            self._marker_hits = {}
            self._marks = {}
            for i in visible:
                row = self.doc.row(i)
                if row.skip_reason:
                    self._marks[x_for(i)] = ("#D88417", i)
                elif row.context_only:
                    self._marks.setdefault(x_for(i), (SILENT_INK, i))
        for x, (color, i) in self._marks.items():
            canvas.create_rectangle(x-3, 25, x+3, 31, fill=color, outline="", tags="group_mark")
            self._marker_hits[(x, 28)] = i
        for i in self._compact:
            if i not in visible:
                continue
            x = x_for(i)
            canvas.create_polygon(x, 1, x+5, 6, x, 11, x-5, 6, fill="#3977DB", tags="compact")
            self._marker_hits[(x, 6)] = i
        for markers, reset in ((self.doc.history_links, False), (self.doc.history_starts, True)):
            for i in markers:
                if i not in visible:
                    continue
                x = x_for(i)
                self._marker_hits[(x, 6)] = i
                if reset:
                    canvas.create_polygon(x-5, 1, x+5, 1, x+5, 6, x, 11, x-5, 6,
                                          fill=_START, tags="history_start")
                else:
                    canvas.create_oval(x-4, 1, x+4, 9, outline=TEAL, fill=SURFACE, width=2, tags="history_link")
        return True

    def _hit(self, x, y):
        if not self.can_navigate or 11 < y < 25:
            return None
        hits = getattr(self, "_marker_hits", {})
        nearest = min(hits, key=lambda p: abs(p[0]-x)+abs(p[1]-y), default=None)
        if nearest and abs(nearest[0]-x) <= 6 and abs(nearest[1]-y) <= 6:
            return hits[nearest]
        return None

    def hit_history(self, x, y):
        index = self._hit(x, y)
        if index is not None:
            self._select(index)
            return True
        return False

    def _hover_progress(self, event):
        canvas = self.app.progress_canvas
        canvas.delete("hint")
        if getattr(event, "state", 0) & 0x100:  # Tk Button1Mask: 拖动期间只定位，不弹提示。
            return
        i = self._hit(event.x, event.y)
        if i is None:
            hit = boundary_at(self.app.progress_boundaries, event.x, event.y, self.app.selected_step)
            if not hit:
                return
            boundary, count = hit
            text = f"第 {boundary.number} 段  ·  {boundary.label}"
            if count > 1:
                text += f"  ·  同位置 {count} 段，点击切换"
        else:
            row = self.doc.row(i)
            if event.y >= 25:
                reason = row.skip_reason or "静默 · 仅留上下文"
            elif i in self._compact:
                reason = f"历史压缩 · 保留 {self._compact[i]} 张历史图"
            else:
                reason = row.history_reason or "接续上一录制段"
            if i in self._prefixes:
                reason += f"  ·  前缀预算（含摘要预留）{self._prefixes[i]:,} 词元"
            text = f"第 {i+1} 组  ·  {reason}"
        width = canvas.winfo_width()
        # 避免悬停信息盖住用户正在辨认的竖线。
        center = width//2
        if i is None and width >= 480 and abs(event.x-center) < 130:
            center = width * (3 if event.x <= center else 1) // 4
        label = canvas.create_text(center, 14, text=text, fill=SURFACE,
                                   font=(FONT, -12), tags="hint")
        x1, _, x2, _ = canvas.bbox(label)
        bg = canvas.create_rectangle(x1-6, 3, x2+6, 25, fill=_NIGHT, outline="", tags="hint")
        canvas.tag_lower(bg, label)
