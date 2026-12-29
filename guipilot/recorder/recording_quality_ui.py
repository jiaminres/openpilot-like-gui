"""Recording alignment summary and exact navigation in the existing review page."""

from __future__ import annotations

import tkinter as tk
from bisect import bisect_left, bisect_right
from pathlib import Path
from tkinter import messagebox

from guipilot.config_defaults import resolve_gui_path

from .recording_quality import AlignmentReview, SavedRun
from .theme import FONT, SURFACE


class RecordingQualityPanel:
    def __init__(self, app, header, parent):
        self.app = app
        self.directory: Path | None = None
        self.run: SavedRun | None = None
        self.report: AlignmentReview | None = None
        self.sources = ()
        self.nav = None
        self.nav_buttons = []
        self.check = app.record_button(header, "检查素材", self.inspect, primary=False)
        self.check.pack(side="right", padx=(0, 8))
        self.card = tk.Frame(parent, background=SURFACE)
        self.actions = tk.Frame(self.card, background=SURFACE)
        self.actions.pack(side="right", padx=10, pady=8)
        self.open = app.record_button(self.actions, "逐张复查", self.open_review, primary=False)
        self.open.pack(side="bottom")
        self.training_open = app.record_button(self.actions, "复查训练图", self.open_training, primary=False)
        self.caption = tk.Label(self.card, font=(FONT, 10), justify="left", anchor="w",
                                wraplength=500, width=1)
        self.caption.pack(side="left", fill="both", expand=True, padx=(14, 0), pady=9)
        self.caption.bind("<Configure>", lambda e: self.caption.configure(wraplength=max(80, e.width - 6)))
        # Changing the recording destination must not reset a separate annotation session.
        app.output_dir.trace_add("write", lambda *_: self._clear_summary())
        width = getattr(app, "recording_prediction_window_ms", None)
        if width is not None:
            width.trace_add("write", lambda *_: self._clear_summary())

    def attach_navigation(self, parent):
        self.nav = tk.Frame(parent, background=SURFACE)
        self.position = tk.Label(self.nav, font=(FONT, 9), background="#F0ECFF",
                                 foreground="#624AB5", padx=12, pady=6)
        self.position.pack(side="left", fill="y")
        for name, direction in (("上一张", -1), ("下一张", 1)):
            button = self.app.record_button(self.nav, name, lambda d=direction: self.move(d),
                                            primary=False)
            button.pack(side="left", padx=(4, 0))
            self.nav_buttons.append(button)

    def _clear_summary(self):
        self.directory = self.run = None
        self.card.pack_forget()

    def invalidate_training_review(self):
        # The raw image clock is still valid; edited inclusion/labels are not.
        self._clear_summary()
        self.training_open.pack_forget()

    def clear(self):
        self._clear_summary()
        self.report = None
        self.sources = ()
        if self.nav is not None:
            self.nav.pack_forget()

    def inspect(self):
        if self.app.recording_process is not None:
            return
        value = self.app.output_dir.get().strip()
        try:
            if not value or not (resolve_gui_path(value) / "session.json").is_file():
                raise ValueError("请先在输出目录选择已保存的录制会话。")
            directory = resolve_gui_path(value)
        except (OSError, ValueError) as exc:
            messagebox.showinfo("检查素材", str(exc))
            return
        self.request(directory)

    def request(self, directory: Path, run: SavedRun | None = None):
        self._clear_summary()
        self.directory, self.run = directory.resolve(), run
        self.app.session_dir.set(str(self.directory))
        # A just-finished append supersedes any in-flight read of the same directory.
        self.app.load_session(force=True)

    def publish(self, state):
        report = state.alignment
        if self.directory != state.session_dir or report is None:
            self.clear()
        if report is None:
            return
        self.report = report
        self.sources = tuple(item.source for item in report.measurements)
        for button in self.nav_buttons:
            button.configure(state="normal" if self.sources else "disabled")
        self.refresh_navigation()
        if self.directory is None:
            return  # Opened in review, not requested from the recording page.
        notes = report.notes()
        bg, fg = (("#FFF2DC", "#87400B") if notes else
                  ("#DEF7F2", "#075C54") if report.checked else ("#EFF0FF", "#4B4D91"))
        self.card.configure(background=bg)
        self.caption.configure(background=bg, foreground=fg,
                               text=report.summary() + ("\n" + notes if notes else ""))
        self.actions.configure(bg=bg)
        self.open.configure(bg=bg, text="逐张复查" if self.sources else "查看标注")
        self.training_open.configure(bg=bg)
        if report.training and report.training.review_id:
            self.training_open.pack(side="top", pady=(0, 4))
        else:
            self.training_open.pack_forget()
        self.card.pack(side="bottom", fill="x", before=self.app.record_canvas,
                       padx=14, pady=(8, 0))

    def _current(self):
        state = self.app.review_state
        return (self.report is not None and state is not None
                and state.alignment is self.report
                and not self.app.review_load_pending_dir)

    def refresh_navigation(self):
        if self.nav is None:
            return
        if not self._current() or not (self.sources or self.report.earlier):
            self.nav.pack_forget()
            return
        selected = self.app.selected_step
        sources, measurements = self._visible_measurements()
        total = len(sources)
        index = bisect_left(sources, selected)
        if index < total and sources[index] == selected:
            measurement = measurements[index]
            text = f"截图提前 {measurement.age_us / 1000:.3f} ms    {index + 1} / {total}"
        else:
            previous = self.report.earlier
            old = bisect_left(previous, selected, key=lambda item: item.source)
            if old < len(previous) and previous[old].source == selected:
                text = f"截图提前 {previous[old].age_us / 1000:.3f} ms  ·  先前录制"
            else:
                text = "截图提前 —"
        panel = getattr(self.app, "window_review", None)
        if panel and getattr(panel, "training_image", None) and panel.current.image_timestamp_us is not None:
            from .window_review import window_clock
            pos = panel.card_position()
            origin = panel.timeline.cards[pos].origin if pos is not None else ""
            kind = f"{origin}图 · 首轮训练图" if origin else "首轮训练图"
            text = f"{kind} · {window_clock(panel.display_time(panel.current.image_timestamp_us))}  ·  第 {panel.index+1:,} 组"
        elif text != "截图提前 —":
            text = "原始帧 · " + text
        self.position.configure(text=text)
        if not self.nav.winfo_manager():
            self.nav.pack(side="right", before=self.app.review_read_only_banner, padx=(6, 0))

    def open_training(self):
        if not self._current() or self.directory != self.app.review_state.session_dir:
            return
        windows = getattr(self.app, "window_review", None)
        training = self.report.training
        if windows is not None and training and training.review_id:
            if str(training.window_ms) != windows.width.get():
                self._clear_summary()
                return
            windows.open_window(self.directory, training.review_id)

    def open_review(self):
        if not self._current() or self.directory != self.app.review_state.session_dir:
            return
        self.app.switch_page("review")
        windows = getattr(self.app, "window_review", None)
        if windows and windows.page:
            windows.choose_page(None)
        if self.sources:
            self._jump(self.sources[0])
        elif self.report.run:
            steps = self.app.review_state.navigation_steps
            i = bisect_left(steps, self.report.run.first_step)
            if i < len(steps):
                self.app.select_step(steps[i], sync_gallery_view=True)

    def _visible_measurements(self):
        page = getattr(self.app.review_state, "history_page", None)
        if not page:
            return self.sources, self.report.measurements
        if getattr(self, "_page_key", None) != (id(self.report), page):
            self._page_key = (id(self.report), page)
            rows = tuple(item for group in (self.report.earlier, self.report.measurements) for item in group
                         if page.start_step <= item.source < page.end_step)
            self._scope = (tuple(m.source for m in rows), rows)
        return self._scope

    def move(self, direction):
        if not self._current():
            return
        sources, _ = self._visible_measurements()
        if not sources:
            return
        step = self.app.selected_step
        index = (bisect_right(sources, step) if direction > 0
                 else bisect_left(sources, step) - 1)
        self._jump(sources[index % len(sources)])

    def _jump(self, source):
        state = self.app.review_state
        if source not in state.decision_by_source or source not in state.screenshot_by_source:
            return  # Never let select_step substitute a nearby picture.
        if self.app.playing:
            self.app.pause_playback()
        self.app.select_step(source, sync_gallery_view=True)
