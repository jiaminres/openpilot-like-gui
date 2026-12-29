"""Setup for a resident local execution session. Real input happens only in the worker."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import uuid
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageGrab, ImageTk

from guipilot.config_defaults import TRAINING_DEFAULTS, gui_work_dir, runtime_cache_environment
from guipilot.mission.dialogue import Conversation, ConversationStore, Message
from guipilot.mission.policy import execution_window_metadata
from .aurora import set_panel_heading
from .desktop_geometry import (
    desktop_monitor_rectangles, flush_windows_desktop_composition, virtual_screen_bounds,
    visible_window_snap_rectangles, windows_exclude_window_from_capture,
)
from .desktop_selector import DesktopRegionSelector
from .desktop_widgets import AutoHideScrollbar, RoundedDropdown, prompt_template_dropdown
from .execution_chat import ChatPane
from .execution_keys import Keycaps, passthrough
from .execution_ui import (
    ExecutionSettings, check_selection, panel_placement, path_value,
    visible_execution_windows, window_bounds, window_message,
)
from .live_annotation_hotkey import windows_activate_window
from .prompt_templates import RECORDING_PROMPT_TEMPLATES, split_recording_prompt
from .theme import CANVAS, FONT, MUTED, SUBTLE, SURFACE, TEAL, TEXT


SYSTEM_PROMPT = "你是谨慎的桌面操作助手。根据当前任务和画面操作；不确定时询问用户，不执行未经授权的不可逆动作。"
PAUSED = {
    "pause": "已暂停 · 发送指令继续", "hotkey": "已通过 F10 暂停", "focus_lost": "目标失焦或改变 · 已暂停",
    "waiting": "等待你的回复", "finish": "任务已结束 · 等待新指令", "once": "单次授权已结束",
    "expired": "动作接续超时 · 已暂停", "needs_user": "需要你的指示",
}


class ExecutionPageMixin:
    def _init_execution_state(self, args):
        self.execution_process = self.execution_worker_thread = self.execution_poll_after_id = None
        self.execution_generation = ""
        self.execution_close_after_exit = False
        self.execution_stop_requested = False
        self.worker_ready = self.turn_active = False
        self.turn_id = 0
        self._pending_turn = None
        self._writer = None
        self._events = deque()
        self._event_lock = threading.Lock()
        self._flush_posted = False
        self._worker_error = ""
        self._target = None
        self._overlay = self._side = self._hud = None
        self._preview_photo = None
        self._preview_source = None
        self._crop_busy = False
        self._setup_state = "normal"
        self._loading_path = None
        self._composer_busy = False
        self._pausing = False
        self._panes = []
        self.chat_store = ConversationStore(gui_work_dir() / "execution")
        self.chat = Conversation(SYSTEM_PROMPT)
        self._saved_scene = self.chat.scene
        self.chat_title = tk.StringVar(value=self.chat.title)
        self.execution_windows = {}
        self.execution_status = tk.StringVar(value="等待加载模型")
        self.execution_engine = tk.StringVar(value="未加载")
        self.execution_context = tk.StringVar(value="")
        self.execution_max_history_prefix_tokens = tk.StringVar(value=str(getattr(
            args, "execution_max_history_prefix_tokens", TRAINING_DEFAULTS.max_history_prefix_tokens)))
        self.execution_model_path = tk.StringVar(value=str(getattr(args, "execution_model_path", None) or ""))
        self.execution_task = tk.StringVar(value="")
        self.execution_thinking = tk.BooleanVar(value=True)
        self.execution_action_steps = tk.StringVar(value="64")
        self.execution_window_label = tk.StringVar(value="")
        self.execution_window_caption = tk.StringVar(value="刷新列表，选择要操作的应用")
        self.execution_target_hwnd = tk.StringVar(value="")
        self.execution_viewport = {name: tk.StringVar(value="0") for name in ("left", "top", "width", "height")}

    def _build_execution_tab(self):
        root = tk.Frame(self.execution_tab, bg=CANVAS)
        root.pack(fill="both", expand=True, padx=14, pady=14)
        root.grid_columnconfigure(0, minsize=325, weight=1)
        root.grid_columnconfigure(1, minsize=300, weight=5)
        root.grid_columnconfigure(2, minsize=334, weight=2)
        root.grid_rowconfigure(0, weight=1)

        def panel(column):
            shell, body = self._rounded_container(root, radius=16, pad=12)
            shell.grid(row=0, column=column, sticky="nsew", padx=(0 if column==0 else 6, 0 if column==2 else 6))
            return body

        left, center, right = (panel(i) for i in range(3))
        set_panel_heading(left, "执行设置", "sliders").pack(fill="x", pady=(0, 7))
        scroll = ttk.Scrollbar(left, orient="vertical")
        scroll.pack(side="right", fill="y")
        canvas = tk.Canvas(left, width=1, height=1, bg=SURFACE, highlightthickness=0, yscrollincrement=15,
                           yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.configure(command=canvas.yview)
        inner = tk.Frame(canvas, bg=SURFACE)
        window = canvas.create_window(0, 0, anchor="nw", window=inner)
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=max(1, e.width-6)))
        inner.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))

        def row():
            item = tk.Frame(inner, bg=SURFACE)
            item.pack(fill="x", pady=4)
            return item

        self._record_label(inner, "模型或检查点")
        host = row()
        self.choose_model_button = self.record_button(host, "选择", self.choose_execution_model, primary=False)
        self.choose_model_button.pack(side="right", padx=(6, 0))
        self.model_entry = self._record_entry(host, self.execution_model_path, path_field=True)
        self.model_entry.pack(fill="x", expand=True)
        host = row()
        self.latest_model_button = self.record_button(host, "最近检查点", self.use_training_execution_model, primary=False)
        self.latest_model_button.pack(side="left", padx=(0, 6))
        self.load_model_button = self.record_button(host, "加载模型", self.toggle_model, primary=True)
        self.load_model_button.pack(side="left", fill="x", expand=True)
        tk.Label(inner, textvariable=self.execution_engine, font=(FONT, 9), fg=TEAL, bg=SURFACE,
                 anchor="w", justify="left", wraplength=253).pack(fill="x", pady=3)
        host = row()
        self.execution_prompt_templates = prompt_template_dropdown(
            host, "套用模板", self._apply_execution_prompt_template)
        self.execution_prompt_templates.pack(side="right")
        tk.Label(host, text="场景提示词", font=(FONT, 10), bg=SURFACE, fg=TEXT).pack(side="left")
        host = row()
        self.execution_system_text = tk.Text(host, width=1, height=8, font=(FONT, 10), relief="flat",
                                             bg=SUBTLE, fg=TEXT, wrap="char", spacing3=3, padx=9, pady=8, undo=True)
        self.execution_system_text.pack(fill="x", expand=True)
        prompt_bar = AutoHideScrollbar(host, orient="vertical", width=9, command=self.execution_system_text.yview,
                                        relief="flat", bd=0, highlightthickness=0)
        prompt_bar.pack(side="right", fill="y", before=self.execution_system_text)
        self.execution_system_text.configure(yscrollcommand=prompt_bar.set)
        self.execution_system_text.insert("1.0", self.chat.scene)
        self.execution_system_text.edit_reset()
        self.execution_system_text.edit_modified(False)
        self.execution_system_text.bind("<<Modified>>", self._execution_prompt_changed)
        host = row()
        self.record_button(host, "从标注页导入", self.use_session_execution_prompt, primary=False).pack(side="left")
        self.record_button(host, "完整提示词", self._inspect_system, primary=False).pack(side="right")
        self.thinking_toggle = tk.Checkbutton(
            inner, text="允许生成推导（下次发送生效）", variable=self.execution_thinking,
            bg=SURFACE, fg=TEXT, activebackground=SURFACE, font=(FONT, 10),
            anchor="w", highlightthickness=0, padx=0, pady=4)
        self.thinking_toggle.pack(fill="x", pady=(5, 0))

        def wheel(e):
            if isinstance(e.widget, tk.Text):
                lo, hi = e.widget.yview()
                if (e.delta > 0 and lo > 0) or (e.delta < 0 and hi < 1):
                    return
            canvas.yview_scroll(-3 if e.delta > 0 else 3, "units")
            return "break"
        self._bind_mousewheel_tree(canvas, wheel)
        set_panel_heading(center, "操作区域", "monitor").pack(fill="x", pady=(0, 7))
        host = tk.Frame(center, bg=SURFACE)
        host.pack(fill="x", pady=(3, 5))
        self.record_button(host, "刷新窗口", self.refresh_execution_windows, primary=False).pack(side="right", padx=(6, 0))
        self.execution_window_host = tk.Frame(host, bg=SURFACE)
        self.execution_window_host.pack(fill="x", expand=True)
        self.execution_window_combo = RoundedDropdown(self.execution_window_host, self.execution_window_label,
                choices=("请先刷新窗口列表",), command=self.select_execution_window)
        self.execution_window_combo.pack(fill="x")
        tk.Label(center, textvariable=self.execution_window_caption, bg=SURFACE, fg=MUTED, anchor="w",
                 width=1, font=(FONT, 9)).pack(fill="x", pady=(0, 6))
        self.execution_status_shell = tk.Canvas(center, width=1, height=1, bg="#121D35", highlightthickness=0)
        self.execution_status_shell.pack(fill="both", expand=True)
        self.execution_status_shell.bind("<Configure>", lambda _: self._queue_execution_status_draw())
        controls = tk.Frame(center, bg=SURFACE)
        controls.pack(fill="x", pady=(10, 2))
        self.record_button(controls, "桌面取框", self.select_execution_region, primary=False).pack(side="right")
        self.execution_mode_badge = tk.Label(controls, font=(FONT, 9, "bold"), fg=TEAL, bg="#E5F6F3",
                                             padx=8, pady=4, text="待启动")
        self.execution_mode_badge.pack(side="left")
        tk.Label(center, text="执行时显示游戏原窗口　·　F10 暂停", font=(FONT, 9), bg=SURFACE,
                 fg=MUTED, anchor="w").pack(fill="x", pady=3)
        tk.Label(center, textvariable=self.execution_context, font=(FONT, 9), bg=SURFACE,
                 fg=TEAL, anchor="w", width=1).pack(fill="x")
        self._status_draw_pending = False
        pane = self.main_chat = ChatPane(right, self)
        pane.pack(fill="both", expand=True)
        self._panes.append(pane)
        self.execution_composer, self.execution_log = pane.composer, pane.log
        self.execution_action_button = pane.action
        self.execution_model_path.trace_add("write", self._sync_execution_controls)
        self.execution_target_hwnd.trace_add("write", self._sync_execution_controls)
        self.execution_task.trace_add("write", self._draft_changed)
        self._sync_execution_controls()
        self._queue_execution_status_draw()

    def _draft_changed(self, *_):
        for p in self._panes:
            p.sync_draft()
        self._sync_execution_controls()

    def _execution_prompt_changed(self, _event=None):
        editor = self.execution_system_text
        if editor.edit_modified():
            editor.edit_modified(False)
            self.chat.scene = editor.get("1.0", "end-1c").strip()
            self._sync_execution_controls()

    def _sync_execution_controls(self, *_):
        if not hasattr(self, "main_chat"):
            return
        ready = (self.worker_ready and not self.execution_stop_requested and not self._crop_busy
                 and self._target and self.execution_target_hwnd.get() == hex(self._target["hwnd"])
                 and self.execution_model_path.get().strip() and self.chat.scene.strip()
                 and self.execution_task.get().strip())
        for pane in self._panes:
            pane.sync_controls(ready)
        loading = self.execution_process is not None
        self.load_model_button.configure(text="卸载模型" if loading else "加载模型",
                                         state="disabled" if self.execution_stop_requested else "normal")
        self.model_entry.entry.configure(state="disabled" if loading else "normal")
        for button in (self.latest_model_button, self.choose_model_button):
            button.configure(state="disabled" if loading else "normal")
        self._paint_execution_mode()

    def _paint_execution_mode(self):
        self.execution_mode_badge.configure(text="真实执行" if self.turn_active else
                                            "模型就绪" if self.worker_ready else
                                            "加载中" if self.execution_process else "待启动",
                                            bg="#FFEBDB" if self.turn_active else "#E5F6F3",
                                            fg="#93451E" if self.turn_active else TEAL)

    def _queue_execution_status_draw(self, *_):
        if not self._status_draw_pending:
            self._status_draw_pending = True
            self.execution_status_shell.after_idle(self._draw_execution_status)

    def _draw_execution_status(self):
        self._status_draw_pending = False
        c = self.execution_status_shell
        if not c.winfo_exists():
            return
        w, h = c.winfo_width(), c.winfo_height()
        if min(w,h) < 10:
            return
        c.delete("all")
        if self._preview_source is not None:
            thumb = self._preview_source.copy()
            thumb.thumbnail((w, h), Image.Resampling.BILINEAR)
            self._preview_photo = ImageTk.PhotoImage(thumb, master=c)
            c.create_image(w/2, h/2, image=self._preview_photo)
            return
        self._preview_photo = None
        for i in range(0,w,36):
            c.create_line(i,0,i,h,fill="#1C2A47")
        for i in range(0,h,36):
            c.create_line(0,i,w,i,fill="#1C2A47")
        c.create_text(w//2, h//2-15, text="选择目标窗口" if not self._target else "已选窗口 · 可继续取框",
                      fill="#E3EAFF", font=(FONT, 13, "bold"))
        c.create_text(w//2,h//2+19,text="通过桌面取框确认模型可见范围",
                      fill="#ACBDE3",font=(FONT,9))

    def choose_execution_model(self):
        value = filedialog.askdirectory(parent=self.root, title="选择完整训练产物目录")
        if value:
            self.execution_model_path.set(value)

    def use_training_execution_model(self):
        from guipilot.training.production_checkpoint import find_latest_inference_checkpoint
        try:
            self._execution_busy()
            output = self.training_output_dir.get().strip()
            selected = find_latest_inference_checkpoint(path_value(output)) if output else None
            if selected is None:
                raise ValueError("训练输出目录没有通过校验的完整检查点，请手动选择模型目录。")
            self.execution_model_path.set(str(selected.artifact_dir.resolve()))
        except Exception as exc:
            messagebox.showerror("无法读取训练产物", str(exc), parent=self.root)


    def _apply_execution_prompt_template(self, name):
        # 只填场景。通用操作、会话授权和工具定义由 Conversation.system 组装。
        _, scene = split_recording_prompt(RECORDING_PROMPT_TEMPLATES[name])
        old = self.execution_system_text.get("1.0", "end-1c").strip()
        if old and old != scene and (old != SYSTEM_PROMPT or self.chat.messages):
            if not messagebox.askyesno(
                    "替换场景提示词", f"用「{name}」替换当前会话的场景提示词？\n不会修改录制素材或会话授权规则。",
                    default=messagebox.NO, parent=self.root):
                return
        self._set_execution_scene(scene)

    def _set_execution_scene(self, scene):
        editor = self.execution_system_text
        if editor.get("1.0", "end-1c") != scene:
            editor.edit_separator()
            editor.replace("1.0", "end-1c", scene)
            editor.edit_separator()
        editor.mark_set("insert", "1.0")
        editor.yview_moveto(0)
        self._execution_prompt_changed()
        editor.focus_set()

    def use_session_execution_prompt(self):
        state = getattr(self, "review_state", None)
        if state is None:
            messagebox.showinfo("尚未加载素材", "请先在标注页加载素材。", parent=self.root)
            return
        _, scene = split_recording_prompt(state.session["session"]["system_prompt"])
        self._set_execution_scene(scene)

    def _inspect_system(self):
        self._execution_prompt_changed()
        try:
            text = self.chat.system()
        except ValueError as exc:
            messagebox.showerror("场景提示词", str(exc), parent=self.root)
            return
        win = tk.Toplevel(self.root)
        win.title("本会话系统提示词 · 只读")
        win.geometry("720x540")
        box = tk.Text(win, wrap="char", padx=16, pady=14, font=(FONT, 10), bg=SUBTLE, fg=TEXT)
        box.pack(fill="both", expand=True)
        box.insert("1.0", text)
        box.configure(state="disabled")

    def _save_scene(self):
        self._execution_prompt_changed()
        if self.chat.revision and self.chat.scene and self.chat.scene != self._saved_scene:
            self.chat_store.save(self.chat)
            self._saved_scene = self.chat.scene

    def show_conversation(self, chat):
        if self.turn_active:
            self.stop_execution()
            self.execution_status.set("先暂停并释放输入，再切换会话")
            return
        if self.chat.uid == chat.uid:
            return
        self._save_scene()
        if self.worker_ready:
            self._command({"command":"clear"})
        self._return_to_setup()
        self.chat = chat
        self._saved_scene = chat.scene
        self.chat_title.set(chat.title)
        self.execution_task.set("")
        self.execution_system_text.delete("1.0", "end")
        self.execution_system_text.insert("1.0", chat.scene)
        self.execution_system_text.edit_reset()
        self.execution_system_text.edit_modified(False)
        self.execution_status.set("会话已打开 · 等待发送指令")
        self.execution_context.set("")
        self.main_chat.populate()

    def new_conversation(self):
        # 同一工作台连续实测时沿用已选的公共模板，不复制上一会话的
        # 自定义文本、消息、授权规则、历史画面或键鼠队列。
        self._execution_prompt_changed()
        templates = (split_recording_prompt(text)[1] for text in RECORDING_PROMPT_TEMPLATES.values())
        scene = self.chat.scene if self.chat.scene in templates else SYSTEM_PROMPT
        self.show_conversation(Conversation(scene))

    def refresh_execution_windows(self):
        if self.turn_active:
            return
        try:
            rows = visible_execution_windows(excluded_pid=os.getpid())
            self.execution_windows = {f"0x{r['hwnd']:X} · {r['title']}": r for r in rows}
            self.execution_window_combo.destroy()
            self.execution_window_combo = RoundedDropdown(self.execution_window_host, self.execution_window_label,
                choices=tuple(self.execution_windows) or ("没有可选窗口",), command=self.select_execution_window)
            self.execution_window_combo.pack(fill="x")
            self.execution_window_label.set("")
            self.execution_target_hwnd.set("")
            self._target = self._preview_source = None
            self._queue_execution_status_draw()
            self.execution_window_caption.set("请明确选择目标窗口")
        except Exception as exc:
            self.execution_status.set(f"刷新失败：{exc}")

    def select_execution_window(self, _event=None):
        if self.turn_active:
            return
        self._target = self.execution_windows.get(self.execution_window_label.get())
        if self._target:
            self._preview_source = None
            self.execution_target_hwnd.set(hex(self._target["hwnd"]))
            self._set_region(window_bounds(self._target))

    def _set_region(self, rect):
        x, y, r, b = rect
        values = x, y, r-x, b-y
        check_selection(self._target, values)
        for variable, value in zip(self.execution_viewport.values(), values, strict=True):
            variable.set(str(value))
        self.execution_window_caption.set(f"{r-x} × {b-y} px　·　X {x}　Y {y}")
        self._queue_execution_status_draw()

    def _region(self):
        return tuple(int(v.get()) for v in self.execution_viewport.values())

    def select_execution_region(self):
        if self.turn_active or self._crop_busy or self.desktop_selector is not None:
            return
        if not self._target:
            self.execution_status.set("请先刷新并选择目标窗口")
            return
        self._crop_busy = True
        self._sync_execution_controls()
        self._setup_state = self.root.state()
        self.root.withdraw()
        def open_selector():
            try:
                flush_windows_desktop_composition()
                bounds = virtual_screen_bounds(self.root)
                x, y, w, h = self._region()
                self.desktop_selector = DesktopRegionSelector(
                    self, desktop_bounds=bounds, initial_rectangle=(x, y, x+w, y+h),
                    monitor_rectangles=desktop_monitor_rectangles(self.root),
                    window_rectangles=visible_window_snap_rectangles(bounds, excluded_process_id=os.getpid()),
                    on_complete=self._finish_execution_crop)
            except Exception as exc:
                self._finish_execution_crop(None)
                self.execution_status.set(f"取框失败：{exc}")
        self.root.after(90, open_selector)

    def _finish_execution_crop(self, rect):
        self.desktop_selector = None
        try:
            if rect:
                self._set_region(rect)
                self._preview_source = None
                flush_windows_desktop_composition()
                with ImageGrab.grab(bbox=rect, all_screens=True) as frame:
                    self._preview_source = frame.convert("RGB")
                self.execution_status.set("已更新选区，请核对画面")
        except Exception as exc:
            self.execution_status.set(f"选区错误：{exc}")
        finally:
            self._crop_busy = False
            self._restore_execution_root()
            self._sync_execution_controls()
            self._queue_execution_status_draw()

    def _restore_execution_root(self):
        self.root.deiconify()
        if self._setup_state == "zoomed":
            self.root.state("zoomed")
        self.root.lift()

    def _place_window(self, top, width, height, x, y):
        # Signed physical positions (including monitors left of the primary).
        top.geometry(f"{width}x{height}+{x}+{y}")
        top.update_idletasks()

    def _show_panel(self, *, running):
        place = self._placement
        if self._overlay is None:
            self._setup_state = self.root.state()
            self.root.withdraw()
            self._preview_source = self._preview_photo = None
            self.execution_status_shell.delete("all")
            self._overlay = win = tk.Toplevel(self.root)
            win.withdraw()
            win.title("GuiPilot · 会话")
            win.attributes("-topmost", True)
            win.configure(bg=SURFACE)
            win.resizable(False, False)
            win.protocol("WM_DELETE_WINDOW", self._close_side)
            self._side = ChatPane(win, self, detached=True)
            self._side.pack(fill="both", expand=True, padx=10, pady=8)
            self._panes.append(self._side)
            self._place_window(win, place.width-16, place.height-46, place.left, place.top)
        if running and place.floating:
            self._overlay.withdraw()
            self._make_hud()
        else:
            if self._hud is not None:
                self._hud.destroy()
                self._hud = None
            if running:
                # A panel moved while paused must not cover the selected area
                # on resume, even if the owner had placed it over the game.
                self._place_window(self._overlay, place.width-16, place.height-46, place.left, place.top)
            self._overlay.deiconify()
            self._overlay.update_idletasks()
            windows_exclude_window_from_capture(self._overlay)
            if not running:
                self._overlay.lift()
                self._side.composer.focus_set()
        self._sync_execution_controls()

    def _make_hud(self):
        if self._hud is not None:
            return
        top = self._hud = tk.Toplevel(self.root)
        top.withdraw()
        top.overrideredirect(True)
        top.attributes("-topmost", True)
        top.attributes("-alpha", .96)
        top.configure(bg=SUBTLE)
        tk.Label(top, text="F10 暂停", font=(FONT, 9, "bold"), bg=SUBTLE, fg=TEAL).pack(side="left", padx=(10, 3))
        self._hud_keys = Keycaps(top, compact=True)
        self._hud_keys.pack(side="left", fill="both", expand=True)
        pos = self._placement
        self._place_window(top, 282, 50, pos.monitor[2]-296, pos.monitor[1]+16)
        top.deiconify()
        top.update_idletasks()
        # Never risk sending a click to our own overlay or feeding it to the model.
        if not windows_exclude_window_from_capture(top) or not passthrough(top):
            top.destroy()
            self._hud = None

    def _close_side(self):
        if self.turn_active:
            self.stop_execution()
        else:
            self._return_to_setup()

    def _return_to_setup(self):
        if self._overlay is None:
            return
        self._panes.remove(self._side)
        for top in (self._hud, self._overlay):
            if top is not None:
                top.destroy()
        self._overlay = self._side = self._hud = None
        self._restore_execution_root()
        self._queue_execution_status_draw()

    def _execution_config(self):
        self._execution_prompt_changed()
        if not self.execution_model_path.get().strip():
            raise ValueError("请选择完整的训练产物目录")
        hwnd = self.execution_target_hwnd.get().strip()
        x, y, w, h = self._region()
        return ExecutionSettings(
            model_path=path_value(self.execution_model_path.get()), task=self.execution_task.get().strip(),
            system_prompt=self.chat.system(), executor="native",
            allow_thinking=self.execution_thinking.get(),
            action_steps=int(self.execution_action_steps.get()), intention_mode="optional",
            max_history_prefix_tokens=int(self.execution_max_history_prefix_tokens.get()),
            left=x, top=y, capture_width=w, capture_height=h, target_hwnd=int(hwnd, 0) if hwnd else None,
            mission=True)

    def _execution_busy(self):
        for attr in ("execution_process", "recording_process", "training_process"):
            process = getattr(self, attr, None)
            if process is not None and process.poll() is None:
                raise RuntimeError("请先卸载执行模型或结束正在运行的训练、录制")
        if getattr(self, "training_launch_preflight_pending", False):
            raise RuntimeError("训练任务正在启动")

    def toggle_model(self):
        if self.execution_process is not None:
            self._shutdown_worker()
            return
        try:
            self._execution_busy()
            value = self.execution_model_path.get().strip()
            if not value:
                raise ValueError("请先选择完整训练产物")
            path = path_value(value)
            if execution_window_metadata(path, mission=True, intention_mode="optional") is None:
                raise ValueError("会话模式需要原生动作窗口模型，请选择当前训练产物")
            self._launch_execution_job(path)
        except Exception as exc:
            self.execution_status.set("加载失败")
            messagebox.showerror("无法加载模型", str(exc), parent=self.root)

    def _launch_execution_job(self, path):
        env = runtime_cache_environment(os.environ)
        env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        env.pop("OPENAI_API_KEY", None)
        generation = uuid.uuid4().hex
        interpreter = Path(sys.executable)
        if interpreter.name.lower() == "pythonw.exe":
            interpreter = interpreter.with_name("python.exe")
        process = subprocess.Popen(
            [str(interpreter), "-u", "-m", "guipilot.mission.worker", "--model-path", str(path)],
            cwd=Path(__file__).resolve().parents[2], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.execution_process, self.execution_generation = process, generation
        self._loading_path = path
        self._worker_error = ""
        self.execution_stop_requested = self.worker_ready = False
        messages = self._writer = queue.SimpleQueue()

        def write():
            try:
                while (item := messages.get()) is not None:
                    process.stdin.write(json.dumps(item, ensure_ascii=True, separators=(",", ":"))+"\n")
                    process.stdin.flush()
                    if item["command"] == "close":
                        break
            except (OSError, ValueError, TypeError):
                pass
            finally:
                try:
                    process.stdin.close()
                except (ValueError, OSError):
                    pass

        def read():
            error = None
            try:
                for line in process.stdout:
                    if line.startswith("chat="):
                        event = json.loads(line[5:])
                        self._queue_worker_event(generation, event)
                    elif "Error:" in line:
                        error = line.strip()[-380:]
            except Exception as exc:
                error = str(exc)
                messages.put({"command": "close"})
            finally:
                messages.put(None)
                code = process.wait()
                self._post_ui_callback(lambda: self._finish_execution_job(process, generation, code, error))
        self.execution_worker_thread = threading.Thread(target=read, name="execution-events", daemon=True)
        try:
            threading.Thread(target=write, name="execution-commands", daemon=True).start()
            self.execution_worker_thread.start()
        except Exception:
            process.stdin.close()
            self._poll_execution_exit(process, generation)
            raise
        self.execution_engine.set("加载中 · 尚未启用键鼠")
        self.execution_status.set("正在加载模型…")
        self._sync_execution_controls()

    def _queue_worker_event(self, generation, event):
        # Keep a single Tk wakeup. Only high-rate transient display data can
        # be coalesced; a user question, intention or release must survive.
        with self._event_lock:
            if event["event"] in ("keys", "context", "metrics") and self._events:
                gen, last = self._events[-1]
                if (gen == generation and last["event"] == event["event"]
                        and event.get("id") == last.get("id")
                        and (event["event"] != "keys" or (not event.get("wheel") and not last.get("wheel")
                        and last.get("keys") == event.get("keys") and last.get("buttons") == event.get("buttons")))):
                    self._events.pop()
            self._events.append((generation, event))
            if len(self._events) > 256:
                for i, (_, value) in enumerate(self._events):
                    if value["event"] in ("keys", "context", "metrics"):
                        del self._events[i]
                        break
            if self._flush_posted:
                return
            self._flush_posted = True
        self._post_ui_callback(self._drain_worker_events)

    def _drain_worker_events(self):
        with self._event_lock:
            pending = tuple(self._events)
            self._events.clear()
            self._flush_posted = False
        for generation, event in pending:
            try:
                self._worker_event(generation, event)
            except Exception as exc:
                self.stop_execution()
                self.execution_status.set(f"界面异常，已请求暂停：{exc}")

    def _command(self, message):
        proc = self.execution_process
        if proc is None or proc.poll() is not None or self._writer is None:
            raise RuntimeError("推理进程未运行")
        self._writer.put(message)

    def _poll_execution_exit(self, process, generation):
        if self.execution_process is not process or self.execution_generation != generation:
            return
        if process.poll() is not None:
            self._finish_execution_job(process, generation, process.poll(), None)
            return
        self.execution_poll_after_id = self.root.after(100, lambda: self._poll_execution_exit(process, generation))

    def _finish_execution_job(self, process, generation, code, error):
        if self.execution_process is not process or self.execution_generation != generation:
            return
        if process.poll() is None:
            self._shutdown_worker()
            return
        self.execution_process = self.execution_worker_thread = self.execution_poll_after_id = None
        self._writer = self._loading_path = self._pending_turn = None
        self._pausing = False
        self.worker_ready = self.turn_active = self.execution_stop_requested = False
        self._return_to_setup()
        self._sync_execution_controls()
        self.main_chat.hide_keys()
        self.execution_engine.set("未加载")
        self.execution_context.set("")
        self.execution_status.set("模型已卸载" if not code else "推理进程异常退出，请核对键鼠")
        if self.execution_close_after_exit:
            self.execution_close_after_exit = False
            self.root.after(0, self.on_close)
        elif code or error:
            messagebox.showerror("推理进程已退出", self._worker_error or error or f"退出码 {code}", parent=self.root)

    def _shutdown_worker(self):
        if self.execution_process is None or self.execution_stop_requested:
            return
        self._pending_turn = None
        self.execution_stop_requested = True
        self._sync_execution_controls()
        if self.execution_process.poll() is None:
            self._command({"command":"close"})
        self.execution_status.set("正在释放输入并卸载模型…")

    def _execution_close_gate(self):
        process = getattr(self, "execution_process", None)
        if process is not None and process.poll() is None:
            self.execution_close_after_exit = True
            self._shutdown_worker()
            self.status.set("正在关闭推理进程，等待释放输入")
            return False
        if hasattr(self, "chat"):
            try:
                self._save_scene()
            except Exception as exc:
                return messagebox.askyesno("会话未保存", f"{exc}\n仍要退出工作台吗？", default="no", parent=self.root)
        return True

    def _save_message(self, msg):
        self.chat.append(msg)
        try:
            self.chat_store.save(self.chat)
        except Exception:
            self.chat.messages.pop()
            raise
        self._saved_scene = self.chat.scene
        self.chat_title.set(self.chat.title)
        for pane in self._panes:
            pane.append(msg)

    def _scope_dialog(self, answer):
        parent = self._overlay or self.root
        win = tk.Toplevel(parent)
        win.transient(parent)
        win.title("确认规则 · 仅限本会话")
        win.configure(bg=SURFACE, padx=18, pady=16)
        result = []
        def choose(value):
            result.append(value)
            win.destroy()
        tk.Label(win, text="当前规则", fg=MUTED, bg=SURFACE, font=(FONT, 9)).pack(anchor="w")
        tk.Label(win, text=self.chat.rules or "无附加规则", fg=INK, bg=SURFACE, justify="left",
                 wraplength=420, font=(FONT, 10)).pack(anchor="w", pady=(0, 12))
        tk.Label(win, text="你填写的回复 · 授权后替换上面的附加规则", fg=MUTED, bg=SURFACE).pack(anchor="w")
        tk.Label(win, text=answer, fg=TEAL, bg=SUBTLE, justify="left", wraplength=420,
                 font=(FONT, 10, "bold")).pack(fill="x", pady=(6, 13))
        row = tk.Frame(win, bg=SURFACE)
        row.pack(fill="x")
        for label, kind in (("拒绝修改","deny"), ("仅下一组","once"), ("授权本会话","grant"), ("取消",None)):
            self.record_button(row, label, lambda k=kind: choose(k), primary=False).pack(side="left", padx=3)
        win.grab_set()
        win.wait_window()
        return result[0] if result else None

    def start_execution(self):
        if self._composer_busy or not self.worker_ready or self.execution_stop_requested or self._crop_busy:
            return
        self._composer_busy = True
        try:
            if self.turn_active:
                self.stop_execution()
                self._pending_turn = self.execution_task.get().strip() or None
                return
            cfg = self._execution_config()
            if cfg.model_path != self._loading_path:
                raise ValueError("模型路径已变更，请卸载并重新加载")
            kind = "user"
            if self.chat.last and self.chat.last.kind == "question":
                kind = "answer"
            if self.chat.last and self.chat.last.kind == "rule_question":
                kind = self._scope_dialog(cfg.task)
                if not kind:
                    return
                if cfg != self._execution_config():
                    raise ValueError("配置已变更，请重新确认")
            msg = Message(kind, cfg.task)
            transcript = replace(self.chat, messages=list(self.chat.messages))
            transcript.append(msg)
            self.turn_id += 1
            data = window_message(cfg, self._target, transcript, self.turn_id)
            from guipilot.executor.window_guard import WindowsWindowStateBackend
            snapshot = WindowsWindowStateBackend().snapshot(cfg.target_hwnd)
            if (snapshot.hwnd != data["hwnd"] or snapshot.process_id != data["pid"]
                    or snapshot.bbox != data["bounds"]):
                self._target = self._preview_source = None
                self.execution_window_label.set("")
                self.execution_target_hwnd.set("")
                self.execution_window_caption.set("目标已变化，请刷新并重新选择窗口")
                self._queue_execution_status_draw()
                raise ValueError("目标位置、大小或进程已改变，请重新选择窗口")
            self._placement = panel_placement(data["region"], desktop_monitor_rectangles(self.root))
            self._save_message(msg)
            data["chat"] = self.chat.payload()
            self.turn_active = True
            self._pausing = False
            self._worker_error = ""
            self._show_panel(running=True)
            self.execution_task.set("")
            self.execution_status.set("等待目标窗口获得焦点…")
            windows_activate_window(cfg.target_hwnd)
            self._command(data)
        except Exception as exc:
            self.turn_active = False
            self._return_to_setup()
            self._sync_execution_controls()
            self.execution_status.set("指令未执行")
            messagebox.showerror("不能发送指令", str(exc), parent=self.root)
        finally:
            self._composer_busy = False

    def pause_for_typing(self):
        if self.turn_active:
            self.stop_execution()

    def stop_execution(self):
        # A pause is not an unload. No text, screenshot or key log is used
        # as a control file. Pending user sends are revoked by another pause.
        self._pending_turn = None
        if self.turn_active and not self.execution_stop_requested and not self._pausing:
            self._command({"command": "pause"})
            self._pausing = True
            self._sync_execution_controls()
            self.execution_status.set("正在暂停并释放键鼠…")

    def _worker_event(self, generation, e):
        if generation != self.execution_generation or self.execution_process is None:
            return
        if "id" in e and (e["id"] != self.turn_id or not self.turn_active):
            return
        event = e["event"]
        if event == "warming" and not self.execution_stop_requested:
            self.execution_engine.set("模型已加载 · 正在预热推理引擎…")
        elif event == "loaded":
            if not self.execution_stop_requested:
                self.worker_ready = True
                mode = "图加速" if e.get("prefill_graph") else "普通前向"
                self.execution_engine.set(f"已常驻 · {mode} · {self._loading_path.name}")
                self.execution_status.set("模型就绪 · 等待发送")
                self._sync_execution_controls()
        elif event == "running" and not self._pausing:
            self.execution_status.set("正在执行 · F10 暂停")
        elif event == "context":
            self.execution_context.set(f"历史 {e['history_tokens']:,} 词元  ·  排队 {e['pending_ms']} ms")
        elif event == "metrics" and e.get("first_ms") is not None:
            # Use the existing status line; nothing is appended to chat history.
            times = f"首词 {e['first_ms']:.0f} ms"
            if e.get("ready_ms") is not None:
                times += f"  ·  首组入队 {e['ready_ms']:.0f} ms"
            context = self.execution_context.get().partition("  ·  首词 ")[0]
            self.execution_context.set(f"{context}  ·  {times}")
        elif event == "compacted":
            self.execution_status.set(f"历史已压缩至 {e['history_tokens']:,} 词元")
        elif event == "keys":
            if self._hud is not None:
                self._hud_keys.update_state(e)
            elif self._side is not None and not self._placement.floating:
                self._side.show_keys(e)
        elif event in ("intent", "message"):
            try:
                msg = Message("intent", e["text"]) if event=="intent" else Message(**e["message"])
                self._save_message(msg)
            except Exception as exc:
                self.stop_execution()
                self._worker_error = f"会话未保存：{exc}"
                self.execution_status.set(self._worker_error)
        elif event in ("fault", "blocked"):
            self._worker_error = e["reason"]
            self.execution_status.set(self._worker_error)
        elif event == "paused":
            self.turn_active = False
            self._pausing = False
            for pane in self._panes:
                pane.hide_keys()
            reason = e["reason"]
            self.execution_status.set(self._worker_error or PAUSED.get(reason, "已暂停"))
            self._sync_execution_controls()
            if self.execution_stop_requested:
                return
            if self._overlay is not None:
                self._show_panel(running=False)
            if self._worker_error:
                messagebox.showwarning("执行已暂停", self._worker_error, parent=self._overlay or self.root)
            pending, self._pending_turn = self._pending_turn, None
            if pending and reason=="pause" and pending==self.execution_task.get().strip() and not self._worker_error:
                self.start_execution()
