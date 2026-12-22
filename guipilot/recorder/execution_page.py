"""Client execution workspace: safe preview first, explicit native arming."""
from __future__ import annotations

from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

from PIL import Image, ImageDraw, ImageTk

from guipilot.config_defaults import TRAINING_DEFAULTS, default_model_path, gui_work_dir, runtime_cache_environment
from guipilot.mission.advisor import DEFAULT_MODEL, RescueSettings
from guipilot.mission.policy import STOP_HOTKEY
from .aurora import set_panel_heading, silk
from .execution_ui import (
    ARMING_PHRASE, ExecutionLaunchConfig, execution_command, path_value,
    visible_execution_windows, write_execution_stop,
)
from .processes import terminate_process_tree
from .desktop_widgets import RoundedDropdown
from .theme import ACCENT, BORDER, CANVAS, FIELD_EDGE, FONT, INK, MUTED, SURFACE, TEXT
from .action_protocol_ui import execution_action_protocol_status


MODEL_LABELS = {"演示脚本 · 不加载权重": "scripted", "模型 / 训练产物 · GUI VLA": "gui-vla"}
SOURCE_LABELS = {"合成测试画面 · 不录屏": "synthetic", "本地图片 · 单次离线": "image", "指定屏幕区域": "screen"}
MODE_LABELS = {"仅预演 · 不发送键鼠": "dry-run", "真实执行 · 需评估与武装": "native"}
RESCUE_LABELS = {"关闭 · 留在本机": "off", "GPT · 仅文字": "text", "GPT · 文字与窗口截图": "image"}
ENGINE_LABELS = {"原精度 · 分层加载": "resident", "W4A8 · 显存常驻预演": "packed"}
DURATIONS = {"快速预演 · 8 次": (8, 120), "10 分钟": (5000, 600), "30 分钟": (15000, 1800),
             "1 小时": (30000, 3600), "2 小时": (50000, 7200)}
INTENTION_LABELS = {"直接动作 · 程序提供起始标签": "disabled", "先意图 · 程序提供意图开头": "required",
                    "模型选择 · 自行选择输出路径": "optional"}
SYSTEM_PROMPT = "你是谨慎的桌面操作助手。根据当前任务和画面操作；不确定时停止，不执行不可逆动作。"
DEMO_TASK = "演示按键、松开和鼠标定位"


def _console_art(width: int) -> Image.Image:
    """A small layered terminal illustration for the empty log, never a fake log entry."""
    art = Image.new("RGBA", (720, 480))
    pen = ImageDraw.Draw(art)
    # Two translucent sheets suspended behind the terminal window.
    pen.ellipse((82, 94, 638, 424), fill="#DCEEFF")
    pen.ellipse((135, 129, 582, 450), fill="#D3E8FA")
    pen.rounded_rectangle((200, 68, 583, 317), 35, fill="#B6E7E9", outline="#72CACE", width=5)
    pen.rounded_rectangle((144, 107, 532, 362), 36, fill="#C9D9FF", outline="#9BAFF0", width=5)
    pen.rounded_rectangle((99, 155, 487, 409), 38, fill="#EAF5FF", outline="#FFFFFF", width=8)
    pen.rounded_rectangle((111, 166, 475, 397), 29, fill="#1C416F")
    pen.line((113, 224, 473, 224), fill="#456E98", width=4)
    for x, color in ((142, "#FF9D85"), (171, "#F8CB82"), (200, "#72E6DC")):
        pen.ellipse((x, 187, x+15, 202), fill=color)
    pen.line((162, 265, 209, 303, 162, 341), fill="#66F2D6", width=16, joint="curve")
    pen.rounded_rectangle((235, 329, 326, 345), 8, fill="#D1E8FF")
    pen.ellipse((415, 304, 574, 463), fill="#F3FAFF")
    pen.ellipse((425, 314, 564, 453), fill="#137E83")
    pen.line((452, 383, 471, 383, 483, 354, 505, 410, 518, 383, 537, 383),
             fill="#FFFFFF", width=10, joint="curve")
    for x, y, rad, color in ((69, 105, 10, "#6597EC"), (628, 287, 8, "#758EE9"),
                             (582, 395, 5, "#63C1CF"), (96, 381, 5, "#56B9C6")):
        pen.ellipse((x-rad, y-rad, x+rad, y+rad), fill=color)
    return art.resize((width, round(width * 2 / 3)), Image.Resampling.LANCZOS)


class ExecutionPageMixin:
    def _init_execution_state(self, args) -> None:
        self.execution_process = None
        self.execution_worker_thread = None
        self.execution_poll_after_id = None
        self.execution_stop_thread = None
        self.execution_generation = ""
        self.execution_control_file = None
        self.execution_stop_requested = False
        self.execution_close_after_exit = False
        self.execution_kind = "execution"
        self.execution_mode = "dry-run"
        self.execution_report_output = None
        self.execution_last_stop_reason = ""
        self.execution_pending_lines = deque(maxlen=1000)
        self.execution_output_lock = threading.Lock()
        self.execution_output_callback_pending = False
        self.execution_windows = {}
        self.execution_status = tk.StringVar(value="准备接收任务")
        self.execution_active_summary = tk.StringVar(value="输入一个目标，模型将根据每次观察继续行动。")
        self.execution_rescue = tk.StringVar(value=next(iter(RESCUE_LABELS)))
        self.execution_advisor = tk.StringVar(value=DEFAULT_MODEL)
        self.execution_rescue_budget = tk.StringVar(value="3")
        self.execution_profile = tk.BooleanVar(value=True)
        self.execution_backend = tk.StringVar(value=next(iter(ENGINE_LABELS)))
        self.execution_duration = tk.StringVar(value=next(iter(DURATIONS)))
        self.execution_metrics = {name: tk.StringVar(value="—") for name in
                                  ("观察", "首词", "解码速度", "推理", "求助")}
        self.execution_engine = tk.StringVar(value="未运行")
        self.execution_stream = tk.StringVar(value="")
        self.execution_context = tk.StringVar(value="")
        self.execution_clock = ""
        self._execution_t0 = None
        self.execution_profile_info = tk.StringVar(value="启动本地模型后分析预填充，不启动挖矿。")
        self.execution_end_message = ""
        self.execution_model_label = tk.StringVar(value=next(iter(MODEL_LABELS)))
        self.execution_source_label = tk.StringVar(value=next(iter(SOURCE_LABELS)))
        self.execution_mode_label = tk.StringVar(value=next(iter(MODE_LABELS)))
        self.execution_intention_label = tk.StringVar(value=next(
            label for label, mode in INTENTION_LABELS.items()
            if mode == getattr(args, "execution_intention_mode", "optional")))
        self.execution_max_history_prefix_tokens = tk.StringVar(value=str(getattr(
            args, "execution_max_history_prefix_tokens", TRAINING_DEFAULTS.max_history_prefix_tokens)))
        self.execution_model_path = tk.StringVar(value=str(getattr(args, "execution_model_path", None) or default_model_path()))
        self.execution_model_caption = tk.StringVar(value=Path(self.execution_model_path.get()).name)
        self.execution_task = tk.StringVar(value=DEMO_TASK)
        self.execution_steps = tk.StringVar(value="8")
        self.execution_action_steps = tk.StringVar(value="64")
        self.execution_wall_seconds = tk.StringVar(value="120")
        self.execution_interval_ms = tk.StringVar(value="200")
        self.execution_window_label = tk.StringVar(value="")
        self.execution_image = tk.StringVar(value="")
        self.execution_window_caption = tk.StringVar(value="未绑定窗口；预演使用合成画面时无需选择")
        self.execution_target_hwnd = tk.StringVar(value="")
        self.execution_viewport = {name: tk.StringVar(value=value) for name, value in
                                   (("left", "0"), ("top", "0"), ("width", "1344"), ("height", "768"))}
        self.execution_eval_report = tk.StringVar(value="")
        self.execution_eval_session = tk.StringVar(value=str(getattr(args, "session_dir", None) or ""))
        self.execution_allow_real = tk.BooleanVar(value=False)
        self.execution_arming_phrase = tk.StringVar(value="")

    def _build_execution_tab(self) -> None:
        root = tk.Frame(self.execution_tab, background=CANVAS)
        root.pack(fill="both", expand=True, padx=20, pady=20)
        root.grid_rowconfigure(0, weight=1)
        for col, minimum in enumerate((316, 344, 308)):
            root.grid_columnconfigure(col, minsize=minimum, weight=(1, 5, 1)[col])
        scroll_sections = []

        def panel(col, title, kind):
            shell, body = self._rounded_container(root, radius=16)
            shell.grid(row=0, column=col, sticky="nsew", padx=((14, 0) if col==2 else (0, 14)))
            set_panel_heading(body, title, kind).pack(fill="x", padx=12, pady=(9, 11))
            return body

        def fields(container):
            area = tk.Frame(container, background=SURFACE)
            area.pack(fill="both", expand=True, padx=(12, 4), pady=(0, 10))
            view = tk.Canvas(area, width=1, height=1, background=SURFACE,
                             highlightthickness=0, bd=0, yscrollincrement=18)
            scrollbar = ttk.Scrollbar(area, orient="vertical", command=view.yview)
            scrollbar.pack(side="right", fill="y")
            view.pack(side="left", fill="both", expand=True, padx=(0, 6))
            view.configure(yscrollcommand=scrollbar.set)
            inside = tk.Frame(view, background=SURFACE)
            item = view.create_window(0, 0, window=inside, anchor="nw")
            inside.bind("<Configure>", lambda _e: view.configure(scrollregion=view.bbox("all")))
            view.bind("<Configure>", lambda event: view.itemconfigure(item, width=max(1, event.width)))
            def wheel(event):
                if isinstance(event.widget, tk.Text):
                    lo, hi = event.widget.yview()
                    if (event.delta > 0 and lo > 0) or (event.delta < 0 and hi < 1):
                        return None
                if event.delta:
                    steps = max(1, abs(event.delta) // 120)
                    view.yview_scroll((-1 if event.delta > 0 else 1) * 3 * steps, "units")
                return "break"
            scroll_sections.append((view, wheel))
            return inside

        def section(parent, label, *, color="#16777F", tint="#E6F6F5"):
            bar = tk.Frame(parent, background=SURFACE)
            bar.pack(fill="x", pady=(12, 6))
            tk.Frame(bar, width=4, background=color).pack(side="left", fill="y", pady=4)
            tk.Label(bar, text=label, font=(FONT, 10, "bold"), foreground=color,
                     background=SURFACE).pack(side="left", padx=7)
            tk.Frame(bar, height=2, background=tint).pack(side="left", expand=True, fill="x")

        def wrap(widget):
            widget.bind("<Configure>", lambda e: widget.configure(wraplength=max(60, e.width-8))
                        if abs(widget.winfo_pixels(widget.cget("wraplength")) - (e.width-8)) > 1 else None)
            return widget

        def caption(parent, label=None, variable=None, color=MUTED):
            widget = tk.Label(parent, anchor="w", justify="left", foreground=color,
                              background=SURFACE, font=(FONT, 9), wraplength=260,
                              **({"textvariable": variable} if variable is not None else {"text": label}))
            wrap(widget).pack(fill="x", pady=(2, 5))
            return widget

        form = panel(0, "任务指令", "execution")
        footer = tk.Frame(form, background=SURFACE)
        footer.pack(side="bottom", fill="x", padx=12, pady=(0, 12))
        tk.Frame(footer, height=1, background=BORDER).pack(fill="x", pady=(0, 12))
        self.execution_start_button = self.record_button(footer, "开始预演", self.start_execution, primary=True)
        self.execution_start_button.pack(side="left", fill="x", expand=True, padx=(0, 8), ipady=4)
        self.execution_stop_button = self.record_button(footer, "停止", self.stop_execution, primary=False)
        self.execution_stop_button.pack(side="right", ipady=4)
        self.execution_stop_button.configure(state="disabled")
        task_shell, composer = self._rounded_container(
            form, height=109, radius=12, pad=9, bg=SURFACE, fill="#F0F5FF", border="#C5D8FB")
        task_shell.pack(fill="x", padx=12, pady=(1, 6))
        self.execution_composer = tk.Text(
            composer, width=1, height=2, font=(FONT, 11), background="#F0F5FF", foreground=INK,
            wrap="char", highlightthickness=0, relief="flat", padx=5, pady=4, undo=True)
        self.execution_composer.insert("1.0", self.execution_task.get())
        self.execution_composer.pack(fill="both", expand=True)
        self.execution_composer_hint = tk.Label(composer, font=(FONT, 9), anchor="e", text="Ctrl + Enter   启动预演", background="#F0F5FF",
                 foreground="#456692")
        self.execution_composer_hint.pack(fill="x")
        self.execution_composer.bind("<Control-Return>", self._composer_start)
        self.execution_composer.bind("<<Modified>>", self._composer_changed)
        self.execution_task.trace_add("write", self._refresh_composer)
        inner = fields(form)
        def field(label, variable, parent=None, action=None):
            host = inner if parent is None else parent
            self._record_label(host, label)
            row = tk.Frame(host, background=SURFACE)
            row.pack(fill="x", pady=(0, 6))
            if action:
                self.record_button(row, "选择", action, primary=False).pack(side="right", padx=(7, 0))
            path_field = variable in (self.execution_model_path, self.execution_image,
                                       self.execution_eval_report, self.execution_eval_session)
            entry = self._record_entry(row, variable, path_field=path_field)
            entry.pack(side="left", fill="x", expand=True)
            return entry

        def combo(label, variable, values):
            self._record_label(inner, label)
            widget = RoundedDropdown(inner, variable, choices=tuple(values))
            widget.pack(fill="x", pady=(0, 6))
            return widget

        def pair(options):
            row = tk.Frame(inner, background=SURFACE)
            row.pack(fill="x")
            for column, (label, variable) in enumerate(options):
                cell = tk.Frame(row, background=SURFACE)
                cell.grid(row=0, column=column, sticky="ew", padx=(10 if column else 0, 0))
                row.grid_columnconfigure(column, weight=1, uniform="two")
                field(label, variable, parent=cell)

        combo("运行时长", self.execution_duration, DURATIONS)
        self.execution_duration.trace_add("write", self._sync_execution_duration)
        combo("输入模式", self.execution_mode_label, MODE_LABELS)
        combo("模型来源", self.execution_model_label, MODEL_LABELS)
        model_options = tk.Frame(inner, background=SURFACE)
        self.execution_model_options = model_options
        field("模型目录", self.execution_model_path, parent=model_options, action=self.choose_execution_model)
        self.execution_model_path.trace_add("write", lambda *_: self._sync_execution_model())
        caption(model_options, variable=self.execution_model_caption, color=ACCENT)
        self.record_button(model_options, "读取训练页最新检查点", self.use_training_execution_model,
                           primary=False).pack(anchor="w", pady=(0, 8))
        self._record_label(model_options, "本地计算")
        RoundedDropdown(model_options, self.execution_backend, choices=tuple(ENGINE_LABELS)).pack(fill="x")
        self.execution_source_anchor = tk.Frame(inner, background=SURFACE)
        self.execution_source_anchor.pack(fill="x")
        combo("画面来源", self.execution_source_label, SOURCE_LABELS)
        self.execution_image_options = files = tk.Frame(inner, background=SURFACE)
        field("测试图片", self.execution_image, parent=files, action=self.choose_execution_image)
        self.execution_screen_options = screen = tk.Frame(inner, background=SURFACE)
        self.execution_window_host = tk.Frame(screen, background=SURFACE)
        self.execution_window_host.pack(fill="x", pady=(4, 5))
        self.execution_window_combo = RoundedDropdown(
            self.execution_window_host, self.execution_window_label,
            choices=("请先刷新窗口列表",), command=self.select_execution_window)
        self.execution_window_combo.pack(fill="x")
        caption(screen, variable=self.execution_window_caption, color="#236E78")
        self.record_button(screen, "刷新窗口列表", self.refresh_execution_windows, primary=False).pack(
            anchor="w", pady=(2, 6))
        self.execution_source_label.trace_add("write", self._show_screen_options)
        self.execution_source_end = tk.Frame(inner, background=SURFACE)
        self.execution_source_end.pack(fill="x")
        self._show_screen_options()
        self.execution_action_protocol_label = caption(model_options, "")
        self.execution_model_path.trace_add("write", self._refresh_execution_action_protocol_status)
        self.execution_model_label.trace_add("write", self._refresh_execution_action_protocol_status)
        self._refresh_execution_action_protocol_status()
        self.execution_mode_note = caption(inner, "合成预演不录屏、不发送输入。")
        settings = fields(panel(2, "运行选项", "sliders"))
        self.execution_quick_guide = guide = tk.Frame(settings, background=SURFACE)
        section(guide, "合成演示")
        caption(guide, "每半秒一组动作。只模拟操作顺序，不根据任务文字作决策。")
        self.execution_demo_card = tk.Label(
            guide, background="#E6F7F4", foreground="#00665D", font=(FONT, 11, "bold"),
            anchor="w", justify="left", wraplength=232, padx=12, pady=14, text="等待第一组动作")
        self.execution_demo_card.pack(fill="x", pady=(4, 8))
        section(guide, "读懂时间线", color="#5846B6", tint="#E9E5FC")
        for title, desc, tint, color in (
                ("意图", "只显示模型明确输出的意图。", "#E6F0FF", "#215AA2"),
                ("计划", "等待整段校验的模型动作。", "#EEEAFF", "#6047B0"),
                ("已预演", "已在模拟队列中执行。", "#E2F6F3", "#087064")):
            row = tk.Frame(guide, background=SURFACE)
            row.pack(fill="x", pady=5)
            tk.Label(row, text=title, width=6, font=(FONT, 9, "bold"), background=tint,
                     foreground=color, pady=5).pack(side="left", padx=(0, 7))
            tk.Label(row, text=desc, font=(FONT, 9), justify="left", wraplength=167,
                     foreground=TEXT, background=SURFACE).pack(side="left")
        section(guide, "试用本地模型")
        caption(guide, "切换到本地模型后，可用单张截图测试，或选择窗口持续观察。")
        self.record_button(guide, "选择本地模型", self.choose_execution_model,
                           primary=False).pack(anchor="w", pady=5)
        self.execution_advanced = inner = tk.Frame(settings, background=SURFACE)
        combo("遇到困难时", self.execution_rescue, RESCUE_LABELS)
        self.execution_rescue_fields = remote = tk.Frame(inner, background=SURFACE)
        field("OpenAI 模型", self.execution_advisor, parent=remote)
        field("每次任务最多求助（次）", self.execution_rescue_budget, parent=remote)
        caption(remote, "使用 OPENAI_API_KEY。只建议下一步，不直接发键鼠。", color="#644399")
        self.execution_rescue_end = tk.Frame(inner, background=SURFACE)
        self.execution_rescue_end.pack(fill="x")
        self.execution_rescue.trace_add("write", self._show_rescue_options)
        self.execution_rescue_note = caption(inner, "卡住时释放按键，停下等你处理。")
        section(inner, "推理引擎")
        caption(inner, variable=self.execution_engine, color="#076972")
        tk.Checkbutton(inner, text="分析 Pearl FP8 适配机会", variable=self.execution_profile,
                       font=(FONT, 10), foreground=TEXT, background=SURFACE, activebackground=SURFACE,
                       anchor="w").pack(fill="x", pady=(2, 4))
        caption(inner, variable=self.execution_profile_info)
        section(inner, "观察与输出", color="#5846B6", tint="#E9E5FC")
        pair((("观察上限", self.execution_steps), ("单轮动作上限", self.execution_action_steps)))
        pair((("时长上限 · 秒", self.execution_wall_seconds), ("旧版间隔 · ms", self.execution_interval_ms)))
        field("历史前缀上限", self.execution_max_history_prefix_tokens)
        combo("旧版模型输出", self.execution_intention_label, INTENTION_LABELS)
        self._record_label(inner, "场景提示词")
        system_shell, system_inner = self._rounded_container(
            inner, height=104, fill="#F5F6FF", bg=SURFACE, border="#D7DAF3", radius=10, pad=7)
        system_shell.pack(fill="x", pady=(0, 8))
        self.execution_system_text = tk.Text(system_inner, height=3, wrap="char", font=(FONT, 10),
                                             relief="flat", borderwidth=0, highlightthickness=0,
                                             background="#F5F6FF", foreground=TEXT, padx=3, pady=3)
        self.execution_system_text.insert("1.0", SYSTEM_PROMPT)
        self.execution_system_text.pack(fill="both", expand=True)
        self.record_button(inner, "从标注页导入", self.use_session_execution_prompt,
                           primary=False).pack(anchor="w", pady=(0, 8))
        section(inner, "目标区域")
        field("窗口句柄 · HWND", self.execution_target_hwnd)
        pair((("左 · px", self.execution_viewport["left"]), ("上 · px", self.execution_viewport["top"])))
        pair((("宽 · px", self.execution_viewport["width"]), ("高 · px", self.execution_viewport["height"])))
        section(inner, "离线评估", color="#5846B6", tint="#E9E5FC")
        field("评估素材目录", self.execution_eval_session, action=self.choose_execution_eval_session)
        self.record_button(inner, "使用已加载素材", self.use_loaded_evaluation_session, primary=False).pack(
            anchor="w", pady=(0, 4))
        field("生产评估报告", self.execution_eval_report, action=self.choose_execution_report)
        self.execution_eval_button = self.record_button(
            inner, "生成生产会话评估报告（前8条）", self.start_execution_evaluation, primary=False)
        self.execution_eval_button.pack(fill="x", pady=(3, 6))
        caption(inner, "评估只检查离线动作一致性，不代表实际任务成功率。")
        self.execution_real_fields = inner = tk.Frame(inner, background=SURFACE)
        section(inner, "真实输入确认", color="#AE4727", tint="#FDE2CE")
        warning = tk.Frame(inner, background="#FFF2E7", padx=9, pady=7)
        warning.pack(fill="x", pady=(2, 6))
        wrap(tk.Label(warning, text="需使用训练产物、匹配的生产评估报告，并明确选择目标窗口。",
                      anchor="w", justify="left", wraplength=250, background="#FFF2E7",
                      foreground="#873C1C", font=(FONT, 9))).pack(fill="x")
        self.execution_arm_check = tk.Checkbutton(
            inner, text="允许向已选目标窗口发送真实键鼠", variable=self.execution_allow_real,
            background=SURFACE, activebackground=SURFACE, anchor="w", justify="left",
            foreground=TEXT, disabledforeground=MUTED, font=(FONT, 9), wraplength=240)
        self.execution_arm_check.pack(fill="x", pady=4)
        self.execution_arm_entry = field("确认短语（需逐字填写）", self.execution_arming_phrase)
        caption(inner, ARMING_PHRASE)
        for view, wheel in scroll_sections:
            self._bind_mousewheel_tree(view, wheel)
        self.execution_mode_label.trace_add("write", lambda *_: self._sync_execution_arming())
        self.execution_model_label.trace_add("write", lambda *_: self._sync_execution_model())
        self.execution_model_path.trace_add("write", lambda *_: self.execution_eval_report.set(""))
        for value in (self.execution_model_label, self.execution_model_path, self.execution_backend,
                      self.execution_source_label, self.execution_target_hwnd, self.execution_eval_report,
                      self.execution_task, *self.execution_viewport.values()):
            value.trace_add("write", self._invalidate_execution_confirmation)
        self._sync_execution_arming()
        self._sync_execution_model()
        right = tk.Frame(root, background=CANVAS)
        right.grid(row=0, column=1, sticky="nsew")
        status = self.execution_status_shell = tk.Canvas(
            right, width=1, height=174, background=CANVAS, highlightthickness=0, bd=0)
        status.pack(fill="x", pady=(0, 16))
        self._execution_badge_font = tkfont.Font(root=status, family=FONT, size=9, weight="bold")
        self.execution_mode_badge = tk.Label(status, font=self._execution_badge_font,
                                             compound="center", bd=0, highlightthickness=0, padx=0, pady=0)
        self._execution_status_art_size = None
        self._execution_badge_appearance = None
        self._status_draw_pending = False
        self._paint_execution_mode()
        status.bind("<Configure>", self._queue_execution_status_draw)
        # The start/finish methods already publish a status after changing the
        # owned process. Keep badge/UI callbacks off their control path.
        self.execution_status.trace_add("write", lambda *_: self._paint_execution_mode())
        self.execution_active_summary.trace_add("write", self._queue_execution_status_draw)
        log_shell, log_panel = self._rounded_container(right, radius=16)
        log_shell.pack(fill="both", expand=True)
        self.execution_stat_bar = stats = tk.Frame(log_panel, background="#F2F6FE", pady=10)
        stats.pack(fill="x", padx=11, pady=(10, 3))
        for col, (name, value) in enumerate(self.execution_metrics.items()):
            stats.columnconfigure(col, weight=1, uniform="metric")
            tk.Label(stats, text=name, background="#F2F6FE", foreground=MUTED, font=(FONT, 9)
                     ).grid(row=0, column=col, sticky="ew")
            tk.Label(stats, textvariable=value, background="#F2F6FE", foreground="#184F89",
                     font=(FONT, 10, "bold"), width=1).grid(row=1, column=col, sticky="ew", pady=(2, 0))
        heading = tk.Frame(log_panel, background=SURFACE)
        heading.pack(fill="x", padx=13, pady=(8, 8))
        self.record_button(heading, "回到最新", lambda: self.execution_log.see("end"),
                           primary=False).pack(side="right")
        set_panel_heading(heading, "执行动态", "log").pack(side="left", fill="x", expand=True)
        self.execution_stream_box = tk.Label(log_panel, textvariable=self.execution_stream, background="#E9F7F6",
                                             foreground="#075953", anchor="w", justify="left", width=1,
                                             font=(FONT, 10), padx=10, pady=6)
        console = "#F5F9FF"
        log_body = tk.Frame(log_panel, background=console)
        self.execution_log_body = log_body
        log_body.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.execution_log = tk.Text(log_body, height=1, width=1, wrap="char", state="disabled",
                                     font=(FONT, 10), background=console, foreground=TEXT,
                                     relief="flat", bd=0, highlightthickness=0, padx=12, pady=10,
                                     spacing1=3, spacing3=3, selectbackground=FIELD_EDGE)
        self.execution_log.tag_configure("event", foreground="#1D5E9C")
        self.execution_log.tag_configure("step", foreground="#04766D")
        self.execution_log.tag_configure("warning", foreground="#A13A1C")
        self.execution_log.tag_configure("advisor", foreground="#6948B8", background="#F0EAFF", spacing1=5)
        self.execution_log.tag_configure("intent", foreground="#185690", font=(FONT, 10, "bold"), spacing1=6)
        self.execution_log.tag_configure("plan", foreground="#273D60")
        self.execution_log.tag_configure("clock", foreground=MUTED, font=("Consolas", 9))
        self.execution_log.tag_configure("raw", foreground="#5A6C88", font=(FONT, 9))
        log_scroll = ttk.Scrollbar(log_body, command=self.execution_log.yview)
        log_scroll.pack(side="right", fill="y")
        self.execution_log.configure(yscrollcommand=log_scroll.set)
        self.execution_log.pack(fill="both", expand=True)
        self.execution_empty_log = tk.Frame(log_body, background=console)
        self._log_icon = ImageTk.PhotoImage(_console_art(138), master=log_body)
        tk.Label(self.execution_empty_log, image=self._log_icon, background=console,
                 bd=0).pack(pady=(0, 12))
        tk.Label(self.execution_empty_log, text="等待第一次观察", foreground=INK, font=(FONT, 11, "bold"),
                 background=console).pack()
        tk.Label(self.execution_empty_log, text="模型意图、动作与救场建议会显示在这里", foreground=MUTED,
                 font=(FONT, 9), background=console).pack(pady=(4, 0))
        self.execution_empty_log.place(relx=.5, rely=.47, anchor="center")
        self.execution_context_label = tk.Label(log_panel, textvariable=self.execution_context,
                     foreground="#375B85", font=(FONT, 9), anchor="w", background="#EAF3FF", pady=5, padx=10)

    def _composer_changed(self, _event):
        editor = self.execution_composer
        if editor.edit_modified():
            if editor.get("1.0", "end-1c") != self.execution_task.get():
                self.execution_task.set(editor.get("1.0", "end-1c"))
            editor.edit_modified(False)

    def _invalidate_execution_confirmation(self, *_):
        self.execution_allow_real.set(False)
        self.execution_arming_phrase.set("")

    def _refresh_composer(self, *_):
        editor = self.execution_composer
        if editor.get("1.0", "end-1c") != self.execution_task.get():
            editor.delete("1.0", "end")
            editor.insert("1.0", self.execution_task.get())
            editor.edit_modified(False)

    def _composer_start(self, _event):
        if MODE_LABELS[self.execution_mode_label.get()] == "dry-run" and self.execution_process is None:
            self.start_execution()
        return "break"

    def _sync_execution_duration(self, *_):
        steps, seconds = DURATIONS[self.execution_duration.get()]
        self.execution_steps.set(str(steps))
        self.execution_wall_seconds.set(str(seconds))

    def _show_rescue_options(self, *_):
        mode = RESCUE_LABELS[self.execution_rescue.get()]
        if mode == "off":
            self.execution_rescue_fields.pack_forget()
        else:
            self.execution_rescue_fields.pack(fill="x", before=self.execution_rescue_end)
        self.execution_rescue_note.configure(text={
            "off": "卡住时释放按键，停下等你处理。",
            "text": "求助时向 OpenAI 发送目标、困难和近期动作摘要，按 API 计费。",
            "image": "同时发送目标区域的当前画面。请避免包含聊天、账号等隐私信息。"
        }[mode])

    def _show_screen_options(self, *_):
        if SOURCE_LABELS[self.execution_source_label.get()] == "image":
            self.execution_image_options.pack(fill="x", before=self.execution_source_end)
        else:
            self.execution_image_options.pack_forget()
        if SOURCE_LABELS[self.execution_source_label.get()] == "screen":
            self.execution_screen_options.pack(fill="x", before=self.execution_source_end)
        else:
            self.execution_screen_options.pack_forget()
            self.execution_target_hwnd.set("")
            self.execution_window_label.set("")
            self.execution_rescue.set(next(iter(RESCUE_LABELS)))
        self._update_execution_note()

    def _update_execution_note(self):
        if not hasattr(self, "execution_mode_note"):
            return
        native = MODE_LABELS[self.execution_mode_label.get()] == "native"
        screen = SOURCE_LABELS[self.execution_source_label.get()] == "screen"
        image = SOURCE_LABELS[self.execution_source_label.get()] == "image"
        self.execution_mode_note.configure(text=(
            f"{STOP_HOTKEY} 紧急停止 · 失焦即停。请完成右侧的评估与确认。" if native else
            "仅运行一次，不接收历史或远程建议。" if image else
            "仅观察选定区域，不发送键鼠。" if screen else "合成预演不录屏、不发送输入。"),
            foreground="#AB421B" if native else MUTED)
        self.execution_composer_hint.configure(text="请使用下方按钮确认启动" if native else "Ctrl + Enter   启动预演")

    def _queue_execution_status_draw(self, *_):
        # A render failure must not interrupt process setup/teardown. Start,
        # stop, summary and layout notifications in one turn share one paint.
        if not self._status_draw_pending:
            self._status_draw_pending = True
            self.execution_status_shell.after_idle(self._draw_execution_status)

    def _draw_execution_status(self):
        """Size the live copy first; only regenerate the background on actual resize."""
        self._status_draw_pending = False
        canvas = self.execution_status_shell
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if w < 90 or h < 80:
            return
        inset = 21 if w >= 420 else 17
        badge = self.execution_mode_badge
        appearance = w, h, badge.cget("text"), badge.cget("background")
        if self._execution_badge_appearance != appearance:
            art = silk(w, h, "execution")
            if self._execution_status_art_size != (w, h):
                mask = Image.new("L", (w*3, h*3))
                ImageDraw.Draw(mask).rounded_rectangle((0, 0, mask.width-1, mask.height-1), radius=47, fill=255)
                mask = mask.resize((w, h), Image.Resampling.LANCZOS)
                art.paste(CANVAS, (0, 0, w, h), mask.point(lambda p: 255-p))
                canvas.delete("ocean")
                self._execution_status_art = ImageTk.PhotoImage(art, master=canvas)
                canvas.create_image(0, 0, image=self._execution_status_art, anchor="nw", tags="ocean")
                self._execution_status_art_size = (w, h)

            # Composite the pill on the same silk pattern so its corners are
            # seamless even though Tk labels cannot have transparent backgrounds.
            bw = self._execution_badge_font.measure(badge.cget("text")) + 24
            bh = self._execution_badge_font.metrics("linespace") + 11
            pill = art.crop((w - inset - bw, 16, w - inset, 16 + bh))
            mask = Image.new("L", (bw*3, bh*3))
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, mask.width-1, mask.height-1),
                                                   radius=bh*1.5, fill=241)
            pill.paste(badge.cget("background"), (0, 0, bw, bh),
                       mask.resize((bw, bh), Image.Resampling.LANCZOS))
            self._execution_badge_image = ImageTk.PhotoImage(pill, master=canvas)
            badge.configure(image=self._execution_badge_image)
            self._execution_badge_appearance = appearance
        canvas.delete("status_text")
        badge.place(relx=1, x=-inset, y=16, anchor="ne")
        y = 16 + badge.winfo_reqheight() // 2
        if w - badge.winfo_reqwidth() > inset * 2 + canvas.winfo_pixels("51p"):
            run_label = "执行状态" + (("   /   " + self.execution_clock) if self.execution_clock else "")
            canvas.create_text(inset, y, text=run_label, font=(FONT, 10, "bold"),
                               anchor="w", fill="#B9ECFF", tags="status_text")
        headline = self.execution_status.get()
        large = len(headline) <= 9
        title = canvas.create_text(inset, 16 + badge.winfo_reqheight() + 13, anchor="nw",
                                   text=headline, font=(FONT, 18 if large else 12, "bold"),
                                   fill=SURFACE, width=w - inset*2, tags="status_text")
        summary = canvas.create_text(inset, canvas.bbox(title)[3] + 9, anchor="nw",
                                     fill="#D3EEFF", font=(FONT, 10), tags="status_text",
                                     width=w - inset*2, text=self.execution_active_summary.get())
        # Keep the log accessible even for a very long validation error. The
        # full message is also shown by the existing modal or in the log.
        target = min(max(157, canvas.bbox(summary)[3] + 24), max(157, canvas.master.winfo_height() // 2))
        if canvas.winfo_pixels(canvas.cget("height")) != target:
            canvas.configure(height=target)

    def _paint_execution_mode(self):
        # While a job owns the input devices, reflect the running process, not
        # edits made to the next launch's form.
        running = self.execution_process is not None
        native = (self.execution_mode if running else MODE_LABELS[self.execution_mode_label.get()]) == "native"
        badge = "仅预演 · 不发送键鼠"
        if native:
            badge = "真实执行" if running else "已选真实输入"
        elif running and self.execution_kind == "evaluation":
            badge = "离线评估"
        self.execution_mode_badge.configure(
            text=badge, background="#FFE3CE" if native else "#C9FFF0",
            foreground="#963213" if native else "#045F53")
        self._queue_execution_status_draw()

    def _sync_execution_arming(self):
        native = MODE_LABELS[self.execution_mode_label.get()] == "native"
        if native:
            self.execution_real_fields.pack(fill="x")
            if MODEL_LABELS[self.execution_model_label.get()] == "scripted":
                self.execution_model_label.set(next(k for k, value in MODEL_LABELS.items() if value == "gui-vla"))
            self.execution_source_label.set(next(k for k, value in SOURCE_LABELS.items() if value == "screen"))
            self.execution_backend.set(next(iter(ENGINE_LABELS)))
        else:
            self.execution_real_fields.pack_forget()
        self._update_execution_note()
        self.execution_arm_check.configure(state="normal" if native else "disabled")
        self.execution_arm_entry.entry.configure(state="normal" if native else "disabled")
        self.execution_start_button.configure(text="开始真实执行" if native else "开始预演")
        if hasattr(self, "execution_mode_badge"):
            self._paint_execution_mode()
        if not native:
            self.execution_allow_real.set(False)
            self.execution_arming_phrase.set("")

    def _refresh_execution_action_protocol_status(self, *_args):
        label = getattr(self, "execution_action_protocol_label", None)
        if label is None:
            return
        try:
            text = execution_action_protocol_status(
                self.execution_model_path.get(), model=MODEL_LABELS[self.execution_model_label.get()])
        except (OSError, ValueError, TypeError):
            text = "操作协议：待选择完整且配置有效的模型；启动前将严格校验。"
        label.configure(text=text)

    def _sync_execution_model(self):
        demo = MODEL_LABELS[self.execution_model_label.get()] == "scripted"
        if demo:
            self.execution_advanced.pack_forget()
            self.execution_quick_guide.pack(fill="x")
            self.execution_rescue.set(next(iter(RESCUE_LABELS)))
            if MODE_LABELS[self.execution_mode_label.get()] != "dry-run":
                self.execution_mode_label.set(next(iter(MODE_LABELS)))
            if SOURCE_LABELS[self.execution_source_label.get()] != "synthetic":
                self.execution_source_label.set(next(iter(SOURCE_LABELS)))
            self.execution_model_options.pack_forget()
            if not self.execution_task.get().strip():
                self.execution_task.set(DEMO_TASK)
        else:
            self.execution_quick_guide.pack_forget()
            self.execution_advanced.pack(fill="x")
            self.execution_model_options.pack(fill="x", before=self.execution_source_anchor)
            if self.execution_task.get().strip() == DEMO_TASK:
                self.execution_task.set("")
        self.execution_model_caption.set("演示模式不加载模型" if demo else
                                         Path(self.execution_model_path.get()).name or "尚未选择")
        self.execution_eval_button.configure(text="演示评估 · 不代表模型质量" if demo else "生成评估报告（前 8 条）")

    def choose_execution_model(self):
        value = filedialog.askdirectory(parent=self.root, title="选择完整模型或训练产物目录")
        if value:
            self.execution_model_path.set(value)
            self.execution_model_label.set(next(label for label, value in MODEL_LABELS.items() if value == "gui-vla"))

    def choose_execution_image(self):
        value = filedialog.askopenfilename(parent=self.root, title="选择本地图片",
                                           filetypes=(("游戏截图", "*.png *.jpg *.jpeg *.webp *.bmp"),))
        if value:
            self.execution_image.set(value)

    def use_training_execution_model(self):
        from guipilot.training.production_checkpoint import find_latest_verified_production_checkpoint
        try:
            self._execution_busy()
            output = self.training_output_dir.get().strip()
            selected = find_latest_verified_production_checkpoint(path_value(output)) if output else None
            if selected is None:
                raise ValueError("训练输出目录没有通过校验的完整检查点，请手动选择模型目录。")
            self.execution_model_path.set(str(selected.artifact_dir.resolve()))
            self.execution_eval_report.set("")
        except Exception as exc:
            messagebox.showerror("无法读取训练产物", str(exc), parent=self.root)

    def use_session_execution_prompt(self):
        state = getattr(self, "review_state", None)
        if state is None:
            messagebox.showinfo("尚未加载素材", "请先在标注页加载素材，再复制其系统提示词。", parent=self.root)
            return
        self.execution_system_text.delete("1.0", "end")
        self.execution_system_text.insert("1.0", state.session["session"]["system_prompt"])

    def choose_execution_report(self):
        value = filedialog.askopenfilename(parent=self.root, title="选择生产会话评估报告", filetypes=(("JSON报告", "*.json"),))
        if value:
            self.execution_eval_report.set(value)

    def choose_execution_eval_session(self):
        value = filedialog.askdirectory(parent=self.root, title="选择评估素材目录")
        if value:
            self.execution_eval_session.set(value)

    def use_loaded_evaluation_session(self):
        state = getattr(self, "review_state", None)
        if state is None:
            messagebox.showinfo("尚未加载素材", "请先在标注页明确加载待评估素材，或选择评估素材目录。", parent=self.root)
            return
        self.execution_eval_session.set(str(state.session_dir))

    def refresh_execution_windows(self):
        try:
            rows = visible_execution_windows(excluded_pid=os.getpid())
            self.execution_windows = {f"0x{r['hwnd']:X} · {r['title']}": r for r in rows}
            self.execution_window_combo.destroy()
            self.execution_window_combo = RoundedDropdown(self.execution_window_host, self.execution_window_label,
                choices=tuple(self.execution_windows) or ("没有可选窗口",), command=self.select_execution_window)
            self.execution_window_combo.pack(fill="x")
            self.execution_window_label.set("")
            self.execution_target_hwnd.set("")
            self.execution_window_caption.set("窗口列表已更新，请重新明确选择目标")
            self.execution_status.set(f"找到{len(rows)}个可见窗口，请明确选择目标")
        except Exception as exc:
            self.execution_status.set(f"窗口列表读取失败：{exc}")

    def select_execution_window(self, _event=None):
        row = self.execution_windows.get(self.execution_window_label.get())
        if row:
            self.execution_target_hwnd.set(hex(row["hwnd"]))
            self.execution_window_caption.set(f"{row['title']}\n物理区域 {row['width']}×{row['height']}，左上({row['left']}, {row['top']})")
            for name, variable in self.execution_viewport.items():
                variable.set(str(row[name]))

    def _execution_config(self):
        self._composer_changed(None)
        source = SOURCE_LABELS[self.execution_source_label.get()]
        image = source == "image"
        if image and not self.execution_image.get().strip():
            raise ValueError("请选择一张用于离线预演的图片")
        hwnd = self.execution_target_hwnd.get().strip() if source == "screen" else ""
        report = self.execution_eval_report.get().strip()
        return ExecutionLaunchConfig(
            model_path=path_value(self.execution_model_path.get().strip() or default_model_path()), task=self.execution_task.get().strip(),
            system_prompt=self.execution_system_text.get("1.0", "end").strip(),
            model=MODEL_LABELS[self.execution_model_label.get()], source="synthetic" if image else source,
            preview_image=path_value(self.execution_image.get()) if image else None,
            executor=MODE_LABELS[self.execution_mode_label.get()], steps=1 if image else int(self.execution_steps.get()),
            action_steps=int(self.execution_action_steps.get()),
            intention_mode=INTENTION_LABELS[self.execution_intention_label.get()],
            max_history_prefix_tokens=int(self.execution_max_history_prefix_tokens.get()),
            max_wall_seconds=float(self.execution_wall_seconds.get()), interval_ms=int(self.execution_interval_ms.get()),
            left=int(self.execution_viewport["left"].get()), top=int(self.execution_viewport["top"].get()),
            capture_width=int(self.execution_viewport["width"].get()), capture_height=int(self.execution_viewport["height"].get()),
            target_hwnd=int(hwnd, 0) if hwnd else None, eval_report=path_value(report) if report else None,
            allow_real_input=self.execution_allow_real.get(), arming_phrase=self.execution_arming_phrase.get().strip(),
            mission=True, profile_pearl=self.execution_profile.get(),
            packed_preview=(MODEL_LABELS[self.execution_model_label.get()] == "gui-vla"
                            and ENGINE_LABELS[self.execution_backend.get()] == "packed"),
            rescue=(RescueSettings() if RESCUE_LABELS[self.execution_rescue.get()] == "off" else
                    RescueSettings(RESCUE_LABELS[self.execution_rescue.get()], self.execution_advisor.get().strip(),
                                   int(self.execution_rescue_budget.get()))))

    def _execution_busy(self):
        for name in ("execution_process", "recording_process", "training_process"):
            process = getattr(self, name, None)
            if process is not None and process.poll() is None:
                raise RuntimeError("请先停止工作台中仍在运行的录制、训练或执行任务")

    def start_execution(self):
        try:
            self._execution_busy()
            config = self._execution_config()
            config.validate()
            if config.rescue.mode != "off":
                if not os.environ.get("OPENAI_API_KEY", "").strip():
                    raise ValueError("请设置 OPENAI_API_KEY 环境变量，重启工作台后再使用救场，或选择关闭。")
                extra = "和目标区域截图" if config.rescue.mode == "image" else "（不含截图）"
                if not messagebox.askyesno(
                        "确认本次任务的远程救场",
                        f"遇到困难时向 OpenAI 发送任务、困难、近期动作摘要{extra}。\n"
                        f"模型：{config.rescue.model}，最多 {config.rescue.budget} 次，按 API 计费。\n"
                        "建议会作为临时子目标交给本地模型。是否继续？", parent=self.root, default="no"):
                    return
            generation = uuid.uuid4().hex
            control = gui_work_dir()/"execution"/(generation+".control.json")
            command = execution_command(config, control_file=control, generation=generation)
            title = "合成动作演示" if config.model == "scripted" else config.model_path.name
            self._launch_execution_job(command, generation, control, kind="execution", mode=config.executor,
                                       summary=f"{title} · 最多 {config.steps} 次观察 / {config.max_wall_seconds:g} 秒")
        except Exception as exc:
            self.execution_status.set(f"启动未通过：{exc}")
            messagebox.showerror("不能启动执行", str(exc), parent=self.root)

    def start_execution_evaluation(self):
        try:
            self._execution_busy()
            model = MODEL_LABELS[self.execution_model_label.get()]
            path = path_value(self.execution_model_path.get())
            session = path_value(self.execution_eval_session.get())
            if not self.execution_eval_session.get().strip() or not (session/"session.json").is_file():
                raise ValueError("请选择有效的评估素材目录")
            if not (path/"config.json").is_file():
                raise ValueError("请选择有效的模型或训练产物目录")
            receipt = path/"guipilot_download_receipt.json"
            if receipt.exists() and json.loads(receipt.read_text(encoding="utf-8")).get("status") != "complete":
                raise ValueError("模型目录尚未下载完成，不能启动评估")
            action_steps = int(self.execution_action_steps.get())
            if not 1 <= action_steps <= 512:
                raise ValueError("最大动作段数应为1至512")
            history_limit = int(self.execution_max_history_prefix_tokens.get())
            if history_limit <= 0:
                raise ValueError("历史前缀上限必须是正整数")
            generation = uuid.uuid4().hex
            output = gui_work_dir()/"execution"/("evaluation-"+generation+".json")
            command = [sys.executable, "-u", "-m", "guipilot.eval_cli", "--model-path", str(path),
                       "--session-dir", str(session), "--limit", "8", "--output", str(output),
                       "--model", model, "--device", "cpu" if model == "scripted" else "cuda",
                       "--action-steps", str(action_steps),
                       "--intention-mode", INTENTION_LABELS[self.execution_intention_label.get()],
                       "--max-history-prefix-tokens", str(history_limit)]
            self._launch_execution_job(command, generation, None, kind="evaluation", mode="dry-run",
                                       summary=("演示评估·CPU·不代表真实模型质量" if model == "scripted" else "生产会话离线评估")
                                               + f" · {path.name} · 数据:{session.name} · 前8条", report_output=output)
        except Exception as exc:
            self.execution_status.set(f"评估未启动：{exc}")
            messagebox.showerror("不能启动评估", str(exc), parent=self.root)

    def _launch_execution_job(self, command, generation, control, *, kind, mode, summary, report_output=None):
        directory = gui_work_dir()/"execution"
        directory.mkdir(parents=True, exist_ok=True)
        env = runtime_cache_environment(os.environ)
        env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        if "--rescue" not in command:
            env.pop("OPENAI_API_KEY", None)
        if "--model" in command and command[command.index("--model")+1] == "scripted":
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        process = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[2], env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.execution_process, self.execution_generation = process, generation
        self.execution_control_file, self.execution_kind, self.execution_mode = control, kind, mode
        self.execution_report_output = report_output
        self.execution_stop_requested = False
        self.execution_last_stop_reason = ""
        if hasattr(self, "execution_metrics"):
            self._reset_mission_display()
        self.execution_status.set("正在启动评估…" if kind == "evaluation" else
                                  "正在启动真实执行；全部门禁通过后仍需切换目标窗口" if mode == "native" else
                                  "正在启动预演 · 不发送任何键鼠输入")
        self.execution_active_summary.set(summary)
        self.execution_start_button.configure(state="disabled")
        self.execution_eval_button.configure(state="disabled")
        self.execution_stop_button.configure(state="normal")
        self._queue_execution_output(generation, f"[{datetime.now():%H:%M:%S}] {summary}")

        def read_output():
            error = None
            try:
                for line in process.stdout:
                    self._queue_execution_output(generation, line.rstrip())
                code = process.wait()
            except Exception as exc:
                error, code = str(exc), process.poll()
            self._post_ui_callback(lambda: self._finish_execution_job(process, generation, code, error))
        self.execution_worker_thread = threading.Thread(target=read_output, name="guipilot-execution-output", daemon=True)
        self.execution_poll_after_id = self.root.after(100, lambda: self._poll_execution_exit(process, generation))
        try:
            self.execution_worker_thread.start()
        except Exception as exc:
            self.execution_worker_thread = None
            self._queue_execution_output(generation, f"日志线程未启动：{exc}；已请求停止，保留进程句柄等待确认")
            self.stop_execution()

    def _poll_execution_exit(self, process, generation):
        self.execution_poll_after_id = None
        if self.execution_process is not process or self.execution_generation != generation:
            return
        worker = self.execution_worker_thread
        if process.poll() is not None and (worker is None or not worker.is_alive()):
            self._finish_execution_job(process, generation, process.poll(), None)
            return
        if getattr(self, "_execution_t0", None) is not None:
            elapsed = int(time.perf_counter() - self._execution_t0)
            clock = f"{elapsed//3600:02d}:{elapsed//60%60:02d}:{elapsed%60:02d}"
            if self.execution_clock != clock:
                self.execution_clock = clock
                self._queue_execution_status_draw()
        self.execution_poll_after_id = self.root.after(100, lambda: self._poll_execution_exit(process, generation))

    def _queue_execution_output(self, generation, line):
        with self.execution_output_lock:
            self.execution_pending_lines.append((generation, line))
            if self.execution_output_callback_pending:
                return
            self.execution_output_callback_pending = True
        self._post_ui_callback(self._flush_execution_output)

    def _reset_mission_display(self):
        self.execution_end_message = ""
        self._execution_t0 = None
        self.execution_clock = ""
        self.execution_demo_card.configure(text="等待第一组动作")
        self.execution_context_label.pack_forget()
        self.execution_stream_box.pack_forget()
        for variable in self.execution_metrics.values():
            variable.set("—")
        self.execution_engine.set("正在准备…")
        self.execution_profile_info.set("仅分析预填充，不启动挖矿。" if self.execution_profile.get() else "分析已关闭")
        self.execution_log.configure(state="normal")
        self.execution_log.delete("1.0", "end")
        self.execution_log.configure(state="disabled")

    def _mission_event(self, event):
        step = event.get("step", 0)
        kind = event["event"]
        metrics = self.execution_metrics
        log = self.execution_log

        def write(label, text, tag):
            elapsed = event["elapsed_ms"] // 1000
            tick = f"{elapsed//60:02d}:{elapsed%60:02d}"
            clock = f"{tick}  #{step}  " if step else f"{tick}  "
            log.insert("end", clock, "clock")
            safe = " ".join(str(text).split())
            log.insert("end", f"{label}   {safe}\n", tag)

        if kind == "ready":
            self._execution_t0 = time.perf_counter() - event["elapsed_ms"]/1000
            self.execution_clock = "00:00:00"
            self.execution_status.set("任务进行中")
            task = event["task"]
            self.execution_active_summary.set(task if len(task) <= 47 else task[:46] + "…")
            window = event["window_ms"]
            engine = event["backend"]
            self._demo_active = engine == "scripted"
            if engine == "scripted":
                self.execution_engine.set("CPU 演示 · 不加载模型")
                self.execution_profile_info.set("演示脚本无真实矩阵，不统计。")
            else:
                self.execution_engine.set(("本机 W4A8 · " if engine == "w4a8" else "本机 PyTorch · ")
                                          + (f"{window} ms 动作窗口" if window else "逐帧推理"))
            metrics["求助"].set("0")
            write("目标", task, "intent")
        elif kind == "focus":
            self.execution_status.set(f"请在 {event['seconds']:g} 秒内切换到目标窗口")
        elif kind == "first":
            metrics["观察"].set(str(step))
            metrics["首词"].set("演示" if self._demo_active else f"{event['first_ms']:.0f} ms")
            if not self.execution_stop_requested:
                self.execution_status.set("正在执行" if self.execution_mode == "native" else "正在预演")
        elif kind == "context":
            self.execution_context.set(
                f"观察时已排队 {event['pending_ms']} ms    ·    历史 {event['history_tokens']:,} 词元")
            if not self.execution_context_label.winfo_manager():
                self.execution_context_label.pack(fill="x", before=self.execution_log_body, padx=12, pady=(0, 6))
        elif kind == "intent":
            self.execution_stream_box.pack_forget()
            write("意图", event["text"] or "直接动作", "intent")
        elif kind == "stream":
            self.execution_stream.set("正在生成   " + " ".join(event["text"].split())[-48:])
            if not self.execution_stream_box.winfo_manager():
                self.execution_stream_box.pack(fill="x", padx=12, pady=(0, 6), before=self.execution_log_body)
        elif kind == "rejected":
            self.execution_stream_box.pack_forget()
            write("未执行 · 原文", event["text"], "warning")
        elif kind == "raw":
            write("短码", event["text"], "raw")
        elif kind == "plan":
            write("计划", event["action"], "plan")
        elif kind == "metrics":
            rate = event.get("decode_tps")
            metrics["推理"].set("演示" if self._demo_active else f"{event['total_ms']:.0f} ms")
            metrics["解码速度"].set(f"{rate:.1f}/s" if rate and not self._demo_active else "—")
            if event.get("late_ms", 0) > 0:
                write("晚到", f"{event['late_ms']} ms", "warning")
        elif kind == "action":
            if self._demo_active:
                self.execution_demo_card.configure(text=event["action"])
            write("已执行" if self.execution_mode == "native" else "已预演", event["action"], "step")
        elif kind == "backend":
            self.execution_profile_info.set(
                f"仅分析 · {event['eligible']} / {event['prefill']} 次预填充满足初筛\n"
                f"最近 {event['last_m']} 词元 · 候选投影 {event['layers']} 个")
        elif kind in ("stalled", "blocked", "retry"):
            self.execution_status.set("等待处理" if kind != "retry" else "正在重新观察")
            write("重试" if kind == "retry" else "受阻", event["reason"], "warning")
        elif kind == "request":
            self.execution_status.set("等待 GPT 建议")
            write("求助", "已释放按键，正在请求建议", "advisor")
        elif kind == "advice":
            metrics["求助"].set(str(event["used"]))
            write("救场建议", event["text"], "advisor")
        elif kind == "hint_expired":
            write("目标", "已结束临时引导，继续原任务", "event")
        elif kind == "end":
            self.execution_stream_box.pack_forget()
            self.execution_context_label.pack_forget()
            self._execution_t0 = None
            elapsed = event["elapsed_ms"] // 1000
            self.execution_clock = f"{elapsed//3600:02d}:{elapsed//60%60:02d}:{elapsed%60:02d}"
            reason = event["reason"]
            metrics["求助"].set(str(event["rescues"]))
            self.execution_last_stop_reason = reason
            self.execution_end_message = {
                "user_stop": "已手动停止", "hotkey_stop": f"已通过 {STOP_HOTKEY} 停止",
                "focus_lost": "目标窗口已改变，自动停止", "needs_user": "已停止 · 需要你处理",
                "observation_limit": "已达到观察次数上限", "advisor_complete": "顾问判断任务完成 · 已停止",
                "wall_time_limit": "已达到时长上限",
                "plan_expired": "动作接续超时 · 已停止并释放按键",
            }.get(reason, "已停止")
            write("结束", self.execution_end_message, "event")
            self.execution_status.set(self.execution_end_message)

    def _flush_execution_output(self):
        with self.execution_output_lock:
            lines = tuple(self.execution_pending_lines)
            self.execution_pending_lines.clear()
            self.execution_output_callback_pending = False
        visible = [line for generation, line in lines if generation == self.execution_generation]
        if not visible:
            return
        self.execution_empty_log.place_forget()
        follow = self.execution_log.yview()[1] >= .99
        self.execution_log.configure(state="normal")
        for line in visible:
            if line.startswith("mission="):
                try:
                    self._mission_event(json.loads(line[8:]))
                except (ValueError, KeyError, TypeError, AttributeError):
                    self.execution_log.insert("end", "无法读取此条执行事件\n", "warning")
                continue
            if line.startswith("execution_stage=loading_model"):
                self.execution_log.insert("end", "正在准备推理引擎…\n", "event")
                continue
            if line.startswith("execution_stage=packing"):
                continue
            if any(flag in line for flag in ("Traceback", "Error:", "失败", "错误", "异常")):
                tag = "warning"
            elif line.startswith("execution_step="):
                tag = "step"
            elif line.startswith(("[", "execution_stage=", "execution_stopped_reason=")):
                tag = "event"
            else:
                tag = ()
            self.execution_log.insert("end", line + "\n", tag)
        count = int(self.execution_log.index("end-1c").split(".")[0])
        if count > 800:
            self.execution_log.delete("1.0", f"{count-800}.0")
        if follow:
            self.execution_log.see("end")
        self.execution_log.configure(state="disabled")
        if self.execution_process is None:
            return
        for line in reversed(visible):
            if line.startswith("mission="):
                break
            if line.startswith("execution_stopped_reason="):
                self.execution_last_stop_reason = line.split("=", 1)[1]
                self.execution_status.set("已达到安全时限，正在退出" if self.execution_last_stop_reason == "wall_time_limit" else "已收到停止请求，正在退出")
                break
            if line.startswith("execution_step="):
                values = dict(part.split("=", 1) for part in line.split() if "=" in part)
                self.execution_status.set(f"已完成第{values.get('execution_step', '?')}步 · 推理{values.get('inference_ms', '?')}ms · 等待{values.get('wait_ms', '?')}ms")
                break
            if line.startswith("execution_stage=packing"):
                fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
                self.execution_status.set(f"W4A8 转换中 · {fields.get('count')} / {fields.get('total')}")
                break
            if line.startswith("execution_stage="):
                self.execution_status.set("模型已就绪，请在5秒内切换到目标窗口" if "focus_target" in line else "正在加载模型，请等待…")
                break

    def _finish_execution_job(self, process, generation, code, error):
        if self.execution_process is not process or self.execution_generation != generation:
            return
        if process.poll() is None:
            self.execution_status.set(f"日志读取中断，进程仍在运行：{error}；请停止并等待")
            self.stop_execution()
            self.root.after(100, lambda: self._finish_execution_job(process, generation, process.poll(), error))
            return
        self._flush_execution_output()
        stopped = self.execution_stop_requested
        kind, report = self.execution_kind, self.execution_report_output
        control_file = self.execution_control_file
        self.execution_process = None
        self.execution_control_file = None
        self.execution_worker_thread = None
        self.execution_stop_requested = False
        if self.execution_poll_after_id is not None:
            self.root.after_cancel(self.execution_poll_after_id)
            self.execution_poll_after_id = None
        self.execution_start_button.configure(state="normal")
        if hasattr(self, "execution_stream_box"):
            self.execution_stream_box.pack_forget()
            self.execution_context_label.pack_forget()
            self._execution_t0 = None
            self.execution_allow_real.set(False)
            self.execution_arming_phrase.set("")
        self.execution_eval_button.configure(state="normal")
        self.execution_stop_button.configure(state="disabled")
        if control_file is not None:
            try:
                control_file.unlink(missing_ok=True)
            except OSError as exc:
                self._queue_execution_output(generation, f"临时停止文件未能清理：{exc}")
        if error or code != 0:
            self.execution_status.set(f"已停止（退出码{code}，详情见日志）" if stopped else f"运行失败（退出码{code}）：请查看日志")
        else:
            reason = getattr(self, "execution_last_stop_reason", "")
            self.execution_status.set("已达到时限并停止" if reason == "wall_time_limit" else
                                      "已停止并完成资源释放" if stopped or reason else "运行完成 · 子进程已退出")
            if getattr(self, "execution_end_message", ""):
                self.execution_status.set(self.execution_end_message)
            if kind == "evaluation" and report is not None:
                try:
                    payload = json.loads(report.read_text(encoding="utf-8"))
                    if payload.get("input_protocol") not in ("qwen_session", "qwen_window_session"):
                        raise ValueError("报告不是生产Qwen会话协议")
                    self.execution_eval_report.set(str(report))
                    accuracy = float(payload.get("control_exact_accuracy", 0.0))
                    self.execution_status.set("演示评估完成 · 不代表真实模型质量，不能用于真实输入武装" if payload.get("model") == "scripted" else
                                              f"评估报告已生成 · 控制完全匹配率{accuracy:.1%}；真实执行要求100%及同模型路径")
                except Exception as exc:
                    self.execution_status.set(f"评估报告不可用：{exc}")
        if self.execution_close_after_exit:
            self.execution_close_after_exit = False
            self.root.after(0, self.on_close)

    def stop_execution(self):
        process = self.execution_process
        if process is None or process.poll() is not None or self.execution_stop_requested:
            return
        try:
            if self.execution_control_file is not None:
                write_execution_stop(self.execution_control_file, self.execution_generation)
        except Exception as exc:
            self.execution_status.set(f"停止请求写入失败：{exc}；进程仍在运行")
            return
        self.execution_stop_requested = True
        self.execution_stop_button.configure(state="disabled")
        self.execution_status.set("已请求停止；等待模型返回，真实输入会优先释放")
        if self.execution_mode == "native":
            return  # Never hard-kill a process which might own held inputs.
        kind, generation = self.execution_kind, self.execution_generation
        def terminate_safe_job():
            try:
                if kind == "evaluation":
                    terminate_process_tree(process)
                else:
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        terminate_process_tree(process)
            except Exception as exc:
                self._queue_execution_output(generation, f"停止未确认：{exc}")
        self.execution_stop_thread = threading.Thread(target=terminate_safe_job, name="guipilot-execution-stop", daemon=True)
        self.execution_stop_thread.start()

    def _execution_close_gate(self) -> bool:
        process = getattr(self, "execution_process", None)
        if process is not None and process.poll() is None:
            self.execution_close_after_exit = True
            self.stop_execution()
            self.status.set("正在停止执行任务；确认进程退出后自动关闭工作台" if getattr(self, "execution_stop_requested", False) else
                            "关闭暂缓：停止请求未写入，请查看执行页错误")
            return False
        return True
