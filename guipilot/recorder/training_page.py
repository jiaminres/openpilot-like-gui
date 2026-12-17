"""训练页构建、训练进程控制和指标可视化。"""

from __future__ import annotations

import json
import math
import os
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import TYPE_CHECKING, Any, Sequence
from guipilot.config_defaults import TRAINING_DEFAULTS, resolved_form_value, resolve_gui_path, training_runtime_environment
from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1
from guipilot.model_training_mode import JOINT
from guipilot.sample_contract import validate_sample_contract
from guipilot.supervision_scope import INCLUDE_START_TOKENS, resolve_supervision_scope, train_start_tokens_for_scope

if TYPE_CHECKING:
    from .desktop_controller import GuiRecorderDesktopApp

from .desktop_widgets import AutoHideScrollbar
from .theme import ACCENT, BORDER, CANVAS, FONT, INK, MUTED, SUBTLE, SURFACE, TEXT
from .aurora import set_panel_heading
from .action_protocol_ui import training_action_protocol_status
from .training_presentation import TrainingProgressView, training_display_log_lines, training_progress_view, recent_log_progress
from .training_controls import (
    MINT, VIOLET, VIOLET_DEEP, VIOLET_SOFT, TrainingScopeDropdown, choice_control,
    LOSS_RAW, TrainingSegments, draw_empty_loss, draw_loss_series, draw_resource_tiles, draw_training_progress,
    clear_loss_hover, refresh_loss_hover, show_loss_at_cursor, show_resource_reading, ui_px,
)
from .loss_chart import chart_loss_is_valid, effective_loss_rows
from .training_table import EFFECTIVE, ALL, TABLE_SCOPE_LABELS, model_compute_kind, training_table_rows
from .continue_training_ui import capture_training_form, restore_training_form
from .processes import terminate_process_tree
from .review_metadata import (
    training_action_space_from_session,
    write_training_action_space,
)
from .review_steps import format_ms
from .training_resources import sample_system_resources
from .training_ui import (
    _compact_training_artifact_line,
    _metrics_payload_has_profile_stage_seconds,
    _read_text_tail_lines,
    build_production_training_command,
    build_training_launch_preflight_command,
    training_launch_preflight_environment,
    training_start_tokens_prefill,
    training_supervision_prefill,
    SUPERVISION_LABELS,
    NATIVE_SUPERVISION_LABELS,
    LOSS_WEIGHTING_LABELS,
    training_loss_weighting_prefill,
    training_loss_weighting_label_for_value,
    FROZEN_COMPUTE_LABELS,
    compute_status,
    training_subprocess_log_path,
    inspect_session_training_sequence,
    training_profile_config_line,
    training_parameter_policy_label,
    training_accumulation_status_line,
    training_cache_status_lines,
    training_history_prefix_status_lines,
    training_streaming_status_summary_lines,
    training_streaming_memory_detail_lines,
    training_profile_summary_lines_from_records,
    training_sequence_summary_cache_key,
    training_status_from_output_lines,
    training_step_time_lines_from_metrics,
    training_execution_progress_lines,
    training_display_step,
    training_phase_markers,
    training_token_weighted_loss_trend,
    LOSS_TREND_HALF_LIFE_TOKENS,
    training_window_loss_status_line,
    training_loss_policy,
    training_loss_definition,
    training_objective_status_lines,
    training_decision_sample_count,
    training_output_head_kind,
    training_output_head_status,
    training_output_head_metric_label,
    training_input_initialization_kind,
    training_input_initialization_status,
    TRAINING_MODE_LABELS,
    training_mode_prefill,
    training_mode_status,
)


def _display_loss_trend(owner, records):
    # Live file readers keep the EMA's full scalar history, even though the
    # raw chart/table retain only a bounded tail. Test/custom record sources
    # can still calculate the same transform directly without a file reader.
    reader = getattr(owner, "_training_loss_ema_reader", None)
    return reader.points if reader is not None else training_token_weighted_loss_trend(records)


def _chart_samples(values: Sequence, limit: int, value, group=None) -> list:
    """Keep both extremes and chronological endpoints of each visual bucket."""
    if len(values) <= limit:
        return list(values)
    chunk_size = math.ceil(len(values) / max(1, limit // 4))
    indices: set[int] = set()
    for start in range(0, len(values), chunk_size):
        end = min(start + chunk_size, len(values))
        bucket = range(start, end)
        indices.update((start, end - 1, min(bucket, key=lambda i: value(values[i])),
                        max(bucket, key=lambda i: value(values[i]))))
    if group is not None:
        previous = group(values[0])
        for i, row in enumerate(values[1:], 1):
            current = group(row)
            if previous != current:
                indices.update((i-1, i))
            previous = current
    return [values[i] for i in sorted(indices)]


@dataclass(frozen=True, slots=True)
class _TrainingSourceRebindSnapshot:
    generation: int
    source: Path
    output: Path
    run_identity: tuple[Any, ...]
    global_step: int
    source_metadata: Any
    restart_data_phase: bool = False


def _training_source_rebind_snapshot(argv: Sequence[str], generation: int) -> _TrainingSourceRebindSnapshot | None:
    """Capture the actual launch source, never a later editable form value."""
    if "--model-path" not in argv or "--output-dir" not in argv:
        return None
    source = resolve_gui_path(argv[argv.index("--model-path")+1])
    output = resolve_gui_path(argv[argv.index("--output-dir")+1])
    if source.parent != output or not (source/"guipilot_production_manifest.json").is_file():
        return None
    from guipilot.training.production_checkpoint import (
        checkpoint_run_identity, is_production_checkpoint_metadata_verified,
        load_production_checkpoint_manifest,
    )
    metadata = load_production_checkpoint_manifest(source)
    if not is_production_checkpoint_metadata_verified(metadata):
        raise ValueError("启动来源检查点未通过校验，不能建立安全恢复快照")
    identity = checkpoint_run_identity(metadata)
    if identity is None or not metadata.training_state.get("training_run_id"):
        return None  # Unknown run identity must never authorize automatic edits.
    return _TrainingSourceRebindSnapshot(generation, source, output, identity, metadata.global_step, metadata,
                                         "--restart-data-phase" in argv)


def _checkpoint_can_replace_gui_source(snapshot: _TrainingSourceRebindSnapshot, selected: Any) -> bool:
    from guipilot.training.production_checkpoint import data_phase_receipt_proves_source, same_checkpoint_trajectory

    if (selected is None or not selected.verified or selected.artifact_dir.resolve().parent != snapshot.output
            or selected.global_step <= snapshot.global_step):
        return False
    return (same_checkpoint_trajectory(snapshot.source_metadata, selected)
            or data_phase_receipt_proves_source(selected, snapshot.source_metadata, allow_pruned_source=True))


class TrainingPageMixin:
    """构造训练工作区，管理生产训练子进程并绘制轻量指标图表。"""

    def _render_training_page(self: GuiRecorderDesktopApp) -> None:
        """在训练页可见时用同一轮指标缓存刷新三个视图。"""

        # ------------------------------- 消费延迟重绘句柄 -------------------------------

        # 当前空闲回调已经触发，先清空 ID 供关闭流程和后续页面切换判断。
        self.training_page_render_after_id = None

        # ------------------------------- 跳过隐藏页面 -------------------------------

        # 快速切回其它页面或关闭窗口时，不启动隐藏页的数据摘要任务。
        if self._closing or self.current_page != "training":
            return

        # ------------------------------- 刷新训练视图 -------------------------------

        # 三个训练视图共享同一轮指标缓存，依次重绘不会重复读取 JSONL。
        self.render_training_loss_canvas()
        self.render_training_timeline_canvas()
        self.render_training_memory_canvas()

    def _build_training_tab(self: GuiRecorderDesktopApp) -> None:
        """Independent configuration and metrics panes; neither can hide the launch controls."""
        from guipilot.window_policy import DEFAULT_PREDICTION_WINDOW_MS, PREDICTION_WINDOWS_MS

        root = tk.Frame(self.training_tab, background=CANVAS)
        root.pack(fill="both", expand=True, padx=16, pady=14)
        def px(value):
            return ui_px(root, value)
        control_h = max(34, root.winfo_pixels("14p") + 13)
        rail_width = min(374, 324 + 4 * (control_h - 34))
        rail_shell, rail = self._rounded_container(root, width=rail_width, fill=SURFACE, bg=CANVAS,
                                                  radius=14, border=BORDER, pad=8)
        rail_shell.pack(side="left", fill="y", padx=(0, 14))
        rail.pack_propagate(False)
        self.training_action_representation = NATIVE_TEXT_V1
        self.training_action_protocol_label = None
        self.training_status_box = None

        def btn(parent, label, callback, *, width=None, height=32, primary=False, quiet=False):
            button = self.record_button(parent, label, callback, primary=primary)
            button.configure(height=px(height), **({"width": px(width)} if width else {}))
            if quiet:
                button.configure(background=SURFACE, activebackground=VIOLET_SOFT, foreground=ACCENT,
                                 activeforeground=VIOLET_DEEP, highlightbackground=SURFACE)
            return button

        def caption(parent, text):
            return tk.Label(parent, text=text, bg=SURFACE, fg=TEXT, font=(FONT, -px(14)),
                            anchor="w", borderwidth=0, padx=0, pady=0)

        # Keep primary actions visible even if the monitor is short or Windows uses a large font.
        rail_footer = tk.Frame(rail, background=SURFACE)
        rail_footer.pack(side="bottom", fill="x", padx=11, pady=(0, 7))
        tk.Frame(rail_footer, height=1, bg=BORDER).pack(fill="x", pady=(4, 9))
        self.training_start_button = btn(rail_footer, "开始训练", self.start_training, primary=True, height=39)
        self.training_start_button.pack(fill="x", pady=(0, 7))
        actions = tk.Frame(rail_footer, bg=SURFACE)
        actions.pack(fill="x")
        self.training_resume_button = btn(actions, "继续训练", self.resume_training, height=35)
        self.training_resume_button.configure(background=VIOLET_SOFT, activebackground="#E2E4FF",
            foreground=VIOLET_DEEP, activeforeground=VIOLET_DEEP, highlightbackground="#D7D8FF")
        self.training_resume_button.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.training_stop_button = btn(actions, "停止训练", self.stop_training, height=35)
        self.training_stop_button.configure(state="disabled", background="#FEF1F3", activebackground="#FFE2E8",
            foreground="#B6354E", activeforeground="#9E2540", highlightbackground="#F4CBD2")
        self.training_stop_button.pack(side="left", fill="x", expand=True)

        header = tk.Frame(rail, background=SURFACE)
        header.pack(fill="x", padx=11, pady=(7, 9))
        top = tk.Frame(header, bg=SURFACE)
        top.pack(fill="x")
        set_panel_heading(top, "训练配置", "training", size=12).pack(side="left")
        btn(top, "重置参数", self.reset_training_defaults, width=86, quiet=True).pack(side="right")
        self.training_settings_view = tk.StringVar(master=rail, value="main")
        rail_scroll = tk.Canvas(rail, bg=SURFACE, highlightthickness=0, bd=0, yscrollincrement=px(22))
        training_scrollbar = AutoHideScrollbar(rail, orient="vertical", width=9, command=rail_scroll.yview,
                                              relief="flat", bd=0, highlightthickness=0)
        rail_scroll.configure(yscrollcommand=training_scrollbar.set)
        training_scrollbar.pack(side="right", fill="y", padx=(0, 1))
        rail_scroll.pack(side="left", fill="both", expand=True, padx=(11, 5))
        rail_inner = tk.Frame(rail_scroll, background=SURFACE)
        rail_window = rail_scroll.create_window(0, 0, anchor="nw", window=rail_inner)
        pages = {name: tk.Frame(rail_inner, bg=SURFACE) for name in ("main", "advanced")}

        def switch_page():
            for page in pages.values():
                page.pack_forget()
            pages[self.training_settings_view.get()].pack(fill="x", pady=(0, 12))
            rail_scroll.yview_moveto(0)

        self.training_settings_tabs = TrainingSegments(header, self.training_settings_view,
            (("main", "常用设置"), ("advanced", "高级参数")), command=switch_page)
        self.training_settings_tabs.pack(fill="x", pady=(8, 0))
        rail_inner.bind("<Configure>", lambda _e: rail_scroll.configure(scrollregion=rail_scroll.bbox("all")))
        rail_scroll.bind("<Configure>", lambda e: rail_scroll.itemconfigure(rail_window, width=max(1, e.width)))
        main, advanced = pages["main"], pages["advanced"]
        switch_page()

        def entry(parent, variable, *, path=False):
            field = self._record_entry(parent, variable, path_field=path)
            field.configure(width=80, height=control_h)
            return field

        def divider(parent):
            tk.Frame(parent, bg="#E8ECF6", height=1).pack(fill="x", pady=(12, 6))

        def fields(parent, left, right):
            row = tk.Frame(parent, bg=SURFACE)
            row.pack(fill="x", pady=(6, 0))
            containers = []
            for i, (label, variable) in enumerate((left, right)):
                row.grid_columnconfigure(i, weight=1, uniform="settings")
                box = tk.Frame(row, bg=SURFACE)
                box.grid(row=0, column=i, sticky="ew", padx=(0, 5) if i == 0 else (5, 0))
                caption(box, label).pack(fill="x", pady=(0, 3))
                if variable is not None:
                    entry(box, variable).pack(fill="x")
                containers.append(box)
            return containers

        def directory(label, variable):
            caption(main, label).pack(fill="x", pady=(8, 3))
            row = tk.Frame(main, bg=SURFACE)
            row.pack(fill="x")
            browse = btn(row, "选择", lambda: self._choose_training_directory(variable), width=57)
            browse.configure(height=control_h, background="#F4F6FC", highlightbackground="#E1E6F3",
                             activebackground=VIOLET_SOFT, foreground=ACCENT)
            browse.pack(side="right", padx=(6, 0))
            entry(row, variable, path=True).pack(fill="x", expand=True)

        session_row = tk.Frame(main, bg=SURFACE)
        session_row.pack(fill="x")
        caption(session_row, "录制会话").pack(side="left")
        btn(session_row, "清空", self.clear_training_session_dirs, width=52, height=28,
            quiet=True).pack(side="right")
        btn(session_row, "添加会话", self.add_training_session_dir, width=83, height=28,
            quiet=True).pack(side="right")
        entry(main, self.training_session_dirs, path=True).pack(fill="x")
        directory("模型或检查点", self.training_model_path)
        directory("输出目录", self.training_output_dir)
        self.training_inherit_optimizer_button = choice_control(main, "继承优化器", self.training_inherit_optimizer)
        self.training_inherit_optimizer_button.pack(anchor="w", pady=(6, 0))
        divider(main)

        scope, window = fields(main, ("监督范围", None), ("操作合并 · ms", None))
        self.training_supervision_scope_label = tk.StringVar(master=rail,
            value=NATIVE_SUPERVISION_LABELS[INCLUDE_START_TOKENS])
        self.training_train_start_tokens_button = TrainingScopeDropdown(
            scope, self.training_supervision_scope_label, choices=tuple(NATIVE_SUPERVISION_LABELS.values()),
            command=self._on_training_start_tokens_changed)
        self.training_train_start_tokens_button.configure(height=control_h)
        self.training_train_start_tokens_button.pack(fill="x")
        self.training_prediction_window_ms = getattr(self, "recording_prediction_window_ms", None)
        if self.training_prediction_window_ms is None:
            self.training_prediction_window_ms = tk.StringVar(master=rail, value=str(DEFAULT_PREDICTION_WINDOW_MS))
        self.training_window_button = TrainingScopeDropdown(
            window, self.training_prediction_window_ms,
            choices=tuple(map(str, PREDICTION_WINDOWS_MS)), command=self._on_training_plan_limit_changed)
        self.training_window_button.configure(height=control_h)
        self.training_window_button.pack(fill="x")
        self.training_prediction_window_ms.trace_add("write", self._on_training_plan_limit_changed)
        fields(main, ("目标轮数", self.training_target_epochs), ("历史前缀 · 词元", self.training_max_context_tokens))
        fields(main, ("微批大小", self.training_micro_batch_size), ("梯度累积", self.training_gradient_accumulation_steps))
        fields(main, ("保存间隔 · 有效窗", self.training_full_save_interval_windows),
               ("常驻层数 R", self.training_max_resident_layers))

        set_panel_heading(advanced, "训练与显存", "sliders", size=10).pack(anchor="w", pady=(4, 1))
        self.training_frozen_compute = tk.StringVar(master=rail, value=FROZEN_COMPUTE_LABELS["bf16"])
        caption(advanced, "训练计算模式").pack(fill="x", pady=(8, 3))
        self.training_compute_button = TrainingScopeDropdown(
            advanced, self.training_frozen_compute, choices=tuple(FROZEN_COMPUTE_LABELS.values()),
            command=self._on_training_plan_limit_changed)
        self.training_compute_button.configure(height=control_h)
        self.training_compute_button.pack(fill="x")
        self.training_mx_attention = tk.BooleanVar(master=rail, value=False)
        self.training_mx_attention_button = choice_control(
            advanced, "MXFP8 文本注意力 · 实验", self.training_mx_attention)

        def sync_compute_hint(*_):
            if self.training_frozen_compute.get() == FROZEN_COMPUTE_LABELS["bf16"]:
                self.training_mx_attention.set(False)
                self.training_mx_attention_button.pack_forget()
            else:
                self.training_mx_attention_button.pack(after=self.training_compute_button, anchor="w", pady=(7, 0))

        self.training_frozen_compute.trace_add("write", sync_compute_hint)
        fields(advanced, ("学习率", self.training_learning_rate), ("锁页预算 · GiB", self.training_pinned_frozen_parameter_gb))
        caption(advanced, "最大步数 · 0 表示按轮数完成").pack(fill="x", pady=(9, 3))
        entry(advanced, self.training_max_steps).pack(fill="x")
        choice_control(advanced, "视觉激活重算", self.training_native_vision_checkpointing).pack(anchor="w", pady=(7, 0))
        divider(advanced)
        set_panel_heading(advanced, "LoRA 秩", "layers", size=10).pack(anchor="w", pady=(4, 1))
        fields(advanced, ("注意力", self.training_lora_rank), ("Dense MLP", self.training_dense_mlp_lora_rank))
        fields(advanced, ("MoE 共享 MLP", self.training_shared_mlp_lora_rank),
               ("MoE 每个专家", self.training_expert_lora_rank))
        divider(advanced)
        choice_control(advanced, "输出调试计时", self.training_debug_profile).pack(anchor="w", pady=(5, 0))
        caption(advanced, "计时采样步数").pack(fill="x", pady=(7, 3))
        entry(advanced, self.training_profile_steps).pack(fill="x")
        rail_footer.lift()

        def wheel(event):
            if event.delta:
                rail_scroll.yview_scroll((-1 if event.delta > 0 else 1)*max(1, abs(event.delta)//60), "units")
            return "break"

        self._bind_mousewheel_tree(rail_scroll, wheel)

        center_host = tk.Frame(root, background=CANVAS)
        center_host.pack(side="left", fill="both", expand=True)
        self.training_center_canvas = tk.Canvas(center_host, background=CANVAS, highlightthickness=0,
                                               bd=0, yscrollincrement=1)
        center_scrollbar = AutoHideScrollbar(center_host, orient="vertical", width=10,
            command=self.training_center_canvas.yview, relief="flat", bd=0, highlightthickness=0)
        self.training_center_canvas.configure(yscrollcommand=center_scrollbar.set)
        self.training_center_canvas.pack(side="left", fill="both", expand=True)
        center_scrollbar.pack(side="right", fill="y", before=self.training_center_canvas)
        center = tk.Frame(self.training_center_canvas, background=CANVAS)
        self.training_center_content = center
        center_window = self.training_center_canvas.create_window(0, 0, anchor="nw", window=center)

        timeline_shell = tk.Frame(center, height=144, background=CANVAS)
        timeline_shell.pack(fill="x", pady=(0, 7))
        self.training_timeline_shell = timeline_shell
        timeline_shell.pack_propagate(False)
        self.training_timeline_canvas = tk.Canvas(
            timeline_shell, background=CANVAS, highlightthickness=0, bd=0, height=88,
        )
        self.training_timeline_canvas.pack(fill="both", expand=True)
        self.training_timeline_title = tk.Label(self.training_timeline_canvas, text="训练进度", fg=VIOLET_DEEP,
            bg=SURFACE, font=(FONT, -px(14), "bold"), bd=0, padx=0, pady=0, highlightthickness=0)
        self.training_timeline_canvas.bind("<Configure>", self.render_training_timeline_canvas)

        loss_shell, loss_panel = self._rounded_container(center, fill=SURFACE, bg=CANVAS,
                                                         radius=14, border=BORDER, pad=8)
        self.training_loss_shell = loss_shell
        loss_shell.pack(fill="both", expand=True, pady=(0, 8))
        loss_toolbar = tk.Frame(loss_panel, background=SURFACE)
        loss_toolbar.pack(fill="x", padx=12, pady=(4, 3))
        set_panel_heading(loss_toolbar, "损失曲线", "chart", size=12).pack(side="left")
        self.training_loss_range = tk.StringVar(master=center, value="全部")
        self.training_chart_range_control = TrainingSegments(
            loss_toolbar, self.training_loss_range, (("全部", "全部"), ("最近 160 个有效步", "近 160 步")),
            command=self.render_training_loss_canvas, width=px(170))
        self.training_loss_canvas = tk.Canvas(loss_panel, background=SURFACE, bd=0, highlightthickness=0,
                                             height=172)
        self.training_loss_canvas.pack(fill="both", expand=True, padx=12, pady=(0, 6))
        self.training_loss_table = tk.Frame(loss_panel, background=SURFACE)
        self.training_history_end = None
        self.training_history_status = tk.StringVar(master=center)
        self.training_history_step = tk.StringVar(master=center)
        self.training_history_scope = tk.StringVar(master=center, value=EFFECTIVE)
        self.training_history_notice = ""
        self._training_table_open = True
        self._training_has_records = False

        def toggle_details():
            self._training_table_open = not self._training_table_open
            show_table(self._training_has_records)

        self.training_table_toggle = btn(loss_toolbar, "收起明细", toggle_details, width=91, quiet=True)
        history_toolbar = tk.Frame(self.training_loss_table, background=SURFACE)
        history_toolbar.grid(row=0, column=0, columnspan=7, sticky="ew", pady=(0, 6))
        scope_row = tk.Frame(history_toolbar, bg=SURFACE)
        scope_row.grid(row=0, column=0, sticky="w")
        history_toolbar.grid_columnconfigure(1, weight=1)
        self.training_history_scope_buttons = {}
        for scope_value, label in TABLE_SCOPE_LABELS.items():
            button = btn(scope_row, label, lambda s=scope_value: self._set_training_history_scope(s),
                         width=51, height=30)
            button.pack(side="left", padx=(0, 3))
            self.training_history_scope_buttons[scope_value] = button
        status_label = tk.Label(history_toolbar, textvariable=self.training_history_status, anchor="w",
            bg=SURFACE, fg=MUTED, justify="left", font=(FONT, -px(13)), borderwidth=0)
        status_label.grid(row=0, column=1, sticky="ew", padx=6)
        history_nav = tk.Frame(history_toolbar, background=SURFACE)
        history_nav.grid(row=0, column=2, sticky="e")
        for caption_text, direction, width in (("更早", -1, 55), ("较新", 1, 55), ("回到最新", 0, 85)):
            button = btn(history_nav, caption_text, lambda d=direction: self._navigate_training_history(d),
                         width=width, height=30)
            button.pack(side="left", padx=(0, 3))
        step_entry = entry(history_nav, self.training_history_step)
        step_entry.configure(width=px(76), height=control_h)
        step_entry.pack(side="left", padx=(6, 0))
        step_entry.entry.bind("<Return>", lambda _event: self._jump_training_history())
        btn(history_nav, "定位", self._jump_training_history, width=51, height=30, quiet=True).pack(side="left")

        def fit_history_toolbar(event):
            free = event.width - scope_row.winfo_reqwidth() - 20
            wrap = free - history_nav.winfo_reqwidth()
            stacked = wrap < px(159)
            target = max(90, free if stacked else wrap)
            if status_label.winfo_pixels(status_label.cget("wraplength")) != target:
                status_label.configure(wraplength=target)
            if int(history_nav.grid_info()["row"]) != int(stacked):
                if stacked:
                    history_nav.grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 0))
                else:
                    history_nav.grid(row=0, column=2, columnspan=1, sticky="e", pady=0)
        history_toolbar.bind("<Configure>", fit_history_toolbar)
        self._refresh_training_history_scope_buttons()

        for column, heading in enumerate(("步数", "轮次", "位置", "损失", "训练段", "整步", "会话")):
            self.training_loss_table.grid_columnconfigure(column, weight=2 if column == 6 else 1, uniform="loss")
            tk.Label(self.training_loss_table, text=heading, bg="#F2F5FD", fg="#525E7E", font=(FONT, -px(13), "bold"),
                     anchor="w", width=1, padx=8, pady=3, bd=0).grid(row=1, column=column, sticky="ew")

        self.training_loss_row_vars = tuple(tuple(tk.StringVar(master=center) for _ in range(7)) for _ in range(6))
        for i, variables in enumerate(self.training_loss_row_vars):
            for column, variable in enumerate(variables):
                value_color = VIOLET_DEEP if column == 3 else INK if column == 0 else TEXT
                tk.Label(self.training_loss_table, textvariable=variable, bg=SURFACE if i%2 == 0 else "#F8FAFF",
                    fg=value_color, font=(FONT, -px(13)), anchor="w", width=1, padx=8, pady=2, bd=0
                    ).grid(row=i+2, column=column, sticky="ew")
        self._training_detail_cells = tuple(w for w in self.training_loss_table.grid_slaves() if w is not history_toolbar)
        self._training_detail_visible = True

        # The compact resource grid is live when idle as well as during training.
        utility_row = tk.Frame(center, background=CANVAS)
        utility_row.pack(fill="x")
        resources_shell, resources_panel = self._rounded_container(
            utility_row, width=px(314), height=180, fill=SURFACE, bg=CANVAS, radius=12, border=BORDER, pad=8)
        resources_shell.pack(side="left", fill="both", padx=(0, 10))
        self.training_resources_shell = resources_shell
        self.training_resources_panel = resources_panel
        self.training_resources_title = set_panel_heading(resources_panel, "实时资源", "resources", size=11)
        self.training_resources_title.pack(anchor="w", padx=11, pady=(4, 4))
        self.training_memory_canvas = tk.Canvas(
            resources_panel, background=SURFACE, bd=0, highlightthickness=0, height=128)
        self.training_memory_canvas.pack(fill="both", expand=True, padx=10, pady=(0, 2))

        logs_shell, logs_panel = self._rounded_container(
            utility_row, height=180, fill=SURFACE, bg=CANVAS, radius=12, border=BORDER, pad=8)
        logs_shell.pack(side="left", fill="both", expand=True)
        self.training_logs_panel = logs_panel
        log_heading = tk.Frame(logs_panel, bg=SURFACE)
        log_heading.pack(fill="x", padx=11, pady=(4, 6))
        set_panel_heading(log_heading, "训练日志", "log", size=11).pack(side="left")
        self.training_compute_status = tk.Label(log_heading, text="", bg=SURFACE, fg=MUTED,
                                                font=(FONT, 9), anchor="e")
        self.training_compute_status.pack(side="right", fill="x", expand=True)
        output_frame = tk.Frame(logs_panel, bg="#F6F8FD", padx=10, pady=7)
        output_frame.pack(fill="both", expand=True, padx=11, pady=(0, 8))
        output_scrollbar = AutoHideScrollbar(
            output_frame, orient="vertical", width=10, relief="flat", bd=0, highlightthickness=0)
        output_scrollbar.pack(side="right", fill="y")
        self.training_output_box = tk.Text(output_frame, height=5, background="#F6F8FD", foreground=TEXT,
            relief="flat", borderwidth=0, highlightthickness=0, wrap="word",
            font=(FONT, -px(13)), spacing1=2, spacing3=3, yscrollcommand=output_scrollbar.set)
        self.training_output_box.pack(side="left", fill="both", expand=True)
        output_scrollbar.configure(command=self.training_output_box.yview)
        for name, color in (("timestamp", MUTED), ("saved", MINT), ("warning", "#99570B"), ("failure", "#B83D48")):
            self.training_output_box.tag_configure(name, foreground=color)
        self.training_output_box.insert("1.0", "等待训练输出", "timestamp")
        self.training_output_box.configure(state="disabled")

        def sync_center_geometry(_event=None):
            if getattr(self, "_closing", False) or not center.winfo_exists():
                return
            viewport = self.training_center_canvas
            width = max(1, viewport.winfo_width())
            minimum = int(timeline_shell.cget("height")) + int(loss_shell.cget("height")) + 15
            minimum += max(int(resources_shell.cget("height")), int(logs_shell.cget("height")))
            height = max(minimum, viewport.winfo_height())
            viewport.itemconfigure(center_window, width=width, height=height)
            viewport.configure(scrollregion=(0, 0, width, height))

        def size_training_cards():
            if getattr(self, "_closing", False) or not loss_shell.winfo_exists():
                return
            timeline_shell.configure(height=px(108))
            table_h = self.training_loss_table.winfo_reqheight()+4 if self.training_loss_table.winfo_manager() else 0
            loss_shell.configure(height=loss_toolbar.winfo_reqheight() + table_h + px(157) + 32)
            sync_center_geometry()

        def show_table(has_records):
            self._training_has_records = bool(has_records)
            opened = bool(has_records and self._training_table_open)
            if opened:
                self.training_loss_table.pack(side="bottom", before=self.training_loss_canvas,
                                              fill="x", padx=12, pady=(0, 4))
            else:
                self.training_loss_table.pack_forget()
            if has_records:
                self.training_chart_range_control.pack(side="right")
                self.training_table_toggle.pack(side="right", padx=(6, 7))
                self.training_table_toggle.configure(text="收起明细" if opened else "展开明细")
            else:
                self.training_chart_range_control.pack_forget()
                self.training_table_toggle.pack_forget()
            size_training_cards()

        self._sync_training_center_geometry = sync_center_geometry
        self._show_training_table = show_table
        self.training_center_canvas.bind("<Configure>", sync_center_geometry)
        self.training_loss_canvas.bind("<Configure>", self.render_training_loss_canvas)
        self.training_memory_canvas.bind("<Configure>", self.render_training_memory_canvas)
        self.training_memory_canvas.bind("<Motion>", show_resource_reading)
        self.training_memory_canvas.bind("<Leave>", lambda _e: self.training_memory_canvas.delete("hover"))
        self.training_loss_table.bind("<Configure>", lambda _event: self.root.after_idle(size_training_cards))
        self.training_loss_canvas.bind("<Motion>", show_loss_at_cursor)
        self.training_loss_canvas.bind("<Leave>", clear_loss_hover)
        show_table(False)
        self.root.after_idle(size_training_cards)

        def scroll_training_center(event):
            if event.delta:
                self.training_center_canvas.yview_scroll(
                    (-1 if event.delta > 0 else 1)*max(1, round(abs(event.delta)*.5)), "units")
            return "break"

        def bind_center_scroll(widget):
            if not isinstance(widget, (tk.Text, tk.Scrollbar)):
                widget.bind("<MouseWheel>", scroll_training_center, add="+")
            for child in widget.winfo_children():
                bind_center_scroll(child)
        bind_center_scroll(center)
        self.training_output_dir.trace_add("write", self._on_training_output_directory_changed)
        self._bind_training_display_config_traces()

    def _bind_training_display_config_traces(self):
        native = getattr(self, "training_action_representation", None) == NATIVE_TEXT_V1
        if not native and hasattr(self, "training_training_mode"):
            self.training_model_path.trace_add("write", self._on_training_mode_model_changed)
            self._on_training_mode_model_changed()
        if hasattr(self, "training_output_head_policy_label"):
            self.training_model_path.trace_add("write", self._refresh_training_output_head_policy)
            self._refresh_training_output_head_policy()
        if hasattr(self, "training_input_initialization_label"):
            self.training_model_path.trace_add("write", self._refresh_training_input_initialization)
            self._refresh_training_input_initialization()
        if hasattr(self, "training_action_protocol_label"):
            for name in ("training_model_path", "training_start_new_data_phase"):
                variable = getattr(self, name, None)
                if variable is not None:
                    variable.trace_add("write", self._refresh_training_action_protocol_status)
            self._refresh_training_action_protocol_status()
        if hasattr(self, "training_model_path") and hasattr(self, "training_train_start_tokens"):
            self.training_model_path.trace_add("write", self._on_training_start_tokens_model_changed)
            self._on_training_start_tokens_model_changed()
        if not native and hasattr(self, "training_model_path") and hasattr(self, "training_loss_weighting"):
            self.training_model_path.trace_add("write", self._on_training_loss_weighting_model_changed)
            self._on_training_loss_weighting_model_changed()
        self.training_max_steps.trace_add("write", self._on_training_plan_limit_changed)
        self.training_debug_profile.trace_add("write", self._on_training_profile_changed)
        self.training_profile_steps.trace_add("write", self._on_training_profile_changed)

    def _refresh_training_output_head_policy(self, *_args):
        label = getattr(self, "training_output_head_policy_label", None)
        if label is None:
            return
        try:
            kind = training_output_head_kind(self.training_model_path.get())
            text = training_output_head_status(kind)
            enabled = kind == "lora"
        except (OSError, ValueError, TypeError):
            text, enabled = "输出头配置待校验；未知或冲突策略不会自动替换。", False
        label.configure(text=text)
        widget = getattr(self, "training_head_lora_rank_entry", None)
        if widget is not None:
            widget.entry.configure(state="normal" if enabled else "disabled")

    def _refresh_training_input_initialization(self, *_args):
        label = getattr(self, "training_input_initialization_label", None)
        if label is None:
            return
        try:
            text = training_input_initialization_status(
                training_input_initialization_kind(self.training_model_path.get()))
        except (OSError, ValueError, TypeError):
            text = "输入初始化配置待校验；未知或冲突声明不会自动重置。"
        label.configure(text=text)

    def _refresh_training_action_protocol_status(self, *_args):
        label = getattr(self, "training_action_protocol_label", None)
        if label is None:
            return
        active = getattr(self, "training_active_action_protocol_status", None)
        if getattr(self, "training_process", None) is not None and active:
            label.configure(text=active)
            return
        try:
            text = training_action_protocol_status(
                resolved_form_value(self.training_model_path.get(), "model_path"),
                start_new_data_phase=bool(self.training_start_new_data_phase.get()))
        except (OSError, ValueError, TypeError):
            text = "操作协议：待选择完整且配置有效的模型；启动前将严格校验。"
        label.configure(text=text)

    def _on_training_mode_changed(self):
        label = self.training_training_mode_label.get()
        self.training_training_mode.set(next(mode for mode, text in TRAINING_MODE_LABELS.items() if text == label))
        self.training_training_mode_explicit = True
        self._refresh_training_mode_status()

    def _on_training_mode_model_changed(self, *_args):
        if not getattr(self, "training_training_mode_explicit", True):
            try:
                mode = training_mode_prefill(self.training_model_path.get(),
                    requested=self.training_training_mode.get(), explicit=False)
            except (OSError, ValueError, TypeError):
                mode = self.training_training_mode.get()
            self.training_training_mode.set(mode)
            self.training_training_mode_label.set(TRAINING_MODE_LABELS[mode])
        self._refresh_training_mode_status()

    def _refresh_training_mode_status(self, *_args):
        label = getattr(self, "training_mode_description_label", None)
        if label is None:
            return
        try:
            text = training_mode_status(self.training_model_path.get(), requested=self.training_training_mode.get(),
                start_new_data_phase=bool(self.training_start_new_data_phase.get()))
        except (OSError, ValueError, TypeError):
            text = "训练模式待源模型校验；继续训练不会静默切换参数组。"
        label.configure(text=text)

    def _on_training_start_tokens_changed(self):
        self.training_train_start_tokens_explicit = True
        if hasattr(self, "training_supervision_scope_label"):
            scope = self._selected_supervision_scope()
            self.training_train_start_tokens.set(train_start_tokens_for_scope(scope))

    def _selected_supervision_scope(self) -> str:
        label = self.training_supervision_scope_label.get()
        for scope, text in self._training_scope_labels().items():
            if text == label:
                return scope
        raise ValueError("请选择有效的监督范围")

    def _training_scope_labels(self):
        return (NATIVE_SUPERVISION_LABELS if getattr(self, "training_action_representation", None) == NATIVE_TEXT_V1
                else SUPERVISION_LABELS)

    def _on_training_loss_weighting_changed(self):
        self.training_loss_weighting.set(LOSS_WEIGHTING_LABELS[self.training_loss_weighting_label.get()])
        self.training_loss_weighting_explicit = True

    def _on_training_loss_weighting_model_changed(self, *_args):
        if (not hasattr(self, "training_loss_weighting")
                or getattr(self, "training_loss_weighting_explicit", True)):
            return
        try:
            value = training_loss_weighting_prefill(
                self.training_model_path.get(), requested=self.training_loss_weighting.get(), explicit=False)
        except (OSError, ValueError):
            return
        self.training_loss_weighting.set(value)
        if hasattr(self, "training_loss_weighting_label"):
            self.training_loss_weighting_label.set(training_loss_weighting_label_for_value(value))

    def _on_training_start_tokens_model_changed(self, *_args):
        if (not hasattr(self, "training_train_start_tokens")
                or getattr(self, "training_train_start_tokens_explicit", True)):
            return
        try:
            if hasattr(self, "training_supervision_scope_label"):
                scope = training_supervision_prefill(self.training_model_path.get())
                labels = self._training_scope_labels()
                if scope not in labels:
                    scope = INCLUDE_START_TOKENS
                self.training_supervision_scope_label.set(labels[scope])
                self.training_train_start_tokens.set(train_start_tokens_for_scope(scope))
                return
            value = training_start_tokens_prefill(
                self.training_model_path.get(), requested=bool(self.training_train_start_tokens.get()),
                explicit=False,
            )
        except (OSError, ValueError):
            # A partially edited path is not a launch. The normal command and
            # short preflight report invalid completed selections explicitly.
            return
        self.training_train_start_tokens.set(value)

    def _on_training_plan_limit_changed(self, *_args):
        if self._closing or self.current_page != "training":
            return
        # Update the already-cached preview immediately. Do not invalidate the
        # recording summary or rescan a large Session for a display-only edit.
        if self.training_process is None:
            latest = self._latest_training_metric()
            summary = getattr(self, "training_summary_cache", None)
            self.training_progress_text.set(self._training_progress_summary(latest, summary))
        if self.training_page_render_after_id is None:
            self.training_page_render_after_id = self.root.after_idle(self._render_training_page)

    def _on_training_profile_changed(self, *_args):
        if not self._closing and self.current_page == "training":
            self._update_training_status_box(self._latest_training_metric())

    def _on_training_output_directory_changed(self, *_args):
        if self.training_process is not None:
            return  # The active run continues to monitor its frozen path.
        output = resolve_gui_path(resolved_form_value(self.training_output_dir.get(), "output_dir"))
        self.training_metrics_path.set(str(output/"qwen-production-session-metrics.jsonl"))
        self.training_metrics_cache_key = None
        self.training_metrics_cache = ()
        self.training_metrics_pending_fresh_run = False
        self.training_latest_full_save_text = "-"
        if not self._closing and self.current_page == "training":
            if self.training_page_render_after_id is None:
                self.training_page_render_after_id = self.root.after_idle(self._render_training_page)

    def render_training_action_space_buttons(self: GuiRecorderDesktopApp) -> None:
        """按当前动作空间刷新绝对/相对坐标按钮的选中样式。"""

        # ------------------------------- 校验控件构造状态 -------------------------------

        # 标注页尚未完成构造时没有 action-space 按钮。
        if not hasattr(self, "absolute_action_space_button"):
            return

        # ------------------------------- 绘制两个模式按钮 -------------------------------

        # 两个元组依次描述动作空间协议值和对应按钮。
        for value, button in (
            ("absolute_pointer", self.absolute_action_space_button),
            ("relative_mouse", self.relative_action_space_button),
        ):
            # 当前 session action space 使用实心按钮表示，其余选项保持中性。
            active = self.training_action_space.get() == value

            # 一次 configure 更新按钮常态、激活态和焦点边框颜色。
            button.configure(
                # 选中项使用产品主色，未选中项保持白底。
                background="#057D86" if active else SURFACE,
                # 鼠标按下时分别使用深主色和浅灰色。
                activebackground="#04626B" if active else SUBTLE,
                # 前景色与背景色保持可读对比。
                foreground=SURFACE if active else INK,
                # activeforeground 保持交互状态下文字对比度。
                activeforeground=SURFACE if active else INK,
                # 焦点边框同时承担选中态描边。
                highlightbackground="#057D86" if active else BORDER,
                # highlightcolor 是按钮获得键盘焦点时的描边色。
                highlightcolor="#057D86" if active else BORDER,
            )

    def set_training_action_space(self: GuiRecorderDesktopApp, value: str) -> None:
        """设置训练动作坐标空间，并同步到当前审核会话元数据。"""

        # ------------------------------- 校验并预览选择 -------------------------------

        # 生产协议只支持绝对指针和相对鼠标两种空间，非法值不能写入 session metadata。
        if value not in ("absolute_pointer", "relative_mouse"):
            raise ValueError(f"unsupported action space: {value}")

        # 先更新按钮，让无审核会话时该设置仍可用于后续训练命令。
        self.training_action_space.set(value)
        self.render_training_action_space_buttons()

        # 没有载入审核会话时只保留当前界面配置。
        if self.review_state is None:
            return

        # ------------------------------- 提交 Session 元数据 -------------------------------

        # action space 只涉及 session metadata，写盘后仅刷新 session.json，不重扫帧和 JSONL。
        try:
            # 先把规范协议值写入当前审核会话。
            write_training_action_space(self.review_state.session_dir, value)

            # 再从磁盘重新载入元数据，保证界面展示的是实际提交结果。
            self._reload_review_session_metadata()
        except Exception as exc:
            # 写入失败时恢复界面选择为磁盘中的现有值。
            self.training_action_space.set(
                training_action_space_from_session(self.review_state.session)
            )

            # 回滚后立即恢复按钮选中样式。
            self.render_training_action_space_buttons()

            # 模态错误框保留具体文件系统或校验异常。
            messagebox.showerror("坐标空间保存失败", str(exc), parent=self.root)
            return

        # ------------------------------- 同步提交结果 -------------------------------

        # 从重载后的 session 读取规范值。
        self.training_action_space.set(
            training_action_space_from_session(self.review_state.session)
        )

        # 刷新按钮和当前动作预览。
        self.render_training_action_space_buttons()
        self.render_selected_step()

        # 状态栏确认写入成功。
        self.status.set("训练坐标空间已保存")

    def add_training_session_dir(self: GuiRecorderDesktopApp) -> None:
        """从目录选择器追加一个不重复的训练会话目录。"""

        # ------------------------------- 计算目录选择起点 -------------------------------

        # 训练数据目录按界面顺序追加，并用分号保存到单个 StringVar。
        initial = self._training_session_dir_list()

        # 优先从最后一个已选目录的父目录打开。
        initialdir = str(
            initial[-1].parent
            if initial
            else Path(self.training_session_dirs.get() or ".").parent
        )

        # ------------------------------- 请求用户选择目录 -------------------------------

        selected = filedialog.askdirectory(
            # 目录选择器从现有训练目录附近打开。
            initialdir=initialdir,
        )

        # 取消选择时不修改表单。
        if not selected:
            return

        # ------------------------------- 去重并发布目录列表 -------------------------------

        # values 保留用户原有目录顺序。
        values = [str(path) for path in initial]

        # 已存在的目录不重复追加。
        if selected not in values:
            # 新目录追加到末尾，保持界面展示和训练参数顺序一致。
            values.append(selected)

        # 分号是训练页单行输入框的持久分隔符。
        self.training_session_dirs.set(";".join(values))

        # 新目录改变训练时间轴摘要。
        self.render_training_timeline_canvas()

    def clear_training_session_dirs(self: GuiRecorderDesktopApp) -> None:
        """清空训练会话目录，并同步清除时间轴摘要。"""

        # ------------------------------- 清空目录状态 -------------------------------

        # 清空目录后立即重绘降级时间轴，不能继续展示旧 session 摘要。
        self.training_session_dirs.set("")

        # ------------------------------- 刷新训练时间轴 -------------------------------

        # 空目录会触发时间轴的未选择数据占位状态。
        self.render_training_timeline_canvas()

    def start_training(self: GuiRecorderDesktopApp) -> None:
        """校验训练表单、构造生产命令并启动训练子进程。"""

        # ------------------------------- 构造生产训练命令 -------------------------------

        # 命令构造和配置错误在创建子进程前同步反馈。
        if self.training_process is not None:
            self.training_status_text.set("训练进程已经在运行")
            return
        if self._training_launch_preflight_busy():
            self.training_status_text.set("正在校验训练配置，请稍候")
            return
        is_continue = bool(getattr(self, "_training_continue_launch", False))
        if not is_continue:
            self._training_continue_request = None
            self._training_restart_source = None
        try:
            if getattr(self, "training_resume_lookup_pending", False):
                raise RuntimeError("正在查找可恢复检查点，请稍候")
            # _training_command 只负责读取表单并返回 argv，不启动外部进程。
            argv = self._training_command(is_continue=is_continue)
        except Exception as exc:
            # 表单错误使用模态对话框提示，不改变现有训练进程状态。
            self._training_configuration_error(str(exc))
            return

        request = getattr(self, "_training_continue_request", None)
        if is_continue and request is not None:
            request["launch_argv"] = tuple(argv)
            request["launch_form"] = capture_training_form(self)

        # ------------------------------- 启动训练子进程 -------------------------------

        # 子进程生命周期和 stdout 读取由统一运行器管理。
        status = (getattr(self, "training_resume_plan_note", "")
                  if getattr(self, "_training_continue_launch", False) else "")
        self._training_continue_launch = False
        self._start_training_launch_preflight(
            # argv 是唯一生产训练入口及其全部 CLI 参数。
            argv,
            # status 是 Popen 成功后展示的首条用户状态。
            status or "训练已启动；优化器按独立选项处理",
            is_continue=is_continue,
        )

    def _training_configuration_error(self, message: str) -> None:
        self._training_continue_launch = False
        messagebox.showerror("训练配置错误", message, parent=self.root)

    def _training_launch_preflight_busy(self) -> bool:
        process = getattr(self, "training_launch_preflight_process", None)
        return bool(getattr(self, "training_launch_preflight_pending", False)
                    or (process is not None and process.poll() is None))

    def _start_training_launch_preflight(self, argv, status, *, is_continue=False) -> None:
        """Start a read-only CPU child; its reader never touches Tk variables."""
        if self._training_launch_preflight_busy() or self.training_process is not None:
            self.training_status_text.set("训练或配置校验正在运行")
            return
        argv = tuple(argv)
        generation = int(getattr(self, "_training_launch_preflight_generation", 0)) + 1
        self._training_launch_preflight_generation = generation
        self.training_launch_preflight_pending = True
        self.training_launch_preflight_process = None
        self.training_launch_preflight_thread = None
        self.training_start_button.configure(state="disabled")
        if hasattr(self, "training_compute_button"):
            self.training_compute_button.configure(state="disabled")
        if hasattr(self, "training_mx_attention_button"):
            self.training_mx_attention_button.configure(state="disabled")
        if hasattr(self, "training_train_start_tokens_button"):
            self.training_train_start_tokens_button.configure(state="disabled")
        if hasattr(self, "training_resume_button"):
            self.training_resume_button.configure(state="disabled")
        if hasattr(self, "training_inherit_optimizer_button"):
            self.training_inherit_optimizer_button.configure(state="disabled")
        self.training_status_text.set("正在校验训练配置；不会在客户端载入模型或启动训练")
        try:
            process = subprocess.Popen(
                build_training_launch_preflight_command(argv),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                text=True, encoding="utf-8", errors="replace",
                env=training_launch_preflight_environment(os.environ),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            self.training_launch_preflight_pending = False
            self.training_start_button.configure(state="normal")
            self._reset_training_control_buttons()
            self.training_status_text.set(f"启动校验失败：{exc}")
            self._training_configuration_error(str(exc))
            return
        self.training_launch_preflight_process = process

        def worker():
            error = ""
            mismatch = None
            try:
                output, errors = process.communicate(timeout=120)
                if process.returncode != 0:
                    error = (errors or output or f"校验进程退出码：{process.returncode}").strip()[-6000:]
                    from guipilot.recorder.continue_training_ui import matching_dataset_mismatch
                    mismatch = matching_dataset_mismatch((output + "\n" + errors).splitlines(), argv)
                else:
                    reply = json.loads(output.strip())
                    if not isinstance(reply, dict) or reply.get("ok") is not True:
                        raise ValueError("校验进程未返回有效的成功确认")
            except Exception as exc:
                error = str(exc)
                try:
                    terminate_process_tree(process)
                    process.communicate(timeout=5)
                except Exception as stop_error:
                    error += f"；校验进程终止失败：{stop_error}"
            self._post_ui_callback(lambda: self._finish_training_launch_preflight(
                generation, process, argv, status, is_continue, error,
                **({"dataset_mismatch": mismatch} if mismatch is not None else {})))

        try:
            self.training_launch_preflight_thread = threading.Thread(
                target=worker, name="training-launch-preflight", daemon=True)
            self.training_launch_preflight_thread.start()
        except Exception as exc:
            error = str(exc)
            try:
                terminate_process_tree(process)
                process.communicate(timeout=5)
            except Exception as stop_error:
                error += f"；校验进程终止失败：{stop_error}"
            self._finish_training_launch_preflight(generation, process, argv, status, is_continue, error)

    def _finish_training_launch_preflight(self, generation, process, argv, status, is_continue, error,
                                         *, dataset_mismatch=None):
        if getattr(self, "training_launch_preflight_process", None) is not process:
            return
        alive = process.poll() is None
        if not alive:
            self.training_launch_preflight_process = None
            self.training_launch_preflight_thread = None
        self.training_launch_preflight_pending = False
        if self._closing or generation != getattr(self, "_training_launch_preflight_generation", None):
            return
        self.training_start_button.configure(state="normal")
        self._reset_training_control_buttons()
        if alive:
            error = error or "配置校验进程尚未退出，未启动训练"
        if not error:
            try:
                # Re-read on Tk's thread. User edits during validation must
                # require a fresh check, not silently launch the old command.
                if tuple(self._training_command(is_continue=is_continue)) != tuple(argv):
                    error = "校验期间配置已改变，请重新点击开始或继续训练"
            except Exception as exc:
                error = str(exc)
        if error:
            if (dataset_mismatch is not None and not alive and is_continue
                    and self._confirm_training_data_restart(dataset_mismatch, argv)):
                return
            self.training_status_text.set(f"启动校验失败：{error}")
            self._training_configuration_error(error)
            return
        self._run_training_subprocess(argv, status)

    def _cancel_training_launch_preflight(self) -> None:
        """Invalidate callbacks before close, including a cancelled close."""
        self._training_launch_preflight_generation = int(
            getattr(self, "_training_launch_preflight_generation", 0)) + 1
        self.training_launch_preflight_pending = False
        self._training_continue_launch = False
        self._training_continue_request = None
        self._training_restart_source = None
        self.training_resume_lookup_pending = False
        self.training_start_button.configure(state="normal")
        self._reset_training_control_buttons()
        self.training_status_text.set("启动校验已取消，未启动训练")

    def _close_training_launch_preflight(self) -> str:
        process = getattr(self, "training_launch_preflight_process", None)
        if process is None:
            return ""
        try:
            terminate_process_tree(process)
        except Exception as exc:
            if process.poll() is None:
                return f"训练校验进程无法终止：{exc}"
        if process.poll() is None:
            return "训练校验进程在终止请求后仍然运行"
        self.training_launch_preflight_process = None
        return ""

    def resume_training(self: GuiRecorderDesktopApp) -> None:
        """Find a verified artifact without blocking Tk, then start from it."""
        if (self.training_process is not None or getattr(self, "training_resume_lookup_pending", False)
                or self._training_launch_preflight_busy()):
            self.training_status_text.set("训练或检查点查找正在运行")
            return
        output = resolve_gui_path(resolved_form_value(self.training_output_dir.get(), "output_dir"))
        from guipilot.recorder.continue_training_ui import capture_training_form
        request = {"requested_form": capture_training_form(self), "output": output}
        self._training_continue_request = request
        self._training_restart_source = None
        self.training_stop_requested = False
        self.training_resume_lookup_pending = True
        self.training_start_button.configure(state="disabled")
        if hasattr(self, "training_compute_button"):
            self.training_compute_button.configure(state="disabled")
        if hasattr(self, "training_mx_attention_button"):
            self.training_mx_attention_button.configure(state="disabled")
        if hasattr(self, "training_train_start_tokens_button"):
            self.training_train_start_tokens_button.configure(state="disabled")
        if hasattr(self, "training_inherit_optimizer_button"):
            self.training_inherit_optimizer_button.configure(state="disabled")
        if hasattr(self, "training_resume_button"):
            self.training_resume_button.configure(state="disabled")
        self.training_status_text.set("正在查找并校验最新训练检查点")

        def worker():
            selected, error = None, ""
            try:
                from guipilot.training.production_checkpoint import find_latest_verified_production_checkpoint
                selected = find_latest_verified_production_checkpoint(output)
                if selected is None:
                    raise RuntimeError("当前输出目录没有可恢复且通过校验的检查点；请用开始训练创建新运行")
            except Exception as exc:
                error = str(exc)
            self._post_ui_callback(lambda: self._finish_training_resume_lookup(
                output, selected, error, request=request))

        try:
            threading.Thread(target=worker, name="training-resume-lookup", daemon=True).start()
        except Exception as exc:
            self.training_resume_lookup_pending = False
            self.training_start_button.configure(state="normal")
            self._reset_training_control_buttons()
            self.training_status_text.set(f"检查点查找失败：{exc}")

    def _finish_training_resume_lookup(self, output, selected, error, *, request=None):
        if request is not None and getattr(self, "_training_continue_request", None) is not request:
            return
        self.training_resume_lookup_pending = False
        if self._closing:
            return
        self.training_start_button.configure(state="normal")
        self._reset_training_control_buttons()
        if error:
            self.training_status_text.set(f"无法继续训练：{error}")
            messagebox.showerror("无法继续训练", error, parent=self.root)
            return
        current_output = resolve_gui_path(resolved_form_value(self.training_output_dir.get(), "output_dir"))
        if current_output != output:
            self.training_status_text.set("查找期间输出目录已改变，请再次点击继续训练")
            return
        if request is not None and capture_training_form(self) != request["requested_form"]:
            self.training_status_text.set("查找期间配置已改变，请再次点击继续训练")
            return
        state = getattr(selected, "training_state", {})
        try:
            validate_sample_contract(state.get("sample_contract"))
        except ValueError:
            self.training_status_text.set(
                "旧采样协议不能直接继续；请用开始训练衔接新阶段，选择独立输出目录。模型和优化器可保留，样本从头开始。")
            return
        self.training_model_path.set(str(selected.artifact_dir.resolve()))
        # B/G are deliberately the values visible in the form. Restoring a
        # checkpoint must not silently replace the user's newly chosen plan.
        for field in ("lora_rank",):
            variable = getattr(self, "training_"+field, None)
            if variable is not None and field in state:
                variable.set(str(state[field]))
        # A missing marker is the old total-sequence checkpoint format. Only
        # reuse its numeric setting here; CLI verifies the old plan and the
        # explicit history-prefix migration before training is authorized.
        prefix_limit = (state.get("max_history_prefix_tokens")
                        if state.get("context_budget_kind") == "history_prefix" else state.get("max_context_tokens"))
        prefix_variable = getattr(self, "training_max_history_prefix_tokens",
                                  getattr(self, "training_max_context_tokens", None))
        if prefix_limit is not None and prefix_variable is not None:
            prefix_variable.set(str(prefix_limit))
        recipe = state.get("lora_recipe", {})
        for key, field in (("attention_rank", "lora_rank"), ("shared_mlp_rank", "shared_mlp_lora_rank"),
                           ("expert_rank", "expert_lora_rank"), ("dense_mlp_rank", "dense_mlp_lora_rank"),
                           ("head_rank", "head_lora_rank")):
            variable = getattr(self, "training_"+field, None)
            if variable is not None and key in recipe:
                variable.set(str(recipe[key]))
        batch_var = getattr(self, "training_micro_batch_size", None)
        grad_var = getattr(self, "training_gradient_accumulation_steps", None)
        batch_text = resolved_form_value(batch_var.get(), "micro_batch_size") if batch_var is not None else "-"
        grad_text = resolved_form_value(grad_var.get(), "gradient_accumulation_steps") if grad_var is not None else "-"
        self.training_resume_plan_note = f"继续训练：采用当前B{batch_text}/G{grad_text}；数据/结构按检查点保持"
        self.training_resume_cursor_note = (
            f"已保存样本游标：{state['sample_cursor']}；将从下一样本继续"
            if state.get("progress_format") == "sample_cursor" and "sample_cursor" in state else
            "旧检查点样本游标将按保存的真实分批计划验证；不按步数×新batch推测"
        )
        self.training_status_text.set(self.training_resume_plan_note)
        self._training_continue_launch = True
        self.start_training()

    def _confirm_training_data_restart(self, marker, argv) -> bool:
        """Offer once for this failed Continue; a confirmation never writes data."""
        request = getattr(self, "_training_continue_request", None)
        if (request is None or request.get("prompted") or self._closing
                or self.training_process is not None or getattr(self, "training_stop_requested", False)
                or tuple(argv) != request.get("launch_argv")):
            return False
        from guipilot.recorder.continue_training_ui import matching_dataset_mismatch
        # The caller already parsed the marker from its owned child. Recheck
        # all command bindings independently before displaying a modal dialog.
        from guipilot.training.continue_errors import CONTINUE_DATASET_MISMATCH_PREFIX
        if matching_dataset_mismatch((CONTINUE_DATASET_MISMATCH_PREFIX + json.dumps(marker),), argv) is None:
            return False
        if capture_training_form(self) != request.get("launch_form"):
            self.training_status_text.set("样本已变化，但当前配置也已改变；请再次点击继续训练")
            return True
        request["prompted"] = True
        answer = messagebox.askyesno(
            "样本已变化", "所选素材、标注或预测窗口与检查点中的样本不同。\n\n"
            "是否保留同一输出目录中的最新完整模型，按本次选择的样本和参数开始新数据阶段？\n"
            "新样本从第0步开始，原模型权重接续；是否继承优化器仍按当前选项处理。",
            parent=self.root)
        if not answer:
            self.training_status_text.set("已取消新数据阶段，未启动训练")
            return True
        if (self._closing or self.training_process is not None
                or getattr(self, "_training_continue_request", None) is not request
                or capture_training_form(self) != request.get("launch_form")):
            self.training_status_text.set("确认期间配置已改变，未启动训练；请再次点击继续训练")
            return True
        restore_training_form(self, request["requested_form"], source_checkpoint=marker["source_checkpoint"])
        self._training_restart_source = (marker["source_checkpoint"], marker["source_manifest_sha256"])
        self.training_resume_plan_note = "新数据阶段：复用当前输出目录的完整模型，采用本次样本和参数"
        self.training_resume_cursor_note = "新样本从第0步开始，原模型权重接续"
        self._training_continue_launch = True
        self.start_training()
        return True

    def stop_training(self: GuiRecorderDesktopApp) -> None:
        """在后台终止当前训练进程树，并由主线程收敛界面状态。"""

        # ------------------------------- 校验活动训练进程 -------------------------------

        # 没有活动进程时只更新状态，不创建空终止线程。
        if self.training_process is None:
            self.training_status_text.set("没有正在运行的训练进程")
            return

        # ------------------------------- 去重停止请求 -------------------------------

        # 已有终止任务时忽略重复点击，避免并发 taskkill/wait 同一个 Popen。
        if (
            self.training_stop_thread is not None
            and self.training_stop_thread.is_alive()
        ):
            self.training_status_text.set("正在停止训练进程")
            return

        # ------------------------------- 固化停止目标 -------------------------------

        # process 固定本次请求对象；后续即使启动了新训练，旧线程也不能终止新进程。
        process = self.training_process

        # 标记是用户主动停止，完成入口据此区分失败退出。
        self.training_stop_requested = True

        # Stop does not discard an already verified checkpoint.
        self.training_status_text.set(
            "正在停止训练进程；最近完整检查点保留，未保存进度不保留"
        )
        self.status.set("正在停止训练")

        def worker() -> None:
            # ------------------------------- 终止训练进程树 -------------------------------

            # 终止和 wait 都可能阻塞，只能在后台执行；同一把锁与 on_close 串行化。
            error_message = ""

            try:
                # termination_lock 防止停止按钮和窗口关闭同时终止同一个进程树。
                with self.training_termination_lock:
                    # Windows 路径会终止完整子进程树，而不只关闭 Python 父进程。
                    terminate_process_tree(process)
            except Exception as exc:
                # 错误文本交给 Tk 主线程决定是否保留进程控制权。
                error_message = str(exc)

            # ------------------------------- 发布主线程完成回调 -------------------------------

            # 最终状态只能由 Tk 主线程提交。
            self._post_ui_callback(
                lambda child=process, message=error_message: self._finish_training_stop(
                    child, message
                )
            )

        # ------------------------------- 创建停止 Worker -------------------------------

        # 每次停止请求只保留一个明确线程引用，窗口关闭时可等待其释放系统进程句柄。
        self.training_stop_process = process
        self.training_stop_thread = threading.Thread(
            # worker 执行可能阻塞的进程树终止。
            target=worker,
            # 固定线程名便于调试器和转储识别。
            name="training-process-terminator",
            # 应用关闭仍会主动等待；daemon 只避免异常退出时阻塞解释器。
            daemon=True,
        )

        try:
            # start 失败时线程从未取得 process 所有权。
            self.training_stop_thread.start()
        except Exception as exc:
            # 启动失败时没有后台消费者，清空引用并保留活动进程供用户重试或关闭窗口处理。
            self.training_stop_thread = None
            self.training_stop_process = None
            self.training_status_text.set(f"停止线程启动失败：{exc}")
            self.status.set("训练停止失败")
            return

    def _finish_training_stop(
        self: GuiRecorderDesktopApp,
        process: subprocess.Popen,
        error_message: str,
    ) -> None:
        """处理后台训练终止结果，并防止旧回调覆盖新进程。"""

        # ------------------------------- 释放匹配停止任务 -------------------------------

        # 只释放与当前回调绑定的终止任务；旧回调不能清空后来进程的停止线程。
        if self.training_stop_process is process:
            # 当前回调对应的停止线程已经退出。
            self.training_stop_thread = None

            # 清除停止目标，允许未来训练创建新停止任务。
            self.training_stop_process = None

        # ------------------------------- 丢弃旧进程回调 -------------------------------

        # 旧训练的停止结果不能覆盖后来启动的新进程状态。
        if self.training_process is not process:
            return

        # ------------------------------- 处理终止失败 -------------------------------

        if process.poll() is None:
            # 终止失败且进程仍存活时保留句柄和停止能力，不能向用户误报已停止。
            detail = error_message or "终止请求返回后进程仍在运行"

            # 训练页继续禁用开始按钮，并明确保留现有进程。
            self.training_status_text.set(f"停止训练失败：{detail}")
            self.status.set("训练停止失败；进程仍在运行")

            # 用户需要知道关闭窗口前必须再次终止该进程。
            messagebox.showerror(
                # 对话框标题。
                "停止训练失败",
                # 正文包含恢复建议和底层终止错误。
                "训练进程仍在运行，客户端已保留进程句柄。请重试停止或关闭客户端。\n\n"
                f"{detail}",
                parent=self.root,
            )
            return

        # ------------------------------- 等待日志读取收尾 -------------------------------

        # stdout reader 会负责消费尾部日志并调用统一完成入口；这里只展示收尾状态。
        self.training_status_text.set("训练进程已终止，正在收尾日志")
        self.status.set("训练进程已终止")

    def _training_session_dir_list(self: GuiRecorderDesktopApp) -> list[Path]:
        """把训练目录输入框解析为有序 Path 列表。"""

        # ------------------------------- 规范分隔符 -------------------------------

        # 同时接受分号和换行分隔，空项不会进入生产命令。
        if self.training_process is not None and getattr(self, "active_training_session_dirs", ()):
            return list(self.active_training_session_dirs)
        raw = self.training_session_dirs.get().replace("\n", ";")

        # ------------------------------- 构造目录列表 -------------------------------

        # strip 后的空字段被过滤，目录顺序与用户输入保持一致。
        return [resolve_gui_path(item.strip()) for item in raw.split(";") if item.strip()]

    def _choose_training_directory(self, variable):
        if self.training_process is not None:
            messagebox.showwarning("训练正在运行", "请结束当前训练后再更换目录。", parent=self.root)
            return
        current = resolve_gui_path(variable.get() or ".")
        selected = filedialog.askdirectory(initialdir=str(current if current.is_dir() else current.parent))
        if selected:
            variable.set(str(resolve_gui_path(selected)))

    def reset_training_defaults(self: GuiRecorderDesktopApp) -> None:
        """Reset the form only; never change files or a running experiment."""
        if getattr(self, "training_process", None) is not None:
            messagebox.showwarning("训练正在运行", "请先停止训练，再恢复参数默认值。", parent=self.root)
            return
        if hasattr(self, "training_prediction_window_ms"):
            from guipilot.window_policy import DEFAULT_PREDICTION_WINDOW_MS
            self.training_prediction_window_ms.set(str(DEFAULT_PREDICTION_WINDOW_MS))
        for field in ("target_epochs", "max_steps", "max_history_prefix_tokens", "learning_rate",
                      "max_resident_layers", "pinned_frozen_parameter_gb",
                      "full_save_interval_windows", "micro_batch_size", "gradient_accumulation_steps",
                      "lora_rank", "shared_mlp_lora_rank",
                      "expert_lora_rank", "dense_mlp_lora_rank", "head_lora_rank",
                      "profile_steps"):
            variable = getattr(self, "training_"+field, None)
            if variable is None and field == "max_history_prefix_tokens":
                variable = getattr(self, "training_max_context_tokens", None)
            if variable is not None:
                variable.set(str(getattr(TRAINING_DEFAULTS, field)))
        if hasattr(self, "training_debug_profile"):
            self.training_debug_profile.set(TRAINING_DEFAULTS.debug_profile)
        if hasattr(self, "training_native_vision_checkpointing"):
            self.training_native_vision_checkpointing.set(TRAINING_DEFAULTS.native_vision_checkpointing)
        if hasattr(self, "training_frozen_compute"):
            self.training_frozen_compute.set(FROZEN_COMPUTE_LABELS["bf16"])
        if hasattr(self, "training_train_start_tokens"):
            self.training_train_start_tokens.set(TRAINING_DEFAULTS.train_start_tokens)
            self.training_train_start_tokens_explicit = True
            if hasattr(self, "training_supervision_scope_label"):
                scope = resolve_supervision_scope(train_start_tokens=TRAINING_DEFAULTS.train_start_tokens)
                self.training_supervision_scope_label.set(self._training_scope_labels()[scope])
        if hasattr(self, "training_loss_weighting"):
            self.training_loss_weighting.set(TRAINING_DEFAULTS.loss_weighting)
            self.training_loss_weighting_explicit = True
            if hasattr(self, "training_loss_weighting_label"):
                self.training_loss_weighting_label.set(training_loss_weighting_label_for_value(TRAINING_DEFAULTS.loss_weighting))
        if hasattr(self, "training_start_new_data_phase"):
            self.training_start_new_data_phase.set(False)
        if hasattr(self, "training_training_mode"):
            self.training_training_mode.set(TRAINING_DEFAULTS.training_mode)
            if hasattr(self, "training_training_mode_label"):
                self.training_training_mode_label.set(TRAINING_MODE_LABELS[TRAINING_DEFAULTS.training_mode])
            self.training_training_mode_explicit = True
        if hasattr(self, "training_inherit_optimizer"):
            self.training_inherit_optimizer.set(TRAINING_DEFAULTS.inherit_optimizer)

    def _training_command(self: GuiRecorderDesktopApp, *, is_continue: bool | None = None) -> list[str]:
        """把训练页表单转换为唯一生产训练 CLI 参数。"""

        if is_continue is None:
            is_continue = bool(getattr(self, "_training_continue_launch", False))

        # ------------------------------- 收集训练页表单 -------------------------------

        # session_dirs 是用户当前选择的全部录制会话。
        session_dirs = self._training_session_dir_list()
        prefix_variable = getattr(self, "training_max_history_prefix_tokens",
                                  getattr(self, "training_max_context_tokens", None))
        execution = getattr(self, "execution_process", None)
        if execution is not None and execution.poll() is None:
            raise RuntimeError("执行任务正在运行，请先停止执行再训练")

        # 空数据源不允许启动训练进程。
        if not session_dirs:
            raise ValueError("至少选择一个 session 目录")

        # output_dir 和全部参数保持字符串原值，最终合法性由训练 CLI 统一校验。
        output_dir = resolve_gui_path(resolved_form_value(self.training_output_dir.get(), "output_dir"))
        recording = getattr(self, "recording_process", None)
        recording_root = getattr(self, "active_recording_output_dir", None)
        if (recording is not None and recording.poll() is None and recording_root is not None
                and resolve_gui_path(recording_root) in session_dirs):
            raise RuntimeError("所选素材目录正在录制，请先结束该目录录制再训练")

        # ------------------------------- 构造生产训练命令 -------------------------------

        action_representation = getattr(self, "training_action_representation", GUI_TOKENS_V1)
        native = action_representation == NATIVE_TEXT_V1
        train_start_tokens = (bool(self.training_train_start_tokens.get())
                              if hasattr(self, "training_train_start_tokens")
                              else TRAINING_DEFAULTS.train_start_tokens)
        supervision_scope = None
        if hasattr(self, "training_supervision_scope_label"):
            if not getattr(self, "training_train_start_tokens_explicit", True):
                scope = training_supervision_prefill(self.training_model_path.get())
                labels = self._training_scope_labels()
                if scope not in labels:
                    scope = INCLUDE_START_TOKENS
                self.training_supervision_scope_label.set(labels[scope])
            supervision_scope = self._selected_supervision_scope()
            train_start_tokens = train_start_tokens_for_scope(supervision_scope)
            self.training_train_start_tokens.set(train_start_tokens)
        elif not getattr(self, "training_train_start_tokens_explicit", True):
            train_start_tokens = training_start_tokens_prefill(
                self.training_model_path.get(), requested=train_start_tokens, explicit=False,
            )
            self.training_train_start_tokens.set(train_start_tokens)
        loss_weighting = (self.training_loss_weighting.get() if hasattr(self, "training_loss_weighting")
                          else TRAINING_DEFAULTS.loss_weighting)
        if native:
            loss_weighting = "uniform"
        elif not getattr(self, "training_loss_weighting_explicit", True):
            loss_weighting = training_loss_weighting_prefill(
                self.training_model_path.get(), requested=loss_weighting, explicit=False)
            self.training_loss_weighting.set(loss_weighting)
            if hasattr(self, "training_loss_weighting_label"):
                self.training_loss_weighting_label.set(training_loss_weighting_label_for_value(loss_weighting))

        # 这里只组装唯一生产入口，不暴露旧 backend/mode 分支。
        training_mode = (self.training_training_mode.get() if hasattr(self, "training_training_mode")
                         else TRAINING_DEFAULTS.training_mode)
        if native:
            training_mode = JOINT
        elif not getattr(self, "training_training_mode_explicit", True):
            training_mode = training_mode_prefill(self.training_model_path.get(), requested=training_mode, explicit=False)
            self.training_training_mode.set(training_mode)
            if hasattr(self, "training_training_mode_label"):
                self.training_training_mode_label.set(TRAINING_MODE_LABELS[training_mode])
        argv, metrics_path = build_production_training_command(
            # ------------------------------- 数据与输出 -------------------------------
            # session_dirs 按界面顺序传入生产数据加载器。
            session_dirs=session_dirs,
            # model_path 指向本地 Qwen 模型目录。
            model_path=self.training_model_path.get(),
            # output_dir 保存指标和可恢复训练产物。
            output_dir=output_dir,
            # ------------------------------- 训练规模 -------------------------------
            # target_epochs 是目标总轮数。
            target_epochs=self.training_target_epochs.get(),
            # The canonical flag budgets every sample's logical history,
            # not its current native image or supervised target.
            max_history_prefix_tokens=prefix_variable.get() if prefix_variable is not None else "",
            # ------------------------------- 内存与连续缓存 -------------------------------
            # 单一 R 控制最大常驻层数与激活重算段宽。
            max_resident_layers=self.training_max_resident_layers.get(),
            # pinned_frozen_parameter_gb 控制冻结参数锁页预算。
            pinned_frozen_parameter_gb=self.training_pinned_frozen_parameter_gb.get(),
            # ------------------------------- Batch 与重算 -------------------------------
            # micro_batch_size 是单次前向的真实样本行数上限。
            micro_batch_size=self.training_micro_batch_size.get(),
            # gradient_accumulation_steps 是一次参数更新累积的 batch 数。
            gradient_accumulation_steps=self.training_gradient_accumulation_steps.get(),
            # ------------------------------- 优化与监督 -------------------------------
            # lora_rank 控制 Qwen QKV Adapter 秩。
            lora_rank=self.training_lora_rank.get(),
            max_steps=(self.training_max_steps.get() if hasattr(self, "training_max_steps")
                       else str(TRAINING_DEFAULTS.max_steps)),
            shared_mlp_lora_rank=(self.training_shared_mlp_lora_rank.get()
                if hasattr(self, "training_shared_mlp_lora_rank") else str(TRAINING_DEFAULTS.shared_mlp_lora_rank)),
            expert_lora_rank=(self.training_expert_lora_rank.get()
                if hasattr(self, "training_expert_lora_rank") else str(TRAINING_DEFAULTS.expert_lora_rank)),
            dense_mlp_lora_rank=(self.training_dense_mlp_lora_rank.get()
                if hasattr(self, "training_dense_mlp_lora_rank") else str(TRAINING_DEFAULTS.dense_mlp_lora_rank)),
            head_lora_rank=(self.training_head_lora_rank.get()
                if hasattr(self, "training_head_lora_rank") else str(TRAINING_DEFAULTS.head_lora_rank)),
            native_vision_checkpointing=(bool(self.training_native_vision_checkpointing.get())
                if hasattr(self, "training_native_vision_checkpointing") else TRAINING_DEFAULTS.native_vision_checkpointing),
            frozen_compute=({v:k for k,v in FROZEN_COMPUTE_LABELS.items()}[self.training_frozen_compute.get()]
                            if hasattr(self, "training_frozen_compute") else "bf16"),
            train_start_tokens=train_start_tokens,
            supervision_scope=supervision_scope,
            loss_weighting=loss_weighting,
            training_mode=training_mode,
            action_representation=action_representation,
            prediction_window_ms=(int(self.training_prediction_window_ms.get())
                                  if action_representation == NATIVE_TEXT_V1 and
                                  hasattr(self, "training_prediction_window_ms") else None),
            inherit_optimizer=(bool(self.training_inherit_optimizer.get())
                if hasattr(self, "training_inherit_optimizer") else TRAINING_DEFAULTS.inherit_optimizer),
            training_operation=("continue" if (bool(getattr(self, "_training_continue_launch", False))
                if is_continue is None else is_continue) else "start"),
            full_save_interval_windows=(self.training_full_save_interval_windows.get()
                if hasattr(self, "training_full_save_interval_windows") else ""),
            # learning_rate 直接传入 CPU AdamW。
            learning_rate=self.training_learning_rate.get(),
            # ------------------------------- 调试 Profile -------------------------------
            # debug_profile 决定是否采集阶段耗时和显存指标。
            debug_profile=bool(self.training_debug_profile.get()),
            # profile_steps 限制详细采样覆盖的起始步数。
            profile_steps=self.training_profile_steps.get(),
            start_new_data_phase=False,
            **({"restart_source_checkpoint": self._training_restart_source[0],
                "restart_source_sha256": self._training_restart_source[1]}
               if is_continue and getattr(self, "_training_restart_source", None) is not None else {}),
        )

        # ------------------------------- 发布指标路径 -------------------------------

        # 训练页图表随后从同一个 metrics_path 读取增量指标。
        self.training_metrics_path.set(str(metrics_path))
        # Pure builder only: parser/manifest validation runs in a short CPU
        # subprocess so CLI/model imports cannot create a CUDA context in Tk.
        return argv

    def _run_training_subprocess(
        self: GuiRecorderDesktopApp, argv: Sequence[str], status: str
    ) -> None:
        """创建生产训练进程，并在后台持续转存其合并输出。"""

        # ------------------------------- 拒绝重叠训练 -------------------------------

        # training_process 在 Popen 返回后立即写入；主线程因此可以可靠阻止重复启动。
        if self.training_process is not None:
            self.training_status_text.set("训练进程已经在运行")
            return
        if getattr(self, "training_launch_preflight_pending", False):
            self.training_status_text.set("训练配置尚未校验完成")
            return
        execution = getattr(self, "execution_process", None)
        if execution is not None and execution.poll() is None:
            self.training_status_text.set("执行任务正在运行，请先停止执行再训练")
            return

        # 上一进程的终止线程完全退出前不启动新训练，避免旧 taskkill 与新进程生命周期交叠。
        if (
            self.training_stop_thread is not None
            and self.training_stop_thread.is_alive()
        ):
            self.training_status_text.set("上一训练进程仍在完成停止，请稍后再启动")
            return

        # ------------------------------- 在主线程创建子进程 -------------------------------

        # 完整stdout/stderr按原样落盘，界面只保留有界的最近日志。
        output_dir = resolve_gui_path(resolved_form_value(self.training_output_dir.get(), "output_dir"))
        start_new_data_phase = ("--training-operation" not in argv or
            argv[argv.index("--training-operation") + 1] == "start")
        log_path = training_subprocess_log_path(output_dir, start_new_data_phase=start_new_data_phase)
        metrics_path = Path(self.training_metrics_path.get())
        try:
            metric_stat = metrics_path.stat()
            self.training_metrics_launch_version = (metric_stat.st_size, metric_stat.st_mtime_ns)
        except OSError:
            self.training_metrics_launch_version = None
        model_arg = argv[argv.index("--model-path")+1] if "--model-path" in argv else ""
        self.training_metrics_pending_fresh_run = (
            start_new_data_phase or not (Path(model_arg)/"guipilot_production_manifest.json").is_file()
        )
        self.training_metrics_cache_key = None
        self.training_metrics_cache = ()
        self.training_metric_warning = ""

        # 子进程继承当前环境，额外强制 Python 输出不缓存。
        env = training_runtime_environment(os.environ)
        # A resumed run shares its metrics file with the preceding worker.
        # Do not show the previous worker's compute mode during startup.
        from uuid import uuid4
        self._compute_launch_id = env["GUIPILOT_COMPUTE_LAUNCH"] = uuid4().hex
        if hasattr(self, "training_mx_attention"):
            env["GUIPILOT_MX_ATTENTION"] = "1" if self.training_mx_attention.get() else "0"
        env["PYTHONUNBUFFERED"] = "1"
        # Windows redirected Python streams otherwise use the system ACP (for
        # example GBK), while this reader deliberately decodes UTF-8.
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"

        generation = int(getattr(self, "_training_launch_generation", 0))+1
        self._training_launch_generation = generation
        self._training_source_rebind_snapshot = None
        self._training_source_rebind_pending = None
        try:
            # 日志目录创建失败也属于启动失败，不能在尚未设置状态时从 Tk callback 向外泄漏异常。
            # The backend rechecks this empty directory under its own lock.
            # A new phase's log is a unique sibling, never a precheck loophole.
            output_dir.mkdir(parents=True, exist_ok=True)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            source_snapshot = _training_source_rebind_snapshot(argv, generation)

            # Popen 本身不等待训练；放在主线程可消除“窗口关闭后 worker 才启动进程”的竞态。
            process = subprocess.Popen(
                # 复制 argv，避免调用方后续修改原 Sequence。
                list(argv),
                # stdout 使用 PIPE 交给后台 Reader。
                stdout=subprocess.PIPE,
                # stderr 合并到 stdout，保持日志顺序。
                stderr=subprocess.STDOUT,
                # Reader 直接取得文本行。
                text=True,
                # 生产日志统一使用 UTF-8。
                encoding="utf-8",
                # 单个非法字节替换后继续监控，不中断训练。
                errors="replace",
                # 传入启用无缓冲输出的环境副本。
                env=env,
                cwd=str(output_dir),
            )
        except Exception as exc:
            # Popen 失败时没有需要释放的进程句柄。
            self.training_status_text.set(f"训练进程启动失败：{exc}")
            self.status.set("训练启动失败")
            return

        # 进程句柄先发布，再启动日志消费线程；Stop 和 on_close 此时已经可以终止它。
        self.training_process = process
        if hasattr(self, "training_action_protocol_label"):
            try:
                self.training_active_action_protocol_status = training_action_protocol_status(
                    model_arg, start_new_data_phase=start_new_data_phase)
            except (OSError, ValueError, TypeError):
                self.training_active_action_protocol_status = "操作协议：以本次启动前校验通过的模型配置为准。"
            self._refresh_training_action_protocol_status()
        # Consume only after Popen succeeds. A failed precheck/Popen retains
        # the explicit choice for correction; Continue never reads it as true.
        if hasattr(self, "training_start_new_data_phase"):
            self.training_start_new_data_phase.set(False)
        self._training_source_rebind_snapshot = source_snapshot
        self.active_training_prediction_window_ms = (int(argv[argv.index("--prediction-window-ms")+1])
            if "--prediction-window-ms" in argv else None)
        self.active_training_session_dirs = tuple(
            resolve_gui_path(argv[index+1]) for index, value in enumerate(argv[:-1]) if value == "--session-dir"
        )
        self.active_training_target_epochs = argv[argv.index("--target-epochs")+1] if "--target-epochs" in argv else "1"

        # 新进程尚未产生 stdout；清空上一轮快照，reader 若立即失效，兜底轮询也不会展示旧运行日志。
        with self.training_output_lock:
            # 锁内覆盖快照，避免日志线程同时发布上一轮内容。
            self.pending_training_output_lines = ()

        # 活动训练期间禁止再次点击启动。
        self.training_start_button.configure(state="disabled")
        if hasattr(self, "training_compute_button"):
            self.training_compute_button.configure(state="disabled")
        if hasattr(self, "training_mx_attention_button"):
            self.training_mx_attention_button.configure(state="disabled")
        if hasattr(self, "training_train_start_tokens_button"):
            self.training_train_start_tokens_button.configure(state="disabled")
        if hasattr(self, "training_resume_button"):
            self.training_resume_button.configure(state="disabled")
        if hasattr(self, "training_inherit_optimizer_button"):
            self.training_inherit_optimizer_button.configure(state="disabled")
        if hasattr(self, "training_stop_button"):
            self.training_stop_button.configure(state="normal")

        # 训练页局部状态包含完整日志路径。
        self.training_status_text.set(f"{status}；日志：{log_path}")

        # 全局底部状态栏显示简短启动状态。
        self.status.set(status)

        # 新进程尚未收到用户停止请求。
        self.training_stop_requested = False

        # 启动一条唯一的 metrics JSONL 轮询链。
        self._start_training_metrics_poll()

        def worker() -> None:
            # ------------------------------- 初始化日志尾部缓冲 -------------------------------

            # output 只保留最后 12 行供状态面板显示，完整输出持续写入 log_path。
            output: deque[str] = deque(maxlen=100)
            dataset_mismatch = None

            # ------------------------------- 转存合并后的 Stdout/Stderr -------------------------------

            try:
                # 行缓冲兼顾实时可见性和吞吐，不为每一条训练进度额外执行一次 flush 系统调用。
                with log_path.open(
                    "x" if start_new_data_phase else "a",
                    encoding="utf-8", errors="replace", buffering=1
                ) as log_file:
                    # 分隔符区分同一输出目录中的多次启动。
                    log_file.write("\n" + "=" * 80 + "\n")

                    # 首行记录可复现的完整命令。
                    log_file.write(f"command={' '.join(str(item) for item in argv)}\n")

                    # 在读取长训练输出前先确保命令已经落盘。
                    log_file.flush()

                    # stdout 已在 Popen 中合并 stderr；逐行转存并投递最近输出快照。
                    assert process.stdout is not None
                    with process.stdout:
                        # 迭代在 EOF 前阻塞，因此整个循环只运行在 Reader 线程。
                        for line in process.stdout:
                            # 完整行无裁剪写入磁盘日志。
                            log_file.write(line)
                            from guipilot.recorder.continue_training_ui import matching_dataset_mismatch
                            marker = matching_dataset_mismatch((line.rstrip(),), argv)
                            if marker is not None:
                                dataset_mismatch = marker

                            # UI快照保留最近100行；完整原始内容仍写入日志文件。
                            output.append("当前样本与检查点不同；等待确认新数据阶段" if marker is not None else line.rstrip())

                            # 高频日志只保留最后 12 行快照，最多挂一个待执行 UI 回调。
                            self._queue_training_status_output(tuple(output))

                    # stdout EOF 后 wait 回收进程句柄并取得最终退出码。
                    return_code = process.wait()

                    # 退出码作为本次日志段的最后一行。
                    log_file.write(f"return_code={return_code}\n")

                    # 确保主线程收到完成回调前退出码已经落盘。
                    log_file.flush()
            except Exception as exc:
                # 日志读取失败时终止仍在运行的训练进程，避免失去可观察性后继续占用 GPU。
                termination_error = ""
                try:
                    # reader 失效后不允许不可观察的训练继续占用 GPU。
                    terminate_process_tree(process)
                except Exception as termination_exc:
                    # 终止错误随 reader 原始异常一起交回主线程，不能静默丢失仍在运行的 GPU 进程。
                    termination_error = str(termination_exc)

                # message 同时描述日志故障和自动终止结果，主线程仍会以 process.poll() 作最终存活判断。
                failure_message = str(exc)
                if termination_error:
                    failure_message += f"；自动终止失败：{termination_error}"

                # 把异常文本绑定进回调默认参数，避免 except 结束后 exc 被 Python 清除。
                self._post_ui_callback(
                    lambda message=failure_message, child=process: (
                        self._training_subprocess_failed(child, message)
                    )
                )
                return

            # ------------------------------- 发布正常退出回调 -------------------------------

            # 正常退出也通过主线程回调统一清空句柄和恢复按钮。
            self._post_ui_callback(
                lambda code=return_code, lines=tuple(output), child=process, marker=dataset_mismatch: (
                    self._training_subprocess_finished(
                        code,
                        lines,
                        process=child,
                        **({"dataset_mismatch": marker} if marker is not None else {}),
                    )
                )
            )

        # 保存 worker 引用，应用关闭时可以短暂等待日志句柄退出。
        self.training_worker_thread = threading.Thread(
            # worker 同时负责日志转存和等待训练退出。
            target=worker,
            # 固定名称便于诊断线程转储。
            name="training-subprocess-output-reader",
            # on_close 会主动收敛；daemon 仅作为异常退出兜底。
            daemon=True,
        )

        try:
            # 只有 Reader 成功启动后 PIPE 才有持续消费者。
            self.training_worker_thread.start()
        except Exception as exc:
            # 没有 stdout reader 时 PIPE 最终会写满并卡死训练；必须立刻终止已经启动的子进程。
            termination_error = ""
            try:
                terminate_process_tree(process)
            except Exception as termination_exc:
                # 保留终止错误，后续若进程仍存活就必须继续持有 process 句柄。
                termination_error = str(termination_exc)

            try:
                if process.stdout is not None:
                    # 关闭无人读取的 PIPE，解除子进程可能阻塞的输出写入。
                    process.stdout.close()
            except Exception:
                # 关闭 PIPE 的附加故障不能覆盖线程启动原始异常。
                pass

            # 线程从未启动，不保留无效引用。
            self.training_worker_thread = None

            # 与后台 reader 失败使用同一状态收敛逻辑；只有 poll() 确认退出后才释放进程句柄。
            failure_message = f"训练日志线程启动失败：{exc}"
            if termination_error:
                failure_message += f"；自动终止失败：{termination_error}"

            # 在 Tk 主线程同步收敛失败状态。
            self._training_subprocess_failed(process, failure_message)

    def _training_subprocess_failed(
        self: GuiRecorderDesktopApp,
        process: subprocess.Popen,
        message: str,
    ) -> None:
        """收敛训练日志 Reader 故障，并保留仍存活进程的控制权。"""

        # ------------------------------- 丢弃旧进程回调 -------------------------------

        # 旧 worker 的失败回调不能修改已经重启的新训练状态。
        if self.training_process is not process:
            return

        # ------------------------------- 释放失效 Reader -------------------------------

        # reader 已经失效，先释放线程引用；后续退出观察由训练指标轮询兜底完成。
        self.training_worker_thread = None

        # ------------------------------- 处理仍存活训练进程 -------------------------------

        # terminate_process_tree 可能失败或返回后进程仍存活；此时必须保留句柄和停止按钮能力。
        if process.poll() is None:
            # Reader 已失效，开始按钮仍保持禁用。
            self.training_start_button.configure(state="disabled")

            # 局部状态明确说明训练尚未停止。
            self.training_status_text.set(
                f"训练日志监控失败，但训练进程仍在运行；请点击停止训练。详情：{message}"
            )

            # 全局状态栏保留较短说明。
            self.status.set("训练日志监控失败；后台训练进程仍在运行")

            # metrics 轮询继续观察进程退出和已有 JSONL。
            self._start_training_metrics_poll()

            # 模态提示要求用户主动停止残留训练。
            messagebox.showerror(
                "训练日志监控失败",
                "训练日志读取已经停止，但训练进程仍在运行。客户端已保留进程句柄，请点击“停止训练”结束它。\n\n"
                f"{message}",
                parent=self.root,
            )
            return

        # ------------------------------- 处理已退出训练进程 -------------------------------

        # poll() 已确认进程退出，才释放唯一运行句柄并恢复启动按钮。
        self.training_process = None
        self.active_training_session_dirs = ()

        # 允许用户修正配置后重新启动。
        self.training_start_button.configure(state="normal")
        self._reset_training_control_buttons()

        # 已无进程可观察，取消轮询链。
        self._stop_training_metrics_poll()

        # 输出局部错误详情。
        self.training_status_text.set(f"训练命令失败：{message}")

        # 底部状态栏显示统一失败摘要。
        self.status.set("训练进程异常退出")

    def _start_training_metrics_poll(self: GuiRecorderDesktopApp) -> None:
        """重建唯一训练指标轮询链。"""

        # ------------------------------- 取消旧轮询 -------------------------------

        # 重启前先取消旧 after，保证只有一条指标轮询链。
        self._stop_training_metrics_poll()

        # ------------------------------- 登记首次轮询 -------------------------------

        # 启动后较短的 750ms 延迟让首条指标尽快出现在界面。
        self.training_metrics_poll_after_id = self.root.after(
            750, self._poll_training_metrics
        )

    def _stop_training_metrics_poll(self: GuiRecorderDesktopApp) -> None:
        """取消唯一训练指标轮询回调。"""

        # ------------------------------- 校验轮询句柄 -------------------------------

        # 没有活动 after 时保持幂等。
        if self.training_metrics_poll_after_id is None:
            return

        # ------------------------------- 取消 Tk After -------------------------------

        try:
            self.root.after_cancel(self.training_metrics_poll_after_id)
        except Exception:
            # 回调已触发或根窗口关闭时 ID 可能失效。
            pass

        # 清除句柄，允许后续重新登记。
        self.training_metrics_poll_after_id = None

    def _poll_training_metrics(self: GuiRecorderDesktopApp) -> None:
        """轮询训练退出状态，并在训练页可见时刷新指标视图。"""

        # ------------------------------- 消费当前轮询回调 -------------------------------

        # 当前 after 已触发，先清空 ID，后续根据进程状态决定是否继续登记。
        self.training_metrics_poll_after_id = None

        # ------------------------------- 兜底观察无 Reader 进程 -------------------------------

        # reader 失效后由主线程轮询 process；一旦退出，复用正常完成路径释放句柄和恢复按钮。
        process = self.training_process

        # 只有 Reader 引用为空时，轮询器才接管进程退出检测。
        if process is not None and self.training_worker_thread is None:
            # poll 不阻塞 Tk 主线程。
            return_code = process.poll()

            # 非 None 表示进程已经退出。
            if return_code is not None:
                # 读取 Reader 失效前最后一次发布的日志快照。
                with self.training_output_lock:
                    lines = self.pending_training_output_lines

                # 复用统一完成入口恢复控件并显示返回码。
                self._training_subprocess_finished(
                    int(return_code), lines, process=process
                )
                return

        # ------------------------------- 刷新可见训练页 -------------------------------

        # 训练可以在用户查看录制/标注页时继续运行，但隐藏 Canvas 不需要持续解析和重绘指标。
        try:
            if not self._closing and self.current_page == "training":
                self.render_training_loss_canvas()
                self.render_training_timeline_canvas()
                self.render_training_memory_canvas()
        except Exception as exc:
            self.training_status_text.set(f"指标刷新失败，稍后重试：{exc}")
        finally:
            if self.training_process is not None and not self._closing:
                self.training_metrics_poll_after_id = self.root.after(1000, self._poll_training_metrics)

        # ------------------------------- 安排下一轮轮询 -------------------------------

        # 只要训练进程仍存在就继续轻量轮询；切回训练页后下一轮会立即恢复可视化更新。
    def _reset_training_control_buttons(self):
        if hasattr(self, "training_compute_button"):
            self.training_compute_button.configure(state="readonly")
        if hasattr(self, "training_mx_attention_button"):
            self.training_mx_attention_button.configure(state="normal")
        if hasattr(self, "training_action_protocol_label"):
            self._refresh_training_action_protocol_status()
        if hasattr(self, "training_train_start_tokens_button"):
            self.training_train_start_tokens_button.configure(
                state="readonly" if hasattr(self, "training_supervision_scope_label") else "normal")
        if hasattr(self, "training_resume_button"):
            self.training_resume_button.configure(state="normal")
        if hasattr(self, "training_stop_button"):
            self.training_stop_button.configure(state="disabled")
        if hasattr(self, "training_inherit_optimizer_button"):
            self.training_inherit_optimizer_button.configure(state="normal")

    def _queue_training_status_output(
        self: GuiRecorderDesktopApp, lines: Sequence[str]
    ) -> None:
        """从日志 Reader 合并最近输出，并最多排队一个 Tk 回调。"""

        # ------------------------------- 覆盖最新日志快照 -------------------------------

        # 后台 stdout reader 在锁内覆盖最近快照，不按日志行增长回调队列。
        with self.training_output_lock:
            # 后来的快照覆盖较早快照。
            self.pending_training_output_lines = tuple(lines)

            # 已有 UI 回调会读取最新快照，无需再入队。
            if self.training_output_callback_pending:
                return

            # 锁内设置标志，阻止并发 Reader 重复入队。
            self.training_output_callback_pending = True

        # ------------------------------- 发布唯一主线程回调 -------------------------------

        # _post_ui_callback 把更新安全地转交给 Tk 主线程。
        self._post_ui_callback(self._apply_pending_training_status_output)

    def _apply_pending_training_status_output(self: GuiRecorderDesktopApp) -> None:
        """在 Tk 主线程消费最新训练日志快照。"""

        # ------------------------------- 取得合并快照 -------------------------------

        # 主线程取得最新快照并释放 pending 标记；下一批日志可重新登记一次回调。
        with self.training_output_lock:
            lines = self.pending_training_output_lines
            self.training_output_callback_pending = False

        # ------------------------------- 刷新训练页面 -------------------------------

        # 实际 Tk 控件写入统一集中到该方法。
        self._update_training_status_output(lines)

    def _update_training_status_output(
        self: GuiRecorderDesktopApp, lines: Sequence[str]
    ) -> None:
        """解析最近训练日志，并刷新状态文本、输出框和可见图表。"""

        # ------------------------------- 解析生产阶段状态 -------------------------------

        # 最近日志先解析为简短阶段状态，再写入只读输出框。
        phase_status = self._training_status_from_output_lines(lines)

        if phase_status:
            # 训练页状态显示详细阶段。
            self.training_status_text.set(phase_status)

            # 底部状态栏同步简短阶段。
            self.status.set(phase_status)

        # ------------------------------- 提取最近检查点 -------------------------------

        for line in lines:
            # 机器标签现在位于中文日志行尾的 [] 中，不能再依赖 startswith。
            if "qwen_production_fixed_step_artifact=finished" in line:
                # 只保留适合右栏展示的检查点摘要。
                self.training_latest_full_save_text = _compact_training_artifact_line(
                    line
                )

        # ------------------------------- 替换只读日志框 -------------------------------

        output_box = getattr(self, "training_output_box", None)

        if output_box is not None:
            previous_view = None
            try:
                current_view = output_box.yview()
                if len(current_view) == 2:
                    previous_view = tuple(map(float, current_view))
            except (AttributeError, TypeError, ValueError, tk.TclError):
                pass
            follow_latest = previous_view is None or previous_view[1] >= .999
            # 临时解除只读状态。
            output_box.configure(state="normal")

            # 原子替换旧日志快照。
            output_box.delete("1.0", "end")
            display_lines = training_display_log_lines(lines)
            output_box.insert("1.0", "\n".join(display_lines) if display_lines else "等待训练输出")
            if isinstance(output_box, tk.Text):
                for number, line in enumerate(display_lines, 1):
                    if "错误" in line or "失败" in line or "Traceback" in line:
                        output_box.tag_add("failure", f"{number}.0", f"{number}.end")
                    elif "警告" in line:
                        output_box.tag_add("warning", f"{number}.0", f"{number}.end")
                    elif "已保存" in line or "保存完成" in line:
                        output_box.tag_add("saved", f"{number}.0", f"{number}.end")
                    elif len(line) >= 8 and line[2] == line[5] == ":":
                        output_box.tag_add("timestamp", f"{number}.0", f"{number}.8")
            if follow_latest:
                output_box.see("end")
            else:
                # Reading earlier output is intentional. New log snapshots
                # must not pull the viewport back to the bottom.
                output_box.yview_moveto(previous_view[0])

            # 恢复只读，避免用户修改运行日志。
            output_box.configure(state="disabled")

        # ------------------------------- 刷新可见指标视图 -------------------------------

        # 日志和状态可以在后台更新，只有训练页可见时才触发三个 Canvas 的高成本绘制。
        if not self._closing and self.current_page == "training":
            # 损失图和明细表共享同一指标缓存。
            self.render_training_loss_canvas()

            # 时间轴展示最新训练位置。
            self.render_training_timeline_canvas()

            # 内存图使用最新一条指标。
            self.render_training_memory_canvas()

    def _training_status_from_output_lines(
        self: GuiRecorderDesktopApp, lines: Sequence[str]
    ) -> str | None:
        # 纯函数集中维护训练日志到中文状态的映射，界面方法只负责提交 Tk 变量。
        return training_status_from_output_lines(lines)

    def _training_subprocess_finished(
        self: GuiRecorderDesktopApp,
        return_code: int,
        lines: Sequence[str],
        *,
        process: subprocess.Popen | None = None,
        dataset_mismatch: dict | None = None,
    ) -> None:
        """释放已退出训练进程，并根据返回码更新最终状态。"""

        # ------------------------------- 丢弃旧进程回调 -------------------------------

        # 旧 worker 回调不能恢复按钮或覆盖未来可能已经启动的新训练进程状态。
        if process is not None and self.training_process is not process:
            return

        # ------------------------------- 释放进程和 Reader 引用 -------------------------------

        # 当前进程已经退出，释放句柄和已完成 reader 线程引用。
        self.training_process = None
        self.active_training_session_dirs = ()
        self.training_worker_thread = None

        # ------------------------------- 恢复训练控件 -------------------------------

        # 允许用户启动下一轮训练。
        self.training_start_button.configure(state="normal")
        self._reset_training_control_buttons()

        # 进程已退出，不再保留轮询回调。
        self._stop_training_metrics_poll()

        # 最后一批日志仍需写入右栏并解析检查点标签。
        self._update_training_status_output(lines)

        # ------------------------------- 显示最终退出状态 -------------------------------

        if return_code == 0:
            # 返回码 0 表示训练入口正常完成。
            self.training_status_text.set("训练命令完成")
            self.status.set("训练命令已完成")
            snapshot = getattr(self, "_training_source_rebind_snapshot", None)
            if snapshot is not None and not self.training_stop_requested:
                self._rebind_pruned_training_source(snapshot)
        elif self.training_stop_requested:
            # 用户主动停止不按训练故障展示。
            self.training_status_text.set("训练已停止；可从最近完整检查点继续，未保存进度不保留")
            self.status.set("训练已停止")
        else:
            # 非零且非主动停止属于训练异常退出。
            request = getattr(self, "_training_continue_request", None)
            if (dataset_mismatch is not None and request is not None
                    and self._confirm_training_data_restart(dataset_mismatch, request.get("launch_argv", ()))):
                return
            self.training_status_text.set(f"训练命令退出，返回码：{return_code}")
            self.status.set(f"训练异常退出：{return_code}")

    def _can_rebind_pruned_training_source(self, snapshot: _TrainingSourceRebindSnapshot) -> bool:
        if (self._closing or self.training_process is not None
                or getattr(self, "training_resume_lookup_pending", False)
                or getattr(self, "_training_launch_generation", None) != snapshot.generation):
            return False
        try:
            model_text = self.training_model_path.get().strip()
            output_text = self.training_output_dir.get().strip()
            return bool(model_text and output_text
                        and resolve_gui_path(model_text) == snapshot.source
                        and resolve_gui_path(output_text) == snapshot.output
                        and snapshot.source.parent == snapshot.output
                        and not snapshot.source.exists())
        except (OSError, ValueError, TypeError):
            return False

    def _rebind_pruned_training_source(self, snapshot: _TrainingSourceRebindSnapshot) -> None:
        if not self._can_rebind_pruned_training_source(snapshot):
            return
        # Do not disable Start/Continue while discovering files. Every result
        # is guarded again, so a new task/user edit always wins the race.
        self._training_source_rebind_pending = snapshot

        def worker():
            selected, error = None, ""
            try:
                from guipilot.training.production_checkpoint import find_latest_verified_production_checkpoint
                selected = find_latest_verified_production_checkpoint(snapshot.output)
                if selected is None:
                    raise RuntimeError("输出目录没有已校验的完整检查点")
                if not _checkpoint_can_replace_gui_source(snapshot, selected):
                    raise RuntimeError("最新检查点不属于同一运行的更高进度")
            except Exception as exc:
                error = str(exc)
            self._post_ui_callback(lambda: self._finish_pruned_training_source_rebind(snapshot, selected, error))

        try:
            threading.Thread(target=worker, name="training-source-rebind", daemon=True).start()
        except Exception as exc:
            self._finish_pruned_training_source_rebind(snapshot, None, str(exc))

    def _finish_pruned_training_source_rebind(self, snapshot, selected, error) -> None:
        if getattr(self, "_training_source_rebind_pending", None) is not snapshot:
            return
        self._training_source_rebind_pending = None
        if not self._can_rebind_pruned_training_source(snapshot):
            return
        if not error:
            if not _checkpoint_can_replace_gui_source(snapshot, selected):
                error = "回填检查点的运行身份或进度校验失败"
            elif (not selected.artifact_dir.is_dir()
                  or not (selected.artifact_dir/"guipilot_production_manifest.json").is_file()):
                error = "已校验的检查点在回填前已不存在"
        if error:
            self.training_status_text.set(f"训练完成；原输入已清理，自动定位检查点失败：{error}")
            self.status.set("训练完成；请从输出目录继续训练")
            return
        # This StringVar's existing trace also refreshes the source caption.
        self.training_model_path.set(str(selected.artifact_dir.resolve()))
        self.training_status_text.set(f"训练完成；旧输入已清理，模型目录已更新至 {selected.artifact_dir.name}")
        self.status.set("训练完成；已定位最新完整检查点")

    def render_training_loss_canvas(self: GuiRecorderDesktopApp, _event=None) -> None:
        """Plot effective loss records, with global-step labels but no empty-step gaps."""
        canvas = getattr(self, "training_loss_canvas", None)
        if canvas is None:
            return
        width, height = int(canvas.winfo_width()), int(canvas.winfo_height())
        try:
            raw_rows = self._read_training_losses(include_skipped=True)
        except TypeError:
            raw_rows = self._read_training_losses()  # Legacy/custom display sources.
        reader = getattr(self, "_training_loss_ema_reader", None)
        history = getattr(reader, "history", None)
        retained = history is not None and getattr(reader, "retain_history", False)
        view = getattr(self, "training_loss_range", None)
        full_view = view is not None and view.get() == "全部"
        if retained:
            if getattr(self, "_training_history_storage", None) is not history:
                self._training_history_storage = history
                self.training_history_end = None
            self._update_training_loss_table(history)  # Includes unsupervised rows and timings.
            raw_rows = history
            trend = reader.history_points
        else:
            if getattr(self, "training_history_status", None) is not None:
                self._training_history_storage = ()
                self.training_history_end = None
            self._update_training_loss_table(raw_rows[-6:])
            trend = _display_loss_trend(self, raw_rows)
        if width < 120 or height < 80:
            return

        tail = raw_rows[-1] if raw_rows else None
        tail_key = (tail[0], tail[1], training_loss_definition(tail[2]), tail[2].get("training_run_id")) if tail else None
        key = (width, height, id(history), len(raw_rows), full_view, len(trend), tail_key)
        if reader is not None and getattr(self, "_training_loss_drawn", None) == key:
            return
        self._training_loss_drawn = key if reader is not None else None
        entries = effective_loss_rows(raw_rows)
        selected = entries if full_view else entries[-160:]
        canvas.delete("all")
        interactive = isinstance(canvas, tk.Canvas)
        if interactive:
            canvas._inspect_points = None
            canvas._loss_series = None
            canvas.configure(cursor="crosshair" if selected else "")
        if not selected:
            draw_empty_loss(canvas, width, height)
            return
        left, right, top, bottom = (56 if width >= 240 else 42), width-10, 36, height-30
        if interactive:
            top = min(ui_px(canvas, 44), height-55)
            left, right = ui_px(canvas, 50), width-13
        for index in range(5):
            y = top + index*(bottom-top)/4
            canvas.create_line(left, y, right, y, fill=BORDER if index == 4 else "#EBEFF5")

        first, last = selected[0].position, selected[-1].position
        def x_for(position):
            return left+(right-left)*(position-first)/max(1, last-first)
        by_raw = {entry.raw_position: entry for entry in selected}
        green = []
        positions = getattr(reader, "history_point_positions", None) if retained else None
        if positions is not None and len(positions) == len(trend):
            for raw_position, point in zip(positions, trend):
                entry = by_raw.get(raw_position)
                if entry is not None and math.isfinite(point[1]):
                    green.append((entry.position, point[1], point[2], entry.segment))
        else:
            # Custom/legacy providers have no file-row positions. Match points
            # in record order, never using one global-step dictionary across runs.
            queues = {}
            for entry in entries:
                queues.setdefault(entry.step, deque()).append(entry)
            for point in trend:
                queue = queues.get(point[0])
                if queue:
                    entry = queue.popleft()
                    if first <= entry.position <= last and math.isfinite(point[1]):
                        green.append((entry.position, point[1], point[2], entry.segment))

        if interactive:
            # Pointer inspection uses every effective step, even when thousands
            # of values have to fit on just a few hundred display pixels.
            ema = {point[0]: point[1] for point in green}
        limit = max(160, width)
        visible = _chart_samples(selected, limit, lambda entry: entry.loss, lambda entry: entry.segment)
        green = _chart_samples(green, limit, lambda point: point[1], lambda point: point[3])
        values = [entry.loss for entry in visible] + [point[1] for point in green]
        minimum, maximum = min(values), max(values)
        if minimum == maximum:
            minimum, maximum = minimum-.5, maximum+.5
        def y_for(value):
            return bottom-(value-minimum)*(bottom-top)/(maximum-minimum)
        for tick in range(5):
            canvas.create_text(left-7, top+tick*(bottom-top)/4, text=f"{maximum-tick*(maximum-minimum)/4:.3g}",
                anchor="e", fill=MUTED, font=("Microsoft YaHei UI", 8))

        if interactive:
            region = (left, top, right, bottom)
            draw_loss_series(canvas, region,
                [(x_for(row.position), y_for(row.loss), row.segment) for row in visible],
                [(x_for(p[0]), y_for(p[1]), p[3]) for p in green])
            canvas._inspect_points = (region, tuple((
                x_for(row.position), y_for(row.loss), training_display_step(row.step, row.metrics),
                row.loss, ema.get(row.position), row.metrics.get("step_seconds")) for row in selected))
        else:
            # Lightweight non-image canvases use vector primitives instead.
            for a, b in zip(visible, visible[1:]):
                if a.segment == b.segment:
                    canvas.create_line(x_for(a.position), y_for(a.loss), x_for(b.position), y_for(b.loss),
                        fill="#2378D4", width=1 if green else 3)
            stride = max(1, len(visible)//6)
            for index, entry in enumerate(visible):
                isolated = ((index == 0 or visible[index-1].segment != entry.segment)
                    and (index == len(visible)-1 or visible[index+1].segment != entry.segment))
                if isolated or index % stride == 0:
                    x, y = x_for(entry.position), y_for(entry.loss)
                    canvas.create_oval(x-3, y-3, x+3, y+3, fill="#FFFFFF", outline="#2378D4", width=2)

            for a, b in zip(green, green[1:]):
                if a[3] == b[3]:
                    canvas.create_line(x_for(a[0]), y_for(a[1]), x_for(b[0]), y_for(b[1]), fill="#2F9461", width=3)
            for index, point in enumerate(green):
                if ((index == 0 or green[index-1][3] != point[3])
                        and (index == len(green)-1 or green[index+1][3] != point[3])):
                    x, y = x_for(point[0]), y_for(point[1])
                    canvas.create_oval(x-3, y-3, x+3, y+3, fill="#2F9461", outline="#2F9461")

        modes = {entry.metrics.get("loss_weighting") for entry in selected}
        loss_label = ("加权目标" if modes == {"inverse_frequency"} else "普通CE" if modes == {"uniform"}
            else "损失" if modes == {None} else "训练损失（分段）")
        # Leave room for the longest legend caption at the current Windows font size.
        if interactive:
            loss_label = f"{loss_label}   {selected[-1].loss:.4f}"
        canvas.create_oval(left-4, 12, left+4, 20, fill=LOSS_RAW if interactive else "#2378D4", outline="")
        label_id = canvas.create_text(left+10, 16, text=loss_label, anchor="w", fill=TEXT,
                                      font=(FONT, -ui_px(canvas, 14), "bold") if interactive else (FONT, 9))
        if green:
            bounds = canvas.bbox(label_id) if label_id is not None and hasattr(canvas, "bbox") else None
            x = (bounds[2] if bounds else left+116) + 24
            ema_text = f"未加权CE EMA · {LOSS_TREND_HALF_LIFE_TOKENS}"
            if interactive and last in ema:
                ema_text = f"平滑 EMA   {ema[last]:.4f}"
            canvas.create_oval(x-4, 12, x+4, 20, fill=MINT if interactive else "#2F9461", outline="")
            legend = canvas.create_text(x+10, 16, text=ema_text, anchor="w",
                fill=MINT if interactive else TEXT, font=(FONT, -ui_px(canvas, 14), "bold") if interactive else (FONT, 9))
            if interactive and canvas.bbox(legend)[2] + ui_px(canvas, 200) < right:
                canvas.create_text(right, 16, text=f"半衰期 {LOSS_TREND_HALF_LIFE_TOKENS:,} 词元", anchor="e",
                                   fill=MUTED, font=(FONT, -ui_px(canvas, 12)))
        previous_marker = None
        marker_index = 0
        marker_right = 0
        for entry in selected:
            signature = (entry.metrics.get("configured_micro_batch_size"), entry.metrics.get("gradient_accumulation_steps"), entry.segment)
            if signature == previous_marker:
                continue
            previous_marker = signature
            labels = training_phase_markers(((entry.step, entry.loss, entry.metrics),))
            if not labels or (interactive and entry.position == first):
                continue
            label = labels[0][1]
            x = x_for(entry.position)
            canvas.create_line(x, top, x, bottom, fill="#D7A464", dash=(3,4), width=1)
            if height >= 160:
                at_right = x+(ui_px(canvas, 150) if interactive else 90) > right
                row_offset = 0 if interactive else (marker_index%3)*13
                mark = canvas.create_text(x-3 if at_right else x+3, top+4+row_offset, text=label,
                    anchor="ne" if at_right else "nw", fill="#AD6A19", font=("Microsoft YaHei UI", 8))
                if interactive:
                    x0, _, x1, _ = canvas.bbox(mark)
                    if x0 < marker_right or x1 > right:
                        canvas.delete(mark)
                    else:
                        marker_right = x1 + 12
            marker_index += 1
        first_entry, last_entry = selected[0], selected[-1]
        def axis_step(entry):
            value = training_display_step(entry.step, entry.metrics)
            label = entry.metrics.get("checkpoint_dataset_label")
            if label and interactive and len(str(label)) > 12:
                label = str(label)[:11] + "…"
            return f"{label} · {value}" if label else str(value)
        axis_font = (FONT, -ui_px(canvas, 12)) if interactive else (FONT, 8)
        start_text = canvas.create_text(left, height-12, text=f"步数 {axis_step(first_entry)}", fill=MUTED,
                                        anchor="w", font=axis_font)
        end_text = canvas.create_text(right, height-12, text=f"最新 {axis_step(last_entry)}", fill=MUTED,
                                      anchor="e", font=axis_font)
        if width >= 420:
            description = canvas.create_text((left+right)/2, height-12, text="有效损失记录（等距）",
                                             fill=MUTED, font=axis_font)
            if interactive and (canvas.bbox(start_text)[2]+8 > canvas.bbox(description)[0]
                                or canvas.bbox(end_text)[0]-8 < canvas.bbox(description)[2]):
                canvas.delete(description)
        if interactive:
            refresh_loss_hover(canvas)

    def render_training_timeline_canvas(self: GuiRecorderDesktopApp, _event=None) -> None:
        """Render the single overall progress indicator, without duplicated counters."""
        canvas = self.training_timeline_canvas
        canvas.delete("all")
        width = canvas.winfo_width()
        if width < 120:
            return
        latest = self._latest_training_metric()
        summary = self._training_sequence_summary()
        view = training_progress_view(
            latest, target_epochs=self._training_target_epochs_int(),
            planned_samples=training_decision_sample_count(summary))
        process = getattr(self, "training_process", None)
        try:
            live = process is not None and process.poll() is None
        except (OSError, AttributeError):
            live = False
        snapshot = getattr(self, "_training_source_rebind_snapshot", None)
        if (live and getattr(snapshot, "restart_data_phase", False)
                and (latest is None or latest[0] <= snapshot.global_step
                     or not latest[2].get("checkpoint_dataset_label")
                     or not latest[2].get("data_phase_id")
                     or latest[2].get("data_phase_id") == snapshot.source_metadata.training_state.get("data_phase_id"))):
            # During model/data preparation the metrics file still ends with
            # the old stage. Do not present that cursor as this stage's own.
            latest = None
            view = TrainingProgressView(0., "正在准备新数据阶段", "阶段步数：0 · 已处理 0 个样本", "0%")
        recent = latest is not None and not live
        indicator = getattr(self, "training_compute_status", None)
        if indicator is not None:
            indicator.configure(text=compute_status(latest[2] if latest else {}, live=live,
                launch_id=getattr(self, "_compute_launch_id", None)))
        if recent:
            view = recent_log_progress(view)
        title = getattr(self, "training_timeline_title", None)
        if title is not None:
            title.configure(text="最近日志进度" if recent else "训练进度")
        self.training_progress_text.set(view.primary + "\n" + view.secondary)
        left, right = 5, max(6, width - 5)
        primary = view.primary
        if width < 420 and latest is not None:
            cursor = latest[2].get("sample_cursor")
            primary = (("最近日志 " if recent else "已处理 ") + f"{cursor:,}"
                if isinstance(cursor, int) and not isinstance(cursor, bool) else "最近日志" if recent else "训练进度")
        if width < 240:
            primary = ("日志" if recent else "进度") if width >= 180 else ""
        secondary = "最近日志，非恢复进度" if recent and width < 420 else view.secondary
        if isinstance(canvas, tk.Canvas) and title is not None and draw_training_progress(
                canvas, title, primary, secondary, view.percentage, view.fraction):
            return
        color = MUTED if recent else VIOLET
        canvas.create_text(left, 4, text=primary, anchor="nw", fill=TEXT,
                           font=("Microsoft YaHei UI", 10), width=max(1, right-left-75))
        canvas.create_text(right, 4, text=view.percentage, anchor="ne", fill=color,
                           font=("Microsoft YaHei UI", 10, "bold"))
        canvas.create_line(left, 40, right, 40, fill="#E9EEF5", width=7, capstyle="round")
        if view.fraction > 0:
            canvas.create_line(left, 40, left+(right-left)*view.fraction, 40,
                               fill=color, width=7, capstyle="round")
        canvas.create_text(left, 56, text=secondary, anchor="nw", fill=MUTED,
                           font=("Microsoft YaHei UI", 8), width=max(1, right-left))

    def _training_sequence_summary(self: GuiRecorderDesktopApp):
        """返回稳定训练序列摘要；缓存失效时异步启动唯一重建任务。"""

        # ------------------------------- 解析摘要缓存键 -------------------------------

        # session_dirs 保持训练命令使用的目录顺序。
        session_dirs = self._training_session_dir_list()
        window_options = ({"prediction_window_ms": int(self.training_prediction_window_ms.get())}
                          if hasattr(self, "training_prediction_window_ms") else {})
        if getattr(self, "training_process", None) is not None and hasattr(self, "active_training_prediction_window_ms"):
            window_options = {"prediction_window_ms": self.active_training_prediction_window_ms}

        # 文件版本进入 key，外部录制进程追加 steps 后会自动触发一次新摘要。
        key = training_sequence_summary_cache_key(
            # 目录路径及其 session/steps 文件版本共同参与 key。
            session_dirs,
            **window_options,
        )

        # 当前版本已经完成时直接返回，不再扫描完整录制数据。
        self.training_summary_requested_key = key

        # stable cache 命中时结果可能是摘要对象，也可能是合法的 None。
        if key == self.training_summary_cache_key:
            return self.training_summary_cache

        # 任意摘要正在后台计算时都不再并发启动第二条全量扫描；完成回调会接续最新 requested_key。
        if self.training_summary_pending_key is not None:
            return None

        # 清除已经退出的 worker 引用，避免反复切换目录时列表无限增长。
        self.training_summary_threads = [
            thread for thread in self.training_summary_threads if thread.is_alive()
        ]

        # ------------------------------- 处理空目录状态 -------------------------------

        if not session_dirs:
            # 空目录列表是一个已完成的合法缓存状态。
            self.training_summary_cache_key = key

            # None 表示没有可汇总的数据。
            self.training_summary_cache = None

            # 空目录不需要后台任务。
            self.training_summary_pending_key = None
            return None

        # ------------------------------- 后台构造数据摘要 -------------------------------

        # generation 单调递增，用于识别迟到的旧 worker。
        self.training_summary_generation += 1

        # 当前 worker 固定本次 generation。
        generation = self.training_summary_generation

        # pending_key 阻止并发全量扫描。
        self.training_summary_pending_key = key

        # worker 使用不可变目录快照，避免读取过程中界面修改列表。
        immutable_session_dirs = tuple(session_dirs)

        def worker() -> None:
            # ------------------------------- 构造纯 Python 训练摘要 -------------------------------

            # worker 只读取磁盘和构造纯 Python 摘要，不接触任何 Tk 对象。
            summary = None
            error_message = ""

            try:
                # 扫描录制 session 并计算总时长、会话边界和监督样本数。
                summary = inspect_session_training_sequence(immutable_session_dirs, **window_options)
            except Exception as exc:
                # 错误文本交回主线程；后台线程不能直接弹窗或修改状态栏。
                error_message = str(exc)

            # ------------------------------- 发布主线程完成回调 -------------------------------

            # 主线程按 generation 提交结果，过期 worker 的结果会被丢弃。
            self._post_ui_callback(
                lambda: self._finish_training_sequence_summary(
                    # generation 标识本次目录摘要请求。
                    generation=generation,
                    # cache_key 绑定目录、监督策略和源文件版本。
                    cache_key=key,
                    # summary 是成功扫描得到的数据规模摘要。
                    summary=summary,
                    # error_message 保存后台扫描失败文本。
                    error_message=error_message,
                )
            )

        summary_thread = threading.Thread(
            # worker 执行磁盘扫描和纯 Python 汇总。
            target=worker,
            # generation 写入线程名，便于识别过期扫描。
            name=f"training-sequence-summary-{generation}",
            # 窗口关闭会停止接收结果；daemon 避免慢磁盘阻塞解释器退出。
            daemon=True,
        )

        # 保留线程引用，关闭窗口时可统一回收已结束项。
        self.training_summary_threads.append(summary_thread)

        try:
            # start 成功后 pending_key 由完成回调释放。
            summary_thread.start()
        except Exception as exc:
            # thread.start 失败也必须清除 pending，否则后续重绘永远不会重试。
            self.training_summary_threads.remove(summary_thread)
            self.training_summary_pending_key = None

            # 把失败发布成该 key 的稳定空结果，避免每次重绘立即重复启动线程。
            self.training_summary_cache_key = key
            self.training_summary_cache = None

            # 保留错误供时间轴降级状态展示。
            self.training_summary_error = str(exc)

        # 异步摘要完成前调用方使用目录数量降级绘制。
        return None

    def _finish_training_sequence_summary(
        self: GuiRecorderDesktopApp,
        *,
        generation: int,
        cache_key: tuple[object, ...],
        summary: Any,
        error_message: str,
    ) -> None:
        """在 Tk 主线程提交最新训练序列摘要结果。"""

        # ------------------------------- 丢弃过期 Worker -------------------------------

        # 目录或文件版本已经变化时，旧 worker 结果不能覆盖当前页面。
        if generation != self.training_summary_generation:
            return

        # ------------------------------- 释放 Pending 槽位 -------------------------------

        # 当前 worker 已经结束，先释放 pending 槽位，使最新请求可以接续启动。
        self.training_summary_pending_key = None

        # ------------------------------- 接续更新后的请求 -------------------------------

        # 计算期间目录或监督策略发生变化时丢弃旧结果；可见训练页立即为最新 key 启动下一轮。
        if cache_key != self.training_summary_requested_key:
            # 训练页仍可见时重绘会为最新 requested_key 启动下一轮 worker。
            if not self._closing and self.current_page == "training":
                self.render_training_timeline_canvas()
            return

        # ------------------------------- 发布稳定摘要缓存 -------------------------------

        # 本轮结果仍对应最新请求时才提交为稳定缓存。
        self.training_summary_cache_key = cache_key

        # summary 可能为正常对象，也可能因 worker 失败为 None。
        self.training_summary_cache = summary

        # 错误文本与该稳定缓存版本一起发布。
        self.training_summary_error = error_message

        # ------------------------------- 刷新可见时间轴 -------------------------------

        # 摘要完成后仅在训练页可见时重绘时间轴；切回该页会使用已经提交的缓存。
        if not self._closing and self.current_page == "training":
            self.render_training_timeline_canvas()

    def _poll_system_resource_view(self: GuiRecorderDesktopApp) -> None:
        self._training_resource_after = None
        if self._closing or self.current_page != "training":
            return
        self.render_training_memory_canvas()

    def _sample_system_resources_in_background(self: GuiRecorderDesktopApp) -> None:
        try:
            self._training_resource_usage = sample_system_resources()
        finally:
            self._training_resource_sampling = False

    def render_training_memory_canvas(
        self: GuiRecorderDesktopApp,
        _event: tk.Event | None = None,
    ) -> None:
        """Show device/host capacity, even between steps and when training is idle."""
        canvas = getattr(self, "training_memory_canvas", None)
        if canvas is None or getattr(self, "_closing", False):
            return
        if getattr(self, "current_page", None) == "training" and getattr(self, "_training_resource_after", None) is None:
            if not getattr(self, "_training_resource_sampling", False):
                self._training_resource_sampling = True
                threading.Thread(target=self._sample_system_resources_in_background,
                                 name="training-resource-sample", daemon=True).start()
            self._training_resource_after = self.root.after(1500, self._poll_system_resource_view)
        width, height = canvas.winfo_width(), canvas.winfo_height()
        rows = getattr(self, "_training_resource_usage", ())
        if width < 80 or height < 30:
            return
        key = (width, height, rows)
        if getattr(self, "_training_resource_drawn", None) == key:
            return
        self._training_resource_drawn = key
        canvas.delete("all")
        if isinstance(canvas, tk.Canvas):
            canvas._tile_readings = ()
        if not rows:
            canvas.create_text(4, 8, text="正在读取系统资源…", anchor="nw", fill="#64748B",
                               font=("Microsoft YaHei UI", 9))
            return
        y = 3
        def text_bottom(item, fallback):
            # Real glyph bounds account for Windows font scaling and wrapped
            # values. The fallback keeps non-Tk display adapters lightweight.
            bounds = canvas.bbox(item) if hasattr(canvas, "bbox") and item is not None else None
            return bounds[3] if bounds else fallback
        tiles = isinstance(canvas, tk.Canvas) and width >= 250
        if tiles:
            y = draw_resource_tiles(canvas, width, rows)
        for row in (() if tiles else rows):
            fraction = row.fraction
            percent = getattr(row, "unit", "bytes") == "percent"
            color = (MINT if percent else "#D54053" if fraction >= .95 else "#DC822F" if fraction >= .8
                     else VIOLET if "GPU" in row.name else "#387ED1" if "物理" in row.name else "#C46B96")
            title = canvas.create_text(4, y, text=row.name, anchor="nw", fill=INK,
                font=("Microsoft YaHei UI", 9), width=max(1, width-90) if percent else width-8)
            bottom = text_bottom(title, y+14)
            if percent:
                value = canvas.create_text(width-4, y, text=row.display, anchor="ne", fill=TEXT,
                                           font=("Microsoft YaHei UI", 9))
                bottom = max(bottom, text_bottom(value, y+14))
            else:
                value = canvas.create_text(4, bottom+2, text=row.display, anchor="nw", fill=TEXT,
                    font=("Microsoft YaHei UI", 8), width=width-8)
                bottom = text_bottom(value, bottom+16)
            bar_top = bottom+5
            canvas.create_rectangle(4, bar_top, width-4, bar_top+5, fill="#EDEDF7", width=0)
            if fraction:
                canvas.create_rectangle(4, bar_top, 4+(width-8)*fraction, bar_top+5, fill=color, width=0)
            y = bar_top+16
        desired = max(128, math.ceil(y+3))
        if hasattr(canvas, "cget") and int(canvas.cget("height")) != desired:
            canvas.configure(height=desired)
        shell = getattr(self, "training_resources_shell", None)
        title = getattr(self, "training_resources_title", None)
        if shell is not None and title is not None:
            shell_height = desired + title.winfo_reqheight() + 30
            if int(shell.cget("height")) != shell_height:
                shell.configure(height=shell_height)
                sync = getattr(self, "_sync_training_center_geometry", None)
                if sync is not None:
                    sync()

    def _update_training_status_box(
        self: GuiRecorderDesktopApp, latest: tuple[int, float, dict[str, Any]] | None
    ) -> None:
        """用最新指标和聚合 profile 摘要替换训练状态文本框。"""

        # ------------------------------- 校验状态控件 -------------------------------

        # 状态框尚未构造时跳过异步刷新。
        box = getattr(self, "training_status_box", None)
        if box is None:
            return

        # ------------------------------- 构造无指标占位状态 -------------------------------

        if latest is None:
            # 占位行与有指标状态使用相同字段顺序，避免首次更新时布局跳动。
            lines = [
                "训练参数策略：-",
                "训练微步：-",
                training_accumulation_status_line({}),
                "当前会话：-",
                "轮内位置：-",
                "KV 缓存：-",
                "缓存 Token：-",
                "缓存后端：-",
                "最近检查点：-",
                f"最近完整保存：{getattr(self, 'training_latest_full_save_text', '-')}",
                training_profile_config_line(
                    debug_profile=bool(self.training_debug_profile.get()),
                    profile_steps=self.training_profile_steps.get(),
                ),
            ]
        else:
            # ------------------------------- 解析最新训练指标 -------------------------------

            # step/loss/metrics 来自最近一条合法指标记录。
            step, loss, metrics = latest

            # profile 聚合需要当前有界尾部的完整 payload。
            metric_payloads = self._read_training_metric_payloads()

            # profile_sample_available 区分“未开启”与“当前记录刚好无阶段耗时”。
            profile_sample_available = any(
                _metrics_payload_has_profile_stage_seconds(payload)
                for payload in metric_payloads
            )

            # 下面字段允许旧 metrics 缺省，状态框使用短横线显示未知值。
            epoch_position = metrics.get("epoch_position", "-")

            # epoch_steps 是当前数据计划的每轮步数。
            epoch_steps = metrics.get("epoch_steps", "-")

            # checkpoint_path 缺失或空字符串均显示短横线。
            checkpoint = metrics.get("checkpoint_path") or "-"

            # batch_size 是当前真实 Micro Batch 行数。
            batch_size = metrics.get("batch_size", "-")

            # ------------------------------- 组合状态文本行 -------------------------------

            lines = [
                f"训练参数策略：{training_parameter_policy_label(metrics.get('trainable_parameter_policy', 'lora_qkv_plus_resident_non_backbone'), metrics.get('training_mode'))}",
                *training_objective_status_lines(metrics, loss=loss),
                f"训练微步：{step}",
                training_accumulation_status_line(metrics),
                *([f"输出头策略：{training_output_head_metric_label(metrics)}"]
                  if metrics.get("output_head_kind") in ("partitioned", "lora") else []),
                *training_execution_progress_lines(metrics, step=step),
                training_window_loss_status_line(metrics),
                f"批大小：{batch_size}",
                *training_history_prefix_status_lines(metrics),
                *training_cache_status_lines(metrics),
                f"当前会话：{metrics.get('session_id', '-')}",
                f"轮内位置：{epoch_position} / {epoch_steps}",
                *training_step_time_lines_from_metrics(
                    metrics, profile_sample_available=profile_sample_available
                ),
                *training_profile_summary_lines_from_records(metric_payloads),
                f"最近检查点：{checkpoint}",
                f"最近完整保存：{getattr(self, 'training_latest_full_save_text', '-')}",
                training_profile_config_line(
                    debug_profile=bool(self.training_debug_profile.get()),
                    profile_steps=self.training_profile_steps.get(),
                ),
            ]
            if metrics.get("progress_format") == "sample_cursor":
                lines.append(
                    f"阶段：{metrics.get('phase_id', '-')}；起始微步={metrics.get('phase_start_global_step', '-')}；"
                    f"起始样本={metrics.get('phase_start_sample_cursor', '-')}"
                )
            start_tokens_policy = training_loss_policy(metrics)
            if start_tokens_policy is not None:
                lines.append("起始标签损失：" + ("开启" if start_tokens_policy else "屏蔽（固定标签仍作为输入）"))
            resume_note = getattr(self, "training_resume_cursor_note", "")
            if resume_note:
                lines.append("恢复样本坐标已验证；后续以实时游标为准"
                             if metrics.get("progress_format") == "sample_cursor" else resume_note)
            trend_records = []
            for payload in metric_payloads:
                try:
                    raw_metrics = payload.get("metrics") or {}
                    raw_loss = float(payload["loss"])
                    if isinstance(raw_metrics, dict) and math.isfinite(raw_loss):
                        trend_records.append((int(payload["step"]), raw_loss, raw_metrics))
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
            trend = _display_loss_trend(self, trend_records)
            if trend:
                _trend_step, mean_loss, count = trend[-1]
                lines.append(f"未加权CE EMA：{mean_loss:.4f}（监督位置等权；半衰期{LOSS_TREND_HALF_LIFE_TOKENS}词元；本段累计{count}；不改变反传目标）")
            if getattr(self, "training_metric_warning", ""):
                lines.append(self.training_metric_warning)
            if metrics.get("cache_backend") == "cpu_authoritative_layer_streaming":
                # Profile stages and full source paths can be many lines.
                # Never let them hide live timing or the latest artifacts.
                summary = training_streaming_status_summary_lines(
                    metrics, step=step,
                    latest_full_save=getattr(self, "training_latest_full_save_text", "-"),
                    warning=getattr(self, "training_metric_warning", ""),
                )
                lines = [
                    *summary, "", "—— 详细状态 ——",
                    *training_streaming_memory_detail_lines(metrics), *lines,
                ]

        # ------------------------------- 原子替换只读文本 -------------------------------

        text = "\n".join(lines)
        path_variable = getattr(self, "training_metrics_path", None)
        metrics_path = path_variable.get() if path_variable is not None else ""
        context = (str(metrics_path), latest is not None,
                   latest[2].get("training_run_id") if latest is not None else None)
        process = getattr(self, "training_process", None)
        process_key = (id(process), getattr(process, "pid", None)) if process is not None else None
        new_process = process_key is not None and process_key != getattr(self, "_training_status_process_key", None)
        same_box = getattr(self, "_training_status_rendered_box", None) is box
        reset_view = not same_box or new_process or context != getattr(self, "_training_status_context", None)

        # The poller runs every second even without a new metrics row. Avoid
        # touching Text at all when its content has not actually changed.
        if not same_box or text != getattr(self, "_training_status_rendered_text", None):
            # Save a text index, not a fraction of the document: profile rows
            # and wrapped lines can change the total height between updates.
            top_index = None if reset_view else box.index("@0,0")
            box.configure(state="normal")
            try:
                box.delete("1.0", "end")
                box.insert("1.0", text)
            finally:
                box.configure(state="disabled")
            if top_index is not None:
                box.yview(top_index)
            else:
                box.yview_moveto(0.0)
            self._training_status_rendered_box = box
            self._training_status_rendered_text = text
        elif reset_view:
            box.yview_moveto(0.0)
        self._training_status_context = context
        if process_key is not None:
            # Keep only a lightweight identity, not the old Popen/pipe owner.
            # A completed process becoming None is not a new run.
            self._training_status_process_key = process_key

    def _read_training_metric_payloads(
        self: GuiRecorderDesktopApp, *, max_lines: int = 240
    ) -> tuple[dict[str, Any], ...]:
        """按文件版本缓存并解析指标 JSONL 的有界尾部。"""

        # ------------------------------- 定位并版本化指标文件 -------------------------------

        # 显式 metrics 路径优先；空值回退生产训练默认文件名。
        path = (
            Path(self.training_metrics_path.get())
            if self.training_metrics_path.get()
            else Path(self.training_output_dir.get())
            / "qwen-production-session-metrics.jsonl"
        )

        try:
            # stat 只读取轻量文件元数据，不打开完整 JSONL。
            stat = path.stat()
        except OSError:
            # 文件尚未创建或刚被训练进程替换时清空旧缓存，避免显示上一轮指标。
            self.training_metrics_cache_key = None
            self.training_metrics_cache = ()
            return ()

        # size/mtime_ns 变化表示训练进程追加了新指标；max_lines 也是结果语义的一部分。
        if getattr(self, "training_metrics_pending_fresh_run", False):
            current_version = (stat.st_size, stat.st_mtime_ns)
            if current_version == getattr(self, "training_metrics_launch_version", None):
                return ()
            self.training_metrics_pending_fresh_run = False
        cache_key = (
            str(path.resolve(strict=False)),
            int(stat.st_size),
            int(stat.st_mtime_ns),
            int(max_lines),
        )

        # loss、timeline、memory 和状态框在同一轮重绘中共享解析结果。
        if cache_key == self.training_metrics_cache_key:
            return self.training_metrics_cache

        # ------------------------------- 解析 JSONL 尾部 -------------------------------
        records: list[dict[str, Any]] = []

        try:
            # tail helper 从文件末端读取最多 max_lines 行，避免长训练持续增大 GUI 解析成本。
            for line in _read_text_tail_lines(path, max_lines=max_lines):
                # 空行和日志分隔行不参与 JSON 解析。
                if not line:
                    continue

                try:
                    # 每行必须是一个独立 JSON 对象。
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    # 训练进程可能正在追加最后一行；跳过半行，下一轮文件版本变化后再读取。
                    continue

                # 非对象 JSON 对训练图表没有字段语义。
                if isinstance(payload, dict):
                    records.append(payload)

        except OSError:
            # 文件在 stat 后被轮换属于正常并发窗口，本轮不发布不完整缓存。
            return ()

        # 只有完整读取结束后才发布缓存。
        self.training_metrics_cache_key = cache_key

        # tuple 防止三个图表意外修改共享记录顺序。
        self.training_metrics_cache = tuple(records)

        # 返回刚发布的不可变缓存。
        return self.training_metrics_cache

    def _read_training_losses(
        self: GuiRecorderDesktopApp, *, include_skipped: bool = False
    ) -> tuple[tuple[int, float, dict[str, Any]], ...]:
        """Keep bounded raw rows but an incremental EMA of the full metrics file."""

        if hasattr(self, "training_metrics_path") and hasattr(self, "training_output_dir"):
            from .loss_trend import LossEmaFileReader

            path = (Path(self.training_metrics_path.get()) if self.training_metrics_path.get()
                    else Path(self.training_output_dir.get()) / "qwen-production-session-metrics.jsonl")
            if getattr(self, "training_metrics_pending_fresh_run", False):
                self._training_loss_ema_reader = None
                try:
                    info = path.stat()
                except OSError:
                    return ()
                if (info.st_size, info.st_mtime_ns) == getattr(self, "training_metrics_launch_version", None):
                    return ()
                self.training_metrics_pending_fresh_run = False
            reader = getattr(self, "_training_loss_ema_reader", None)
            if reader is None:
                reader = self._training_loss_ema_reader = LossEmaFileReader(retain_history=True)
            records = reader.read(path, include_skipped=include_skipped)
            if reader.warning:
                self.training_metric_warning = reader.warning
            return records

        # ------------------------------- 初始化结果 -------------------------------

        # 只从有界 metrics 尾部提取合法 loss，默认排除明确标记为 skipped 的记录。
        records: list[tuple[int, float, dict[str, Any]]] = []

        # ------------------------------- 解析每条指标记录 -------------------------------

        # 单条损坏或缺少 loss 的记录不能让整张曲线瞬间清空。
        for payload in self._read_training_metric_payloads(max_lines=240):
            # metrics 不是对象时按空字段处理。
            metrics = (
                payload.get("metrics", {})
                if isinstance(payload.get("metrics", {}), dict)
                else {}
            )

            # 普通损失曲线跳过没有发生 optimizer update 的记录。
            if bool(metrics.get("loss_skipped")) and not include_skipped:
                continue

            try:
                # step 缺失时使用当前合法记录顺序回退。
                step = int(payload.get("step", len(records) + 1))

                # loss 必须可转换成浮点数。
                loss = float(payload["loss"])
            except (KeyError, TypeError, ValueError):
                # 单行字段不完整时跳过，不影响其余合法指标。
                continue
            if step <= 0 or not math.isfinite(loss):
                self.training_metric_warning = "已忽略非有限或无效损失指标，请检查训练日志"
                continue

            # 保留完整 metrics 供时间轴、内存和状态框共同使用。
            records.append((step, loss, metrics))

        # ------------------------------- 返回不可变记录 -------------------------------

        return tuple(records)

    def _latest_training_metric(
        self: GuiRecorderDesktopApp,
    ) -> tuple[int, float, dict[str, Any]] | None:
        """返回最后一条可解析训练指标，包括跳过更新的 Step。"""

        # ------------------------------- 读取含跳过记录的尾部 -------------------------------

        # 最新状态允许使用 skipped step，因为内存和 KV 指标仍然有效。
        losses = self._read_training_losses(include_skipped=True)

        # ------------------------------- 返回最后记录 -------------------------------

        # 空指标文件返回 None。
        return losses[-1] if losses else None

    def _training_timeline_fraction(
        self: GuiRecorderDesktopApp,
        latest: tuple[int, float, dict[str, Any]] | None,
        summary,
    ) -> float:
        """按可用精度从高到低计算训练时间轴位置比例。"""

        # ------------------------------- 处理无指标状态 -------------------------------

        # 优先按真实 session 时间位置定位，缺失时依次回退轮内步数和总目标步数。
        if latest is None:
            return 0.0

        # ------------------------------- 优先使用真实序列时间 -------------------------------

        # step 是全局训练步；metrics 提供更精确的样本时间位置。
        step, _loss, metrics = latest

        # sequence_position_ms 是当前样本在拼接会话序列中的毫秒位置。
        sequence_position_ms = metrics.get("sequence_position_ms")

        # total_duration_ms 来自异步训练数据摘要。
        total_duration_ms = int(getattr(summary, "total_duration_ms", 0) or 0)

        # 有真实时间坐标时优先按时间比例定位。
        if sequence_position_ms is not None and total_duration_ms > 0:
            return max(0.0, min(1.0, int(sequence_position_ms) / total_duration_ms))

        # ------------------------------- 回退轮内 Step -------------------------------

        if metrics.get("progress_format") == "sample_cursor":
            # An exact completed-epoch boundary is the end of the last
            # observed epoch, not a fabricated restart at global step / B.
            count = metrics.get("epoch_sample_count")
            cursor = metrics.get("epoch_sample_cursor")
            if (isinstance(count, int) and not isinstance(count, bool) and count > 0
                    and isinstance(cursor, int) and not isinstance(cursor, bool) and 0 <= cursor < count):
                return 1.0 if cursor == 0 and metrics.get("sample_cursor", 0) > 0 else cursor/count
            return 0.0  # Missing sample telemetry must not be guessed from microsteps.

        # epoch_position 是当前轮内已完成 Step。
        epoch_position = metrics.get("epoch_position")

        # epoch_steps 是当前轮总 Step。
        epoch_steps = metrics.get("epoch_steps")

        # 两者完整时按轮内位置定位。
        if epoch_position is not None and epoch_steps:
            return max(0.0, min(1.0, int(epoch_position) / max(1, int(epoch_steps))))

        # ------------------------------- 回退全局目标 Step -------------------------------

        # target_steps 是 GUI 展示的全局目标步数。
        target_steps = metrics.get("target_steps")

        # 最后按全局 Step 比例降级。
        if target_steps:
            return max(0.0, min(1.0, int(step) / max(1, int(target_steps))))

        # 没有任何位置字段时停留在起点。
        return 0.0

    def _training_progress_summary(
        self: GuiRecorderDesktopApp,
        latest: tuple[int, float, dict[str, Any]] | None,
        summary,
    ) -> str:
        """构造训练时间轴下方的轮次、时间、步数和损失摘要。"""

        # ------------------------------- 读取目标轮数 -------------------------------

        # 构造时间轴下方的人工可读进度摘要，不修改训练状态。
        target_epochs = self._training_target_epochs_int()

        # ------------------------------- 构造尚未开始状态 -------------------------------

        if latest is None:
            # 摘要就绪时可提前展示总计划步数。
            planned_turns = training_decision_sample_count(summary)

            # 每轮步数乘目标轮数得到总计划。
            if planned_turns:
                maximum_var = getattr(self, "training_max_steps", None)
                maximum = maximum_var.get().strip() if maximum_var is not None else "0"
                limit = f"本次最多 {maximum} 步" if maximum.isdigit() and int(maximum) > 0 else "按目标轮数运行"
                return f"计划轮数：{target_epochs}   候选样本：{planned_turns}\n{limit}；实际批次数按分段计算"

            if summary is None:
                return "尚未开始"
            return "无有效操作组" if hasattr(self, "training_prediction_window_ms") else "无有效关键决策帧"

        # ------------------------------- 解析已运行进度 -------------------------------

        # 解包最近训练位置、损失及扩展字段。
        step, loss, metrics = latest

        # target_steps 缺失时至少使用当前 step 作为分母。
        target_steps = int(metrics.get("target_steps") or max(1, step))

        # epoch_steps 优先使用生产指标，其次使用数据摘要。
        if metrics.get("progress_format") == "sample_cursor":
            completed_epochs = int(metrics.get("completed_epochs", 0))
        else:
            epoch_steps = int(
                metrics.get("epoch_steps")
                or max(1, self._training_planned_steps_per_epoch(summary) or 1)
            )
            completed_epochs = int(step) // max(1, epoch_steps)

        # sequence_position_ms 是当前样本在拼接训练序列中的位置。
        sequence_position_ms = int(metrics.get("sequence_position_ms", 0))
        total_duration_ms = int(getattr(summary, "total_duration_ms", 0) or 0)

        # position_text 在摘要可用时同时显示总时长。
        position_text = format_ms(sequence_position_ms)

        # 摘要已就绪时展示当前位置和完整序列时长。
        if total_duration_ms > 0:
            position_text = f"{position_text} / {format_ms(total_duration_ms)}"

        # skipped 记录不显示误导性的数值损失。
        loss_text = "已跳过" if bool(metrics.get("loss_skipped")) else f"{loss:.4f}"
        loss_caption = "加权目标" if metrics.get("loss_weighting") == "inverse_frequency" else "损失"

        # ------------------------------- 返回双行摘要 -------------------------------

        if metrics.get("progress_format") == "sample_cursor":
            cursor = metrics.get("sample_cursor", "-")
            optimizer = metrics.get("optimizer_step", "-")
            batch = metrics.get("configured_micro_batch_size", "-")
            accumulation = metrics.get("gradient_accumulation_steps", "-")
            return (
                f"轮次：{completed_epochs} / {target_epochs}   当前：{position_text}\n"
                f"累计微步：{step} / {target_steps}   已消费样本：{cursor}\n"
                f"Adam更新：{optimizer}   B{batch}/G{accumulation}   {loss_caption}：{loss_text}"
            )
        return (
            f"轮次：{completed_epochs} / {target_epochs}   当前：{position_text}\n"
            f"步数：{step} / {target_steps}   {loss_caption}：{loss_text}"
        )

    def _training_planned_steps_per_epoch(self: GuiRecorderDesktopApp, summary) -> int:
        """从训练数据摘要推导当前监督策略下的每轮计划步数。"""

        # ------------------------------- 处理摘要未就绪 -------------------------------

        # 摘要载入前返回 0；关键帧策略优先使用实际可监督关键 transition 数。
        if summary is None:
            return 0

        # ------------------------------- 应用监督策略 -------------------------------

        # An empty effective decision stream is zero, never all raw turns.
        return training_decision_sample_count(summary)

    def _training_target_epochs_int(self: GuiRecorderDesktopApp) -> int:
        """返回用于预览的正目标轮数，不替代启动时的严格校验。"""

        # ------------------------------- 解析输入框 -------------------------------

        # 输入框编辑中的非法中间态暂时回退 1，启动时仍由训练 CLI 严格拒绝。
        try:
            if self.training_process is not None and hasattr(self, "active_training_target_epochs"):
                return max(1, int(self.active_training_target_epochs))
            # 预览至少按一轮计算。
            return max(1, int(self.training_target_epochs.get()))
        except Exception:
            # 用户正在输入空值或非法字符时保持图表可绘制。
            return 1

    def _training_history_scope_value(self) -> str:
        variable = getattr(self, "training_history_scope", None)
        value = variable.get() if variable is not None else getattr(self, "_training_history_scope_override", EFFECTIVE)
        return value if value in TABLE_SCOPE_LABELS else EFFECTIVE

    def _training_table_rows(self, raw_rows=None):
        raw_rows = getattr(self, "_training_history_storage", ()) if raw_rows is None else raw_rows
        scope = self._training_history_scope_value()
        key = (id(raw_rows), len(raw_rows), scope)
        if getattr(self, "_training_table_cache_key", None) != key:
            self._training_table_cache_key = key
            self._training_table_cache = training_table_rows(raw_rows, scope)
        return self._training_table_cache

    def _refresh_training_history_scope_buttons(self):
        scope = self._training_history_scope_value()
        for value, button in getattr(self, "training_history_scope_buttons", {}).items():
            active = value == scope
            button.configure(background=VIOLET_SOFT if active else SURFACE,
                activebackground="#E2DBFF" if active else SUBTLE, foreground=VIOLET_DEEP if active else TEXT,
                activeforeground=VIOLET_DEEP if active else INK,
                highlightbackground="#CEC2FF" if active else BORDER)

    def _set_training_history_scope(self, scope):
        if scope not in TABLE_SCOPE_LABELS:
            raise ValueError("unsupported table scope")
        raw = getattr(self, "_training_history_storage", ())
        old_rows = self._training_table_rows(raw)
        end = getattr(self, "training_history_end", None)
        anchor = old_rows[min(end, len(old_rows))-1] if end and old_rows else None
        variable = getattr(self, "training_history_scope", None)
        if variable is not None:
            variable.set(scope)
        else:
            self._training_history_scope_override = scope
        rows = self._training_table_rows(raw)
        self.training_history_notice = ""
        if anchor is not None:
            raw_positions = {id(row): index for index, row in enumerate(raw)}
            position = raw_positions.get(id(anchor), -1)
            preceding = [index for index, row in enumerate(rows) if raw_positions.get(id(row), -1) <= position]
            self.training_history_end = min(len(rows), max(len(self.training_loss_row_vars), preceding[-1]+1 if preceding else 0))
        else:
            self.training_history_end = None
        self._refresh_training_history_scope_buttons()
        self._update_training_loss_table(raw)

    def _navigate_training_history(self: GuiRecorderDesktopApp, direction: int) -> None:
        raw = getattr(self, "_training_history_storage", ())
        rows = self._training_table_rows(raw)
        self.training_history_notice = ""
        size = len(self.training_loss_row_vars)
        end = len(rows) if self.training_history_end is None else self.training_history_end
        if direction < 0 and end <= size:
            return
        requested = end + direction * size
        self.training_history_end = None if direction == 0 or requested >= len(rows) else requested
        self._update_training_loss_table(raw)

    def _jump_training_history(self: GuiRecorderDesktopApp) -> None:
        try:
            step = int(self.training_history_step.get())
        except ValueError:
            self.training_history_status.set("请输入步数")
            return
        raw = getattr(self, "_training_history_storage", ())
        latest_phase = raw[-1][2].get("data_phase_id") if raw and raw[-1][2].get("checkpoint_dataset_label") else None
        target = next((row for row in reversed(raw)
                       if (latest_phase is None or row[2].get("data_phase_id") == latest_phase)
                       and training_display_step(row[0], row[2]) == step), None)
        if target is not None:
            if self._training_history_scope_value() == EFFECTIVE and model_compute_kind(target[2]) is None:
                variable = getattr(self, "training_history_scope", None)
                if variable is not None:
                    variable.set(ALL)
                else:
                    self._training_history_scope_override = ALL
                self._refresh_training_history_scope_buttons()
                self.training_history_notice = f"步{step}无模型计算，已显示全部"
            else:
                self.training_history_notice = ""
            rows = self._training_table_rows(raw)
            for index, row in enumerate(rows):
                if row is not target:
                    continue
                self.training_history_end = min(len(rows), max(index + 1, len(self.training_loss_row_vars)))
                self._update_training_loss_table(raw)
                return
        self.training_history_status.set(f"未找到{'当前阶段的' if latest_phase else ''}步数 {step}")

    def _update_training_loss_table(
        self: GuiRecorderDesktopApp,
        rows: Sequence[tuple[int, float, dict[str, Any]]],
    ) -> None:
        """Display a fixed-size slice without rebuilding row widgets."""

        # ------------------------------- 校验表格控件 -------------------------------

        # 表格控件尚未构造时不处理异步指标刷新。
        row_vars = getattr(self, "training_loss_row_vars", None)
        if row_vars is None:
            return

        # ------------------------------- 选择可见记录 -------------------------------

        raw_total = len(rows)
        if hasattr(self, "_show_training_table") and self._training_has_records != bool(raw_total):
            self._show_training_table(raw_total)
        rows = self._training_table_rows(rows)
        end = getattr(self, "training_history_end", None)
        end = len(rows) if end is None else min(end, len(rows))
        start = max(0, end - len(row_vars))
        visible_rows = rows[start:end]
        # Nothing to display yet: keep navigation available but don't reserve six blank rows.
        if getattr(self, "_training_detail_visible", None) is not None and self._training_detail_visible != bool(visible_rows):
            self._training_detail_visible = bool(visible_rows)
            for widget in self._training_detail_cells:
                if self._training_detail_visible:
                    widget.grid()
                else:
                    widget.grid_remove()
        status = getattr(self, "training_history_status", None)
        if status is not None:
            scope = self._training_history_scope_value()
            label = TABLE_SCOPE_LABELS[scope]
            text = (f"{label} {start+1}–{end} / {len(rows)} 条" if end else "暂无模型计算记录" if scope == EFFECTIVE else "暂无记录")
            if scope == EFFECTIVE and raw_total != len(rows):
                text += f" · 全部{raw_total}条"
            notice = getattr(self, "training_history_notice", "")
            if notice:
                text = notice + " · " + text
            if status.get() != text:
                status.set(text)

        # ------------------------------- 更新固定行变量 -------------------------------

        for row_index, variables in enumerate(row_vars):
            # ------------------------------- 清空无数据行 -------------------------------

            if row_index >= len(visible_rows):
                # 本轮没有对应数据时清空旧文本，不能把上一次训练结果误留在空行中。
                for value_var in variables:
                    if value_var.get():
                        value_var.set("")
                continue

            # ------------------------------- 解析可见指标行 -------------------------------

            # 当前表格行对应的一条指标记录。
            step, loss, metrics = visible_rows[row_index]

            # epoch/position/session 都来自 metrics，可缺省为人工可读的短横线。
            epoch = metrics.get("epoch", "-")
            position = metrics.get(
                "sequence_position", metrics.get("sequence_position_ms", "-")
            )

            # 毫秒数转换为播放器一致的时间文本。
            if isinstance(position, int):
                position = format_ms(position)

            # session_id 优先，兼容旧指标中的 session_index/session。
            session = metrics.get(
                "session_id", metrics.get("session_index", metrics.get("session", "-"))
            )
            if metrics.get("checkpoint_dataset_label"):
                session = f"{metrics['checkpoint_dataset_label']} · {session}"

            # ------------------------------- 写入当前表格行 -------------------------------

            shown_loss = f"{loss:.4f}" if chart_loss_is_valid(loss, metrics) else "—"
            values = (str(training_display_step(step, metrics)), str(epoch), str(position), shown_loss, str(session))
            if len(variables) == 7:
                def timing(field):
                    try:
                        seconds = float(metrics[field])
                    except (KeyError, ValueError, TypeError, OverflowError):
                        return "—"
                    return f"{seconds:.2f} s" if math.isfinite(seconds) and seconds >= 0 else "—"
                values = (*values[:4], timing("train_step_seconds"), timing("step_seconds"), str(session))

            # strict=True 保证列定义和字段数量一旦错位立即暴露。
            for value_var, value in zip(variables, values, strict=True):
                if value_var.get() != value:
                    value_var.set(value)
