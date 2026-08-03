"""训练页构建、训练进程控制和指标可视化。"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from collections import deque
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from .desktop_controller import GuiRecorderDesktopApp

from .desktop_widgets import AutoHideScrollbar, RoundedDropdown
from .processes import terminate_process_tree
from .review_metadata import (
    training_action_space_from_session,
    write_training_action_space,
)
from .review_steps import format_ms
from .training_ui import (
    _compact_training_artifact_line,
    _metrics_payload_has_profile_stage_seconds,
    _read_text_tail_lines,
    build_production_training_command,
    inspect_session_training_sequence,
    training_memory_rows_from_metrics,
    training_profile_config_line,
    training_profile_summary_lines_from_records,
    training_sequence_summary_cache_key,
    training_status_from_output_lines,
    training_step_time_lines_from_metrics,
)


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
        """构造训练配置栏、指标图表、会话时间线和进程状态面板。"""

        # ------------------------------- 构造训练配置、可视化和状态工作区 -------------------------------

        # root 是训练页的全尺寸背景容器。
        root = tk.Frame(self.training_tab, background="#F4F7FB")

        # root 填满导航栏下方全部可用空间。
        root.pack(fill="both", expand=True)

        # ------------------------------- 左侧训练配置栏 -------------------------------

        # rail_shell 提供固定宽度的圆角配置栏。
        rail_shell, rail = self._rounded_container(
            # 左栏与中央图表、右侧状态面板并列放入 root。
            root,
            # 固定宽度避免参数输入框随窗口无意义拉伸。
            width=330,
            # 内部使用白色表单背景。
            fill="#FFFFFF",
            # 圆角外部融入页面底色。
            bg="#F4F7FB",
            # 14 像素圆角与其它页面主面板一致。
            radius=14,
            # 浅灰描边分隔配置栏。
            border="#D3DCE8",
            # 为圆角边框预留内部安全边距。
            pad=8,
        )

        # 左栏固定在页面左侧，只沿垂直方向铺满。
        rail_shell.pack(side="left", fill="y", padx=(22, 25), pady=(26, 24))

        # 禁止表单内容反向改变固定宽度。
        rail.pack_propagate(False)

        # ------------------------------- 固定底部训练命令 -------------------------------

        # 底部主操作固定可见，配置字段放进独立滚动区，低分辨率窗口不会截断按钮。
        rail_footer = tk.Frame(rail, background="#FFFFFF")

        # footer 固定在左栏底部并横向铺满。
        rail_footer.pack(side="bottom", fill="x", padx=23)

        # ------------------------------- 配置字段纵向滚动 -------------------------------

        # rail_scroll 承载高度可能超过窗口的全部训练参数。
        rail_scroll = tk.Canvas(rail, background="#FFFFFF", highlightthickness=0, bd=0)

        # 高级训练参数超过最小窗口高度时显示稳定滚动入口，底部训练按钮继续固定可见。
        training_scrollbar = AutoHideScrollbar(
            # 滚动条与 Canvas 共享配置栏父容器。
            rail,
            # 配置栏只允许纵向滚动。
            orient="vertical",
            # 拖动滚动条直接控制 Canvas yview。
            command=rail_scroll.yview,
            # 10 像素宽度保持可发现性。
            width=10,
            # flat 样式避免系统立体边框。
            relief="flat",
            # 关闭控件边框。
            bd=0,
            # 关闭焦点高亮。
            highlightthickness=0,
        )

        # Canvas 滚动时反向同步滚动条滑块。
        rail_scroll.configure(yscrollcommand=training_scrollbar.set)

        # Canvas 占据滚动条之外的全部配置栏空间。
        rail_scroll.pack(
            # side="left" 让配置 Canvas 位于滚动条左侧。
            side="left",
            # fill="both" 允许配置 Canvas 填满可用宽高。
            fill="both",
            # expand=True 把配置栏剩余空间分配给 Canvas。
            expand=True,
            # padx 为左侧内容和右侧滚动条分别保留间距。
            padx=(23, 6),
            # pady 让配置内容从页面标题下方开始。
            pady=(22, 0),
        )

        # 滚动条固定在右侧，内容不溢出时自动隐藏。
        training_scrollbar.pack(
            # side="right" 把滚动条固定到配置栏右边缘。
            side="right",
            # fill="y" 让滚动条覆盖可用纵向空间。
            fill="y",
            # padx 在滚动条右侧保留面板内边距。
            padx=(0, 12),
            # pady 让滚动条从配置内容顶部而非标题栏顶部开始。
            pady=(22, 0),
            # before 确保滚动条在 rail_scroll 之前参与 pack 顺序。
            before=rail_scroll,
        )

        # rail_inner 是放入 Canvas Window Item 的真实表单容器。
        rail_inner = tk.Frame(rail, background="#FFFFFF")

        # rail_window 保存内部 Frame 对应的 Canvas Item id。
        rail_window = rail_scroll.create_window(0, 0, anchor="nw", window=rail_inner)

        def update_training_scrollregion(_event: tk.Event | None = None) -> None:
            # ------------------------------- 同步训练栏滚动范围 -------------------------------

            # 内容尺寸变化后刷新滚动范围。
            try:
                # bbox("all") 覆盖训练配置栏中的全部 Canvas Item。
                rail_scroll.configure(scrollregion=rail_scroll.bbox("all"))

                # 自定义滚动条同步当前纵向视口比例。
                training_scrollbar.set(*rail_scroll.yview())
            except tk.TclError:
                # 隐藏训练页可能在主窗口销毁时收到最后一个 Configure。
                return

        def resize_training_inner(event: tk.Event) -> None:
            # ------------------------------- 同步配置内容宽度 -------------------------------

            # 配置内容宽度跟随左栏，避免横向滚动和输入框截断。
            rail_scroll.itemconfigure(rail_window, width=max(1, event.width))

            # 宽度变化可能改变内容高度，因此重新计算滚动范围。
            update_training_scrollregion()

        def on_training_mousewheel(event: tk.Event) -> str:
            # ------------------------------- 转换滚轮位移 -------------------------------

            # Windows 鼠标滚轮每格通常是 120，换算为 Tk units。
            rail_scroll.yview_scroll(int(-1 * (event.delta / 120)), "units")

            # 阻止滚轮继续传播到中央图表。
            return "break"

        # ------------------------------- 绑定配置栏尺寸与滚轮事件 -------------------------------

        # 表单内容高度变化后更新滚动范围。
        rail_inner.bind("<Configure>", update_training_scrollregion)

        # Canvas 宽度变化后同步内部 Frame 宽度。
        rail_scroll.bind("<Configure>", resize_training_inner)

        # 指针位于 Canvas 空白区域时响应滚轮。
        rail_scroll.bind("<MouseWheel>", on_training_mousewheel)

        # 指针位于内部 Frame 空白区域时同样响应滚轮。
        rail_inner.bind("<MouseWheel>", on_training_mousewheel)

        # ------------------------------- 训练配置标题 -------------------------------

        # config_title 标识左栏职责。
        config_title = tk.Label(
            # 标题位于滚动表单首行。
            rail_inner,
            # 文本与页面导航保持一致。
            text="训练配置",
            # 背景与左栏一致。
            background="#FFFFFF",
            # 深色文字建立标题层级。
            foreground="#0F172A",
            # 字号与录制/标注页配置标题一致。
            font=("Microsoft YaHei UI", 13),
        )

        # 标题左对齐，并与首个字段保留间距。
        config_title.pack(anchor="w", pady=(0, 10))

        # ------------------------------- 训练会话目录 -------------------------------

        # 录制会话目录标签说明下方可输入多个 session 的字段。
        self._record_label(rail_inner, "录制会话目录")

        # training_session_dirs 使用系统路径分隔符保存多个目录。
        self._record_entry(rail_inner, self.training_session_dirs).pack(fill="x")

        # session_buttons 并排放置添加和清空命令。
        session_buttons = tk.Frame(rail_inner, background="#FFFFFF")

        # 命令行横向铺满左栏。
        session_buttons.pack(fill="x", pady=(12, 18))

        # add_session_button 打开目录选择器并追加一个去重后的 session。
        add_session_button = self.record_button(
            # 按钮位于命令行左侧。
            session_buttons,
            # 文本保持简短。
            "添加",
            # 回调只更新会话目录表单。
            self.add_training_session_dir,
            # 添加目录是次级命令。
            primary=False,
        )

        # 添加按钮占据一半宽度。
        add_session_button.pack(
            # side="left" 让添加按钮与清空按钮横向排列。
            side="left",
            # fill="x" 让按钮填满获得的横向空间。
            fill="x",
            # expand=True 让两个目录命令平均吸收额外宽度。
            expand=True,
            # padx 在按钮右侧保留命令间距。
            padx=(0, 8),
            # ipady 增加垂直点击面积。
            ipady=3,
        )

        # clear_sessions_button 清空当前训练数据源选择。
        clear_sessions_button = self.record_button(
            # 按钮位于命令行右侧。
            session_buttons,
            # 文本明确清空列表。
            "清空",
            # 回调清空 StringVar 并刷新时间线。
            self.clear_training_session_dirs,
            # 清空是次级命令。
            primary=False,
        )

        # 清空按钮占据另一半宽度。
        clear_sessions_button.pack(side="left", fill="x", expand=True, ipady=3)

        # ------------------------------- 模型与产物目录 -------------------------------

        # 基础模型目录标签说明本地 Qwen 权重来源。
        self._record_label(rail_inner, "基础模型目录")

        # training_model_path 输入框允许直接修改模型位置。
        self._record_entry(rail_inner, self.training_model_path).pack(fill="x")

        # 输出/恢复目录同时作为新产物目录和已有检查点恢复入口。
        self._record_label(rail_inner, "输出 / 恢复目录")

        # training_output_dir 与训练命令的 --output-dir 对应。
        self._record_entry(rail_inner, self.training_output_dir).pack(fill="x")

        # ------------------------------- 轮次与上下文参数 -------------------------------

        # small 并排放置目标轮数和最大上下文 Token。
        small = tk.Frame(rail_inner, background="#FFFFFF")

        # 两列参数横向铺满表单。
        small.pack(fill="x", pady=(4, 8))

        # 第 0 列控制目标总轮次。
        self._record_small_entry(small, "目标轮数", self.training_target_epochs, 0)

        # 第 1 列控制单样本完整上下文上限。
        self._record_small_entry(
            small, "上下文 Token", self.training_max_context_tokens, 1
        )

        # ------------------------------- Batch 与梯度累积 -------------------------------

        # batch 并排放置微批大小和梯度累积步数。
        batch = tk.Frame(rail_inner, background="#FFFFFF")

        # Batch 参数行横向铺满表单。
        batch.pack(fill="x", pady=(0, 8))

        # 第 0 列控制每个真实训练 Step 的样本数上限。
        self._record_small_entry(batch, "微批大小", self.training_micro_batch_size, 0)

        # 第 1 列控制一次参数更新前累积的 Step 数。
        self._record_small_entry(
            batch, "梯度累积", self.training_gradient_accumulation_steps, 1
        )

        # ------------------------------- 保存与重计算调度 -------------------------------

        # save_row 并排放置完整保存间隔和 Checkpoint 重算层数。
        save_row = tk.Frame(rail_inner, background="#FFFFFF")

        # 调度参数行横向铺满表单。
        save_row.pack(fill="x", pady=(0, 8))

        # 第 0 列控制完整恢复检查点的固定保存间隔。
        self._record_small_entry(
            save_row, "完整保存步数", self.training_full_save_interval_steps, 0
        )

        # 第 1 列控制一次 Checkpoint 重计算覆盖的 Decoder Layer 数。
        self._record_small_entry(
            save_row, "重算层数", self.training_checkpoint_recompute_layers, 1
        )

        # ------------------------------- LoRA 与监督策略 -------------------------------

        # LoRA 秩标签说明 Adapter 低秩维度字段。
        self._record_label(rail_inner, "LoRA 秩")

        # training_lora_rank 直接传给生产训练命令。
        self._record_entry(rail_inner, self.training_lora_rank).pack(
            fill="x", pady=(0, 8)
        )

        # 监督策略标签说明下拉框控制样本纳入口径。
        self._record_label(rail_inner, "监督策略")

        # supervision_menu 只允许生产入口支持的 keyframes/all 两种值。
        supervision_menu = RoundedDropdown(
            # 下拉框位于训练配置表单。
            rail_inner,
            # 与 training_supervision_policy StringVar 绑定。
            self.training_supervision_policy,
            # keyframes 只监督关键帧，all 使用全部有效 Turn。
            choices=("keyframes", "all"),
        )

        # 下拉框横向铺满表单。
        supervision_menu.pack(fill="x", pady=(0, 8))

        # ------------------------------- 高级内存与优化器参数 -------------------------------

        # advanced 聚合低频调整的训练参数。
        advanced = tk.Frame(rail_inner, background="#FFFFFF")

        # 高级参数组横向铺满表单。
        advanced.pack(fill="x", pady=(0, 10))

        # 组标题与普通字段标签使用同一紧凑样式。
        self._record_label(advanced, "高级显存参数")

        # 学习率标签说明 CPU AdamW 基础学习率。
        self._record_label(advanced, "学习率")

        # training_learning_rate 以字符串形式交给统一 CLI 校验。
        self._record_entry(advanced, self.training_learning_rate).pack(
            fill="x", pady=(0, 6)
        )

        # 显存常驻参数上限控制冻结主干 GPU Slot 总预算。
        self._record_label(advanced, "显存常驻参数上限（GB）")

        # 对应 --max-resident-parameter-gb。
        self._record_entry(advanced, self.training_max_resident_parameter_gb).pack(
            fill="x", pady=(0, 6)
        )

        # 锁页内存标签说明冻结参数 Pin 预算。
        self._record_label(advanced, "冻结参数锁页内存（GB）")

        # 对应 --pinned-frozen-parameter-gb。
        self._record_entry(advanced, self.training_pinned_frozen_parameter_gb).pack(
            fill="x", pady=(0, 6)
        )

        # KV 缓存块标签说明连续 Cache 的 Token 粒度。
        self._record_label(advanced, "KV 缓存块 Token 数")

        # 对应 --continuous-cache-block-size-tokens。
        self._record_entry(advanced, self.training_continuous_cache_block_size).pack(
            fill="x", pady=(0, 6)
        )

        # debug_profile_checkbox 控制是否输出阶段计时和显存采样。
        debug_profile_checkbox = tk.Checkbutton(
            # 复选框位于高级参数组。
            advanced,
            # 文本直接说明附加输出。
            text="输出调试计时",
            # 与 training_debug_profile BooleanVar 双向绑定。
            variable=self.training_debug_profile,
            # 普通背景与表单一致。
            background="#FFFFFF",
            # 激活背景不改变颜色。
            activebackground="#FFFFFF",
            # 深色文字保证可读性。
            foreground="#0F172A",
            # 勾选框内部保持白色。
            selectcolor="#FFFFFF",
            # 文本左对齐。
            anchor="w",
        )

        # 复选框横向铺满高级参数组。
        debug_profile_checkbox.pack(fill="x")

        # 计时采样步数限制详细 Profile 覆盖的起始 Step 数。
        self._record_label(advanced, "计时采样步数")

        # 空值或非法值在启动训练时由 CLI 明确报错。
        self._record_entry(advanced, self.training_profile_steps).pack(
            fill="x", pady=(0, 6)
        )

        # ------------------------------- 配置栏底部安全间距 -------------------------------

        # 最后一个高级参数滚到视口底部时仍与固定训练按钮保持清晰间距。
        rail_bottom_spacer = tk.Frame(
            # 占位 Frame 放在滚动表单末尾。
            rail_inner,
            # 背景与表单一致。
            background="#FFFFFF",
            # 14 像素高度提供视觉间距。
            height=14,
        )

        # 占位 Frame 横向铺满。
        rail_bottom_spacer.pack(fill="x")

        # ------------------------------- 固定开始训练按钮 -------------------------------

        # training_start_button 是训练配置栏唯一主命令。
        self.training_start_button = self.record_button(
            # 按钮放入不滚动的 rail_footer。
            rail_footer,
            # 文本直接表达启动行为。
            "开始训练",
            # 回调构造生产命令并创建训练子进程。
            self.start_training,
            # 使用实心主色样式。
            primary=True,
        )

        # 按钮横向铺满 footer 并增加点击高度。
        self.training_start_button.pack(fill="x", ipady=5, pady=(8, 20))

        # Canvas 内嵌窗口在 Windows Tk 下可能越过视口边缘绘制；footer 覆盖其底部并保持主操作在最上层。
        rail_footer.lift()

        # ------------------------------- 递归绑定配置栏滚轮 -------------------------------

        # 子控件创建完成后递归绑定滚轮，鼠标位于输入框/标签上也可滚动配置区。
        self.root.after(
            0, lambda: self._bind_mousewheel_tree(rail_inner, on_training_mousewheel)
        )

        # ------------------------------- 中央指标工作区 -------------------------------

        # center 纵向承载损失面板和训练时间线。
        center = tk.Frame(root, background="#F4F7FB")

        # 中央区域吸收左右固定栏之外的全部剩余空间。
        center.pack(
            # side="left" 让中央训练面板位于配置栏右侧。
            side="left",
            # fill="both" 允许中央面板填满可用宽高。
            fill="both",
            # expand=True 把配置栏之外的剩余空间全部分配给中央面板。
            expand=True,
            # padx 只在中央面板右侧保留页面边距。
            padx=(0, 22),
            # pady 与左侧训练配置栏保持相同上下边距。
            pady=(26, 24),
        )

        # ------------------------------- 损失曲线与明细面板 -------------------------------

        # loss_shell 提供圆角边框，loss_panel 承载标题、曲线和固定行表格。
        loss_shell, loss_panel = self._rounded_container(
            # 损失面板位于中央区域上方。
            center,
            # 内部使用白色图表背景。
            fill="#FFFFFF",
            # 圆角外部与页面底色一致。
            bg="#F4F7FB",
            # 14 像素圆角与主面板统一。
            radius=14,
            # 浅灰边框分隔图表。
            border="#D3DCE8",
            # 为圆角描边预留安全边距。
            pad=8,
        )

        # 损失面板占据时间线之外的全部剩余高度。
        loss_shell.pack(fill="both", expand=True, pady=(0, 18))

        # loss_title 标识曲线和明细表使用同一组指标。
        loss_title = tk.Label(
            # 标题位于损失面板顶部。
            loss_panel,
            # 文本覆盖两种可视化。
            text="损失曲线与明细",
            # 背景与面板一致。
            background="#FFFFFF",
            # 深色文字建立标题层级。
            foreground="#0F172A",
            # 字号与页面其它面板标题一致。
            font=("Microsoft YaHei UI", 13),
        )

        # 标题左对齐并保留统一面板内边距。
        loss_title.pack(anchor="w", padx=18, pady=(16, 4))

        # training_loss_canvas 绘制有界指标尾部的损失折线。
        self.training_loss_canvas = tk.Canvas(
            # Canvas 位于标题和明细表之间。
            loss_panel,
            # 背景与面板一致。
            background="#FFFFFF",
            # 关闭焦点高亮边框。
            highlightthickness=0,
            # 初始高度为 150 像素，随后吸收剩余空间。
            height=150,
        )

        # 图表吸收表格之外的剩余高度；最小窗口下仍为六行损失明细保留稳定空间。
        self.training_loss_canvas.pack(fill="both", expand=True, padx=22, pady=(0, 8))

        # 自绘标签表格使用当前页面同一配色，避免 Windows 原生 Treeview 表头破坏视觉一致性。
        self.training_loss_table = tk.Frame(loss_panel, background="#FFFFFF")

        # 明细表固定在损失面板底部并横向铺满。
        self.training_loss_table.pack(fill="x", padx=22, pady=(0, 18))

        # ------------------------------- 配置损失明细表列 -------------------------------

        # 前四列各占一份宽度，会话列占两份；窄中央栏下所有表头仍能完整显示。
        for column in range(5):
            # 第 4 列保存会话标识，需要双倍宽度。
            self.training_loss_table.grid_columnconfigure(
                column, weight=2 if column == 4 else 1, uniform="loss"
            )

        # ------------------------------- 构造损失明细表头 -------------------------------

        # heading 顺序与后续 values 五元组严格一致。
        for column, heading in enumerate(("步数", "轮次", "位置", "损失", "会话")):
            # 表头固定一行浅色背景，并与下方数据列使用同一 grid 坐标。
            heading_label = tk.Label(
                # 表头标签放入固定明细表。
                self.training_loss_table,
                # 文本来自当前列 heading。
                text=heading,
                # 浅灰底区分于数据行。
                background="#F3F6FA",
                # 弱化深灰文字保持信息层级。
                foreground="#475569",
                # 8pt 粗体适配紧凑五列表格。
                font=("Microsoft YaHei UI", 8, "bold"),
                # 表头文字左对齐。
                anchor="w",
                # 水平内边距避免文字贴边。
                padx=5,
                # 垂直内边距形成稳定行高。
                pady=3,
            )

            # 表头放在第 0 行对应列并横向拉伸。
            heading_label.grid(row=0, column=column, sticky="ew")

        # ------------------------------- 构造固定六行损失数据 -------------------------------

        # 六行 StringVar 在页面生命周期内固定复用，指标轮询只更新文本，不创建/销毁 Tcl 控件。
        loss_row_vars: list[tuple[Any, ...]] = []

        # row_index 对应一个固定可见数据行。
        for row_index in range(6):
            # 每行五个 StringVar 与五列严格一一对应。
            row_vars = tuple(tk.StringVar(value="") for _column in range(5))

            # 保存变量引用供指标刷新函数原位更新。
            loss_row_vars.append(row_vars)

            # 奇偶行使用轻微交替底色提高横向扫描能力。
            row_background = "#FFFFFF" if row_index % 2 == 0 else "#F8FAFC"

            # 为当前行的五个字段分别创建固定 Label。
            for column, value_var in enumerate(row_vars):
                # value_label 与当前 StringVar 绑定。
                value_label = tk.Label(
                    # 标签放入损失明细表。
                    self.training_loss_table,
                    # 指标刷新只修改 value_var。
                    textvariable=value_var,
                    # 使用当前行交替背景色。
                    background=row_background,
                    # 深色文字显示实际值。
                    foreground="#0F172A",
                    # 8pt 字号与表头匹配。
                    font=("Microsoft YaHei UI", 8),
                    # 数据文字左对齐。
                    anchor="w",
                    # 使用与表头相同的水平内边距。
                    padx=5,
                    # 数据行垂直内边距略小于表头。
                    pady=2,
                )

                # 数据标签放在表头下方对应行列并横向拉伸。
                value_label.grid(row=row_index + 1, column=column, sticky="ew")

        # 发布不可变变量矩阵供后续状态刷新复用。
        self.training_loss_row_vars = tuple(loss_row_vars)

        # Canvas 尺寸变化后按新像素范围重绘损失曲线。
        self.training_loss_canvas.bind("<Configure>", self.render_training_loss_canvas)

        # ------------------------------- 训练轮次与会话时间线 -------------------------------

        # timeline_shell 提供固定高度的下方时间线面板。
        timeline_shell, timeline_panel = self._rounded_container(
            # 时间线放在中央区域底部。
            center,
            # 固定高度保证不同窗口尺寸下轨道布局稳定。
            height=245,
            # 内部使用白色背景。
            fill="#FFFFFF",
            # 圆角外部与页面底色一致。
            bg="#F4F7FB",
            # 圆角与损失面板一致。
            radius=14,
            # 浅灰边框分隔时间线。
            border="#D3DCE8",
            # 预留圆角内部边距。
            pad=8,
        )

        # 时间线横向铺满中央区域。
        timeline_shell.pack(fill="x")

        # 禁止时间线内容反向改变固定高度。
        timeline_shell.pack_propagate(False)

        # timeline_title 标识下方轨道口径。
        timeline_title = tk.Label(
            # 标题位于时间线面板顶部。
            timeline_panel,
            # 文本说明同时展示轮次和会话位置。
            text="训练轮次与会话时间线",
            # 背景与面板一致。
            background="#FFFFFF",
            # 深色文字建立标题层级。
            foreground="#0F172A",
            # 13pt 字号与损失面板标题一致。
            font=("Microsoft YaHei UI", 13),
        )

        # 标题左对齐并使用统一面板内边距。
        timeline_title.pack(anchor="w", padx=18, pady=(16, 4))

        # training_timeline_canvas 绘制 Session 分段、任务区间和当前训练位置。
        self.training_timeline_canvas = tk.Canvas(
            # Canvas 位于时间线标题下方。
            timeline_panel,
            # 背景与面板一致。
            background="#FFFFFF",
            # 关闭焦点高亮边框。
            highlightthickness=0,
            # 150 像素高度容纳多条轨道和说明。
            height=150,
        )

        # 时间线横向铺满面板。
        self.training_timeline_canvas.pack(fill="x", expand=True, padx=22, pady=(0, 12))

        # Canvas 宽度变化后按新比例重绘全部轨道。
        self.training_timeline_canvas.bind(
            "<Configure>", self.render_training_timeline_canvas
        )

        # ------------------------------- 右侧状态与产物面板 -------------------------------

        # right_shell 提供固定宽度的训练状态圆角面板。
        right_shell, right = self._rounded_container(
            # 右栏与中央指标区并列放入 root。
            root,
            # 固定宽度覆盖状态文本和进程命令。
            width=430,
            # 内部使用白色背景。
            fill="#FFFFFF",
            # 圆角外部融入页面底色。
            bg="#F4F7FB",
            # 圆角与左栏和中央面板一致。
            radius=14,
            # 浅灰边框划分状态区域。
            border="#D3DCE8",
            # 为圆角描边预留内部安全边距。
            pad=8,
        )

        # 右栏固定在页面右侧，只沿垂直方向铺满。
        right_shell.pack(side="left", fill="y", padx=(0, 22), pady=(26, 24))

        # 禁止内部文本控件反向改变固定宽度。
        right.pack_propagate(False)

        # right_inner 提供统一的状态面板内边距。
        right_inner = tk.Frame(right, background="#FFFFFF")

        # 内部容器填满圆角面板。
        right_inner.pack(fill="both", expand=True, padx=20, pady=22)

        # status_title 标识右栏职责。
        status_title = tk.Label(
            # 标题位于右栏首行。
            right_inner,
            # 文本覆盖运行状态、日志、内存和产物摘要。
            text="状态与产物",
            # 背景与面板一致。
            background="#FFFFFF",
            # 深色文字建立标题层级。
            foreground="#0F172A",
            # 13pt 字号与中央面板标题一致。
            font=("Microsoft YaHei UI", 13),
        )

        # 标题左对齐并与状态框保留间距。
        status_title.pack(anchor="w", pady=(0, 12))

        # ------------------------------- 训练状态摘要 -------------------------------

        # training_status_box 展示当前 Step、Cache、检查点和 Profile 摘要。
        self.training_status_box = tk.Text(
            # Text 位于右栏标题下方。
            right_inner,
            # 10 行高度容纳稳定状态字段。
            height=10,
            # 极浅灰底区分只读日志区域。
            background="#F8FAFC",
            # 深色文字保证可读性。
            foreground="#0F172A",
            # flat 样式关闭系统立体边框。
            relief="flat",
            # 等宽字体便于字段纵向扫描。
            font=("Consolas", 9),
        )

        # 状态框横向铺满右栏。
        self.training_status_box.pack(fill="x", pady=(0, 14))

        # 数据载入前写入完整稳定字段，后续刷新只替换文本。
        self.training_status_box.insert(
            # "1.0" 表示 Text 第一行第 0 列。
            "1.0",
            # 初始值使用短横线表示尚无指标。
            "训练参数策略：-\n训练步：-\n当前会话：-\n轮内位置：-\nKV 缓存：-\n"
            "缓存 Token：-\nKV 块：-\n最近检查点：-\n",
        )

        # 状态摘要由程序生成，禁止用户直接编辑。
        self.training_status_box.configure(state="disabled")

        # ------------------------------- 最近训练输出 -------------------------------

        # output_title 标识下面是训练子进程最近 stdout。
        output_title = tk.Label(
            # 标题位于状态摘要下方。
            right_inner,
            # 文本保持简短。
            text="最近输出",
            # 背景与右栏一致。
            background="#FFFFFF",
            # 深色粗体建立小节层级。
            foreground="#0F172A",
            # 10pt 粗体区分于日志正文。
            font=("Microsoft YaHei UI", 10, "bold"),
        )

        # 标题左对齐。
        output_title.pack(anchor="w", pady=(0, 8))

        # training_output_box 只保留合并后的最近日志行。
        self.training_output_box = tk.Text(
            # Text 位于“最近输出”标题下方。
            right_inner,
            # 六行高度提供足够诊断信息且不挤压其它状态。
            height=6,
            # 极浅灰底区分只读日志。
            background="#F8FAFC",
            # 深色文字保证可读性。
            foreground="#0F172A",
            # flat 样式关闭系统边框。
            relief="flat",
            # 8pt 等宽字体提高日志密度。
            font=("Consolas", 8),
        )

        # 日志框横向铺满右栏。
        self.training_output_box.pack(fill="x", pady=(0, 14))

        # 子进程启动前显示稳定等待文本。
        self.training_output_box.insert("1.0", "等待输出")

        # 日志只由 stdout worker 的主线程回调更新。
        self.training_output_box.configure(state="disabled")

        # ------------------------------- 显存与内存图表 -------------------------------

        # memory_title 标识下面的轻量柱状图。
        memory_title = tk.Label(
            # 标题位于日志框下方。
            right_inner,
            # 文本覆盖 CUDA 显存和后续可扩展的主机内存指标。
            text="显存 / 内存",
            # 背景与右栏一致。
            background="#FFFFFF",
            # 深色粗体建立小节层级。
            foreground="#0F172A",
            # 字体与“最近输出”标题一致。
            font=("Microsoft YaHei UI", 10, "bold"),
        )

        # 标题左对齐。
        memory_title.pack(anchor="w", pady=(2, 8))

        # training_memory_canvas 绘制最新训练进程显存峰值。
        self.training_memory_canvas = tk.Canvas(
            # Canvas 位于内存标题下方。
            right_inner,
            # 背景与右栏一致。
            background="#FFFFFF",
            # 关闭焦点高亮边框。
            highlightthickness=0,
            # 104 像素高度容纳一到数条水平柱。
            height=104,
        )

        # 内存图表横向铺满右栏。
        self.training_memory_canvas.pack(fill="x", pady=(0, 16))

        # 尺寸变化后按新宽度重绘柱长和标签。
        self.training_memory_canvas.bind(
            "<Configure>", self.render_training_memory_canvas
        )

        # ------------------------------- 训练进程控制 -------------------------------

        # control 并排放置继续训练和停止训练命令。
        control = tk.Frame(right_inner, background="#FFFFFF")

        # 命令行横向铺满右栏。
        control.pack(fill="x", pady=(0, 18))

        # resume_button 使用当前输出目录重新调用同一生产训练入口。
        resume_button = self.record_button(
            # 按钮位于命令行左侧。
            control,
            # 文本说明恢复/继续语义。
            "继续训练",
            # resume_training 复用开始训练命令并由 CLI 自动识别恢复状态。
            self.resume_training,
            # 进程控制使用次级样式。
            primary=False,
        )

        # 继续按钮占据一半宽度。
        resume_button.pack(
            # side="left" 让续训按钮与停止按钮横向排列。
            side="left",
            # fill="x" 让按钮填满获得的横向空间。
            fill="x",
            # expand=True 让两个进程命令平均吸收额外宽度。
            expand=True,
            # padx 在续训按钮右侧保留命令间距。
            padx=(0, 10),
            # ipady 增加垂直点击面积。
            ipady=4,
        )

        # stop_button 在后台终止当前训练进程树。
        stop_button = self.record_button(
            # 按钮位于命令行右侧。
            control,
            # 文本明确停止当前进程。
            "停止训练",
            # stop_training 负责去重请求并异步终止进程树。
            self.stop_training,
            # 保持次级样式。
            primary=False,
        )

        # 停止按钮占据另一半宽度。
        stop_button.pack(side="left", fill="x", expand=True, ipady=4)

        # ------------------------------- 训练进度摘要 -------------------------------

        # progress_label 显示轮次、时间线位置、Step 和 Loss。
        progress_label = tk.Label(
            # 标签位于进程命令下方。
            right_inner,
            # 文本由 training_progress_text StringVar 驱动。
            textvariable=self.training_progress_text,
            # 浅绿色底强调运行进度。
            background="#EAF8EF",
            # 深色文字保证可读性。
            foreground="#0F172A",
            # 9pt 字号容纳两行摘要。
            font=("Microsoft YaHei UI", 9),
            # 多行文本左对齐。
            anchor="w",
            # 换行后的每一行同样左对齐。
            justify="left",
            # 限制换行宽度不超过右栏内容区。
            wraplength=360,
            # 水平内边距防止文字贴边。
            padx=12,
            # 垂直内边距形成状态块。
            pady=10,
        )

        # 进度标签横向铺满右栏。
        progress_label.pack(fill="x")

        # training_state_label 显示等待、运行、保存、停止或错误状态。
        training_state_label = tk.Label(
            # 标签位于进度摘要下方。
            right_inner,
            # 文本由 training_status_text StringVar 驱动。
            textvariable=self.training_status_text,
            # 背景与右栏一致。
            background="#FFFFFF",
            # 弱化文字颜色避免与进度摘要竞争。
            foreground="#64748B",
            # 9pt 字号适合状态说明。
            font=("Microsoft YaHei UI", 9),
            # 多行文本左对齐。
            anchor="w",
            # 限制换行宽度。
            wraplength=360,
            # 换行后的每一行左对齐。
            justify="left",
        )

        # 状态标签横向铺满右栏。
        training_state_label.pack(fill="x", pady=(12, 0))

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
                background="#2176D2" if active else "#FFFFFF",
                # 鼠标按下时分别使用深主色和浅灰色。
                activebackground="#1D67B8" if active else "#F2F6FB",
                # 前景色与背景色保持可读对比。
                foreground="#FFFFFF" if active else "#0F172A",
                # activeforeground 保持交互状态下文字对比度。
                activeforeground="#FFFFFF" if active else "#0F172A",
                # 焦点边框同时承担选中态描边。
                highlightbackground="#2176D2" if active else "#CBD5E1",
                # highlightcolor 是按钮获得键盘焦点时的描边色。
                highlightcolor="#2176D2" if active else "#CBD5E1",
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
            messagebox.showerror("坐标空间保存失败", str(exc))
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
        try:
            # _training_command 只负责读取表单并返回 argv，不启动外部进程。
            argv = self._training_command()
        except Exception as exc:
            # 表单错误使用模态对话框提示，不改变现有训练进程状态。
            messagebox.showerror("训练配置错误", str(exc))
            return

        # ------------------------------- 启动训练子进程 -------------------------------

        # 子进程生命周期和 stdout 读取由统一运行器管理。
        self._run_training_subprocess(
            # argv 是唯一生产训练入口及其全部 CLI 参数。
            argv,
            # status 是 Popen 成功后展示的首条用户状态。
            "训练已启动",
        )

    def resume_training(self: GuiRecorderDesktopApp) -> None:
        """使用当前表单启动训练，由生产 CLI 自动识别可恢复检查点。"""

        # 恢复与开始使用同一生产命令；训练 CLI 根据模型目录中状态自动选择从零或 resume。
        self.start_training()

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

        # 状态文字说明未完成轮次可能不会产生 checkpoint。
        self.training_status_text.set(
            "正在停止训练进程；当前未完成轮次的训练效果可能丢失"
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
        raw = self.training_session_dirs.get().replace("\n", ";")

        # ------------------------------- 构造目录列表 -------------------------------

        # strip 后的空字段被过滤，目录顺序与用户输入保持一致。
        return [Path(item.strip()) for item in raw.split(";") if item.strip()]

    def _training_command(self: GuiRecorderDesktopApp) -> list[str]:
        """把训练页表单转换为唯一生产训练 CLI 参数。"""

        # ------------------------------- 收集训练页表单 -------------------------------

        # session_dirs 是用户当前选择的全部录制会话。
        session_dirs = self._training_session_dir_list()

        # 空数据源不允许启动训练进程。
        if not session_dirs:
            raise ValueError("至少选择一个 session 目录")

        # output_dir 和全部参数保持字符串原值，最终合法性由训练 CLI 统一校验。
        output_dir = Path(self.training_output_dir.get())

        # ------------------------------- 构造生产训练命令 -------------------------------

        # 这里只组装唯一生产入口，不暴露旧 backend/mode 分支。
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
            # max_context_tokens 限制单样本完整上下文。
            max_context_tokens=self.training_max_context_tokens.get(),
            # ------------------------------- 内存与连续缓存 -------------------------------
            # max_resident_parameter_gb 控制冻结主干 GPU 参数窗口。
            max_resident_parameter_gb=self.training_max_resident_parameter_gb.get(),
            # pinned_frozen_parameter_gb 控制冻结参数锁页预算。
            pinned_frozen_parameter_gb=self.training_pinned_frozen_parameter_gb.get(),
            # continuous_cache_block_size_tokens 固定 KV Block 粒度。
            continuous_cache_block_size_tokens=self.training_continuous_cache_block_size.get(),
            # ------------------------------- Batch 与重算 -------------------------------
            # micro_batch_size 是单次前向的真实样本行数上限。
            micro_batch_size=self.training_micro_batch_size.get(),
            # gradient_accumulation_steps 是一次参数更新累积的 batch 数。
            gradient_accumulation_steps=self.training_gradient_accumulation_steps.get(),
            # checkpoint_recompute_layers 控制反向重算跨度。
            checkpoint_recompute_layers=self.training_checkpoint_recompute_layers.get(),
            # ------------------------------- 优化与监督 -------------------------------
            # lora_rank 控制 Qwen QKV Adapter 秩。
            lora_rank=self.training_lora_rank.get(),
            # supervision_policy 选择全部样本或关键帧监督。
            supervision_policy=self.training_supervision_policy.get(),
            # full_save_interval_steps 控制完整可恢复检查点间隔。
            full_save_interval_steps=self.training_full_save_interval_steps.get(),
            # learning_rate 直接传入 CPU AdamW。
            learning_rate=self.training_learning_rate.get(),
            # ------------------------------- 调试 Profile -------------------------------
            # debug_profile 决定是否采集阶段耗时和显存指标。
            debug_profile=bool(self.training_debug_profile.get()),
            # profile_steps 限制详细采样覆盖的起始步数。
            profile_steps=self.training_profile_steps.get(),
        )

        # ------------------------------- 发布指标路径 -------------------------------

        # 训练页图表随后从同一个 metrics_path 读取增量指标。
        self.training_metrics_path.set(str(metrics_path))

        # 调用方只取得 argv，进程创建仍由 _run_training_subprocess 负责。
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

        # 上一进程的终止线程完全退出前不启动新训练，避免旧 taskkill 与新进程生命周期交叠。
        if (
            self.training_stop_thread is not None
            and self.training_stop_thread.is_alive()
        ):
            self.training_status_text.set("上一训练进程仍在完成停止，请稍后再启动")
            return

        # ------------------------------- 在主线程创建子进程 -------------------------------

        # log_path 是完整 stdout/stderr 的追加日志，不受右栏十二行展示上限影响。
        log_path = Path(self.training_output_dir.get()) / "training-subprocess.log"

        # 子进程继承当前环境，额外强制 Python 输出不缓存。
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"

        try:
            # 日志目录创建失败也属于启动失败，不能在尚未设置状态时从 Tk callback 向外泄漏异常。
            log_path.parent.mkdir(parents=True, exist_ok=True)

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
            )
        except Exception as exc:
            # Popen 失败时没有需要释放的进程句柄。
            self.training_status_text.set(f"训练进程启动失败：{exc}")
            self.status.set("训练启动失败")
            return

        # 进程句柄先发布，再启动日志消费线程；Stop 和 on_close 此时已经可以终止它。
        self.training_process = process

        # 新进程尚未产生 stdout；清空上一轮快照，reader 若立即失效，兜底轮询也不会展示旧运行日志。
        with self.training_output_lock:
            # 锁内覆盖快照，避免日志线程同时发布上一轮内容。
            self.pending_training_output_lines = ()

        # 活动训练期间禁止再次点击启动。
        self.training_start_button.configure(state="disabled")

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
            output: deque[str] = deque(maxlen=12)

            # ------------------------------- 转存合并后的 Stdout/Stderr -------------------------------

            try:
                # 行缓冲兼顾实时可见性和吞吐，不为每一条训练进度额外执行一次 flush 系统调用。
                with log_path.open(
                    "a", encoding="utf-8", errors="replace", buffering=1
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

                            # 右栏快照移除换行并保持最近十二行。
                            output.append(line.rstrip())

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
                lambda code=return_code, lines=tuple(output), child=process: (
                    self._training_subprocess_finished(
                        code,
                        lines,
                        process=child,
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
            )
            return

        # ------------------------------- 处理已退出训练进程 -------------------------------

        # poll() 已确认进程退出，才释放唯一运行句柄并恢复启动按钮。
        self.training_process = None

        # 允许用户修正配置后重新启动。
        self.training_start_button.configure(state="normal")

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
        if not self._closing and self.current_page == "training":
            # 损失折线同时刷新固定损失表。
            self.render_training_loss_canvas()

            # 时间轴展示样本位置和任务分段。
            self.render_training_timeline_canvas()

            # 内存条形图读取最新一条指标。
            self.render_training_memory_canvas()

        # ------------------------------- 安排下一轮轮询 -------------------------------

        # 只要训练进程仍存在就继续轻量轮询；切回训练页后下一轮会立即恢复可视化更新。
        if self.training_process is not None:
            # 稳态使用 1s 周期，控制 JSONL stat 和 Canvas 重绘成本。
            self.training_metrics_poll_after_id = self.root.after(
                1000, self._poll_training_metrics
            )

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
            # 临时解除只读状态。
            output_box.configure(state="normal")

            # 原子替换旧日志快照。
            output_box.delete("1.0", "end")
            output_box.insert("1.0", "\n".join(lines) if lines else "等待输出")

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
    ) -> None:
        """释放已退出训练进程，并根据返回码更新最终状态。"""

        # ------------------------------- 丢弃旧进程回调 -------------------------------

        # 旧 worker 回调不能恢复按钮或覆盖未来可能已经启动的新训练进程状态。
        if process is not None and self.training_process is not process:
            return

        # ------------------------------- 释放进程和 Reader 引用 -------------------------------

        # 当前进程已经退出，释放句柄和已完成 reader 线程引用。
        self.training_process = None
        self.training_worker_thread = None

        # ------------------------------- 恢复训练控件 -------------------------------

        # 允许用户启动下一轮训练。
        self.training_start_button.configure(state="normal")

        # 进程已退出，不再保留轮询回调。
        self._stop_training_metrics_poll()

        # 最后一批日志仍需写入右栏并解析检查点标签。
        self._update_training_status_output(lines)

        # ------------------------------- 显示最终退出状态 -------------------------------

        if return_code == 0:
            # 返回码 0 表示训练入口正常完成。
            self.training_status_text.set("训练命令完成")
            self.status.set("训练命令已完成")
        elif self.training_stop_requested:
            # 用户主动停止不按训练故障展示。
            self.training_status_text.set("训练已停止；当前未完成 epoch 效果允许丢失")
            self.status.set("训练已停止")
        else:
            # 非零且非主动停止属于训练异常退出。
            self.training_status_text.set(f"训练命令退出，返回码：{return_code}")
            self.status.set(f"训练异常退出：{return_code}")

    def render_training_loss_canvas(
        self: GuiRecorderDesktopApp,
        _event: tk.Event | None = None,
    ) -> None:
        """绘制最近损失折线，并同步固定容量损失表。"""

        # ------------------------------- 校验并清理画布 -------------------------------

        # 训练页尚未构造完成时 Configure 回调可能提前到达，安全跳过。
        canvas = getattr(self, "training_loss_canvas", None)

        # 缺少 Canvas 表示页面仍在构造或已经销毁。
        if canvas is None:
            return

        # 使用 Canvas 实际尺寸；强制虚构最小宽高会把坐标画到控件可视区域之外。
        width = int(canvas.winfo_width())

        # height 决定网格和折线可用纵向范围。
        height = int(canvas.winfo_height())

        # 每次重绘先清除上一轮全部图元。
        canvas.delete("all")

        # ------------------------------- 读取指标并更新表格 -------------------------------

        # 指标表与图表共享同一批解析结果，先更新固定表格；控件尚未完成布局时只跳过折线绘制。
        losses = self._read_training_losses()

        # 明细表只展示最新六条有效损失记录。
        self._update_training_loss_table(losses[-6:])

        # Canvas 尚未达到可读尺寸时等待下一次 Configure。
        if width < 120 or height < 80:
            return

        # ------------------------------- 绘制坐标网格 -------------------------------

        # 窄画布收紧左边距，仍为坐标说明保留稳定可读空间。
        left = 42 if width >= 240 else 30

        # top/right/bottom 定义折线和网格的实际绘制矩形。
        top, right, bottom = 14, width - 10, height - 24

        # 五条水平线把损失值范围等分为四段。
        for index in range(5):
            # y 是当前水平网格线的 Canvas 坐标。
            y = top + index * (bottom - top) / 4

            # 水平网格使用较深浅灰色便于读取变化。
        canvas.create_line(
            # x1=left 是损失图横轴左端。
            left,
            # y1=y 是当前水平网格线纵坐标。
            y,
            # x2=right 是损失图横轴右端。
            right,
            # y2=y 保持网格线水平。
            y,
            # fill 是弱化的图表网格线颜色。
            fill="#D9E2EF",
        )

        # 七条垂直线把最近损失窗口等分为六段。
        for index in range(7):
            # x 是当前垂直网格线的 Canvas 坐标。
            x = left + index * (right - left) / 6

            # 垂直网格使用更浅颜色避免压过折线。
            canvas.create_line(
                # x1=x 是当前垂直网格线横坐标。
                x,
                # y1=top 是损失图绘图区顶边。
                top,
                # x2=x 保持网格线垂直。
                x,
                # y2=bottom 是损失图绘图区底边。
                bottom,
                # fill 是更弱的垂直网格线颜色。
                fill="#EDF2F8",
            )

        # ------------------------------- 处理空指标状态 -------------------------------

        # 没有损失记录时在图表中央展示明确空状态。
        if not losses:
            # 空状态文字使用弱化颜色。
            canvas.create_text(
                # x 位于损失图绘图区水平中心。
                (left + right) / 2,
                # y 位于损失图绘图区垂直中心。
                (top + bottom) / 2,
                # text 表明尚未收到可绘制的损失指标。
                text="等待损失指标",
                # fill 使用次级提示文字色。
                fill="#64748B",
                # font 指定空状态文字字体和字号。
                font=("Microsoft YaHei UI", 10),
            )
            return

        # ------------------------------- 归一化损失坐标 -------------------------------

        # 曲线最多展示最近 40 个有效 Loss，避免长训练把采样点压在一起。
        values = [loss for _step, loss, _metrics in losses[-40:]]

        # min_loss 是当前可见窗口纵轴下界。
        min_loss = min(values)

        # max_loss 是当前可见窗口纵轴上界。
        max_loss = max(values)

        # 全部值相同时扩展纵轴，避免分母为 0 并保持可见水平线。
        if min_loss == max_loss:
            # 下界向下扩展 0.5。
            min_loss -= 0.5

            # 上界向上扩展 0.5。
            max_loss += 0.5

        # points 保存按时间顺序映射后的折线坐标。
        points: list[tuple[float, float]] = []

        # 逐个 Loss 映射到图表矩形。
        for index, value in enumerate(values):
            # x 按可见记录顺序均匀分布。
            x = left + (right - left) * index / max(1, len(values) - 1)

            # y 按当前窗口损失范围线性归一化，并翻转 Canvas 纵轴。
            y = bottom - (value - min_loss) * (bottom - top) / (max_loss - min_loss)

            # 保存当前采样点供折线和圆点共同使用。
            points.append((x, y))

        # ------------------------------- 绘制折线与采样点 -------------------------------

        # 相邻采样点连接成连续损失折线。
        for a, b in zip(points, points[1:], strict=False):
            # 蓝色粗线突出主要训练趋势。
            canvas.create_line(
                # x1 是前一个损失采样点横坐标。
                a[0],
                # y1 是前一个损失采样点纵坐标。
                a[1],
                # x2 是后一个损失采样点横坐标。
                b[0],
                # y2 是后一个损失采样点纵坐标。
                b[1],
                # fill 是损失曲线品牌蓝。
                fill="#2378D4",
                # width=3 突出主要训练趋势。
                width=3,
            )

        # 最多抽取约六个可见圆点，避免密集数据产生视觉噪声。
        for point in points[:: max(1, len(points) // 6)]:
            # 白底蓝边圆点标示代表性采样位置。
            canvas.create_oval(
                # x1 位于当前损失点中心左侧 3 像素。
                point[0] - 3,
                # y1 位于当前损失点中心上方 3 像素。
                point[1] - 3,
                # x2 位于当前损失点中心右侧 3 像素。
                point[0] + 3,
                # y2 位于当前损失点中心下方 3 像素。
                point[1] + 3,
                # fill 使用白色突出折线节点中心。
                fill="#FFFFFF",
                # outline 使用损失曲线品牌蓝。
                outline="#2378D4",
                # width=2 是节点描边宽度。
                width=2,
            )

        # ------------------------------- 绘制步数标签 -------------------------------

        # 左下角标签显示当前曲线窗口的起始 Step。
        canvas.create_text(
            # x=left 对齐损失图绘图区左边缘。
            left,
            # y 位于绘图区底边下方 15 像素。
            bottom + 15,
            # text 显示当前可见损失序列的起始 Step。
            text=f"步数 {losses[-len(values)][0]}",
            # fill 使用坐标轴次级文字色。
            fill="#64748B",
            # anchor="w" 让文字从左边缘向右展开。
            anchor="w",
            # font 使用紧凑坐标轴字号。
            font=("Microsoft YaHei UI", 8),
        )

        # 右下角标签显示最新有效 Loss 所属 Step。
        canvas.create_text(
            # x=right 对齐损失图绘图区右边缘。
            right,
            # y 位于绘图区底边下方 15 像素。
            bottom + 15,
            # text 显示最新一条损失对应的 Step。
            text=f"最新 {losses[-1][0]}",
            # fill 使用坐标轴次级文字色。
            fill="#64748B",
            # anchor="e" 让文字从右边缘向左展开。
            anchor="e",
            # font 使用紧凑坐标轴字号。
            font=("Microsoft YaHei UI", 8),
        )

    def render_training_timeline_canvas(
        self: GuiRecorderDesktopApp,
        _event: tk.Event | None = None,
    ) -> None:
        """绘制会话时间分段、当前训练位置和进度摘要。"""

        # ------------------------------- 校验时间轴画布 -------------------------------

        # 时间轴同时展示 session 分段和最新训练位置，数据来自有界缓存。
        canvas = getattr(self, "training_timeline_canvas", None)

        # 缺少 Canvas 表示页面尚未构造或已经销毁。
        if canvas is None:
            return

        # ------------------------------- 刷新训练状态摘要 -------------------------------

        # 状态文字不依赖 Canvas 尺寸，先同步最新训练状态。
        latest = self._latest_training_metric()

        # 右侧状态框与时间线共享同一条最新指标。
        self._update_training_status_box(latest)

        # Tk 在首次布局前可能返回 1px；等待 Configure 事件后再按真实宽度绘制。
        width = int(canvas.winfo_width())

        # 每轮重绘先清除旧会话轨道和进度手柄。
        canvas.delete("all")

        # 宽度不足时暂不绘制，避免坐标倒置。
        if width < 120:
            return

        # ------------------------------- 准备会话时间轴数据 -------------------------------

        # left/right 为轨道两端保留对称水平边距。
        left, right = 24, width - 24

        # y 是会话轨道的垂直中心。
        y = 40

        # session_dirs 是当前表单解析出的有序会话目录。
        session_dirs = self._training_session_dir_list()

        # colors 按会话顺序循环使用，支持任意目录数量。
        colors = ["#2378D4", "#2F9461", "#8055B2", "#D57A2A", "#0B8A8F"]

        # summary 提供真实 Session 起止时间和总时长。
        summary = self._training_sequence_summary()

        # boundaries 是拼接序列中每个 Session 的时间边界。
        boundaries = tuple(getattr(summary, "session_boundaries", ()) or ())

        # total_duration_ms 是所有 Session 拼接后的完整时长。
        total_duration_ms = int(getattr(summary, "total_duration_ms", 0) or 0)

        # ------------------------------- 绘制真实时长分段 -------------------------------

        # 摘要可用时按真实时长比例绘制每个会话。
        if boundaries and total_duration_ms > 0:
            # index 同时用于标签编号和颜色轮换。
            for index, boundary in enumerate(boundaries):
                # start_frac 把当前会话起点归一化到 [0, 1]。
                start_frac = max(
                    0.0, min(1.0, int(boundary.start_ms) / total_duration_ms)
                )

                # end_frac 保证不早于起点且不超过时间轴末端。
                end_frac = max(
                    start_frac, min(1.0, int(boundary.end_ms) / total_duration_ms)
                )

                # x 是当前会话在 Canvas 上的起点。
                x = left + (right - left) * start_frac

                # next_x 是当前会话在 Canvas 上的终点。
                next_x = left + (right - left) * end_frac

                # 零时长会话至少绘制一个像素，避免完全不可见。
                if next_x <= x:
                    next_x = min(right, x + 1)

                # 当前会话颜色按固定调色板循环。
                color = colors[index % len(colors)]

                # 粗圆头线段表示当前会话在总训练序列中的时长。
                canvas.create_line(
                    # x1=x 是当前会话区段左端。
                    x,
                    # y1=y 是会话时间轴中心纵坐标。
                    y,
                    # x2=next_x 是当前会话区段右端。
                    next_x,
                    # y2=y 保持区段水平。
                    y,
                    # fill 使用当前会话对应的调色板颜色。
                    fill=color,
                    # width=10 是会话时间轴主体粗细。
                    width=10,
                    # capstyle="round" 让区段端点圆润。
                    capstyle="round",
                )

                # 从第二个会话开始绘制明确的边界刻度。
                if index > 0:
                    canvas.create_line(
                        # x1=x 固定会话边界横坐标。
                        x,
                        # y1 位于时间轴中心上方 20 像素。
                        y - 20,
                        # x2=x 保持边界刻度垂直。
                        x,
                        # y2 位于时间轴中心下方 28 像素。
                        y + 28,
                        # fill 是会话分界的深色提示色。
                        fill="#111827",
                        # width=2 保证刻度清晰。
                        width=2,
                    )

                # label 使用从 1 开始的人工可读会话编号。
                label = f"会话 {index + 1}"

                # 会话标签放在对应线段起点下方。
                canvas.create_text(
                    # x 位于当前会话区段左端内侧 6 像素。
                    x + 6,
                    # y 位于时间轴下方 25 像素。
                    y + 25,
                    # text 是从 1 开始的会话编号。
                    text=label,
                    # fill 使用次级说明文字色。
                    fill="#64748B",
                    # anchor="w" 让标签从区段左侧向右展开。
                    anchor="w",
                    # font 使用紧凑时间轴标签字号。
                    font=("Microsoft YaHei UI", 8),
                )
        else:
            # ------------------------------- 绘制目录数量降级分段 -------------------------------

            # 摘要尚未完成时按目录数量等分轨道，界面不会保持空白。
            count = max(1, len(session_dirs))

            # x 从轨道左端开始逐段推进。
            x = left

            # 目录数量决定降级轨道段数。
            for index in range(count):
                # next_x 是当前等分段的右端点。
                next_x = left + (right - left) * (index + 1) / count

                # 降级模式仍使用相同会话调色板。
                color = colors[index % len(colors)]

                # 绘制当前等宽会话段。
                canvas.create_line(
                    # x1=x 是当前降级区段左端。
                    x,
                    # y1=y 是会话时间轴中心纵坐标。
                    y,
                    # x2=next_x 是当前降级区段右端。
                    next_x,
                    # y2=y 保持区段水平。
                    y,
                    # fill 使用当前会话对应的调色板颜色。
                    fill=color,
                    # width=10 是会话时间轴主体粗细。
                    width=10,
                    # capstyle="round" 让区段端点圆润。
                    capstyle="round",
                )

                # 从第二段开始绘制会话分界刻度。
                if index > 0:
                    canvas.create_line(
                        # x1=x 固定降级会话边界横坐标。
                        x,
                        # y1 位于时间轴中心上方 20 像素。
                        y - 20,
                        # x2=x 保持边界刻度垂直。
                        x,
                        # y2 位于时间轴中心下方 28 像素。
                        y + 28,
                        # fill 是会话分界的深色提示色。
                        fill="#111827",
                        # width=2 保证刻度清晰。
                        width=2,
                    )

                # label 使用当前降级段编号。
                label = f"会话 {index + 1}"

                # 标签放在当前段起点下方。
                canvas.create_text(
                    # x 位于当前降级区段左端内侧 6 像素。
                    x + 6,
                    # y 位于时间轴下方 25 像素。
                    y + 25,
                    # text 是从 1 开始的会话编号。
                    text=label,
                    # fill 使用次级说明文字色。
                    fill="#64748B",
                    # anchor="w" 让标签从区段左侧向右展开。
                    anchor="w",
                    # font 使用紧凑时间轴标签字号。
                    font=("Microsoft YaHei UI", 8),
                )

                # 下一轮从本段终点继续绘制。
                x = next_x

        # ------------------------------- 绘制当前训练位置 -------------------------------

        # handle_x 把最新训练位置映射到轨道像素坐标。
        handle_x = left + (right - left) * self._training_timeline_fraction(
            latest, summary
        )

        # 白底蓝边椭圆作为当前训练位置手柄。
        canvas.create_oval(
            # x1 位于当前进度中心左侧 8 像素。
            handle_x - 8,
            # y1 位于时间轴中心上方 12 像素。
            y - 12,
            # x2 位于当前进度中心右侧 8 像素。
            handle_x + 8,
            # y2 位于时间轴中心下方 12 像素。
            y + 12,
            # fill 使用白色突出当前进度手柄。
            fill="#FFFFFF",
            # outline 使用产品主色标识当前进度。
            outline="#2378D4",
            # width=3 是手柄描边宽度。
            width=3,
        )

        # 手柄下方显示“当前”标签。
        canvas.create_text(
            # x=handle_x 与当前进度手柄水平居中。
            handle_x,
            # y 位于时间轴下方 52 像素。
            y + 52,
            # text 标明该手柄代表当前训练位置。
            text="当前",
            # fill 与手柄描边使用相同产品主色。
            fill="#2378D4",
            # font 使用紧凑进度标签字号。
            font=("Microsoft YaHei UI", 8),
        )

        # ------------------------------- 绘制人工可读进度 -------------------------------

        # progress 汇总轮次、会话时间、Step 和最新 Loss。
        progress = self._training_progress_summary(latest, summary)

        # 右侧绿色状态块与时间线使用同一摘要文本。
        self.training_progress_text.set(progress)

        # 时间线下方同时绘制进度摘要，便于只关注中央工作区。
        canvas.create_text(
            # x=left 对齐训练时间轴左边缘。
            left,
            # y 位于时间轴下方 76 像素。
            y + 76,
            # text 是当前训练进度摘要。
            text=progress,
            # fill 使用训练摘要主文字色。
            fill="#0F172A",
            # anchor="w" 让摘要从时间轴左侧向右展开。
            anchor="w",
            # font 指定训练进度摘要字体和字号。
            font=("Microsoft YaHei UI", 10),
        )

    def _training_sequence_summary(self: GuiRecorderDesktopApp):
        """返回稳定训练序列摘要；缓存失效时异步启动唯一重建任务。"""

        # ------------------------------- 解析摘要缓存键 -------------------------------

        # session_dirs 保持训练命令使用的目录顺序。
        session_dirs = self._training_session_dir_list()

        # 文件版本进入 key，外部录制进程追加 steps 后会自动触发一次新摘要。
        key = training_sequence_summary_cache_key(
            # 目录路径及其 session/steps 文件版本共同参与 key。
            session_dirs,
            # 监督策略会改变计划样本数，因此也属于缓存语义。
            supervision_policy=self.training_supervision_policy.get(),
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
                summary = inspect_session_training_sequence(immutable_session_dirs)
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

    def render_training_memory_canvas(
        self: GuiRecorderDesktopApp,
        _event: tk.Event | None = None,
    ) -> None:
        """绘制最近训练指标中的 CUDA 进程峰值条形图。"""

        # ------------------------------- 校验并清理画布 -------------------------------

        # 内存视图只使用最近一条训练 metric，不扫描完整历史。
        canvas = getattr(self, "training_memory_canvas", None)

        # 页面尚未构造或已销毁时不绘制。
        if canvas is None:
            return

        # 使用真实可见宽度，避免窄窗口中条形图延伸到 Canvas 裁剪区之外。
        width = int(canvas.winfo_width())

        # height 限制最多五行内存条形图的可用高度。
        height = int(canvas.winfo_height())

        # 每次重绘删除上一轮图元。
        canvas.delete("all")

        # 控件仍处在初始 1x1 布局阶段时等待下一次 Configure。
        if width < 80 or height < 40:
            return

        # ------------------------------- 读取内存指标行 -------------------------------

        rows = self._training_memory_rows()

        # ------------------------------- 处理空指标状态 -------------------------------

        if not rows:
            canvas.create_text(
                # 空状态水平居中。
                width / 2,
                # 高画布时仍把提示放在视线靠上的区域。
                min(height / 2, 58),
                # 等待首条 JSONL 指标。
                text="等待训练指标",
                # 使用次要文本色。
                fill="#64748B",
                # 9pt 字号适合紧凑状态栏。
                font=("Microsoft YaHei UI", 9),
            )
            return

        # ------------------------------- 绘制归一化条形图 -------------------------------

        # 最大值作为所有条形的共同宽度分母。
        max_value = max(1.0, max(value for _label, value, _color in rows))

        # y 是当前指标行顶边。
        y = 10

        # 界面最多展示五类内存指标。
        for label, value, color in rows[:5]:
            # frac 裁剪到 [0, 1]。
            frac = min(1.0, value / max_value)

            # 先绘制名称和 GiB 数值。
            canvas.create_text(
                # 标签左边界。
                4,
                # 当前指标行基线。
                y,
                # 数值统一显示为 GiB。
                text=f"{label}: {value:.2f} GiB",
                # 次要文字色。
                fill="#64748B",
                # 从左边界向右排版。
                anchor="w",
                # 紧凑字号。
                font=("Microsoft YaHei UI", 8),
            )

            # 灰色矩形是完整比例背景。
            canvas.create_rectangle(
                # x1=4 是背景条左边缘。
                4,
                # y1 位于当前指标行顶部下方 14 像素。
                y + 14,
                # x2=width-4 是背景条右边缘。
                width - 4,
                # y2 位于当前指标行顶部下方 23 像素。
                y + 23,
                # fill 是未完成比例的中性底色。
                fill="#EDF2F7",
                # outline 与背景填充一致，避免额外边框。
                outline="#EDF2F7",
            )

            # 彩色矩形表示当前值相对最大值比例。
            canvas.create_rectangle(
                # x1=4 与背景条左边缘一致。
                4,
                # y1 与背景条上边缘一致。
                y + 14,
                # x2 按当前指标归一化比例计算。
                4 + (width - 8) * frac,
                # y2 与背景条下边缘一致。
                y + 23,
                # fill 使用当前指标类别颜色。
                fill=color,
                # outline 与指标填充一致，避免额外边框。
                outline=color,
            )

            # 推进到下一指标行。
            y += 23

    def _training_memory_rows(
        self: GuiRecorderDesktopApp,
    ) -> list[tuple[str, float, str]]:
        """把最新训练指标转换为内存图可直接绘制的行。"""

        # ------------------------------- 读取最近指标 -------------------------------

        # 最近 metric 的 metrics 字段被规范为“标签、GiB、颜色”三元组供 Canvas 直接绘制。
        latest = self._latest_training_metric()

        # 没有指标时向纯函数传入空对象。
        metrics = latest[2] if latest is not None else {}

        # ------------------------------- 规范内存指标 -------------------------------

        # helper 统一处理字节到 GiB 的转换和颜色映射。
        return training_memory_rows_from_metrics(metrics)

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
                "训练步：-",
                "当前会话：-",
                "轮内位置：-",
                "KV 缓存：-",
                "缓存 Token：-",
                "KV 块：-",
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
            step, _loss, metrics = latest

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

            # continuous_cache_enabled 表示本步是否使用生产连续缓存路径。
            cache_enabled = metrics.get("continuous_cache_enabled", "-")

            # prefix_replayed 区分完整 Replay 和可复用 Delta。
            cache_replayed = metrics.get("continuous_cache_prefix_replayed", "-")

            # base 是进入当前 Suffix 前已提交的 Token 数。
            cache_base = metrics.get("cache_base_seq_len", "-")

            # suffix 是本步实际送入主干训练的 Token 数。
            cache_suffix = metrics.get("cache_train_suffix_tokens", "-")

            # full_seq 优先使用非 Padding Token，兼容旧指标时回退张量宽度。
            full_seq = metrics.get(
                "full_batch_nonpad_tokens", metrics.get("full_batch_seq_len", "-")
            )

            # cache_blocks 是当前 Working Suffix 占用的 KV Block 数。
            cache_blocks = metrics.get("cache_working_kv_blocks", "-")

            # cache_block_tokens 是运行期固定 Block 粒度。
            cache_block_tokens = metrics.get("continuous_cache_block_size_tokens", "-")

            # batch_size 是当前真实 Micro Batch 行数。
            batch_size = metrics.get("batch_size", "-")

            # ------------------------------- 组合状态文本行 -------------------------------

            lines = [
                f"训练参数策略：{metrics.get('trainable_parameter_policy', 'lora_qkv_plus_resident_non_backbone')}",
                f"训练步：{metrics.get('cpu_optimizer_step', step)}",
                f"批大小：{batch_size}",
                f"当前会话：{metrics.get('session_id', '-')}",
                f"轮内位置：{epoch_position} / {epoch_steps}",
                *training_step_time_lines_from_metrics(
                    metrics, profile_sample_available=profile_sample_available
                ),
                *training_profile_summary_lines_from_records(metric_payloads),
                f"KV 缓存：启用={cache_enabled} 重放={cache_replayed}",
                f"缓存 Token：基础={cache_base} 后缀={cache_suffix} 完整={full_seq}",
                f"KV 块：工作块={cache_blocks} 每块 Token={cache_block_tokens}",
                f"最近检查点：{checkpoint}",
                f"最近完整保存：{getattr(self, 'training_latest_full_save_text', '-')}",
                training_profile_config_line(
                    debug_profile=bool(self.training_debug_profile.get()),
                    profile_steps=self.training_profile_steps.get(),
                ),
            ]

        # ------------------------------- 原子替换只读文本 -------------------------------

        # 临时解除只读状态。
        box.configure(state="normal")

        # 删除上一轮完整状态。
        box.delete("1.0", "end")

        # 一次插入本轮全部行，避免逐行重绘。
        box.insert("1.0", "\n".join(lines))

        # 恢复只读。
        box.configure(state="disabled")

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
        """从有界指标尾部提取合法的 step、loss 和 metrics 三元组。"""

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
            planned_turns = self._training_planned_steps_per_epoch(summary)

            # 每轮步数乘目标轮数得到总计划。
            if planned_turns:
                return f"计划轮数：{target_epochs}   总步数：{planned_turns * target_epochs}"

            return "尚未开始"

        # ------------------------------- 解析已运行进度 -------------------------------

        # 解包最近训练位置、损失及扩展字段。
        step, loss, metrics = latest

        # target_steps 缺失时至少使用当前 step 作为分母。
        target_steps = int(metrics.get("target_steps") or max(1, step))

        # epoch_steps 优先使用生产指标，其次使用数据摘要。
        epoch_steps = int(
            metrics.get("epoch_steps")
            or max(1, self._training_planned_steps_per_epoch(summary) or 1)
        )

        # completed_epochs 是按全局 step 粗略换算的已完成轮数。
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

        # ------------------------------- 返回双行摘要 -------------------------------

        return (
            f"轮次：{completed_epochs} / {target_epochs}   当前：{position_text}\n"
            f"步数：{step} / {target_steps}   损失：{loss_text}"
        )

    def _training_planned_steps_per_epoch(self: GuiRecorderDesktopApp, summary) -> int:
        """从训练数据摘要推导当前监督策略下的每轮计划步数。"""

        # ------------------------------- 处理摘要未就绪 -------------------------------

        # 摘要载入前返回 0；关键帧策略优先使用实际可监督关键 transition 数。
        if summary is None:
            return 0

        # ------------------------------- 应用监督策略 -------------------------------

        if self.training_supervision_policy.get() == "keyframes":
            # 关键帧策略只统计被纳入监督的关键 transition。
            keyframes = int(getattr(summary, "keyframe_included_turn_count", 0) or 0)

            # 有可监督关键帧时直接作为每轮计划步数。
            if keyframes:
                return keyframes

        # all 策略或没有关键帧时使用全部 turn。
        return int(getattr(summary, "turn_count", 0) or 0)

    def _training_target_epochs_int(self: GuiRecorderDesktopApp) -> int:
        """返回用于预览的正目标轮数，不替代启动时的严格校验。"""

        # ------------------------------- 解析输入框 -------------------------------

        # 输入框编辑中的非法中间态暂时回退 1，启动时仍由训练 CLI 严格拒绝。
        try:
            # 预览至少按一轮计算。
            return max(1, int(self.training_target_epochs.get()))
        except Exception:
            # 用户正在输入空值或非法字符时保持图表可绘制。
            return 1

    def _update_training_loss_table(
        self: GuiRecorderDesktopApp,
        rows: Sequence[tuple[int, float, dict[str, Any]]],
    ) -> None:
        """把最近六条合法损失写入固定容量表格。"""

        # ------------------------------- 校验表格控件 -------------------------------

        # 表格控件尚未构造时不处理异步指标刷新。
        row_vars = getattr(self, "training_loss_row_vars", None)
        if row_vars is None:
            return

        # ------------------------------- 选择可见记录 -------------------------------

        # 固定容量表只展示最后六条指标；更早记录仍保存在 metrics JSONL 中。
        visible_rows = tuple(rows)[-len(row_vars) :]

        # ------------------------------- 更新固定行变量 -------------------------------

        for row_index, variables in enumerate(row_vars):
            # ------------------------------- 清空无数据行 -------------------------------

            if row_index >= len(visible_rows):
                # 本轮没有对应数据时清空旧文本，不能把上一次训练结果误留在空行中。
                for value_var in variables:
                    # 每列 StringVar 都恢复为空。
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

            # ------------------------------- 写入当前表格行 -------------------------------

            # values 与五个固定列严格对齐，长 session 文本只在自身列内视觉裁切。
            values = (str(step), str(epoch), str(position), f"{loss:.4f}", str(session))

            # strict=True 保证列定义和字段数量一旦错位立即暴露。
            for value_var, value in zip(variables, values, strict=True):
                # StringVar 更新会直接刷新对应固定单元格。
                value_var.set(value)
