"""录制页构建、子进程控制和桌面区域预览。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import TYPE_CHECKING, Any, Mapping

from PIL import Image, ImageDraw, ImageEnhance, ImageGrab, ImageTk

from guipilot.capture import (
    load_recording_session,
)
from guipilot.config_defaults import resolve_gui_path
from guipilot.window_policy import DEFAULT_PREDICTION_WINDOW_MS, PREDICTION_WINDOWS_MS

if TYPE_CHECKING:
    from .desktop_controller import GuiRecorderDesktopApp

from .constants import (
    DESKTOP_COMPOSITION_SETTLE_DELAY_MS,
    RECORDER_WHEEL_COMMANDS,
    RECORD_VIEWPORT_RESIZE_DEBOUNCE_MS,
)
from .desktop_geometry import (
    clamp_desktop_rectangle,
    desktop_monitor_rectangles,
    flush_windows_desktop_composition,
    virtual_screen_bounds,
    visible_window_snap_rectangles,
)
from .capture_access import check_capture_access
from .desktop_selector import DesktopRegionSelector
from .desktop_widgets import AutoHideScrollbar, RoundedDropdown, prompt_template_dropdown
from .aurora import set_panel_heading
from .theme import ACCENT, BORDER, CANVAS, FIELD_EDGE, FONT, INK, MUTED, SUBTLE, SURFACE, TEXT, TINT, glyph
from .live_annotation import LiveRecordingOverlay
from .prompt_templates import (COMMON_OPERATIONS, RECORDING_PROMPT_TEMPLATES,
                               recording_system_prompt, split_recording_prompt)
from .recording_quality import read_saved_run
from .recording_quality_ui import RecordingQualityPanel
from .processes import terminate_process_tree, write_recorder_control_command
from .recording_config import (
    DEFAULT_CAPTURE_MAX_BUFFER_MIB,
    DEFAULT_CONTINUOUS_CAPTURE_FPS,
    DEFAULT_MOUSE_MOVE_INTERVAL_MS,
    RECORDER_OUTPUT_MODE_CONTINUE,
    RECORDER_OUTPUT_MODE_OVERWRITE,
    build_launch_config_from_values,
    build_record_session_argv,
    normalize_recorder_output_mode,
    saved_capture_options,
)


def recording_output_contains_session_artifacts(output_dir: Path) -> bool:
    """判断目标目录是否包含会被覆盖模式删除的录制产物。"""

    # ------------------------------- 检查提交日志 -------------------------------

    # session.json 或 steps.jsonl 任一存在，都表示目录已经承载过录制事务。
    if (
        (output_dir / "session.json").is_file()
        or (output_dir / "steps.jsonl").is_file()
        or (output_dir / "events.jsonl").is_file()
        or next((output_dir / "predictions").glob("event_*.png"), None) is not None
    ):
        return True

    # ------------------------------- 检查帧目录 -------------------------------

    # 崩溃可能留下没有主元数据的帧；覆盖确认同样必须覆盖这种破坏性清理。
    return next((output_dir / "frames").glob("frame_*.png"), None) is not None


def _recording_stop_status(output: str, directory: Path, generation: str | None) -> tuple[bool, bool]:
    """Only accept a terminal receipt from the child that owns this page."""
    if output and generation:
        try:
            result = json.loads(output[output.rfind("\n{") + 1:].lstrip())
            if (isinstance(result, dict) and result.get("ok") is True
                    and result.get("control_generation") == generation
                    and Path(result["output_dir"]).resolve() == directory.resolve()):
                metrics = result.get("recording_metrics", {})
                return result.get("recording_not_started") is True, metrics.get("target_closed") is True
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            pass
    return False, False


def _record_stage(width: int, height: int, monitors, selection, *, empty: bool) -> Image.Image:
    """Drafting surface only. Captured pixels are drawn separately over it."""
    shade = Image.radial_gradient("L").resize((width, height), Image.Resampling.BILINEAR)
    image = Image.new("RGB", (width, height), "#263159")
    image.paste("#10182F", (0, 0, width, height), shade)
    pen = ImageDraw.Draw(image, "RGBA")
    cx, cy = width // 2, height // 2
    pitch = max(18, min(32, width // 32))
    for x in range(cx % pitch, width, pitch):
        pen.line((x, 0, x, height), fill=(144, 176, 228, 17))
    for y in range(cy % pitch, height, pitch):
        pen.line((0, y, width, y), fill=(144, 176, 228, 17))
    step = pitch * 4
    for x in range(cx % step, width, step):
        for y in range(cy % step, height, step):
            pen.line((x-3, y, x+3, y), fill=(153, 190, 236, 60))
            pen.line((x, y-3, x, y+3), fill=(153, 190, 236, 60))
    for bounds in monitors:
        pen.rectangle(bounds, fill=(73, 97, 168, 23), outline=(166, 190, 245, 120))
    if selection is not None:
        pen.rectangle(selection, fill=(80, 108, 203, 31), outline=(139, 176, 255, 184))
    if empty and height >= 224 and width >= 270:
        # Supersampled viewfinder and pointer mark, not a simulated screenshot.
        size = 72
        symbol = Image.new("RGBA", (size * 3, size * 3))
        draw = ImageDraw.Draw(symbol)
        draw.rounded_rectangle((9, 11, 191, 165), radius=34, fill="#344679", outline="#85B5FF", width=5)
        draw.rounded_rectangle((26, 29, 174, 146), radius=22, fill="#465B99")
        for x, dx in ((49, 1), (151, -1)):
            for y, dy in ((51, 1), (124, -1)):
                draw.line((x+dx*24, y, x, y, x, y+dy*19), fill="#A1FFF0", width=7)
        draw.polygon([(105, 76), (202, 136), (164, 145), (189, 185),
                      (163, 201), (139, 160), (114, 190)],
                     fill="#F7FAFF", outline="#19274F", width=6)
        symbol = symbol.resize((size, size), Image.Resampling.LANCZOS)
        image.paste(symbol, (cx-size//2, cy-79), symbol)
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, width-1, height-1), radius=12, fill=255)
    image.putalpha(mask)
    return image


class RecordingPageMixin:
    # ------------------------------- 宿主应用提供的桌面选区状态 -------------------------------

    # desktop_viewport_rect 保存当前已提交的截图边界 (left, top, right, bottom)。
    # 坐标属于 Windows 虚拟桌面物理像素空间并采用左闭右开区间，不是预览 Canvas 的局部坐标。
    # None 表示尚未根据 Canvas 生成默认区域，也没有确认过桌面选区。
    desktop_viewport_rect: tuple[int, int, int, int] | None

    # desktop_monitor_rectangles 保存当前显示器在虚拟桌面坐标系中的物理像素边界。
    desktop_monitor_rectangles: tuple[tuple[int, int, int, int], ...]

    # desktop_selector 是当前透明桌面取框控制器；None 表示取框层未打开。
    desktop_selector: DesktopRegionSelector | None

    # desktop_selector_owner_state 保存打开透明取框层前主窗口的 normal/zoomed 状态。
    desktop_selector_owner_state: str

    # desktop_selector_transition_after_id 保存隐藏主窗口或销毁取框层后的桌面合成等待句柄。
    desktop_selector_transition_after_id: str | None

    # record_desktop_image 保存确认取框且遮罩层销毁后抓取的虚拟桌面 RGB 快照。
    record_desktop_image: Image.Image | None

    # record_desktop_snapshot_bounds 保存快照对应的虚拟桌面物理像素边界。
    record_desktop_snapshot_bounds: tuple[int, int, int, int] | None

    # record_desktop_photo 保存当前 Canvas 使用的 Tk 图片强引用。
    record_desktop_photo: ImageTk.PhotoImage | None

    # ------------------------------- 宿主应用提供的录制进程状态 -------------------------------

    # recording_process 是当前唯一录制子进程；None 表示没有活动录制。
    recording_process: subprocess.Popen | None

    # recording_worker_thread 等待录制子进程退出，再把结果投递回 Tk 主线程。
    recording_worker_thread: threading.Thread | None

    # recording_process_poll_after_id 只在 waiter 失效时保存 Tk 兜底轮询句柄。
    recording_process_poll_after_id: str | None

    # active_recording_output_dir 冻结当前子进程的输出目录，不受录制启动后表单修改影响。
    active_recording_output_dir: Path | None

    # active_control_file 是当前录制子进程读取 pause/resume/finish 命令的控制文件。
    active_control_file: Path | None

    # active_control_generation 隔离前后两次录制，防止旧控制命令作用于新进程。
    active_control_generation: str | None

    # live_recording_overlay 统一管理录制期间的多窗口任务标注界面和全局快捷键。
    live_recording_overlay: LiveRecordingOverlay | None

    # show_in_screenshots 控制录制浮层是否允许出现在系统和第三方截图工具中。
    show_in_screenshots: bool

    def _build_record_tab(self: GuiRecorderDesktopApp) -> None:
        # The preview and the final permission check stay visible while only
        # the settings rail scrolls on short / high-DPI workbenches.
        root = tk.Frame(self.record_tab, background=CANVAS)
        root.pack(fill="both", expand=True, padx=18, pady=16)
        dpi = float(self.root.tk.call("tk", "scaling"))
        wide = dpi >= 1.85
        compact = dpi > 2.2
        rail_shell, rail = self._rounded_container(root, width=364 if wide else 342, pad=12)
        rail_shell.pack(side="left", fill="y", padx=(0, 15))
        rail_inner = tk.Frame(rail, background=SURFACE)
        rail_inner.pack(fill="both", expand=True, padx=7, pady=(5, 4))

        wheel_bar = tk.Frame(rail_inner, background=SURFACE)
        wheel_bar.pack(side="bottom", fill="x", pady=(12, 0))
        tk.Frame(rail_inner, background=BORDER, height=1).pack(side="bottom", fill="x", pady=(10, 0))
        self.record_wheel_button = self.record_button(
            wheel_bar, "试用圆盘", lambda: LiveRecordingOverlay.preview(self.root), primary=False)
        self.record_wheel_button.configure(background=SUBTLE, foreground=ACCENT, highlightbackground=BORDER)
        self.record_wheel_button.pack(side="right")
        self._wheel_icon = ImageTk.PhotoImage(glyph("keyboard", MUTED, 19), master=wheel_bar)
        tk.Label(wheel_bar, text="  F7 新段   ·   圆盘", image=self._wheel_icon, compound="left",
                 font=(FONT, 9), foreground=TEXT, background=SURFACE).pack(side="left")
        key_shell, key = self._rounded_container(wheel_bar, width=48, height=29, pad=3,
                                                 bg=SURFACE, fill=SUBTLE, border=BORDER, radius=6)
        key_shell.pack(side="left", padx=7)
        tk.Label(key, textvariable=self.recording_annotation_hotkey, foreground=INK, background=SUBTLE,
                 font=("Consolas", -14, "bold"), padx=0, pady=0).pack(fill="both", expand=True)

        form_shell = tk.Frame(rail_inner, background=SURFACE)
        form_shell.pack(fill="both", expand=True)
        form_canvas = tk.Canvas(form_shell, background=SURFACE, width=1, height=1,
                                highlightthickness=0, bd=0, yscrollincrement=12)
        form_bar = AutoHideScrollbar(form_shell, orient="vertical", width=9,
                                     command=form_canvas.yview, relief="flat", bd=0, highlightthickness=0)
        form_canvas.configure(yscrollcommand=form_bar.set)
        form_canvas.pack(side="left", fill="both", expand=True)
        form_bar.pack(side="right", fill="y", before=form_canvas)
        rail_content = tk.Frame(form_canvas, background=SURFACE)
        form_item = form_canvas.create_window(0, 0, anchor="nw", window=rail_content)

        def sync_form(_event=None):
            form_canvas.configure(scrollregion=form_canvas.bbox("all"))

        def resize_form(event):
            form_canvas.itemconfigure(form_item, width=max(1, event.width))
            # Expand the editor into unused height. Measure only siblings:
            # deriving its size from the enclosing scrolling region would
            # cause Tk to repeatedly resize during a scrollbar transition.
            fixed = 0
            for widget in rail_content.pack_slaves():
                if widget is prompt_shell:
                    continue
                inset = widget.pack_info()["pady"]
                fixed += widget.winfo_reqheight() + (
                    sum(map(int, inset)) if isinstance(inset, tuple) else 2 * int(inset)
                )
            prompt_shell.configure(height=max(81, min(390, event.height - fixed - 10)))
            sync_form()

        def scroll_form(event):
            if form_canvas.yview() == (0.0, 1.0):
                return "break"
            delta = int(getattr(event, "delta", 0))
            if delta:
                form_canvas.yview_scroll((-1 if delta > 0 else 1) * max(2, abs(delta)//60), "units")
            return "break"

        def field(name):
            tk.Label(rail_content, text=name, background=SURFACE, foreground=TEXT,
                     font=(FONT, 10), padx=0, pady=0).pack(anchor="w", pady=(6, 3) if compact else (11, 6))

        set_panel_heading(rail_content, "会话设置", "settings", size=12).pack(anchor="w", pady=(0, 3))
        field("录制目录")
        location = tk.Frame(rail_content, background=SURFACE)
        location.pack(fill="x")
        self.record_button(location, "浏览", self.choose_output_dir, primary=False).pack(
            side="right", padx=(7, 0))
        self.record_path_field = self._record_entry(location, self.output_dir, path_field=True)
        self.record_path_field.pack(side="left", fill="x", expand=True)

        modes = tk.Frame(rail_content, background=SURFACE)
        modes.pack(fill="x", pady=(9, 0))
        modes.grid_columnconfigure((0, 1), weight=1, uniform="mode")
        self.continue_mode_button = self.record_button(
            modes, "追加录制", lambda: self._set_output_mode("continue"), primary=False)
        self.overwrite_mode_button = self.record_button(
            modes, "覆盖重录", lambda: self._set_output_mode("overwrite"), primary=False)
        self.continue_mode_button.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.overwrite_mode_button.grid(row=0, column=1, sticky="ew", padx=(3, 0))

        prompt_header = tk.Frame(rail_content, background=SURFACE)
        prompt_header.pack(fill="x", pady=(7, 3) if compact else (12, 6))
        self.record_template_label = "模板" if compact else "套用模板"
        self.record_prompt_templates = prompt_template_dropdown(
            prompt_header, self.record_template_label, self._apply_prompt_template)
        self.record_prompt_templates.pack(side="right")
        tk.Label(prompt_header, text="系统提示词", font=(FONT, 10), background=SURFACE,
                 foreground=TEXT, padx=0, pady=0).pack(side="left")
        count = tk.Label(prompt_header, font=(FONT, -12), foreground=MUTED, background=SURFACE, pady=0)
        if dpi <= 2.2:
            count.pack(side="left", padx=(5, 0))
        protocol_bar = tk.Frame(rail_content, bg="#F0F2F6", padx=9, pady=6)
        protocol_bar.pack(fill="x", pady=(0, 6))
        self.record_protocol_link = tk.Button(
            protocol_bar, text="查看全文", command=self._show_recording_prompt,
            bg="#F0F2F6", activebackground="#E1E6F3", fg="#495993", activeforeground=INK,
            bd=0, relief="flat", highlightthickness=0, font=(FONT, -12), cursor="hand2", padx=3, pady=0)
        self.record_protocol_link.pack(side="right")
        tk.Label(protocol_bar, text="通用操作  ·  只读", font=(FONT, -13, "bold"),
                 fg="#647086", bg="#F0F2F6", bd=0).pack(side="left")
        tk.Label(rail_content, text="场景说明", font=(FONT, -12), fg=MUTED,
                 bg=SURFACE, bd=0, anchor="w").pack(fill="x", pady=(1, 4))
        prompt_shell, prompt_body = self._rounded_container(
            rail_content, height=106, bg=SURFACE, border=FIELD_EDGE, radius=9, pad=7)
        prompt_shell.pack(fill="x")
        prompt = tk.Text(prompt_body, height=3, width=1, wrap="char", undo=True,
                         font=(FONT, 10), foreground=INK, background=SURFACE, spacing3=3,
                         relief="flat", bd=0, highlightthickness=0, padx=5, pady=3,
                         insertbackground=ACCENT, selectbackground=TINT, selectforeground=INK)
        prompt.pack(fill="both", expand=True)
        prompt_bar = AutoHideScrollbar(prompt_body, orient="vertical", width=9, command=prompt.yview,
                                       relief="flat", bd=0, highlightthickness=0)
        prompt_bar.pack(side="right", fill="y", before=prompt)
        prompt.configure(yscrollcommand=prompt_bar.set)
        hint = tk.Label(prompt, text="填写提示词或选模板" if compact else "填写角色与目标，或套用模板", foreground="#8692AD",
                        font=(FONT, 10), background=SURFACE, anchor="nw", padx=0, pady=0)
        hint.bind("<Button-1>", lambda _e: prompt.focus_set())

        def sync_hint(_event=None):
            value = prompt.get("1.0", "end-1c")
            count.configure(text=f"{len(recording_system_prompt(value))} 字" if value.strip() else "必填")
            if value.strip() or prompt.focus_get() == prompt:
                hint.place_forget()
            else:
                hint.place(x=5, y=3, relwidth=1, width=-10)

        def load_prompt(*_):
            _, value = split_recording_prompt(self.system_prompt.get())
            if value != prompt.get("1.0", "end-1c"):
                prompt.delete("1.0", "end")
                prompt.insert("1.0", value)
                prompt.mark_set("insert", "1.0")
                prompt.yview_moveto(0)
                prompt.edit_reset()
                prompt.edit_modified(False)
            sync_hint()

        def edit_prompt(_event):
            if prompt.edit_modified():
                prompt.edit_modified(False)
                scene = prompt.get("1.0", "end-1c")
                value = COMMON_OPERATIONS + "\n\n" + scene if scene else ""
                if value != self.system_prompt.get():
                    self.system_prompt.set(value)

        load_prompt()
        prompt.bind("<<Modified>>", edit_prompt)
        prompt.bind("<FocusIn>", sync_hint)
        prompt.bind("<FocusOut>", sync_hint)
        prompt.bind("<Tab>", lambda _e: (prompt.tk_focusNext().focus_set(), "break")[1])
        prompt.bind("<Shift-Tab>", lambda _e: (prompt.tk_focusPrev().focus_set(), "break")[1])
        self.system_prompt.trace_add("write", load_prompt)
        self.record_prompt_text = prompt

        tk.Frame(rail_content, background=BORDER, height=1).pack(fill="x", pady=(8, 7) if compact else (17, 14))
        set_panel_heading(rail_content, "采集参数", "sliders", size=11).pack(anchor="w", pady=(0, 5 if compact else 9))
        row = tk.Frame(rail_content, background=SURFACE)
        row.pack(fill="x")
        row.grid_columnconfigure((0, 1), uniform="captures", weight=1)
        for column, (label, variable) in enumerate((
            ("帧率 · FPS", self.recording_continuous_capture_fps),
            ("缓冲 · MiB", self.recording_capture_max_buffer_mib),
        )):
            self._record_small_entry(row, label, variable, column, vertical_padding=(0, 0))
        timing = tk.Frame(rail_content, background=SURFACE)
        timing.pack(fill="x", pady=(7 if compact else 10, 1))
        timing.grid_columnconfigure((0, 1), uniform="timing", weight=1)
        for column, text in enumerate(("密集操作合并 · ms", "鼠标移动间隔 · ms")):
            tk.Label(timing, text=text, font=(FONT, -14 if wide else 10),
                     foreground=TEXT, background=SURFACE, padx=0, pady=0).grid(
                         row=0, column=column, sticky="w", padx=(14 if column else 0, 0), pady=(0, 5))
        self.recording_window_dropdown = RoundedDropdown(
            timing, self.recording_prediction_window_ms,
            choices=tuple(str(ms) for ms in PREDICTION_WINDOWS_MS),
        )
        self.recording_window_dropdown.grid(row=1, column=0, sticky="ew")
        self.recording_move_entry = self._record_entry(timing, self.recording_mouse_move_interval_ms)
        self.recording_move_entry.configure(width=90)
        self.recording_move_entry.grid(row=1, column=1, sticky="ew", padx=(14, 0))
        tk.Label(timing, text="移动和拖动采样，0 不限；点击即时记录",
                 font=(FONT, -12), foreground=MUTED, background=SURFACE, padx=0, pady=0).grid(
                     row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

        def bind_form_wheel(widget):
            if widget is not prompt:
                widget.bind("<MouseWheel>", scroll_form, add="+")
            for child in widget.winfo_children():
                bind_form_wheel(child)

        bind_form_wheel(rail_content)
        rail_content.bind("<Configure>", sync_form)
        form_canvas.bind("<Configure>", resize_form)
        form_canvas.bind("<MouseWheel>", scroll_form)

        stage = tk.Frame(root, background=CANVAS)
        stage.pack(side="left", fill="both", expand=True)
        control_height = 112 if compact else (98 if wide else 90)
        control_shell, controls = self._rounded_container(stage, height=control_height, pad=12)
        control_shell.pack(side="bottom", fill="x", pady=(13, 0))
        self.start_button = self.record_button(controls, "开始录制", self.start_recording, primary=True)
        self.start_button.configure(width=196 if wide else 188, height=46)
        self.start_button.pack(side="right", padx=(10, 6))
        self.record_access_button = self.record_button(controls, "检查权限", self._preview_capture_access,
                                                      primary=False)
        self.record_access_button.configure(height=40)
        self.record_access_button.pack(side="right", padx=(6, 0))
        self._target_dot = tk.Canvas(controls, width=32, height=38, background=SURFACE,
                                     highlightthickness=0, bd=0)
        self._target_dot.pack(side="left", padx=(5, 10))
        target = tk.Frame(controls, background=SURFACE)
        target.pack(side="left", fill="x", expand=True)
        self.record_target_caption = tk.Label(target, text="录制目标", font=(FONT, 11, "bold"),
                                              background=SURFACE, foreground=INK, anchor="w", width=1)
        self.record_target_caption.pack(fill="x")
        self._target_note = tk.Label(target, background=SURFACE, foreground=MUTED, anchor="w",
                                     font=(FONT, 9), width=1, pady=0)
        self._target_note.pack(fill="x", pady=(2, 0))
        self._remember_target_preview(None)
        self._render_output_mode()

        canvas_shell, canvas_panel = self._rounded_container(stage, pad=10)
        canvas_shell.pack(fill="both", expand=True)
        header = tk.Frame(canvas_panel, background=SURFACE)
        header.pack(fill="x", padx=9, pady=(6, 14))
        set_panel_heading(header, "录制区域", "monitor", size=12).pack(side="left")
        self.desktop_select_button = self.record_button(
            header, "桌面取框", self.open_desktop_region_selector, primary=False)
        self.desktop_select_button.configure(background=TINT, foreground=ACCENT,
                                              activebackground="#E2E3FF", highlightbackground="#D5D8FC")
        self.desktop_select_button.pack(side="right", ipadx=9)
        footer = tk.Frame(canvas_panel, background=SURFACE)
        footer.pack(side="bottom", fill="x", padx=10, pady=(12, 6))
        self._display_icon = ImageTk.PhotoImage(glyph("monitor", MUTED, 17), master=footer)
        self.viewport_source_caption = tk.Label(
            footer, image=self._display_icon, compound="left", font=(FONT, 9),
            foreground=MUTED, background=SURFACE)
        self.viewport_source_caption.pack(side="left")
        self.viewport_origin_caption = tk.Label(
            footer, font=("Consolas", -15 if wide else -14), foreground=TEXT, background=SURFACE)
        self.viewport_origin_caption.pack(side="right")
        self.record_canvas = tk.Canvas(canvas_panel, background=SURFACE, highlightthickness=0,
                                       bd=0, width=1, height=1, takefocus=1, cursor="hand2")
        self.record_canvas.pack(fill="both", expand=True, padx=7)
        self.record_canvas.bind("<Configure>", self._on_record_canvas_configure)
        for event in ("<ButtonRelease-1>", "<Return>", "<space>"):
            self.record_canvas.bind(event, lambda _e: self.open_desktop_region_selector())
        self.quality_panel = RecordingQualityPanel(self, header, canvas_panel)

    def _set_output_mode(self: GuiRecorderDesktopApp, value: str) -> None:
        """提交录制目录写入模式，并刷新两个互斥按钮。"""

        # ------------------------------- 提交模式状态 -------------------------------

        # 先验证唯一枚举值，内部状态损坏时不能静默退化成续录。
        output_mode = normalize_recorder_output_mode(value)

        # 更新唯一 StringVar，再统一刷新两个互斥模式按钮。
        changed = self.output_mode.get() != output_mode
        self.output_mode.set(output_mode)
        if (changed and output_mode == RECORDER_OUTPUT_MODE_CONTINUE
                and isinstance(getattr(self, "_record_directory", None), Path)
                and (self._record_directory / "session.json").is_file()):
            self._restore_recording_directory(force=True)

        # 根据新状态同步按钮配色。
        self._render_output_mode()

    def _render_output_mode(self: GuiRecorderDesktopApp) -> None:
        """根据 output_mode 刷新续录与覆盖按钮的选中外观。"""

        # ------------------------------- 确认按钮已经构造 -------------------------------

        # 页面构造早期按钮尚不存在时不执行视觉更新。
        if not hasattr(self, "continue_mode_button"):
            return

        # ------------------------------- 同步两个互斥按钮 -------------------------------

        # current_mode 是本轮渲染使用的稳定状态快照。
        current_mode = normalize_recorder_output_mode(self.output_mode.get())

        # value 是业务模式值，button 是对应的自定义圆角按钮。
        for value, button in (
            (RECORDER_OUTPUT_MODE_CONTINUE, self.continue_mode_button),
            (RECORDER_OUTPUT_MODE_OVERWRITE, self.overwrite_mode_button),
        ):
            active = current_mode == value
            selected_fill, selected_text, selected_edge = (
                ("#FFF1EF", "#AC3529", "#E4AFA9") if value == RECORDER_OUTPUT_MODE_OVERWRITE
                else (TINT, ACCENT, "#A5BFEF"))
            button.configure(background=selected_fill if active else SURFACE,
                             activebackground=selected_fill if active else SUBTLE,
                             foreground=selected_text if active else TEXT,
                             activeforeground=selected_text if active else INK,
                             highlightbackground=selected_edge if active else FIELD_EDGE)

        # 主命令同步写出即将执行的事务语义，避免用户只凭按钮颜色猜测是否会删除旧会话。
        if hasattr(self, "start_button"):
            self.start_button.configure(
                text=(
                    "覆盖并开始录制"
                    if current_mode == RECORDER_OUTPUT_MODE_OVERWRITE
                    else "开始录制"
                )
            )

    def choose_output_dir(self: GuiRecorderDesktopApp) -> None:
        """打开系统目录选择器并更新录制输出目录。"""

        # ------------------------------- 打开目录选择器 -------------------------------

        # 目录选择器从当前输出目录的父目录打开，取消时保持原值。
        selected = filedialog.askdirectory(
            initialdir=str(resolve_gui_path(self.output_dir.get()).parent)
        )

        # ------------------------------- 提交用户选择 -------------------------------

        # 空字符串表示用户取消，不覆盖当前输入框内容。
        if selected:
            self.output_dir.set(selected)
            self._restore_recording_directory()

    def _init_recording_directory(self: GuiRecorderDesktopApp, args) -> None:
        """Bind the form to one directory, including paths pasted into the entry."""
        self._record_directory = None
        self._record_session_id = None
        self._restore_recording_directory(initial=args)
        entry = self.record_path_field.entry
        entry.bind("<FocusOut>", lambda _e: self._restore_recording_directory(), add="+")
        entry.bind("<Return>", lambda _e: self._restore_recording_directory(), add="+")

        def changed(*_):
            # Don't read session.json for every character of a partially typed path.
            if self.root.focus_get() is not entry:
                self._restore_recording_directory()

        self.output_dir.trace_add("write", changed)

    def _restore_recording_directory(
        self: GuiRecorderDesktopApp, *, initial=None, force: bool = False,
    ) -> bool:
        """Read only the chosen session's metadata. Never write or capture on selection."""
        raw = self.output_dir.get().strip()
        try:
            directory = resolve_gui_path(raw) if raw else None
        except (OSError, ValueError, RuntimeError):
            directory = None
        if initial is None and not force and directory == self._record_directory:
            return False

        self._record_directory = directory
        self._record_session_id = None
        self._record_capture_options = {}
        self._record_region_unavailable = False
        self._release_record_desktop_snapshot()
        self.desktop_viewport_rect = None
        self._record_auto_rect = None
        prompt = ""
        fps = DEFAULT_CONTINUOUS_CAPTURE_FPS
        window_ms = DEFAULT_PREDICTION_WINDOW_MS
        move_ms = DEFAULT_MOUSE_MOVE_INTERVAL_MS
        buffer_mib = DEFAULT_CAPTURE_MAX_BUFFER_MIB
        notice = ""
        if directory is not None and self.output_mode.get() == RECORDER_OUTPUT_MODE_CONTINUE:
            try:
                if (directory / "session.json").is_file():
                    session = load_recording_session(directory)["session"]
                    settings = saved_capture_options(session)
                    prompt = session["system_prompt"].strip()
                    self._record_session_id = session["session_id"]
                    fps = settings.pop("continuous_capture_fps")
                    window_ms = settings.pop("prediction_window_ms")
                    move_ms = settings.pop("mouse_move_interval_ms")
                    buffer_mib = settings.pop("capture_max_buffer_mib")
                    self._record_capture_options = settings
                    notice = "已恢复续录配置，可直接调整"
                    region = session["capture"].get("region")
                    if region:
                        left, top = region["left"], region["top"]
                        saved = (left, top, left + region["width"], top + region["height"])
                        bounds = virtual_screen_bounds(self.root)
                        rect = clamp_desktop_rectangle(saved, bounds, minimum_width=1, minimum_height=1)
                        if rect == saved:
                            self.desktop_viewport_rect = rect
                        else:
                            self._record_region_unavailable = True
                            notice = "上次选区已超出当前桌面，请重新取框"
            except (OSError, ValueError) as exc:
                notice = f"无法读取续录配置：{exc}"

        # Explicit launch overrides apply only to the initial path.
        if initial is not None:
            prompt = getattr(initial, "system_prompt", "").strip() or prompt
            overrides = getattr(initial, "recording_prefills", ())
            if "recording_continuous_capture_fps" in overrides:
                fps = initial.recording_continuous_capture_fps
            if "recording_prediction_window_ms" in overrides:
                window_ms = initial.recording_prediction_window_ms
            if "recording_mouse_move_interval_ms" in overrides:
                move_ms = initial.recording_mouse_move_interval_ms
            if "recording_capture_max_buffer_mib" in overrides:
                buffer_mib = initial.recording_capture_max_buffer_mib
            if getattr(initial, "recording_region", None) is not None:
                left, top, width, height = initial.recording_region
                rect = (left, top, left + width, top + height)
                bounds = virtual_screen_bounds(self.root)
                if (width > 0 and height > 0 and
                        clamp_desktop_rectangle(rect, bounds, minimum_width=1, minimum_height=1) == rect):
                    self.desktop_viewport_rect = rect
                    self._record_region_unavailable = False
                    notice = "已预填录制区域，请核对目标窗口"
                else:
                    self.desktop_viewport_rect = None
                    self._record_region_unavailable = True
                    notice = "录制区域无效，请重新取框"
        self.system_prompt.set(prompt)
        self.recording_continuous_capture_fps.set(str(fps))
        self.recording_prediction_window_ms.set(str(window_ms))
        self.recording_mouse_move_interval_ms.set(str(move_ms))
        self.recording_capture_max_buffer_mib.set(str(buffer_mib))
        if self.desktop_viewport_rect is None and self.record_canvas.winfo_width() >= 160:
            self.desktop_viewport_rect = self._default_desktop_viewport_rectangle()
        self.render_record_viewport()
        self.status.set(notice or ("就绪" if initial is not None else "已切换录制目录"))
        return True

    def _show_recording_prompt(self):
        """Read-only preview of the exact text, including the editable scene."""
        top = tk.Toplevel(self.root, bg=SURFACE)
        top.title("系统提示词 · 只读预览")
        top.transient(self.root)
        top.geometry(f"{min(810, self.root.winfo_screenwidth()-80)}x{min(750, self.root.winfo_screenheight()-120)}")
        top.bind("<Escape>", lambda _: top.destroy())
        body = tk.Frame(top, bg=SURFACE, padx=20, pady=18)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="系统提示词", font=(FONT, -18, "bold"), fg=INK,
                 bg=SURFACE, anchor="w").pack(fill="x", pady=(0, 12))
        scroll = ttk.Scrollbar(body, orient="vertical")
        scroll.pack(side="right", fill="y")
        preview = tk.Text(body, wrap="char", font=(FONT, -14), fg=INK, bg=SURFACE,
                          relief="flat", bd=0, padx=12, pady=8, spacing2=5, spacing3=7,
                          yscrollcommand=scroll.set, cursor="arrow", width=1, height=1)
        scroll.configure(command=preview.yview)
        preview.pack(fill="both", expand=True)
        preview.tag_configure("locked", foreground="#576477", background="#F0F2F6")
        full = self._record_values()["system_prompt"] or COMMON_OPERATIONS
        preview.insert("end", COMMON_OPERATIONS, "locked")
        preview.insert("end", full[len(COMMON_OPERATIONS):], ())
        preview.configure(state="disabled")
        top.grab_set()
        return preview

    def _apply_prompt_template(self: GuiRecorderDesktopApp, name: str) -> None:
        """Fill only the active directory's draft. Writing still requires a recording."""
        self._restore_recording_directory()
        value = RECORDING_PROMPT_TEMPLATES[name]
        old = self.record_prompt_text.get("1.0", "end-1c")
        if old.strip() and old != split_recording_prompt(value)[1] and not messagebox.askyesno(
            "替换系统提示词",
            f"用「{name}」替换输入框中的文字？\n已有录制文件不会立即更改。",
            default=messagebox.NO, parent=self.root,
        ):
            return
        self.system_prompt.set(value)
        self.record_prompt_text.focus_set()
        self.status.set(f"已套用「{name}」，可继续编辑场景说明。")

    def _confirm_recording_prompt(self: GuiRecorderDesktopApp, config) -> bool:
        """Check the on-disk prompt before hiding the UI or launching a writer."""
        if config.output_mode != RECORDER_OUTPUT_MODE_CONTINUE:
            return True
        path = config.output_dir
        session = load_recording_session(path)["session"] if (path / "session.json").is_file() else None
        if (session["session_id"] if session else None) != self._record_session_id:
            self._restore_recording_directory(force=True)
            self.status.set("目录中的会话已变更，已重新载入，请核对后再开始")
            return False
        if not session or config.system_prompt == session["system_prompt"].strip():
            return True
        if messagebox.askyesno(
            "修改会话系统提示词",
            f"续录将修改「{path.name}」的系统提示词，已有样本和新增样本都会使用新提示词。\n\n确认修改并继续录制？",
            default=messagebox.NO, parent=self.root,
        ):
            return True
        self.status.set("已取消续录，原系统提示词未修改")
        return False

    def _remember_target_preview(self, report):
        caption = getattr(self, "record_target_caption", None)
        if caption is None:
            return
        hwnd, pid = getattr(report, "hwnd", None), getattr(report, "pid", None)
        self._previewed_target = (hwnd, pid) if hwnd and pid else None
        self._previewed_target_name = getattr(report, "program", "")
        known = bool(self._previewed_target)
        caption.configure(text=(self._previewed_target_name or "目标窗口") if known else "未识别目标窗口",
                          foreground=INK)
        if not hasattr(self, "_target_note"):
            return
        if known and getattr(report, "status", "") == "lower":
            note, tone, glow = "录制权限低于目标窗口", "#B35123", "#FFF2DE"
        elif known and getattr(report, "status", "") == "unknown":
            note, tone, glow = "请先检查输入权限", "#A65C12", "#FEF2DA"
        elif known:
            note, tone, glow = "切出自动暂停，切回后恢复", "#057B75", "#DEF7F2"
        else:
            note, tone, glow = "重新取框，或按固定区域录制", MUTED, "#EEF1FB"
        self._target_note.configure(text=note, foreground=tone)
        dot = self._target_dot
        dot.delete("all")
        dot.create_oval(0, 3, 32, 35, fill=glow, outline="")
        dot.create_oval(9, 12, 23, 26, outline=tone, width=2)
        dot.create_oval(13, 16, 19, 22, fill=tone, outline="")

    def _preview_capture_access(self):
        report = check_capture_access(self._selected_viewport_geometry())
        self._remember_target_preview(report)
        if report is not None:
            self.status.set(report.describe())
            if report.warning():
                messagebox.showwarning("检查输入权限", report.warning(), parent=self.root)
            else:
                label = "权限匹配" if report.status == "matched" else "录制器权限高于目标窗口"
                messagebox.showinfo(label, report.describe(), parent=self.root)

    def _confirm_capture_access(self, viewport):
        self._record_target = None
        self._record_target_name = ""
        report = check_capture_access(viewport)
        description = report.describe() if report is not None else "无法识别目标窗口。"
        self.status.set(description)
        warning = report.warning() if report is not None else ""
        hwnd, pid = getattr(report, "hwnd", None), getattr(report, "pid", None)
        identified = all(type(value) is int and value > 0 for value in (hwnd, pid))
        expected = getattr(self, "_previewed_target", None)
        if identified and expected is not None and expected != (hwnd, pid):
            if not messagebox.askyesno(
                "录制目标已变化",
                f"上次识别：{self._previewed_target_name}\n现在识别：{report.program}\n\n"
                "如果游戏被遮挡，请取消并将游戏置于前台后重新取框。要绑定当前窗口吗？",
                parent=self.root, default=messagebox.NO, icon="warning",
            ):
                self.status.set("录制目标已变化，本次未启动")
                return False
        self._remember_target_preview(report)
        title = "录制权限不匹配" if getattr(report, "status", None) == "lower" else "无法确认录制权限"
        if not identified:
            title = "未绑定目标窗口"
            warning = (warning or description) + (
                "\n\n按固定区域录制时，切换窗口或最小化不会自动暂停，关闭目标也不会自动结束。"
                "其他窗口的画面和操作可能被录入。")
        if warning and not messagebox.askyesno(
            title, warning + ("\n\n仍要开始录制吗？" if identified else "\n\n仍按固定区域录制吗？"),
            default=messagebox.NO, parent=self.root, icon="warning",
        ):
            self.status.set("已取消录制  ·  " + description)
            return False
        if identified:
            self._record_target = (hwnd, pid)
            self._record_target_name = report.program
        return True

    def _ask_initial_task(self: GuiRecorderDesktopApp, *, append_to: Path | None = None) -> tuple[str, bool] | None:
        """Choose the first task and, independently, whether to retain saved history."""
        result = None
        saved = load_recording_session(append_to) if append_to else None
        spans = saved["session"]["recorder"].get("recording_segments", ()) if saved else ()
        can_link = bool(spans and spans[-1]["end_step"] and
                        not any(t["status"] == "active" for t in saved["task_segments"]))
        dialog = tk.Toplevel(self.root, background=SURFACE)
        dialog.withdraw()
        dialog.title("初始任务")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        body = tk.Frame(dialog, bg=SURFACE, padx=22, pady=20)
        body.pack(fill="both", expand=True)
        set_panel_heading(body, "这次录制从什么任务开始？", "record").pack(anchor="w")
        tk.Label(body, text="可先填长目标，录制时按 F7 分段，再到标注页编排任务。",
                 fg=MUTED, bg=SURFACE, font=(FONT, 10)).pack(anchor="w", pady=(9, 12))
        name = tk.StringVar(dialog)
        field = self._record_entry(body, name)
        field.pack(fill="x")
        linked = tk.BooleanVar(dialog, value=can_link)
        if append_to:
            tk.Label(body, text="续录历史", fg=INK, bg=SURFACE, font=(FONT, 10, "bold")).pack(
                anchor="w", pady=(16, 6))
            if can_link:
                modes = tk.Frame(body, bg=SURFACE)
                modes.pack(fill="x")
                modes.columnconfigure((0, 1), weight=1, uniform="history")
                hint = tk.Label(body, fg=MUTED, bg=SURFACE, font=(FONT, 9))
                hint.pack(anchor="w", pady=(6, 0))

                def choose_history(keep):
                    linked.set(keep)
                    for button, selected in ((join, keep), (reset, not keep)):
                        button.configure(background=TINT if selected else SURFACE,
                                         foreground=ACCENT if selected else TEXT,
                                         highlightbackground=ACCENT if selected else FIELD_EDGE)
                    hint.configure(text=("保留上次操作，不计入停录时间。" if keep else
                                         "保留原素材，本次从零开始积累历史。"))

                join = self.record_button(modes, "接续上次历史", lambda: choose_history(True), primary=False)
                reset = self.record_button(modes, "从新历史开始", lambda: choose_history(False), primary=False)
                join.grid(row=0, column=0, sticky="ew", padx=(0, 4))
                reset.grid(row=0, column=1, sticky="ew", padx=(4, 0))
                choose_history(True)
            else:
                tk.Label(body, text="上次没有完整保存的录制段，本次从新历史开始。",
                         fg=MUTED, bg=SURFACE, font=(FONT, 9)).pack(anchor="w")
        actions = tk.Frame(body, bg=SURFACE)
        actions.pack(fill="x", pady=(18, 0))

        def accept(value):
            nonlocal result
            result = (value, linked.get())
            dialog.destroy()

        def submit(_event=None):
            if name.get().strip():
                accept(name.get().strip())
            return "break"

        self.record_button(actions, "取消", dialog.destroy, primary=False).pack(side="left")
        start = self.record_button(actions, "开始录制", submit, primary=True)
        start.pack(side="right")
        unnamed = self.record_button(actions, "以未命名段开始", lambda: accept(""), primary=False)
        unnamed.pack(side="right", padx=(16, 8))

        def sync_buttons(*_):
            filled = bool(name.get().strip())
            start.configure(state="normal" if filled else "disabled")
            unnamed.configure(state="disabled" if filled else "normal")

        name.trace_add("write", sync_buttons)
        sync_buttons()
        field.entry.bind("<Return>", submit)
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        try:
            dialog.update_idletasks()
            x = self.root.winfo_rootx() + (self.root.winfo_width() - dialog.winfo_reqwidth()) // 2
            y = self.root.winfo_rooty() + (self.root.winfo_height() - dialog.winfo_reqheight()) // 2
            dialog.geometry(f"+{x}+{y}")
            dialog.deiconify()
            dialog.grab_set()
            field.entry.focus_set()
            self.root.wait_window(dialog)
        finally:
            if dialog.winfo_exists():
                dialog.destroy()
        return result

    def start_recording(self: GuiRecorderDesktopApp) -> None:
        """校验录制参数，隐藏主窗口并启动唯一录制子进程。"""

        # ------------------------------- 拒绝重复启动 -------------------------------

        # recording_process 在主线程 Popen 后立即存在，因此连续点击不会启动两个录制器。
        if self.recording_process is not None:
            # 状态栏明确说明当前操作没有启动新进程。
            self.status.set("录制进程已经在运行")
            return

        execution = getattr(self, "execution_process", None)
        if execution is not None and execution.poll() is None:
            self.status.set("执行模型尚未卸载，请先在执行页卸载模型再录制")
            messagebox.showerror("执行模型尚未卸载", "请先在执行页卸载模型，避免同时录入模型的键鼠操作。")
            return

        # Freeze-source ownership is also enforced by the backend OS lock.
        # Catch the common same-client conflict before hiding the workbench or
        # creating an overlay (especially before an overwrite confirmation).
        training = getattr(self, "training_process", None)
        if training is not None and training.poll() is None:
            sources = getattr(self, "active_training_session_dirs", ())
            if not sources:
                getter = getattr(self, "_training_session_dir_list", None)
                if getter is not None:
                    try:
                        sources = getter()
                    except Exception:
                        sources = ()
            requested = resolve_gui_path(self.output_dir.get())
            if requested in {resolve_gui_path(str(path)) for path in sources}:
                self.status.set("此目录正在训练，停止训练后才能续录或覆盖")
                messagebox.showerror("目录正在使用", "训练正在读取此录制目录，不能同时续录或覆盖。请先停止训练，或选择其它输出目录。")
                return

        # ------------------------------- 校验录制配置 -------------------------------

        if self._restore_recording_directory():
            self.status.set("已切换录制目录，请核对配置后再开始")
            return

        # 先刷新布局，保证默认桌面取框读取到最终 Canvas 尺寸和屏幕坐标。
        self.root.update_idletasks()

        try:
            # values 只包含录制页输入框的原始字符串值。
            values = self._record_values()
            if not values["system_prompt"].strip():
                self.status.set("请填写系统提示词，或选择一个场景模板")
                self.record_prompt_text.focus_set()
                label = self.record_template_label
                messagebox.showerror("缺少系统提示词", f"请填写系统提示词，或点击「{label}」选择一个场景。")
                return

            # 输出目录用于生成本次录制独立的原子控制文件路径。
            output_dir = Path(values["output_dir"])

            # 控制文件与会话数据放在同一输出目录。
            values["control_file"] = str(output_dir / "recorder_control.json")

            # config 完成字符串解析、范围校验和路径规范化。
            config = build_launch_config_from_values(values)
            if self._record_region_unavailable:
                raise ValueError("录制区域无效或超出当前桌面，请先点击「桌面取框」重新选择。")
            if not self._confirm_recording_prompt(config):
                return

            # viewport 是当前已提交的物理像素录制区域。
            viewport = self._selected_viewport_geometry()
        except Exception as exc:
            # 所有配置解析错误都在启动任何窗口或子进程之前反馈。
            messagebox.showerror("配置错误", str(exc))
            return

        # ------------------------------- 确认破坏性覆盖 -------------------------------

        # 覆盖选择只对已经存在录制产物的目录弹出确认；空目录不会增加无意义步骤。
        replacing_existing_session = (
            config.output_mode == RECORDER_OUTPUT_MODE_OVERWRITE
            and recording_output_contains_session_artifacts(config.output_dir)
        )

        if replacing_existing_session:
            # 明确展示本次启动会删除的事务文件，防止上一次遗留的覆盖选择误伤当前会话。
            confirmed = messagebox.askyesno(
                "确认覆盖录制",
                "当前目录已经包含录制数据。继续后将删除原 session.json、"
                "steps.jsonl、events.jsonl 和录制帧，并从第 0 步重新开始。\n\n确认覆盖吗？",
            )

            # 取消只终止本次启动；目录和当前模式选择都保持不变，便于用户重新核对。
            if not confirmed:
                self.status.set("已取消覆盖，原录制数据未修改")
                return

        # The child inherits our integrity level. Check again on every launch
        # before opening any controller window, file or recording process.
        if not self._confirm_capture_access(viewport):
            return
        try:
            appending = config.output_mode == RECORDER_OUTPUT_MODE_CONTINUE and self._record_session_id is not None
            choice = self._ask_initial_task(append_to=config.output_dir if appending else None)
            if choice is None:
                self.status.set("已取消录制，未修改会话")
                return
            initial_task, continue_history = choice
            argv = build_record_session_argv(config, viewport, initial_task=initial_task,
                                             continue_history=continue_history)
            argv.append("--json")
        except Exception as exc:
            messagebox.showerror("录制启动失败", str(exc), parent=self.root)
            return
        if getattr(self, "_record_target", None) is not None:
            hwnd, pid = self._record_target
            argv.extend(("--target-hwnd", str(hwnd), "--target-pid", str(pid)))

        # ------------------------------- 隐藏录制器并准备控制窗 -------------------------------

        # 截图子进程启动前必须先移走主窗口，否则快机器上的第一帧可能录入录制器自身界面。
        try:
            # 控制窗保留暂停、继续和保存关闭三个录制期命令。
            self.show_control_window(
                config.control_file,
                control_generation=config.control_generation,
                viewport=viewport,
                session_dir=config.output_dir,
                annotation_hotkey=config.annotation_hotkey,
                replacing_existing_session=replacing_existing_session,
            )

            # withdraw 后刷新 Tk 几何状态，确保捕获区域已经露出其下方的目标应用。
            self.root.withdraw()
            self.root.update_idletasks()
        except Exception as exc:
            # 录制尚未启动，直接恢复主界面并销毁可能只创建了一半的控制窗。
            self.close_control_window()

            # 恢复原主窗口可见性。
            self.root.deiconify()

            # 状态栏保留简短错误摘要。
            self.status.set(f"录制控制窗创建失败：{exc}")

            # 对话框展示完整异常文本。
            messagebox.showerror("录制启动失败", str(exc))
            return

        # ------------------------------- 在主线程创建录制进程 -------------------------------

        try:
            # Popen 放在窗口隐藏之后，保证子进程能够捕获的第一帧已经是目标应用。
            process = subprocess.Popen(
                argv,
                # 录制模块只在完成时输出摘要，异常 traceback 也写入这条管道。
                stdout=subprocess.PIPE,
                # 合并 stderr，waiter 可以一次性排空输出且不会发生双管道阻塞。
                stderr=subprocess.STDOUT,
                # 子进程固定使用 UTF-8，保证中文异常能原样显示在 GUI 中。
                text=True,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, "PYTHONUTF8": "1"},
            )
        except Exception as exc:
            # 子进程未创建成功时关闭控制窗并恢复主窗口，不留下不可操作的录制状态。
            self.close_control_window()

            # 重新显示工作台。
            self.root.deiconify()

            # 启动失败后允许用户修复配置并重试。
            self.start_button.configure(state="normal")

            # 状态栏保存失败摘要。
            self.status.set(f"录制进程启动失败：{exc}")

            # 对话框展示完整异常。
            messagebox.showerror("录制启动失败", str(exc))
            return

        # ------------------------------- 发布活动录制状态 -------------------------------

        # Popen 成功后再发布 active 引用；后续按钮和 waiter 只操作这个确定存在的进程。
        self.recording_process = process
        if getattr(self, "quality_panel", None) is not None:
            self.quality_panel.clear()

        # 冻结当前输出目录，用户随后修改输入框不会影响完成回调。
        self.active_recording_output_dir = config.output_dir

        # 冻结当前控制文件路径。
        self.active_control_file = config.control_file

        # 冻结控制代次，旧控制文件不能操作下一次录制。
        self.active_control_generation = config.control_generation

        # 状态栏展示实际物理像素区域。
        self.status.set("等待目标窗口回到前台" if getattr(self, "_record_target", None)
                        else f"固定区域录制 · {viewport['width']} × {viewport['height']}")

        # 活动录制结束前禁止再次点击开始。
        self.start_button.configure(state="disabled")

        # ------------------------------- 定义子进程等待线程 -------------------------------

        def worker() -> None:
            # ------------------------------- 等待录制进程退出 -------------------------------

            # 后台线程只等待进程退出，不创建进程也不直接访问 Tk widget。
            try:
                # communicate 持续排空合并后的输出管道，并等待录制器完成 flush 后退出。
                process_output = process.communicate()[0] or ""

                # communicate 返回后 returncode 必须已经确定。
                return_code = process.returncode
                if return_code is None:
                    raise RuntimeError("录制进程退出后没有返回码")
            except Exception as exc:
                # 进程通信异常也必须回到 Tk 主线程收敛按钮和控制窗状态。
                self._post_ui_callback(
                    lambda child=process, message=str(exc): self.recording_wait_failed(
                        child, message
                    )
                )
                return

            # ------------------------------- 发布正常退出结果 -------------------------------

            # publish_result 把本次进程及其输出封装为无参数 Tk 回调。
            def publish_result() -> None:
                self.recording_finished(
                    config.output_dir,
                    return_code,
                    process=process,
                    process_output=process_output,
                )

            # 正常退出同样通过线程安全回调队列返回 Tk 主线程。
            self._post_ui_callback(publish_result)

        # ------------------------------- 启动子进程等待线程 -------------------------------

        # 保存 waiter 引用，窗口关闭时可等待其观察到子进程退出。
        self.recording_worker_thread = threading.Thread(
            target=worker,
            name="recording-subprocess-waiter",
            daemon=True,
        )

        try:
            # 启动 waiter 后，录制完成状态由后台 wait 结果驱动。
            self.recording_worker_thread.start()
        except Exception as exc:
            # 无 waiter 时不能假设 terminate 一定成功，统一交给监控失败路径按 poll() 收敛状态。
            self.recording_worker_thread = None

            # 当前位于 Tk 主线程，可直接调用统一故障处理入口。
            self.recording_wait_failed(process, f"录制监控线程启动失败：{exc}")

    def recording_wait_failed(
        self: GuiRecorderDesktopApp, process: subprocess.Popen, message: str
    ) -> None:
        """在 Tk 主线程处理录制 waiter 自身失败。"""

        # ------------------------------- 拒绝旧进程回调 -------------------------------

        # 旧 waiter 失败不能干扰后续已经启动的新录制。
        if self.recording_process is not process:
            return

        # ------------------------------- 尝试终止失去监控的进程 -------------------------------

        # 失去 waiter 后先尝试终止子进程；错误必须保留，最终仍以 poll() 判断是否存活。
        termination_error = ""

        try:
            # terminate_process_tree 同时处理录制器可能创建的子进程。
            terminate_process_tree(process)
        except Exception as exc:
            # 终止异常暂存，后续与 waiter 原始异常一并展示。
            termination_error = str(exc)

        # 自动终止失败时扩充诊断文本。
        if termination_error:
            message += f"；自动终止失败：{termination_error}"

        # ------------------------------- 释放失效 Waiter 引用 -------------------------------

        # waiter 引用已经无效；若进程继续存活，则改由 Tk after 低频轮询退出状态。
        self.recording_worker_thread = None

        # ------------------------------- 处理仍然存活的录制进程 -------------------------------

        # poll 返回 None 表示子进程尚未退出。
        if process.poll() is None:
            # 保留进程、控制文件和控制窗，使用户仍可发送“结束录制”并由 on_close 强制回收。
            self.start_button.configure(state="disabled")

            # 状态栏提示用户使用仍可工作的控制窗结束录制。
            self.status.set("录制监控失败；录制进程仍在运行，请在控制窗结束录制")

            # 控制窗存在时同步显示监控异常。
            if self.control_status_label is not None:
                self.control_status_label.configure(text="监控异常；请结束录制")

            # 低频 Tk poll 接管退出观察。
            self._start_recording_process_poll()

            # 明确说明数据进程仍在运行，不能假装录制已经结束。
            messagebox.showerror(
                "录制监控失败",
                "录制进程仍在运行，客户端已保留进程句柄。请在录制控制窗点击“结束录制”。\n\n"
                f"{message}",
            )
            return

        # ------------------------------- 收敛已经退出的录制状态 -------------------------------

        # poll() 已确认录制进程退出，才能清空句柄并恢复主窗口。
        self._stop_recording_process_poll()

        # 清空活动进程引用。
        self.recording_process = None

        # 清空本次录制冻结的输出目录。
        self.active_recording_output_dir = None

        # 清空本次录制控制文件。
        self.active_control_file = None

        # 清空本次控制代次。
        self.active_control_generation = None

        # 恢复工作台可见性。
        self.root.deiconify()

        # 销毁录制控制窗及其控件引用。
        self.close_control_window()

        # 允许用户重新启动录制。
        self.start_button.configure(state="normal")

        # 状态栏保留监控失败原因。
        self.status.set(f"录制进程监控失败：{message}")

        # 对话框展示完整故障文本。
        messagebox.showerror("录制监控失败", message)

    def _start_recording_process_poll(self: GuiRecorderDesktopApp) -> None:
        """启动仅用于 waiter 失效场景的 Tk 主线程进程轮询。"""

        # ------------------------------- 替换旧轮询任务 -------------------------------

        # 同一时间只允许一个 after 任务观察录制进程，避免重复完成回调。
        self._stop_recording_process_poll()

        # ------------------------------- 注册下一次轮询 -------------------------------

        # 250ms 足以响应进程退出，同时不会给 Tk 事件循环造成高频负担。
        self.recording_process_poll_after_id = self.root.after(
            250, self._poll_recording_process
        )

    def _stop_recording_process_poll(self: GuiRecorderDesktopApp) -> None:
        """取消 waiter 失效后的录制进程兜底轮询。"""

        # ------------------------------- 检查轮询句柄 -------------------------------

        # None 表示当前没有待取消的 Tk after 任务。
        if self.recording_process_poll_after_id is None:
            return

        # ------------------------------- 取消 Tk 定时任务 -------------------------------

        try:
            # 使用保存的 after id 精确取消本次轮询。
            self.root.after_cancel(self.recording_process_poll_after_id)
        except Exception:
            # Tk 销毁或回调已经开始执行时 after_cancel 可能失败，清空本地句柄即可。
            pass

        # 无论 Tk 取消结果如何都释放本地句柄。
        self.recording_process_poll_after_id = None

    def _poll_recording_process(self: GuiRecorderDesktopApp) -> None:
        """在 waiter 失效后观察录制子进程，并在退出时恢复完整界面状态。"""

        # ------------------------------- 消费当前 After 回调 -------------------------------

        # 当前回调已经开始执行，对应 after id 不再有效。
        self.recording_process_poll_after_id = None

        # 读取当前活动录制进程快照。
        process = self.recording_process

        # 进程已经由其它路径收敛时无需继续轮询。
        if process is None:
            return

        # ------------------------------- 查询子进程状态 -------------------------------

        # poll 返回 None 表示仍在运行，否则返回最终退出码。
        return_code = process.poll()

        # 进程仍存活时注册下一次检查。
        if return_code is None:
            # 进程仍存活时保持控制窗可用，并在 250ms 后继续检查。
            self.recording_process_poll_after_id = self.root.after(
                250, self._poll_recording_process
            )
            return

        # ------------------------------- 解析冻结的输出目录 -------------------------------

        # 输出目录在 Popen 成功时已经冻结，不从用户之后可能修改的输入框重新推导。
        output_dir = self.active_recording_output_dir

        # 理论上活动进程必然伴随活动输出目录。
        if output_dir is None:
            # 理论上不会发生；缺失目录时仍先安全释放进程，再给出明确错误。
            self.recording_process = None

            # 清空无法继续使用的控制文件。
            self.active_control_file = None

            # 清空控制代次。
            self.active_control_generation = None

            # 恢复主窗口。
            self.root.deiconify()

            # 销毁控制窗。
            self.close_control_window()

            # 允许用户重新启动。
            self.start_button.configure(state="normal")

            # 状态栏显示内部状态错误。
            self.status.set("录制进程已退出，但活动输出目录丢失")

            # 对话框明确说明无法定位本次输出。
            messagebox.showerror(
                "录制状态错误",
                "录制进程已退出，但客户端无法确定对应的输出目录。",
            )
            return

        # ------------------------------- 进入统一完成流程 -------------------------------

        # 使用冻结目录和刚获取的退出码收敛所有录制 UI 状态。
        self.recording_finished(output_dir, int(return_code), process=process)

    def recording_finished(
        self: GuiRecorderDesktopApp,
        output_dir: Path,
        return_code: int,
        *,
        process: subprocess.Popen | None = None,
        process_output: str = "",
    ) -> None:
        """在 Tk 主线程收敛一次录制退出后的进程、窗口和会话状态。"""

        # ------------------------------- 拒绝旧进程回调 -------------------------------

        # 旧 waiter 回调不能关闭新录制的控制窗或覆盖其状态。
        if process is not None and self.recording_process is not process:
            return

        # ------------------------------- 释放活动进程状态 -------------------------------

        # 当前录制已经退出，释放进程和 waiter 引用。
        self._stop_recording_process_poll()

        # 活动 Popen 引用不再可用。
        self.recording_process = None

        # waiter 已经完成或由兜底 poll 替代。
        self.recording_worker_thread = None
        generation = getattr(self, "active_control_generation", None)

        # 清空本次冻结的输出目录。
        self.active_recording_output_dir = None

        # 清空本次控制文件。
        self.active_control_file = None

        # 清空本次控制代次。
        self.active_control_generation = None

        # 恢复主工作台可见性。
        self.root.deiconify()

        # 销毁轻量录制控制窗。
        self.close_control_window()

        # 允许下一次录制。
        self.start_button.configure(state="normal")

        # 覆盖是一次性破坏性选择；本轮结束后恢复安全的续录默认值，避免下一次直接误删。
        self._set_output_mode(RECORDER_OUTPUT_MODE_CONTINUE)

        # ------------------------------- 处理成功退出 -------------------------------

        # 退出码 0 表示录制器已经正常 flush 并提交会话数据。
        if return_code == 0:
            not_started, target_closed = _recording_stop_status(process_output, output_dir, generation)
            if not_started:
                self.status.set(("目标窗口已关闭" if target_closed else "已取消等待") + " · 未开始录制")
                return
            self.status.set("目标窗口已关闭 · 录制已保存" if target_closed else "录制已保存")

            # 标注页默认指向刚完成的录制目录。
            self.session_dir.set(str(output_dir))

            # 立即加载会话，用户可以直接切到标注页审核。
            if getattr(self, "quality_panel", None) is not None:
                run = read_saved_run(process_output, output_dir, generation)
                if run and self._record_directory == run.directory:
                    self._record_session_id = run.session_id
                self.quality_panel.request(output_dir, run)
            else:
                self.load_session()

        # ------------------------------- 处理异常退出 -------------------------------

        else:
            # 状态栏保留退出码。
            self.status.set(f"录制异常退出：{return_code}")

            # 子进程输出包含真正的 Python traceback；只保留末尾，避免异常风暴撑大对话框。
            diagnostic_tail = process_output.strip()
            if len(diagnostic_tail) > 4_000:
                diagnostic_tail = "……仅显示错误输出末尾……\n" + diagnostic_tail[-4_000:]

            # 没有诊断文本时仍明确说明当前只取得退出码。
            diagnostic_text = (
                f"\n\n错误详情：\n{diagnostic_tail}"
                if diagnostic_tail
                else "\n\n录制进程没有返回错误详情。"
            )

            # 已原子提交的数据仍可继续使用，提示用户不要误删整个目录。
            messagebox.showerror(
                "录制失败",
                f"录制进程返回码：{return_code}\n\n"
                "如会话目录已经产生数据，已提交帧仍保持完整。排除错误后可使用相同目录继续录制。"
                f"{diagnostic_text}",
            )

    def _record_values(self: GuiRecorderDesktopApp) -> dict[str, Any]:
        """读取录制页当前表单值，不在此处做类型转换。"""

        # ------------------------------- 采集录制表单 -------------------------------

        # 只采集录制页生产参数；控件字符串到强类型配置的转换集中在 build_launch_config_from_values。
        return {
            **self._record_capture_options,
            # 输出目录保留用户输入文本，由配置构造器转换为 Path。
            "output_dir": (str(resolve_gui_path(self.output_dir.get()))
                           if self.output_dir.get().strip() else ""),
            # system_prompt 是会话级唯一系统提示词；续录时覆盖 session.json 中的旧值。
            "system_prompt": recording_system_prompt(self.record_prompt_text.get("1.0", "end-1c")),
            # annotation_hotkey 是录制期间呼出任务圆盘的全局功能键。
            "annotation_hotkey": self.recording_annotation_hotkey.get(),
            # controller_process_id 让 Raw Input 忽略工作台浮层上的编辑、滚轮和拖动操作。
            "controller_process_id": os.getpid(),
            # output_mode 保留用户最后一次明确选择，不再压缩成容易被缺省值混淆的 bool。
            "output_mode": normalize_recorder_output_mode(self.output_mode.get()),
            "continuous_capture_fps": self.recording_continuous_capture_fps.get(),
            "prediction_window_ms": self.recording_prediction_window_ms.get(),
            "mouse_move_interval_ms": self.recording_mouse_move_interval_ms.get(),
            "capture_max_buffer_mib": (
                self.recording_capture_max_buffer_mib.get()
            ),
        }

    def show_control_window(
        self: GuiRecorderDesktopApp,
        control_file: Path | None,
        *,
        control_generation: str,
        viewport: Mapping[str, int],
        session_dir: Path,
        annotation_hotkey: str,
        replacing_existing_session: bool,
    ) -> None:
        """创建录制期顶部控制条、快捷意图、任务历史、细时间轴和标注圆盘。"""

        # ------------------------------- 检查控制文件 -------------------------------

        # 实时标注的任务修改必须由录制子进程串行提交；没有控制文件时不能创建只读假界面。
        if control_file is None:
            return

        # ------------------------------- 构造实时标注覆盖层 -------------------------------

        overlay = LiveRecordingOverlay(
            # root 是工作台唯一 Tk 解释器，主窗口隐藏后 Toplevel 仍保持运行。
            self.root,
            # session_dir 由 reader 增量读取 session.json、steps.jsonl 和任务起始帧。
            session_dir=session_dir,
            control_file=control_file,
            control_generation=control_generation,
            record_target=getattr(self, "_record_target", None),
            target_name=getattr(self, "_record_target_name", ""),
            # viewport 决定四块常驻面板优先放在捕获区域外侧的位置。
            viewport=viewport,
            # annotation_hotkey 是本轮已校验的 F1-F12 全局功能键。
            annotation_hotkey=annotation_hotkey,
            # 覆盖模式下 Reader 必须等待新 session_id，不能先缓存目录中的旧任务历史。
            replacing_existing_session=replacing_existing_session,
            # send_command 只发布原子控制文件，不允许覆盖层直接修改录制元数据。
            send_command=lambda command, data=None: self._send_recorder_control_command(
                control_file,
                control_generation,
                command,
                data=data,
            ),
            # Win32 热键线程通过统一 UI 回调队列回到 Tk 主线程。
            post_ui_callback=self._post_ui_callback,
            # 设置窗口修改热键后同步录制页状态，下一轮启动继续沿用。
            on_hotkey_changed=self.recording_annotation_hotkey.set,
            # 调试开关不显示主工作台，但覆盖录制区域的浮层可能同时进入训练截图。
            show_in_screenshots=self.show_in_screenshots,
        )

        try:
            # start 完成全部 Toplevel 创建、热键注册和实时 JSONL 增量刷新。
            overlay.start()
        except BaseException:
            # 半初始化失败时先回收已经创建的窗口和热键线程，再把原始异常交给启动流程。
            overlay.close()
            raise

        # ------------------------------- 发布兼容生命周期引用 -------------------------------

        self.live_recording_overlay = overlay
        self.control_window = overlay.top_window
        self.control_pause_button = overlay.pause_button
        self.control_resume_button = overlay.resume_button
        self.control_finish_button = overlay.finish_button
        self.control_status_label = overlay.status_label

    def _send_recorder_control_command(
        self: GuiRecorderDesktopApp,
        control_file: Path,
        control_generation: str,
        command: str,
        *,
        data: Mapping[str, object] | None = None,
    ) -> bool:
        """原子写入控制命令、同步可见状态，并返回是否成功发布。"""

        overlay = self.live_recording_overlay
        if overlay is not None and getattr(overlay, "_focus_path", None) is not None:
            if overlay.finishing or overlay.closed:
                return False
            if not overlay._has_recorded and command not in ("pause", "resume", "finish", "set_intent_presets"):
                overlay.set_status("请先切回目标窗口开始录制")
                return False

        # ------------------------------- 原子发布控制命令 -------------------------------

        # 每次点击生成独立原子命令文件，快速 pause/resume/finish 不会互相覆盖。
        try:
            # generation 防止旧控制窗命令进入下一次录制。
            write_recorder_control_command(
                control_file,
                command,
                control_generation=control_generation,
                data=data,
            )
        except Exception as exc:
            # 磁盘或权限错误时保持当前按钮状态，允许用户修复后重试，不能假装命令已经送达。
            self.status.set(f"录制控制命令发送失败：{exc}")

            # 控制窗存在时同步显示失败状态。
            if self.control_status_label is not None:
                self.control_status_label.configure(text="控制命令发送失败，请重试")
            return False

        # ------------------------------- 同步控制窗状态 -------------------------------

        # pause 成功入队后禁止重复暂停，并允许继续。
        if command == "pause":
            if overlay is not None:
                overlay.set_paused(True)

        # resume 成功入队后恢复运行状态，并允许再次暂停。
        elif command == "resume":
            if overlay is not None:
                overlay.set_paused(False)

        # finish 入队后禁止再追加生命周期动作，等待录制进程 flush 并关闭。
        elif command == "finish":
            if overlay is not None:
                overlay.set_finishing()

        # 任务命令由覆盖层自己的状态文本反馈；不能误把它当 finish 禁用全部按钮。
        elif overlay is not None and command not in RECORDER_WHEEL_COMMANDS:
            overlay.set_status("实时任务标注命令已发送")

        # 没有覆盖层的降级路径只处理生命周期按钮。
        if overlay is None and command == "finish":
            # finish 入队后禁止再追加控制动作，等待录制进程 flush 并关闭。
            if self.control_status_label is not None:
                self.control_status_label.configure(text="正在保存录制…")
            for button in (
                self.control_pause_button,
                self.control_resume_button,
                self.control_finish_button,
            ):
                if button is not None:
                    button.configure(state="disabled")

        # True 只表示完整命令文件已经原子发布；实际应用结果继续由子进程退出状态负责。
        return True

    def close_control_window(self: GuiRecorderDesktopApp) -> None:
        """幂等销毁录制控制窗并清空全部子控件引用。"""

        # ------------------------------- 检查控制窗引用 -------------------------------

        # 实时覆盖层负责多个 Toplevel 和热键线程，必须先走其统一 close。
        if self.live_recording_overlay is not None:
            self.live_recording_overlay.close()
            self.live_recording_overlay = None

        # ------------------------------- 销毁 Tk 资源 -------------------------------

        if self.control_window is not None:
            try:
                # 降级或半初始化路径可能只有旧式单窗口引用，仍需幂等回收。
                self.control_window.destroy()
            except Exception:
                # 根窗口正在销毁时 Toplevel 可能已由 Tk 先行释放。
                pass

        # ------------------------------- 清空 Python 引用 -------------------------------

        # 清空全部 widget 引用，后续命令发送不会误操作已经销毁的控件。
        self.control_window = None

        # 暂停按钮随控制窗一并销毁。
        self.control_pause_button = None

        # 继续按钮随控制窗一并销毁。
        self.control_resume_button = None

        # 完成按钮随控制窗一并销毁。
        self.control_finish_button = None

        # 状态标签随控制窗一并销毁。
        self.control_status_label = None

    def _on_record_canvas_configure(
        self: GuiRecorderDesktopApp,
        _event: tk.Event | None = None,
    ) -> None:
        """在录制预览尺寸变化后初始化选区，并合并桌面快照重绘。"""

        # ------------------------------- 初始化默认选区 -------------------------------

        # Tk 初始化阶段可能先产生 1x1 Configure；达到可见尺寸后才生成默认桌面区域。
        if (
            self.desktop_viewport_rect is None
            and self.record_canvas.winfo_width() >= 160
            and self.record_canvas.winfo_height() >= 120
        ):
            # 首次可见尺寸基于 Canvas 在桌面上的真实位置生成默认选区。
            self.desktop_viewport_rect = self._default_desktop_viewport_rectangle()

        # ------------------------------- 合并连续重绘 -------------------------------

        # 窗口拖拽缩放会连续产生 Configure；先取消尚未执行的旧重绘。
        if self.record_viewport_render_after_id is not None:
            self.root.after_cancel(self.record_viewport_render_after_id)

        # 停止缩放 50ms 后再缩放完整桌面快照，避免为中间尺寸反复创建大图。
        self.record_viewport_render_after_id = self.root.after(
            RECORD_VIEWPORT_RESIZE_DEBOUNCE_MS,
            self._render_record_viewport_after_resize,
        )

    def _render_record_viewport_after_resize(
        self: GuiRecorderDesktopApp,
    ) -> None:
        """执行由 Canvas Configure 合并后的最终桌面预览重绘。"""

        # 回调已经开始执行，先清除 after 句柄。
        self.record_viewport_render_after_id = None

        # 使用 Canvas 最终尺寸重新计算缩放比例和居中位置。
        self.render_record_viewport()

    def _default_desktop_viewport_rectangle(
        self: GuiRecorderDesktopApp,
    ) -> tuple[int, int, int, int]:
        """根据录制预览在桌面上的位置生成首次物理像素选区。"""

        # ------------------------------- 刷新预览几何信息 -------------------------------

        # 默认区域沿用主界面中央预览在桌面上的位置；打开透明层后其下方目标窗口会原位露出。
        self.root.update_idletasks()

        # ------------------------------- 计算默认尺寸与位置 -------------------------------

        # 水平方向在预览两侧各缩进 44 像素，并保证至少 120 像素宽。
        width = max(120, int(self.record_canvas.winfo_width()) - 88)

        # 垂直方向同样各缩进 44 像素，并保证至少 80 像素高。
        height = max(80, int(self.record_canvas.winfo_height()) - 88)

        # Canvas 桌面左坐标加 44 像素得到默认选区左边界。
        left = int(self.record_canvas.winfo_rootx()) + 44

        # Canvas 桌面上坐标加 44 像素得到默认选区上边界。
        top = int(self.record_canvas.winfo_rooty()) + 44

        # ------------------------------- 收紧到虚拟桌面 -------------------------------

        # clamp 保证默认选区完整位于当前虚拟桌面内，并满足最小尺寸。
        self._record_auto_rect = clamp_desktop_rectangle(
            (left, top, left + width, top + height), virtual_screen_bounds(self.root),
        )
        return self._record_auto_rect

    def _capture_record_desktop_snapshot(
        self: GuiRecorderDesktopApp,
        desktop_bounds: tuple[int, int, int, int],
    ) -> bool:
        """在主窗口隐藏期间抓取虚拟桌面，并替换录制页内存预览。"""

        # ------------------------------- 抓取完整虚拟桌面 -------------------------------

        captured_image: Image.Image | None = None

        try:
            # Windows 的 all_screens=True 允许 bbox 包含左侧或上方副屏产生的负坐标。
            captured_image = (
                ImageGrab.grab(
                    bbox=desktop_bounds,
                    all_screens=True,
                )
                if sys.platform == "win32"
                else ImageGrab.grab(bbox=desktop_bounds)
            )

            # 独立 RGB 副本不再持有 ImageGrab 返回对象关联的 GDI/平台截图资源。
            desktop_image = captured_image.convert("RGB")
        except Exception:
            # 预览截图不是录制前置条件；失败时保留上一张有效快照，透明取框仍可继续使用。
            return False
        finally:
            # ImageGrab 原始对象完成转换或发生异常后都立即释放。
            if captured_image is not None:
                captured_image.close()

        # ------------------------------- 校验快照尺寸 -------------------------------

        # 物理桌面边界对应的期望像素尺寸。
        expected_size = (
            int(desktop_bounds[2] - desktop_bounds[0]),
            int(desktop_bounds[3] - desktop_bounds[1]),
        )

        # 尺寸不一致时无法把物理选区准确映射到截图像素。
        if desktop_image.size != expected_size:
            desktop_image.close()
            return False

        # ------------------------------- 发布新快照并释放旧图 -------------------------------

        # previous_image 是即将被替换的旧桌面快照。
        previous_image = self.record_desktop_image

        # 新快照和对应物理桌面边界必须同时发布。
        self.record_desktop_image = desktop_image
        self.record_desktop_snapshot_bounds = (
            int(desktop_bounds[0]),
            int(desktop_bounds[1]),
            int(desktop_bounds[2]),
            int(desktop_bounds[3]),
        )

        # Canvas 尺寸或选区可能已经变化，旧 Tk 图片不能继续复用。
        self.record_desktop_photo = None

        # Pillow 图像持有完整桌面像素，替换后立即释放旧存储。
        if previous_image is not None:
            previous_image.close()

        return True

    def _draw_record_desktop_snapshot(
        self: GuiRecorderDesktopApp,
        canvas: tk.Canvas,
        *,
        desktop_bounds: tuple[int, int, int, int],
        preview_origin: tuple[int, int],
        preview_size: tuple[int, int],
        selection_rectangle: tuple[int, int, int, int],
    ) -> bool:
        """绘制桌面快照，压暗选区外区域并保持选区内原始亮度。"""

        # ------------------------------- 校验快照坐标 -------------------------------

        # 本次绘制固定读取同一张快照，避免实例字段在中途被替换。
        desktop_image = self.record_desktop_image

        # 没有快照或显示器布局已经变化时回退几何预览。
        if (
            desktop_image is None
            or self.record_desktop_snapshot_bounds != desktop_bounds
        ):
            self.record_desktop_photo = None
            return False

        # ------------------------------- 构造当前 Canvas 尺寸位图 -------------------------------

        # preview_size 与虚拟桌面保持相同比例，缩放后可直接使用预览坐标叠加选区。
        preview_width, preview_height = preview_size
        resized_image = desktop_image.resize(
            (preview_width, preview_height),
            Image.Resampling.BILINEAR,
        )

        # 整体压暗后的图像用于区分未被选中的桌面区域。
        dimmed_image = ImageEnhance.Brightness(resized_image).enhance(0.52)

        # selection_rectangle 使用 Canvas 坐标，先转换成缩放位图内部坐标。
        origin_x, origin_y = preview_origin
        selection_left, selection_top, selection_right, selection_bottom = (
            selection_rectangle
        )
        local_selection = (
            max(0, selection_left - origin_x),
            max(0, selection_top - origin_y),
            min(preview_width, selection_right - origin_x),
            min(preview_height, selection_bottom - origin_y),
        )

        selected_image: Image.Image | None = None

        try:
            # 有面积的选区从原亮度图像裁出，再覆盖到压暗背景的相同位置。
            if (
                local_selection[2] > local_selection[0]
                and local_selection[3] > local_selection[1]
            ):
                selected_image = resized_image.crop(local_selection)
                dimmed_image.paste(
                    selected_image,
                    (local_selection[0], local_selection[1]),
                )

            # PhotoImage 把最终预览像素复制到 Tk；实例字段负责维持其生命周期。
            photo = ImageTk.PhotoImage(
                dimmed_image,
                master=canvas,
            )
        finally:
            # Tk 完成像素复制后立即释放本轮缩放和裁剪产生的 Pillow 临时图像。
            if selected_image is not None:
                selected_image.close()
            dimmed_image.close()
            resized_image.close()

        # 发布新 Tk 图片强引用，旧图片在 Canvas 已清空后可由 Tcl/Python 回收。
        self.record_desktop_photo = photo

        # 图片左上角与虚拟桌面预览原点完全对齐。
        canvas.create_image(
            # x=origin_x 是缩放桌面在 Canvas 中的左边缘。
            origin_x,
            # y=origin_y 是缩放桌面在 Canvas 中的上边缘。
            origin_y,
            # anchor="nw" 让图片左上角精确落在预览原点。
            anchor="nw",
            # image 是本轮压暗背景并恢复选区亮度后的 Tk 图片。
            image=photo,
            # tags 让整个桌面预览可以在下一次重绘时统一清除。
            tags="desktop_preview",
        )

        return True

    def _release_record_desktop_snapshot(self: GuiRecorderDesktopApp) -> None:
        """释放录制页持有的 Pillow 桌面快照和 Tk 图片引用。"""

        # ------------------------------- 解除 Tk 图片引用 -------------------------------

        # Canvas 销毁后无需继续保留 Tcl 图片包装对象。
        self.record_desktop_photo = None

        # ------------------------------- 释放 Pillow 像素存储 -------------------------------

        # 局部引用保证实例状态先清空，再关闭可能占用数十 MiB 的桌面图像。
        desktop_image = self.record_desktop_image
        self.record_desktop_image = None
        self.record_desktop_snapshot_bounds = None

        if desktop_image is not None:
            desktop_image.close()

    def render_record_viewport(self: GuiRecorderDesktopApp) -> None:
        """把虚拟桌面、显示器布局和当前物理选区缩放绘制到预览 Canvas。"""

        # ------------------------------- 准备虚拟桌面缩放坐标 -------------------------------

        # canvas 是录制页右侧预览控件。
        canvas = self.record_canvas

        # 每次重绘清空旧显示器、选区和信息标签。
        canvas.delete("all")

        # 尚未完成布局时仍至少按 1x1 安全尺寸计算。
        width = max(1, canvas.winfo_width())
        height = max(1, canvas.winfo_height())

        canvas._layout_photo = None

        # 局部引用固定本次重绘使用的已提交物理截图边界，并让类型检查器完成 None 收窄。
        desktop_viewport_rect = self.desktop_viewport_rect

        # 没有选区或可用尺寸过小时只显示背景，不绘制不可读的缩放内容。
        if desktop_viewport_rect is None or width < 120 or height < 90:
            return
        if (hasattr(self, "record_target_caption") and
                getattr(self, "_previewed_rect", None) != desktop_viewport_rect):
            self._previewed_rect = desktop_viewport_rect
            self._remember_target_preview(check_capture_access(self._selected_viewport_geometry()))

        # virtual_screen_bounds 返回包含全部显示器的物理像素边界。
        desktop_left, desktop_top, desktop_right, desktop_bottom = (
            virtual_screen_bounds(self.root)
        )

        # 虚拟桌面总宽度用于计算统一缩放比例。
        desktop_width = desktop_right - desktop_left

        # 虚拟桌面总高度用于计算统一缩放比例。
        desktop_height = desktop_bottom - desktop_top

        # 预览四周保留 26 像素空白。
        padding = 26

        # available_width 是扣除左右 padding 后的绘制宽度。
        available_width = max(1, width - padding * 2)

        # available_height 是扣除上下 padding 后的绘制高度。
        available_height = max(1, height - padding * 2)

        # 等比例缩放同时保证整个虚拟桌面不超出横向或纵向可用范围。
        scale = min(
            available_width / desktop_width,
            available_height / desktop_height,
        )

        # preview_width 是缩放后的虚拟桌面宽度。
        preview_width = max(1, int(desktop_width * scale))

        # preview_height 是缩放后的虚拟桌面高度。
        preview_height = max(1, int(desktop_height * scale))

        # origin_x 让虚拟桌面预览在 Canvas 中水平居中。
        origin_x = (width - preview_width) // 2

        # origin_y 让虚拟桌面预览在 Canvas 中垂直居中。
        origin_y = (height - preview_height) // 2

        def preview_rectangle(
            rectangle: tuple[int, int, int, int],
        ) -> tuple[int, int, int, int]:
            """把一个物理桌面矩形转换为当前 Canvas 预览坐标。"""

            # ------------------------------- 解包物理坐标 -------------------------------

            # 桌面物理像素统一映射到同一缩放比例，负坐标显示器不会发生偏移。
            left, top, right, bottom = rectangle

            # ------------------------------- 返回预览坐标 -------------------------------

            # 先减去虚拟桌面原点，再应用统一 scale 并加上预览原点。
            return (
                origin_x + int((left - desktop_left) * scale),
                origin_y + int((top - desktop_top) * scale),
                origin_x + int((right - desktop_left) * scale),
                origin_y + int((bottom - desktop_top) * scale),
            )

        # 把最终录制选区转换为与桌面快照相同的 Canvas 坐标。
        selection_rectangle = preview_rectangle(desktop_viewport_rect)
        monitors = [preview_rectangle(bounds) for bounds in self.desktop_monitor_rectangles]
        bounds = desktop_left, desktop_top, desktop_right, desktop_bottom
        has_snapshot = self.record_desktop_image is not None and self.record_desktop_snapshot_bounds == bounds
        empty = not has_snapshot and desktop_viewport_rect == getattr(self, "_record_auto_rect", None)
        if empty:
            # Give the initial invitation its own graphic frame. The physical
            # rectangle used for recording and for the footer is never changed.
            pad_x, pad_y = max(22, int(width * .14)), max(16, int(height * .16))
            selection_rectangle = (pad_x, pad_y, width-pad_x, height-pad_y)
        art = _record_stage(width, height, () if empty or has_snapshot else monitors,
                            None if has_snapshot else selection_rectangle, empty=empty)
        canvas._layout_photo = ImageTk.PhotoImage(art, master=canvas)
        canvas.create_image(0, 0, image=canvas._layout_photo, anchor="nw", tags="desktop_preview")
        desktop_snapshot_drawn = self._draw_record_desktop_snapshot(
            canvas, desktop_bounds=bounds, preview_origin=(origin_x, origin_y),
            preview_size=(preview_width, preview_height), selection_rectangle=selection_rectangle,
        )
        if desktop_snapshot_drawn:
            for monitor in monitors:
                canvas.create_rectangle(*monitor, outline="#7483A8", tags="desktop_preview")
        elif not empty:
            for number, (left, top, right, bottom) in enumerate(monitors, 1):
                if right-left > 100 and bottom-top > 40:
                    canvas.create_text(left+16, top+14, text=f"显示器 {number}",
                                       anchor="nw", fill="#DAE6FF", font=(FONT, 10), tags="desktop_preview")
        x1, y1, x2, y2 = selection_rectangle
        selected_left, selected_top, right, bottom = desktop_viewport_rect
        dimensions = f"{right-selected_left} × {bottom-selected_top}"
        self.viewport_source_caption.configure(
            text="  桌面快照" if desktop_snapshot_drawn else ("  默认选区" if empty else "  显示器布局"))
        self.viewport_origin_caption.configure(text=f"{dimensions} px    ·    X {selected_left}   Y {selected_top}")
        edge = "#73E8DA" if not desktop_snapshot_drawn else "#6362FF"
        if desktop_snapshot_drawn:
            canvas.create_rectangle(x1,y1,x2,y2,outline=SURFACE,width=4,tags="desktop_preview")
        if not empty:
            canvas.create_rectangle(x1, y1, x2, y2, outline=edge, width=2, tags="desktop_preview")
        if x2-x1 > 40 and y2-y1 > 40:
            arm = min(24, (x2-x1)//5, (y2-y1)//5)
            for x, dx in ((x1, 1), (x2, -1)):
                for y, dy in ((y1, 1), (y2, -1)):
                    canvas.create_line(x+dx*arm, y, x, y, x, y+dy*arm,
                                       width=3, fill=edge, capstyle="round", tags="desktop_preview")
        if empty and width >= 240:
            large = height >= 224 and width >= 270
            cy = height//2 + (21 if large else -9)
            canvas.create_text(width//2, cy, text="选择录制区域", fill="#F7FAFF",
                               font=(FONT, -22 if large else -16, "bold"), tags="viewport_info")
            if height >= 120 and width >= 340:
                canvas.create_text(width//2, cy+32, text="点击此处取框，按 Enter 确认",
                                   fill="#BCD0F2", font=(FONT, -14), tags="viewport_info")
        elif not desktop_snapshot_drawn and x2-x1 >= 182 and y2-y1 >= 108:
            cx, cy = (x1+x2)//2, (y1+y2)//2
            canvas.create_text(cx, cy-10, text=dimensions, fill=SURFACE,
                               font=("Segoe UI", -22, "bold"), tags="viewport_info")
            canvas.create_text(cx, cy+15, text="当前选区", fill="#CAE8FF",
                               font=(FONT, -13), tags="viewport_info")

    def open_desktop_region_selector(self: GuiRecorderDesktopApp) -> None:
        """隐藏主窗口，并在完整虚拟桌面上打开透明可吸附选区层。"""

        # ------------------------------- 拒绝不允许的重入 -------------------------------

        # 录制运行中不能更改捕获坐标；新坐标只允许在下一次启动前提交。
        if self.recording_process is not None:
            self.status.set("录制进行中，停止后才能重新选择区域")
            return

        # 已存在透明选区层或正在等待桌面合成时忽略重复点击。
        if (
            self.desktop_selector is not None
            or self.desktop_selector_transition_after_id is not None
        ):
            return

        # ------------------------------- 冻结当前桌面状态 -------------------------------

        # 在隐藏主窗口前固化默认区域和原窗口状态，透明层关闭后按原样恢复。
        self.root.update_idletasks()

        # 先把可空实例字段固定为本次打开操作使用的局部矩形。
        initial_viewport_rectangle = self.desktop_viewport_rect

        # 尚无选区时先根据右侧预览生成默认物理矩形，并同步保存到应用状态。
        if initial_viewport_rectangle is None:
            initial_viewport_rectangle = self._default_desktop_viewport_rectangle()
            self.desktop_viewport_rect = initial_viewport_rectangle

        # desktop_bounds 是当前完整虚拟桌面物理像素边界。
        desktop_bounds = virtual_screen_bounds(self.root)

        # 每次打开都重新读取显示器布局，兼容运行期间插拔副屏或调整排列。
        self.desktop_monitor_rectangles = desktop_monitor_rectangles(self.root)

        # initial_rectangle 收紧到最新虚拟桌面边界。
        initial_rectangle = clamp_desktop_rectangle(
            initial_viewport_rectangle,
            desktop_bounds,
        )

        # 保存主窗口原始 normal/zoomed 状态，关闭透明层后恢复。
        self.desktop_selector_owner_state = str(self.root.state())

        # ------------------------------- 隐藏主窗口并让出事件循环 -------------------------------

        try:
            # 主窗口先隐藏，底层目标应用才能在下一次桌面合成时完整露出。
            self.root.withdraw()

            # update_idletasks 只处理 Tk 的窗口管理、布局和重绘等空闲任务，不进入完整事件循环。
            # 这里先把 withdraw 提交给 Windows；真正截图要等回到事件循环并完成 DWM 合成。
            self.root.update_idletasks()

            # after 让当前按钮回调先退出；桌面稳定后再枚举窗口并创建透明取框层。
            self.desktop_selector_transition_after_id = self.root.after(
                DESKTOP_COMPOSITION_SETTLE_DELAY_MS,
                lambda: self._open_desktop_region_selector_after_hide(
                    desktop_bounds,
                    initial_rectangle,
                ),
            )
        except Exception as exc:
            # 隐藏或登记延迟回调失败时恢复主窗口。
            self.desktop_selector_transition_after_id = None
            self._restore_after_desktop_region_selector()
            self.status.set(f"桌面取框启动失败：{exc}")
            messagebox.showerror("桌面取框失败", str(exc))

    def _open_desktop_region_selector_after_hide(
        self: GuiRecorderDesktopApp,
        desktop_bounds: tuple[int, int, int, int],
        initial_rectangle: tuple[int, int, int, int],
    ) -> None:
        """在主窗口隐藏帧完成合成后枚举窗口并创建透明取框层。"""

        # ------------------------------- 提交延迟回调 -------------------------------

        # 当前 after 已经开始执行，先清除句柄以允许失败后重新点击。
        self.desktop_selector_transition_after_id = None

        try:
            # after 已让 Tk 处理隐藏消息；DwmFlush 再等待 Windows 提交桌面合成。
            flush_windows_desktop_composition()

            # 收集当前可见顶层窗口边界，并排除录制器自身进程。
            window_rectangles = visible_window_snap_rectangles(
                desktop_bounds,
                excluded_process_id=os.getpid(),
            )

            # ------------------------------- 创建透明选区层 -------------------------------

            # selector 在所有显示器上创建透明覆盖层，并负责拖拽、缩放和边缘吸附。
            self.desktop_selector = DesktopRegionSelector(
                # self 提供 Tk 根窗口、按钮样式和完成回调宿主。
                self,
                # desktop_bounds 决定透明覆盖层使用的联合显示器物理范围。
                desktop_bounds=desktop_bounds,
                # initial_rectangle 是进入取框前已经提交的录制区域。
                initial_rectangle=initial_rectangle,
                # monitor_rectangles 提供显示器边缘吸附目标。
                monitor_rectangles=self.desktop_monitor_rectangles,
                # window_rectangles 提供可见应用窗口的整窗选择和吸附目标。
                window_rectangles=window_rectangles,
                # on_complete 在确认时接收矩形，在取消时接收 None。
                on_complete=self._desktop_region_selector_finished,
            )
        except Exception as exc:
            # 构造失败时清空可能存在的半初始化 selector 引用。
            self.desktop_selector = None

            # 恢复主窗口原状态。
            self._restore_after_desktop_region_selector()

            # 状态栏保存失败摘要。
            self.status.set(f"桌面取框启动失败：{exc}")

            # 对话框展示完整异常文本。
            messagebox.showerror("桌面取框失败", str(exc))

    def _desktop_region_selector_finished(
        self: GuiRecorderDesktopApp,
        rectangle: tuple[int, int, int, int] | None,
    ) -> None:
        """接收透明选区层结果，并在干净桌面截图完成后恢复主窗口。"""

        # ------------------------------- 释放 Selector 引用 -------------------------------

        # selector 已先销毁透明顶层；清空引用后恢复主窗口，避免重入时误判仍在取框。
        self.desktop_selector = None

        # ------------------------------- 提交有效选区 -------------------------------

        # selected_viewport_rectangle 保存本次确认并按虚拟桌面收紧后的非空选区。
        selected_viewport_rectangle: tuple[int, int, int, int] | None = None

        # None 表示用户取消，保留原录制区域。
        if rectangle is not None:
            # 提交前再次按当前虚拟桌面边界收紧。
            selected_viewport_rectangle = clamp_desktop_rectangle(
                rectangle,
                virtual_screen_bounds(self.root),
            )

            # 把已确认的非空选区发布到应用状态。
            self.desktop_viewport_rect = selected_viewport_rectangle
            self._record_auto_rect = None
            self._record_region_unavailable = False

        # ------------------------------- 取消选择并直接恢复 -------------------------------

        # 取消没有新的桌面预览需要发布，直接恢复旧选区和旧快照。
        if selected_viewport_rectangle is None:
            self._restore_after_desktop_region_selector()
            self.render_record_viewport()
            return

        # ------------------------------- 等待取框层退出桌面合成 -------------------------------

        # selector 的两个顶层窗口已经 destroy，但 DWM 可能仍保留上一帧；主窗口继续保持隐藏。
        desktop_bounds = virtual_screen_bounds(self.root)

        try:
            # 回到 Tk 事件循环后等待桌面稳定，再抓图，避免把工作台或透明选框写入预览。
            self.desktop_selector_transition_after_id = self.root.after(
                DESKTOP_COMPOSITION_SETTLE_DELAY_MS,
                lambda: self._capture_desktop_after_selector_close(
                    desktop_bounds,
                    selected_viewport_rectangle,
                ),
            )
        except Exception as exc:
            # 无法登记截图回调时仍要恢复主窗口，已确认的录制坐标继续有效。
            self.desktop_selector_transition_after_id = None
            self._restore_after_desktop_region_selector()
            self.render_record_viewport()
            self.status.set(f"录制区域已更新，但桌面预览刷新失败：{exc}")

    def _capture_desktop_after_selector_close(
        self: GuiRecorderDesktopApp,
        desktop_bounds: tuple[int, int, int, int],
        selected_viewport_rectangle: tuple[int, int, int, int],
    ) -> None:
        """在工作台与透明取框层都不参与合成时抓图，然后恢复主窗口。"""

        # ------------------------------- 完成本次过渡等待 -------------------------------

        # 当前 after 已经开始执行，清除句柄后允许下一次桌面取框。
        self.desktop_selector_transition_after_id = None

        # DwmFlush 等待取框层 destroy 对应的桌面帧完成提交。
        flush_windows_desktop_composition()

        # 此时主窗口从打开取框开始一直处于 withdraw，快照不会再包含工作台自身。
        preview_updated = self._capture_record_desktop_snapshot(desktop_bounds)

        # ------------------------------- 恢复并刷新主界面 -------------------------------

        # 快照已经脱离桌面合成后再恢复工作台，避免恢复动作进入本次截图。
        self._restore_after_desktop_region_selector()

        # 使用刚发布的桌面快照和已确认选区重绘录制区域。
        self.render_record_viewport()

        # 解包已经按虚拟桌面收紧的最终选区。
        left, top, right, bottom = selected_viewport_rectangle

        # 状态栏显示物理像素位置、尺寸和预览抓取降级状态。
        preview_status = "" if preview_updated else " | 桌面预览未刷新"
        self.status.set(
            f"录制区域已更新 | 左：{left} | 上：{top} | "
            f"尺寸：{right - left} × {bottom - top}{preview_status}"
        )

    def _restore_after_desktop_region_selector(self: GuiRecorderDesktopApp) -> None:
        """恢复透明桌面选区层打开前的主窗口状态和焦点。"""

        # ------------------------------- 恢复窗口可见性 -------------------------------

        # withdraw/deiconify 保留 normal geometry；最大化状态需要在恢复后显式重新应用。
        self.root.deiconify()

        # ------------------------------- 恢复最大化状态 -------------------------------

        # 只有原窗口处于 zoomed 时才重新申请最大化。
        if self.desktop_selector_owner_state == "zoomed":
            try:
                # Windows Tk 使用 zoomed 表示最大化窗口。
                self.root.state("zoomed")
            except tk.TclError:
                # 某些窗口管理器不支持 zoomed，保留已恢复的普通窗口。
                pass

        # ------------------------------- 恢复前景与键盘焦点 -------------------------------

        # 把工作台提升到其它普通窗口上方。
        self.root.lift()

        # 让后续键盘操作回到工作台。
        self.root.focus_force()

    def _selected_viewport_geometry(self: GuiRecorderDesktopApp) -> dict[str, int]:
        """返回录制子进程需要的 left/top/width/height 物理像素参数。"""

        # ------------------------------- 确保存在已提交选区 -------------------------------

        # 局部引用固定本次启动读取的选区，并让类型检查器完成 None 收窄。
        desktop_viewport_rect = self.desktop_viewport_rect

        # 录制启动只读取已提交的桌面物理像素矩形，不受主窗口移动、缩放或最大化影响。
        if desktop_viewport_rect is None:
            desktop_viewport_rect = self._default_desktop_viewport_rectangle()
            self.desktop_viewport_rect = desktop_viewport_rect

        # ------------------------------- 转换边界为尺寸 -------------------------------

        # desktop_viewport_rect 使用左闭右开边界坐标。
        left, top, right, bottom = desktop_viewport_rect

        # viewport 是录制 CLI 使用的左上角加宽高表示。
        viewport = {
            # left 可以在左侧副屏上为负数。
            "left": int(left),
            # top 可以在上方副屏上为负数。
            "top": int(top),
            # width 由右边界减左边界得到。
            "width": int(right - left),
            # height 由下边界减上边界得到。
            "height": int(bottom - top),
        }

        # ------------------------------- 校验最终尺寸 -------------------------------

        # 非正尺寸不能交给截图后端。
        if viewport["width"] <= 0 or viewport["height"] <= 0:
            raise ValueError("viewport width/height must be positive")

        # 返回强类型物理像素参数。
        return viewport
