"""录制页构建、子进程控制和桌面区域预览。"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import TYPE_CHECKING, Any, Mapping

from PIL import Image, ImageEnhance, ImageGrab, ImageTk

from guipilot.capture import load_recording_session

if TYPE_CHECKING:
    from .desktop_controller import GuiRecorderDesktopApp

from .constants import (
    DESKTOP_COMPOSITION_SETTLE_DELAY_MS,
    RECORD_VIEWPORT_RESIZE_DEBOUNCE_MS,
)
from .desktop_geometry import (
    clamp_desktop_rectangle,
    desktop_monitor_rectangles,
    flush_windows_desktop_composition,
    virtual_screen_bounds,
    visible_window_snap_rectangles,
    windows_exclude_window_from_capture,
    windows_process_is_admin,
)
from .desktop_selector import DesktopRegionSelector
from .processes import terminate_process_tree, write_recorder_control_command
from .recording_config import build_launch_config_from_values, build_record_session_argv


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

    def _build_record_tab(self: GuiRecorderDesktopApp) -> None:
        # ------------------------------- 页面双栏骨架 -------------------------------

        # root 是录制页的全尺寸背景容器，后续左栏和录制区域预览都放在其中。
        root = tk.Frame(
            # record_tab 是顶部导航为录制页预建的页面容器。
            self.record_tab,
            # 使用工作区浅灰底色，区分内部白色配置面板。
            background="#F4F7FB",
        )

        # root 同时填满录制页的水平和垂直可用空间。
        root.pack(fill="both", expand=True)

        # ------------------------------- 左侧录制配置栏 -------------------------------

        # 左栏固定宽度承载录制配置，右栏把剩余空间全部交给捕获区域编辑器。
        rail_shell, rail = self._rounded_container(
            # 左栏外壳直接放入录制页根容器。
            root,
            # 固定宽度防止窗口拉伸时字段和按钮被无意义放宽。
            width=328,
            # rail 内部使用白色表单背景。
            fill="#FFFFFF",
            # 圆角之外与页面背景保持一致。
            bg="#F4F7FB",
            # 14 像素圆角匹配工作台主面板视觉规格。
            radius=14,
            # 浅灰描边分隔配置栏与工作区。
            border="#D3DCE8",
            # 为圆角描边预留内部安全边距。
            pad=8,
        )

        # rail_shell 固定在左侧，只沿垂直方向填充页面。
        rail_shell.pack(side="left", fill="y", padx=(22, 25), pady=(26, 24))

        # 禁止 rail 根据子控件反向改变固定宽度。
        rail.pack_propagate(False)

        # rail_inner 把配置内容和固定主命令分开，二者直接使用左栏可用高度。
        rail_inner = tk.Frame(
            # rail 是圆角外壳中的真实内容容器。
            rail,
            # 内部保持纯白表单背景。
            background="#FFFFFF",
        )

        # rail_inner 填满左栏，并为标题、字段和主按钮留出统一内边距。
        rail_inner.pack(fill="both", expand=True, padx=23, pady=(20, 18))

        # ------------------------------- 固定底部主命令 -------------------------------

        # 主命令固定在左栏底部，窗口缩放不会改变它与配置字段的相对位置。
        self.start_button = self.record_button(
            # 按钮由 rail_inner 的底部布局管理。
            rail_inner,
            # 文本直接表达唯一主操作。
            "开始录制",
            # 点击后进入配置校验和录制子进程启动流程。
            self.start_recording,
            # primary=True 使用实心主色按钮。
            primary=True,
        )

        # 按钮固定在底部并横向铺满，ipady 增加可点击高度。
        self.start_button.pack(side="bottom", fill="x", pady=(12, 0), ipady=5)

        # ------------------------------- 可用高度内的配置表单 -------------------------------

        # 录制字段数量固定且能在窗口最小高度内完整展示，直接使用普通 Frame。
        # 不创建 Canvas/Scrollbar，也不拦截鼠标滚轮，放大窗口时不会出现空滚动轨或宽度错位。
        rail_content = tk.Frame(
            # 配置区与底部主命令共享 rail_inner。
            rail_inner,
            # 背景与左栏保持一致。
            background="#FFFFFF",
        )

        # 配置区占据主按钮上方的全部剩余空间。
        rail_content.pack(side="top", fill="both", expand=True)

        # config_title 是配置表单的局部标题。
        config_title = tk.Label(
            # 标题放在配置区首行。
            rail_content,
            # 标题明确当前左栏职责。
            text="录制配置",
            # 背景与表单一致，不产生独立色块。
            background="#FFFFFF",
            # 深色文字保证层级和可读性。
            foreground="#0F172A",
            # 13pt 字号高于字段标签、低于窗口标题。
            font=("Microsoft YaHei UI", 13),
        )

        # 标题左对齐，并与第一个字段保留 10 像素间隔。
        config_title.pack(anchor="w", pady=(0, 10))

        # ------------------------------- 输出目录 -------------------------------

        # 输出目录标签说明下一行输入框的用途。
        self._record_label(rail_content, "输出目录")

        # 输出目录输入框与 output_dir StringVar 双向绑定。
        self._record_entry(rail_content, self.output_dir).pack(fill="x")

        # choose_output_button 打开系统目录选择器，不直接启动录制。
        choose_output_button = self.record_button(
            # 按钮位于输出目录输入框下方。
            rail_content,
            # “选择”表示从文件系统选择目录。
            "选择",
            # choose_output_dir 负责弹窗并提交用户选择。
            self.choose_output_dir,
            # 目录选择属于次级命令，使用白底描边样式。
            primary=False,
        )

        # 选择按钮保持内容宽度并左对齐。
        choose_output_button.pack(
            anchor="w",
            pady=(8, 16),
            ipadx=22,
        )

        # ------------------------------- 输出覆盖策略 -------------------------------

        # 输出模式标签说明下面两个互斥按钮的共同语义。
        self._record_label(rail_content, "输出模式")

        # continue_mode_button 选择在现有会话目录后继续追加。
        self.continue_mode_button = self.record_button(
            # 按钮占据配置区完整宽度。
            rail_content,
            # 文本说明不会删除已有步骤。
            "续录当前目录",
            # 回调只修改模式状态，再由统一渲染函数刷新样式。
            lambda: self._set_output_mode("continue"),
            # 初始样式稍后由 _render_output_mode 根据 StringVar 修正。
            primary=True,
        )

        # 续录按钮与覆盖按钮之间保留 8 像素间隔。
        self.continue_mode_button.pack(fill="x", pady=(0, 8))

        # overwrite_mode_button 选择清空并从第 0 步重新录制。
        self.overwrite_mode_button = self.record_button(
            # 按钮与续录按钮使用相同父容器和宽度。
            rail_content,
            # 文本明确覆盖行为及起始 step。
            "覆盖并从 0 开始",
            # 回调通过同一状态入口切换为 overwrite。
            lambda: self._set_output_mode("overwrite"),
            # 构造时先使用次级样式，随后统一同步真实状态。
            primary=False,
        )

        # 覆盖按钮下方留出 16 像素，分隔系统提示词字段。
        self.overwrite_mode_button.pack(fill="x", pady=(0, 16))

        # 根据 output_mode 的初始值同步两个按钮的选中视觉状态。
        self._render_output_mode()

        # ------------------------------- 会话系统提示词 -------------------------------

        # 系统提示词定义模型在整个会话中的身份、环境和长期目标，不能替代标注页任务分段。
        self._record_label(rail_content, "系统提示词")

        # 续录时以当前输入覆盖同一 session 的旧值，因此一个会话始终只有一份系统提示词。
        self._record_entry(rail_content, self.system_prompt).pack(fill="x")

        # ------------------------------- 右侧捕获区域面板 -------------------------------

        # canvas_shell 提供右侧区域的圆角边框，canvas_panel 承载标题和预览。
        canvas_shell, canvas_panel = self._rounded_container(
            # 右侧面板与左栏并列放入页面根容器。
            root,
            # 面板内部使用浅蓝灰色突出桌面预览。
            fill="#E8EEF6",
            # 圆角之外继续使用页面背景色。
            bg="#F4F7FB",
            # 较小圆角使工具面板保持克制。
            radius=8,
            # 边框比内部背景略深，明确可用区域。
            border="#D6DEE9",
            # 为圆角边框预留 8 像素内边距。
            pad=8,
        )

        # 右侧面板占据左栏之外的全部剩余宽度和完整工作高度。
        canvas_shell.pack(
            # side="left" 让右侧面板紧接左栏横向排列。
            side="left",
            # fill="both" 允许面板同时填满可用宽高。
            fill="both",
            # expand=True 把页面剩余空间全部分配给捕获区域。
            expand=True,
            # padx 保留面板右侧页面边距。
            padx=(0, 22),
            # pady 与左栏使用相同的上下页面边距。
            pady=(26, 24),
        )

        # ------------------------------- 捕获区域标题栏 -------------------------------

        # viewport_header 固定承载区域名称和桌面取框命令。
        viewport_header = tk.Frame(
            # 标题栏放在右侧真实内容容器顶部。
            canvas_panel,
            # 背景与预览面板一致。
            background="#E8EEF6",
            # 固定高度防止按钮文本改变预览区纵向位置。
            height=52,
        )

        # 标题栏横向铺满，并与圆角边框保持统一间距。
        viewport_header.pack(fill="x", padx=14, pady=(10, 2))

        # 禁止标题栏根据按钮请求高度改变固定尺寸。
        viewport_header.pack_propagate(False)

        # viewport_title 标识右侧区域的编辑对象。
        viewport_title = tk.Label(
            # 标题放在标题栏左侧。
            viewport_header,
            # 文本保持简短，避免与右侧命令挤压。
            text="录制区域",
            # 背景融入标题栏。
            background="#E8EEF6",
            # 深色文字保证可扫描性。
            foreground="#0F172A",
            # 字号低于左栏主标题。
            font=("Microsoft YaHei UI", 11),
        )

        # 标题靠左放置，并与容器边缘保留 2 像素。
        viewport_title.pack(side="left", padx=(2, 0))

        # desktop_select_button 打开透明桌面选区层。
        self.desktop_select_button = self.record_button(
            # 按钮位于标题栏右侧。
            viewport_header,
            # 文本明确进入桌面级取框模式。
            "桌面取框",
            # 回调负责隐藏主窗口、枚举吸附目标并创建透明选择层。
            self.open_desktop_region_selector,
            # 这是右侧面板的主要编辑命令。
            primary=True,
        )

        # 按钮靠右放置，并增加水平和垂直点击面积。
        self.desktop_select_button.pack(side="right", ipadx=18, ipady=3)

        # ------------------------------- 桌面捕获区域预览 -------------------------------

        # Canvas 只显示最近一次取框时的桌面与最终捕获区域；真实编辑在透明桌面层完成。
        self.record_canvas = tk.Canvas(
            # Canvas 占据标题栏下方的右侧面板空间。
            canvas_panel,
            # 背景与面板一致，预览内容由 render_record_viewport 绘制。
            background="#E8EEF6",
            # 关闭默认焦点描边，避免出现不协调的黑色边框。
            highlightthickness=0,
            # 关闭 Canvas 自身边框。
            bd=0,
            # Canvas 只承担预览，不提供点击取框入口。
            cursor="arrow",
        )

        # Canvas 同时扩展到剩余水平和垂直空间。
        self.record_canvas.pack(fill="both", expand=True, padx=0, pady=0)

        # ------------------------------- 预览事件绑定 -------------------------------

        # Configure 在 Canvas 尺寸变化后重新计算桌面缩放比例和居中位置。
        self.record_canvas.bind("<Configure>", self._on_record_canvas_configure)

    def _set_output_mode(self: GuiRecorderDesktopApp, value: str) -> None:
        """提交录制目录写入模式，并刷新两个互斥按钮。"""

        # ------------------------------- 提交模式状态 -------------------------------

        # 先更新唯一 StringVar，再统一刷新两个互斥模式按钮。
        self.output_mode.set(value)

        # 根据新状态同步按钮配色。
        self._render_output_mode()

    def _render_output_mode(self: GuiRecorderDesktopApp) -> None:
        """根据 output_mode 刷新续录与覆盖按钮的选中外观。"""

        # ------------------------------- 确认按钮已经构造 -------------------------------

        # 页面构造早期按钮尚不存在时不执行视觉更新。
        if not hasattr(self, "continue_mode_button"):
            return

        # ------------------------------- 同步两个互斥按钮 -------------------------------

        # value 是业务模式值，button 是对应的自定义圆角按钮。
        for value, button in (
            ("continue", self.continue_mode_button),
            ("overwrite", self.overwrite_mode_button),
        ):
            # active 模式使用实心蓝底，另一模式保持白底描边。
            active = self.output_mode.get() == value

            # 一次配置完整更新当前按钮的背景、文字和轮廓颜色。
            button.configure(
                # background 是按钮常态填充色。
                background="#2176D2" if active else "#FFFFFF",
                # activebackground 是鼠标悬停和按压时的填充色。
                activebackground="#1D67B8" if active else "#F2F6FB",
                # foreground 是按钮常态文字颜色。
                foreground="#FFFFFF" if active else "#0F172A",
                # activeforeground 是按钮交互状态下的文字颜色。
                activeforeground="#FFFFFF" if active else "#0F172A",
                # highlightbackground 同步自定义按钮未聚焦时的轮廓色。
                highlightbackground="#2176D2" if active else "#CBD5E1",
                # highlightcolor 同步键盘聚焦时的轮廓色。
                highlightcolor="#2176D2" if active else "#CBD5E1",
            )

    def choose_output_dir(self: GuiRecorderDesktopApp) -> None:
        """打开系统目录选择器并更新录制输出目录。"""

        # ------------------------------- 打开目录选择器 -------------------------------

        # 目录选择器从当前输出目录的父目录打开，取消时保持原值。
        selected = filedialog.askdirectory(
            initialdir=str(Path(self.output_dir.get()).parent)
        )

        # ------------------------------- 提交用户选择 -------------------------------

        # 空字符串表示用户取消，不覆盖当前输入框内容。
        if selected:
            self.output_dir.set(selected)
            self._prefill_existing_system_prompt(Path(selected))

    def _prefill_existing_system_prompt(
        self: GuiRecorderDesktopApp,
        output_dir: Path,
    ) -> None:
        """输入框为空时读取续录会话已有的唯一 system prompt。"""

        # 用户已经输入新值或选择覆盖模式时，不用目录中的旧值反向覆盖当前表单。
        if (
            self.system_prompt.get().strip()
            or self.output_mode.get() != "continue"
            or not (output_dir / "session.json").is_file()
        ):
            return

        try:
            # 通过正式 loader 读取并校验 session，避免从损坏 JSON 中提取部分字段。
            session = load_recording_session(output_dir)
        except (OSError, ValueError):
            # 目录问题会在开始录制时完整报告；选择目录动作只负责尽力回填。
            return

        # 旧会话可能没有 system_prompt；这种情况下仍要求用户在录制页手工填写。
        session_metadata = session.get("session")
        if not isinstance(session_metadata, Mapping):
            return

        system_prompt = session_metadata.get("system_prompt")
        if isinstance(system_prompt, str) and system_prompt.strip():
            self.system_prompt.set(system_prompt.strip())

    def start_recording(self: GuiRecorderDesktopApp) -> None:
        """校验录制参数，隐藏主窗口并启动唯一录制子进程。"""

        # ------------------------------- 拒绝重复启动 -------------------------------

        # recording_process 在主线程 Popen 后立即存在，因此连续点击不会启动两个录制器。
        if self.recording_process is not None:
            # 状态栏明确说明当前操作没有启动新进程。
            self.status.set("录制进程已经在运行")
            return

        # ------------------------------- 校验录制配置 -------------------------------

        # 先刷新布局，保证默认桌面取框读取到最终 Canvas 尺寸和屏幕坐标。
        self.root.update_idletasks()

        try:
            # values 只包含录制页输入框的原始字符串值。
            values = self._record_values()

            # 输出目录用于生成本次录制独立的原子控制文件路径。
            output_dir = Path(values["output_dir"])

            # 控制文件与会话数据放在同一输出目录。
            values["control_file"] = str(output_dir / "recorder_control.json")

            # config 完成字符串解析、范围校验和路径规范化。
            config = build_launch_config_from_values(values)

            # viewport 是当前已提交的物理像素录制区域。
            viewport = self._selected_viewport_geometry()

            # argv 是交给录制模块子进程的完整命令行。
            argv = build_record_session_argv(config, viewport)
        except Exception as exc:
            # 所有配置解析错误都在启动任何窗口或子进程之前反馈。
            messagebox.showerror("配置错误", str(exc))
            return

        # ------------------------------- 检查受保护输入采集权限 -------------------------------

        # Windows 非管理员进程可能无法读取管理员游戏窗口的全局键鼠事件。
        if sys.platform == "win32" and not windows_process_is_admin():
            # 用户可以明确接受风险后继续录制普通桌面应用。
            keep_going = messagebox.askyesno(
                "权限提示",
                "当前客户端不是管理员权限。DNF 等受保护游戏可能无法采集键盘和鼠标按下事件。\n\n"
                "建议关闭客户端后，以管理员身份重新启动再录制。\n\n仍然继续录制吗？",
            )

            # 拒绝后保持所有页面状态和输入值不变。
            if not keep_going:
                self.status.set("已取消录制：受保护程序需要管理员权限")
                return

        # ------------------------------- 隐藏录制器并准备控制窗 -------------------------------

        # 截图子进程启动前必须先移走主窗口，否则快机器上的第一帧可能录入录制器自身界面。
        try:
            # 控制窗保留暂停、继续和保存关闭三个录制期命令。
            self.show_control_window(
                config.control_file,
                control_generation=config.control_generation,
                viewport=viewport,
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

        # 冻结当前输出目录，用户随后修改输入框不会影响完成回调。
        self.active_recording_output_dir = config.output_dir

        # 冻结当前控制文件路径。
        self.active_control_file = config.control_file

        # 冻结控制代次，旧控制文件不能操作下一次录制。
        self.active_control_generation = config.control_generation

        # 状态栏展示实际物理像素区域。
        self.status.set(
            f"正在录制 | 区域：({viewport['left']}, {viewport['top']}) "
            f"{viewport['width']} x {viewport['height']}"
        )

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

        # ------------------------------- 处理成功退出 -------------------------------

        # 退出码 0 表示录制器已经正常 flush 并提交会话数据。
        if return_code == 0:
            # 状态栏显示成功摘要。
            self.status.set("录制已保存")

            # 标注页默认指向刚完成的录制目录。
            self.session_dir.set(str(output_dir))

            # 立即加载会话，用户可以直接切到标注页审核。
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
            # 输出目录保留用户输入文本，由配置构造器转换为 Path。
            "output_dir": self.output_dir.get(),
            # system_prompt 是会话级唯一系统提示词；续录时覆盖 session.json 中的旧值。
            "system_prompt": self.system_prompt.get(),
            # overwrite 由互斥输出模式转换为布尔值。
            "overwrite": self.output_mode.get() == "overwrite",
        }

    def show_control_window(
        self: GuiRecorderDesktopApp,
        control_file: Path | None,
        *,
        control_generation: str,
        viewport: Mapping[str, int],
    ) -> None:
        """创建录制期间可置顶显示的暂停、继续和完成控制窗。"""

        # ------------------------------- 检查控制文件 -------------------------------

        # 没有控制文件时无法发送暂停、继续和完成命令，因此不创建无效控制窗。
        if control_file is None:
            return

        # ------------------------------- 创建轻量录制控制窗 -------------------------------

        # Toplevel 与主工作台共用同一 Tk 解释器，但拥有独立系统窗口。
        window = tk.Toplevel(self.root)

        # 设置系统标题栏文本。
        window.title("录制控制")

        # ------------------------------- 计算控制窗位置 -------------------------------

        # 优先放在捕获区域左/右侧；无法完全避开时仍依赖 Windows capture affinity 排除。
        control_width = 330
        control_height = 116

        # control_x/control_y 使用虚拟桌面物理像素坐标。
        control_x, control_y = self._control_window_position(
            viewport,
            width=control_width,
            height=control_height,
        )

        # geometry 同时固定控制窗尺寸和位置。
        window.geometry(f"{control_width}x{control_height}{control_x:+d}{control_y:+d}")

        # 控制窗始终位于目标应用上方，录制期间无需切回工作台。
        window.attributes("-topmost", True)

        # 点击系统关闭按钮等价于发送 finish，不能直接销毁唯一控制入口。
        window.protocol(
            "WM_DELETE_WINDOW",
            lambda: self._send_recorder_control_command(
                control_file, control_generation, "finish"
            ),
        )

        # ------------------------------- 创建状态文本 -------------------------------

        # control_status_label 显示当前运行、暂停、保存或控制失败状态。
        self.control_status_label = ttk.Label(
            window,
            text="录制进行中",
            padding=(10, 8),
        )

        # 状态文本贴控制窗左侧显示。
        self.control_status_label.pack(anchor="w")

        # ------------------------------- 创建命令按钮行 -------------------------------

        # row 横向承载三个等宽命令按钮。
        row = ttk.Frame(window, padding=(8, 4))

        # 按钮行占满控制窗宽度。
        row.pack(fill="x")

        # 暂停按钮发送当前 generation 的 pause 命令。
        self.control_pause_button = ttk.Button(
            # row 是三个录制控制命令共用的横向父容器。
            row,
            # text 是用户可见的暂停命令。
            text="暂停",
            command=lambda: self._send_recorder_control_command(
                # control_file 是录制子进程轮询的原子命令队列基名。
                control_file,
                # control_generation 防止旧控制窗命令进入新录制进程。
                control_generation,
                # pause 要求子进程提交当前队列后进入暂停状态。
                "pause",
            ),
            # Compact.TButton 与窄控制窗尺寸匹配。
            style="Compact.TButton",
        )

        # 三个按钮等权分配横向空间。
        self.control_pause_button.pack(side="left", expand=True, fill="x", padx=3)

        # 继续按钮发送 resume 命令，初始运行状态下保持禁用。
        self.control_resume_button = ttk.Button(
            # row 是三个录制控制命令共用的横向父容器。
            row,
            # text 是用户可见的恢复录制命令。
            text="继续",
            command=lambda: self._send_recorder_control_command(
                # control_file 是录制子进程轮询的原子命令队列基名。
                control_file,
                # control_generation 绑定创建该按钮时的录制任务。
                control_generation,
                # resume 要求暂停中的子进程重新采样输入。
                "resume",
            ),
            # Compact.TButton 与窄控制窗尺寸匹配。
            style="Compact.TButton",
            # 录制刚启动时尚未暂停，因此继续按钮不可点击。
            state="disabled",
        )

        # 继续按钮与其它按钮使用相同布局。
        self.control_resume_button.pack(side="left", expand=True, fill="x", padx=3)

        # 完成按钮发送 finish，录制器收到后 flush 数据并退出。
        self.control_finish_button = ttk.Button(
            # row 是三个录制控制命令共用的横向父容器。
            row,
            # text 明确该命令会先保存再关闭录制。
            text="保存并关闭",
            command=lambda: self._send_recorder_control_command(
                # control_file 是录制子进程轮询的原子命令队列基名。
                control_file,
                # control_generation 防止旧窗口结束后续新录制任务。
                control_generation,
                # finish 要求子进程提交全部帧并正常退出。
                "finish",
            ),
            # Compact.TButton 与窄控制窗尺寸匹配。
            style="Compact.TButton",
        )

        # 完成按钮占据最后一个等权位置。
        self.control_finish_button.pack(side="left", expand=True, fill="x", padx=3)

        # ------------------------------- 发布控制窗引用 -------------------------------

        # 所有子控件完成构造后再发布窗口引用，关闭流程不会观察到半初始化状态。
        self.control_window = window

        # ------------------------------- 排除录制捕获 -------------------------------

        # WDA_EXCLUDEFROMCAPTURE 可避免控制窗污染全屏或超宽捕获区域。
        if not windows_exclude_window_from_capture(window):
            # 排除能力无法确认时提醒用户把控制窗移到捕获区域外。
            self.status.set("录制中：系统未确认排除控制窗，请确保控制窗位于捕获区域外")

    def _control_window_position(
        self: GuiRecorderDesktopApp,
        viewport: Mapping[str, int],
        *,
        width: int,
        height: int,
    ) -> tuple[int, int]:
        """选择一个尽量不遮挡捕获区域的控制窗左上角坐标。"""

        # ------------------------------- 读取虚拟桌面边界 -------------------------------

        # Windows 优先使用系统虚拟屏幕坐标；Tk vroot 在部分多显示器缩放配置下只返回主屏。
        screen_left, screen_top, screen_right, screen_bottom = virtual_screen_bounds(
            self.root
        )

        # ------------------------------- 计算捕获区域边界 -------------------------------

        # viewport 使用左闭右开屏幕坐标。
        capture_left = int(viewport["left"])
        capture_top = int(viewport["top"])

        # 捕获区域右边界由 left + width 得到。
        capture_right = capture_left + int(viewport["width"])

        # 捕获区域下边界由 top + height 得到。
        capture_bottom = capture_top + int(viewport["height"])

        # 控制窗与捕获区域或屏幕边缘至少保留 12 像素间距。
        gap = 12

        # ------------------------------- 构造候选位置 -------------------------------

        # 候选顺序优先靠近捕获区域，随后尝试虚拟桌面四角。
        candidates = (
            # 捕获区域左侧。
            (capture_left - width - gap, capture_top),
            # 捕获区域右侧。
            (capture_right + gap, capture_top),
            # 捕获区域上方。
            (capture_left, capture_top - height - gap),
            # 捕获区域下方。
            (capture_left, capture_bottom + gap),
            # 虚拟桌面左上角。
            (screen_left + gap, screen_top + gap),
            # 虚拟桌面右上角。
            (screen_right - width - gap, screen_top + gap),
        )

        # ------------------------------- 选择首个合法候选 -------------------------------

        # x/y 是当前候选控制窗左上角。
        for x, y in candidates:
            # 控制窗必须完整落在虚拟桌面内。
            if (
                x < screen_left
                or y < screen_top
                or x + width > screen_right
                or y + height > screen_bottom
            ):
                continue

            # 只有与捕获区域不相交的候选才无需依赖系统排除属性。
            overlaps = not (
                x + width <= capture_left
                or x >= capture_right
                or y + height <= capture_top
                or y >= capture_bottom
            )

            # 首个不重叠候选直接返回。
            if not overlaps:
                return int(x), int(y)

        # ------------------------------- 回退桌面左上角 -------------------------------

        # 捕获覆盖整个虚拟桌面时没有区域外位置，回退左上角并依赖 WDA_EXCLUDEFROMCAPTURE。
        return screen_left + gap, screen_top + gap

    def _send_recorder_control_command(
        self: GuiRecorderDesktopApp,
        control_file: Path,
        control_generation: str,
        command: str,
    ) -> None:
        """原子写入一条录制控制命令，并同步控制窗的本地状态。"""

        # ------------------------------- 原子发布控制命令 -------------------------------

        # 每次点击生成独立原子命令文件，快速 pause/resume/finish 不会互相覆盖。
        try:
            # generation 防止旧控制窗命令进入下一次录制。
            write_recorder_control_command(
                control_file,
                command,
                control_generation=control_generation,
            )
        except Exception as exc:
            # 磁盘或权限错误时保持当前按钮状态，允许用户修复后重试，不能假装命令已经送达。
            self.status.set(f"录制控制命令发送失败：{exc}")

            # 控制窗存在时同步显示失败状态。
            if self.control_status_label is not None:
                self.control_status_label.configure(text="控制命令发送失败，请重试")
            return

        # ------------------------------- 同步控制窗状态 -------------------------------

        # pause 成功入队后禁止重复暂停，并允许继续。
        if command == "pause":
            self.control_status_label.configure(text="录制已暂停")
            self.control_pause_button.configure(state="disabled")
            self.control_resume_button.configure(state="normal")

        # resume 成功入队后恢复运行状态，并允许再次暂停。
        elif command == "resume":
            self.control_status_label.configure(text="录制进行中")
            self.control_pause_button.configure(state="normal")
            self.control_resume_button.configure(state="disabled")

        # 其它生产命令当前只有 finish。
        else:
            # finish 入队后禁止再追加控制动作，等待录制进程 flush 并关闭。
            self.control_status_label.configure(text="正在保存录制…")
            self.control_pause_button.configure(state="disabled")
            self.control_resume_button.configure(state="disabled")
            self.control_finish_button.configure(state="disabled")

    def close_control_window(self: GuiRecorderDesktopApp) -> None:
        """幂等销毁录制控制窗并清空全部子控件引用。"""

        # ------------------------------- 检查控制窗引用 -------------------------------

        # 控制窗不存在时保持幂等，录制启动失败和正常退出可共用此入口。
        if self.control_window is None:
            return

        # ------------------------------- 销毁 Tk 资源 -------------------------------

        try:
            # destroy 同时回收控制窗内部按钮和 Label 的 Tcl 资源。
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
        return clamp_desktop_rectangle(
            (left, top, left + width, top + height),
            virtual_screen_bounds(self.root),
        )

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

        # 先填充完整预览背景。
        canvas.create_rectangle(
            # x1=0 从 Canvas 左边缘开始。
            0,
            # y1=0 从 Canvas 上边缘开始。
            0,
            # x2=width 覆盖当前 Canvas 完整宽度。
            width,
            # y2=height 覆盖当前 Canvas 完整高度。
            height,
            # fill 是桌面预览外围的浅蓝灰背景。
            fill="#E8EEF6",
            # outline 为空，避免 Canvas 边缘出现额外描边。
            outline="",
        )

        # 局部引用固定本次重绘使用的已提交物理截图边界，并让类型检查器完成 None 收窄。
        desktop_viewport_rect = self.desktop_viewport_rect

        # 没有选区或可用尺寸过小时只显示背景，不绘制不可读的缩放内容。
        if desktop_viewport_rect is None or width < 120 or height < 90:
            return

        # virtual_screen_bounds 返回包含全部显示器的物理像素边界。
        desktop_left, desktop_top, desktop_right, desktop_bottom = (
            virtual_screen_bounds(self.root)
        )

        # 虚拟桌面总宽度用于计算统一缩放比例。
        desktop_width = desktop_right - desktop_left

        # 虚拟桌面总高度用于计算统一缩放比例。
        desktop_height = desktop_bottom - desktop_top

        # 预览四周保留 34 像素空白。
        padding = 34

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
        selection_left, selection_top, selection_right, selection_bottom = (
            selection_rectangle
        )

        # ------------------------------- 绘制显示器与最终选区 -------------------------------

        # 先绘制覆盖整个虚拟桌面的中性圆角底板。
        self._draw_round_rect(
            # canvas 是录制页右侧预览画布。
            canvas,
            # x1=origin_x 是缩放虚拟桌面左边缘。
            origin_x,
            # y1=origin_y 是缩放虚拟桌面上边缘。
            origin_y,
            # x2 是预览原点加缩放桌面宽度。
            origin_x + preview_width,
            # y2 是预览原点加缩放桌面高度。
            origin_y + preview_height,
            # radius=8 是桌面底板圆角半径。
            8,
            # fill 是尚无快照时的桌面占位底色。
            fill="#DCE5F0",
            # outline 区分虚拟桌面边界和面板背景。
            outline="#AEBED1",
            # tags 让桌面底板随预览统一重绘。
            tags="desktop_preview",
        )

        # 桌面快照存在时先绘制真实桌面，并突出显示最终选区。
        desktop_snapshot_drawn = self._draw_record_desktop_snapshot(
            # canvas 是右侧录制区域预览画布。
            canvas,
            # desktop_bounds 是快照覆盖的完整虚拟桌面物理边界。
            desktop_bounds=(
                desktop_left,
                desktop_top,
                desktop_right,
                desktop_bottom,
            ),
            # preview_origin 是虚拟桌面缩放图在 Canvas 中的左上角。
            preview_origin=(origin_x, origin_y),
            # preview_size 是保持桌面比例后的缩放图尺寸。
            preview_size=(preview_width, preview_height),
            # selection_rectangle 是最终录制区域对应的 Canvas 坐标。
            selection_rectangle=selection_rectangle,
        )

        # 每个真实显示器在统一虚拟桌面坐标中绘制一个独立矩形。
        for monitor_index, monitor_rectangle in enumerate(
            self.desktop_monitor_rectangles,
        ):
            # 把当前显示器物理边界转换为预览坐标。
            monitor_left, monitor_top, monitor_right, monitor_bottom = (
                preview_rectangle(monitor_rectangle)
            )

            # 显示器使用白色内容区和浅灰蓝边框。
            canvas.create_rectangle(
                # x1=monitor_left 是当前显示器预览左边缘。
                monitor_left,
                # y1=monitor_top 是当前显示器预览上边缘。
                monitor_top,
                # x2=monitor_right 是当前显示器预览右边缘。
                monitor_right,
                # y2=monitor_bottom 是当前显示器预览下边缘。
                monitor_bottom,
                # 有真实桌面图像时只画边界，不能用白色填充遮住截图。
                fill="" if desktop_snapshot_drawn else "#F8FAFC",
                # outline 用浅灰蓝描出显示器物理边界。
                outline="#B8C6D8",
                # width=1 保持多显示器分界轻量。
                width=1,
                # tags 让显示器边界随桌面预览统一重绘。
                tags="desktop_preview",
            )

            # 左上角编号帮助用户识别多显示器布局。
            canvas.create_text(
                # x 位于当前显示器左边缘内侧 10 像素。
                monitor_left + 10,
                # y 位于当前显示器上边缘内侧 9 像素。
                monitor_top + 9,
                # anchor="nw" 让编号从给定坐标向右下展开。
                anchor="nw",
                # text 使用从 1 开始的显示器序号。
                text=str(monitor_index + 1),
                # fill 使用弱化色，避免遮挡桌面内容。
                fill="#94A3B8",
                # font 使用紧凑字号。
                font=("Microsoft YaHei UI", 8),
                # tags 让编号随桌面预览统一重绘。
                tags="desktop_preview",
            )

        # 第一层白色粗轮廓保证选区在任意显示器背景上清晰可见。
        canvas.create_rectangle(
            # x1=selection_left 是最终录制区域预览左边缘。
            selection_left,
            # y1=selection_top 是最终录制区域预览上边缘。
            selection_top,
            # x2=selection_right 是最终录制区域预览右边缘。
            selection_right,
            # y2=selection_bottom 是最终录制区域预览下边缘。
            selection_bottom,
            # 无截图时使用浅蓝占位；有截图时保持选中区域原始像素可见。
            fill="" if desktop_snapshot_drawn else "#EAF3FF",
            # outline 是在任意桌面背景上都可见的白色外描边。
            outline="#FFFFFF",
            # width=4 让外描边包围后续蓝色精确边界。
            width=4,
            # tags 让选区外描边随桌面预览统一重绘。
            tags="desktop_preview",
        )

        # 第二层品牌蓝细轮廓精确标识最终边界。
        canvas.create_rectangle(
            # x1=selection_left 与实际录制区域左边缘一致。
            selection_left,
            # y1=selection_top 与实际录制区域上边缘一致。
            selection_top,
            # x2=selection_right 与实际录制区域右边缘一致。
            selection_right,
            # y2=selection_bottom 与实际录制区域下边缘一致。
            selection_bottom,
            # outline 是表示最终捕获边界的品牌蓝色。
            outline="#2176D2",
            # width=2 提供精确且不过度遮挡的边界。
            width=2,
            # tags 让选区内描边随桌面预览统一重绘。
            tags="desktop_preview",
        )

        # ------------------------------- 绘制物理坐标摘要 -------------------------------

        # 解包选区真实物理像素边界。
        selected_left, selected_top, selected_right, selected_bottom = (
            desktop_viewport_rect
        )

        # selected_width 是录制器实际截图宽度。
        selected_width = selected_right - selected_left

        # selected_height 是录制器实际截图高度。
        selected_height = selected_bottom - selected_top

        # info 同时显示尺寸和虚拟桌面左上角坐标。
        info = (
            f"{selected_width} × {selected_height}  "
            f"左 {selected_left}  上 {selected_top}"
        )

        # 信息条宽度根据文本估算，并限制在 220 至 390 像素。
        pill_width = min(390, max(220, len(info) * 9 + 28))

        # 信息条固定高度保证版式稳定。
        pill_height = 34

        # pill_x 优先位于选区左上角内部，同时收紧到虚拟桌面预览边界内。
        pill_x = max(
            origin_x + 10,
            min(
                selection_left + 10,
                origin_x + preview_width - pill_width - 10,
            ),
        )

        # pill_y 优先位于选区顶部下方，同时收紧到虚拟桌面预览边界内。
        pill_y = max(
            origin_y + 10,
            min(
                selection_top + 18,
                origin_y + preview_height - pill_height - 10,
            ),
        )

        # 绘制白底圆角信息条。
        self._draw_round_rect(
            # canvas 是录制页右侧预览画布。
            canvas,
            # x1=pill_x 是信息条左边缘。
            pill_x,
            # y1=pill_y 是信息条上边缘。
            pill_y,
            # x2 是左边缘加动态估算的信息条宽度。
            pill_x + pill_width,
            # y2 是上边缘加固定信息条高度。
            pill_y + pill_height,
            # radius=6 是紧凑信息条圆角半径。
            6,
            # fill 是确保文字可读的白色背景。
            fill="#FFFFFF",
            # outline 是信息条浅色边框。
            outline="#CBD5E1",
            # tags 允许单独识别坐标信息条。
            tags="viewport_info",
        )

        # 信息文本在圆角条内左对齐并垂直居中。
        canvas.create_text(
            # x 在信息条左边缘内缩 14 像素。
            pill_x + 14,
            # y 位于信息条垂直中心。
            pill_y + pill_height // 2,
            # anchor="w" 让文字从给定位置向右展开。
            anchor="w",
            # text 包含选区物理尺寸和左上角坐标。
            text=info,
            # fill 是信息条主文字颜色。
            fill="#111827",
            # font 指定信息条紧凑字体和字号。
            font=("Microsoft YaHei UI", 9),
        )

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
