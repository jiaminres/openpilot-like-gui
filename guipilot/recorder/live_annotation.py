"""录制期间的快捷意图、任务历史、单向时间轴和模态标注圆盘。"""

from __future__ import annotations

import json
import math
import os
import time
import tkinter as tk
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from guipilot.capture.session_recording import TASK_PRESET_COUNT, normalize_task_presets
from .intent_wheel import RadialAction, draw_wheel, pick, place, wheel_size
from .quick_tasks import DeckHeader, QuickTaskDeck, QuickTaskEditor, TaskTextField, quick_panel_bounds

from .constants import NEW_TASK_HOTKEY, RECORDER_ANNOTATION_HOTKEYS, TASK_COLORS
from .prompt_templates import DNF_TASK_PRESETS, TASK_PRESET_TEMPLATES
from .theme import ACCENT, ACCENT_HOVER, BORDER, INK, MUTED, SUBTLE, SURFACE, TEXT, TINT
from .aurora import set_panel_heading


from .desktop_geometry import (
    desktop_monitor_rectangles,
    virtual_screen_bounds,
    windows_exclude_window_from_capture,
)
from .desktop_widgets import (
    RoundedButton,
    RoundedDropdown,
    antialiased_rounded_rectangle_photo,
    widget_background,
)
from .live_annotation_hotkey import (
    WindowsGlobalHotkey,
    windows_activate_window,
    windows_cursor_position,
    windows_foreground_window,
    windows_set_cursor_position,
    windows_window_process_id,
)
from .live_annotation_state import (
    LiveAnnotationPreferences,
    LiveRecordingSessionReader,
    LiveRecordingSnapshot,
    LiveTaskSegment,
    format_live_duration,
    format_live_precise_duration,
    nearest_task_boundary_step,
    save_live_annotation_preferences,
    task_boundary_timestamp_ms,
)
from .recording_config import normalize_recorder_annotation_hotkey

# The recording strip stays visible above both bright apps and dark games.
_NIGHT = "#171D44"
_ICE = "#DCF8FD"
_LAGOON = "#057D86"
_MINT = "#DDF7F2"
_VIOLET = "#624AB5"


# 覆盖层轮询只读取新增 JSONL 和变化后的 session.json，不执行图像目录扫描。
LIVE_ANNOTATION_REFRESH_INTERVAL_MS = 180

_FOCUS_STATES = ("waiting", "recording", "auto_paused", "manual_paused", "closed")

# 右侧历史卡片纵向拖动时，每 18 个屏幕像素对应一秒时间位移。
HISTORY_BOUNDARY_DRAG_PIXELS_PER_SECOND = 18.0

# 录制覆盖层采用与设计稿一致的四个常用意图槽。
LIVE_INTENT_PRESET_COUNT = TASK_PRESET_COUNT

# 四块常驻窗口直接贴合捕获区域和相邻面板，不能露出桌面背景缝隙。
OVERLAY_PANEL_GAP = 0

# 设计稿使用固定顶部工具条、左右侧栏和浏览器式细时间轴。
TOP_BAR_HEIGHT = 58
QUICK_PANEL_WIDTH = 284
HISTORY_PANEL_WIDTH = 250
TIMELINE_PANEL_HEIGHT = 92


@dataclass(frozen=True, slots=True)
class LiveOverlayLayout:
    """保存实时标注四块常驻窗口及中央可操作区域的屏幕矩形。"""

    # 矩形统一使用 (x, y, width, height) 的虚拟桌面物理像素坐标。
    top_bar: tuple[int, int, int, int]
    quick_panel: tuple[int, int, int, int]
    history_panel: tuple[int, int, int, int]
    timeline_panel: tuple[int, int, int, int]

    # radial_bounds 是圆盘优先停留的中央捕获区域，不包含回退到捕获区内的常驻面板。
    radial_bounds: tuple[int, int, int, int]




class RoundedPanel(tk.Canvas):
    """提供固定高度圆角外壳，并把普通 Tk 控件放入内部内容区。"""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        height: int,
        fill: str,
        border: str,
        radius: int = 8,
        padding: int = 8,
    ) -> None:
        # ------------------------------- 保存绘制规格 -------------------------------

        # fill/border/radius 定义圆角卡片外观，padding 给内部原生控件留出安全边距。
        self.panel_fill = str(fill)
        self.panel_border = str(border)
        self.panel_radius = int(radius)
        self.panel_padding = int(padding)
        self.panel_background = widget_background(parent)

        # panel_photo 持有当前尺寸的抗锯齿圆角背景。
        self.panel_photo: ImageTk.PhotoImage | None = None

        # ------------------------------- 创建圆角 Canvas 外壳 -------------------------------

        # Canvas 背景沿用父容器，圆角之外的四角会自然融入页面底色。
        super().__init__(
            parent,
            height=max(1, int(height)),
            background=self.panel_background,
            highlightthickness=0,
            borderwidth=0,
        )

        # content 承载 Entry、Label 等原生控件；它缩进到圆角内部，不会遮住圆角轮廓。
        self.content = tk.Frame(
            self,
            background=self.panel_fill,
        )
        self.content_window_id = self.create_window(
            self.panel_padding,
            self.panel_padding,
            window=self.content,
            anchor="nw",
        )

        # Canvas 尺寸由 pack/grid 决定，每次变化后同步背景和内部内容区尺寸。
        self.bind("<Configure>", self._redraw)

    def _redraw(self, _event: tk.Event | None = None) -> None:
        """按当前实际尺寸重绘圆角背景并收紧内部内容区。"""

        # ------------------------------- 计算当前绘制范围 -------------------------------

        # winfo_width/height 在首次布局前可能为 1，因此全部约束为正数。
        width = max(1, int(self.winfo_width()))
        height = max(1, int(self.winfo_height()))

        # 旧背景在每次尺寸变化后完整替换，卡片只保留固定数量的 Canvas item。
        self.delete("panel_background")
        self.panel_photo = antialiased_rounded_rectangle_photo(
            self,
            width=width,
            height=height,
            radius=self.panel_radius,
            fill=self.panel_fill,
            outline=self.panel_border,
            background=self.panel_background,
        )
        self.create_image(
            0,
            0,
            image=self.panel_photo,
            anchor="nw",
            tags="panel_background",
        )
        self.tag_lower("panel_background")

        # ------------------------------- 同步内部内容区 -------------------------------

        # 内容区宽高扣除两侧 padding，避免原生子控件覆盖圆角和边框。
        self.itemconfigure(
            self.content_window_id,
            width=max(1, width - self.panel_padding * 2),
            height=max(1, height - self.panel_padding * 2),
        )


class HistoryCardActions(tk.Canvas):
    """在历史卡片右侧绘制编辑铅笔和边界拖动柄。"""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        on_edit: Callable[[], None],
        on_drag_start: Callable[[tk.Event], None] | None,
        on_drag: Callable[[tk.Event], None],
        on_drag_finish: Callable[[tk.Event], None],
    ) -> None:
        # ------------------------------- 保存交互回调 -------------------------------

        self.on_edit = on_edit
        self.on_drag_start = on_drag_start
        self.on_drag = on_drag
        self.on_drag_finish = on_drag_finish
        self.dragging = False

        # ------------------------------- 创建图标 Canvas -------------------------------

        super().__init__(
            parent,
            width=28,
            height=52,
            background=widget_background(parent),
            highlightthickness=0,
            borderwidth=0,
            cursor="hand2",
        )
        self.bind("<Configure>", self._redraw)
        self.bind("<Motion>", self._on_motion)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self._redraw()

    def _redraw(self, _event: tk.Event | None = None) -> None:
        """绘制无字符字体依赖的铅笔和六点排序柄。"""

        self.delete("all")
        self.create_line(8, 18, 18, 8, fill=MUTED, width=2)
        self.create_line(6, 20, 10, 19, fill=MUTED, width=2)
        if self.on_drag_start is None:
            return
        for offset_x in (-3, 3):
            for offset_y in (-5, 0, 5):
                self.create_oval(
                    14 + offset_x - 1,
                    39 + offset_y - 1,
                    14 + offset_x + 1,
                    39 + offset_y + 1,
                    fill="#94A3B8",
                    outline="",
                )

    def _on_motion(self, event: tk.Event) -> None:
        """下半区显示纵向拖动光标，上半区保持普通按钮光标。"""

        self.configure(cursor="sb_v_double_arrow" if self.on_drag_start and int(event.y) >= 27 else "hand2")

    def _on_press(self, event: tk.Event) -> None:
        """铅笔立即进入编辑；拖动柄则记录边界起点。"""

        if self.on_drag_start is None or int(event.y) < 27:
            self.on_edit()
            return
        self.dragging = True
        self.on_drag_start(event)

    def _on_drag(self, event: tk.Event) -> None:
        """只有从下半区开始的拖动才更新边界预览。"""

        if self.dragging:
            self.on_drag(event)

    def _on_release(self, event: tk.Event) -> None:
        """完成边界拖动并清理本控件的临时状态。"""

        if not self.dragging:
            return
        self.dragging = False
        self.on_drag_finish(event)




def calculate_live_overlay_layout(
    screen_bounds: tuple[int, int, int, int],
    capture_bounds: tuple[int, int, int, int],
) -> LiveOverlayLayout:
    """计算录制工具条、左右侧栏、细时间轴和中央圆盘区域。"""

    # ------------------------------- 规范屏幕与捕获范围 -------------------------------

    screen_left, screen_top, screen_right, screen_bottom = (
        int(value) for value in screen_bounds
    )
    capture_left, capture_top, capture_right, capture_bottom = (
        int(value) for value in capture_bounds
    )
    screen_width = max(1, screen_right - screen_left)
    screen_height = max(1, screen_bottom - screen_top)

    # 捕获矩形允许位于副屏负坐标，但所有常驻窗口必须留在联合虚拟桌面内。
    capture_left = max(screen_left, min(capture_left, screen_right - 1))
    capture_top = max(screen_top, min(capture_top, screen_bottom - 1))
    capture_right = max(capture_left + 1, min(capture_right, screen_right))
    capture_bottom = max(capture_top + 1, min(capture_bottom, screen_bottom))

    # 小屏幕按比例收窄侧栏；两栏总宽始终为中央区域保留至少一条面板间隙。
    maximum_side_width = max(
        1,
        (screen_width - OVERLAY_PANEL_GAP) // 2,
    )
    quick_width = min(
        QUICK_PANEL_WIDTH,
        max(210, screen_width // 6),
        maximum_side_width,
    )
    history_width = min(
        HISTORY_PANEL_WIDTH,
        max(210, screen_width // 7),
        maximum_side_width,
    )

    # ------------------------------- 放置左右常驻侧栏 -------------------------------

    # 左侧有空间时把快捷意图栏放在捕获区外，否则固定贴住虚拟桌面左缘。
    outside_quick_x = capture_left - OVERLAY_PANEL_GAP - quick_width
    quick_x = outside_quick_x if outside_quick_x >= screen_left else screen_left

    # 右侧历史栏采用对称策略，优先不遮挡目标应用。
    outside_history_x = capture_right + OVERLAY_PANEL_GAP
    history_x = (
        outside_history_x
        if outside_history_x + history_width <= screen_right
        else screen_right - history_width
    )
    history_x = max(screen_left, min(history_x, screen_right - history_width))

    # 极窄捕获区可能让两个“捕获区外侧”首选位置彼此相撞；此时固定贴住屏幕左右边。
    if quick_x + quick_width + OVERLAY_PANEL_GAP > history_x:
        quick_x = screen_left
        history_x = screen_right - history_width

    # ------------------------------- 放置顶部和底部横向窗口 -------------------------------

    # 极矮桌面按一半高度收紧横向面板，保证顶部条与时间轴仍不会互相覆盖。
    maximum_horizontal_height = max(
        1,
        (screen_height - OVERLAY_PANEL_GAP) // 2,
    )
    top_height = min(TOP_BAR_HEIGHT, maximum_horizontal_height)
    outside_top_y = capture_top - OVERLAY_PANEL_GAP - top_height
    top_y = outside_top_y if outside_top_y >= screen_top else screen_top

    timeline_height = min(TIMELINE_PANEL_HEIGHT, maximum_horizontal_height)
    outside_timeline_y = capture_bottom + OVERLAY_PANEL_GAP
    timeline_y = (
        outside_timeline_y
        if outside_timeline_y + timeline_height <= screen_bottom
        else screen_bottom - timeline_height
    )
    timeline_y = max(screen_top, min(timeline_y, screen_bottom - timeline_height))

    # 极短捕获区可能让“上方首选位置”和“底部回退位置”相撞；此时统一贴住屏幕上下边。
    horizontal_panels_overlap = not (
        top_y + top_height + OVERLAY_PANEL_GAP <= timeline_y
        or timeline_y + timeline_height + OVERLAY_PANEL_GAP <= top_y
    )
    if horizontal_panels_overlap:
        top_y = screen_top
        timeline_y = screen_bottom - timeline_height

    # Short game windows still need four slots and their inline editor.
    # Borrow spare desktop above/below the selection, never change capture bounds.
    minimum_side = min(480, max(0, screen_height - top_height - timeline_height))
    missing = minimum_side - (timeline_y - top_y - top_height)
    if missing > 0:
        move_up = min(top_y - screen_top, (missing + 1) // 2)
        move_down = min(screen_bottom - timeline_y - timeline_height, missing - move_up)
        top_y = max(screen_top, top_y - (missing - move_down))
        timeline_y += move_down

    # 顶部和底部都横跨左右侧栏与捕获区，形成设计稿中的完整工作台边界。
    layout_left = max(screen_left, min(quick_x, capture_left))
    layout_right = min(
        screen_right,
        max(history_x + history_width, capture_right),
    )
    layout_width = max(1, layout_right - layout_left)

    # ------------------------------- 收紧侧栏可用高度 -------------------------------

    side_top = capture_top
    side_bottom = capture_bottom

    # 横向窗口回退到捕获区时，侧栏从其下方或上方开始，四块窗口不会互相覆盖。
    if top_y < capture_bottom and top_y + top_height > capture_top:
        side_top = max(side_top, top_y + top_height + OVERLAY_PANEL_GAP)
    if timeline_y < capture_bottom and timeline_y + timeline_height > capture_top:
        side_bottom = min(side_bottom, timeline_y - OVERLAY_PANEL_GAP)

    # 捕获区过矮或紧贴横向面板时，侧栏改用顶部条与时间轴之间的完整可用高度。
    # 先保留首选窄缝；空间不足时允许侧栏紧贴横向面板，但仍不得与其像素区域重叠。
    middle_top = min(screen_bottom, top_y + top_height)
    middle_bottom = max(screen_top, timeline_y)
    if side_bottom - side_top < min(minimum_side, middle_bottom - middle_top):
        side_top = middle_top
        side_bottom = middle_bottom
    side_height = max(1, side_bottom - side_top)

    # ------------------------------- 计算中央圆盘区域 -------------------------------

    radial_left = capture_left
    radial_right = capture_right
    if quick_x < capture_right and quick_x + quick_width > capture_left:
        radial_left = max(
            radial_left,
            quick_x + quick_width + OVERLAY_PANEL_GAP,
        )
    if history_x < capture_right and history_x + history_width > capture_left:
        radial_right = min(radial_right, history_x - OVERLAY_PANEL_GAP)

    radial_top = max(side_top, capture_top)
    radial_bottom = min(side_bottom, capture_bottom)
    if radial_right <= radial_left:
        # 极窄捕获区仍保留至少一个有效坐标，圆盘窗口后续会按虚拟桌面裁剪。
        radial_left = capture_left
        radial_right = capture_right
    if radial_bottom <= radial_top:
        radial_top = capture_top
        radial_bottom = capture_bottom

    # ------------------------------- 发布不可变布局 -------------------------------

    return LiveOverlayLayout(
        top_bar=(layout_left, top_y, layout_width, top_height),
        quick_panel=(quick_x, side_top, quick_width, side_height),
        history_panel=(history_x, side_top, history_width, side_height),
        timeline_panel=(
            layout_left,
            timeline_y,
            layout_width,
            timeline_height,
        ),
        radial_bounds=(
            radial_left,
            radial_top,
            max(1, radial_right - radial_left),
            max(1, radial_bottom - radial_top),
        ),
    )


class LiveRecordingOverlay:
    """组合录制期多窗口 UI，并把所有持久化操作发送给录制子进程。"""

    def __init__(
        self,
        root: tk.Misc,
        *,
        session_dir: str | Path,
        viewport: Mapping[str, int],
        annotation_hotkey: str,
        replacing_existing_session: bool,
        send_command: Callable[[str, Mapping[str, object] | None], bool],
        post_ui_callback: Callable[[Callable[[], None]], None],
        on_hotkey_changed: Callable[[str], None],
        show_in_screenshots: bool = False,
        control_file: Path | None = None,
        control_generation: str | None = None,
        record_target: tuple[int, int] | None = None,
        target_name: str = "",
    ) -> None:
        # ------------------------------- 保存宿主与协议回调 -------------------------------

        # root 是工作台唯一 Tk 解释器；主窗口 withdraw 后这些 Toplevel 仍可独立显示。
        self.root = root

        # session_dir 同时提供实时 session.json、steps.jsonl 和任务起始帧。
        self.session_dir = Path(session_dir)
        self._record_target = record_target
        self._target_name = target_name
        self._focus_path = (Path(str(control_file) + ".focus.json")
                            if record_target and control_file and control_generation else None)
        self._fixed_region = control_file is not None and not record_target
        self._focus_generation = control_generation
        self._focus_state = "waiting" if self._focus_path else "recording"
        self._focus_reason = ""
        self._pending_manual: bool | None = None
        self._auto_resumed_until = 0.0
        self._has_recorded = False
        self._annotation_available = None

        # send_command 只写原子控制文件；覆盖层不直接修改录制中的元数据。
        self.send_command = send_command

        # post_ui_callback 把 Win32 热键线程通知转回 Tk 主线程。
        self.post_ui_callback = post_ui_callback

        # on_hotkey_changed 同步主录制页 StringVar，下一次启动沿用本次设置。
        self.on_hotkey_changed = on_hotkey_changed

        # show_in_screenshots 只关闭 Windows Display Affinity 排除，便于用截图工具反馈浮层样式。
        self.show_in_screenshots = bool(show_in_screenshots)

        # replacing_existing_session 要求实时 Reader 跳过目录中尚未被子进程删除的旧会话。
        self.replacing_existing_session = bool(replacing_existing_session)

        # ------------------------------- 规范捕获矩形与热键 -------------------------------

        # capture_left 是录制区域左边界在虚拟桌面物理像素坐标系中的 X 坐标。
        self.capture_left = int(viewport["left"])

        # capture_top 是录制区域上边界在虚拟桌面物理像素坐标系中的 Y 坐标。
        self.capture_top = int(viewport["top"])

        # capture_width 是录制区域的物理像素宽度。
        self.capture_width = int(viewport["width"])

        # capture_height 是录制区域的物理像素高度。
        self.capture_height = int(viewport["height"])

        # capture_right 由左边界与宽度推导，使用与 Tk geometry 一致的右侧边界坐标。
        self.capture_right = self.capture_left + self.capture_width

        # capture_bottom 由上边界与高度推导，使用与 Tk geometry 一致的下侧边界坐标。
        self.capture_bottom = self.capture_top + self.capture_height

        # layout 固定顶部栏、左右侧栏、底部时间轴和圆盘可用区域的屏幕位置。
        self.layout = calculate_live_overlay_layout(
            # virtual_screen_bounds 覆盖全部显示器联合形成的物理像素矩形。
            virtual_screen_bounds(self.root),
            # 第二个矩形是当前录制区域，格式为 (left, top, right, bottom)。
            (
                self.capture_left,
                self.capture_top,
                self.capture_right,
                self.capture_bottom,
            ),
        )

        # annotation_hotkey 规范成项目允许的 F1-F12 文本，供全局热键线程注册。
        self.annotation_hotkey = normalize_recorder_annotation_hotkey(annotation_hotkey)

        # ------------------------------- 初始化实时数据模型 -------------------------------

        # reader 增量读取 session.json 与 steps.jsonl；覆盖模式先等待新的 session_id 发布。
        self.reader = LiveRecordingSessionReader(
            self.session_dir,
            wait_for_session_replacement=self.replacing_existing_session,
        )

        # snapshot 保存最近一次完整读取的不可变时间轴；首帧提交前允许为 None。
        self.snapshot: LiveRecordingSnapshot | None = None

        # visible_clock_base_ms 是 anchor 时刻已经显示的会话时长；它不会因长时间没有输入 Step 而回退。
        self.visible_clock_base_ms = 0

        # visible_clock_anchor_perf 是可见时钟最近一次启动或冻结的单调时钟位置。
        self.visible_clock_anchor_perf = time.perf_counter()

        # paused=True 时可见时钟固定在 visible_clock_base_ms，恢复后再从新 anchor 继续增长。
        self.paused = self._focus_state == "waiting"
        self.finishing = False
        # 圆盘仅扣除标注耗时，不是会切断录制段的手动暂停。
        self._wheel_started_ns: int | None = None
        self._wheel_clock_error = ""
        self._context_only = False
        self._pending_wheel_task: tuple[int, str] | None = None

        # ------------------------------- 初始化窗口与控件引用 -------------------------------

        # top_window 是跨录制区域顶部显示状态、时长和生命周期命令的工具条。
        self.top_window: tk.Toplevel | None = None

        # quick_window 是录制区域左侧的四项快捷意图面板。
        self.quick_window: tk.Toplevel | None = None

        # history_window 是录制区域右侧的任务段历史与内联编辑面板。
        self.history_window: tk.Toplevel | None = None

        # timeline_window 是录制区域底部只向前增长的任务段时间轴。
        self.timeline_window: tk.Toplevel | None = None

        # radial_window 是鼠标或全局热键打开的模态标注圆盘及其即时意图编辑器。
        self.radial_window: tk.Toplevel | None = None

        # settings_window 是修改全局标注热键时临时打开的设置窗。
        self.settings_window: tk.Toplevel | None = None

        # status_label 显示捕获状态、暂停状态或最近一次命令错误。
        self.status_label: tk.Label | None = None
        self._stage_text: tk.Label | None = None
        self._stage_dot: tk.Label | None = None

        # elapsed_label 显示独立可见时钟计算出的当前录制时长。
        self.elapsed_label: tk.Label | None = None

        # hotkey_button 显示当前圆盘快捷键，并提供打开快捷键设置的入口。
        self.hotkey_button: RoundedButton | None = None

        # pause_button 向录制子进程发布暂停命令。
        self.pause_button: RoundedButton | None = None

        # resume_button 向录制子进程发布恢复命令。
        self.resume_button: RoundedButton | None = None

        # finish_button 发布保存并结束命令，之后等待子进程排空写入队列。
        self.finish_button: RoundedButton | None = None

        self.quick_deck: QuickTaskDeck | None = None
        self.quick_rows = ()
        self.quick_editor_frame: QuickTaskEditor | None = None
        self.quick_editor_entry: tk.Text | None = None

        self.quick_header: DeckHeader | None = None

        # history_canvas 提供右侧任务历史的纵向滚动视口。
        self.history_canvas: tk.Canvas | None = None

        # history_content 承载实际任务卡片，由 Canvas 的内嵌窗口显示。
        self.history_content: tk.Frame | None = None

        # history_content_window_id 是 Canvas 内嵌 Frame 的 item ID，宽度变化时据此同步尺寸。
        self.history_content_window_id: int | None = None

        # timeline_canvas 绘制时间刻度、任务段、当前时刻和可拖动边界。
        self.timeline_canvas: tk.Canvas | None = None

        # timeline_clock_label 显示带毫秒的当前录制逻辑时间。
        self.timeline_clock_label: tk.Label | None = None

        # timeline_total_label 显示便于快速阅读的总录制时长。
        self.timeline_total_label: tk.Label | None = None

        # ------------------------------- 初始化 Tk 定时刷新状态 -------------------------------

        # refresh_after_id 保存增量会话刷新任务的 Tk after 句柄，关闭时据此取消。
        self.refresh_after_id: str | None = None

        # ------------------------------- 初始化圆盘渲染与选择状态 -------------------------------

        # radial_canvas 绘制抗锯齿圆盘背景、扇区文本与当前高亮边框。
        self.radial_canvas: tk.Canvas | None = None

        # radial_background_photo 保留圆盘位图的强引用，防止 Tk PhotoImage 被 Python 回收。
        self.radial_background_photo: ImageTk.PhotoImage | None = None

        # radial_actions 按顺时针顺序保存本次圆盘各扇区对应的业务动作。
        self.radial_actions: tuple[RadialAction, ...] = ()

        # radial_selected_index 是当前鼠标或方向键选中的扇区下标；中心死区为 None。
        self.radial_selected_index: int | None = None

        # radial_center_screen 是圆盘中心在虚拟桌面物理像素坐标系中的位置。
        self.radial_center_screen: tuple[int, int] = (0, 0)

        # radial_center_canvas 是同一圆心转换到 radial_canvas 局部坐标系后的值。
        self.radial_center_canvas: tuple[int, int] = (0, 0)

        # radial_intent_entry 是“立即编写意图”动作展开后接收完整任务意图的输入框。
        self.radial_intent_entry: tk.Text | None = None

        # radial_intent_error_label 在即时意图为空时显示就地校验错误，不弹出遮挡式消息框。
        self.radial_intent_error_label: tk.Label | None = None

        # ------------------------------- 初始化外部窗口恢复状态 -------------------------------

        # last_external_foreground_window 记录最近获得焦点的非录制器窗口，供鼠标入口恢复目标应用。
        self.last_external_foreground_window: int | None = None

        # radial_restore_foreground_window 冻结本次打开前的目标 HWND，关闭圆盘后原样激活。
        self.radial_restore_foreground_window: int | None = None

        # 打开瞬间只保存一次；切换任务、重复 F8、编辑均不能改写 Esc 恢复点。
        self.radial_restore_cursor_position: tuple[int, int] | None = None

        # ------------------------------- 初始化意图编辑与渲染缓存 -------------------------------

        # editing_task_id 标识右侧历史中当前打开内联文本编辑器的任务段。
        self.editing_task_id: str | None = None

        # quick_edit_index 标识左侧正在编辑的快捷意图槽；未编辑时为 None。
        self.quick_edit_index: int | None = None

        # quick_display_presets 是补齐空槽后实际交给四行控件显示的稳定列表。
        self.quick_display_presets: tuple[str, ...] = ()

        # pending_intent_presets 保存已发送但尚未出现在 session 快照中的乐观更新。
        self.pending_intent_presets: tuple[str, ...] | None = None
        self.quick_template_picker: RoundedDropdown | None = None
        self.quick_preset_notice: tk.Label | None = None
        self._saved_preset_notice = ("", False)
        self._preset_sent_at: float | None = None

        # history_signature 避免 Step 与任务元数据均未变化时重复销毁并创建全部历史卡片。
        self.history_signature: tuple[object, ...] = ()
        self._history_cards = {}
        self._history_latest_id = None

        # thumbnail_photos 按任务 ID 缓存源路径与 PhotoImage，同时维持 Tk 图像强引用。
        self.thumbnail_photos: dict[str, tuple[Path, ImageTk.PhotoImage]] = {}

        # windows_capture_excluded 表示生产模式创建的所有浮层都已成功排除在屏幕捕获之外。
        # 调试截图模式不会请求排除，此字段保持 True，但状态提示会由 show_in_screenshots 跳过。
        self.windows_capture_excluded = True

        # ------------------------------- 初始化底部时间轴拖动状态 -------------------------------

        # Timeline 拖动只保存一个活动边界，release 后通过子进程协议提交。
        self.timeline_drag_payload: tuple[str | None, str | None] | None = None

        # timeline_drag_guide_id 是拖动期间蓝色预览竖线的 Canvas item ID。
        self.timeline_drag_guide_id: int | None = None

        # timeline_boundary_payloads 把 Canvas 标签映射到边界左右相邻的任务 ID。
        self.timeline_boundary_payloads: dict[
            str,
            tuple[str | None, str | None],
        ] = {}

        # timeline_live_end_ms 是最近一轮绘制使用的录制末端，拖动坐标换算必须沿用该值。
        self.timeline_live_end_ms = 0

        # timeline_scale_end_ms 是当前整段适配的时间终点；横坐标始终落在可见 Canvas 内。
        self.timeline_scale_end_ms = 1_000

        # timeline_left_padding 为首尾刻度文字和边界点击区域保留水平内边距。
        self.timeline_left_padding = 10

        # timeline_right_edge 是当前 Canvas 中时间轨道的最右侧 X 坐标，首次布局前使用最小有效值。
        self.timeline_right_edge = 11

        # ------------------------------- 初始化右侧历史边界拖动状态 -------------------------------

        # history_drag_payload 保存右侧卡片边界拖动的起点和相邻任务 ID。
        self.history_drag_payload: tuple[int, int, str | None, str | None] | None = None

        # ------------------------------- 初始化全局热键生命周期 -------------------------------

        # global_hotkey 持有 Windows 消息线程及注册句柄，close 时必须显式停止。
        self.global_hotkey: WindowsGlobalHotkey | None = None
        self.segment_hotkey: WindowsGlobalHotkey | None = None
        self.segment_hotkey_error = ""

        # hotkey_registration_error 保存最近一次注册失败说明，空字符串表示热键可用。
        self.hotkey_registration_error = ""

        # closed 使 close 和延迟 Tk 回调具备幂等退出条件。
        self.closed = False

    def start(self) -> LiveRecordingOverlay:
        """创建全部覆盖层窗口、注册热键并启动增量刷新。"""

        # ------------------------------- 冻结启动前目标窗口 -------------------------------

        # 常驻 Toplevel 创建前记录游戏或目标应用；之后从控制栏打开圆盘也能恢复到该窗口。
        self._remember_external_foreground_window()

        # ------------------------------- 构建四块常驻控制面 -------------------------------

        self._build_top_bar()
        self._build_quick_panel()
        self._build_history_panel()
        self._build_timeline_panel()

        # ------------------------------- 注册全局标注热键 -------------------------------

        if self._focus_path is None:
            self._replace_global_hotkey(self.annotation_hotkey)
            self._register_segment_hotkey()
        else:
            self._sync_capture_controls()

        # ------------------------------- 启动实时刷新 -------------------------------

        self._refresh()
        return self

    def close(self) -> None:
        """幂等停止热键和 Tk 定时器，并销毁全部录制期窗口。"""

        # ------------------------------- 拒绝重复关闭 -------------------------------

        if self.closed:
            return
        self.closed = True

        # ------------------------------- 取消 Tk 定时任务 -------------------------------

        if self.refresh_after_id is not None:
            try:
                self.root.after_cancel(self.refresh_after_id)
            except Exception:
                pass

        self.refresh_after_id = None

        # 正在标注时关闭录制覆盖层，也要先释放 Tk grab 并恢复此前目标窗口和光标。
        self._close_radial()

        # ------------------------------- 注销全局热键 -------------------------------

        self._release_hotkey()

        # ------------------------------- 销毁全部 Toplevel -------------------------------

        for window in (
            self.settings_window,
            self.timeline_window,
            self.history_window,
            self.quick_window,
            self.top_window,
        ):
            if window is None:
                continue
            try:
                window.destroy()
            except Exception:
                pass

        self.settings_window = None
        self.timeline_window = None
        self.history_window = None
        self.quick_window = None
        self.top_window = None

        # PhotoImage 只能在对应 Tk 解释器存活期间持有；窗口销毁后立即释放缓存。
        self.thumbnail_photos.clear()

    # ------------------------------- 常驻窗口构造 -------------------------------

    def _send_lifecycle_command(self, command: str) -> None:
        """发布一个不携带业务数据的录制生命周期命令。"""

        if self.closed or self.finishing:
            return
        if command == "resume" and self._focus_state != "manual_paused":
            return
        # RoundedButton 的 command 协议返回 None；控制文件是否写入由 send_command 自行报告状态。
        self.send_command(str(command), None)

    def _build_top_bar(self) -> None:
        """构建录制状态、暂停/继续、结束、快捷键和设置工具条。"""

        # ------------------------------- 创建并定位窗口 -------------------------------

        # window 是无标题、置顶的顶部浮层；生产模式下会尝试从录制截图中排除。
        window = self._create_overlay_window(background=_NIGHT)

        # top_x/top_y 使用虚拟桌面物理像素坐标，width/height 来自启动时固定计算的 Overlay 布局。
        top_x, top_y, top_width, top_height = self._top_bar_geometry()

        # Tk geometry 格式为 widthxheight+x+y；有符号坐标可以正确表示位于主屏左上方的副屏。
        window.geometry(f"{top_width}x{top_height}{top_x:+d}{top_y:+d}")

        # toolbar 使用固定高度，按钮状态变化不会推动窗口布局。
        toolbar = tk.Frame(
            # window 是工具条 Frame 的直接父窗口。
            window,
            # 白色背景与左右侧栏保持同一明亮视觉体系。
            background=_NIGHT,
            # 横向内边距防止首尾控件紧贴浮层边缘。
            padx=14,
            # 纵向内边距让 34px 按钮在固定工具条高度中居中。
            pady=8,
        )

        # fill="both" 与 expand=True 让 Frame 使用 Toplevel 的完整固定区域。
        toolbar.pack(fill="both", expand=True)

        # ------------------------------- 录制状态与计时 -------------------------------

        # 红色圆点是持续录制状态的第一视觉信号，不承担点击交互。
        recording_dot_label = tk.Label(
            # 状态圆点从工具条最左侧开始排列。
            toolbar,
            # 使用实心字符避免额外图片资源和缩放失真。
            text="●",
            # 红色前景表示当前正在录制。
            foreground="#FF929B",
            # 背景与工具条一致，避免原生 Label 出现色块。
            background=_NIGHT,
            # 较大粗体保证圆点在高 DPI 显示器上仍清晰。
            font=("Microsoft YaHei UI", 15, "bold"),
        )

        # side="left" 将后续状态文本和计时依次排在圆点右侧。
        recording_dot_label.pack(side="left")

        # “录制中”文本明确红点语义，并与时长共同构成左侧状态组。
        recording_state_label = tk.Label(
            # toolbar 是状态文字的布局父容器。
            toolbar,
            # 固定文本只表示运行中的录制生命周期。
            text="录制中",
            # 使用略深红色提高白底文字对比度。
            foreground="#FF929B",
            # 背景继承工具条视觉颜色。
            background=_NIGHT,
            # 11 号粗体与按钮文字形成清晰层级。
            font=("Microsoft YaHei UI", 11, "bold"),
        )

        # 左侧留 3px 与圆点分隔，右侧留 8px 接续计时。
        recording_state_label.pack(side="left", padx=(3, 8))
        self._stage_dot = recording_dot_label
        self._stage_text = recording_state_label

        # elapsed_label 后续由实时刷新循环更新，显示不会因没有输入 Step 而停止。
        self.elapsed_label = tk.Label(
            # 计时标签继续位于左侧状态组内。
            toolbar,
            # 首次刷新前使用零时长占位，避免工具条宽度变化。
            text="00:00",
            # 时长沿用录制状态深色。
            foreground=SURFACE,
            # 白色背景消除原生控件边界。
            background=_NIGHT,
            # 字体与状态文字一致；固定 width 会稳定按钮的起始位置。
            font=("Consolas", 12, "bold"),
            # width=8 同时容纳 MM:SS 与长录制使用的 HH:MM:SS。
            width=8,
            # 文本左对齐，位数变化时不会在状态组中左右跳动。
            anchor="w",
        )

        # 右侧 14px 间距把录制状态组与生命周期按钮分开。
        self.elapsed_label.pack(side="left", padx=(0, 14))

        # ------------------------------- 生命周期命令 -------------------------------

        # pause_button 只发布 pause；按钮状态由 send_command 成功后的 set_paused 统一更新。
        self.pause_button = self._toolbar_button(
            # toolbar 决定按钮处于顶部水平排列中。
            toolbar,
            # 按钮标题使用直接生命周期命令。
            text="暂停",
            # None 表示 pause 命令没有额外业务数据。
            command=lambda: self._send_lifecycle_command("pause"),
        )

        # 左右各 4px 保持三个生命周期按钮之间的固定间距。
        self.pause_button.pack(side="left", padx=4)

        # resume_button 与 pause_button 互斥，录制刚启动时不可继续。
        self.resume_button = self._toolbar_button(
            # 按钮加入同一个生命周期命令组。
            toolbar,
            # “继续”恢复暂停前的录制逻辑时间轴。
            text="继续",
            # None 表示 resume 命令没有额外业务数据。
            command=lambda: self._send_lifecycle_command("resume"),
            # 初始录制状态不是暂停，因此先禁用该按钮。
            state="disabled",
        )

        # 保持与暂停按钮相同的水平间距。
        self.resume_button.pack(side="left", padx=4)

        # finish_button 请求子进程排空 PNG/JSONL 队列并正常结束会话。
        self.finish_button = self._toolbar_button(
            # 按钮仍属于左侧生命周期命令组。
            toolbar,
            # 文本明确该操作既保存当前数据又终止录制。
            text="保存并结束",
            # None 表示 finish 命令本身不需要附加参数。
            command=lambda: self._send_lifecycle_command("finish"),
        )

        # 结束按钮与前两个命令保持一致间距。
        self.finish_button.pack(side="left", padx=4)
        self.finish_button.configure(background="#7BE4D1", activebackground="#A7F2E5",
                                     foreground=_NIGHT, activeforeground=_NIGHT,
                                     highlightbackground="#7BE4D1")

        # ------------------------------- 捕获状态 -------------------------------

        # status_label 显示捕获区域大小，运行期间也用于展示暂停状态和可诊断错误。
        self.status_label = tk.Label(
            # 状态文本位于生命周期按钮右侧的剩余空间。
            toolbar,
            # 初始文本使用实际物理像素捕获尺寸。
            text=f"捕获中  {self.capture_width}x{self.capture_height}",
            # 深灰文字弱于红色录制状态，但保持足够对比度。
            foreground=_ICE,
            # 背景与工具条统一。
            background=_NIGHT,
            # 10 号常规字重用于次级状态信息。
            font=("Microsoft YaHei UI", 10),
        )

        # ------------------------------- 快捷标注入口 -------------------------------

        # settings_button 打开热键设置窗口；它从最右侧开始反向排列。
        settings_button = self._toolbar_button(
            # toolbar 是设置按钮的父容器。
            toolbar,
            # 设置入口只修改录制期标注快捷键。
            text="设置",
            # _open_settings 创建或聚焦唯一设置窗口。
            command=self._open_settings,
        )

        # side="right" 固定设置按钮靠右，左侧留 4px 与标注入口分隔。
        settings_button.pack(side="right", padx=(4, 0))
        self._settings_button = settings_button

        # hotkey_button 既显示当前功能键，也允许鼠标直接打开任务标注圆盘。
        self.hotkey_button = self._toolbar_button(
            # 标注入口与设置按钮共享右侧命令组。
            toolbar,
            # annotation_hotkey 已在构造函数中规范为 F1-F12。
            text=f"标注  {self.annotation_hotkey}",
            # 鼠标与全局功能键进入同一个模态圆盘流程，不再存在两套确认语义。
            command=self._open_radial,
        )

        # 从右侧 pack 时，该按钮会自然排列在设置按钮左边。
        self.hotkey_button.pack(side="right", padx=4)
        self._new_task_button = self._toolbar_button(toolbar, text="新段  F7", command=self._quick_new_task)
        self._new_task_button.pack(side="right", padx=4)
        # Let the status text yield space before any controls are clipped.
        self.status_label.pack(side="left", fill="x", expand=True, padx=(14, 8))
        self.status_label.configure(anchor="w")

        # 所有控件创建和布局成功后再发布窗口引用，避免外部观察到半初始化工具条。
        self.top_window = window

    def _build_quick_panel(self) -> None:
        """构建设计稿左侧四槽快捷意图列表和内联编辑器。"""

        # ------------------------------- 创建并定位左侧栏 -------------------------------

        window = self._create_overlay_window(background=SURFACE)
        self.quick_window = window
        self._layout_quick_panel(editing=False)
        self.quick_header = DeckHeader(window, self.annotation_hotkey, self._edit_first_quick_preset)
        self.quick_header.pack(fill="x")
        panel = tk.Frame(window, background=SURFACE, padx=12, pady=12)
        panel.pack(fill="both", expand=True)
        panel_width = self._quick_panel_geometry()[2]

        choices = tk.Frame(panel, bg=SURFACE)
        choices.pack(fill="x", pady=(0, 8))
        # Keep room for the persistence indicator on narrow / high-DPI panels.
        text_width = int(choices.tk.call("font", "measure", ("Microsoft YaHei UI", 10), "套用模板"))
        label = "套用模板" if panel_width >= 32 + text_width + 40 + 70 else "模板"
        selected = tk.StringVar(master=choices, value=label)

        def select_template():
            name = selected.get()
            selected.set(label)
            self._apply_quick_template(name)

        self.quick_preset_notice = tk.Label(choices, text="", bg=SURFACE, fg=_LAGOON,
                                            font=("Microsoft YaHei UI", -12), anchor="e", padx=0)
        self.quick_preset_notice.pack(side="right", padx=(6, 0))
        self.quick_template_picker = RoundedDropdown(
            choices, selected, choices=tuple(TASK_PRESET_TEMPLATES), command=select_template)
        self.quick_template_picker.configure(height=32)
        self.quick_template_picker.pack(side="left", fill="x", expand=True)

        self.quick_deck = QuickTaskDeck(panel, activate=self._activate_quick_preset,
                                        edit=self._start_quick_preset_edit,
                                        swap=self._swap_quick_presets)
        self.quick_deck.pack(fill="both", expand=True)
        self.quick_rows = self.quick_deck.slots
        window.bind("<Escape>", self._escape_quick_panel)
        window.bind("<Control-s>", lambda _: self._save_quick_preset_edit())

        self._render_quick_panel()

    def _layout_quick_panel(self, *, editing: bool) -> None:
        bounds = self._quick_panel_geometry()
        monitors = desktop_monitor_rectangles(self.root) if editing else ()
        x, y, width, height = quick_panel_bounds(bounds, monitors, editing=editing)
        self.quick_window.geometry(f"{width}x{height}+{x}+{y}")

    def _build_history_panel(self) -> None:
        """构建任务段历史列表和就地意图编辑区域。"""

        # ------------------------------- 创建并定位窗口 -------------------------------

        window = self._create_overlay_window(background=SUBTLE)
        history_x, history_y, history_width, history_height = (
            self._history_panel_geometry()
        )
        window.geometry(f"{history_width}x{history_height}{history_x:+d}{history_y:+d}")

        # header 固定在列表上方，不随任务数量滚动。
        header = tk.Frame(window, background=SUBTLE, padx=14, pady=12)
        header.pack(fill="x")
        set_panel_heading(header, "任务段历史", "layers", size=11).pack(side="left")
        self._history_count = tk.Label(header, text="0", bg=TINT, fg=ACCENT,
                                       font=("Consolas", 10, "bold"), padx=5)
        self._history_count.pack(side="left", padx=5)

        self._link_button(
            header,
            text="管理",
            command=self._open_settings,
        ).pack(side="right")

        # ------------------------------- 创建可滚动卡片容器 -------------------------------

        shell = tk.Frame(window, background=SUBTLE)
        shell.pack(fill="both", expand=True, padx=(10, 4), pady=(0, 10))
        shell.columnconfigure(0, weight=1)
        shell.rowconfigure(0, weight=1)

        canvas = tk.Canvas(
            shell,
            background=SUBTLE,
            width=1, height=1,
            highlightthickness=0,
            borderwidth=0,
        )
        scrollbar = tk.Scrollbar(shell, orient="vertical", command=canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self._history_scrollbar = scrollbar

        def update_scrollbar(first: str, last: str) -> None:
            # 内容完整可见时隐藏空滚动轨；任务卡片溢出后再稳定占用右侧宽度。
            scrollbar.set(first, last)
            content_fits = float(first) <= 0.0 and float(last) >= 0.999
            if content_fits and scrollbar.winfo_manager():
                scrollbar.grid_remove()
            elif not content_fits and not scrollbar.winfo_manager():
                scrollbar.grid()

        canvas.configure(yscrollcommand=update_scrollbar)
        canvas.grid(row=0, column=0, sticky="nsew")

        content = tk.Frame(canvas, background=SUBTLE)
        content_window_id = canvas.create_window(
            (0, 0),
            window=content,
            anchor="nw",
        )

        # 内容高度变化时同步滚动范围。
        content.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )

        # Canvas 宽度变化时让卡片继续占满可见区域。
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(
                content_window_id,
                width=max(1, int(event.width)),
            ),
        )

        # 鼠标滚轮只在指针位于历史面板时滚动该列表。
        window.bind(
            "<MouseWheel>",
            lambda event: canvas.yview_scroll(
                -1 if int(event.delta) > 0 else 1,
                "units",
            ),
        )

        self.history_canvas = canvas
        self.history_content = content
        self.history_content_window_id = content_window_id
        self.history_window = window

    def _build_timeline_panel(self) -> None:
        """构建设计稿中的浏览器式细时间轴，不提供录制期播放控件。"""

        # ------------------------------- 创建并定位窗口 -------------------------------

        window = self._create_overlay_window(background=SURFACE)
        timeline_x, timeline_y, timeline_width, timeline_height = (
            self._timeline_panel_geometry()
        )
        window.geometry(
            f"{timeline_width}x{timeline_height}{timeline_x:+d}{timeline_y:+d}"
        )

        # ------------------------------- 构造左侧时间摘要 -------------------------------

        summary = tk.Frame(
            window,
            background=_NIGHT,
            width=128,
            padx=14,
            pady=10,
        )
        summary.pack(side="left", fill="y")
        summary.pack_propagate(False)

        self.timeline_clock_label = tk.Label(
            summary,
            text="00:00.000",
            foreground="#89EBDB",
            background=_NIGHT,
            font=("Consolas", 11, "bold"),
            anchor="w",
        )
        self.timeline_clock_label.pack(fill="x")

        self.timeline_total_label = tk.Label(
            summary,
            text="总时长 00:00",
            foreground=_ICE,
            background=_NIGHT,
            font=("Microsoft YaHei UI", 8),
            anchor="w",
        )
        self.timeline_total_label.pack(fill="x", pady=(4, 0))

        tk.Frame(
            window,
            width=1,
            background="#E0E6EF",
        ).pack(side="left", fill="y")

        # ------------------------------- 创建细轨道 Canvas -------------------------------

        canvas = tk.Canvas(
            window,
            background=SURFACE,
            highlightthickness=0,
            borderwidth=0,
            height=max(1, timeline_height),
        )
        canvas.pack(side="left", fill="both", expand=True, padx=(8, 10))

        # Canvas 改变宽度时下一轮刷新会重新适配整段时间，不创建横向滚动历史。
        canvas.bind(
            "<Configure>",
            lambda _event: (
                self._render_timeline(self.snapshot)
                if self.snapshot is not None
                else None
            ),
        )

        # Bind once for the life of the overlay. Every redraw replaces the
        # markers; rebinding per item would retain fresh Tcl commands each tick.
        canvas.tag_bind("task_boundary", "<ButtonPress-1>", self._press_timeline_marker)
        canvas.bind("<B1-Motion>", self._drag_timeline_boundary)
        canvas.bind("<ButtonRelease-1>", self._finish_timeline_boundary_drag)
        self.timeline_canvas = canvas
        self.timeline_window = window

    # ------------------------------- 窗口与布局辅助 -------------------------------

    def _create_overlay_window(self, *, background: str) -> tk.Toplevel:
        """创建无标题置顶工具窗，并按启动参数决定是否从屏幕捕获中排除。"""

        window = tk.Toplevel(self.root)
        self._configure_overlay_window(window, background=background)
        return window

    def _configure_overlay_window(self, window: tk.Toplevel, *, background: str) -> None:
        window.overrideredirect(True)
        window.configure(background=background)
        window.attributes("-topmost", True)
        window.lift()

        # 默认生产模式排除浮层；截图调试模式跳过 Display Affinity，窗口会进入外部截图。
        if not self.show_in_screenshots and not windows_exclude_window_from_capture(
            window
        ):
            self.windows_capture_excluded = False

    def _top_bar_geometry(self) -> tuple[int, int, int, int]:
        """返回启动时一次性计算的顶部工具条矩形。"""

        return self.layout.top_bar

    def _quick_panel_geometry(self) -> tuple[int, int, int, int]:
        """返回固定左侧快捷意图面板矩形。"""

        return self.layout.quick_panel

    def _history_panel_geometry(self) -> tuple[int, int, int, int]:
        """返回固定右侧任务段历史面板矩形。"""

        return self.layout.history_panel

    def _timeline_panel_geometry(self) -> tuple[int, int, int, int]:
        """返回浏览器式底部细时间轴矩形。"""

        return self.layout.timeline_panel

    @staticmethod
    def _toolbar_button(
        parent: tk.Misc,
        *,
        text: str,
        command: Callable[[], None],
        state: str = "normal",
    ) -> RoundedButton:
        """构造不受 Windows 原生主题影响的圆角工具条按钮。"""

        # RoundedButton 使用 Canvas 矢量绘制，所有 Windows 主题下都保持同一圆角和配色。
        button = RoundedButton(
            parent,
            text,
            command,
            primary=False,
        )
        button.configure(
            state=state,
            background="#323A68",
            activebackground="#475287",
            foreground=SURFACE,
            activeforeground=_ICE,
            highlightbackground="#515D95",
            width=max(76, len(text) * 14 + 30),
            height=34,
        )
        return button

    @staticmethod
    def _link_button(
        parent: tk.Misc,
        *,
        text: str,
        command: Callable[[], None],
    ) -> RoundedButton:
        """构造标题栏内无硬边框的轻量圆角文字按钮。"""

        # 静止背景和轮廓都与父容器一致，仅 hover 时出现浅蓝圆角反馈。
        parent_background = widget_background(parent)
        button = RoundedButton(
            parent,
            text,
            command,
            primary=False,
        )
        button.configure(
            background=parent_background,
            activebackground=TINT,
            foreground=ACCENT,
            activeforeground=ACCENT_HOVER,
            highlightbackground=parent_background,
            width=max(50, len(text) * 13 + 18),
            height=26,
        )
        return button

    # ------------------------------- 左侧快捷意图 -------------------------------

    def _current_intent_presets(self) -> tuple[str, ...]:
        """返回等待子进程确认的乐观值，或最近一次会话快照中的已提交值。"""

        if self.pending_intent_presets is not None:
            return self.pending_intent_presets
        if self.snapshot is None:
            return ()
        return self.snapshot.intent_text_presets

    def _render_quick_panel(self) -> None:
        """更新四个快捷槽的文本、可用状态和当前任务高亮。"""

        # ------------------------------- 解析显示状态 -------------------------------

        presets = self._current_intent_presets()[:LIVE_INTENT_PRESET_COUNT]
        self.quick_display_presets = presets
        active_instruction = ""
        if self.snapshot is not None:
            for segment in reversed(self.snapshot.task_segments):
                if segment.end_step is None or segment.status == "active":
                    active_instruction = segment.user_instruction.strip()
                    break

        if self.quick_deck is not None:
            self.quick_deck.set_slots(presets, active_instruction)

    def _edit_first_quick_preset(self) -> None:
        """从第一个空槽开始编辑；四槽均有值时默认编辑第一项。"""

        values = normalize_task_presets(self._current_intent_presets())
        edit_index = next((i for i, item in enumerate(values) if not item), 0)
        self._start_quick_preset_edit(edit_index)

    def _preset_feedback(self, text: str, *, problem: bool = False) -> None:
        """Keep slot feedback visible independently of the capture/focus caption."""
        self._saved_preset_notice = text, problem
        self._refresh_preset_notice()

    def _refresh_preset_notice(self):
        if getattr(self, "quick_preset_notice", None) is not None:
            text, problem = self._saved_preset_notice
            if self.quick_editor_frame is not None and self.quick_editor_frame.dirty:
                text, problem = "未保存", True
            self.quick_preset_notice.configure(text=text, fg="#B54A2C" if problem else _LAGOON)

    def _update_preset_feedback(self, snapshot: LiveRecordingSnapshot | None) -> None:
        if getattr(self, "pending_intent_presets", None) is None:
            return
        if self._focus_path and not self._has_recorded:
            self._preset_sent_at = None
            self._preset_feedback("待开录保存")
            return
        if snapshot is not None and self.pending_intent_presets == snapshot.intent_text_presets:
            self.pending_intent_presets = None
            self._preset_sent_at = None
            self._preset_feedback("已保存")
            return
        now = time.monotonic()
        if self._preset_sent_at is None:
            self._preset_sent_at = now
        if now - self._preset_sent_at >= 5:
            self._preset_feedback("未确认", problem=True)
        else:
            self._preset_feedback("保存中")

    def _apply_quick_template(self, name: str) -> None:
        if self.closed or self.finishing:
            return
        values = TASK_PRESET_TEMPLATES[name]
        current = self._current_intent_presets()
        editor = self.quick_editor_frame
        dirty = editor is not None and editor.values() != editor.saved
        if current == values and not dirty and self.pending_intent_presets is None:
            self._preset_feedback("已套用")
            return
        if current == values and not dirty and (self._preset_sent_at is None or
                                                time.monotonic() - self._preset_sent_at < 5):
            return
        if (dirty or (any(current) and current != values)) and not messagebox.askyesno(
                "替换快捷任务", f"套用「{name}」并替换四个快捷任务？\n"
                + ("当前未保存的编辑将被替换。\n" if dirty else "")
                + "当前任务段和已录素材不变。",
                parent=self.quick_window, default=messagebox.NO):
            return
        if self._publish_intent_presets(list(values)):
            self._cancel_quick_preset_edit()

    def _start_quick_preset_edit(self, preset_index: int) -> None:
        index = int(preset_index)
        if not 0 <= index < LIVE_INTENT_PRESET_COUNT:
            raise ValueError("quick intent preset index is out of range")
        if self.quick_deck is None or self.finishing or self.closed:
            return
        if self.quick_editor_frame is None:
            self.quick_deck.cancel()
            self.quick_deck.pack_forget()
            self._layout_quick_panel(editing=True)
            self.quick_header.editing = True
            self.quick_header.redraw()
            editor = QuickTaskEditor(
                self.quick_deck.master, normalize_task_presets(self._current_intent_presets()),
                save=self._save_quick_preset_edit, cancel=self._cancel_quick_preset_edit,
                choose=self._start_quick_preset_edit, changed=self._refresh_preset_notice)
            self.quick_editor_frame = editor
            editor.pack(fill="both", expand=True, pady=(6, 0))
        self.quick_edit_index = index
        self.quick_editor_entry = self.quick_editor_frame.select(index)
        self.quick_editor_entry.focus_force()

    def _escape_quick_panel(self, _event):
        if self.quick_editor_frame is not None:
            self._cancel_quick_preset_edit()
            return "break"
        if self.quick_deck is not None:
            return self.quick_deck.cancel()

    def _cancel_quick_preset_edit(self) -> None:
        self.quick_edit_index = self.quick_editor_entry = None
        if self.quick_editor_frame is not None:
            self.quick_editor_frame.destroy()
            self.quick_editor_frame = None
            self._refresh_preset_notice()
            self._layout_quick_panel(editing=False)
            self.quick_header.editing = False
            self.quick_header.redraw()
            self.quick_deck.pack(fill="both", expand=True)
            self.quick_deck.focus_set()

    def _save_quick_preset_edit(self) -> None:
        editor = self.quick_editor_frame
        if editor is None or self.finishing or self.closed:
            return
        values = editor.values()
        if values == editor.saved:
            self._cancel_quick_preset_edit()
            return
        current = normalize_task_presets(self._current_intent_presets())
        # A live reader may finish loading the slots after the editor opens.
        # Preserve every untouched slot; never silently replace a conflicting edit.
        if current != editor.saved:
            merged = list(current)
            for i, (value, old) in enumerate(zip(values, editor.saved, strict=True)):
                if value != old:
                    if current[i] not in (old, value) and not messagebox.askyesno(
                            "快捷任务已更新", f"槽位 {i+1} 的内容已变更。用你的草稿覆盖它？",
                            default=messagebox.NO, parent=self.quick_window):
                        return
                    merged[i] = value
            values = tuple(merged)
        for i, value in enumerate(values):
            if value and value in values[:i]:
                self._start_quick_preset_edit(i)
                editor.error(f"与任务 {values.index(value)+1} 重复，请修改")
                return
        if not self._publish_intent_presets(list(values)):
            editor.error("保存失败，请重试")
            return
        self._cancel_quick_preset_edit()

    def _activate_quick_preset(self, preset_index: int) -> None:
        """点击有内容的快捷槽时切换任务，点击空槽时直接进入编辑。"""

        if self.closed or self.finishing:
            return
        index = int(preset_index)
        presets = self._current_intent_presets()
        if not 0 <= index < len(presets) or not presets[index].strip():
            self._start_quick_preset_edit(index)
            return
        self._switch_task(presets[index])

    def _swap_quick_presets(self, source: int, target: int, original: tuple[str, ...]) -> bool:
        """Only the final drop can replace the four slots, never a motion event."""
        if (self.closed or self.finishing or self.quick_editor_frame is not None
                or self.radial_window is not None or source == target or not original[source]):
            return False
        if original != normalize_task_presets(self._current_intent_presets()):
            self._preset_feedback("已更新，请重试", problem=True)
            return False
        values = list(original)
        values[source], values[target] = values[target], values[source]
        return self._publish_intent_presets(values)

    def _publish_intent_presets(self, values: list[str]) -> bool:
        """规范并发布最多四个去重快捷意图，成功后才进行乐观显示。"""

        if getattr(self, "closed", False) or getattr(self, "finishing", False):
            return False
        cleaned = [v.strip() for v in values]
        normalized = normalize_task_presets(cleaned)
        if any(v and normalized[i] != v for i, v in enumerate(cleaned)):
            self._preset_feedback("任务重复", problem=True)
            self.set_status("该任务已在其他快捷槽中")
            return False

        if not self.send_command(
            "set_intent_presets",
            {"values": list(normalized)},
        ):
            self._preset_feedback("发送失败", problem=True)
            return False

        self.pending_intent_presets = tuple(normalized)
        self._preset_sent_at = None
        self._update_preset_feedback(None)
        self._render_quick_panel()
        self._sync_radial_actions()
        return True

    # ------------------------------- 实时数据刷新 -------------------------------

    def _refresh_focus(self) -> None:
        """Read one atomic worker snapshot on the existing overlay refresh timer."""
        path = getattr(self, "_focus_path", None)
        if path is None or self.closed or self.finishing:
            return
        try:
            with path.open("rb") as stream:
                data = json.loads(stream.read(4096))
        except (OSError, ValueError):
            return  # worker starting, atomically replacing or cleaning up the file
        if not isinstance(data, dict) or data.get("generation") != self._focus_generation:
            return
        state = data.get("state")
        if state not in _FOCUS_STATES:
            return
        if data.get("has_recorded", state in ("recording", "auto_paused")) is True:
            self._has_recorded = True
        if state == "closed":
            self._focus_state = state
            self.set_finishing()
            if self.radial_window is not None:
                self.radial_restore_foreground_window = None
                self.radial_restore_cursor_position = None
                self._close_radial()
            return
        if self.radial_window is not None:
            # Its modal HWND is not a switch to another game. Wheel clock
            # boundaries remain authoritative until Esc releases the grab.
            return
        if self._pending_manual is not None:
            if (state == "manual_paused") != self._pending_manual:
                return  # an earlier worker report must not undo a queued pause/resume
            self._pending_manual = None
        target = data.get("target")
        if isinstance(target, str) and target.strip():
            self._target_name = target.strip()
        reason = data.get("reason")
        self._focus_reason = reason if isinstance(reason, str) else ""
        if state != self._focus_state:
            if state == "recording":
                self._auto_resumed_until = (time.monotonic() + 2.0
                                            if self._focus_state == "auto_paused" else 0.0)
            self._focus_state = state
            self._sync_capture_controls()
        elif state == "manual_paused":
            self._sync_focus_hotkey()

    def _focus_caption(self) -> str:
        target = (self._target_name or "目标窗口")[:16]
        if self._focus_state == "waiting":
            if self._pending_manual is False:
                return "恢复中 · 等待目标窗口"
            return f"请切回 {target}"
        if self._focus_state == "auto_paused":
            why = {"background": "已切出", "minimized": "已最小化"}.get(self._focus_reason, "目标不可见")
            return f"{why} · 切回自动恢复"
        if self._focus_state == "manual_paused":
            return "点击「继续」后再切回窗口" if self._record_target else "点击「继续」恢复录制"
        if self._focus_state == "closed":
            return "目标已关闭 · 正在保存…" if self._has_recorded else "目标已关闭 · 结束等待"
        if self._context_only:
            return "仅留上下文 · 圆盘恢复监督" + (" · 固定区域" if self._fixed_region else "")
        if self._fixed_region:
            return "固定区域 · 不会自动暂停"
        if self._record_target:
            prefix = "已自动恢复" if time.monotonic() < self._auto_resumed_until else "捕获中"
            return f"{prefix} · {target}"
        return f"捕获中  {self.capture_width}x{self.capture_height}"

    def _refresh(self) -> None:
        """增量读取录制数据并刷新当前可见的历史和时间轴。"""

        # ------------------------------- 拒绝关闭后的回调 -------------------------------

        if self.closed:
            return

        # 目标应用重新获得焦点时更新恢复 HWND；工作台自身前台状态不会覆盖已有目标。
        self._remember_external_foreground_window()

        # ------------------------------- 读取一致快照 -------------------------------

        try:
            self._refresh_focus()
            snapshot = self.reader.refresh()
            self._update_preset_feedback(snapshot)
            if snapshot is not None:
                # snapshot 只在完整 JSONL 行和完整 session.json 上构造。
                self.snapshot = snapshot

                # 左侧栏同时反映常用意图和当前活动任务高亮。
                self._render_quick_panel()
                self._sync_radial_actions()

                # 任务段元数据或 Step 数变化时重新构造右侧卡片。
                self._render_history(snapshot)

                # 时间轴的活动段末端随实时录制时钟前进，因此每轮都重绘。
                self._render_timeline(snapshot)

            # 顶部计时独立于输入事件数量，长时间无输入时仍显示真实录制时长。
            live_end_ms = self._live_end_ms()
            if self.elapsed_label is not None:
                self.elapsed_label.configure(text=format_live_duration(live_end_ms))

            # 成功刷新后恢复普通状态；捕获排除失败提示保持更高优先级。
            if self.finishing:
                self.set_status(self._finishing_caption())
            elif self._wheel_clock_error:
                self.set_status(self._wheel_clock_error)
            elif self._wheel_started_ns is not None:
                if time.monotonic() >= getattr(self, "_wheel_notice_until", 0):
                    self.set_status("计时已冻结 · Esc 返回游戏")
            elif self._focus_state in ("waiting", "auto_paused", "manual_paused"):
                self.set_status(self._focus_caption())
            elif not self.show_in_screenshots and not self.windows_capture_excluded:
                self.set_status("窗口排除未确认，请勿让标注面板遮挡录制区域")
            elif self.hotkey_registration_error:
                self.set_status(self.hotkey_registration_error)
            elif self.segment_hotkey_error:
                self.set_status(self.segment_hotkey_error)
            elif time.monotonic() < getattr(self, "_wheel_notice_until", 0):
                pass
            else:
                self.set_status(self._focus_caption())
        except Exception as exc:
            # 实时面板读取失败不能直接销毁正在录制的数据进程，顶部保留可诊断错误。
            self.set_status(f"实时标注刷新失败：{exc}")

        # ------------------------------- 安排下一轮刷新 -------------------------------

        if not self.closed:
            self.refresh_after_id = self.root.after(
                LIVE_ANNOTATION_REFRESH_INTERVAL_MS,
                self._refresh,
            )

    def _live_end_ms(self, *, now_perf: float | None = None) -> int:
        """返回当前单向录制时间轴的可见末端毫秒值。"""

        # ------------------------------- 推进独立可见时钟 -------------------------------

        # perf_counter 不受系统时间校准影响；显式参数便于同一次状态切换只采样一个时刻。
        sampled_perf = time.perf_counter() if now_perf is None else float(now_perf)
        if getattr(self, "_wheel_started_ns", None) is not None:
            # 和录制子进程使用同一边界；不依赖重绘、轮询或 IPC 处理延迟。
            sampled_perf = self._wheel_started_ns / 1_000_000_000

        # 暂停期间不叠加墙钟时间，显示值保持在用户点击暂停时看到的位置。
        if self.paused or getattr(self, "finishing", False):
            visible_end_ms = int(self.visible_clock_base_ms)

        # 运行期间从最近一次启动或恢复的 anchor 向前推进，即使没有键鼠事件也继续计时。
        else:
            elapsed_since_anchor_ms = max(
                0,
                int(round((sampled_perf - self.visible_clock_anchor_perf) * 1000.0)),
            )
            visible_end_ms = int(self.visible_clock_base_ms) + elapsed_since_anchor_ms

        # ------------------------------- 与持久化时间轴对齐 -------------------------------

        # 新提交 Step 可能来自既有续录会话，持久化时间戳是可见时钟不可低于的真实下界。
        committed_end_ms = (
            0 if self.snapshot is None else int(self.snapshot.last_timestamp_ms)
        )

        # 子进程时间轴领先时向前校准，并以当前 perf 作为新 anchor；任何情况下都不向后修正。
        if committed_end_ms > visible_end_ms:
            self.visible_clock_base_ms = committed_end_ms
            self.visible_clock_anchor_perf = sampled_perf
            return committed_end_ms

        # 返回当前可见末端；它由单调时钟推进，所以暂停前后不会回退到最后一个输入 Step。
        return visible_end_ms

    def set_paused(self, paused: bool) -> None:
        """同步生命周期按钮和实时计时冻结状态。"""

        if getattr(self, "finishing", False):
            return
        if getattr(self, "_focus_path", None):
            self._pending_manual = paused
            self._focus_state = "manual_paused" if paused else "waiting"
        else:
            self._focus_state = "manual_paused" if paused else "recording"
        self._sync_capture_controls()

    def _sync_capture_controls(self) -> None:
        # ------------------------------- 切换可见时钟状态 -------------------------------

        next_paused = self._focus_state != "recording"

        # 状态真正变化时，先按旧状态结算当前显示值，再以同一时刻建立新 anchor。
        if next_paused != self.paused:
            sampled_perf = time.perf_counter()
            self.visible_clock_base_ms = self._live_end_ms(
                now_perf=sampled_perf,
            )
            self.visible_clock_anchor_perf = sampled_perf
            self.paused = next_paused

        # ------------------------------- 同步生命周期按钮 -------------------------------

        manual = self._focus_state == "manual_paused"
        if self.pause_button is not None:
            self.pause_button.configure(state="disabled" if manual else "normal",
                                        text="手动暂停" if next_paused and not manual else "暂停")

        if self.resume_button is not None:
            self.resume_button.configure(state="normal" if manual else "disabled")
        if getattr(self, "_focus_path", None):
            self._sync_focus_hotkey()
        self._paint_clock_stage()

    def _target_in_front(self) -> bool:
        hwnd, pid = self._record_target
        foreground = windows_foreground_window()
        return (windows_window_process_id(hwnd) == pid
                and (foreground == hwnd or windows_window_process_id(foreground) == os.getpid()))

    def _sync_focus_hotkey(self) -> None:
        # Hand both control keys back to other applications while the target is away.
        active = (self._focus_state == "recording" or
                  (self._focus_state == "manual_paused" and self._has_recorded and self._target_in_front()))
        if self._annotation_available == active:
            return
        self._annotation_available = active
        for button in (self.hotkey_button, getattr(self, "_settings_button", None),
                       getattr(self, "_new_task_button", None)):
            if button is not None:
                button.configure(state="normal" if active else "disabled")
        if not active:
            self._release_hotkey()
        else:
            if self.global_hotkey is None:
                self._replace_global_hotkey(self.annotation_hotkey)
            self._register_segment_hotkey()

    def _register_segment_hotkey(self):
        if self.segment_hotkey is not None:
            return
        try:
            self.segment_hotkey = WindowsGlobalHotkey(
                NEW_TASK_HOTKEY, on_pressed=lambda: self.post_ui_callback(self._quick_new_task)
            ).start()
            self.segment_hotkey_error = ""
        except Exception:
            self.segment_hotkey_error = "F7 注册失败 · 可点「新段」或用圆盘"

    def _quick_new_task(self):
        """One unnamed boundary, no temporary wheel, focus change or automatic task name."""
        if (self.closed or self.finishing or self.radial_window is not None or self.settings_window is not None
                or self.quick_edit_index is not None or self.editing_task_id is not None
                or (self.quick_deck is not None and self.quick_deck.source is not None)):
            return
        if self._record_target:
            self._refresh_focus()
            if self.finishing or not self._annotation_available or not self._target_in_front():
                return
        self._switch_task("")

    def _release_hotkey(self):
        for name in ("segment_hotkey", "global_hotkey"):
            hotkey = getattr(self, name, None)
            if hotkey is not None:
                setattr(self, name, None)
                try:
                    hotkey.close()
                except Exception as exc:
                    self.hotkey_registration_error = f"释放快捷键失败：{exc}"

    def _paint_clock_stage(self) -> None:
        if getattr(self, "_focus_state", "") == "waiting":
            self._paint_recording_stage("等待中", "#BCC9FF")
        elif getattr(self, "_focus_state", "") == "auto_paused":
            self._paint_recording_stage("自动暂停", "#FFD48A")
        elif self.paused:
            self._paint_recording_stage("手动暂停", "#FFD48A")
        elif getattr(self, "_wheel_started_ns", None) is not None:
            self._paint_recording_stage("标注中", "#8DEEDA")
        elif getattr(self, "_context_only", False):
            self._paint_recording_stage("静默中", "#CDB6FF")
        else:
            self._paint_recording_stage("录制中", "#FF929B")

    def _paint_recording_stage(self, text: str, color: str) -> None:
        if getattr(self, "_stage_text", None) is not None:
            self._stage_text.configure(text=text, foreground=color)
        if getattr(self, "_stage_dot", None) is not None:
            self._stage_dot.configure(foreground=color)

    def _finishing_caption(self) -> str:
        return self._focus_caption() if getattr(self, "_focus_state", "") == "closed" else "正在保存录制…"

    def set_finishing(self) -> None:
        """在 finish 命令发布后冻结全部生命周期按钮。"""

        # 子进程仍需排空 PNG/JSONL，窗口保留到 waiter 确认进程退出。
        # Stop counting time spent flushing. A final committed frame may still
        # advance the display through _live_end_ms's persisted lower bound.
        self.visible_clock_base_ms = self._live_end_ms()
        self.finishing = True
        if getattr(self, "quick_deck", None) is not None:
            self.quick_deck.cancel()
            self.quick_header.edit.configure(state="disabled")
            if self.quick_editor_frame is not None:
                self.quick_editor_frame.save_button.configure(state="disabled")
        if getattr(self, "quick_template_picker", None) is not None:
            self.quick_template_picker.configure(state="disabled", cursor="arrow")
        self._release_hotkey()
        self.set_status(self._finishing_caption())
        waiting = getattr(self, "_focus_path", None) and not self._has_recorded
        self._paint_recording_stage("结束中" if waiting else "保存中", "#8DEEDA")
        for button in (
            self.pause_button,
            self.resume_button,
            self.finish_button,
            getattr(self, "hotkey_button", None),
            getattr(self, "_new_task_button", None),
            getattr(self, "_settings_button", None),
        ):
            if button is not None:
                button.configure(state="disabled")

    def set_status(self, text: str) -> None:
        """更新顶部状态文本；窗口尚未构造时保持空操作。"""

        if self.status_label is not None:
            self.status_label.configure(text=str(text))

    # ------------------------------- 右侧任务历史 -------------------------------

    def _render_history(self, snapshot: LiveRecordingSnapshot) -> None:
        """按最新任务优先重建任务卡片，并保留活动编辑框。"""

        # ------------------------------- 计算稳定渲染签名 -------------------------------

        signature = tuple(
            (
                segment.task_id,
                segment.start_step,
                segment.end_step,
                segment.user_instruction,
                segment.status,
                segment.color,
                # 起始帧首次提交时重建一次卡片，把“无帧”占位替换成真实缩略图。
                segment.start_step < snapshot.step_count,
            )
            for segment in snapshot.task_segments
        )

        # 活动段时长会增长，但卡片结构无需每 180ms 重建；时长由时间轴承担实时展示。
        if signature == self.history_signature:
            return
        content = self.history_content
        if content is None:
            return
        segments = snapshot.task_segments
        self._history_count.configure(text=str(len(segments)))
        current_ids = {s.task_id for s in segments}
        for task_id in self._history_cards.keys() - current_ids:
            self._history_cards.pop(task_id)[1].destroy()
            self.thumbnail_photos.pop(task_id, None)
        if not segments:
            for child in content.winfo_children():
                child.destroy()
            tk.Label(
                content,
                text="等待首次键鼠操作…",
                foreground=MUTED,
                background=SUBTLE,
                font=("Microsoft YaHei UI", 10),
                justify="center",
                pady=28,
            ).pack(fill="x")
            self.history_signature = signature
            return
        if not self._history_cards:
            for child in content.winfo_children():
                child.destroy()
        # Only rebuild changed cards. A new segment must not freeze the list
        # while another card's inline editor contains unsaved text.
        for index, segment in enumerate(segments):
            editing = segment.task_id == self.editing_task_id
            key = (signature[index], editing, index)
            cached = self._history_cards.get(segment.task_id)
            if cached and (cached[0] == key or (editing and cached[0][1])):
                continue
            if cached:
                cached[1].destroy()
            card = self._build_history_card(content, snapshot=snapshot, segment=segment, segment_index=index)
            self._history_cards[segment.task_id] = (key, card)
        for row, segment in enumerate(reversed(segments)):
            self._history_cards[segment.task_id][1].grid(row=row, column=0, sticky="ew", padx=3, pady=(2, 7))
        content.columnconfigure(0, weight=1)
        self.history_signature = signature
        if self._history_latest_id != segments[-1].task_id:
            self._history_latest_id = segments[-1].task_id
            self.history_canvas.yview_moveto(0)

    def _build_history_card(
        self,
        parent: tk.Misc,
        *,
        snapshot: LiveRecordingSnapshot,
        segment: LiveTaskSegment,
        segment_index: int,
    ) -> RoundedPanel:
        """构造一条可编辑任务卡片及其可拖动起始边界。"""

        # ------------------------------- 解析卡片状态 -------------------------------

        is_active = segment.end_step is None or segment.status == "active"
        is_unlabeled = not segment.user_instruction.strip()
        color = self._segment_color(segment, segment_index)
        live_end_ms = self._live_end_ms()
        start_ms = task_boundary_timestamp_ms(
            snapshot.step_timestamps_ms,
            segment.start_step,
            live_end_ms=live_end_ms,
        )
        end_step = snapshot.step_count if segment.end_step is None else segment.end_step
        end_ms = task_boundary_timestamp_ms(
            snapshot.step_timestamps_ms,
            end_step,
            live_end_ms=live_end_ms,
        )

        # ------------------------------- 构造圆角卡片外观 -------------------------------

        # 活动段使用淡蓝底，未命名段使用淡橙底，其余历史段保持白色。
        card_fill = _MINT if is_active else "#FFF3EB" if is_unlabeled else SURFACE
        card_border = (
            "#81D9CB" if is_active else "#F1BB8A" if is_unlabeled else BORDER
        )
        card = RoundedPanel(
            parent,
            height=72,
            fill=card_fill,
            border=card_border,
            radius=7,
            padding=7,
        )

        # card_content 是圆角边界内的实际布局容器。
        card_content = card.content

        # 状态色条让命名段和待补段在快速扫描时仍有清晰边界。
        tk.Frame(card_content, width=4, background=color).pack(side="left", fill="y")

        # 缩略图使用任务起点帧；首帧尚未提交时显示固定占位块。
        thumbnail = self._task_thumbnail_photo(snapshot, segment)
        thumbnail_label = tk.Label(
            card_content,
            image=thumbnail,
            text="无帧" if thumbnail is None else "",
            width=44 if thumbnail else 4,
            height=38 if thumbnail else 2,
            background="#E9EEF5",
            foreground=MUTED,
            compound="center",
        )
        thumbnail_label.pack(side="left", padx=(7, 8))

        body = tk.Frame(card_content, background=card_fill, width=1)

        # ------------------------------- 构造文本或就地编辑框 -------------------------------

        if self.editing_task_id == segment.task_id:
            editor = tk.Entry(
                body,
                font=("Microsoft YaHei UI", 10),
                relief="solid",
                borderwidth=1,
            )
            editor.insert(0, segment.user_instruction)
            editor.pack(fill="x")
            editor.focus_set()
            editor.selection_range(0, "end")
            editor.bind(
                "<Return>",
                lambda _event, task_id=segment.task_id, entry=editor: (
                    self._save_task_text(task_id, entry.get())
                ),
            )
            editor.bind(
                "<Escape>",
                lambda _event: self._cancel_task_text_edit(),
            )
        else:
            title = segment.user_instruction.strip() or "未命名段"
            title_color = (
                "#A9551B" if is_unlabeled else _LAGOON if is_active else INK
            )
            title_label = tk.Label(
                body,
                text=f"{segment_index + 1:02d}  {title}",
                foreground=title_color,
                background=card_fill,
                font=("Microsoft YaHei UI", 10, "bold"),
                anchor="w",
            )
            title_label.pack(fill="x")
            title_label.bind(
                "<Double-Button-1>",
                lambda _event, task_id=segment.task_id: self._start_edit_task(task_id),
            )

        # duration 明确展示真实区间；未命名任务仍是完整时长段而不是标记点。
        duration_text = (
            f"{format_live_duration(start_ms)} - "
            f"{'进行中' if is_active else format_live_duration(end_ms)}"
        )
        tk.Label(
            body,
            text=duration_text,
            foreground=MUTED,
            background=card_fill,
            font=("Microsoft YaHei UI", 9),
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

        # ------------------------------- 构造历史卡片边界拖动条 -------------------------------

        left_task_id, right_task_id = self._segment_start_boundary_ids(
            snapshot,
            segment_index,
        )
        controls = HistoryCardActions(
            card_content,
            on_edit=lambda task_id=segment.task_id: self._start_edit_task(task_id),
            on_drag_start=(lambda event: self._start_history_boundary_drag(event, left_task_id, right_task_id))
            if left_task_id is not None else None,
            on_drag=self._drag_history_boundary,
            on_drag_finish=self._finish_history_boundary_drag,
        )
        controls.pack(side="right", padx=(3, 0))
        body.pack(side="left", fill="both", expand=True)
        return card

    def _task_thumbnail_photo(
        self,
        snapshot: LiveRecordingSnapshot,
        segment: LiveTaskSegment,
    ) -> ImageTk.PhotoImage | None:
        """按任务起点缓存一张 44x38 的无裁切缩略图。"""

        # start_step 可以等于当前 step_count，表示尚未覆盖任何已提交帧。
        if not 0 <= segment.start_step < len(snapshot.frame_paths):
            return None

        frame_path = snapshot.frame_paths[segment.start_step]
        cached = self.thumbnail_photos.get(segment.task_id)
        if cached is not None and cached[0] == frame_path:
            return cached[1]

        try:
            with Image.open(frame_path) as source:
                image = source.convert("RGB")
                image.thumbnail((44, 38), Image.Resampling.LANCZOS)

                # 固定尺寸底图避免不同录制宽高使卡片布局左右跳动。
                composed = Image.new("RGB", (44, 38), "#E9EEF5")
                offset = (
                    (44 - image.width) // 2,
                    (38 - image.height) // 2,
                )
                composed.paste(image, offset)
        except (OSError, ValueError):
            return None

        photo = ImageTk.PhotoImage(composed)
        self.thumbnail_photos[segment.task_id] = (frame_path, photo)
        return photo

    def _start_edit_task(self, task_id: str) -> None:
        """把指定历史卡片切换成单行意图编辑框。"""

        self.editing_task_id = str(task_id)
        if self.snapshot is not None:
            self.history_signature = ()
            self._render_history(self.snapshot)

    def _cancel_task_text_edit(self) -> None:
        """放弃本次文本修改并恢复普通任务卡片。"""

        self.editing_task_id = None
        if self.snapshot is not None:
            self.history_signature = ()
            self._render_history(self.snapshot)

    def _save_task_text(self, task_id: str, user_instruction: str) -> None:
        """发布任务文本修改；空字符串继续表示一个待补意图任务段。"""

        if not self.send_command(
            "task_rename",
            {
                "task_id": str(task_id),
                "user_instruction": str(user_instruction).strip(),
            },
        ):
            return
        self.editing_task_id = None
        self.history_signature = ()
        self.set_status("任务意图修改已发送")

    def _segment_color(
        self,
        segment: LiveTaskSegment,
        segment_index: int,
    ) -> str:
        """返回任务显式颜色，缺失时按任务顺序稳定分配。"""

        return segment.color or TASK_COLORS[segment_index % len(TASK_COLORS)]

    def _segment_start_boundary_ids(
        self,
        snapshot: LiveRecordingSnapshot,
        segment_index: int,
    ) -> tuple[str | None, str | None]:
        """首段起点固定；只有相邻任务的共同边界可以移动。"""

        segment = snapshot.task_segments[segment_index]
        if segment_index <= 0:
            return None, segment.task_id

        previous = snapshot.task_segments[segment_index - 1]
        left_id = previous.task_id if previous.end_step == segment.start_step else None
        return left_id, segment.task_id

    def _start_history_boundary_drag(
        self,
        event: tk.Event,
        left_task_id: str | None,
        right_task_id: str | None,
    ) -> None:
        """记录历史卡片分隔条的屏幕起点和原始 Step 边界。"""

        if self.snapshot is None:
            return

        boundary_step = self._boundary_step(left_task_id, right_task_id)
        self.history_drag_payload = (
            int(event.y_root),
            boundary_step,
            left_task_id,
            right_task_id,
        )
        self.set_status("拖动后释放，可调整任务边界")

    def _drag_history_boundary(self, event: tk.Event) -> None:
        """在历史卡片拖动期间显示吸附后的 Step 预览。"""

        if self.history_drag_payload is None or self.snapshot is None:
            return

        start_y, start_step, left_task_id, right_task_id = self.history_drag_payload
        start_ms = task_boundary_timestamp_ms(
            self.snapshot.step_timestamps_ms,
            start_step,
            live_end_ms=self._live_end_ms(),
        )
        delta_ms = int(
            round(
                (int(event.y_root) - start_y)
                / HISTORY_BOUNDARY_DRAG_PIXELS_PER_SECOND
                * 1000.0
            )
        )
        boundary_step = self._nearest_valid_boundary_step(
            start_ms + delta_ms,
            left_task_id,
            right_task_id,
        )
        self.set_status(f"边界预览：Step {boundary_step}")

    def _finish_history_boundary_drag(self, event: tk.Event) -> None:
        """把历史分隔条释放位置提交为新的任务边界。"""

        payload = self.history_drag_payload
        self.history_drag_payload = None
        if payload is None or self.snapshot is None:
            return

        start_y, start_step, left_task_id, right_task_id = payload
        start_ms = task_boundary_timestamp_ms(
            self.snapshot.step_timestamps_ms,
            start_step,
            live_end_ms=self._live_end_ms(),
        )
        target_ms = start_ms + int(
            round(
                (int(event.y_root) - start_y)
                / HISTORY_BOUNDARY_DRAG_PIXELS_PER_SECOND
                * 1000.0
            )
        )
        boundary_step = self._nearest_valid_boundary_step(
            target_ms,
            left_task_id,
            right_task_id,
        )
        self._send_boundary_move(boundary_step, left_task_id, right_task_id)

    # ------------------------------- 底部单向时间轴 -------------------------------

    def _render_timeline(self, snapshot: LiveRecordingSnapshot) -> None:
        """把完整录制时长适配到当前宽度，并绘制任务区间和可拖动边界。"""

        canvas = self.timeline_canvas
        if canvas is None:
            return

        # ------------------------------- 计算整段适配坐标 -------------------------------

        live_end_ms = max(self._live_end_ms(), snapshot.last_timestamp_ms)
        self.timeline_live_end_ms = live_end_ms
        if self.timeline_clock_label is not None:
            self.timeline_clock_label.configure(
                text=format_live_precise_duration(live_end_ms)
            )
        if self.timeline_total_label is not None:
            self.timeline_total_label.configure(
                text=f"总时长 {format_live_duration(live_end_ms)}"
            )

        # 时间轴始终显示从 0 到当前录制末端的完整区间，不把早期任务滚出可视区域。
        visible_width = max(1, int(canvas.winfo_width()))
        self.timeline_scale_end_ms = max(1_000, live_end_ms)
        self.timeline_right_edge = max(
            self.timeline_left_padding + 1,
            visible_width - self.timeline_left_padding,
        )

        # 每轮先清理旧图元；窗口数量固定，Canvas item 不会随录制时长无限堆积。
        canvas.delete("all")
        self.timeline_boundary_payloads.clear()
        canvas.configure(scrollregion=(0, 0, visible_width, 80))

        # ------------------------------- 绘制刻度与基础轨道 -------------------------------

        self._draw_timeline_ticks(canvas, live_end_ms=live_end_ms)
        # 刻度文本、主轨道和任务条依次纵向排列；顶部预留足够空间避免字体上沿被 Canvas 裁掉。
        track_y_top = 27
        track_y_bottom = 43
        track_left = self.timeline_left_padding
        track_right = self.timeline_right_edge
        canvas.create_rectangle(
            track_left,
            track_y_top,
            track_right,
            track_y_bottom,
            fill="#E9ECFB",
            outline="#D7DEEF",
        )

        # ------------------------------- 绘制真实任务段 -------------------------------

        for segment_index, segment in enumerate(snapshot.task_segments):
            start_ms = task_boundary_timestamp_ms(
                snapshot.step_timestamps_ms,
                segment.start_step,
                live_end_ms=live_end_ms,
            )
            end_step = (
                snapshot.step_count if segment.end_step is None else segment.end_step
            )
            end_ms = task_boundary_timestamp_ms(
                snapshot.step_timestamps_ms,
                end_step,
                live_end_ms=live_end_ms,
            )

            # 活动段延伸到实时尾部；已结束段严格使用 end_step 的左闭右开边界。
            if segment.end_step is None:
                end_ms = live_end_ms

            start_x = self._timeline_x(start_ms)
            end_x = max(start_x + 2, self._timeline_x(end_ms))
            segment_width = end_x - start_x
            color = self._segment_color(segment, segment_index)
            fill = "#E57B56" if not segment.user_instruction.strip() else color

            # 任务段以独立细色条呈现在主轨道下方，避免重新堆成播放控件式粗进度条。
            canvas.create_rectangle(
                start_x,
                57,
                end_x,
                63,
                fill=fill,
                outline=fill,
            )

            label = segment.user_instruction.strip() or "未命名段"
            if segment_width >= 70:
                # 中等宽度只显示意图；空间足够时再附加起止时间，保持浏览器式细轨道紧凑。
                timeline_label = label
                if segment_width >= 170:
                    timeline_label = (
                        f"{label}  {format_live_duration(start_ms)} - "
                        f"{'进行中' if segment.end_step is None else format_live_duration(end_ms)}"
                    )

                # Canvas 文本不会自动裁剪到任务段，按可用像素估算字符数并主动截断。
                maximum_label_characters = max(4, int((segment_width - 6) // 7))
                if len(timeline_label) > maximum_label_characters:
                    timeline_label = (
                        timeline_label[: maximum_label_characters - 1] + "…"
                    )

                canvas.create_text(
                    start_x + 3,
                    67,
                    text=timeline_label,
                    fill="#A9551B"
                    if not segment.user_instruction.strip()
                    else TEXT,
                    font=("Microsoft YaHei UI", 8),
                    anchor="nw",
                )

        # ------------------------------- 绘制任务边界手柄 -------------------------------

        for boundary_index, (
            boundary_step,
            left_task_id,
            right_task_id,
        ) in enumerate(self._task_boundaries(snapshot)):
            boundary_ms = task_boundary_timestamp_ms(
                snapshot.step_timestamps_ms,
                boundary_step,
                live_end_ms=live_end_ms,
            )
            boundary_x = self._timeline_x(boundary_ms)
            tag = f"task_boundary_{boundary_index}"
            self.timeline_boundary_payloads[tag] = (
                left_task_id,
                right_task_id,
            )

            canvas.create_line(
                boundary_x,
                track_y_top + 2,
                boundary_x,
                track_y_bottom + 6,
                fill="#C2613F",
                width=1,
                tags=(tag, "task_boundary"),
            )
            canvas.create_rectangle(
                boundary_x - 4,
                track_y_top + 2,
                boundary_x + 4,
                track_y_top + 10,
                fill="#E57B56",
                outline="#E57B56",
                tags=(tag, "task_boundary"),
            )

        # ------------------------------- 绘制当前录制末端 -------------------------------

        live_x = self._timeline_x(live_end_ms)
        canvas.create_line(
            live_x,
            20,
            live_x,
            79,
            fill=_VIOLET,
            width=1,
        )

        # 实时末端通常落在轨道最右侧；文字向左展开，避免最后一个时间数字超出 Canvas。
        live_label_at_right_edge = live_x >= self.timeline_right_edge - 36
        canvas.create_text(
            live_x - 2 if live_label_at_right_edge else live_x,
            17,
            text=format_live_duration(live_end_ms),
            fill=_VIOLET,
            font=("Microsoft YaHei UI", 8, "bold"),
            anchor="se" if live_label_at_right_edge else "s",
        )

    def _draw_timeline_ticks(
        self,
        canvas: tk.Canvas,
        *,
        live_end_ms: int,
    ) -> None:
        """按可见宽度选择整洁刻度，并覆盖从零到实时末端的完整区间。"""

        # ------------------------------- 选择人类可读刻度 -------------------------------

        # 目标约十个刻度，再向上取整到 1/2/5 × 10^n，长短录制都不会文字重叠。
        duration_seconds = max(1.0, live_end_ms / 1000.0)
        rough_interval = duration_seconds / 9.0
        magnitude = 10.0 ** math.floor(math.log10(max(1.0, rough_interval)))
        normalized_interval = rough_interval / magnitude
        if normalized_interval <= 1.0:
            interval_multiplier = 1.0
        elif normalized_interval <= 2.0:
            interval_multiplier = 2.0
        elif normalized_interval <= 5.0:
            interval_multiplier = 5.0
        else:
            interval_multiplier = 10.0
        tick_interval_ms = max(
            1_000,
            int(round(interval_multiplier * magnitude * 1000.0)),
        )

        # ------------------------------- 绘制刻度线与时间文本 -------------------------------

        final_tick_ms = max(
            tick_interval_ms,
            int(math.ceil(live_end_ms / tick_interval_ms)) * tick_interval_ms,
        )
        for timestamp_ms in range(0, final_tick_ms + 1, tick_interval_ms):
            # 超出当前实时末端的最后一个向上取整刻度不再画出可视轨道。
            if timestamp_ms > self.timeline_scale_end_ms:
                break
            x = self._timeline_x(timestamp_ms)

            # 首尾刻度向轨道内部展开，避免 00:00 和末尾时间各被裁掉一半。
            if x <= self.timeline_left_padding + 1:
                text_anchor = "sw"
            elif x >= self.timeline_right_edge - 1:
                text_anchor = "se"
            else:
                text_anchor = "s"

            canvas.create_line(x, 20, x, 25, fill="#CBD5E1")
            canvas.create_text(
                x,
                17,
                text=format_live_duration(timestamp_ms),
                fill=MUTED,
                font=("Microsoft YaHei UI", 8),
                anchor=text_anchor,
            )

    def _timeline_x(self, timestamp_ms: int) -> float:
        """把会话毫秒坐标转换成时间轴 Canvas 横坐标。"""

        # ratio 把完整录制区间线性压缩到左右 padding 之间，早期任务永远保持可见。
        ratio = min(
            1.0,
            max(0.0, float(timestamp_ms) / float(self.timeline_scale_end_ms)),
        )
        return self.timeline_left_padding + ratio * (
            self.timeline_right_edge - self.timeline_left_padding
        )

    def _timeline_timestamp_ms(self, canvas_x: float) -> int:
        """把时间轴 Canvas 横坐标转换成非负会话毫秒坐标。"""

        # 横坐标先限制到可见轨道，再按当前整段比例还原为会话毫秒。
        track_width = max(1.0, self.timeline_right_edge - self.timeline_left_padding)
        ratio = min(
            1.0,
            max(0.0, (float(canvas_x) - self.timeline_left_padding) / track_width),
        )
        return int(round(ratio * self.timeline_scale_end_ms))

    def _task_boundaries(
        self,
        snapshot: LiveRecordingSnapshot,
    ) -> tuple[tuple[int, str | None, str | None], ...]:
        """列出每个可调整边界及其左右任务，不重复共享边界。"""

        segments = snapshot.task_segments
        return tuple(
            (right.start_step, left.task_id, right.task_id)
            for left, right in zip(segments, segments[1:])
            if left.end_step == right.start_step and right.start_step < snapshot.step_count
        )

    def _press_timeline_marker(self, event: tk.Event) -> None:
        # Resolve only on press; later redraws must not retarget an active drag.
        for tag in event.widget.gettags("current"):
            ids = self.timeline_boundary_payloads.get(tag)
            if ids is not None:
                self._start_timeline_boundary_drag(event, *ids)
                break

    def _start_timeline_boundary_drag(
        self,
        event: tk.Event,
        left_task_id: str | None,
        right_task_id: str | None,
    ) -> None:
        """开始拖动时间轴任务分界线。"""

        self.timeline_drag_payload = (left_task_id, right_task_id)
        self._drag_timeline_boundary(event)

    def _drag_timeline_boundary(self, event: tk.Event) -> None:
        """更新拖动辅助线和最近有效 Step 预览。"""

        if (
            self.timeline_drag_payload is None
            or self.timeline_canvas is None
            or self.snapshot is None
        ):
            return

        left_task_id, right_task_id = self.timeline_drag_payload
        canvas_x = float(self.timeline_canvas.canvasx(int(event.x)))
        target_ms = self._timeline_timestamp_ms(canvas_x)
        boundary_step = self._nearest_valid_boundary_step(
            target_ms,
            left_task_id,
            right_task_id,
        )
        boundary_ms = task_boundary_timestamp_ms(
            self.snapshot.step_timestamps_ms,
            boundary_step,
            live_end_ms=self.timeline_live_end_ms,
        )
        guide_x = self._timeline_x(boundary_ms)

        if self.timeline_drag_guide_id is not None:
            self.timeline_canvas.delete(self.timeline_drag_guide_id)
        self.timeline_drag_guide_id = self.timeline_canvas.create_line(
            guide_x,
            10,
            guide_x,
            86,
            fill=INK,
            width=2,
            dash=(4, 3),
        )
        self.set_status(f"边界预览：Step {boundary_step}")

    def _finish_timeline_boundary_drag(self, event: tk.Event) -> None:
        """释放时间轴手柄后提交吸附到的 Step 边界。"""

        payload = self.timeline_drag_payload
        self.timeline_drag_payload = None
        if self.timeline_canvas is not None and self.timeline_drag_guide_id is not None:
            self.timeline_canvas.delete(self.timeline_drag_guide_id)
        self.timeline_drag_guide_id = None

        if payload is None or self.timeline_canvas is None or self.snapshot is None:
            return

        left_task_id, right_task_id = payload
        canvas_x = float(self.timeline_canvas.canvasx(int(event.x)))
        boundary_step = self._nearest_valid_boundary_step(
            self._timeline_timestamp_ms(canvas_x),
            left_task_id,
            right_task_id,
        )
        self._send_boundary_move(boundary_step, left_task_id, right_task_id)

    def _boundary_step(
        self,
        left_task_id: str | None,
        right_task_id: str | None,
    ) -> int:
        """读取左右任务当前共享或临空边界 Step。"""

        if self.snapshot is None:
            return 0

        by_id = {segment.task_id: segment for segment in self.snapshot.task_segments}
        if right_task_id is not None:
            return by_id[right_task_id].start_step
        if left_task_id is not None:
            left = by_id[left_task_id]
            return self.snapshot.step_count if left.end_step is None else left.end_step
        raise ValueError("task boundary requires a left or right task")

    def _nearest_valid_boundary_step(
        self,
        target_timestamp_ms: int,
        left_task_id: str | None,
        right_task_id: str | None,
    ) -> int:
        """把拖动时间吸附到 Step，并限制在相邻任务允许范围内。"""

        if self.snapshot is None:
            return 0

        boundary_step = nearest_task_boundary_step(
            self.snapshot.step_timestamps_ms,
            target_timestamp_ms,
            live_end_ms=self._live_end_ms(),
        )
        minimum_step, maximum_step = self._boundary_step_limits(
            left_task_id,
            right_task_id,
        )
        return max(minimum_step, min(boundary_step, maximum_step))

    def _boundary_step_limits(
        self,
        left_task_id: str | None,
        right_task_id: str | None,
    ) -> tuple[int, int]:
        """返回移动边界在不穿越相邻任务时允许的闭区间。"""

        if self.snapshot is None:
            return 0, 0

        by_id = {segment.task_id: segment for segment in self.snapshot.task_segments}
        left, right = by_id.get(left_task_id), by_id.get(right_task_id)
        if not left or not right or left.end_step != right.start_step:
            return 0, 0
        end = self.snapshot.step_count if right.end_step is None else right.end_step
        if right.start_step >= end or left.start_step >= right.start_step:
            return right.start_step, right.start_step
        return left.start_step + 1, end - 1

    def _send_boundary_move(
        self,
        boundary_step: int,
        left_task_id: str | None,
        right_task_id: str | None,
    ) -> None:
        """向录制子进程发布一个结构化任务边界调整命令。"""

        if not left_task_id or not right_task_id or self.snapshot is None:
            return
        lo, hi = self._boundary_step_limits(left_task_id, right_task_id)
        if not lo <= boundary_step <= hi or lo == hi or boundary_step == self._boundary_step(left_task_id, right_task_id):
            self.set_status("任务边界未改变")
            return
        if not self.send_command(
            "task_move_boundary",
            {
                "boundary_step": int(boundary_step),
                "left_task_id": left_task_id,
                "right_task_id": right_task_id,
            },
        ):
            return
        self.set_status(f"任务边界已发送：Step {boundary_step}")

    # ------------------------------- 快捷标注圆盘 -------------------------------

    def _radial_action_items(self) -> tuple[RadialAction, ...]:
        presets = normalize_task_presets(self._current_intent_presets())
        silent = getattr(self, "_context_only", False)
        pending = getattr(self, "_pending_wheel_task", None)
        selected = pending[0] if pending is not None else None
        return (
            *(RadialAction(text, "preset", text, active=selected == i)
              if text else RadialAction("添加任务", "empty") for i, text in enumerate(presets)),
            RadialAction("手写任务", "custom", pending[1] if selected == 4 else "", active=selected == 4),
            RadialAction("未命名段", "unlabeled", active=selected == 5),
            RadialAction("恢复监督" if silent else "静默", "context_only", active=silent),
        )

    def _remember_external_foreground_window(self) -> int | None:
        """记住最近获得焦点的非录制器窗口，并返回当前可用恢复目标。"""

        # ------------------------------- 查询当前前台窗口 -------------------------------

        if getattr(self, "_record_target", None):
            hwnd, pid = self._record_target
            self.last_external_foreground_window = hwnd if windows_window_process_id(hwnd) == pid else None
            return self.last_external_foreground_window
        foreground_window = windows_foreground_window()
        foreground_process_id = windows_window_process_id(foreground_window)

        # 工作台任一 Toplevel 获得焦点时保留旧目标，不能把恢复目标覆盖成录制器自己。
        if (
            foreground_window is not None
            and foreground_process_id is not None
            and foreground_process_id != os.getpid()
        ):
            self.last_external_foreground_window = foreground_window

        return self.last_external_foreground_window

    @classmethod
    def preview(cls, root, *, empty=False):
        """The production wheel with a disposable in-memory task list, no recorder."""
        width, height = root.winfo_screenwidth(), root.winfo_screenheight()
        slots = () if empty else DNF_TASK_PRESETS
        def snapshot(text):
            active = () if text is None else (LiveTaskSegment("demo", 0, None, text, "active", TASK_COLORS[0]),)
            return LiveRecordingSnapshot((), (), active, slots, "")
        def simulate(command, data):
            if command == "task_switch":
                value = data["user_instruction"]
                demo.snapshot = snapshot(value)
                demo._preview_text = f"试用中 · 当前任务：{value[:18] or '未命名段'}"
            elif command == "set_intent_presets":
                demo._preview_text = "演示槽位已更新 · 关闭后不保存"
            elif command == "set_context_only":
                demo._preview_text = "试用中 · 静默，仅留上下文" if data["enabled"] else "试用中 · 已恢复监督"
            return True
        demo = cls(root, session_dir=Path.cwd(),
                   viewport=dict(left=0, top=0, width=width, height=height),
                   annotation_hotkey="F8", replacing_existing_session=False,
                   send_command=simulate, post_ui_callback=lambda callback: root.after_idle(callback),
                   on_hotkey_changed=lambda _: None, show_in_screenshots=True)
        demo.snapshot = snapshot(None if empty else slots[0])
        demo._open_radial(preview=True)
        return demo

    def _open_radial(self, *, preview=False) -> None:
        """Open once. F8 repeats refocus the same wheel; only Esc ends interaction."""
        if self.closed or self.finishing:
            return
        if self.quick_editor_frame is not None:
            self.quick_editor_entry.focus_set()
            self.quick_editor_frame.error("请先保存或取消编辑")
            return
        if self.quick_deck is not None:
            self.quick_deck.cancel()
        if self.radial_window is not None:
            self.radial_window.lift()
            (self.radial_intent_entry or self.radial_window).focus_force()
            return
        if not preview and getattr(self, "_record_target", None):
            # A hotkey can already be in the UI queue when focus changes.
            self._refresh_focus()
            if self.finishing or not self._annotation_available or not self._target_in_front():
                return

        self._radial_preview = preview
        self._pending_wheel_task = None
        screen = virtual_screen_bounds(self.root)
        bounds = self.layout.radial_bounds
        if preview:
            point = (self.capture_left + self.capture_width//2, self.capture_top + self.capture_height//2)
            if self.root.winfo_viewable():
                point = (self.root.winfo_rootx() + self.root.winfo_width()//2,
                         self.root.winfo_rooty() + self.root.winfo_height()//2)
            self.radial_restore_foreground_window = None
            self.radial_restore_cursor_position = None
            window = tk.Toplevel(self.root)
            window.title("GuiPilot · Wheel")
            if self.root.winfo_viewable():
                window.transient(self.root)
            window.resizable(False, False)
            window.configure(bg=_NIGHT)
            self.radial_key = _NIGHT
        else:
            try:
                point = windows_cursor_position()
            except OSError as exc:
                self.set_status(f"无法读取标注圆盘位置：{exc}")
                return
            self.radial_restore_foreground_window = self._remember_external_foreground_window()
            self.radial_restore_cursor_position = point
            self.radial_key = "#010203"
            # Creating the HWND for SetWindowDisplayAffinity calls
            # update_idletasks(). Never map it until wheel_open is enqueued.
            window = tk.Toplevel(self.root)
            window.withdraw()
        self.radial_window = window
        try:
            window.bind("<KeyPress-Escape>", self._begin_wheel_exit)
            window.bind("<KeyRelease-Escape>", lambda _: self._cancel_wheel())
            if not preview and not self.paused and not self._set_wheel_clock(True):
                self._close_radial()
                return
            if not preview:
                self._configure_overlay_window(window, background=self.radial_key)
            self._mount_radial(window, preview, point, bounds, screen)
        except Exception:
            # 任何绘图或激活失败都不能留下没有退出入口的冻结状态。
            self._close_radial()
            raise

    def _mount_radial(self, window, preview, point, bounds, screen):
        if not preview:
            try:
                window.attributes("-transparentcolor", self.radial_key)
            except tk.TclError:
                window.attributes("-alpha", .98)

        window.protocol("WM_DELETE_WINDOW", self._close_radial if preview else lambda: None)
        self.radial_actions = self._radial_action_items()
        if preview:
            anchor = point
        else:
            # A toolbar can sit on the adjacent display. Anchor to the
            # closest point inside the selected area, not the toolbar.
            x, y, width, height = bounds
            anchor = (max(x, min(x+width-1, point[0])), max(y, min(y+height-1, point[1])))
        self._wheel_screen = next(
            (rect for rect in desktop_monitor_rectangles(self.root)
             if rect[0] <= anchor[0] < rect[2] and rect[1] <= anchor[1] < rect[3]), screen)
        self._wheel_anchor = point
        self._wheel_size = wheel_size(bounds, self._wheel_screen, float(window.tk.call("tk", "scaling")))
        self._show_wheel()
        window.bind("<Button-3>", self._secondary_wheel)
        window.bind("<KeyPress>", self._wheel_key_down)
        window.bind("<KeyRelease>", self._wheel_key_up)
        if not preview:
            window.deiconify()
        window.update_idletasks()
        window.lift()
        window.grab_set()
        if not preview:
            windows_activate_window(int(window.winfo_id()))
        window.focus_force()

    def _show_wheel(self):
        window = self.radial_window
        for child in window.winfo_children():
            child.destroy()
        self.radial_intent_entry = self.radial_intent_error_label = None
        self.radial_selected_index = self._wheel_key = None
        self._wheel_keyboard_selection = False
        self._wheel_exiting = False
        self._pressed_sector = -1
        self.radial_actions = self._radial_action_items()
        n = self._wheel_size
        self._position_wheel(n+48 if self._radial_preview else n, n+132 if self._radial_preview else n)
        window.configure(bg=self.radial_key)
        if self._radial_preview:
            tk.Label(window, text="任务圆盘  ·  试用", fg=SURFACE, bg=_NIGHT,
                     font=("Microsoft YaHei UI", -18, "bold")).pack(pady=(14, 1))
            self._preview_hint = tk.Label(window, text=getattr(self, "_preview_text", "演示数据，不会开始录制或写入会话"),
                                          fg="#A7B3DB", bg=_NIGHT, font=("Microsoft YaHei UI", -13))
            self._preview_hint.pack(pady=(0, 8))
        canvas = tk.Canvas(window, width=n, height=n, background=self.radial_key,
                           highlightthickness=0, borderwidth=0, cursor="hand2")
        self.radial_canvas = canvas
        canvas.pack()
        if self._radial_preview:
            tk.Label(window, text="1–4 快选    ·    5 静默    ·    右键编辑    ·    Esc 退出",
                     fg="#CAD6FA", bg=_NIGHT, font=("Microsoft YaHei UI", -14)).pack(pady=9)
        canvas.bind("<Motion>", self._on_radial_mouse_motion)
        canvas.bind("<ButtonPress-1>", self._on_radial_mouse_press)
        canvas.bind("<ButtonRelease-1>", self._on_radial_mouse_release)
        canvas.bind("<Leave>", self._on_radial_leave)
        self._draw_radial()
        window.update_idletasks()
        self.radial_center_screen = (canvas.winfo_rootx() + n//2, canvas.winfo_rooty() + n//2)
        canvas.focus_set()

    def _position_wheel(self, width, height):
        bounds = self.layout.radial_bounds
        if self._radial_preview:
            left, top, right, bottom = self._wheel_screen
            bounds = (left, top, right-left, bottom-top)
        x, y = place(bounds, self._wheel_screen, self._wheel_anchor, width, height)
        # Tk interprets -X as distance from the right edge. "+-X" is absolute.
        self.radial_window.geometry(f"{width}x{height}+{x}+{y}")

    def _draw_radial(self):
        if self.radial_canvas is not None:
            self.radial_background_photo = draw_wheel(
                self.radial_canvas, self.radial_actions, self.radial_selected_index, self._wheel_size)

    def _sync_radial_actions(self):
        """Refresh only changed state, never replace an open editor or reset focus."""
        if self.radial_canvas is None:
            return
        actions = self._radial_action_items()
        if actions != self.radial_actions:
            self.radial_actions = actions
            self._draw_radial()
        if self._radial_preview and hasattr(self, "_preview_text"):
            self._preview_hint.configure(text=self._preview_text)

    def _highlight(self, index):
        if index != self.radial_selected_index:
            self.radial_selected_index = index
            self._draw_radial()

    def _pick_wheel(self, event):
        return pick(event.x, event.y, self._wheel_size, len(self.radial_actions))

    def _on_radial_mouse_motion(self, event):
        if self._wheel_key is None and not self._wheel_exiting:
            self._wheel_keyboard_selection = False
            index = self._pick_wheel(event)
            self._highlight(None if index == -1 else index)

    def _on_radial_leave(self, _event):
        if not self._wheel_keyboard_selection:
            self._highlight(None)

    def _on_radial_mouse_press(self, event):
        self._pressed_sector = self._pick_wheel(event)
        self._wheel_key = None
        self._on_radial_mouse_motion(event)

    def _on_radial_mouse_release(self, event):
        # Ignore a release inherited from the game or a drag across sectors.
        pressed, self._pressed_sector = self._pressed_sector, -1
        hit = self._pick_wheel(event)
        if pressed != hit or hit == -1:
            return
        self._highlight(hit)
        self._confirm_radial_selection()

    def _secondary_wheel(self, event):
        if event.widget is self.radial_canvas and not self._wheel_exiting:
            hit = self._pick_wheel(event)
            if hit is not None and 0 <= hit < 4:
                self._show_radial_intent_editor(hit)
            return "break"

    def _begin_wheel_exit(self, _event):
        self._wheel_exiting = True
        self._wheel_key = None
        self._pressed_sector = -1
        return "break"

    def _cancel_wheel(self):
        # Opening a wheel or hovering can never change the timeline. Only
        # deliberate Esc commits the last still-selected task, not teardown.
        self._wheel_exiting = True
        pending = self._pending_wheel_task
        if pending is not None and not self.closed and not self.finishing:
            if self.radial_intent_entry is None and (self._radial_preview or self._wheel_started_ns is None):
                if not self._switch_task(pending[1]):
                    self._wheel_exiting = False
                    return "break"
                self._pending_wheel_task = None
            elif self.radial_intent_entry is not None:
                self._pending_wheel_task = None
        self._close_radial(commit_task=True)
        return "break"

    def _wheel_key_down(self, event):
        if self.radial_canvas is None or self._wheel_key is not None or self._wheel_exiting:
            return
        key = event.keysym
        if key in ("Left", "Up", "Right", "Down"):
            return self._move_radial_selection(-1 if key in ("Left", "Up") else 1)
        digit = key.removeprefix("KP_")
        # On Win32 Tk bit 0x08 is set even for a plain number with Num Lock.
        if digit in ("1", "2", "3", "4", "5") and not event.state & 0x20005:
            self._wheel_keyboard_selection = True
            self._highlight(len(self.radial_actions) - 1 if digit == "5" else int(digit) - 1)
        elif key not in ("Return", "KP_Enter"):
            return
        elif self.radial_selected_index is None:
            # Closing the handwriting editor (or moving into the centre)
            # clears hover, not the staged choice. Enter still deselects it.
            if self._pending_wheel_task is None:
                return
            self._wheel_keyboard_selection = True
            self._highlight(self._pending_wheel_task[0])
        self._wheel_key = key
        return "break"

    def _wheel_key_up(self, event):
        if self.radial_canvas is not None and event.keysym == self._wheel_key:
            self._wheel_key = None
            self._confirm_radial_selection()
            return "break"

    def _move_radial_selection(self, direction: int) -> str:
        """用上下方向键循环选择可用扇区，并返回 Tk 的事件中止标记。"""

        # ------------------------------- 收集可选动作 -------------------------------

        enabled_indices = tuple(
            index for index, action in enumerate(self.radial_actions) if action.enabled
        )
        if not enabled_indices:
            return "break"

        # ------------------------------- 计算下一选区 -------------------------------

        if self.radial_selected_index not in enabled_indices:
            selected_position = -1 if int(direction) > 0 else 0
        else:
            selected_position = enabled_indices.index(self.radial_selected_index)

        step = 1 if int(direction) > 0 else -1
        self._wheel_keyboard_selection = True
        self.radial_selected_index = enabled_indices[
            (selected_position + step) % len(enabled_indices)
        ]
        self._draw_radial()
        return "break"


    def _confirm_radial_selection(self) -> None:
        """Stage one task, or deselect it. Silence and preset edits are independent."""

        selected_index = self.radial_selected_index
        actions = self.radial_actions

        if self._wheel_exiting or selected_index is None or not 0 <= selected_index < len(actions):
            return

        action = actions[selected_index]
        if not action.enabled:
            self.set_status("当前圆盘动作不可用")
            return

        if action.active and action.action != "context_only":
            self._stage_wheel_task(None)
            return
        if action.action in ("custom", "empty"):
            self._show_radial_intent_editor(selected_index if action.action == "empty" else None)
            return

        if action.action == "context_only":
            enabled = not self._context_only
            if self.send_command("set_context_only", {"enabled": enabled}):
                self._context_only = enabled
                self._wheel_notice_until = time.monotonic() + 2
                self.set_status("静默 · 仅留上下文" if enabled else "已恢复监督")
                self._sync_radial_actions()
            return

        self._stage_wheel_task((selected_index, action.user_instruction))

    def _stage_wheel_task(self, pending):
        self._pending_wheel_task = pending
        label = "未选择 · Esc 原样返回" if pending is None else f"待切换：{pending[1][:16] or '未命名段'} · Esc 生效"
        self._wheel_notice_until = time.monotonic() + 3
        self.set_status(label)
        if self._radial_preview:
            self._preview_text = "试用 · " + label
        self._sync_radial_actions()

    def _show_radial_intent_editor(self, slot=None):
        window = self.radial_window
        if window is None:
            return
        self._wheel_key = None
        self._editing_slot = slot
        self.radial_canvas = self.radial_background_photo = None
        for child in window.winfo_children():
            child.destroy()
        preview = self._radial_preview
        left, top, right, bottom = self._wheel_screen
        width = min(right-left, max(460, self._wheel_size + 56))
        height = min(bottom-top, max(322, self._wheel_size - 20))
        self._position_wheel(width, height)
        window.configure(bg=_NIGHT)
        body = tk.Frame(window, bg=_NIGHT, padx=20, pady=18)
        body.pack(fill="both", expand=True)
        title = "手写任务" if slot is None else f"编辑快捷任务  {slot+1:02}"
        header = tk.Frame(body, bg=_NIGHT)
        header.pack(fill="x")
        tk.Label(header, text=title + ("   ·   试用" if preview else ""), bg=_NIGHT, fg=SURFACE,
                 font=("Microsoft YaHei UI", -19, "bold")).pack(side="left")
        count = tk.Label(header, bg=_NIGHT, fg="#97E7D9", font=("Microsoft YaHei UI", -13))
        count.pack(side="right")
        subtitle = ("选中后按 Esc 生效，再选一次可取消" if slot is None else "保存只修改此槽位，不切换当前任务")
        tk.Label(body, text=subtitle, bg=_NIGHT, fg="#B6C4E9",
                 font=("Microsoft YaHei UI", -13)).pack(anchor="w", pady=(4, 12))
        controls = tk.Frame(body, bg=_NIGHT)
        controls.pack(side="bottom", fill="x")
        error = tk.Label(body, text="", bg=_NIGHT, fg="#FFB9B2", font=("Microsoft YaHei UI", -13), anchor="w")
        error.pack(side="bottom", fill="x", pady=(5, 9))

        def changed():
            count.configure(text=f"{len(field.value())} 字")
            error.configure(text="回车换行  ·  Ctrl+Enter 确认", fg="#A6B8DE")

        value = "" if slot is None else self.radial_actions[slot].user_instruction
        field = TaskTextField(body, value, self._confirm_radial_intent, dark=True, changed=changed)
        field.pack(fill="both", expand=True)
        changed()

        def button(text, command, side, fill="#29335E", color="#E5ECFF"):
            b = RoundedButton(controls, text, command, primary=False)
            b.configure(background=fill, foreground=color, activeforeground=color,
                        highlightbackground=fill, activebackground="#AEF5E6" if color == _NIGHT else "#394877")
            b.pack(side=side, padx=3)
        button("返回", self._show_wheel, "left")
        button("选中任务" if slot is None else "保存槽位", self._confirm_radial_intent,
               "right", "#72E6CE", _NIGHT)
        if slot is not None and self.radial_actions[slot].user_instruction:
            button("清空", lambda: self._save_wheel_slot(""), "right", "#452946", "#FFBAC1")
        self.radial_intent_entry, self.radial_intent_error_label = field.text, error
        field.text.focus_force()

    def _save_wheel_slot(self, value):
        values = list(normalize_task_presets(self._current_intent_presets()))
        index = self._editing_slot
        if value and any(v == value for i, v in enumerate(values) if i != index):
            self.radial_intent_error_label.configure(text="这个任务已在其他槽位", fg="#FFB9B2")
            return
        values[index] = value
        if not self._publish_intent_presets(values):
            self.radial_intent_error_label.configure(text="未能发送修改，请重试", fg="#FFB9B2")
            return
        if self._pending_wheel_task is not None and self._pending_wheel_task[0] == index:
            self._stage_wheel_task(None)
        self.set_status(f"快捷任务 {index + 1} 已更新")
        self._show_wheel()

    def _confirm_radial_intent(self):
        entry = self.radial_intent_entry
        if entry is None or self._wheel_exiting:
            return
        value = entry.get("1.0", "end-1c").strip()
        if not value:
            self.radial_intent_error_label.configure(text="请先填写任务内容", fg="#FFB9B2")
            entry.focus_force()
            return
        if self._editing_slot is not None:
            self._save_wheel_slot(value)
        else:
            self._stage_wheel_task((4, value))
            self._show_wheel()

    def _switch_task(self, user_instruction: str) -> bool:
        """在当前提交边界开始命名或未命名任务段。"""

        segment_count = 0 if self.snapshot is None else len(self.snapshot.task_segments)
        if not self.send_command(
            "task_switch",
            {
                "user_instruction": str(user_instruction).strip(),
                "color": TASK_COLORS[segment_count % len(TASK_COLORS)],
                "notes": "",
            },
        ):
            return False
        self._wheel_notice_until = time.monotonic() + 2
        self.set_status(f"切换任务已发送：{user_instruction[:15] or '未命名段'}")
        return True

    def _set_wheel_clock(self, freeze: bool, *, commit_task: bool = False) -> bool:
        """Publish one clock edge and reflect it locally only when acknowledged by the queue."""
        boundary_ns = time.perf_counter_ns()
        command = "wheel_open" if freeze else "wheel_close"
        data = {"boundary_perf_ns": boundary_ns}
        if not freeze and commit_task and self._pending_wheel_task is not None:
            data["task"] = self._pending_wheel_task[1]
            count = len(self.snapshot.task_segments) if self.snapshot is not None else 0
            data["color"] = TASK_COLORS[count % len(TASK_COLORS)]
        try:
            sent = self.send_command(command, data)
        except Exception:
            sent = False
        if not sent:
            self._wheel_clock_error = (
                "标注计时未冻结，圆盘未打开" if freeze else "恢复计时失败，请再按 Esc"
            )
            self.set_status(self._wheel_clock_error)
            return False

        self._wheel_clock_error = ""
        if freeze:
            self._wheel_started_ns = boundary_ns
            self.set_status("计时已冻结 · Esc 返回游戏")
        else:
            # 仅移动时钟原点，避免多次打开时累计逐次取整误差。
            self.visible_clock_anchor_perf += (boundary_ns - self._wheel_started_ns) / 1_000_000_000
            self._wheel_started_ns = None
            self.set_status(self._focus_caption())
        self._paint_clock_stage()
        return True

    def _close_radial(self, *, commit_task: bool = False) -> None:
        """幂等销毁模态标注窗口，并恢复进入标注前的焦点与光标。"""

        if self.radial_window is None:
            return

        # ------------------------------- 冻结并清空恢复目标 -------------------------------

        restore_window = self.radial_restore_foreground_window
        restore_cursor = self.radial_restore_cursor_position
        if getattr(self, "_record_target", None) and not self._target_in_front():
            # Do not reclaim the cursor or foreground after an intentional
            # switch away from the wheel, or if the target HWND was recycled.
            restore_window = restore_cursor = None

        # Move the pointer back while the overlay still owns the foreground.
        if restore_cursor is not None:
            windows_set_cursor_position(restore_cursor)

        if getattr(self, "_wheel_started_ns", None) is not None:
            if self.closed or self.finishing:
                # 子进程退出/收尾，不再向其投递命令。
                self._wheel_started_ns = None
            else:
                # 先撤下浮层再恢复采图，调试模式允许浮层入镜时也不会拍到圆盘本身。
                self.radial_window.withdraw()
                if not self._set_wheel_clock(False, commit_task=commit_task):
                    # 不能静默把焦点还给游戏：保留圆盘和原始恢复点以便 Esc 重试。
                    self._wheel_exiting = False
                    self.radial_window.deiconify()
                    self.radial_window.grab_set()
                    (self.radial_intent_entry or self.radial_window).focus_force()
                    return
        self.radial_restore_foreground_window = None
        self.radial_restore_cursor_position = None

        # ------------------------------- 释放 Tk 模态窗口 -------------------------------

        window = self.radial_window
        if window is not None:
            try:
                window.grab_release()
            except Exception:
                pass
            try:
                window.destroy()
            except Exception:
                pass

        self.radial_window = None
        self.radial_canvas = None
        self.radial_background_photo = None
        self.radial_actions = ()
        self._pending_wheel_task = None
        self.radial_selected_index = None
        self.radial_intent_entry = None
        self.radial_intent_error_label = None

        # ------------------------------- 恢复外部交互状态 -------------------------------

        # 先恢复光标，再激活旧窗口；目标应用收到焦点时看到的就是打开圆盘前的完整输入状态。
        if restore_window is not None:
            windows_activate_window(restore_window)

    # ------------------------------- 快捷键偏好设置 -------------------------------

    def _open_settings(self) -> None:
        """配置全局功能键；四个常用意图直接在固定左栏维护。"""

        if self.settings_window is not None:
            self.settings_window.lift()
            return

        # ------------------------------- 创建设置窗口 -------------------------------

        window = tk.Toplevel(self.root)
        window.title("实时标注设置")
        window.attributes("-topmost", True)
        window.resizable(False, False)
        window.geometry(self._dialog_geometry(width=420, height=190))
        # 设置窗遵循与四块常驻浮层相同的截图策略，调试截图不会只缺少弹窗内容。
        if not self.show_in_screenshots:
            windows_exclude_window_from_capture(window)

        body = tk.Frame(window, background=SURFACE, padx=20, pady=18)
        body.pack(fill="both", expand=True)
        tk.Label(
            body,
            text="圆盘快捷键",
            foreground=INK,
            background=SURFACE,
            font=("Microsoft YaHei UI", 10, "bold"),
        ).pack(anchor="w")

        hotkey_value = tk.StringVar(value=self.annotation_hotkey)
        hotkey_box = ttk.Combobox(
            body,
            textvariable=hotkey_value,
            values=RECORDER_ANNOTATION_HOTKEYS,
            state="readonly",
            width=10,
        )
        hotkey_box.pack(anchor="w", pady=(7, 14))

        tk.Label(
            body,
            text="常用意图可直接在录制左栏编辑和拖动排序。",
            foreground=MUTED,
            background=SURFACE,
            font=("Microsoft YaHei UI", 9),
        ).pack(anchor="w")

        actions = tk.Frame(body, background=SURFACE)
        actions.pack(fill="x", pady=(18, 0))

        def save_settings() -> None:
            try:
                hotkey = normalize_recorder_annotation_hotkey(hotkey_value.get())
                previous_hotkey = self.annotation_hotkey

                # 先验证本机能注册新热键，再让录制进程同步 Raw Input 过滤键。
                self._replace_global_hotkey(hotkey)
                if self.hotkey_registration_error:
                    raise RuntimeError(self.hotkey_registration_error)

                if not self.send_command(
                    "set_annotation_hotkey",
                    {"hotkey": hotkey},
                ):
                    # 控制命令未发布时恢复旧热键，不能让覆盖层和录制进程过滤不同按键。
                    self._replace_global_hotkey(previous_hotkey)
                    raise RuntimeError("录制进程未接受新的实时标注快捷键")

                # 本轮录制与覆盖层同步成功后，才保存跨会话偏好并更新主录制页。
                save_live_annotation_preferences(
                    LiveAnnotationPreferences(hotkey=hotkey)
                )
                self.on_hotkey_changed(hotkey)
            except Exception as exc:
                messagebox.showerror(
                    "设置保存失败",
                    str(exc),
                    parent=window,
                )
                return

            self._close_settings()
            self.set_status(f"实时标注快捷键已更新为 {hotkey}")

        self._toolbar_button(
            actions,
            text="取消",
            command=self._close_settings,
        ).pack(side="right")
        self._toolbar_button(
            actions,
            text="保存",
            command=save_settings,
        ).pack(side="right", padx=(0, 8))

        window.protocol("WM_DELETE_WINDOW", self._close_settings)
        self.settings_window = window

    def _close_settings(self) -> None:
        """销毁实时标注设置窗口。"""

        if self.settings_window is not None:
            try:
                self.settings_window.destroy()
            except Exception:
                pass
        self.settings_window = None

    def _dialog_geometry(self, *, width: int, height: int) -> str:
        """把临时设置窗定位在顶部控制条下方并限制到虚拟桌面。"""

        screen_left, screen_top, screen_right, screen_bottom = virtual_screen_bounds(
            self.root
        )
        x = max(
            screen_left,
            min(self.capture_left, screen_right - int(width)),
        )
        y = max(
            screen_top,
            min(self.capture_top + 68, screen_bottom - int(height)),
        )
        return f"{int(width)}x{int(height)}{x:+d}{y:+d}"

    # ------------------------------- 全局功能键生命周期 -------------------------------

    def _replace_global_hotkey(self, hotkey: str) -> None:
        """注销旧功能键并注册新功能键；失败时尝试恢复旧值。"""

        normalized = normalize_recorder_annotation_hotkey(hotkey)
        previous_hotkey = self.annotation_hotkey

        if self.global_hotkey is not None:
            self.global_hotkey.close()
            self.global_hotkey = None

        try:
            self.global_hotkey = WindowsGlobalHotkey(
                normalized,
                on_pressed=lambda: self.post_ui_callback(self._open_radial),
            ).start()
        except Exception as exc:
            self.hotkey_registration_error = f"全局快捷键 {normalized} 注册失败：{exc}"

            # 设置窗口切换失败时恢复此前已经可用的快捷键，录制仍可继续标注。
            if normalized != previous_hotkey:
                try:
                    self.global_hotkey = WindowsGlobalHotkey(
                        previous_hotkey,
                        on_pressed=lambda: self.post_ui_callback(self._open_radial),
                    ).start()
                except Exception:
                    self.global_hotkey = None
            return

        self.annotation_hotkey = normalized
        self.hotkey_registration_error = ""
        if self.hotkey_button is not None:
            self.hotkey_button.configure(text=f"标注  {normalized}")
        if self.quick_header is not None:
            self.quick_header.hotkey = normalized
            self.quick_header.redraw()
