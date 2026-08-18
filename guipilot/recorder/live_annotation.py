"""录制期间的快捷意图、任务历史、单向时间轴和模态标注圆盘。"""

from __future__ import annotations

import math
import os
import time
import tkinter as tk
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageDraw, ImageTk

from .constants import RECORDER_ANNOTATION_HOTKEYS, TASK_COLORS
from .desktop_geometry import (
    virtual_screen_bounds,
    windows_exclude_window_from_capture,
)
from .desktop_widgets import (
    RoundedButton,
    antialiased_rounded_rectangle_photo,
    widget_background,
)
from .live_annotation_hotkey import (
    WindowsGlobalHotkey,
    radial_sector_index,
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


# 覆盖层轮询只读取新增 JSONL 和变化后的 session.json，不执行图像目录扫描。
LIVE_ANNOTATION_REFRESH_INTERVAL_MS = 180

# 右侧历史卡片纵向拖动时，每 18 个屏幕像素对应一秒时间位移。
HISTORY_BOUNDARY_DRAG_PIXELS_PER_SECOND = 18.0

# 录制覆盖层采用与设计稿一致的四个常用意图槽。
LIVE_INTENT_PRESET_COUNT = 4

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


@dataclass(frozen=True, slots=True)
class RadialAction:
    """圆盘一个扇区的显示文本和确认行为。"""

    # label 是扇区内显示的短文本。
    label: str

    # action 标识切换预设、即时输入、结束当前段或开始未命名段。
    action: str

    # user_instruction 只在预设任务动作中非空。
    user_instruction: str = ""

    # enabled=False 的扇区仍保留稳定位置，但释放时不会发送命令。
    enabled: bool = True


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


class QuickIntentRow(tk.Canvas):
    """绘制一条圆角快捷意图卡片，并区分切换、编辑和排序点击区。"""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        preset_index: int,
        on_activate: Callable[[int], None],
        on_edit: Callable[[int], None],
        on_drag_start: Callable[[tk.Event, int], None],
        on_drag_finish: Callable[[tk.Event], None],
    ) -> None:
        # ------------------------------- 保存业务回调 -------------------------------

        # preset_index 固定绑定这一行的位置；排序只改变文本顺序，不重建交互语义。
        self.preset_index = int(preset_index)
        self.on_activate = on_activate
        self.on_edit = on_edit
        self.on_drag_start = on_drag_start
        self.on_drag_finish = on_drag_finish

        # text/active/hovered 是重绘所需的全部轻量状态。
        self.text = ""
        self.active = False
        self.hovered = False
        self.dragging = False
        self.row_background = widget_background(parent)

        # 两个 PhotoImage 分别保存抗锯齿卡片背景和编号徽标。
        self.row_photo: ImageTk.PhotoImage | None = None
        self.badge_photo: ImageTk.PhotoImage | None = None

        # ------------------------------- 创建单行 Canvas -------------------------------

        super().__init__(
            parent,
            height=46,
            background=self.row_background,
            highlightthickness=0,
            borderwidth=0,
            cursor="hand2",
        )

        # 尺寸与 hover 变化只重绘少量矢量图元，不创建原生方形子按钮。
        self.bind("<Configure>", self._redraw)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Motion>", self._on_motion)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)

    def set_content(self, text: str, *, active: bool) -> None:
        """更新显示文本和活动任务高亮。"""

        resolved_text = str(text)
        resolved_active = bool(active)
        if self.text == resolved_text and self.active == resolved_active:
            return

        self.text = resolved_text
        self.active = resolved_active
        self._redraw()

    def _redraw(self, _event: tk.Event | None = None) -> None:
        """绘制圆角行、编号徽标、铅笔和六点拖动柄。"""

        # ------------------------------- 解析当前配色 -------------------------------

        width = max(1, int(self.winfo_width()))
        height = max(1, int(self.winfo_height()))
        row_fill = (
            "#EDF5FF" if self.active else "#F7FAFE" if self.hovered else "#FFFFFF"
        )
        row_border = "#4D97EC" if self.active else "#C9D8EA"

        # ------------------------------- 绘制圆角卡片 -------------------------------

        self.delete("all")
        self.row_photo = antialiased_rounded_rectangle_photo(
            self,
            width=width,
            height=height,
            radius=7,
            fill=row_fill,
            outline=row_border,
            background=self.row_background,
        )
        self.create_image(
            0,
            0,
            image=self.row_photo,
            anchor="nw",
        )

        # 活动行左侧增加品牌蓝强调条，保留完整圆角轮廓。
        if self.active:
            self.create_line(3, 9, 3, height - 9, fill="#2878D4", width=3)

        # ------------------------------- 绘制编号和文本 -------------------------------

        self.badge_photo = antialiased_rounded_rectangle_photo(
            self,
            width=22,
            height=22,
            radius=4,
            fill="#2878D4",
            background=row_fill,
        )
        self.create_image(
            10,
            12,
            image=self.badge_photo,
            anchor="nw",
        )
        self.create_text(
            21,
            23,
            text=str(self.preset_index + 1),
            fill="#FFFFFF",
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        self.create_text(
            40,
            23,
            text=self.text or f"设置快捷意图 {self.preset_index + 1}",
            fill="#1E293B" if self.text else "#8A98AB",
            font=("Microsoft YaHei UI", 10),
            anchor="w",
            width=max(20, width - 102),
        )

        # ------------------------------- 绘制编辑与排序图标 -------------------------------

        # 铅笔由两条线和一个笔尖组成，避免 Windows 字体把 Unicode 图标渲染成异形方框。
        pencil_x = width - 48
        self.create_line(
            pencil_x - 5,
            27,
            pencil_x + 5,
            17,
            fill="#64748B",
            width=2,
        )
        self.create_line(
            pencil_x - 7,
            29,
            pencil_x - 3,
            28,
            fill="#64748B",
            width=2,
        )

        # 六个圆点组成标准排序柄，右侧命中区使用纵向拖动光标。
        grip_x = width - 18
        for offset_x in (-3, 3):
            for offset_y in (-6, 0, 6):
                self.create_oval(
                    grip_x + offset_x - 1,
                    23 + offset_y - 1,
                    grip_x + offset_x + 1,
                    23 + offset_y + 1,
                    fill="#94A3B8",
                    outline="",
                )

    def _on_enter(self, _event: tk.Event) -> None:
        """指针进入时显示轻量 hover 背景。"""

        self.hovered = True
        self._redraw()

    def _on_leave(self, _event: tk.Event) -> None:
        """指针离开时恢复静止背景，但不打断已经开始的排序拖动。"""

        self.hovered = False
        self._redraw()

    def _on_motion(self, event: tk.Event) -> None:
        """根据当前命中区域切换普通点击或纵向拖动光标。"""

        self.configure(
            cursor=(
                "sb_v_double_arrow"
                if int(event.x) >= int(self.winfo_width()) - 31
                else "hand2"
            )
        )

    def _on_press(self, event: tk.Event) -> None:
        """按下时根据横坐标分发排序、编辑或任务切换动作。"""

        width = max(1, int(self.winfo_width()))
        if int(event.x) >= width - 31:
            self.dragging = True
            self.on_drag_start(event, self.preset_index)
        elif int(event.x) >= width - 67:
            self.on_edit(self.preset_index)
        else:
            self.on_activate(self.preset_index)

    def _on_release(self, event: tk.Event) -> None:
        """排序柄释放时把最终屏幕位置交给列表重排逻辑。"""

        if not self.dragging:
            return
        self.dragging = False
        self.on_drag_finish(event)


class HistoryCardActions(tk.Canvas):
    """在历史卡片右侧绘制编辑铅笔和边界拖动柄。"""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        on_edit: Callable[[], None],
        on_drag_start: Callable[[tk.Event], None],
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
        self.create_line(8, 18, 18, 8, fill="#64748B", width=2)
        self.create_line(6, 20, 10, 19, fill="#64748B", width=2)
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

        self.configure(cursor="sb_v_double_arrow" if int(event.y) >= 27 else "hand2")

    def _on_press(self, event: tk.Event) -> None:
        """铅笔立即进入编辑；拖动柄则记录边界起点。"""

        if int(event.y) < 27:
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


def build_antialiased_radial_photo(
    canvas: tk.Canvas,
    *,
    actions: tuple[RadialAction, ...],
    selected_index: int | None,
    diameter: int,
    outer_radius: int,
    inner_radius: int,
) -> ImageTk.PhotoImage:
    """以四倍分辨率绘制任意数量的圆盘扇区，再缩小成抗锯齿位图。"""

    # ------------------------------- 创建透明超采样画布 -------------------------------

    # RGBA 透明底让圆盘外侧保持空白；Tk 窗口色键只负责剩余 Canvas 背景。
    scale = 4
    image = Image.new(
        "RGBA",
        (int(diameter) * scale, int(diameter) * scale),
        (0, 0, 0, 0),
    )
    drawing = ImageDraw.Draw(image)
    center = int(diameter) // 2
    outer_box = (
        (center - outer_radius) * scale,
        (center - outer_radius) * scale,
        (center + outer_radius) * scale,
        (center + outer_radius) * scale,
    )
    sector_width = 360.0 / max(1, len(actions))

    # ------------------------------- 绘制扇区与外轮廓 -------------------------------

    for index, action in enumerate(actions):
        # 扇区 0 以正上方为中心，后续扇区按顺时针排列。
        start_angle = -90.0 - sector_width / 2.0 + index * sector_width
        end_angle = start_angle + sector_width
        selected = index == selected_index and action.enabled
        fill = "#2F80ED" if selected else "#F8FBFF" if action.enabled else "#E9EDF2"
        outline = "#2F80ED" if selected else "#C8D7E8"
        drawing.pieslice(
            outer_box,
            start=start_angle,
            end=end_angle,
            fill=fill,
            outline=outline,
            width=(2 if selected else 1) * scale,
        )

    # 外圈使用连续品牌蓝轮廓，覆盖相邻扇区边界的端点误差。
    drawing.ellipse(
        outer_box,
        outline="#2F80ED",
        width=2 * scale,
    )

    # ------------------------------- 绘制中央确认区 -------------------------------

    inner_box = (
        (center - inner_radius) * scale,
        (center - inner_radius) * scale,
        (center + inner_radius) * scale,
        (center + inner_radius) * scale,
    )
    drawing.ellipse(
        inner_box,
        fill="#FFFFFF",
        outline="#69A7F0",
        width=2 * scale,
    )

    # ------------------------------- 缩小并发布 PhotoImage -------------------------------

    resized = image.resize(
        (int(diameter), int(diameter)),
        Image.Resampling.LANCZOS,
    )

    # Windows transparentcolor 只支持色键透明；半透明边缘会先与深色色键混合并形成黑边。
    # 超采样已经确定了平滑圆周覆盖范围，这里把最终 Alpha 收敛为两级，保留轮廓并消除暗色光晕。
    binary_alpha = resized.getchannel("A").point(
        lambda coverage: 255 if coverage >= 96 else 0
    )
    resized.putalpha(binary_alpha)

    return ImageTk.PhotoImage(resized, master=canvas)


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
    if side_bottom - side_top < min(160, middle_bottom - middle_top):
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

    radial_top = side_top
    radial_bottom = side_bottom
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
    ) -> None:
        # ------------------------------- 保存宿主与协议回调 -------------------------------

        # root 是工作台唯一 Tk 解释器；主窗口 withdraw 后这些 Toplevel 仍可独立显示。
        self.root = root

        # session_dir 同时提供实时 session.json、steps.jsonl 和任务起始帧。
        self.session_dir = Path(session_dir)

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
        self.paused = False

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

        # quick_rows 是四个固定位置的自绘圆角意图行，不再组合原生方形 Label/Button。
        self.quick_rows: list[QuickIntentRow] = []

        # quick_hotkey_label 在左侧栏标题处同步显示当前全局标注快捷键。
        self.quick_hotkey_label: tk.Label | None = None

        # quick_editor_frame 是编辑单个快捷意图时覆盖列表区域的圆角容器。
        self.quick_editor_frame: RoundedPanel | None = None

        # quick_editor_title 指明当前正在修改第几个快捷意图槽。
        self.quick_editor_title: tk.Label | None = None

        # quick_editor_entry 接收新的快捷意图文本。
        self.quick_editor_entry: tk.Entry | None = None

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
        self.radial_intent_entry: tk.Entry | None = None

        # radial_intent_error_label 在即时意图为空时显示就地校验错误，不弹出遮挡式消息框。
        self.radial_intent_error_label: tk.Label | None = None

        # ------------------------------- 初始化外部窗口恢复状态 -------------------------------

        # last_external_foreground_window 记录最近获得焦点的非录制器窗口，供鼠标入口恢复目标应用。
        self.last_external_foreground_window: int | None = None

        # radial_restore_foreground_window 冻结本次打开前的目标 HWND，关闭圆盘后原样激活。
        self.radial_restore_foreground_window: int | None = None

        # radial_restore_cursor_position 冻结本次打开前的物理光标坐标，确认或取消后原样恢复。
        self.radial_restore_cursor_position: tuple[int, int] | None = None

        # ------------------------------- 初始化意图编辑与渲染缓存 -------------------------------

        # editing_task_id 标识右侧历史中当前打开内联文本编辑器的任务段。
        self.editing_task_id: str | None = None

        # quick_edit_index 标识左侧正在编辑的快捷意图槽；未编辑时为 None。
        self.quick_edit_index: int | None = None

        # quick_drag_index 保存正在重排的快捷意图槽起点。
        self.quick_drag_index: int | None = None

        # quick_display_presets 是补齐空槽后实际交给四行控件显示的稳定列表。
        self.quick_display_presets: tuple[str, ...] = ()

        # pending_intent_presets 保存已发送但尚未出现在 session 快照中的乐观更新。
        self.pending_intent_presets: tuple[str, ...] | None = None

        # history_signature 避免 Step 与任务元数据均未变化时重复销毁并创建全部历史卡片。
        self.history_signature: tuple[object, ...] = ()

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

        self._replace_global_hotkey(self.annotation_hotkey)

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

        if self.global_hotkey is not None:
            try:
                self.global_hotkey.close()
            except Exception:
                # 工作台关闭流程仍会回收进程；热键线程错误不能阻止 Tk 资源释放。
                pass
            self.global_hotkey = None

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

        # RoundedButton 的 command 协议返回 None；控制文件是否写入由 send_command 自行报告状态。
        self.send_command(str(command), None)

    def _build_top_bar(self) -> None:
        """构建录制状态、暂停/继续、结束、快捷键和设置工具条。"""

        # ------------------------------- 创建并定位窗口 -------------------------------

        # window 是无标题、置顶的顶部浮层；生产模式下会尝试从录制截图中排除。
        window = self._create_overlay_window(background="#FFFFFF")

        # top_x/top_y 使用虚拟桌面物理像素坐标，width/height 来自启动时固定计算的 Overlay 布局。
        top_x, top_y, top_width, top_height = self._top_bar_geometry()

        # Tk geometry 格式为 widthxheight+x+y；有符号坐标可以正确表示位于主屏左上方的副屏。
        window.geometry(f"{top_width}x{top_height}{top_x:+d}{top_y:+d}")

        # toolbar 使用固定高度，按钮状态变化不会推动窗口布局。
        toolbar = tk.Frame(
            # window 是工具条 Frame 的直接父窗口。
            window,
            # 白色背景与左右侧栏保持同一明亮视觉体系。
            background="#FFFFFF",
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
            foreground="#E53935",
            # 背景与工具条一致，避免原生 Label 出现色块。
            background="#FFFFFF",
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
            foreground="#D92727",
            # 背景继承工具条视觉颜色。
            background="#FFFFFF",
            # 11 号粗体与按钮文字形成清晰层级。
            font=("Microsoft YaHei UI", 11, "bold"),
        )

        # 左侧留 3px 与圆点分隔，右侧留 8px 接续计时。
        recording_state_label.pack(side="left", padx=(3, 8))

        # elapsed_label 后续由实时刷新循环更新，显示不会因没有输入 Step 而停止。
        self.elapsed_label = tk.Label(
            # 计时标签继续位于左侧状态组内。
            toolbar,
            # 首次刷新前使用零时长占位，避免工具条宽度变化。
            text="00:00",
            # 时长沿用录制状态红色。
            foreground="#D92727",
            # 白色背景消除原生控件边界。
            background="#FFFFFF",
            # 字体与状态文字一致；固定 width 会稳定按钮的起始位置。
            font=("Microsoft YaHei UI", 11, "bold"),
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

        # ------------------------------- 捕获状态 -------------------------------

        # status_label 显示捕获区域大小，运行期间也用于展示暂停状态和可诊断错误。
        self.status_label = tk.Label(
            # 状态文本位于生命周期按钮右侧的剩余空间。
            toolbar,
            # 初始文本使用实际物理像素捕获尺寸。
            text=f"捕获中  {self.capture_width}x{self.capture_height}",
            # 深灰文字弱于红色录制状态，但保持足够对比度。
            foreground="#263238",
            # 背景与工具条统一。
            background="#FFFFFF",
            # 10 号常规字重用于次级状态信息。
            font=("Microsoft YaHei UI", 10),
        )

        # 左侧 18px 将状态与结束按钮分组，右侧保留最低呼吸空间。
        self.status_label.pack(side="left", padx=(18, 8))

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

        # 所有控件创建和布局成功后再发布窗口引用，避免外部观察到半初始化工具条。
        self.top_window = window

    def _build_quick_panel(self) -> None:
        """构建设计稿左侧四槽快捷意图列表和内联编辑器。"""

        # ------------------------------- 创建并定位左侧栏 -------------------------------

        window = self._create_overlay_window(background="#FFFFFF")
        panel_x, panel_y, panel_width, panel_height = self._quick_panel_geometry()
        window.geometry(f"{panel_width}x{panel_height}{panel_x:+d}{panel_y:+d}")

        panel = tk.Frame(
            window,
            background="#FFFFFF",
            padx=16,
            pady=16,
        )
        panel.pack(fill="both", expand=True)

        # ------------------------------- 构造标题与快捷键提示 -------------------------------

        header = tk.Frame(panel, background="#FFFFFF")
        header.pack(fill="x", pady=(0, 12))

        tk.Label(
            header,
            text="快捷意图",
            foreground="#111827",
            background="#FFFFFF",
            font=("Microsoft YaHei UI", 12, "bold"),
        ).pack(side="left")

        self._link_button(
            header,
            text="编辑",
            command=self._edit_first_quick_preset,
        ).pack(side="right", padx=(6, 0))

        self.quick_hotkey_label = tk.Label(
            header,
            text=self.annotation_hotkey,
            foreground="#64748B",
            background="#FFFFFF",
            font=("Microsoft YaHei UI", 9),
        )
        self.quick_hotkey_label.pack(side="right")

        # ------------------------------- 构造四个快捷意图槽 -------------------------------

        rows = tk.Frame(panel, background="#FFFFFF")
        rows.pack(fill="x")

        for index in range(LIVE_INTENT_PRESET_COUNT):
            # 每个槽位由一个 Canvas 完成圆角、编号、铅笔和拖动柄绘制，Windows 不再套用系统按钮样式。
            row = QuickIntentRow(
                rows,
                preset_index=index,
                on_activate=self._activate_quick_preset,
                on_edit=self._start_quick_preset_edit,
                on_drag_start=self._start_quick_preset_drag,
                on_drag_finish=self._finish_quick_preset_drag,
            )
            row.pack(fill="x", pady=(0, 8))

            # 保存固定四行引用，刷新只替换轻量绘制状态，不销毁整个列表。
            self.quick_rows.append(row)

        # ------------------------------- 构造左栏内联编辑器 -------------------------------

        editor = RoundedPanel(
            panel,
            height=122,
            fill="#F4F8FF",
            border="#A9C9F2",
            radius=8,
            padding=11,
        )

        # editor_content 位于圆角外壳内部，所有原生输入控件都不会遮住圆角边界。
        editor_content = editor.content

        editor_title = tk.Label(
            editor_content,
            text="编辑快捷意图",
            foreground="#526078",
            background="#F4F8FF",
            font=("Microsoft YaHei UI", 9),
            anchor="w",
        )
        editor_title.pack(fill="x")

        editor_entry = tk.Entry(
            editor_content,
            font=("Microsoft YaHei UI", 10),
            relief="solid",
            borderwidth=1,
        )
        editor_entry.pack(fill="x", pady=(7, 8), ipady=4)

        editor_actions = tk.Frame(editor_content, background="#F4F8FF")
        editor_actions.pack(fill="x")

        self._compact_button(
            editor_actions,
            text="保存",
            command=self._save_quick_preset_edit,
            primary=True,
        ).pack(side="right")
        self._compact_button(
            editor_actions,
            text="取消",
            command=self._cancel_quick_preset_edit,
        ).pack(side="right", padx=(0, 7))

        editor_entry.bind(
            "<Return>",
            lambda _event: self._save_quick_preset_edit(),
        )
        editor_entry.bind(
            "<Escape>",
            lambda _event: self._cancel_quick_preset_edit(),
        )

        # editor 只在用户点“编辑”或铅笔时插入列表下方，不创建额外对话框。
        self.quick_editor_frame = editor
        self.quick_editor_title = editor_title
        self.quick_editor_entry = editor_entry
        self.quick_window = window
        self._render_quick_panel()

    def _build_history_panel(self) -> None:
        """构建任务段历史列表和就地意图编辑区域。"""

        # ------------------------------- 创建并定位窗口 -------------------------------

        window = self._create_overlay_window(background="#F8FAFD")
        history_x, history_y, history_width, history_height = (
            self._history_panel_geometry()
        )
        window.geometry(f"{history_width}x{history_height}{history_x:+d}{history_y:+d}")

        # header 固定在列表上方，不随任务数量滚动。
        header = tk.Frame(window, background="#F8FAFD", padx=14, pady=12)
        header.pack(fill="x")
        tk.Label(
            header,
            text="任务段历史",
            foreground="#111827",
            background="#F8FAFD",
            font=("Microsoft YaHei UI", 12, "bold"),
        ).pack(side="left")

        self._link_button(
            header,
            text="管理",
            command=self._open_settings,
        ).pack(side="right")

        # ------------------------------- 创建可滚动卡片容器 -------------------------------

        shell = tk.Frame(window, background="#F8FAFD")
        shell.pack(fill="both", expand=True, padx=(10, 4), pady=(0, 10))

        canvas = tk.Canvas(
            shell,
            background="#F8FAFD",
            highlightthickness=0,
            borderwidth=0,
        )
        scrollbar = tk.Scrollbar(shell, orient="vertical", command=canvas.yview)

        def update_scrollbar(first: str, last: str) -> None:
            # 内容完整可见时隐藏空滚动轨；任务卡片溢出后再稳定占用右侧宽度。
            scrollbar.set(first, last)
            content_fits = float(first) <= 0.0 and float(last) >= 0.999
            if content_fits and scrollbar.winfo_manager():
                scrollbar.pack_forget()
            elif not content_fits and not scrollbar.winfo_manager():
                scrollbar.pack(side="right", fill="y")

        canvas.configure(yscrollcommand=update_scrollbar)
        canvas.pack(side="left", fill="both", expand=True)

        content = tk.Frame(canvas, background="#F8FAFD")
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
        canvas.bind(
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

        window = self._create_overlay_window(background="#FFFFFF")
        timeline_x, timeline_y, timeline_width, timeline_height = (
            self._timeline_panel_geometry()
        )
        window.geometry(
            f"{timeline_width}x{timeline_height}{timeline_x:+d}{timeline_y:+d}"
        )

        # ------------------------------- 构造左侧时间摘要 -------------------------------

        summary = tk.Frame(
            window,
            background="#FFFFFF",
            width=118,
            padx=14,
            pady=10,
        )
        summary.pack(side="left", fill="y")
        summary.pack_propagate(False)

        self.timeline_clock_label = tk.Label(
            summary,
            text="00:00.000",
            foreground="#2878D4",
            background="#FFFFFF",
            font=("Microsoft YaHei UI", 11, "bold"),
            anchor="w",
        )
        self.timeline_clock_label.pack(fill="x")

        self.timeline_total_label = tk.Label(
            summary,
            text="总时长 00:00",
            foreground="#6B7280",
            background="#FFFFFF",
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
            background="#FFFFFF",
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

        self.timeline_canvas = canvas
        self.timeline_window = window

    # ------------------------------- 窗口与布局辅助 -------------------------------

    def _create_overlay_window(self, *, background: str) -> tk.Toplevel:
        """创建无标题置顶工具窗，并按启动参数决定是否从屏幕捕获中排除。"""

        window = tk.Toplevel(self.root)
        window.overrideredirect(True)
        window.configure(background=background)
        window.attributes("-topmost", True)
        window.lift()

        # 默认生产模式排除浮层；截图调试模式跳过 Display Affinity，窗口会进入外部截图。
        if not self.show_in_screenshots and not windows_exclude_window_from_capture(
            window
        ):
            self.windows_capture_excluded = False

        return window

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
            background="#FFFFFF",
            activebackground="#EDF5FF",
            foreground="#111827",
            activeforeground="#1D4ED8",
            highlightbackground="#C8D7EA",
            width=max(76, len(text) * 14 + 30),
            height=34,
        )
        return button

    @staticmethod
    def _compact_button(
        parent: tk.Misc,
        *,
        text: str,
        command: Callable[[], None],
        primary: bool = False,
    ) -> RoundedButton:
        """构造侧栏内紧凑圆角按钮。"""

        button = RoundedButton(
            parent,
            text,
            command,
            primary=primary,
        )
        button.configure(
            background="#2878D4" if primary else "#FFFFFF",
            activebackground="#1F69BE" if primary else "#EEF4FF",
            foreground="#FFFFFF" if primary else "#475569",
            activeforeground="#FFFFFF" if primary else "#334155",
            highlightbackground="#2878D4" if primary else "#C8D7EA",
            width=max(60, len(text) * 13 + 24),
            height=30,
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
            activebackground="#EDF5FF",
            foreground="#2563EB",
            activeforeground="#1D4ED8",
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

        # ------------------------------- 更新固定四行控件 -------------------------------

        for index, row in enumerate(self.quick_rows):
            value = presets[index] if index < len(presets) else ""
            is_active = bool(value) and value == active_instruction

            # 自绘行一次性更新文本和活动状态，避免多个子控件之间出现底色接缝。
            row.set_content(value, active=is_active)

    def _edit_first_quick_preset(self) -> None:
        """从第一个空槽开始编辑；四槽均有值时默认编辑第一项。"""

        presets = self._current_intent_presets()
        edit_index = min(len(presets), LIVE_INTENT_PRESET_COUNT - 1)
        if len(presets) >= LIVE_INTENT_PRESET_COUNT:
            edit_index = 0
        self._start_quick_preset_edit(edit_index)

    def _start_quick_preset_edit(self, preset_index: int) -> None:
        """在左栏列表下方打开指定快捷意图的内联编辑器。"""

        index = int(preset_index)
        if not 0 <= index < LIVE_INTENT_PRESET_COUNT:
            raise ValueError("quick intent preset index is out of range")

        entry = self.quick_editor_entry
        editor = self.quick_editor_frame
        title = self.quick_editor_title
        if entry is None or editor is None or title is None:
            return

        presets = self._current_intent_presets()
        value = presets[index] if index < len(presets) else ""
        self.quick_edit_index = index
        title.configure(text=f"编辑快捷意图 {index + 1}")
        entry.delete(0, "end")
        entry.insert(0, value)

        # 重复编辑时不再次 pack，同一个编辑器始终只占据一处布局。
        if not editor.winfo_manager():
            editor.pack(fill="x", pady=(6, 0))
        entry.focus_force()
        entry.selection_range(0, "end")

    def _cancel_quick_preset_edit(self) -> None:
        """关闭左栏内联编辑器，不改变已提交的快捷意图。"""

        self.quick_edit_index = None
        if self.quick_editor_frame is not None:
            self.quick_editor_frame.pack_forget()

    def _save_quick_preset_edit(self) -> None:
        """保存一个快捷槽；清空文本等同删除该项并向前收紧列表。"""

        index = self.quick_edit_index
        entry = self.quick_editor_entry
        if index is None or entry is None:
            return

        values = list(self._current_intent_presets())
        values.extend("" for _unused in range(LIVE_INTENT_PRESET_COUNT - len(values)))
        values[index] = entry.get().strip()
        if not self._publish_intent_presets(values):
            return
        self._cancel_quick_preset_edit()
        self.set_status("快捷意图修改已发送")

    def _activate_quick_preset(self, preset_index: int) -> None:
        """点击有内容的快捷槽时切换任务，点击空槽时直接进入编辑。"""

        index = int(preset_index)
        presets = self._current_intent_presets()
        if not 0 <= index < len(presets) or not presets[index].strip():
            self._start_quick_preset_edit(index)
            return
        self._switch_task(presets[index])

    def _start_quick_preset_drag(
        self,
        _event: tk.Event,
        preset_index: int,
    ) -> None:
        """记录快捷意图拖动源；空槽不会进入排序状态。"""

        index = int(preset_index)
        if not 0 <= index < len(self._current_intent_presets()):
            self.quick_drag_index = None
            return
        self.quick_drag_index = index
        self.set_status("拖到其它快捷意图位置后释放可调整顺序")

    def _finish_quick_preset_drag(self, event: tk.Event) -> None:
        """按释放位置重排快捷意图，并通过录制子进程原子保存。"""

        source_index = self.quick_drag_index
        self.quick_drag_index = None
        values = list(self._current_intent_presets())
        if source_index is None or not 0 <= source_index < len(values):
            return

        # 使用各行屏幕中心寻找释放位置，独立 Toplevel 的 DPI/负坐标不会影响排序。
        target_index = min(
            range(LIVE_INTENT_PRESET_COUNT),
            key=lambda index: abs(
                int(event.y_root)
                - (
                    self.quick_rows[index].winfo_rooty()
                    + self.quick_rows[index].winfo_height() // 2
                )
            ),
        )
        target_index = min(target_index, len(values) - 1)
        if target_index == source_index:
            self.set_status("快捷意图顺序未改变")
            return

        moved = values.pop(source_index)
        values.insert(target_index, moved)
        if not self._publish_intent_presets(values):
            return
        self.set_status("快捷意图顺序修改已发送")

    def _publish_intent_presets(self, values: list[str]) -> bool:
        """规范并发布最多四个去重快捷意图，成功后才进行乐观显示。"""

        normalized: list[str] = []
        seen: set[str] = set()
        for raw_value in values:
            value = str(raw_value).strip()
            if not value or value in seen:
                continue
            seen.add(value)
            normalized.append(value)
            if len(normalized) >= LIVE_INTENT_PRESET_COUNT:
                break

        if not self.send_command(
            "set_intent_presets",
            {"values": list(normalized)},
        ):
            return False

        self.pending_intent_presets = tuple(normalized)
        self._render_quick_panel()
        return True

    # ------------------------------- 实时数据刷新 -------------------------------

    def _refresh(self) -> None:
        """增量读取录制数据并刷新当前可见的历史和时间轴。"""

        # ------------------------------- 拒绝关闭后的回调 -------------------------------

        if self.closed:
            return

        # 目标应用重新获得焦点时更新恢复 HWND；工作台自身前台状态不会覆盖已有目标。
        self._remember_external_foreground_window()

        # ------------------------------- 读取一致快照 -------------------------------

        try:
            snapshot = self.reader.refresh()
            if snapshot is not None:
                # snapshot 只在完整 JSONL 行和完整 session.json 上构造。
                self.snapshot = snapshot

                # 子进程已持久化乐观快捷列表后，恢复以会话快照作为唯一显示来源。
                if self.pending_intent_presets == snapshot.intent_text_presets:
                    self.pending_intent_presets = None

                # 左侧栏同时反映常用意图和当前活动任务高亮。
                self._render_quick_panel()

                # 任务段元数据或 Step 数变化时重新构造右侧卡片。
                self._render_history(snapshot)

                # 时间轴的活动段末端随实时录制时钟前进，因此每轮都重绘。
                self._render_timeline(snapshot)

            # 顶部计时独立于输入事件数量，长时间无输入时仍显示真实录制时长。
            live_end_ms = self._live_end_ms()
            if self.elapsed_label is not None:
                self.elapsed_label.configure(text=format_live_duration(live_end_ms))

            # 成功刷新后恢复普通状态；捕获排除失败提示保持更高优先级。
            if not self.show_in_screenshots and not self.windows_capture_excluded:
                self.set_status("窗口排除未确认，请勿让标注面板遮挡录制区域")
            elif self.hotkey_registration_error:
                self.set_status(self.hotkey_registration_error)
            elif self.paused:
                self.set_status("录制已暂停，可继续编辑任务段")
            else:
                self.set_status(f"捕获中  {self.capture_width}x{self.capture_height}")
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

        # 暂停期间不叠加墙钟时间，显示值保持在用户点击暂停时看到的位置。
        if self.paused:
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

        # ------------------------------- 切换可见时钟状态 -------------------------------

        # next_paused 由已经成功发布的 pause/resume 命令驱动。
        next_paused = bool(paused)

        # 状态真正变化时，先按旧状态结算当前显示值，再以同一时刻建立新 anchor。
        if next_paused != self.paused:
            sampled_perf = time.perf_counter()
            self.visible_clock_base_ms = self._live_end_ms(
                now_perf=sampled_perf,
            )
            self.visible_clock_anchor_perf = sampled_perf
            self.paused = next_paused

        # ------------------------------- 同步生命周期按钮 -------------------------------

        if self.pause_button is not None:
            self.pause_button.configure(state="disabled" if self.paused else "normal")

        if self.resume_button is not None:
            self.resume_button.configure(state="normal" if self.paused else "disabled")

    def set_finishing(self) -> None:
        """在 finish 命令发布后冻结全部生命周期按钮。"""

        # 子进程仍需排空 PNG/JSONL，窗口保留到 waiter 确认进程退出。
        self.set_status("正在保存录制…")
        for button in (
            self.pause_button,
            self.resume_button,
            self.finish_button,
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

        # 用户正在输入时冻结卡片树；提交或取消会主动用最新快照重建，避免按键中途丢字。
        if self.editing_task_id is not None and self.history_signature:
            return

        # 活动段时长会增长，但卡片结构无需每 180ms 重建；时长由时间轴承担实时展示。
        if signature == self.history_signature:
            return
        self.history_signature = signature

        content = self.history_content
        if content is None:
            return

        # ------------------------------- 清理旧卡片 -------------------------------

        for child in content.winfo_children():
            child.destroy()

        segments = snapshot.task_segments
        if not segments:
            tk.Label(
                content,
                text=f"按 {self.annotation_hotkey} 开始第一个任务段",
                foreground="#6B7280",
                background="#F8FAFD",
                font=("Microsoft YaHei UI", 10),
                justify="center",
                pady=28,
            ).pack(fill="x")
            return

        # ------------------------------- 构造最新优先分组 -------------------------------

        for reverse_index, segment in enumerate(reversed(segments)):
            segment_index = len(segments) - reverse_index - 1
            self._build_history_card(
                content,
                snapshot=snapshot,
                segment=segment,
                segment_index=segment_index,
            )

    def _build_history_card(
        self,
        parent: tk.Misc,
        *,
        snapshot: LiveRecordingSnapshot,
        segment: LiveTaskSegment,
        segment_index: int,
    ) -> None:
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
        card_fill = "#F2F7FF" if is_active else "#FFF9EF" if is_unlabeled else "#FFFFFF"
        card_border = (
            "#78AEEE" if is_active else "#F4B654" if is_unlabeled else "#D5DFEB"
        )
        card = RoundedPanel(
            parent,
            height=72,
            fill=card_fill,
            border=card_border,
            radius=7,
            padding=7,
        )
        card.pack(fill="x", padx=3, pady=(2, 7))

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
            width=44,
            height=38,
            background="#E9EEF5",
            foreground="#64748B",
            compound="center",
        )
        thumbnail_label.pack(side="left", padx=(7, 8))

        body = tk.Frame(card_content, background=card_fill)
        body.pack(side="left", fill="both", expand=True)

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
            title = segment.user_instruction.strip() or "未填写意图"
            title_color = (
                "#D97706" if is_unlabeled else "#1D4ED8" if is_active else "#111827"
            )
            title_label = tk.Label(
                body,
                text=title,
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
            foreground="#6B7280",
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
            on_drag_start=lambda event, left_id=left_task_id, right_id=right_task_id: (
                self._start_history_boundary_drag(event, left_id, right_id)
            ),
            on_drag=self._drag_history_boundary,
            on_drag_finish=self._finish_history_boundary_drag,
        )
        controls.pack(side="right", padx=(3, 0))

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
        """返回某任务起点两侧的任务 ID；空侧表示未标注间隙。"""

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
            fill="#F1F5F9",
            outline="#D8E0EA",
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
            fill = "#F59E0B" if not segment.user_instruction.strip() else color

            # 任务段以独立细色条呈现在主轨道下方，避免重新堆成播放控件式粗进度条。
            canvas.create_rectangle(
                start_x,
                57,
                end_x,
                63,
                fill=fill,
                outline=fill,
            )

            label = segment.user_instruction.strip() or "未填写意图"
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
                    fill="#D97706"
                    if not segment.user_instruction.strip()
                    else "#526078",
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
                fill="#E58A00",
                width=1,
                tags=(tag, "task_boundary"),
            )
            canvas.create_rectangle(
                boundary_x - 4,
                track_y_top + 2,
                boundary_x + 4,
                track_y_top + 10,
                fill="#F59E0B",
                outline="#F59E0B",
                tags=(tag, "task_boundary"),
            )

            # 每个 tag 绑定其左右任务 ID，拖动期间不会依赖易变化的 Canvas current item。
            canvas.tag_bind(
                tag,
                "<ButtonPress-1>",
                lambda event, left_id=left_task_id, right_id=right_task_id: (
                    self._start_timeline_boundary_drag(event, left_id, right_id)
                ),
            )
            canvas.tag_bind(tag, "<B1-Motion>", self._drag_timeline_boundary)
            canvas.tag_bind(
                tag,
                "<ButtonRelease-1>",
                self._finish_timeline_boundary_drag,
            )

        # ------------------------------- 绘制当前录制末端 -------------------------------

        live_x = self._timeline_x(live_end_ms)
        canvas.create_line(
            live_x,
            20,
            live_x,
            79,
            fill="#2878D4",
            width=1,
        )

        # 实时末端通常落在轨道最右侧；文字向左展开，避免最后一个时间数字超出 Canvas。
        live_label_at_right_edge = live_x >= self.timeline_right_edge - 36
        canvas.create_text(
            live_x - 2 if live_label_at_right_edge else live_x,
            17,
            text=format_live_duration(live_end_ms),
            fill="#2878D4",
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
                fill="#64748B",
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

        output: list[tuple[int, str | None, str | None]] = []
        segments = snapshot.task_segments

        for index, segment in enumerate(segments):
            previous = None if index <= 0 else segments[index - 1]

            # 每个任务起点都可拖动；与上一任务连续时一次性移动双方共享边界。
            left_task_id = (
                previous.task_id
                if previous is not None and previous.end_step == segment.start_step
                else None
            )
            output.append((segment.start_step, left_task_id, segment.task_id))

            # 活动段没有固定结束边界；完成段若与下一段连续，其结束边界由下一段起点表示。
            if segment.end_step is None:
                continue
            next_segment = None if index + 1 >= len(segments) else segments[index + 1]
            shared_with_next = (
                next_segment is not None and next_segment.start_step == segment.end_step
            )
            if not shared_with_next:
                output.append((segment.end_step, segment.task_id, None))

        return tuple(output)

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
            fill="#0F172A",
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

        segments = self.snapshot.task_segments
        index_by_id = {segment.task_id: index for index, segment in enumerate(segments)}
        minimum_step = 0
        maximum_step = self.snapshot.step_count

        if left_task_id is not None:
            left_index = index_by_id[left_task_id]
            left = segments[left_index]
            minimum_step = left.start_step
            if right_task_id is None and left_index + 1 < len(segments):
                maximum_step = min(
                    maximum_step,
                    segments[left_index + 1].start_step,
                )

        if right_task_id is not None:
            right_index = index_by_id[right_task_id]
            right = segments[right_index]
            maximum_step = min(
                maximum_step,
                self.snapshot.step_count if right.end_step is None else right.end_step,
            )
            if left_task_id is None and right_index > 0:
                previous_end = segments[right_index - 1].end_step
                if previous_end is not None:
                    minimum_step = max(minimum_step, previous_end)

        return minimum_step, maximum_step

    def _send_boundary_move(
        self,
        boundary_step: int,
        left_task_id: str | None,
        right_task_id: str | None,
    ) -> None:
        """向录制子进程发布一个结构化任务边界调整命令。"""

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
        """按稳定顺序组合四个常用意图、即时输入、未命名和结束动作。"""

        # ------------------------------- 读取固定四个常用意图 -------------------------------

        presets = self._current_intent_presets()
        has_active_task = bool(
            self.snapshot is not None
            and any(
                segment.end_step is None or segment.status == "active"
                for segment in self.snapshot.task_segments
            )
        )

        def preset(index: int) -> RadialAction:
            # 未配置的预设仍保留扇区，避免其它动作随会话内容改变位置。
            if index >= len(presets):
                return RadialAction(
                    label=f"常用意图 {index + 1}",
                    action="preset",
                    enabled=False,
                )
            return RadialAction(
                label=presets[index],
                action="preset",
                user_instruction=presets[index],
            )

        # 扇区 0 从正上方开始顺时针；后续三个业务动作保持固定位置，避免肌肉记忆失效。
        return (
            preset(0),
            preset(1),
            preset(2),
            preset(3),
            RadialAction(label="立即\n编写意图", action="custom"),
            RadialAction(label="新建\n未命名段", action="unlabeled"),
            RadialAction(
                label="结束\n当前段",
                action="end",
                enabled=has_active_task,
            ),
        )

    def _remember_external_foreground_window(self) -> int | None:
        """记住最近获得焦点的非录制器窗口，并返回当前可用恢复目标。"""

        # ------------------------------- 查询当前前台窗口 -------------------------------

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

    def _open_radial(self) -> None:
        """由鼠标按钮或全局热键统一打开并聚焦模态标注圆盘。"""

        # ------------------------------- 处理关闭状态与重复打开 -------------------------------

        if self.closed:
            return

        if self.radial_window is not None:
            # 再次按热键只把既有标注窗口搬到前台，不创建第二套圆盘状态。
            self.radial_window.lift()
            self.radial_window.focus_force()
            windows_activate_window(int(self.radial_window.winfo_id()))
            return

        # ------------------------------- 冻结外部交互状态 -------------------------------

        try:
            cursor_x, cursor_y = windows_cursor_position()
        except OSError as exc:
            self.set_status(f"无法读取标注圆盘位置：{exc}")
            return

        # 当前前台若已是顶部工具条，则使用刷新循环此前记住的游戏或目标应用 HWND。
        self.radial_restore_foreground_window = (
            self._remember_external_foreground_window()
        )

        # 无论使用鼠标还是热键，关闭标注窗口后都回到打开瞬间的同一物理光标位置。
        self.radial_restore_cursor_position = (int(cursor_x), int(cursor_y))

        # ------------------------------- 计算窗口位置 -------------------------------

        diameter = 236
        radial_left, radial_top, radial_width, radial_height = self.layout.radial_bounds
        radius = diameter // 2

        # 捕获区边缘空间不足时把圆盘整体内收，保证全部扇区都能接收点击。
        center_x = (
            radial_left + radial_width // 2
            if radial_width < diameter
            else max(
                radial_left + radius,
                min(int(cursor_x), radial_left + radial_width - radius),
            )
        )
        center_y = (
            radial_top + radial_height // 2
            if radial_height < diameter
            else max(
                radial_top + radius,
                min(int(cursor_y), radial_top + radial_height - radius),
            )
        )
        window_x = center_x - radius
        window_y = center_y - radius

        # ------------------------------- 创建透明圆盘窗口 -------------------------------

        transparent_color = "#010203"
        window = self._create_overlay_window(background=transparent_color)
        window.geometry(f"{diameter}x{diameter}{window_x:+d}{window_y:+d}")
        try:
            # Windows 把指定色键像素变透明，只保留扇区和中央确认区。
            window.attributes("-transparentcolor", transparent_color)
        except tk.TclError:
            # 其它 Tk 后端不支持色键时保留方形透明底，不影响功能。
            window.attributes("-alpha", 0.97)

        canvas = tk.Canvas(
            window,
            width=diameter,
            height=diameter,
            background=transparent_color,
            highlightthickness=0,
            borderwidth=0,
            cursor="crosshair",
        )
        canvas.pack(fill="both", expand=True)

        # 圆盘中心使用窗口实际中心；靠近屏幕边缘时窗口整体内收，防止动作被裁掉。
        center_canvas = (diameter // 2, diameter // 2)
        center_screen = (
            window_x + center_canvas[0],
            window_y + center_canvas[1],
        )
        self.radial_window = window
        self.radial_canvas = canvas
        self.radial_actions = self._radial_action_items()
        self.radial_selected_index = None
        self.radial_center_canvas = center_canvas
        self.radial_center_screen = center_screen
        self.radial_intent_entry = None
        self.radial_intent_error_label = None

        # ------------------------------- 绑定鼠标与键盘确认 -------------------------------

        canvas.bind("<Motion>", self._on_radial_mouse_motion)
        canvas.bind("<ButtonRelease-1>", self._on_radial_mouse_release)
        window.bind("<Escape>", lambda _event: self._close_radial())
        window.bind(
            "<Up>",
            lambda _event: self._move_radial_selection(-1),
        )
        window.bind(
            "<Down>",
            lambda _event: self._move_radial_selection(1),
        )
        window.bind(
            "<Return>",
            lambda _event: self._confirm_radial_selection(),
        )
        window.bind(
            "<KP_Enter>",
            lambda _event: self._confirm_radial_selection(),
        )

        self._draw_radial()

        # ------------------------------- 发布模态前台状态 -------------------------------

        # grab_set 把当前 Tk 进程内的点击限制到圆盘；其它应用由前台焦点切换自然停止接收按键。
        window.grab_set()
        window.update_idletasks()
        window.lift()
        window.focus_force()

        # Tk focus_force 后再显式激活 HWND，保证全局热键入口和鼠标入口具有完全相同的前台语义。
        windows_activate_window(int(window.winfo_id()))

    def _draw_radial(self) -> None:
        """按当前 hover 状态重绘抗锯齿圆盘背景和扇区文本。"""

        canvas = self.radial_canvas
        if canvas is None:
            return

        canvas.delete("all")
        center_x, center_y = self.radial_center_canvas
        outer_radius = 112
        inner_radius = 40
        sector_width = 360.0 / len(self.radial_actions)

        # ------------------------------- 绘制抗锯齿圆盘背景 -------------------------------

        # 所有扇区、外圈和中央圆都由 Pillow 四倍超采样，避免 Tk create_arc 的锯齿边缘。
        self.radial_background_photo = build_antialiased_radial_photo(
            canvas,
            actions=self.radial_actions,
            selected_index=self.radial_selected_index,
            diameter=236,
            outer_radius=outer_radius,
            inner_radius=inner_radius,
        )
        canvas.create_image(
            0,
            0,
            image=self.radial_background_photo,
            anchor="nw",
        )

        # ------------------------------- 绘制动作标签 -------------------------------

        for index, action in enumerate(self.radial_actions):
            selected = index == self.radial_selected_index

            # 标签位于扇区中线，长意图限制为两行宽度以避免覆盖邻区。
            label_angle = math.radians(index * sector_width - 90.0)
            label_radius = 78
            label_x = center_x + math.cos(label_angle) * label_radius
            label_y = center_y + math.sin(label_angle) * label_radius
            canvas.create_text(
                label_x,
                label_y,
                text=action.label,
                width=68,
                justify="center",
                fill="#FFFFFF"
                if selected and action.enabled
                else "#6B7280"
                if not action.enabled
                else "#111827",
                font=(
                    "Microsoft YaHei UI",
                    9,
                    "bold" if selected else "normal",
                ),
            )

        # ------------------------------- 绘制中央确认提示 -------------------------------

        # 中央同时提示鼠标和键盘确认方式；圆盘不会再因 F8 松开而自动消失。
        canvas.create_text(
            center_x,
            center_y,
            text="确认\nEnter",
            fill="#2878D4",
            font=("Microsoft YaHei UI", 9, "bold"),
            justify="center",
        )

    def _update_radial_selection(self, screen_x: int, screen_y: int) -> None:
        """根据屏幕光标位置更新当前扇区。"""

        selected_index = radial_sector_index(
            int(screen_x),
            int(screen_y),
            center_x=self.radial_center_screen[0],
            center_y=self.radial_center_screen[1],
            sector_count=len(self.radial_actions),
            dead_zone_radius=40,
        )
        if selected_index != self.radial_selected_index:
            self.radial_selected_index = selected_index
            self._draw_radial()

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
        self.radial_selected_index = enabled_indices[
            (selected_position + step) % len(enabled_indices)
        ]
        self._draw_radial()
        return "break"

    def _on_radial_mouse_motion(self, event: tk.Event) -> None:
        """鼠标入口根据屏幕坐标高亮当前扇区。"""

        self._update_radial_selection(int(event.x_root), int(event.y_root))

    def _on_radial_mouse_release(self, event: tk.Event) -> None:
        """按钮入口在左键释放时执行当前扇区。"""

        self._update_radial_selection(int(event.x_root), int(event.y_root))
        self._confirm_radial_selection()

    def _confirm_radial_selection(self) -> None:
        """关闭圆盘并执行当前已启用动作。"""

        selected_index = self.radial_selected_index
        actions = self.radial_actions

        if selected_index is None or not 0 <= selected_index < len(actions):
            # 中央死区相当于取消；关闭后恢复进入标注前的焦点与鼠标位置。
            self._close_radial()
            return

        action = actions[selected_index]
        if not action.enabled:
            self.set_status("当前圆盘动作不可用")
            return

        # 即时输入继续沿用同一个模态窗口，填写完成前不能恢复目标应用输入。
        if action.action == "custom":
            self._show_radial_intent_editor()
            return

        # 其它动作先隐藏标注 UI 并恢复目标窗口，再发布任务边界命令。
        self._close_radial()

        # ------------------------------- 发布任务段动作 -------------------------------

        if action.action == "preset":
            self._switch_task(action.user_instruction)
        elif action.action == "unlabeled":
            self._switch_task("")
        elif action.action == "end":
            if self.send_command("task_end", {"status": "achieved"}):
                self.set_status("结束当前任务段命令已发送")

    def _show_radial_intent_editor(self) -> None:
        """把圆盘原位切换成紧凑意图输入面板，并保持当前模态输入隔离。"""

        # ------------------------------- 校验并清理圆盘画布 -------------------------------

        window = self.radial_window
        if window is None:
            return

        for child in window.winfo_children():
            child.destroy()

        self.radial_canvas = None
        self.radial_background_photo = None

        # ------------------------------- 计算输入面板位置 -------------------------------

        screen_left, screen_top, screen_right, screen_bottom = virtual_screen_bounds(
            self.root
        )
        editor_width = min(420, max(1, screen_right - screen_left))
        editor_height = min(184, max(1, screen_bottom - screen_top))
        editor_x = max(
            screen_left,
            min(
                self.radial_center_screen[0] - editor_width // 2,
                screen_right - editor_width,
            ),
        )
        editor_y = max(
            screen_top,
            min(
                self.radial_center_screen[1] - editor_height // 2,
                screen_bottom - editor_height,
            ),
        )
        window.geometry(f"{editor_width}x{editor_height}{editor_x:+d}{editor_y:+d}")
        window.configure(background="#FFFFFF")

        # ------------------------------- 构造即时意图表单 -------------------------------

        body = tk.Frame(
            window,
            background="#FFFFFF",
            padx=20,
            pady=16,
        )
        body.pack(fill="both", expand=True)

        tk.Label(
            body,
            text="立即编写任务意图",
            foreground="#111827",
            background="#FFFFFF",
            font=("Microsoft YaHei UI", 11, "bold"),
        ).pack(anchor="w")

        tk.Label(
            body,
            text="确认后在当前录制边界开始新的任务段。",
            foreground="#64748B",
            background="#FFFFFF",
            font=("Microsoft YaHei UI", 9),
        ).pack(anchor="w", pady=(3, 9))

        entry = tk.Entry(
            body,
            font=("Microsoft YaHei UI", 10),
            relief="solid",
            borderwidth=1,
        )
        entry.pack(fill="x", ipady=5)

        error_label = tk.Label(
            body,
            text="",
            foreground="#D92727",
            background="#FFFFFF",
            font=("Microsoft YaHei UI", 8),
            anchor="w",
        )
        error_label.pack(fill="x", pady=(3, 0))

        actions = tk.Frame(body, background="#FFFFFF")
        actions.pack(fill="x", pady=(7, 0))
        self._compact_button(
            actions,
            text="取消",
            command=self._close_radial,
        ).pack(side="right")
        self._compact_button(
            actions,
            text="开始任务段",
            command=self._confirm_radial_intent,
            primary=True,
        ).pack(side="right", padx=(0, 8))

        # ------------------------------- 发布编辑状态 -------------------------------

        self.radial_intent_entry = entry
        self.radial_intent_error_label = error_label
        entry.bind(
            "<Return>",
            lambda _event: self._confirm_radial_intent(),
        )
        entry.bind(
            "<Escape>",
            lambda _event: self._close_radial(),
        )
        entry.focus_force()

    def _confirm_radial_intent(self) -> None:
        """校验即时输入文本，关闭标注窗口并开始命名任务段。"""

        entry = self.radial_intent_entry
        if entry is None:
            return

        user_instruction = entry.get().strip()
        if not user_instruction:
            # 未命名任务已有独立扇区；即时编写动作必须提供真正的意图文本。
            if self.radial_intent_error_label is not None:
                self.radial_intent_error_label.configure(
                    text="请输入任务意图；未命名任务请使用圆盘中的独立选项。"
                )
            entry.focus_force()
            return

        self._close_radial()
        self._switch_task(user_instruction)

    def _switch_task(self, user_instruction: str) -> None:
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
            return
        self.set_status(
            "未命名任务段已开始"
            if not str(user_instruction).strip()
            else f"任务段已切换：{str(user_instruction).strip()}"
        )

    def _close_radial(self) -> None:
        """幂等销毁模态标注窗口，并恢复进入标注前的焦点与光标。"""

        # ------------------------------- 冻结并清空恢复目标 -------------------------------

        restore_window = self.radial_restore_foreground_window
        restore_cursor = self.radial_restore_cursor_position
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
        self.radial_selected_index = None
        self.radial_intent_entry = None
        self.radial_intent_error_label = None

        # ------------------------------- 恢复外部交互状态 -------------------------------

        # 先恢复光标，再激活旧窗口；目标应用收到焦点时看到的就是打开圆盘前的完整输入状态。
        windows_set_cursor_position(restore_cursor)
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

        body = tk.Frame(window, background="#FFFFFF", padx=20, pady=18)
        body.pack(fill="both", expand=True)
        tk.Label(
            body,
            text="圆盘快捷键",
            foreground="#111827",
            background="#FFFFFF",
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
            foreground="#64748B",
            background="#FFFFFF",
            font=("Microsoft YaHei UI", 9),
        ).pack(anchor="w")

        actions = tk.Frame(body, background="#FFFFFF")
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
        if self.quick_hotkey_label is not None:
            self.quick_hotkey_label.configure(text=normalized)
