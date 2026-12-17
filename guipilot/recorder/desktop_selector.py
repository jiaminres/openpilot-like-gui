"""覆盖虚拟桌面的透明录制区域选择器。"""

from __future__ import annotations

import sys
import tkinter as tk
from typing import TYPE_CHECKING, Callable, Sequence

from .theme import ACCENT, FIELD_EDGE, FONT, INK, SURFACE

if TYPE_CHECKING:
    from .desktop_controller import GuiRecorderDesktopApp

from .desktop_geometry import (
    clamp_desktop_rectangle,
    snap_desktop_rectangle_edges,
    snap_moved_desktop_rectangle,
)


class DesktopRegionSelector:
    """覆盖虚拟桌面的透明取框层，直接编辑物理像素捕获区域。"""

    # minimum_width 是允许提交的最小录制区域宽度。
    minimum_width = 120

    # minimum_height 是允许提交的最小录制区域高度。
    minimum_height = 80

    # snap_threshold 是选区边缘触发窗口或显示器吸附的最大像素距离。
    snap_threshold = 12

    def __init__(
        self,
        app: GuiRecorderDesktopApp,
        *,
        desktop_bounds: tuple[int, int, int, int],
        initial_rectangle: tuple[int, int, int, int],
        monitor_rectangles: Sequence[tuple[int, int, int, int]],
        window_rectangles: Sequence[tuple[int, int, int, int]],
        on_complete: Callable[[tuple[int, int, int, int] | None], None],
    ) -> None:
        # ------------------------------- 固定桌面坐标与吸附目标 -------------------------------

        # app 提供唯一 Tk 根窗口、统一按钮工厂和页面状态回调。
        self.app = app

        # desktop_bounds 固化为虚拟桌面物理像素的左闭右开四元组。
        self.desktop_bounds: tuple[int, int, int, int] = (
            int(desktop_bounds[0]),
            int(desktop_bounds[1]),
            int(desktop_bounds[2]),
            int(desktop_bounds[3]),
        )

        # monitor_rectangles 保存各显示器物理边界，供预览和边缘吸附。
        self.monitor_rectangles: tuple[tuple[int, int, int, int], ...] = tuple(
            (
                int(rectangle[0]),
                int(rectangle[1]),
                int(rectangle[2]),
                int(rectangle[3]),
            )
            for rectangle in monitor_rectangles
        )

        # window_rectangles 保存当前可见顶层窗口边界，供整窗选择和吸附。
        self.window_rectangles: tuple[tuple[int, int, int, int], ...] = tuple(
            (
                int(rectangle[0]),
                int(rectangle[1]),
                int(rectangle[2]),
                int(rectangle[3]),
            )
            for rectangle in window_rectangles
        )

        # snap_rectangles 合并虚拟桌面、显示器和窗口边界，并按首次出现顺序去重。
        self.snap_rectangles = tuple(
            dict.fromkeys(
                (
                    self.desktop_bounds,
                    *self.monitor_rectangles,
                    *self.window_rectangles,
                )
            )
        )

        # rectangle 是当前已规范化、可直接提交的录制区域。
        self.rectangle = clamp_desktop_rectangle(
            # initial_rectangle 是主界面传入的初始物理像素选区。
            initial_rectangle,
            # desktop_bounds 限制选区不能离开联合显示器范围。
            self.desktop_bounds,
            # minimum_width 是拖拽后允许提交的最小宽度。
            minimum_width=self.minimum_width,
            # minimum_height 是拖拽后允许提交的最小高度。
            minimum_height=self.minimum_height,
        )

        # on_complete 在确认时接收矩形，在取消时接收 None。
        self.on_complete = on_complete

        # ------------------------------- 初始化拖拽状态 -------------------------------

        # drag_mode 是 move/new 或八向 resize 名称；drag_start_* 固定本次按下快照。
        self.drag_mode: str | None = None

        # drag_origin 保存本轮鼠标按下时的桌面物理坐标。
        self.drag_origin: tuple[int, int] | None = None

        # drag_start_rectangle 保存本轮拖拽开始前的完整矩形。
        self.drag_start_rectangle: tuple[int, int, int, int] | None = None

        # guide_x 保存当前命中的垂直吸附辅助线。
        self.guide_x: tuple[int, ...] = ()

        # guide_y 保存当前命中的水平吸附辅助线。
        self.guide_y: tuple[int, ...] = ()

        # closed 保证确认、取消和窗口关闭最多发布一次完成回调。
        self.closed = False

        # ------------------------------- 创建透明虚拟桌面顶层 -------------------------------

        # 拆出虚拟桌面边界，供两个顶层窗口使用同一物理尺寸。
        left, top, right, bottom = self.desktop_bounds

        # width 是覆盖全部显示器的联合桌面宽度。
        width = right - left

        # height 是覆盖全部显示器的联合桌面高度。
        height = bottom - top

        # transparent_color 是 Windows 颜色键透明背景，不用于实际绘制内容。
        self.transparent_color = "#010203"

        # 颜色键透明像素会把鼠标事件穿透到底层应用；1% 不透明输入层位于视觉层之下，专门接收这些事件。
        self.input_window = tk.Toplevel(app.root)

        # 构造完成前保持隐藏，避免用户看到半成品窗口。
        self.input_window.withdraw()

        # 去除系统标题栏，使窗口能精确覆盖虚拟桌面。
        self.input_window.overrideredirect(True)

        # 输入层使用黑色并整体设为 1% 不透明。
        self.input_window.configure(background="#000000")

        # geometry 使用虚拟桌面的宽高和可能为负的物理坐标。
        self.input_window.geometry(f"{width}x{height}{left:+d}{top:+d}")

        # 输入层必须保持在目标应用之上才能接收鼠标事件。
        self.input_window.attributes("-topmost", True)

        # 1% alpha 让窗口几乎不可见但仍保留命中测试。
        self.input_window.wm_attributes("-alpha", 0.01)

        # input_canvas 是覆盖整个输入层的事件接收面。
        self.input_canvas = tk.Canvas(
            # input_window 是覆盖整个虚拟桌面的透明输入顶层。
            self.input_window,
            # background 与输入顶层背景一致，整体透明度由窗口属性控制。
            background="#000000",
            # highlightthickness=0 去掉 Canvas 焦点描边。
            highlightthickness=0,
            # borderwidth=0 去掉 Canvas 自身边框。
            borderwidth=0,
            # cursor 表明当前区域可拖拽创建选区。
            cursor="crosshair",
        )

        # input_canvas 填满虚拟桌面输入窗口。
        self.input_canvas.pack(fill="both", expand=True)

        # window 是只负责显示遮罩、边框、手柄和控制条的视觉顶层。
        self.window = tk.Toplevel(app.root)

        # 构造完成前保持视觉层隐藏。
        self.window.withdraw()

        # 去除标题栏，避免改变桌面坐标。
        self.window.overrideredirect(True)

        # 使用颜色键作为透明背景。
        self.window.configure(background=self.transparent_color)

        # 视觉层与输入层使用完全相同的桌面几何。
        self.window.geometry(f"{width}x{height}{left:+d}{top:+d}")

        # 视觉层位于输入层之上绘制选区。
        self.window.attributes("-topmost", True)

        # Windows 支持颜色键透明，只移除指定背景色。
        if sys.platform == "win32":
            # 颜色键只移除 Canvas 背景像素；遮罩、边框、控制条仍保持可见。
            self.window.wm_attributes("-transparentcolor", self.transparent_color)
        else:
            # 非 Windows Tk 没有统一颜色键协议，保留可透视桌面的低透明度降级。
            self.window.wm_attributes("-alpha", 0.28)

        # canvas 承载选区遮罩、边框、辅助线和拖拽手柄。
        self.canvas = tk.Canvas(
            # window 是只负责绘制的颜色键透明顶层。
            self.window,
            # background 使用透明颜色键，未绘图位置直接透出桌面。
            background=self.transparent_color,
            # highlightthickness=0 去掉 Canvas 焦点描边。
            highlightthickness=0,
            # borderwidth=0 去掉 Canvas 自身边框。
            borderwidth=0,
            # cursor 与输入层一致显示十字取框光标。
            cursor="crosshair",
        )

        # canvas 填满整个视觉顶层。
        self.canvas.pack(fill="both", expand=True)

        # ------------------------------- 构造浮动确认条 -------------------------------

        # coordinate_text 实时显示当前选区尺寸和左上角物理坐标。
        self.coordinate_text = tk.StringVar()

        # control_bar 是随选区移动的确认与取消命令条。
        self.control_bar = tk.Frame(
            # window 是控制条所在的透明视觉顶层。
            self.window,
            # background 是控制条白色底色。
            background=SURFACE,
            # highlightthickness 是控制条边框宽度。
            highlightthickness=1,
            # highlightbackground 是控制条浅色边框颜色。
            highlightbackground=FIELD_EDGE,
            # padx 是控制条内容的水平内边距。
            padx=10,
            # pady 是控制条内容的垂直内边距。
            pady=8,
        )

        # coordinate_label 读取 coordinate_text，不需要每次 render 手动配置控件文本。
        coordinate_label = tk.Label(
            # control_bar 是坐标摘要和命令按钮的共同父容器。
            self.control_bar,
            # textvariable 绑定实时更新的选区坐标摘要。
            textvariable=self.coordinate_text,
            # background 与控制条白色底色保持一致。
            background=SURFACE,
            # foreground 是坐标摘要的主文字颜色。
            foreground=INK,
            # font 指定摘要文字字体和字号。
            font=(FONT, 10),
        )

        # 坐标摘要靠左显示，并与命令按钮保持间距。
        coordinate_label.pack(side="left", padx=(2, 18))

        # cancel_button 放弃本次选区修改。
        cancel_button = app.record_button(
            self.control_bar,
            "取消",
            self.cancel,
            primary=False,
        )

        # 取消按钮使用次级样式并保留右侧间距。
        cancel_button.pack(side="left", ipadx=12, ipady=2, padx=(0, 8))

        # confirm_button 提交当前规范化矩形。
        confirm_button = app.record_button(
            self.control_bar,
            "使用此区域",
            self.confirm,
            primary=True,
        )

        # 确认按钮使用主样式并增加点击宽度。
        confirm_button.pack(side="left", ipadx=18, ipady=2)

        # ------------------------------- 绑定取框交互 -------------------------------

        # 输入层和视觉层共享同一套拖拽处理，平台差异不会改变交互语义。
        for event_canvas in (self.input_canvas, self.canvas):
            # 左键按下固定本轮命中模式和起始快照。
            event_canvas.bind("<ButtonPress-1>", self._on_press)

            # 按住左键移动时更新矩形和吸附辅助线。
            event_canvas.bind("<B1-Motion>", self._on_drag)

            # 左键释放结束本轮拖拽，并处理单击整窗选择。
            event_canvas.bind("<ButtonRelease-1>", self._on_release)

            # 未拖拽时根据命中区域更新鼠标指针。
            event_canvas.bind("<Motion>", self._on_motion)

        # 视觉 Canvas 尺寸变化后重新绘制所有桌面覆盖元素。
        self.canvas.bind("<Configure>", lambda _event: self._render())

        # 两个顶层窗口都支持 Escape 取消和 Enter 确认。
        for event_window in (self.input_window, self.window):
            event_window.bind("<Escape>", lambda _event: self.cancel())
            event_window.bind("<Return>", lambda _event: self.confirm())

        # 系统关闭请求与取消行为保持一致。
        self.window.protocol("WM_DELETE_WINDOW", self.cancel)

        # ------------------------------- 发布完整取框界面 -------------------------------

        # 显示此前通过 withdraw() 隐藏的输入层窗口。
        self.input_window.deiconify()

        # 立即处理待执行的布局、尺寸计算和界面重绘任务，
        # 确保窗口已按 geometry 设置完成，而不是等 mainloop 稍后处理。
        self.input_window.update_idletasks()

        # 再显示视觉层并刷新控件请求尺寸。
        self.window.deiconify()
        self.window.update_idletasks()

        # 首次绘制当前选区。
        self._render()

        # 视觉层提升到输入层和目标应用之上。
        self.window.lift()

        # 获取键盘焦点，使 Escape 和 Enter 立即可用。
        self.window.focus_force()

    def _desktop_point(self, event: tk.Event) -> tuple[int, int]:
        """把透明 Canvas 的局部事件坐标转换为虚拟桌面物理坐标。"""

        # ------------------------------- 读取虚拟桌面原点 -------------------------------

        # Canvas 坐标原点对应虚拟桌面左上角，支持位于主屏左侧/上方的负物理坐标。
        desktop_left, desktop_top, desktop_right, desktop_bottom = self.desktop_bounds

        # ------------------------------- 转换并收紧事件坐标 -------------------------------

        # x 加上虚拟桌面左偏移，并限制在桌面左右边界内。
        x = max(desktop_left, min(desktop_left + int(event.x), desktop_right))

        # y 加上虚拟桌面上偏移，并限制在桌面上下边界内。
        y = max(desktop_top, min(desktop_top + int(event.y), desktop_bottom))

        # ------------------------------- 返回物理像素坐标 -------------------------------

        # 返回可直接参与矩形运算的物理坐标。
        return x, y

    def _local_rectangle(
        self,
        rectangle: tuple[int, int, int, int] | None = None,
    ) -> tuple[int, int, int, int]:
        """把物理像素矩形平移为透明 Canvas 的局部坐标。"""

        # ------------------------------- 读取虚拟桌面原点 -------------------------------

        # 绘图时把物理桌面坐标平移为透明 Canvas 的局部坐标。
        desktop_left, desktop_top, _desktop_right, _desktop_bottom = self.desktop_bounds

        # ------------------------------- 选择源矩形 -------------------------------

        # 未显式传入矩形时使用当前选区。
        left, top, right, bottom = self.rectangle if rectangle is None else rectangle

        # ------------------------------- 返回 Canvas 局部边界 -------------------------------

        # 四条边统一减去虚拟桌面原点。
        return (
            left - desktop_left,
            top - desktop_top,
            right - desktop_left,
            bottom - desktop_top,
        )

    def _handle_centers(self) -> tuple[tuple[str, int, int], ...]:
        """返回当前选区八个缩放手柄的名称与物理坐标。"""

        # ------------------------------- 读取当前选区 -------------------------------

        # 八个命中点覆盖四角和四条边中点，行为与常见图像编辑器选区一致。
        left, top, right, bottom = self.rectangle

        # ------------------------------- 计算边缘中点 -------------------------------

        # middle_x 是上下边手柄的水平中心。
        middle_x = (left + right) // 2

        # middle_y 是左右边手柄的垂直中心。
        middle_y = (top + bottom) // 2

        # ------------------------------- 返回八个手柄 -------------------------------

        # 返回顺时针排列的四角和四边手柄。
        return (
            ("nw", left, top),  # northwest：左上角
            ("n", middle_x, top),  # north：上边中点
            ("ne", right, top),  # northeast：右上角
            ("e", right, middle_y),  # east：右边中点
            ("se", right, bottom),  # southeast：右下角
            ("s", middle_x, bottom),  # south：下边中点
            ("sw", left, bottom),  # southwest：左下角
            ("w", left, middle_y),  # west：左边中点
        )

    def _hit_test(self, x: int, y: int) -> str:
        """根据物理坐标判断本次拖拽应缩放、移动还是新建选区。"""

        # ------------------------------- 检查缩放手柄 -------------------------------

        # 先检测精确 handle，再检测选区内部；边角 resize 不会被整体移动抢占。
        for name, handle_x, handle_y in self._handle_centers():
            # 手柄绘制尺寸为 10x10，命中范围扩大到中心正负 10 像素便于操作。
            if abs(x - handle_x) <= 10 and abs(y - handle_y) <= 10:
                return name

        # ------------------------------- 检查选区内部 -------------------------------

        # 拆出当前选区边界。
        left, top, right, bottom = self.rectangle

        # 选区内部拖拽执行整体移动。
        if left < x < right and top < y < bottom:
            return "move"

        # 其它位置按下会从该点新建选区。
        return "new"

    def _set_cursor(self, mode: str) -> None:
        """让输入层和视觉层显示与当前命中模式一致的鼠标指针。"""

        # ------------------------------- 映射交互模式 -------------------------------

        # Tk 的标准 resize cursor 与当前命中边方向保持一致。
        cursor_by_mode = {
            # 左上或右下缩放：显示“左上 ↔ 右下”对角双箭头。
            "nw": "size_nw_se",
            "se": "size_nw_se",
            # 右上或左下缩放：显示“右上 ↔ 左下”对角双箭头。
            "ne": "size_ne_sw",
            "sw": "size_ne_sw",
            # 上边或下边缩放：显示垂直双箭头。
            "n": "sb_v_double_arrow",
            "s": "sb_v_double_arrow",
            # 左边或右边缩放：显示水平双箭头。
            "e": "sb_h_double_arrow",
            "w": "sb_h_double_arrow",
            # 移动整个选区：显示四方向移动光标。
            "move": "fleur",
            # 新建选区：显示十字准星光标。
            "new": "crosshair",
        }

        # ------------------------------- 应用鼠标指针 -------------------------------

        try:
            # 未知模式统一使用十字取框指针。
            cursor = cursor_by_mode.get(mode, "crosshair")

            # 视觉层和输入层必须保持同一指针。
            self.canvas.configure(cursor=cursor)
            self.input_canvas.configure(cursor=cursor)
        except tk.TclError:
            # 少数 Tk 发行版缺少方向 cursor 名称，crosshair 仍能完整操作。
            self.canvas.configure(cursor="crosshair")
            self.input_canvas.configure(cursor="crosshair")

    def _on_motion(self, event: tk.Event) -> None:
        """在未按下鼠标时根据当前位置更新指针形状。"""

        # ------------------------------- 拒绝拖拽期重判模式 -------------------------------

        # 拖拽期间 cursor 由已固定的 drag_mode 决定，不能在穿过边界时闪烁切换。
        if self.drag_mode is not None:
            return

        # ------------------------------- 更新悬停指针 -------------------------------

        # 把事件坐标转换为桌面坐标后执行一次命中测试。
        self._set_cursor(self._hit_test(*self._desktop_point(event)))

    def _on_press(self, event) -> None:
        """固定本轮拖拽模式、起点和原始矩形。"""

        # ------------------------------- 获取键盘焦点 -------------------------------

        # 本次拖拽固定 按下点、起始矩形和命中模式，后续 Motion 只计算相对变化。
        self.window.lift()

        # 强制把键盘输入焦点交给 self.window
        self.window.focus_force()

        # ------------------------------- 固定拖拽快照 -------------------------------

        # point 是按下位置对应的桌面物理坐标。
        point = self._desktop_point(event)

        # drag_mode 由按下时的手柄、内部或空白命中结果决定，局部变量保持非空 str 类型。
        drag_mode = self._hit_test(*point)

        # 实例字段保存本轮固定模式，供后续 Motion 和 Release 事件读取。
        self.drag_mode = drag_mode

        # drag_origin 作为本轮所有相对位移的固定原点。
        self.drag_origin = point

        # drag_start_rectangle 保留本轮按下前矩形，不在 Motion 中累计误差。
        self.drag_start_rectangle = self.rectangle

        # 新拖拽开始时清除上一轮吸附辅助线。
        self.guide_x = ()
        self.guide_y = ()

        # 按固定模式立即更新鼠标指针。
        self._set_cursor(drag_mode)

    def _on_drag(self, event) -> None:
        """根据固定拖拽快照计算移动、新建或缩放后的选区。"""

        # ------------------------------- 校验拖拽状态 -------------------------------

        # 缺少任一按下快照都表示当前 Motion 不属于有效左键拖拽。
        if (
            self.drag_mode is None
            or self.drag_origin is None
            or self.drag_start_rectangle is None
        ):
            return

        # ------------------------------- 读取当前与起始坐标 -------------------------------

        # point_x/point_y 是当前鼠标桌面物理坐标。
        point_x, point_y = self._desktop_point(event)

        # origin_x/origin_y 是本轮鼠标按下位置。
        origin_x, origin_y = self.drag_origin

        # start_* 是本轮按下前的稳定矩形。
        start_left, start_top, start_right, start_bottom = self.drag_start_rectangle

        # mode 是本轮固定的 move/new/resize 类型。
        mode = self.drag_mode

        # ------------------------------- 整体移动并吸附 -------------------------------

        # move 模式只平移选区，不改变宽高。
        if mode == "move":
            # 先按当前位移平移，再限制到虚拟桌面。
            moved = clamp_desktop_rectangle(
                # 四个坐标同时增加本轮指针位移，因此选区尺寸保持不变。
                (
                    start_left + point_x - origin_x,
                    start_top + point_y - origin_y,
                    start_right + point_x - origin_x,
                    start_bottom + point_y - origin_y,
                ),
                # desktop_bounds 防止整体移动后越出任一显示器联合范围。
                self.desktop_bounds,
                # 移动操作沿用拖拽开始时的宽度。
                minimum_width=start_right - start_left,
                # 移动操作沿用拖拽开始时的高度。
                minimum_height=start_bottom - start_top,
            )

            # 在保持宽高的前提下吸附到最近窗口或显示器边缘。
            self.rectangle, self.guide_x, self.guide_y = snap_moved_desktop_rectangle(
                # moved 是应用当前指针位移并完成桌面裁剪后的矩形。
                moved,
                # snap_rectangles 包含窗口、显示器和虚拟桌面吸附目标。
                self.snap_rectangles,
                # desktop_bounds 用于吸附后再次保证矩形完整可截图。
                self.desktop_bounds,
                # snap_threshold 是允许自动靠拢目标边缘的物理像素距离。
                threshold=self.snap_threshold,
            )

            # 重绘移动后的选区和辅助线。
            self._render()
            return

        # ------------------------------- 新建或缩放选区 -------------------------------

        # new 模式根据当前指针相对按下点的方向推导实际缩放边。
        if mode == "new":
            # 指针在原点右侧时移动东边，否则移动西边。
            horizontal_edge = "e" if point_x >= origin_x else "w"

            # 指针在原点下方时移动南边，否则移动北边。
            vertical_edge = "s" if point_y >= origin_y else "n"

            # 组合成 ne/nw/se/sw 四种角缩放模式。
            mode = horizontal_edge + vertical_edge

            # 向西新建时固定右边为按下点，并保证最低宽度。
            if "w" in mode:
                left = min(point_x, origin_x - self.minimum_width)
                right = origin_x
            else:
                # 向东新建时固定左边为按下点，并保证最低宽度。
                left = origin_x
                right = max(point_x, origin_x + self.minimum_width)

            # 向北新建时固定下边为按下点，并保证最低高度。
            if "n" in mode:
                top = min(point_y, origin_y - self.minimum_height)
                bottom = origin_y
            else:
                # 向南新建时固定上边为按下点，并保证最低高度。
                top = origin_y
                bottom = max(point_y, origin_y + self.minimum_height)
        else:
            # resize 模式从按下前矩形开始，只修改 mode 指定的边。
            left, top, right, bottom = (
                start_left,
                start_top,
                start_right,
                start_bottom,
            )

            # 西边拖动不能越过保留最低宽度后的右边界。
            if "w" in mode:
                left = min(point_x, right - self.minimum_width)

            # 东边拖动不能越过保留最低宽度后的左边界。
            if "e" in mode:
                right = max(point_x, left + self.minimum_width)

            # 北边拖动不能越过保留最低高度后的下边界。
            if "n" in mode:
                top = min(point_y, bottom - self.minimum_height)

            # 南边拖动不能越过保留最低高度后的上边界。
            if "s" in mode:
                bottom = max(point_y, top + self.minimum_height)

        # ------------------------------- 限制并吸附缩放结果 -------------------------------

        # resized 先保证选区完整位于虚拟桌面并满足最低尺寸。
        resized = clamp_desktop_rectangle(
            # 当前拖动边产生的候选物理像素矩形。
            (left, top, right, bottom),
            # desktop_bounds 是候选矩形允许存在的联合显示器范围。
            self.desktop_bounds,
            # minimum_width 防止左右边交叉或缩成不可录制宽度。
            minimum_width=self.minimum_width,
            # minimum_height 防止上下边交叉或缩成不可录制高度。
            minimum_height=self.minimum_height,
        )

        # 只吸附本轮正在移动的边，未移动边保持稳定。
        self.rectangle, self.guide_x, self.guide_y = snap_desktop_rectangle_edges(
            # resized 是已完成桌面裁剪和最低尺寸校验的候选矩形。
            resized,
            # mode 标识本轮实际移动的 n/s/e/w 边组合。
            mode,
            # snap_rectangles 提供窗口、显示器和虚拟桌面的候选边缘。
            self.snap_rectangles,
            # snap_threshold 是允许自动靠拢的最大物理像素距离。
            threshold=self.snap_threshold,
            # minimum_width 是吸附后仍必须保留的最小宽度。
            minimum_width=self.minimum_width,
            # minimum_height 是吸附后仍必须保留的最小高度。
            minimum_height=self.minimum_height,
        )

        # 发布本次 Motion 的最新视觉结果。
        self._render()

    def _on_release(self, event) -> None:
        """结束拖拽，并在短距离空白点击时执行整窗选择。"""

        # ------------------------------- 校验并计算释放位置 -------------------------------

        # 没有有效按下状态时忽略释放事件。
        if self.drag_mode is None or self.drag_origin is None:
            return

        # release_point 是释放位置的桌面物理坐标。
        release_point = self._desktop_point(event)

        # moved_distance 使用最大轴位移，4 像素内按单击处理。
        moved_distance = max(
            abs(release_point[0] - self.drag_origin[0]),
            abs(release_point[1] - self.drag_origin[1]),
        )

        # 空白处单击会选择该点下最小的可见顶层窗口，省去逐边校准。
        if self.drag_mode == "new" and moved_distance <= 4:
            # window_rectangles 已按面积从小到大排序，首个命中项最贴近可见内容。
            containing_windows = [
                rectangle
                for rectangle in self.window_rectangles
                if (
                    rectangle[0] <= release_point[0] < rectangle[2]
                    and rectangle[1] <= release_point[1] < rectangle[3]
                )
            ]

            # 命中窗口时直接使用其完整物理边框。
            if containing_windows:
                self.rectangle = containing_windows[0]

        # ------------------------------- 清理拖拽快照 -------------------------------

        # 释放后不再保留固定拖拽模式。
        self.drag_mode = None

        # 清空按下原点。
        self.drag_origin = None

        # 清空按下前矩形快照。
        self.drag_start_rectangle = None

        # 吸附辅助线只在拖拽期间显示。
        self.guide_x = ()
        self.guide_y = ()

        # 根据释放点重新显示普通 hover 指针。
        self._set_cursor(self._hit_test(*release_point))

        # 重绘最终矩形并移除辅助线。
        self._render()

    def _place_control_bar(self) -> None:
        """把确认条放到靠近选区且不遮挡边缘的位置。"""

        # ------------------------------- 读取控件与画布尺寸 -------------------------------

        # 控制条优先放在选区外侧；空间不足时才进入选区顶部，避免遮挡待对齐边缘。
        self.control_bar.update_idletasks()

        # bar_width 是按钮和坐标文本请求的实际宽度。
        bar_width = self.control_bar.winfo_reqwidth()

        # bar_height 是控制条请求的实际高度。
        bar_height = self.control_bar.winfo_reqheight()

        # canvas_width 是当前虚拟桌面视觉层宽度。
        canvas_width = self.canvas.winfo_width()

        # canvas_height 是当前虚拟桌面视觉层高度。
        canvas_height = self.canvas.winfo_height()

        # local rectangle 用于 Tk place 的局部坐标。
        left, top, right, bottom = self._local_rectangle()

        # x 尽量与选区左边对齐，同时完整限制在 Canvas 内。
        x = max(12, min(left, canvas_width - bar_width - 12))

        # ------------------------------- 选择垂直放置位置 -------------------------------

        # 选区上方空间足够时优先放在上方。
        if top >= bar_height + 18:
            y = top - bar_height - 10

        # 上方不足但下方足够时放在选区下方。
        elif canvas_height - bottom >= bar_height + 18:
            y = bottom + 10
        else:
            # 上下均不足时放入选区顶部并限制在 Canvas 内。
            y = max(12, min(top + 12, canvas_height - bar_height - 12))

        # ------------------------------- 提交控制条位置 -------------------------------

        # place 使用计算出的绝对 Canvas 坐标。
        self.control_bar.place(x=x, y=y)

        # 控制条始终位于遮罩和边框之上。
        self.control_bar.lift()

    def _render(self) -> None:
        # ------------------------------- 绘制透明选区与外围遮罩 -------------------------------

        # 删除上一帧所有带 selector tag 的矢量项。
        self.canvas.delete("selector")

        # Canvas 尚未完成布局时至少使用 1 像素宽。
        canvas_width = max(1, self.canvas.winfo_width())

        # Canvas 尚未完成布局时至少使用 1 像素高。
        canvas_height = max(1, self.canvas.winfo_height())

        # 当前选区转换为 Canvas 局部坐标。
        left, top, right, bottom = self._local_rectangle()

        # 选区内部保持颜色键透明；四个外围矩形使用稀疏遮罩区分非录制区域。
        mask_options = {
            "fill": INK,
            "outline": "",
            "stipple": "gray25",
            "tags": "selector",
        }

        # 上方遮罩覆盖选区顶部以外区域。
        self.canvas.create_rectangle(
            # x1=0 从虚拟桌面 Canvas 左边缘开始。
            0,
            # y1=0 从虚拟桌面 Canvas 上边缘开始。
            0,
            # x2=canvas_width 覆盖完整桌面宽度。
            canvas_width,
            # y2=top 截止到选区上边缘。
            top,
            # mask_options 提供统一遮罩填充、网点和标签。
            **mask_options,
        )

        # 下方遮罩覆盖选区底部以外区域。
        self.canvas.create_rectangle(
            # x1=0 从虚拟桌面 Canvas 左边缘开始。
            0,
            # y1=bottom 从选区下边缘开始。
            bottom,
            # x2=canvas_width 覆盖完整桌面宽度。
            canvas_width,
            # y2=canvas_height 截止到虚拟桌面 Canvas 下边缘。
            canvas_height,
            # mask_options 提供统一遮罩填充、网点和标签。
            **mask_options,
        )

        # 左侧遮罩覆盖选区同高范围的左侧区域。
        self.canvas.create_rectangle(
            # x1=0 从虚拟桌面 Canvas 左边缘开始。
            0,
            # y1=top 与选区上边缘对齐。
            top,
            # x2=left 截止到选区左边缘。
            left,
            # y2=bottom 与选区下边缘对齐。
            bottom,
            # mask_options 提供统一遮罩填充、网点和标签。
            **mask_options,
        )

        # 右侧遮罩覆盖选区同高范围的右侧区域。
        self.canvas.create_rectangle(
            # x1=right 从选区右边缘开始。
            right,
            # y1=top 与选区上边缘对齐。
            top,
            # x2=canvas_width 截止到虚拟桌面 Canvas 右边缘。
            canvas_width,
            # y2=bottom 与选区下边缘对齐。
            bottom,
            # mask_options 提供统一遮罩填充、网点和标签。
            **mask_options,
        )

        # 白色外描边保证深色窗口可见，蓝色内描边提供稳定的实际捕获边界。
        self.canvas.create_rectangle(
            # x1=left 是选区左边缘的 Canvas 局部坐标。
            left,
            # y1=top 是选区上边缘的 Canvas 局部坐标。
            top,
            # x2=right 是选区右边缘的 Canvas 局部坐标。
            right,
            # y2=bottom 是选区下边缘的 Canvas 局部坐标。
            bottom,
            # outline 是深色背景上仍清晰可见的白色外描边。
            outline=SURFACE,
            # width=4 让外描边比内描边宽一圈。
            width=4,
            # tags 便于下一次重绘统一删除选区图元。
            tags="selector",
        )
        self.canvas.create_rectangle(
            # x1=left 是实际捕获区域左边缘。
            left,
            # y1=top 是实际捕获区域上边缘。
            top,
            # x2=right 是实际捕获区域右边缘。
            right,
            # y2=bottom 是实际捕获区域下边缘。
            bottom,
            # outline 是表示最终捕获边界的主蓝色。
            outline=ACCENT,
            # width=2 保持边界清晰且不遮挡过多桌面内容。
            width=2,
            # tags 便于下一次重绘统一删除选区图元。
            tags="selector",
        )

        # ------------------------------- 绘制吸附辅助线 -------------------------------

        # 吸附发生时显示贯穿桌面的辅助线，释放鼠标后立即清除。
        desktop_left, desktop_top, _desktop_right, _desktop_bottom = self.desktop_bounds

        # 逐条绘制垂直辅助线。
        for coordinate in self.guide_x:
            # 物理 X 减去虚拟桌面左边得到 Canvas 局部 X。
            local_x = coordinate - desktop_left
            self.canvas.create_line(
                # x1=local_x 固定垂直辅助线的横坐标。
                local_x,
                # y1=0 从虚拟桌面 Canvas 顶部开始。
                0,
                # x2=local_x 保持终点横坐标不变。
                local_x,
                # y2=canvas_height 延伸到虚拟桌面 Canvas 底部。
                canvas_height,
                # fill 使用醒目的吸附提示色。
                fill="#F59E0B",
                # dash 设置短虚线节奏，避免误认为实际选区边界。
                dash=(5, 4),
                # width=1 保持辅助线轻量。
                width=1,
                # tags 便于鼠标释放后统一删除辅助线。
                tags="selector",
            )

        # 逐条绘制水平辅助线。
        for coordinate in self.guide_y:
            # 物理 Y 减去虚拟桌面上边得到 Canvas 局部 Y。
            local_y = coordinate - desktop_top
            self.canvas.create_line(
                # x1=0 从虚拟桌面 Canvas 左边缘开始。
                0,
                # y1=local_y 固定水平辅助线的纵坐标。
                local_y,
                # x2=canvas_width 延伸到虚拟桌面 Canvas 右边缘。
                canvas_width,
                # y2=local_y 保持终点纵坐标不变。
                local_y,
                # fill 使用醒目的吸附提示色。
                fill="#F59E0B",
                # dash 设置短虚线节奏，避免误认为实际选区边界。
                dash=(5, 4),
                # width=1 保持辅助线轻量。
                width=1,
                # tags 便于鼠标释放后统一删除辅助线。
                tags="selector",
            )

        # ------------------------------- 绘制八向缩放手柄 -------------------------------

        # 八个固定尺寸 handle 不随选区大小缩放，命中位置与绘制位置一一对应。
        for _name, handle_x, handle_y in self._handle_centers():
            # 手柄物理 X 转换为 Canvas 局部 X。
            local_x = handle_x - desktop_left

            # 手柄物理 Y 转换为 Canvas 局部 Y。
            local_y = handle_y - desktop_top
            self.canvas.create_rectangle(
                # x1 是以手柄中心向左扩展 5 像素。
                local_x - 5,
                # y1 是以手柄中心向上扩展 5 像素。
                local_y - 5,
                # x2 是以手柄中心向右扩展 5 像素。
                local_x + 5,
                # y2 是以手柄中心向下扩展 5 像素。
                local_y + 5,
                # fill 使用白色以便在任意桌面背景上识别。
                fill=SURFACE,
                # outline 使用深色勾勒手柄边界。
                outline=ACCENT,
                # width=1 保持手柄尺寸精确。
                width=1,
                # tags 便于下一次重绘统一删除手柄。
                tags="selector",
            )

        # ------------------------------- 更新坐标摘要与控制条 -------------------------------

        # width 是当前选区物理像素宽度。
        width = self.rectangle[2] - self.rectangle[0]

        # height 是当前选区物理像素高度。
        height = self.rectangle[3] - self.rectangle[1]

        # 坐标摘要同时显示左上角和宽高。
        self.coordinate_text.set(
            f"左 {self.rectangle[0]}  上 {self.rectangle[1]}  {width} × {height}"
        )

        # 根据最新选区位置重新安放浮动控制条。
        self._place_control_bar()

    def confirm(self) -> None:
        """确认并提交当前录制区域。"""

        # 确认发布最终物理像素矩形，再由主界面恢复预览。
        self._finish(self.rectangle)

    def cancel(self) -> None:
        """取消本次选择并保留主界面原有录制区域。"""

        # 取消不修改主界面已经保存的桌面选区。
        self._finish(None)

    def _finish(
        self,
        result: tuple[int, int, int, int] | None,
    ) -> None:
        """原子关闭两个顶层窗口，并发布唯一完成回调。"""

        # ------------------------------- 防止重复完成 -------------------------------

        # 按钮、快捷键和窗口协议可能同时触发，closed 保证只回调一次。
        if self.closed:
            return

        # 先标记关闭，销毁期间产生的重入事件会直接返回。
        self.closed = True

        # ------------------------------- 释放 Tk 资源 -------------------------------

        try:
            # 视觉层若曾获取 grab，销毁前主动释放。
            self.window.grab_release()
        except tk.TclError:
            # 未持有 grab 或窗口已开始销毁时无需额外处理。
            pass

        # 销毁视觉层及其 Canvas、控制条和按钮。
        self.window.destroy()

        # 销毁独立输入层，恢复底层应用鼠标交互。
        self.input_window.destroy()

        # ------------------------------- 发布选择结果 -------------------------------

        # result 为矩形表示确认，None 表示取消。
        self.on_complete(result)
