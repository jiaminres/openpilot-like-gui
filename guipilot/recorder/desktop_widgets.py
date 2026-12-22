"""录制器桌面端复用的 Tk Canvas 控件与绘图工具。"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk, font as tkfont
from .aurora import PAGE_COLORS, panel_edges, pill
from .theme import glyph, ACCENT, ACCENT_HOVER, BORDER, CANVAS, FIELD_EDGE, FONT, INK, MUTED, SUBTLE, SURFACE, TEXT, TINT
from typing import TYPE_CHECKING, Any, Sequence

from PIL import Image, ImageDraw, ImageTk

if TYPE_CHECKING:
    from .desktop_controller import GuiRecorderDesktopApp


def softened_hex_color(color: str, white_ratio: float = 0.82) -> str:
    """把六位 RGB 颜色按指定比例向白色混合。"""

    # ------------------------------- 解析 RGB 文本 -------------------------------

    # 画廊背景只接受六位 RGB；非法任务颜色使用稳定的中性浅蓝色。
    raw = color.strip().lstrip("#")

    # 非六位颜色不尝试猜测缩写或 alpha 通道。
    if len(raw) != 6:
        return "#EAF1F9"

    try:
        # 每两个十六进制字符还原一个 RGB 通道。
        channels = [int(raw[index : index + 2], 16) for index in (0, 2, 4)]
    except ValueError:
        # 非十六进制文本回退稳定颜色。
        return "#EAF1F9"

    # ------------------------------- 混合并编码颜色 -------------------------------

    # ratio 收紧到闭区间，外部主题值不能生成负通道或超过 FF 的非法颜色字符串。
    ratio = max(0.0, min(1.0, float(white_ratio)))

    # 每个原色通道按 ratio 向白色混合，得到低饱和度任务卡片底色。
    mixed = [round(value * (1.0 - ratio) + 255 * ratio) for value in channels]

    # 每个通道固定编码成两位大写十六进制文本。
    return "#" + "".join(f"{value:02X}" for value in mixed)


def widget_background(widget: tk.Misc, fallback: str = "#FFFFFF") -> str:
    """读取父控件背景色，无法读取时返回明确后备色。"""

    # ------------------------------- 查询父控件背景 -------------------------------

    # 自定义 Canvas 控件需要继承父容器底色，圆角之外才不会露出不一致的矩形背景。
    try:
        # cget 兼容 Tk/ttk 大多数容器；返回空值时继续使用明确的后备色。
        value = widget.cget("background")

        # 非空配置统一转换为普通字符串。
        if value:
            return str(value)
    except Exception:
        # 某些 ttk 控件不暴露 background 配置项，此处只做视觉降级。
        pass

    # 返回调用方提供的稳定后备颜色。
    return fallback


def canvas_drawable_size(canvas: tk.Canvas) -> tuple[int, int]:
    """返回扣除焦点描边和边框后的 Canvas 内部绘制尺寸。"""

    # ------------------------------- 计算 Canvas Chrome -------------------------------

    # winfo_width/height 包含 Canvas 的焦点描边和边框；绘图坐标只覆盖其内部内容区。
    chrome = int(float(canvas.cget("highlightthickness"))) + int(
        float(canvas.cget("borderwidth"))
    )

    # ------------------------------- 返回安全绘制尺寸 -------------------------------

    # 布局尚未完成时至少返回 2x2，防止圆角算法得到负坐标。
    return (
        max(2, int(canvas.winfo_width()) - chrome * 2),
        max(2, int(canvas.winfo_height()) - chrome * 2),
    )


def antialiased_rounded_rectangle_photo(
    canvas: tk.Canvas,
    *,
    width: int,
    height: int,
    radius: int,
    fill: str,
    outline: str = "",
    background: str | None = None,
    outline_width: int = 1,
) -> ImageTk.PhotoImage:
    """以四倍分辨率绘制圆角矩形，再缩小成 Tk 可显示的抗锯齿位图。"""

    # ------------------------------- 规范目标尺寸与配色 -------------------------------

    # 最小尺寸保证 Pillow 能创建有效图像；圆角半径不能超过目标短边的一半。
    target_width = max(1, int(width))
    target_height = max(1, int(height))
    target_radius = max(
        1,
        min(
            int(radius),
            target_width // 2,
            target_height // 2,
        ),
    )

    # background 默认继承 Canvas 底色，圆角外部像素与所在页面无缝衔接。
    resolved_background = (
        str(background) if background is not None else str(canvas.cget("background"))
    )

    # ------------------------------- 四倍超采样绘制 -------------------------------

    # scale=4 在控件尺寸与抗锯齿质量之间保持稳定平衡，避免 Tk 原生圆弧的阶梯边缘。
    scale = 4
    image = Image.new(
        "RGB",
        (target_width * scale, target_height * scale),
        resolved_background,
    )
    drawing = ImageDraw.Draw(image)
    drawing.rounded_rectangle(
        (
            scale,
            scale,
            max(scale, (target_width - 1) * scale),
            max(scale, (target_height - 1) * scale),
        ),
        radius=target_radius * scale,
        fill=str(fill),
        outline=str(outline) if outline else None,
        width=max(1, int(outline_width)) * scale,
    )

    # ------------------------------- 缩小并发布 PhotoImage -------------------------------

    # LANCZOS 把高分辨率边缘平均到目标像素，得到平滑稳定的圆角轮廓。
    resized = image.resize(
        (target_width, target_height),
        Image.Resampling.LANCZOS,
    )
    return ImageTk.PhotoImage(resized, master=canvas)


class AutoHideScrollbar(tk.Scrollbar):
    """仅在对应视图没有完整显示内容时占用布局宽度。"""

    def __init__(self, parent: tk.Misc, **kwargs: Any) -> None:
        # ------------------------------- 初始化原生滚动条 -------------------------------

        # 先让 Tk Scrollbar 创建原生资源。
        super().__init__(parent, **kwargs)

        # _pack_options 保存调用方的原始布局参数，内容再次溢出时按相同位置恢复。
        self._pack_options: dict[str, Any] | None = None

    def pack(self, cnf=None, **kwargs):
        # ------------------------------- 保存布局参数 -------------------------------

        # Tk 支持 pack(dict, **kwargs)；统一成一个副本，避免后续显隐修改调用方对象。
        options: dict[str, Any] = {}

        # cnf 存在时先复制字典形式配置。
        if cnf:
            options.update(dict(cnf))

        # 显式关键字覆盖 cnf 中同名值。
        options.update(kwargs)

        # 保存最终布局参数，恢复显示时原样复用。
        self._pack_options = options

        # 委托原生 pack 完成首次布局。
        return super().pack(**options)

    def set(self, first, last) -> None:
        # ------------------------------- 根据视图范围切换可见性 -------------------------------

        # yview=(0, 1) 表示全部内容已显示，此时隐藏无意义的滚动槽并归还横向空间。
        fully_visible = float(first) <= 0.0 and float(last) >= 1.0

        # 只有调用方已经执行过 pack 才能自动恢复布局。
        if self._pack_options is not None:
            # 内容完整显示且滚动条仍在布局中时将其移除。
            if fully_visible and self.winfo_manager():
                super().pack_forget()

            # 内容溢出且滚动条当前隐藏时按原参数恢复。
            elif not fully_visible and not self.winfo_manager():
                super().pack(**self._pack_options)

        # ------------------------------- 更新原生滑块 -------------------------------

        # 仍由原生 Scrollbar 更新滑块范围。
        super().set(first, last)


def draw_round_rect(
    canvas: tk.Canvas,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    radius: int,
    *,
    fill: str,
    outline: str = "",
    tags: str | tuple[str, ...] = "",
) -> None:
    """在 Canvas 上绘制可填充、可描边的圆角矩形。"""

    # ------------------------------- 规范化圆角半径 -------------------------------

    # radius 同时受宽高一半约束，避免窄控件产生反向矩形或越界圆弧。
    radius = max(1, min(radius, max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)))

    # ------------------------------- 绘制实心主体 -------------------------------

    # 两个相交矩形填充圆角矩形中部。
    canvas.create_rectangle(
        # x1 向右缩进圆角半径，避开左右圆角。
        x1 + radius,
        # y1 保持圆角矩形上边缘。
        y1,
        # x2 向左缩进圆角半径，避开左右圆角。
        x2 - radius,
        # y2 保持圆角矩形下边缘。
        y2,
        # fill 是圆角矩形主体填充色。
        fill=fill,
        # outline 为空，避免两个主体矩形产生内部接缝。
        outline="",
        # tags 让主体矩形和四角作为同一组图元管理。
        tags=tags,
    )
    canvas.create_rectangle(
        # x1 保持圆角矩形左边缘。
        x1,
        # y1 向下缩进圆角半径，避开上下圆角。
        y1 + radius,
        # x2 保持圆角矩形右边缘。
        x2,
        # y2 向上缩进圆角半径，避开上下圆角。
        y2 - radius,
        # fill 是圆角矩形主体填充色。
        fill=fill,
        # outline 为空，避免两个主体矩形产生内部接缝。
        outline="",
        # tags 让主体矩形和四角作为同一组图元管理。
        tags=tags,
    )

    # corner_arcs 依次保存左上、右上、右下、左下圆角的外接矩形和起始角度。
    corner_arcs = (
        (x1, y1, x1 + radius * 2, y1 + radius * 2, 90),
        (x2 - radius * 2, y1, x2, y1 + radius * 2, 0),
        (x2 - radius * 2, y2 - radius * 2, x2, y2, 270),
        (x1, y2 - radius * 2, x1 + radius * 2, y2, 180),
    )

    # 四个 90 度实心圆弧补齐两个主体矩形未覆盖的圆角。
    for arc_x1, arc_y1, arc_x2, arc_y2, start_angle in corner_arcs:
        canvas.create_arc(
            # arc_x1 是当前圆角外接矩形左边缘。
            arc_x1,
            # arc_y1 是当前圆角外接矩形上边缘。
            arc_y1,
            # arc_x2 是当前圆角外接矩形右边缘。
            arc_x2,
            # arc_y2 是当前圆角外接矩形下边缘。
            arc_y2,
            # start_angle 根据当前角所在方位选择圆弧起点。
            start=start_angle,
            # extent=90 只绘制一个四分之一圆。
            extent=90,
            # fill 与圆角矩形主体使用相同填充色。
            fill=fill,
            # outline 为空，避免填充圆弧自身产生接缝。
            outline="",
            # tags 让调用方能统一管理圆角矩形的全部 Canvas item。
            tags=tags,
        )

    # ------------------------------- 绘制可选轮廓 -------------------------------

    # 空 outline 表示调用方只需要填充，不创建额外边界项。
    if outline:
        # outline_segments 依次保存上、右、下、左四条直边的端点。
        outline_segments = (
            (x1 + radius, y1, x2 - radius, y1),
            (x2, y1 + radius, x2, y2 - radius),
            (x1 + radius, y2, x2 - radius, y2),
            (x1, y1 + radius, x1, y2 - radius),
        )

        # 先绘制四条直边，再由下方四段圆弧连接成完整轮廓。
        for line_x1, line_y1, line_x2, line_y2 in outline_segments:
            canvas.create_line(
                # line_x1 是当前轮廓直边起点 X。
                line_x1,
                # line_y1 是当前轮廓直边起点 Y。
                line_y1,
                # line_x2 是当前轮廓直边终点 X。
                line_x2,
                # line_y2 是当前轮廓直边终点 Y。
                line_y2,
                # fill 是调用方指定的圆角矩形边框色。
                fill=outline,
                # tags 让直边和圆弧作为同一组图元管理。
                tags=tags,
            )

        # 四段轮廓圆弧与上方实心圆弧共享同一组外接矩形。
        for arc_x1, arc_y1, arc_x2, arc_y2, start_angle in corner_arcs:
            canvas.create_arc(
                # arc_x1 是当前轮廓圆弧外接矩形左边缘。
                arc_x1,
                # arc_y1 是当前轮廓圆弧外接矩形上边缘。
                arc_y1,
                # arc_x2 是当前轮廓圆弧外接矩形右边缘。
                arc_x2,
                # arc_y2 是当前轮廓圆弧外接矩形下边缘。
                arc_y2,
                # start_angle 与对应填充圆弧的起始角度一致。
                start=start_angle,
                # extent=90 只描出当前四分之一圆边界。
                extent=90,
                # outline 是调用方指定的圆角矩形边框色。
                outline=outline,
                # style="arc" 禁止 Canvas 闭合并填充该圆弧。
                style="arc",
                # tags 让轮廓与主体作为同一组图元管理。
                tags=tags,
            )


class RoundedButton(tk.Canvas):
    """支持圆角绘制、鼠标状态和键盘操作的 Canvas 命令按钮。"""

    def __init__(
        self,
        parent: tk.Misc,
        text: str,
        command: Callable[[], Any],
        *,
        primary: bool,
        font_px: int | None = None,
    ) -> None:
        # ------------------------------- 保存命令与显示文本 -------------------------------

        # 保存按钮命令和可变显示文本；Canvas 重绘时不会依赖 Tk Button 的内部状态。
        self._command = command
        self._caption_size = -font_px if font_px else 10

        # _text 是 configure/cget 和重绘共同读取的按钮标题。
        self._text = text

        current = parent
        while current is not None and not hasattr(current, "workbench_page"):
            current = current.master
        self._page = getattr(current, "workbench_page", "")
        self._primary = bool(primary)
        self._normal_fill = ACCENT if primary else SURFACE
        self._active_fill = ACCENT_HOVER if primary else SUBTLE
        self._text_fill = SURFACE if primary else TEXT
        self._active_text_fill = SURFACE if primary else ACCENT
        self._outline = ACCENT if primary else FIELD_EDGE
        self._focused = False

        # ------------------------------- 初始化交互状态 -------------------------------

        # state/hovered/pressed 是绘制和事件处理共享的轻量交互状态。
        self._state = "normal"

        # _hovered 只表示指针是否位于按钮边界内。
        self._hovered = False

        # _pressed 同时覆盖鼠标按压和键盘空格按压状态。
        self._pressed = False

        # _shape_photo 持有当前抗锯齿圆角背景，防止 Tk 提前回收正在显示的 PhotoImage。
        self._shape_photo: ImageTk.PhotoImage | None = None

        # ------------------------------- 创建 Canvas 控件 -------------------------------

        # Canvas 背景跟随父容器，按钮圆角之外不会出现异色矩形。
        bg = widget_background(parent)

        width = max(72, min(310, tkfont.Font(root=parent, font=(FONT, self._caption_size)).measure(text) + 26))
        super().__init__(parent, width=width, height=34, background=bg, takefocus=1,
                         highlightthickness=0, bd=0, cursor="hand2")
        self.bind("<FocusIn>", lambda _e: self._set_focus(True))
        self.bind("<Configure>", lambda _event: self._redraw())

        # 指针进入和离开分别维护 hover 状态。
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

        # 鼠标按下和释放共同保证命令只在控件边界内完整点击后执行。
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)

        # 空格采用按下显示状态、释放执行命令的标准按钮语义。
        self.bind("<KeyPress-space>", self._on_space_press)
        self.bind("<KeyRelease-space>", self._on_space_release)

        # 回车直接执行当前聚焦按钮的命令。
        self.bind("<Return>", self._on_return)

        # 焦点移出时清除可能残留的键盘按压状态。
        self.bind("<FocusOut>", self._on_focus_out)

        # 构造结束后立即绘制首次外观。
        self._redraw()

    def configure(self, cnf: Any = None, **kwargs: Any) -> Any:
        # ------------------------------- 解析标准 configure 调用 -------------------------------

        # 兼容标准 Tk configure 查询和字典调用形式，现有页面无需区分自定义控件。
        if cnf is not None:
            # 字符串参数表示查询单个底层 Canvas 配置项。
            if isinstance(cnf, str):
                return super().configure(cnf)

            # 字典形式配置与显式关键字合并，显式关键字保持更高优先级。
            kwargs.update(cnf)

        # ------------------------------- 应用按钮专属配置 -------------------------------

        # custom 列出由 Canvas 自己维护、不能直接传给底层 Canvas 的 Button 风格参数。
        custom = {
            "text",
            "background",
            "activebackground",
            "foreground",
            "activeforeground",
            "highlightbackground",
            "highlightcolor",
            "state",
        }

        # 遍历副本，允许循环内把自定义字段从 kwargs 中移除。
        for key in list(kwargs):
            # value 是当前待应用的配置值。
            value = kwargs[key]

            # 非按钮专属字段留给底层 Canvas 处理。
            if key not in custom:
                continue

            # 专属字段不能继续传给 Canvas，否则 Tk 会报告未知配置项。
            kwargs.pop(key)

            # text 更新后由本方法末尾统一重绘。
            if key == "text":
                self._text = str(value)

            # background 对应按钮静止背景，而不是 Canvas 圆角外背景。
            elif key == "background":
                self._normal_fill = str(value)

            # activebackground 对应指针悬停背景。
            elif key == "activebackground":
                self._active_fill = str(value)

            # foreground 对应静止文字颜色。
            elif key == "foreground":
                self._text_fill = str(value)

            # activeforeground 对应悬停和按下文字颜色。
            elif key == "activeforeground":
                self._active_text_fill = str(value)

            # 两个标准 highlight 配置在本组合控件中统一映射为按钮轮廓色。
            elif key in {"highlightbackground", "highlightcolor"}:
                self._outline = str(value)

            # state 同时控制视觉状态、焦点参与和指针形状。
            elif key == "state":
                self._state = str(value)

                # 禁用按钮不应继续停留在键盘焦点链，也不能保留按下视觉状态。
                self._pressed = False

                # 底层 Canvas 仍负责实际焦点链和鼠标指针配置。
                super().configure(
                    takefocus=0 if self._state == "disabled" else 1,
                    cursor="arrow" if self._state == "disabled" else "hand2",
                )

        # ------------------------------- 应用底层 Canvas 配置 -------------------------------

        # 剩余字段都是合法 Canvas 配置，批量委托原生控件。
        if kwargs:
            super().configure(**kwargs)

        # 配置更新后统一刷新一次外观。
        self._redraw()

        # Tk configure 的设置形式没有业务返回值。
        return None

    # config 保持与标准 Tk 控件一致的 configure 别名。
    config = configure

    def cget(self, key: str) -> Any:
        # ------------------------------- 查询按钮配置 -------------------------------

        # text/state 由 RoundedButton 自己维护，其它配置继续委托给底层 Canvas。
        if key == "text":
            return self._text

        # state 返回组合控件保存的逻辑状态。
        if key == "state":
            return self._state

        # 其它配置直接查询底层 Canvas。
        return super().cget(key)

    def _set_focus(self, focused):
        self._focused = focused
        self._redraw()

    def _current_fill(self) -> str:
        if self._state == "disabled":
            return "#EEF2F7"
        if self._pressed:
            if self._normal_fill == SURFACE:
                return TINT
            return "#193F8C" if self._normal_fill == ACCENT else self._active_fill
        return self._active_fill if self._hovered else self._normal_fill

    def _redraw(self) -> None:
        self.delete("all")
        width, height = canvas_drawable_size(self)
        if min(width, height) < 5:
            return
        disabled = self._state == "disabled"
        text_fill = "#8291A6" if disabled else (
            self._active_text_fill if self._hovered or self._pressed else self._text_fill)
        outline = BORDER if disabled else self._outline
        if not disabled and self._focused:
            outline = "#153F92" if self._normal_fill == ACCENT else ACCENT
        elif not disabled and self._hovered and outline == FIELD_EDGE:
            outline = "#A0B6D4"
        has_gradient = (self._primary and self._normal_fill == ACCENT and self._page in PAGE_COLORS
                        and not disabled and not self._pressed)
        if has_gradient:
            _, start, end = PAGE_COLORS[self._page]
            if self._hovered:
                start, end = end, start
            face = pill(width-2, height-2, start, end, radius=10,
                        edge="#282562" if self._focused else None)
            self._shape_photo = ImageTk.PhotoImage(face, master=self)
        else:
            self._shape_photo = antialiased_rounded_rectangle_photo(
                self, width=width, height=height, radius=9, fill=self._current_fill(),
                outline=outline, outline_width=2 if self._focused and not disabled else 1,
                background=str(self.cget("background")))
        self.create_image(width//2, height//2, image=self._shape_photo, tags="button")
        shift = 0
        if self._primary and width >= 170 and self._page and len(self._text) <= 8:
            estimated = self.tk.call("font", "measure", (FONT, self._caption_size, "bold"), self._text)
            if int(estimated) + 46 < width:
                shift = 12
                self._symbol = ImageTk.PhotoImage(glyph(self._page, text_fill, 16), master=self)
                self.create_image((width-int(estimated))//2-12, height//2, image=self._symbol, tags="button")
        caption = self.create_text(width // 2 + shift, height // 2 + int(self._pressed), text=self._text,
                                   fill=text_fill, font=(FONT, self._caption_size, "bold" if has_gradient else "normal"))
        for point_size in ((self._caption_size+1, self._caption_size+2) if self._caption_size < 0 else (9, 8)):
            bounds = self.bbox(caption)
            if bounds is None or bounds[2]-bounds[0] <= width-10:
                break
            self.itemconfigure(caption, font=(FONT, point_size))

    def _on_enter(self, _event) -> None:
        # ------------------------------- 进入按钮 -------------------------------

        # 指针进入时切换 hover 配色，不改变按钮按下状态。
        self._hovered = True

        # 立即刷新 hover 外观。
        self._redraw()

    def _on_leave(self, _event) -> None:
        # ------------------------------- 离开按钮 -------------------------------

        # 指针离开同时取消 pressed，防止在按钮外释放仍触发命令。
        self._hovered = False
        self._pressed = False

        # 立即恢复静止外观。
        self._redraw()

    def _on_press(self, _event) -> None:
        # ------------------------------- 鼠标按下 -------------------------------

        # 禁用按钮不取得焦点，也不进入 pressed 视觉状态。
        if self._state == "disabled":
            return

        # 鼠标点击同时取得键盘焦点，后续可直接使用空格或回车重复执行。
        self.focus_set()

        # 标记本次按压由当前按钮开始。
        self._pressed = True

        # 绘制按下状态。
        self._redraw()

    def _on_release(self, event: tk.Event) -> None:
        # ------------------------------- 鼠标释放 -------------------------------

        # disabled 按钮完全忽略释放事件。
        if self._state == "disabled":
            return

        # 只有在本控件内按下并仍在边界内释放，才执行一次 command。
        was_pressed = self._pressed

        # 先清除按压状态，命令执行期间按钮外观已经恢复。
        self._pressed = False

        # 刷新释放后的外观。
        self._redraw()

        # 同时校验按压来源和释放坐标，防止拖出按钮后误触发。
        if (
            was_pressed
            and 0 <= event.x <= self.winfo_width()
            and 0 <= event.y <= self.winfo_height()
        ):
            # 完整点击成立时执行一次绑定命令。
            self._command()

    def _on_space_press(self, _event) -> str:
        # ------------------------------- 空格按下 -------------------------------

        # 空格按下先显示 pressed 状态，命令只在释放时触发一次。
        if self._state != "disabled":
            self._pressed = True
            self._redraw()

        # 阻止空格继续传播到父容器。
        return "break"

    def _on_space_release(self, _event) -> str:
        # ------------------------------- 空格释放 -------------------------------

        # 焦点仍在按钮且确实经历过按下时，空格释放等价于鼠标完整点击。
        should_invoke = self._state != "disabled" and self._pressed

        # 无论是否执行命令都先恢复静止状态。
        self._pressed = False
        self._redraw()

        # 只有有效按压周期才执行命令。
        if should_invoke:
            self._command()

        # 阻止空格继续传播到父容器。
        return "break"

    def _on_return(self, _event) -> str:
        # ------------------------------- 回车执行 -------------------------------

        # 回车遵循桌面按钮惯例直接执行当前命令。
        if self._state != "disabled":
            self._command()

        # 阻止回车继续传播到父容器。
        return "break"

    def _on_focus_out(self, _event) -> None:
        self._pressed = False
        self._set_focus(False)


class RoundedEntry(tk.Canvas):
    """以 Canvas 绘制圆角边框、以内嵌原生 Entry 负责文本输入。"""

    def __init__(self, parent: tk.Misc, var: tk.Variable, *, path_field=False) -> None:
        # ------------------------------- 创建外层 Canvas -------------------------------

        # Canvas 负责圆角边框，内部原生 Entry 负责文本编辑、选择和输入法行为。
        bg = widget_background(parent)

        # 外层 Canvas 高度固定，背景继承父容器且不绘制系统边框。
        super().__init__(
            # parent 是圆角输入框所在的 Tk 容器。
            parent,
            # height=34 为圆角边框和内部 Entry 留出稳定高度。
            height=34,
            # background 填充圆角之外的 Canvas 区域。
            background=bg,
            # highlightthickness=0 去掉外层 Canvas 焦点框。
            highlightthickness=0,
            # bd=0 去掉外层 Canvas 系统边框。
            bd=0,
        )

        # ------------------------------- 初始化边框状态 -------------------------------

        self._outline = FIELD_EDGE

        # ------------------------------- 创建原生文本输入框 -------------------------------

        # textvariable 直接连接外部 Tk Variable，页面读取时不需要额外同步。
        self.entry = tk.Entry(
            # self 是绘制圆角外框的 RoundedEntry Canvas。
            self,
            # textvariable 是外部表单与输入框共用的 Tk 状态变量。
            textvariable=var,
            # relief="flat" 去掉原生 Entry 立体边框。
            relief="flat",
            # borderwidth=0 由外层 Canvas 统一绘制边界。
            borderwidth=0,
            # highlightthickness=0 去掉原生 Entry 焦点框。
            highlightthickness=0,
            # background 是输入区域底色。
            background="#FFFFFF",
            # foreground 是已输入文字颜色。
            foreground=INK, insertbackground=ACCENT,
            disabledbackground=SURFACE, disabledforeground=MUTED,
            selectbackground=TINT, selectforeground=INK, font=(FONT, 10),
        )

        # ------------------------------- 嵌入并绑定输入框 -------------------------------

        # _window 是 Canvas 内嵌窗口 item，resize 时只调整它而不重建 Entry。
        self._window = self.create_window(11, 6, anchor="nw", window=self.entry)

        # 点击圆角空白区域也把焦点交给真正的 Entry。
        self.bind("<Configure>", self._redraw)

        # 外层 Canvas 的点击统一转发为内部 Entry 聚焦。
        self.bind("<Button-1>", lambda _event: self.entry.focus_set())

        # 内部 Entry 的焦点变化只影响圆角边框颜色。
        self.entry.bind("<FocusIn>", lambda _event: self._set_focus(True))
        self.entry.bind("<FocusOut>", lambda _event: self._set_focus(False))

        self._path_field = path_field
        if path_field:
            # Elision is display-only: editing/copying always sees the original path.
            self._path_font = tkfont.Font(root=self, font=self.entry.cget("font"))
            self._path_var = var
            self._path_trace = var.trace_add("write", self._schedule_path_display)
            self._path_job = None
            self.entry.bind("<Map>", self._schedule_path_display, add="+")
            self.entry.bind("<Configure>", self._schedule_path_display, add="+")

        # 构造结束后立即绘制首次边框。
        self._redraw()

    def _schedule_path_display(self, *_args):
        if self._path_job is None:
            self._path_job = self.after_idle(self._place_entry)

    def _place_entry(self):
        if self._path_field and self._path_job is not None:
            self.after_cancel(self._path_job)
            self._path_job = None
        width, height = self.winfo_width(), self.winfo_height()
        super().delete("path_prefix")
        blurred = self._path_field and self.entry.focus_get() != self.entry
        clipped = blurred and self._path_font.measure(self.entry.get()) > width - 22
        inset = 28 if clipped else 11
        if clipped:
            self.create_text(10, height//2, anchor="w", text="…", fill=MUTED,
                             font=(FONT, 10), tags="path_prefix")
        self.coords(self._window, inset, 6)
        self.itemconfigure(self._window, width=max(1, width-inset-11), height=max(1, height-12))
        if blurred:
            self.entry.xview_moveto(1.0 if clipped else 0.0)

    def destroy(self):
        if self._path_field:
            if self._path_job is not None:
                self.after_cancel(self._path_job)
            self._path_var.trace_remove("write", self._path_trace)
        super().destroy()

    def _set_focus(self, focused: bool) -> None:
        # ------------------------------- 更新焦点外观 -------------------------------

        # 聚焦时使用浅蓝描边，离焦恢复中性边框。
        self._outline = ACCENT if focused else FIELD_EDGE

        # 只重绘边框和内嵌窗口尺寸，不重建文本控件。
        self._redraw()

    def _redraw(self, _event: tk.Event | None = None) -> None:
        # ------------------------------- 清理旧背景 -------------------------------

        # 只删除背景 item，不能删除仍承载 Entry 的 Canvas window item。
        super().delete("entry_bg")

        # 当前尺寸至少保持 2x2，避免窗口首次布局前产生负坐标。
        width = max(2, self.winfo_width())
        height = max(2, self.winfo_height())

        # ------------------------------- 重绘边框并调整输入区 -------------------------------

        if min(width, height) < 5:
            return
        self._shape_photo = antialiased_rounded_rectangle_photo(
            self, width=width, height=height, radius=8, fill=SURFACE, outline=self._outline)
        self.create_image(0, 0, image=self._shape_photo, anchor="nw", tags="entry_bg")

        # 背景必须位于内嵌 Entry 窗口之下。
        self.tag_lower("entry_bg")

        self._place_entry()

    def get(self) -> str:
        # ------------------------------- 兼容 Entry 读取接口 -------------------------------

        # 暴露与标准 Entry 相同的读取接口，调用方无需知道内部组合结构。
        return str(self.entry.get())

    def delete(self, *args: Any) -> None:
        # ------------------------------- 兼容 Entry 删除接口 -------------------------------

        # 删除范围参数原样转发给内部 Entry。
        self.entry.delete(*args)

    def insert(self, *args: Any) -> None:
        # ------------------------------- 兼容 Entry 插入接口 -------------------------------

        # 插入位置和文本参数原样转发给内部 Entry。
        self.entry.insert(*args)


class RoundedDropdown(tk.Canvas):
    """使用圆角 Canvas 外观和原生 Menu 行为的单选下拉控件。"""

    def __init__(
        self,
        parent: tk.Misc,
        var: tk.Variable,
        *,
        choices: Sequence[str],
        command: Callable[[], Any] | None = None,
    ) -> None:
        # ------------------------------- 保存下拉框配置 -------------------------------

        # var 是当前选项的唯一状态源；choices 在构造时冻结，菜单生命周期内不动态变化。
        self._var = var

        # choices 统一转换为不可变字符串元组。
        self._choices = tuple(str(choice) for choice in choices)

        # command 在选项写入变量后执行，可为空。
        self._command = command

        # _hovered 控制边框与背景的轻量悬停反馈。
        self._hovered = False
        self._focused = False
        self._font = tkfont.Font(root=parent, font=(FONT, 10))

        # ------------------------------- 创建原生菜单 -------------------------------

        # Menu 作为父容器子资源创建，主窗口销毁时由 Tk 一并回收。
        self._menu = tk.Menu(parent, tearoff=0, borderwidth=0, activeborderwidth=0,
                             font=(FONT, 10), foreground=TEXT, background=SURFACE,
                             activeforeground=ACCENT, activebackground=TINT)

        # 每个候选值对应一个原生菜单命令。
        self.set_choices(self._choices)

        # ------------------------------- 创建外层 Canvas -------------------------------

        # 圆角外区域使用父容器背景。
        bg = widget_background(parent)

        # Canvas 负责焦点、事件和自定义外观，菜单仍使用系统原生弹出行为。
        super().__init__(
            # parent 是下拉框所在的 Tk 容器。
            parent,
            # width 是下拉框默认像素宽度。
            width=74,
            # height 与录制页按钮和输入框保持一致。
            height=34,
            # background 填充圆角之外的 Canvas 区域。
            background=bg,
            # 自定义下拉框保留原外观，同时加入标准键盘焦点链。
            takefocus=1,
            # highlightthickness 是键盘焦点框宽度。
            highlightthickness=0,
            # highlightbackground 是未聚焦时与父容器一致的焦点框颜色。
            highlightbackground=bg,
            # highlightcolor 是键盘聚焦时的高对比边框色。
            highlightcolor="#0B5CAD",
            # bd=0 去掉 Canvas 自身系统边框。
            bd=0,
            # cursor 表明该控件可点击打开菜单。
            cursor="hand2",
        )

        # ------------------------------- 绑定交互事件 -------------------------------

        # 尺寸变化时按当前可用区域重绘。
        self.bind("<Configure>", lambda _event: self._redraw())

        # 指针进入和离开维护悬停外观。
        self.bind("<FocusIn>", lambda _e: self._set_focus(True))
        self.bind("<FocusOut>", lambda _e: self._set_focus(False))
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

        # 鼠标单击打开菜单。
        self.bind("<Button-1>", self._show_menu)

        # 回车、空格和向下键都遵循桌面下拉框惯例打开菜单。
        self.bind("<Return>", self._show_menu)
        self.bind("<space>", self._show_menu)
        self.bind("<Down>", self._show_menu)

        # Updating an execution target replaces the dropdown but reuses the variable.
        self._trace = self._var.trace_add("write", lambda *_args: self._redraw())
        self._redraw()

    def destroy(self) -> None:
        if self._trace is not None:
            self._var.trace_remove("write", self._trace)
            self._trace = None
        if self._menu.winfo_exists():
            self._menu.destroy()
        super().destroy()

    def set_choices(self, choices: Sequence[str]) -> None:
        self._choices = tuple(choices)
        self._menu.delete(0, "end")
        for choice in self._choices:
            self._menu.add_command(label=choice, command=lambda value=choice: self._select(value))

    def _select(self, value: str) -> None:
        # ------------------------------- 提交菜单选择 -------------------------------

        # 先提交变量和视觉状态，再通知页面执行依赖该新值的逻辑。
        self._var.set(value)

        # 立即刷新下拉框显示文本。
        self._redraw()

        # 可选回调读取到的已经是新变量值。
        if self._command is not None:
            self._command()

    def _show_menu(self, _event: tk.Event | None = None) -> str:
        # ------------------------------- 发布原生菜单 -------------------------------

        # 鼠标或键盘打开菜单时先保留焦点，菜单关闭后 Tab 顺序仍从当前控件继续。
        self.focus_set()

        # 菜单左边缘对齐控件，顶部位于控件底边下方 2 像素。
        self._menu.post(
            self.winfo_rootx(), self.winfo_rooty() + self.winfo_height() + 2
        )

        # 把键盘焦点交给菜单，方向键可以直接选择项目。
        self._menu.focus_set()

        # 阻止触发键继续传播。
        return "break"

    def _on_enter(self, _event: tk.Event | None = None) -> None:
        # ------------------------------- 进入下拉框 -------------------------------

        # hover 只改变边框和底色，不自动打开菜单。
        self._hovered = True

        # 立即绘制悬停外观。
        self._redraw()

    def _on_leave(self, _event: tk.Event | None = None) -> None:
        # ------------------------------- 离开下拉框 -------------------------------

        # 指针离开恢复静止外观。
        self._hovered = False

        # 立即绘制静止外观。
        self._redraw()

    def _set_focus(self, value: bool) -> None:
        self._focused = value
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        width, height = canvas_drawable_size(self)
        if min(width, height) < 5:
            return
        edge = ACCENT if self._focused else "#9DB5D3" if self._hovered else FIELD_EDGE
        self._shape_photo = antialiased_rounded_rectangle_photo(
            self, width=width, height=height, radius=8,
            fill=SUBTLE if self._hovered else SURFACE, outline=edge)
        self.create_image(0, 0, image=self._shape_photo, anchor="nw", tags="dropdown")
        value = str(self._var.get())
        available = max(1, width - 39)
        if self._font.measure(value) > available:
            lo, hi = 0, len(value)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self._font.measure(value[:mid] + "…") <= available:
                    lo = mid
                else:
                    hi = mid - 1
            value = value[:lo] + "…"
        self.create_text(11, height // 2, anchor="w", text=value, fill=INK, font=self._font)
        cx, cy = width - 15, height // 2
        self.create_line(cx-4, cy-2, cx, cy+2, cx+4, cy-2, width=2,
                         capstyle="round", joinstyle="round", fill=MUTED)


class IconButtonCanvas(tk.Canvas):
    """保存播放器图标状态和 Tk 图片引用的固定尺寸 Canvas。"""

    # _gui_icon_kind 取 play_pause 或 fast_forward，决定绘制的熟悉图标。
    _gui_icon_kind: str

    # _gui_icon_hover 记录指针是否位于按钮内。
    _gui_icon_hover: bool

    # _gui_icon_photo 持有当前 PhotoImage 强引用，防止 Tk 绘制前被垃圾回收。
    _gui_icon_photo: ImageTk.PhotoImage | None


class DesktopUiMixin:
    """提供录制、审核和训练页面共用的轻量 Tk 控件工厂。"""

    def _labeled_entry(
        self: GuiRecorderDesktopApp,
        parent: tk.Misc,
        label: str,
        var: tk.Variable,
    ) -> None:
        # ------------------------------- 创建标准纵向表单项 -------------------------------

        # 训练页旧式表单项由标题和横向自适应 Entry 组成。
        label_widget = ttk.Label(parent, text=label, style="Muted.TLabel")

        # 标题左对齐，并与上一项保留 8 像素间距。
        label_widget.pack(anchor="w", pady=(8, 2))

        # 输入框横向占满父容器。
        entry = ttk.Entry(parent, textvariable=var)
        entry.pack(fill="x")

    def _small_labeled_entry(
        self: GuiRecorderDesktopApp,
        parent: tk.Misc,
        label: str,
        var: tk.Variable,
        column: int,
    ) -> None:
        # ------------------------------- 创建双列紧凑表单项 -------------------------------

        # 两列紧凑参数项各自占据等权 grid 列。
        box = ttk.Frame(parent, style="Rail.TFrame")

        # 第二列左侧增加 6 像素间距，第一列保持与容器左边缘对齐。
        box.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 6, 0))

        # 当前列获得全部可分配横向空间。
        parent.grid_columnconfigure(column, weight=1)

        # 字段标题在输入框上方左对齐。
        label_widget = ttk.Label(box, text=label, style="Muted.TLabel")
        label_widget.pack(anchor="w")

        # width 只提供最小字符宽度，最终仍横向填满当前列。
        entry = ttk.Entry(box, textvariable=var, width=10)
        entry.pack(fill="x")

    def _record_label(
        self: GuiRecorderDesktopApp,
        parent: tk.Misc,
        text: str,
    ) -> None:
        # ------------------------------- 创建录制页字段标题 -------------------------------

        # 录制页标签统一使用中性次级文字，避免各字段自行声明不一致样式。
        label_widget = tk.Label(
            # parent 是字段标题所在的录制页表单容器。
            parent,
            # text 是当前字段名称。
            text=text,
            # background 与录制页白色表单背景一致。
            background="#FFFFFF",
            # foreground 使用弱化文字色区分标题和输入内容。
            foreground=TEXT,
            # font 指定录制页字段标题统一字体和字号。
            font=(FONT, 10),
        )

        # 字段标题左对齐，并在上下字段之间保留稳定间距。
        label_widget.pack(anchor="w", pady=(6, 4))

    def _record_entry(
        self: GuiRecorderDesktopApp,
        parent: tk.Misc,
        var: tk.Variable,
        *,
        path_field: bool = False,
    ) -> RoundedEntry:
        # ------------------------------- 创建录制页文本框 -------------------------------

        # 录制页文本框统一使用支持圆角和原生输入法的组合控件。
        return RoundedEntry(parent, var, path_field=path_field)

    def _record_small_entry(
        self: GuiRecorderDesktopApp,
        parent: tk.Misc,
        label: str,
        var: tk.Variable,
        column: int,
        *,
        vertical_padding: tuple[int, int] = (14, 10),
    ) -> None:
        # ------------------------------- 创建录制页双列参数项 -------------------------------

        # 紧凑录制参数项由独立两列 grid 承载，窗口变宽时平均分配额外空间。
        box = tk.Frame(parent, background="#FFFFFF")

        # 第一列贴左，第二列增加 14 像素列间距。
        box.grid(
            # row=0 表示两个紧凑字段位于同一行。
            row=0,
            # column 决定当前字段位于左列还是右列。
            column=column,
            # sticky="ew" 让字段容器横向填满网格单元。
            sticky="ew",
            # padx 只在第二列左侧增加列间距。
            padx=(0 if column == 0 else 14, 0),
            # pady 由调用方控制本组字段上下间距。
            pady=vertical_padding,
        )

        # 当前列获得等权横向伸缩能力。
        parent.grid_columnconfigure(column, weight=1)

        # 创建当前参数的次级文字标题。
        label_widget = tk.Label(
            # box 是当前紧凑字段的独立容器。
            box,
            # text 是当前参数名称。
            text=label,
            # background 与录制页白色表单背景一致。
            background="#FFFFFF",
            # foreground 使用弱化文字色。
            foreground=TEXT,
            # font 指定录制页参数标题统一字体和字号。
            font=(FONT, 10),
        )

        # 标题与输入框之间保留 6 像素垂直间距。
        label_widget.pack(anchor="w", pady=(0, 6))

        # 圆角输入框横向填满当前列。
        entry = self._record_entry(box, var)
        entry.pack(fill="x")

    def record_button(
        self: GuiRecorderDesktopApp,
        parent: tk.Misc,
        text: str,
        command: Callable[[], Any],
        *,
        primary: bool,
    ) -> RoundedButton:
        # ------------------------------- 创建录制页命令按钮 -------------------------------

        # 页面命令统一创建 RoundedButton，键盘和鼠标行为由控件内部保证一致。
        return RoundedButton(parent, text, command, primary=primary)

    def _bind_mousewheel_tree(
        self: GuiRecorderDesktopApp,
        widget: tk.Misc,
        callback: Callable[[tk.Event], Any],
    ) -> None:
        # ------------------------------- 绑定当前控件滚轮 -------------------------------

        # Tk 的滚轮事件只发送给指针下控件；递归绑定整个容器树才能让表单任意位置都可滚动。
        try:
            # add="+" 保留控件已经存在的滚轮处理器。
            widget.bind("<MouseWheel>", callback, add="+")
        except Exception:
            # 已销毁或不支持 bind 的子控件不影响其它控件注册。
            return

        # ------------------------------- 递归绑定子控件 -------------------------------

        # 遍历当前控件已经创建的直接子控件。
        for child in widget.winfo_children():
            # 子树在页面构造完成后固定，此递归只执行一次。
            self._bind_mousewheel_tree(child, callback)

    def _icon_button(
        self: GuiRecorderDesktopApp,
        parent: tk.Misc,
        kind: str,
        command: Callable[[], Any],
    ) -> IconButtonCanvas:
        # ------------------------------- 创建固定尺寸图标按钮 -------------------------------

        # 播放器工具按钮使用图标 Canvas，稳定占用 38x32 像素且不随文本变化。
        canvas = IconButtonCanvas(
            # parent 是图标按钮所在的播放器工具栏。
            parent,
            # width 固定按钮横向占用，避免图标状态切换造成布局变化。
            width=38,
            # height 与其它录制器紧凑按钮保持一致。
            height=32,
            # background 与播放器白色工具栏背景一致。
            background="#FFFFFF",
            # 播放/快进图标是实际命令按钮，必须支持 Tab、回车和空格操作。
            takefocus=1,
            # highlightthickness 是键盘焦点框宽度。
            highlightthickness=2,
            # highlightbackground 是未聚焦时的焦点框颜色。
            highlightbackground="#FFFFFF",
            # highlightcolor 是键盘聚焦时的高对比边框色。
            highlightcolor="#0B5CAD",
            # bd=0 去掉 Canvas 自身系统边框。
            bd=0,
            # cursor 表明该图标可以点击执行命令。
            cursor="hand2",
        )

        # kind 决定绘制播放/暂停或快进图标。
        canvas._gui_icon_kind = kind

        # 构造时指针尚未进入按钮。
        canvas._gui_icon_hover = False

        # PhotoImage 在首次异步重绘时创建。
        canvas._gui_icon_photo = None

        # ------------------------------- 定义局部事件处理器 -------------------------------

        def redraw(_event: tk.Event | None = None) -> None:
            # Configure 只根据最终 Canvas 尺寸重新生成图标。
            self._draw_icon_button(canvas)

        def enter(_event: tk.Event | None = None) -> None:
            # 指针进入后显示轻量 hover 底色。
            canvas._gui_icon_hover = True

            # 立即重绘悬停状态。
            self._draw_icon_button(canvas)

        def leave(_event: tk.Event | None = None) -> None:
            # 指针离开恢复普通图标状态。
            canvas._gui_icon_hover = False

            # 立即重绘静止状态。
            self._draw_icon_button(canvas)

        def invoke(_event: tk.Event | None = None) -> str:
            # ------------------------------- 聚焦当前按钮 -------------------------------

            # 鼠标和键盘共用一个执行入口；点击后保留焦点，便于连续控制播放器。
            canvas.focus_set()

            # ------------------------------- 执行绑定命令 -------------------------------

            # 执行页面提供的播放控制命令。
            command()

            # ------------------------------- 截断当前事件 -------------------------------

            # 阻止触发事件继续传播。
            return "break"

        # ------------------------------- 绑定按钮事件 -------------------------------

        # 尺寸变化后重新生成匹配像素尺寸的抗锯齿位图。
        canvas.bind("<Configure>", redraw)

        # 指针进入和离开切换 hover 状态。
        canvas.bind("<Enter>", enter)
        canvas.bind("<Leave>", leave)

        # 鼠标、回车和空格共用 invoke。
        canvas.bind("<Button-1>", invoke)
        canvas.bind("<Return>", invoke)
        canvas.bind("<space>", invoke)

        # 页面布局完成后执行首次重绘，避免构造阶段读取到 1x1 临时尺寸。
        self.root.after(0, redraw)

        # 返回可直接 pack/grid 的图标 Canvas。
        return canvas

    def _draw_icon_button(
        self: GuiRecorderDesktopApp,
        canvas: IconButtonCanvas,
    ) -> None:
        # ------------------------------- 准备离屏高分辨率图标 -------------------------------

        # 删除上一次绘制的单个位图 item。
        canvas.delete("all")

        # drawable 尺寸已扣除焦点描边。
        drawable_width, drawable_height = canvas_drawable_size(canvas)

        # 控件尚未完成布局时仍按标准尺寸生成图标。
        width = max(38, drawable_width)
        height = max(32, drawable_height)

        # hover 是当前指针状态。
        hover = bool(canvas._gui_icon_hover)

        # kind 决定本轮绘制的图标类型。
        kind = str(canvas._gui_icon_kind)

        # 先按四倍尺寸绘制，再缩小获得稳定抗锯齿边缘。
        scale = 4

        # 离屏 RGBA 图片默认完全透明。
        image = Image.new("RGBA", (width * scale, height * scale), (255, 255, 255, 0))

        # ------------------------------- 绘制按钮背景与符号 -------------------------------

        try:
            # Pillow Draw 在离屏图像上绘制圆角背景和矢量符号。
            draw = ImageDraw.Draw(image)

            # active 只用于快进按钮；普通 hover 使用更弱的中性背景。
            active = kind == "fast_forward" and self.fast_forward_active

            # 悬停或快进激活时绘制轻量圆角底色。
            if hover or active:
                # 激活态使用浅蓝，普通悬停使用更中性的浅灰蓝。
                bg = "#EAF3FF" if active else "#F2F7FD"

                # 背景四周保留 2 像素视觉边距。
                draw.rounded_rectangle(
                    (2 * scale, 2 * scale, (width - 2) * scale, (height - 2) * scale),
                    radius=8 * scale,
                    fill=bg,
                )

            # ------------------------------- 绘制播放或快进符号 -------------------------------

            # 激活态图标使用品牌蓝，其余状态使用中性蓝灰。
            icon = "#2F80ED" if active else "#5B6B82"

            # cx/cy 是四倍离屏图像中的控件中心。
            cx = width * scale // 2
            cy = height * scale // 2

            # 正在播放时用两条竖条表示暂停。
            if kind == "play_pause" and self.playing:
                # bar_w/bar_h/gap/radius 定义暂停符号的稳定几何尺寸。
                bar_w = 4 * scale
                bar_h = 15 * scale
                gap = 4 * scale
                radius = 1 * scale

                # 绘制左侧暂停竖条。
                draw.rounded_rectangle(
                    (cx - gap - bar_w, cy - bar_h // 2, cx - gap, cy + bar_h // 2),
                    radius=radius,
                    fill=icon,
                )

                # 绘制右侧暂停竖条。
                draw.rounded_rectangle(
                    (cx + gap, cy - bar_h // 2, cx + gap + bar_w, cy + bar_h // 2),
                    radius=radius,
                    fill=icon,
                )

            # 暂停状态用向右三角形表示播放。
            elif kind == "play_pause":
                draw.polygon(
                    [
                        (cx - 5 * scale, cy - 9 * scale),
                        (cx - 5 * scale, cy + 9 * scale),
                        (cx + 10 * scale, cy),
                    ],
                    fill=icon,
                )

            # 快进按钮由两个相邻向右三角形组成。
            elif kind == "fast_forward":
                # 绘制左侧快进三角形。
                draw.polygon(
                    [
                        (cx - 12 * scale, cy - 8 * scale),
                        (cx - 12 * scale, cy + 8 * scale),
                        (cx - 1 * scale, cy),
                    ],
                    fill=icon,
                )

                # 绘制右侧快进三角形。
                draw.polygon(
                    [
                        (cx - 1 * scale, cy - 8 * scale),
                        (cx - 1 * scale, cy + 8 * scale),
                        (cx + 10 * scale, cy),
                    ],
                    fill=icon,
                )

            # ------------------------------- 缩放并创建 Tk 图片 -------------------------------

            # PhotoImage 会复制缩放后的像素；创建完成后 Pillow 两级位图都可以立即释放。
            resized_image = image.resize((width, height), Image.Resampling.LANCZOS)

            try:
                # PhotoImage 把 Pillow 像素转换为 Tk 可显示图片。
                photo = ImageTk.PhotoImage(resized_image)
            finally:
                # Tk 已复制像素，立即关闭中间缩放位图。
                resized_image.close()
        finally:
            # 无论绘制或转换是否成功都释放四倍离屏位图。
            image.close()

        # ------------------------------- 发布到 Canvas -------------------------------

        # Canvas 属性持有唯一 PhotoImage 强引用，下一次 redraw 会自然释放旧 Tk 图像。
        canvas._gui_icon_photo = photo

        # 单个位图 item 覆盖整个图标按钮内容区。
        canvas.create_image(0, 0, anchor="nw", image=photo)

    def _render_playback_controls(self: GuiRecorderDesktopApp) -> None:
        # ------------------------------- 重绘播放器图标 -------------------------------

        # 控件尚未构造时安全跳过；构造后只重绘两个固定图标。
        if hasattr(self, "play_pause_button"):
            self._draw_icon_button(self.play_pause_button)

        # 快进状态变化时同步刷新快进按钮。
        if hasattr(self, "fast_forward_button"):
            self._draw_icon_button(self.fast_forward_button)

    def _rounded_container(
        self: GuiRecorderDesktopApp,
        parent,
        *,
        width: int | None = None,
        height: int | None = None,
        fill: str = "#FFFFFF",
        bg: str = CANVAS,
        radius: int = 8,
        border: str = BORDER,
        pad: int = 8,
    ) -> tuple[tk.Canvas, tk.Frame]:
        # ------------------------------- 规范化容器视觉参数 -------------------------------

        elevated = bg == CANVAS and fill == SURFACE
        radius = 16 if elevated else max(1, min(int(radius), 12))

        # ------------------------------- 创建外层 Canvas 与内容 Frame -------------------------------

        # 外层 Canvas 绘制圆角背景并承担几何尺寸。
        canvas = tk.Canvas(
            # parent 是圆角容器所在的页面布局节点。
            parent,
            # width 使用显式宽度；未指定时先用 1 等待几何管理器扩展。
            width=width if width is not None else 1,
            # height 使用显式高度；未指定时先用 1 等待几何管理器扩展。
            height=height if height is not None else 1,
            # background 填充圆角内容之外的外部区域。
            background=bg,
            # highlightthickness=0 去掉 Canvas 焦点描边。
            highlightthickness=0,
            # bd=0 去掉 Canvas 自身系统边框。
            bd=0,
        )

        # inner 是调用方真正放置业务控件的普通 Frame。
        inner = tk.Frame(canvas, background=fill)

        # window 把 inner 嵌入 Canvas，并在四周保留统一 padding。
        window = canvas.create_window(pad, pad, anchor="nw", window=inner)

        # ------------------------------- 定义尺寸同步回调 -------------------------------

        def redraw(event: tk.Event) -> None:
            # ------------------------------- 重绘圆角背景 -------------------------------

            # 每次容器尺寸改变都重绘背景，并让内部 Frame 精确填满 padding 以内区域。
            canvas.delete("rounded_bg")

            if elevated:
                panel_edges(canvas, event.width, event.height, fill, bg, radius)
            else:
                self._draw_round_rect(canvas, 1, 1, max(2, event.width - 1), max(2, event.height - 1),
                                      radius, fill=fill, outline=border, tags="rounded_bg")

            # 背景必须位于内嵌 Frame 之下。
            canvas.tag_lower("rounded_bg")

            # ------------------------------- 同步内部窗口尺寸 -------------------------------

            # inner 的尺寸随外层 Canvas 变化，四周始终保留 pad。
            canvas.itemconfigure(
                window,
                width=max(1, event.width - pad * 2),
                height=max(1, event.height - pad * 2),
            )

        # ------------------------------- 绑定并返回容器 -------------------------------

        # Configure 是外层尺寸变化的唯一同步入口。
        canvas.bind("<Configure>", redraw)

        # 调用方分别布局 canvas，并把业务控件放入 inner。
        return canvas, inner

    def _draw_round_rect(
        self: GuiRecorderDesktopApp,
        canvas: tk.Canvas,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        radius: int,
        *,
        fill: str,
        outline: str,
        tags: str | tuple[str, ...],
    ) -> None:
        # ------------------------------- 委托统一圆角绘制 -------------------------------

        # 应用内所有圆角形状复用同一绘制实现，避免按钮、面板和画廊卡片边界算法分叉。
        draw_round_rect(
            # canvas 是接收圆角图元的目标绘图面。
            canvas,
            # x1 是圆角矩形左边缘。
            x1,
            # y1 是圆角矩形上边缘。
            y1,
            # x2 是圆角矩形右边缘。
            x2,
            # y2 是圆角矩形下边缘。
            y2,
            # radius 是圆角半径。
            radius,
            # fill 是主体填充色。
            fill=fill,
            # outline 是可为空的边框色。
            outline=outline,
            # tags 让调用方统一管理该圆角矩形的全部图元。
            tags=tags,
        )

    def _draw_progress_handle(
        self: GuiRecorderDesktopApp,
        canvas: tk.Canvas,
        x: int,
        y: int,
        attr_name: str,
    ) -> None:
        # ------------------------------- 绘制抗锯齿时间轴手柄 -------------------------------

        # size 是最终显示的固定像素边长。
        size = 17

        # attr_name 在应用实例上保存当前 Canvas 对应的 PhotoImage。
        photo = getattr(self, attr_name, None)

        # 手柄尺寸和颜色固定；每个 Canvas 只创建一次 Tk 图像，播放逐帧重绘直接复用。
        if photo is None:
            # 四倍离屏绘制用于获得平滑圆形边缘。
            scale = 4

            # 创建透明 RGBA 离屏图像。
            image = Image.new("RGBA", (size * scale, size * scale), (255, 255, 255, 0))

            try:
                # Pillow Draw 负责高分辨率圆形绘制。
                draw = ImageDraw.Draw(image)

                # 先按 4 倍尺寸绘制，再缩小获得比 Tk 原生椭圆更稳定的边缘。
                inset = 3 * scale

                # 白色填充与品牌蓝轮廓构成时间轴拖动手柄。
                draw.ellipse(
                    # 第一个参数是四倍离屏图中的圆形外接矩形。
                    (inset, inset, size * scale - inset - 1, size * scale - inset - 1),
                    # fill 是手柄内部颜色。
                    fill="#FFFFFF",
                    # outline 是手柄边缘的品牌蓝描边。
                    outline="#2F80ED",
                    # width 使用四倍线宽，缩小后得到约 2 像素描边。
                    width=2 * scale,
                )

                # 使用 Lanczos 缩小到最终显示尺寸。
                resized_image = image.resize((size, size), Image.Resampling.LANCZOS)

                try:
                    # 转换为 Tk 可显示图片。
                    photo = ImageTk.PhotoImage(resized_image)
                finally:
                    # Tk 已复制像素后释放中间缩放位图。
                    resized_image.close()
            finally:
                # 无论绘制是否成功都释放四倍离屏位图。
                image.close()

            # attr_name 保存该 Canvas 的稳定 Tk 图片引用，后续重绘不再分配 Pillow/Tcl 对象。
            setattr(self, attr_name, photo)

        # create_image 只创建轻量 Canvas item，photo 像素 storage 始终复用。
        canvas.create_image(x, y, image=photo)
