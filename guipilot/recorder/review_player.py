"""审核播放器、输入状态编辑和播放时序控制。"""

from __future__ import annotations

import copy
import math
import threading
import time
from bisect import bisect_left, bisect_right
import tkinter as tk
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageTk

from .aurora import silk
from .theme import SURFACE

if TYPE_CHECKING:
    from .desktop_controller import GuiRecorderDesktopApp

from .review_steps import (
    clear_image_reference_collections,
    patch_recording_steps,
    prepend_failed_step_replacements,
    recording_steps_file_version,
    target_input_state_for_step,
    target_step_index_for_step,
    review_frame_indices,
    review_adjacent_step,
    review_visual_state,
    review_step_is_read_only,
)


def _nav_size(canvas) -> int:
    return max(40, min(56, round(canvas.winfo_fpixels("1i") * 40 / 96)))


def _nav_art(size: int, direction: int, hover: bool = False) -> Image.Image:
    """Supersample the circular rim and rounded chevron together."""
    scale = 6
    pixels = size * scale
    unit = pixels / 40
    image = Image.new("RGBA", (pixels, pixels))
    draw = ImageDraw.Draw(image)
    draw.ellipse((unit, unit, pixels-unit-1, pixels-unit-1),
                 fill=(32, 95, 125, 246) if hover else (29, 49, 81, 234),
                 outline=(122, 233, 223, 240) if hover else (148, 186, 227, 163),
                 width=round(unit * 1.15))
    points = [(unit * (20 + x * direction), unit * y) for x, y in ((-2.5, 14), (3.5, 20), (-2.5, 26))]
    line = round(unit * 2.5)
    draw.line(points, fill="white", width=line, joint="curve")
    for x, y in points:
        draw.ellipse((x-line/2, y-line/2, x+line/2, y+line/2), fill="white")
    return image.resize((size, size), Image.Resampling.LANCZOS)


def _step_gallery(app, direction: int) -> bool:
    panel = getattr(app, "window_review", None)
    if not getattr(panel, "timeline", None):
        return False
    position = panel.card_position()
    if position is not None:
        if app.playing:
            app.pause_playback()
        panel.select_card(position + direction)
    return True


def _review_art(width: int, height: int) -> Image.Image:
    """Compose the preview artwork once per viewport size, never on real frames."""
    base = silk(width, height, "review").convert("RGB")
    art = ImageDraw.Draw(base, "RGBA")
    art.rounded_rectangle((0, 0, width-1, height-1), radius=11, fill=(5, 17, 39, 44))
    if min(width, height) >= 190:
        # A glass film frame over a separate sheet, with two coloured cut marks.
        scale = 4
        mark = Image.new("RGBA", (144 * scale, 108 * scale))
        ink = ImageDraw.Draw(mark)
        for rect, fill, line in (
            ((39, 12, 121, 68), (89, 222, 219, 52), (172, 255, 239, 140)),
            ((23, 29, 105, 85), (10, 44, 65, 228), (171, 254, 239, 238)),
        ):
            ink.rounded_rectangle(tuple(c * scale for c in rect), radius=10*scale,
                                  fill=fill, outline=line, width=scale*2)
        ink.rounded_rectangle((131, 149, 381, 306), radius=25, fill=(164, 230, 230, 38))
        ink.polygon([(236, 184), (236, 272), (303, 228)], fill=(170, 255, 235, 255))
        ink.ellipse((434, 30, 493, 89), fill=(255, 153, 128, 255))
        ink.line((435, 326, 490, 326), width=7, fill=(189, 255, 251, 185))
        ink.line((462, 299, 462, 353), width=7, fill=(189, 255, 251, 185))
        mark = mark.resize((144, 108), Image.Resampling.LANCZOS)
        base.paste(mark, (width//2 - 72, height//2 - 95), mark)
    # Mask outside the projector corners only, keeping the artwork opaque.
    mask = Image.new("L", (width, height))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, width-1, height-1), radius=10, fill=255)
    base.putalpha(mask)
    return base


class ReviewPlayerMixin:
    """渲染当前帧、编辑目标输入状态，并控制按录制时间戳回放。"""

    def render_selected_step(
        self: GuiRecorderDesktopApp, *, redraw_gallery: bool = True
    ) -> None:
        """刷新所有依赖当前 selected_step 的审核视图。"""

        # ------------------------------- 刷新核心帧视图 -------------------------------

        # 当前帧切换会同步刷新播放器、时间轴、检查器、任务字段和时间标签。
        panel = getattr(self, "window_review", None)
        if panel is not None:
            panel.sync()
        self.render_player()
        self.render_progress()
        self.render_inspector()

        # ------------------------------- 按需刷新虚拟化画廊 -------------------------------

        if redraw_gallery:
            self.render_gallery()

        # ------------------------------- 刷新文字状态 -------------------------------

        # 任务输入框显示当前帧所属任务。
        self.update_current_task_field()

        # 时间标签显示当前录制时间与总时长。
        self.update_time_label()
        refresh = getattr(self, "_refresh_review_edit_controls", None)
        if callable(refresh):
            refresh()

    def _schedule_player_resize_render(
        self: GuiRecorderDesktopApp,
        _event: tk.Event | None = None,
    ) -> None:
        """合并连续播放器尺寸变化，只按最终尺寸解码图片。"""

        # ------------------------------- 取消旧去抖回调 -------------------------------

        # 连续 resize 只保留最后一次 70ms 去抖回调，避免为中间尺寸创建无用 PhotoImage。
        if self.player_resize_after_id is not None:
            try:
                self.root.after_cancel(self.player_resize_after_id)
            except Exception:
                # 回调已触发或窗口已销毁时继续登记新回调。
                pass

        # ------------------------------- 登记最终重绘 -------------------------------

        self.player_resize_after_id = self.root.after(
            70,
            self._render_player_after_resize,
        )

    def _render_player_after_resize(self: GuiRecorderDesktopApp) -> None:
        # 当前 resize 回调已经触发，先清空 ID，再按最终稳定尺寸重绘。
        self.player_resize_after_id = None
        self.render_player()

    def render_player(self: GuiRecorderDesktopApp) -> None:
        """绘制当前录制帧、目标光标、速度提示和静态导航控件。"""

        # ------------------------------- 重置播放器画布 -------------------------------

        # player_canvas 是当前帧唯一绘制表面。
        canvas = self.player_canvas
        if getattr(getattr(self, "window_review", None), "_removing", False):
            return

        # 删除上一帧图片、光标和导航图元。
        canvas.delete("all")

        # 图片边界会在新 PhotoImage 居中后重新计算。
        self.player_image_bounds = None

        # 光标命中圆会在新目标状态绘制后重新发布。
        self.player_cursor_marker = None

        # 使用控件当前真实尺寸。
        width = canvas.winfo_width()
        height = canvas.winfo_height()

        # ------------------------------- 处理空审核状态 -------------------------------

        if self.review_state is None or not self.review_state.steps:
            if getattr(self, "review_load_pending_dir", None):
                return  # The load indicator owns the empty viewer during a read.
            if width < 2 or height < 2:
                return
            if getattr(self, "_empty_player_size", None) != (width, height):
                self._empty_player_art = ImageTk.PhotoImage(_review_art(width, height), master=canvas)
                self._empty_player_size = width, height
            canvas.create_image(0, 0, image=self._empty_player_art, anchor="nw", tags="player_bg")
            cx, cy = width // 2, height // 2
            with_mark = min(width, height) >= 190
            canvas.create_text(cx, cy + 20 if with_mark else cy-12,
                               text="等待载入录制", fill=SURFACE, font=("Microsoft YaHei UI", 14, "bold"))
            if height >= 84:
                canvas.create_text(cx, cy + 52 if with_mark else cy+18,
                                   text="从左侧选择录制目录，点击「载入」",
                                   fill="#CDF8F5", width=max(1, width-32), justify="center",
                                   font=("Microsoft YaHei UI", 10))
            return

        self._empty_player_art = self._empty_player_size = None
        self._draw_player_background(canvas, width, height)

        # ------------------------------- 取得当前帧 PhotoImage -------------------------------

        # 图片区域四周保留 15px 内边距，并设置异常窄窗口的最低解码上限。
        max_w = max(100, width - 30)
        max_h = max(100, height - 30)

        panel = getattr(self, "window_review", None)
        model_image = panel.training_image if panel is not None else None
        try:
            if model_image:
                root = self.review_state.session_dir.resolve()
                path = (root / model_image).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("训练图路径超出会话目录")
                photo, image_size = self._player_photo_for_path(path, max_w, max_h)
            else:
                photo, image_size = self._player_photo_for_step(self.selected_step, max_w=max_w, max_h=max_h)
        except MemoryError:
            # 清理播放器和画廊的 Tcl/Pillow 图像引用，避免 MemoryError 逃出 Tk 回调后继续预载图片。
            self.handle_image_memory_pressure(source="播放器")

            # 清除可能已部分绘制的对象。
            canvas.delete("all")

            # 重新绘制背景后展示错误文本。
            self._draw_player_background(canvas, width, height)
            canvas.create_text(
                # x 位于播放器水平中心。
                width // 2,
                # y 位于播放器垂直中心。
                height // 2,
                # text 说明内存不足以及用户可执行的恢复动作。
                text="可用内存不足，已释放图片缓存\n请关闭其它占用内存的程序后重试",
                # fill 使用错误状态文字色。
                fill="#B42318",
                # justify="center" 让两行提示内部居中。
                justify="center",
                # width 限制文本排版宽度并保留播放器左右边距。
                width=max(120, width - 80),
                # font 指定提示文字字体和字号。
                font=("Microsoft YaHei UI", 10),
            )
            return
        except Exception as exc:
            # 单帧文件损坏时保留审核页和导航能力，用户仍可跳到其它帧或修复源文件。
            canvas.create_text(
                # x 位于播放器水平中心。
                width // 2,
                # y 位于播放器垂直中心。
                height // 2,
                # text 同时展示读取失败摘要和底层异常。
                text=f"当前帧无法读取\n{exc}",
                # fill 使用错误状态文字色。
                fill="#B42318",
                # justify="center" 让多行错误内部居中。
                justify="center",
                # width 限制文本排版宽度并保留播放器左右边距。
                width=max(120, width - 80),
                # font 指定错误文字字体和字号。
                font=("Microsoft YaHei UI", 10),
            )

            # 状态栏保留损坏 Step 下标，便于定位源帧。
            self.status.set("当前关键画面无法读取")
            return

        # ------------------------------- 绘制帧并发布图片边界 -------------------------------

        # 保存强引用，防止 Tk 在 Canvas 使用期间回收图片。
        self.player_photo = photo

        # render_size 用于判断邻帧预载缓存是否仍匹配当前窗口。
        self.player_render_size = (max_w, max_h)

        # 图片中心与 Canvas 中心重合。
        cx = width // 2
        cy = height // 2

        # 创建当前帧图片对象。
        canvas.create_image(cx, cy, image=self.player_photo)

        # image_size 是缩放后真实像素尺寸。
        image_w, image_h = image_size

        # image_bounds 用于把 Canvas 光标坐标映射回录制参考坐标。
        image_bounds = (
            cx - image_w // 2,
            cy - image_h // 2,
            cx - image_w // 2 + image_w,
            cy - image_h // 2 + image_h,
        )

        # 发布当前图片边界供拖拽命中路径读取。
        self.player_image_bounds = image_bounds

        # ------------------------------- 绘制目标输入状态 -------------------------------

        # marker_state 是当前 observation 对应的后继目标输入状态。
        marker_state = review_visual_state(self.review_state, self.selected_step)

        # 绘制目标光标并保存中心、半径供拖动命中。
        if model_image:
            panel.paint_cursor()
        else:
            self.player_cursor_marker = self._draw_player_cursor_marker(canvas, marker_state, image_bounds)

        # 临时倍率提示绘制在画面中央。
        self._draw_speed_overlay(canvas, cx, cy)

        # 暂停时只显示一对翻图按钮。
        if not self.playing:
            self._draw_player_nav_controls(canvas, width, cy)

        # ------------------------------- 预载相邻帧 -------------------------------

        # 当前帧完成后延迟预载邻帧，避免阻塞本轮可见绘制。
        self._schedule_player_preload()

    def _player_photo_for_step(
        self: GuiRecorderDesktopApp,
        step_index: int,
        *,
        max_w: int,
        max_h: int,
    ) -> tuple[ImageTk.PhotoImage, tuple[int, int]]:
        """读取或复用指定 step 和渲染尺寸对应的播放器图片。"""

        # ------------------------------- 解析规范帧路径 -------------------------------

        # 播放器图片只允许从当前已载入 session 的规范帧路径读取。
        if self.review_state is None or not self.review_state.steps:
            raise ValueError("recording session is not loaded")

        # step_index 裁剪到时间轴，预载候选不会越界。
        bounded_index = max(0, min(int(step_index), len(self.review_state.steps) - 1))

        # step 保存源帧相对路径。
        step = self.review_state.steps[bounded_index]

        # path 绑定当前会话根目录。
        path = self.review_state.session_dir / step["frame"]["path"]
        return self._player_photo_for_path(path, max_w, max_h)

    def _player_photo_for_path(self, path, max_w, max_h):

        # ------------------------------- 查询 PhotoImage LRU -------------------------------

        # key 同时绑定源路径和目标框尺寸，窗口缩放后不会复用旧尺寸图片。
        key = (str(path), int(max_w), int(max_h))

        # cached 包含 Tk PhotoImage 与实际显示尺寸。
        cached = self.player_photo_cache.get(key)

        if cached is not None:
            # 命中项移动到 LRU 尾部。
            self.player_photo_cache.move_to_end(key)
            return cached

        # ------------------------------- 解码并缩放源帧 -------------------------------

        # 源 PNG 和 convert 后 RGB 对象都显式关闭；PhotoImage 已复制显示所需像素。
        with Image.open(path) as source_image:
            # 转为 RGB，消除源图模式差异。
            image = source_image.convert("RGB")

        try:
            # thumbnail 保持宽高比并限制在播放器可见区域内。
            image.thumbnail((max_w, max_h), Image.Resampling.BILINEAR)

            # PhotoImage 必须由 Tk 主线程创建。
            photo = ImageTk.PhotoImage(image)

            # 实际尺寸用于居中和光标坐标映射。
            cached = (photo, tuple(image.size))
        finally:
            # Tk 已复制像素后立即释放 Pillow 图像内存。
            image.close()

        # ------------------------------- 发布有界 LRU -------------------------------

        # player cache 使用 LRU，连续回放不会无限保留 Tk PhotoImage。
        self.player_photo_cache[key] = cached

        # 新建项作为最近使用项。
        self.player_photo_cache.move_to_end(key)

        # 超过上限时释放最久未使用 PhotoImage 的 Python 强引用。
        while len(self.player_photo_cache) > self.player_photo_cache_limit:
            self.player_photo_cache.popitem(last=False)

        # 返回可直接用于 Canvas 的图片和显示尺寸。
        return cached

    def _schedule_player_preload(self: GuiRecorderDesktopApp) -> None:
        """围绕当前帧建立一条分散到 idle 周期执行的邻帧预载队列。"""

        # ------------------------------- 取消旧预载回调 -------------------------------

        # 连续选帧时先取消上一轮 idle 预载，队列始终围绕最新 selected_step。
        if self.player_preload_after_id is not None:
            try:
                self.root.after_cancel(self.player_preload_after_id)
            except Exception:
                # 回调已执行时继续覆盖队列即可。
                pass

        # ------------------------------- 校验预载条件 -------------------------------

        # 只登记当前选中帧附近且仍在范围内的索引。
        if self.review_state is None or not self.review_state.steps:
            self.player_preload_queue = []
            self.player_preload_after_id = None
            return

        # ------------------------------- 构造邻帧优先级 -------------------------------

        # step_count 是候选下标边界。
        visible = review_frame_indices(self.review_state)
        position = bisect_left(visible, self.selected_step)
        self.player_preload_queue = [visible[position + offset] for offset in (1, -1, 2, -2)
            if 0 <= position + offset < len(visible)]

        # ------------------------------- 登记首个 Idle 任务 -------------------------------

        self.player_preload_after_id = self.root.after_idle(
            self._preload_neighbor_player_frames
        )

    def _preload_neighbor_player_frames(self: GuiRecorderDesktopApp) -> None:
        """每个 Tk idle 周期最多解码一张相邻帧。"""

        # ------------------------------- 消费当前 Idle 回调 -------------------------------

        # 当前 idle 回调已经触发，先清空 ID；剩余队列会在末尾重新登记。
        self.player_preload_after_id = None

        # ------------------------------- 校验预载状态 -------------------------------

        if (
            self.review_state is None
            or not self.review_state.steps
            or self.player_render_size is None
            or not self.player_preload_queue
        ):
            return

        # ------------------------------- 解码一个候选帧 -------------------------------

        # 每个 idle 周期最多解码一帧，避免一次连续解码四张 PNG 阻塞交互。
        max_w, max_h = self.player_render_size

        # 队首是当前优先级最高的邻帧。
        index = self.player_preload_queue.pop(0)

        try:
            self._player_photo_for_step(index, max_w=max_w, max_h=max_h)
        except MemoryError:
            # 邻帧预载属于可选优化；内存不足时释放全部显示缓存并终止本轮预载队列。
            self.handle_image_memory_pressure(source="邻帧预载")
            return
        except Exception:
            # 单个邻帧损坏不影响当前帧审核，继续预载队列中的其它候选帧。
            pass

        # ------------------------------- 安排剩余预载 -------------------------------

        # 剩余邻帧继续分散到后续 idle 周期。
        if self.player_preload_queue and not self._closing:
            self.player_preload_after_id = self.root.after_idle(
                self._preload_neighbor_player_frames
            )

    def handle_image_memory_pressure(
        self: GuiRecorderDesktopApp, *, source: str
    ) -> None:
        # ------------------------------- 停止后续图片分配 -------------------------------
        # 已登记的 idle 预载必须取消，否则当前回调返回后仍会继续创建高分辨率 PhotoImage。
        if self.player_preload_after_id is not None:
            try:
                self.root.after_cancel(self.player_preload_after_id)
            except Exception:
                # Tk 窗口关闭期间 after id 可能已经失效；缓存释放仍需继续完成。
                pass
            self.player_preload_after_id = None

        # ------------------------------- 释放 Tcl 图片强引用 -------------------------------
        # 集中清空预载队列、当前画廊引用和两组 LRU，避免各异常分支遗漏其中一类对象。
        clear_image_reference_collections(
            # player_preload_queue 保存尚未显示的播放器预载 PhotoImage。
            player_preload_queue=self.player_preload_queue,
            # player_photo_cache 是播放器当前会话的 PhotoImage LRU。
            player_photo_cache=self.player_photo_cache,
            # gallery_photos 保存当前 Canvas 可见卡片的强引用。
            gallery_photos=self.gallery_photos,
            # gallery_photo_cache 是画廊滚动复用的 PhotoImage LRU。
            gallery_photo_cache=self.gallery_photo_cache,
        )

        # player_photo 是当前画布图片的独立 Python 强引用，不包含在播放器 LRU 容器内。
        self.player_photo = None

        # 状态栏明确说明已执行降载；用户可在释放系统内存后重新选择帧触发解码。
        self.status.set(f"{source}可用内存不足，已释放图片缓存")

    def _draw_player_cursor_marker(
        self: GuiRecorderDesktopApp,
        canvas: tk.Canvas,
        state: Mapping[str, Any],
        image_bounds: tuple[int, int, int, int],
    ) -> tuple[float, float, int] | None:
        """把录制参考坐标系中的光标投影到播放器图片。"""

        # ------------------------------- 解析录制光标状态 -------------------------------

        # cursor 使用录制参考坐标系；非法或窗口外坐标由检查器警告，不在图片上绘制错误标记。
        cursor = state.get("cursor", {})

        try:
            # x/y 是录制区域参考坐标。
            cursor_x = float(cursor.get("x", 0))
            cursor_y = float(cursor.get("y", 0))

            # reference_width/reference_height 是录制目标坐标系尺寸。
            reference_width = float(cursor.get("reference_width", 1500))
            reference_height = float(cursor.get("reference_height", 1500))
        except (TypeError, ValueError):
            return None

        # 非正参考尺寸无法完成比例映射。
        if reference_width <= 0 or reference_height <= 0:
            return None

        # 录制区域外 signed 坐标由检查器显示，不把标记夹到图片边缘造成误导。
        if (
            cursor_x < 0
            or cursor_y < 0
            or cursor_x > reference_width
            or cursor_y > reference_height
        ):
            return None

        # ------------------------------- 映射到播放器图片 -------------------------------

        # image_bounds 是实际等比缩放图片在 Canvas 中的边界。
        left, top, right, bottom = image_bounds

        # marker_x/marker_y 是图片内的线性比例坐标。
        marker_x = left + (right - left) * cursor_x / reference_width
        marker_y = top + (bottom - top) * cursor_y / reference_height

        # 半径随图片短边轻微缩放，但保持 7 到 14 像素的可操作范围。
        radius = max(7, min(14, int(min(right - left, bottom - top) * 0.018)))

        # Top-left tip is the exact hit point. A contrasting rim keeps the
        # arrow visible on light UI surfaces as well as dark game scenes.
        factor = radius / 10
        arrow = [(0, 0), (1, 22), (6, 17), (11, 27), (16, 24), (11, 15), (19, 14)]
        points = [z for x, y in arrow for z in (marker_x+x*factor, marker_y+y*factor)]
        canvas.create_polygon(*points, fill="#5CE3CC" if state.get("mouse_buttons_down") else "#FFFFFF",
                              outline="#101A35", width=2, joinstyle="round", tags="cursor_marker")

        # 返回几何供鼠标按下命中和拖动编辑使用。
        return marker_x, marker_y, radius

    def _draw_player_background(
        self: GuiRecorderDesktopApp, canvas, width: int, height: int
    ) -> None:
        # ------------------------------- 绘制轻量 Canvas 背景 -------------------------------
        width = max(2, int(width))
        height = max(2, int(height))

        # 直接使用现有圆角 Canvas primitive，避免每次 resize 创建 4x RGBA 大图和 PhotoImage 缓存。
        self._draw_round_rect(
            # canvas 是播放器主绘图面。
            canvas,
            # x1=1 为左侧轮廓保留一个像素。
            1,
            # y1=1 为顶部轮廓保留一个像素。
            1,
            # x2=width-1 为右侧轮廓保留一个像素。
            width - 1,
            # y2=height-1 为底部轮廓保留一个像素。
            height - 1,
            # radius=8 是播放器背景圆角。
            8,
            # fill 是播放器深色背景。
            fill="#0F1C34",
            # outline 与背景一致，不额外突出边缘。
            outline="#0F1C34",
            # tags 允许背景在每帧重绘时单独管理。
            tags="player_bg",
        )

    def _draw_speed_overlay(
        self: GuiRecorderDesktopApp,
        canvas: tk.Canvas,
        cx: int,
        cy: int,
    ) -> None:
        """在有效显示期限内绘制当前合成播放倍率。"""

        # ------------------------------- 校验 Overlay 生命周期 -------------------------------

        # overlay 为空或显示期限已过时不创建新的 Canvas 文本项。
        if not self.speed_overlay_text:
            return

        if time.perf_counter() > self.speed_overlay_until:
            # 过期时同步清空文本，后续重绘直接跳过。
            self.speed_overlay_text = ""
            return

        # ------------------------------- 绘制倍率文本 -------------------------------

        canvas.create_text(
            # x=cx 是播放器水平中心。
            cx,
            # y=cy 是播放器垂直中心。
            cy,
            # text 是当前合成播放倍率。
            text=self.speed_overlay_text,
            # fill 使用不抢占画面内容的弱化色。
            fill="#94A3B8",
            # font 使用较大粗体保证短暂提示可见。
            font=("Microsoft YaHei UI", 20, "bold"),
        )

    def _show_speed_overlay(self: GuiRecorderDesktopApp) -> None:
        """显示 750ms 的当前合成播放倍率提示。"""

        # ------------------------------- 发布最新提示状态 -------------------------------

        # 当前合成倍率短暂显示在播放器中央，重复切换只保留最新计时器。
        self.speed_overlay_text = self._format_speed_label(self._speed_factor())

        # perf_counter 提供不受系统时钟调整影响的单调截止时间。
        self.speed_overlay_until = time.perf_counter() + 0.75

        # 立即重绘让用户看到倍率变化。
        self.render_player()

        # ------------------------------- 取消旧结束回调 -------------------------------

        # 重复切换速度时取消旧 overlay 回调，避免多次无意义重绘。
        if self.speed_overlay_after_id is not None:
            try:
                self.root.after_cancel(self.speed_overlay_after_id)
            except Exception:
                # 旧回调已执行时可以直接登记新回调。
                pass

        # ------------------------------- 登记结束回调 -------------------------------

        self.speed_overlay_after_id = self.root.after(760, self._finish_speed_overlay)

    def _finish_speed_overlay(self: GuiRecorderDesktopApp) -> None:
        # overlay 定时结束后清空 ID 并按当前播放状态重绘。
        self.speed_overlay_after_id = None
        self.render_player()

    def _draw_player_nav_controls(self, canvas, width: int, cy: int) -> None:
        """One antialiased control per side; image objects are kept per Tk interpreter."""
        if width < 120 or cy < 24:
            return
        size = _nav_size(canvas)
        if getattr(self, "_nav_photo_size", None) != size:
            self._nav_photos = {
                (direction, hover): ImageTk.PhotoImage(_nav_art(size, direction, hover), master=canvas)
                for direction in (-1, 1) for hover in (False, True)
            }
            self._nav_photo_size = size
        margin = size // 2 + 14
        for x, direction, tag in ((margin, -1, "prev_frame"), (width-margin, 1, "next_frame")):
            canvas.create_image(x, cy, image=self._nav_photos[direction, False],
                                activeimage=self._nav_photos[direction, True], tags=(tag, "frame_nav"))

    def on_player_mouse_down(
        self: GuiRecorderDesktopApp,
        event: tk.Event,
    ) -> None:
        """启动光标目标拖动，或执行播放器左右导航。"""

        # ------------------------------- 重置旧拖动状态 -------------------------------

        # 每次按下先重置旧拖拽状态，再判断 cursor marker 或左右导航命中。
        self.cursor_dragging = False
        self.cursor_drag_moved = False
        self.cursor_drag_target_index = None

        # ------------------------------- 命中光标标记 -------------------------------

        if self._handle_player_nav_click(event.x, event.y):
            return
        if self._event_hits_cursor_marker(event):
            self.status.set("键鼠回放只读 · 可在左栏编辑任务和监督时间范围")

    def on_player_mouse_drag(self: GuiRecorderDesktopApp, event) -> None:
        # 只有从有效 cursor marker 开始的拖拽才更新内存预览。
        if self.review_state is not None and (self.review_state.decision_projection is not None
                or review_step_is_read_only(self.review_state, self.selected_step)):
            self.cursor_dragging = self.cursor_drag_moved = False
            self.cursor_drag_target_index = None
            return
        if not self.cursor_dragging:
            return
        self.cursor_drag_moved = True
        self._update_cursor_drag_preview(event.x, event.y)

    def on_player_mouse_up(
        self: GuiRecorderDesktopApp,
        event: tk.Event,
    ) -> None:
        """结束光标拖动，并在真实移动后单次持久化目标坐标。"""

        # ------------------------------- 校验拖动状态 -------------------------------

        # 未进入拖拽时释放事件不做任何持久化。
        if not self.cursor_dragging:
            return

        # ------------------------------- 提交最终拖动坐标 -------------------------------

        # 只有收到真实 B1-Motion 后才提交最终坐标，普通单击保持录制数据不变。
        if self.cursor_drag_moved:
            # 使用释放点作为最终预览坐标。
            self._update_cursor_drag_preview(event.x, event.y)

            # 后台流式 patch 只写一个 target step。
            self._persist_cursor_drag()

        # ------------------------------- 清理拖动状态 -------------------------------

        self.cursor_dragging = False
        self.cursor_drag_moved = False
        self.cursor_drag_target_index = None

    def _handle_player_nav_click(self, x: int, y: int) -> bool:
        """Do not turn empty margins or the entire height of the image into buttons."""
        canvas = self.player_canvas
        for tag, action in (("prev_frame", self.previous_frame), ("next_frame", self.next_frame)):
            bounds = canvas.bbox(tag)
            if bounds is None:
                continue
            x0, y0, x1, y1 = bounds
            if (x - (x0+x1)/2)**2 + (y - (y0+y1)/2)**2 <= ((x1-x0)/2)**2:
                action()
                return True
        return False

    def _event_hits_cursor_marker(
        self: GuiRecorderDesktopApp,
        event: tk.Event,
    ) -> bool:
        """判断鼠标事件是否落在当前光标标记的扩展命中圆内。"""

        # ------------------------------- 校验标记状态 -------------------------------

        # marker 未绘制或没有有效时间轴时不能启动目标坐标拖拽。
        if (
            self.review_state is None
            or not self.review_state.steps
            or self.player_cursor_marker is None
        ):
            return False

        # ------------------------------- 计算圆形命中 -------------------------------

        # player_cursor_marker 保存中心坐标和可见半径。
        marker_x, marker_y, radius = self.player_cursor_marker

        # 命中半径比可见圆更大，确保小标记也易于拖动。
        hit_radius = max(radius + 10, 18)

        # 使用平方距离避免每次点击计算平方根。
        return (float(event.x) - marker_x) ** 2 + (
            float(event.y) - marker_y
        ) ** 2 <= hit_radius**2

    def _cursor_drag_target_index(self: GuiRecorderDesktopApp) -> int | None:
        # 当前 observation 的可编辑动作目标位于下一 step；最后一帧没有后继目标。
        if self.review_state is None or not self.review_state.steps:
            return None
        if self.review_state.decision_projection is not None:
            return None  # A merged trajectory is not one editable raw successor.
        if self.selected_step + 1 >= len(self.review_state.steps):
            return None
        return target_step_index_for_step(self.review_state.steps, self.selected_step)

    def _cursor_from_player_canvas_point(
        self: GuiRecorderDesktopApp,
        x: int,
        y: int,
    ) -> tuple[int, int] | None:
        """把播放器 Canvas 坐标映射到录制参考坐标系。"""

        # ------------------------------- 校验图片与时间轴 -------------------------------

        # Canvas 点按实际图片边界映射回目标 input_state 的参考坐标系。
        if (
            self.review_state is None
            or not self.review_state.steps
            or self.player_image_bounds is None
        ):
            return None

        # ------------------------------- 读取目标参考坐标系 -------------------------------

        # target_state 是 selected_step 所描述动作对应的后继输入状态。
        target_state = target_input_state_for_step(
            self.review_state.steps,
            self.selected_step,
        )

        # cursor 中的 reference 尺寸决定训练目标坐标范围。
        cursor = target_state.get("cursor", {})

        try:
            reference_width = max(1, int(cursor.get("reference_width", 1500)))
            reference_height = max(1, int(cursor.get("reference_height", 1500)))
        except (TypeError, ValueError):
            # 损坏旧值回退录制器历史默认参考尺寸。
            reference_width = 1500
            reference_height = 1500

        # ------------------------------- 映射图片局部坐标 -------------------------------

        # player_image_bounds 是当前等比缩放图片在 Canvas 中的实际边界。
        left, top, right, bottom = self.player_image_bounds

        # 图片尺寸至少为 1，避免异常布局导致除零。
        image_width = max(1, right - left)
        image_height = max(1, bottom - top)

        # normalized_x/y 按图片内比例恢复到录制参考坐标。
        normalized_x = (float(x) - left) * reference_width / image_width
        normalized_y = (float(y) - top) * reference_height / image_height

        # 审核拖动只生成录制区域内坐标，最终值夹到闭区间。
        cursor_x = max(0, min(int(round(normalized_x)), reference_width))
        cursor_y = max(0, min(int(round(normalized_y)), reference_height))

        # ------------------------------- 返回目标坐标 -------------------------------

        return cursor_x, cursor_y

    def _update_cursor_drag_preview(
        self: GuiRecorderDesktopApp,
        x: int,
        y: int,
    ) -> None:
        if self.review_state is not None:
            self.status.set("合并操作只读显示；可以审核任务与意图")

    def _persist_cursor_drag(self: GuiRecorderDesktopApp) -> None:
        """把拖动结束后的单个目标 step 排入异步 JSONL patch。"""

        # ------------------------------- 校验持久化目标 -------------------------------

        # 鼠标释放后只提交一个被修改的 target step，后台线程流式 patch 长 JSONL。
        if self.review_state is None or not self.review_state.steps:
            return
        if self.review_state.decision_projection is not None or review_step_is_read_only(self.review_state, self.selected_step):
            return

        # target_index 在拖动开始时确定，并在内存更新时再次校准。
        target_index = self.cursor_drag_target_index

        if target_index is None:
            # 最后一帧没有后继 input_state，不能生成可持久化的鼠标目标。
            return

        # ------------------------------- 排入异步写事务 -------------------------------

        self._write_recording_steps_async(
            changed_step_indices=(target_index,),
            status_message=f"鼠标目标已保存：帧 {self.selected_step} → 输入状态 {target_index}",
        )

    def toggle_target_key_down(self: GuiRecorderDesktopApp, key: str) -> str:
        # 键帽点击切换下一状态中的规范键名，并阻止事件继续传播。
        self._toggle_target_input_down(field="keys_down", value=key, label=key)
        return "break"

    def toggle_target_mouse_button_down(
        self: GuiRecorderDesktopApp, button: str
    ) -> str:
        """切换当前 Target Step 中指定鼠标键的保持状态。"""

        # ------------------------------- 更新鼠标保持态 -------------------------------

        # 鼠标示意图与键盘共用同一目标保持态更新入口。
        self._toggle_target_input_down(
            field="mouse_buttons_down",
            value=button,
            label=button,
        )

        # ------------------------------- 截断画布事件 -------------------------------

        # 阻止点击继续传播到播放器的 Step 导航处理器。
        return "break"

    def _toggle_target_input_down(
        self: GuiRecorderDesktopApp, *, field: str, value: str, label: str
    ) -> None:
        if self.review_state is not None:
            self.status.set("合并操作只读显示；可以审核任务与意图")

    def _write_recording_steps_async(
        self: GuiRecorderDesktopApp,
        *,
        changed_step_indices: Sequence[int],
        status_message: str,
    ) -> None:
        """快照少量内存修改，并排入唯一后台 JSONL patch Worker。"""

        # ------------------------------- 校验审核状态 -------------------------------

        # 没有审核状态时不存在可绑定的 session 目录和版本基线。
        if self.review_state is None:
            return
        if (self.review_state.decision_projection is not None
                or review_step_is_read_only(self.review_state, self.selected_step)):
            self.status.set("当前为只读决策视图，不改写键鼠轨迹")
            return

        # ------------------------------- 快照修改行 -------------------------------

        # 在 Tk 主线程立即复制少量修改行，后台线程绝不读取仍在变化的 review_state。
        replacements = {
            # key 使用真实 Step 下标。
            int(step_index): copy.deepcopy(self.review_state.steps[int(step_index)])
            # 仅复制调用方声明的修改行。
            for step_index in changed_step_indices
        }

        # 空修改请求只更新状态栏。
        if not replacements:
            self.status.set(status_message)
            return

        # session_dir 是本批 replacement 的持久化目标。
        session_dir = self.review_state.session_dir

        # ------------------------------- 合并待写事务 -------------------------------

        with self.steps_write_lock:
            # 同一 session 的重复编辑按 step_index 覆盖，worker 下一轮一次性流式提交。
            pending_for_session = self.pending_step_replacements.setdefault(
                session_dir, {}
            )

            # 后来的同 Step 快照覆盖较早快照。
            pending_for_session.update(replacements)

            # 状态文案同样保留该 session 最近一次编辑说明。
            self.pending_step_status[session_dir] = status_message

            # 第一批编辑固定载入时版本；写线程运行期间到达的新编辑暂时继承它，前一批成功后会推进到新版本。
            self.pending_step_expected_versions.setdefault(
                session_dir,
                self.review_steps_file_versions.get(
                    session_dir, self.review_state.steps_file_version
                ),
            )

            # 已有唯一 worker 时只合并数据，不再启动第二个写线程。
            if self.steps_write_running:
                self.status.set(f"{status_message}（正在保存）")
                return

            # 在释放锁前占用唯一 worker 标记。
            self.steps_write_running = True

        # ------------------------------- 启动唯一写线程 -------------------------------

        # 状态栏先显示保存中，线程完成后再发布最终消息。
        self.status.set(f"{status_message}（正在保存）")

        # daemon 避免文件系统永久阻塞阻止应用进程退出；关闭流程仍会主动等待和保存恢复 sidecar。
        self.steps_write_thread = threading.Thread(
            # 唯一 worker 持续消费所有 session 的待写队列。
            target=self._recording_steps_write_worker,
            # 固定名称便于识别 JSONL 写盘线程。
            name="recording-steps-writer",
            # 关闭流程会保存 sidecar；daemon 只防止异常文件系统阻塞解释器。
            daemon=True,
        )

        try:
            # 只有线程成功启动后，steps_write_running=True 才对应真实消费者。
            self.steps_write_thread.start()
        except Exception as exc:
            # pending replacement 已经留在队列中；清除运行标记后，下一次编辑或关闭流程可以重试。
            with self.steps_write_lock:
                self.steps_write_running = False

            # 清除未启动线程对象引用。
            self.steps_write_thread = None

            # 状态栏保留启动错误，修改数据仍在 pending 队列。
            self.status.set(f"录制标注写线程启动失败：{exc}")

    def _recording_steps_write_worker(self: GuiRecorderDesktopApp) -> None:
        """串行流式提交待写 Step，并用文件版本阻止旧窗口覆盖新时间轴。"""

        # ------------------------------- 串行提交少量 step replacement -------------------------------

        # 一个 worker 持续处理队列，直到没有任何 session 待写。
        while True:
            # ------------------------------- 取得下一批不可变写任务 -------------------------------

            with self.steps_write_lock:
                if not self.pending_step_replacements:
                    # 所有 session 的待写修改都已提交，释放单 worker 标记。
                    self.steps_write_running = False
                    return

                # OrderedDict 保持用户编辑发生顺序；弹出后新编辑会进入下一轮，不与当前快照竞态。
                session_dir, replacements = self.pending_step_replacements.popitem(
                    last=False
                )

                # 同时取出该批最终状态文案。
                status_message = self.pending_step_status.pop(
                    session_dir, "录制标注已保存"
                )

                # 正常路径从 pending 表取得版本；两个后备来源只在旧状态恢复或防御性缺失时按需查询。
                expected_file_version = self.pending_step_expected_versions.pop(
                    session_dir, None
                )
                if expected_file_version is None:
                    # 优先使用当前应用内已成功提交的版本。
                    expected_file_version = self.review_steps_file_versions.get(
                        session_dir
                    )

                if expected_file_version is None:
                    # 恢复旧状态时最后回退实时查询磁盘版本。
                    expected_file_version = recording_steps_file_version(session_dir)

            # ------------------------------- 流式提交 JSONL Patch -------------------------------

            try:
                # patch_recording_steps 流式复制原 JSONL，只重新编码 replacements 指定的少量行。
                committed_file_version = patch_recording_steps(
                    # 目标 session。
                    session_dir,
                    # 本批少量 Step 快照。
                    replacements,
                    # 乐观并发基线。
                    expected_file_version=expected_file_version,
                )

                # 成功提交必须返回新文件版本。
                if committed_file_version is None:
                    raise RuntimeError("录制标注写入没有返回提交后的文件版本")
            except Exception as exc:
                # 默认参数固定异常文本，避免 except 结束后 exc 被 Python 清除。
                def fail(message=str(exc)) -> None:
                    # 写盘错误由主线程显示；replacement 已重新放回待写队列，不会静默丢失。
                    self.status.set(f"保存录制标注失败：{message}")

                # Tk 状态更新经主线程队列执行。
                self._post_ui_callback(fail)

                # 失败后把当前 replacement 放回队首并停止，避免静默丢失但也不无限自动重试刷盘。
                with self.steps_write_lock:
                    # 写盘期间到达的同 session 修改必须逐帧合并；较新修改覆盖同一 step 的旧快照。
                    self.pending_step_replacements = prepend_failed_step_replacements(
                        self.pending_step_replacements,
                        session_dir,
                        replacements,
                    )

                    # 如果期间已有新状态文案则保留它；否则恢复失败批次原提示。
                    self.pending_step_status.setdefault(session_dir, status_message)

                    # 失败批次继续绑定原始版本；外部时间轴已经变化时必须等用户重新载入，不能自动改绑。
                    self.pending_step_expected_versions.setdefault(
                        session_dir, expected_file_version
                    )

                    # 停止当前 worker，等待用户重试或关闭流程保存 sidecar。
                    self.steps_write_running = False
                return

            # ------------------------------- 推进连续编辑版本 -------------------------------
            with self.steps_write_lock:
                # 当前成功提交成为此 session 的最新已知版本。
                self.review_steps_file_versions[session_dir] = committed_file_version

                # 写盘期间到达的同 session 编辑以刚提交版本为下一笔事务起点。
                if session_dir in self.pending_step_replacements:
                    self.pending_step_expected_versions[session_dir] = (
                        committed_file_version
                    )

            # 默认参数固定当前批状态文案。
            def done(message=status_message) -> None:
                # 每批成功状态经 UI 队列提交，后台 writer 不直接访问 Tk Variable。
                self.status.set(message)

            # 每批完成后异步通知主线程；worker 立即继续消费下一批。
            self._post_ui_callback(done)

    def previous_frame(self: GuiRecorderDesktopApp) -> None:
        if _step_gallery(self, -1):
            return
        # 普通上一帧导航不立即重绘整套画廊。
        target = review_adjacent_step(self.review_state, self.selected_step, -1) if self.review_state else None
        if target is not None:
            self.select_step(target, redraw_gallery=False, clear_gallery_selection=True)

    def next_frame(self: GuiRecorderDesktopApp) -> None:
        if _step_gallery(self, 1):
            return
        # 普通下一帧导航与上一帧保持相同轻量路径。
        target = review_adjacent_step(self.review_state, self.selected_step, 1) if self.review_state else None
        if target is not None:
            self.select_step(target, redraw_gallery=False, clear_gallery_selection=True)

    def previous_input_down_frame(self: GuiRecorderDesktopApp) -> None:
        # 使用预计算按下边缘索引向前跳转，找不到时只更新状态栏。
        target = self._find_input_down_frame(direction=-1)
        if target is None:
            self.status.set("前方没有更多决策画面")
            return
        self.select_step(target, redraw_gallery=False, clear_gallery_selection=True)

    def next_input_down_frame(self: GuiRecorderDesktopApp) -> None:
        # 使用预计算按下边缘索引向后跳转。
        target = self._find_input_down_frame(direction=1)
        if target is None:
            self.status.set("后方没有更多决策画面")
            return
        self.select_step(target, redraw_gallery=False, clear_gallery_selection=True)

    def _find_input_down_frame(
        self: GuiRecorderDesktopApp, *, direction: int
    ) -> int | None:
        """在预计算输入按下边缘索引中查找前一个或后一个目标。"""

        # ------------------------------- 校验时间轴 -------------------------------

        # 空 session 没有可二分查询的边缘位置。
        if self.review_state is None or not self.review_state.steps:
            return None

        # ------------------------------- 正向二分查询 -------------------------------

        # 正向导航选择严格晚于当前帧的首个按下边缘。
        if direction > 0:
            # bisect_right 跳过恰好等于当前帧的边缘。
            position = bisect_right(self.review_input_down_steps, self.selected_step)

            if position >= len(self.review_input_down_steps):
                return None

            # 返回下一个边缘的真实 step 下标。
            return int(self.review_input_down_steps[position])

        # ------------------------------- 反向二分查询 -------------------------------

        # 反向导航选择严格早于当前帧的最后一个按下边缘。
        position = bisect_left(self.review_input_down_steps, self.selected_step) - 1

        if position < 0:
            return None

        # 返回上一个边缘的真实 step 下标。
        return int(self.review_input_down_steps[position])

    def start_playback(self: GuiRecorderDesktopApp) -> None:
        """启动唯一的播放器定时回调链。"""

        # ------------------------------- 防止重复启动 -------------------------------

        # 已处于播放状态时不创建第二条 after 链。
        if self.playing:
            return
        panel = getattr(self, "window_review", None)
        if panel is not None:
            panel.reset_view()
            panel.sync()
            self.render_inspector()

        # ------------------------------- 发布播放状态 -------------------------------

        # playing=True 让后续渲染切换为播放控件。
        self.playing = True

        # 播放按钮切换为暂停图标。
        self._render_playback_controls()

        # 当前画面立即去除静态导航控件。
        self.render_player()

        # ------------------------------- 启动定时回调 -------------------------------

        # 首个 tick 根据相邻 Step 时间戳和当前倍率安排。
        self._schedule_playback_tick()

    def pause_playback(self: GuiRecorderDesktopApp) -> None:
        """暂停播放器并恢复静态帧导航控件。"""

        # ------------------------------- 停止播放状态 -------------------------------

        # 暂停同时取消待触发 tick，并恢复画布两侧导航控件。
        self.playing = False

        # 取消唯一待触发的播放定时器，避免暂停后继续推进帧。
        self._cancel_playback_tick()

        # 播放按钮恢复为播放图标。
        self._render_playback_controls()

        # 重新绘制当前静态帧和两侧导航命中区。
        self.render_player()

    def fast_forward_playback(self: GuiRecorderDesktopApp) -> None:
        """切换临时 2 倍快进，不改写用户选择的基础倍率。"""

        # ------------------------------- 切换快进状态 -------------------------------

        # 快进是在当前下拉倍率上再乘 2，不改写用户选择的基础倍率。
        self.fast_forward_active = not self.fast_forward_active

        # 播放控制按钮同步显示激活状态。
        self._render_playback_controls()

        # ------------------------------- 更新倍率提示 -------------------------------

        if self.fast_forward_active:
            # 开启时短暂显示合成倍率。
            self._show_speed_overlay()
        else:
            # 关闭时立即移除旧 overlay。
            self.speed_overlay_text = ""
            self.render_player()

    def on_speed_selected(self: GuiRecorderDesktopApp) -> None:
        # 用户显式选择基础倍率时退出临时快进状态。
        self.fast_forward_active = False
        self._render_playback_controls()

    def toggle_play(self: GuiRecorderDesktopApp) -> None:
        """在播放和暂停之间切换，并维护唯一 Tick 链。"""

        # ------------------------------- 切换播放状态 -------------------------------

        # 播放按钮在同一入口切换状态、图标和唯一 tick 链。
        self.playing = not self.playing

        # 控制按钮和播放器导航图标同步更新。
        self._render_playback_controls()
        self.render_player()

        # ------------------------------- 更新 Tick 生命周期 -------------------------------

        if self.playing:
            # 播放状态登记下一帧回调。
            self._schedule_playback_tick()
        else:
            # 暂停状态取消任何已登记回调。
            self._cancel_playback_tick()

    def _cancel_playback_tick(self: GuiRecorderDesktopApp) -> None:
        """取消唯一待执行播放回调。"""

        # ------------------------------- 校验待取消句柄 -------------------------------

        # 取消已登记 after，避免 pause 后立即 play 形成两条并行播放链。
        if self.playback_after_id is None:
            return

        # ------------------------------- 取消 Tk After -------------------------------

        try:
            self.root.after_cancel(self.playback_after_id)
        except Exception:
            # 回调已触发或根窗口销毁时仍需清空 Python 句柄。
            pass

        # 句柄统一归零，后续 schedule 可以安全登记新链。
        self.playback_after_id = None

    def _schedule_playback_tick(self: GuiRecorderDesktopApp) -> None:
        """按真实录制间隔和当前倍率登记下一次播放 Tick。"""

        # ------------------------------- 保证唯一 Tick -------------------------------

        # 任意时刻只保留一个播放回调。
        self._cancel_playback_tick()

        # ------------------------------- 校验播放状态 -------------------------------

        if not self.playing or self.review_state is None or not self.review_state.steps:
            return

        # 时间轴末尾自动停止，不登记无意义回调。
        target = review_adjacent_step(self.review_state, self.selected_step, 1)
        if target is None:
            self.playing = False
            self._render_playback_controls()
            self.render_player()
            return

        # ------------------------------- 计算下一帧延迟 -------------------------------

        # 跨过中间观察时，使用两个可见锚点的记录时间差，而非某一原始相邻dt。
        next_step = self.review_state.steps[target]
        current_step = self.review_state.steps[self.selected_step]

        # 最小 20ms 防止异常短间隔让 Tk 事件循环被播放回调占满。
        delay_ms = max(
            20,
            int(max(0, next_step["timestamp_ms"] - current_step["timestamp_ms"]) / self._speed_factor()),
        )

        # ------------------------------- 登记下一次 Tick -------------------------------

        self.playback_after_id = self.root.after(delay_ms, self._play_tick)

    def _play_tick(self: GuiRecorderDesktopApp) -> None:
        """消费一个播放 Tick、推进一帧并安排后续 Tick。"""

        # ------------------------------- 消费当前 Tick -------------------------------

        # 当前 after 已触发，清空 ID 后再决定是否登记下一次。
        self.playback_after_id = None

        # ------------------------------- 校验播放状态 -------------------------------

        if not self.playing or self.review_state is None:
            return

        # 到达末尾时停止并恢复暂停态导航控件。
        target = review_adjacent_step(self.review_state, self.selected_step, 1)
        if target is None:
            self.playing = False
            self._render_playback_controls()
            self.render_player()
            return

        # ------------------------------- 推进一帧 -------------------------------

        # 只推进一帧；下一次延迟由推进后新的 current -> next transition 计算。
        self.select_step(
            target,
            redraw_gallery=False,
            clear_gallery_selection=True,
        )

        # ------------------------------- 安排后续 Tick -------------------------------

        self._schedule_playback_tick()

    def _speed_factor(self: GuiRecorderDesktopApp) -> float:
        """返回基础播放倍率与临时快进倍率的乘积。"""

        # ------------------------------- 解析基础倍率 -------------------------------

        # 下拉文本去掉 x 后解析为基础倍率，非法值回退实时 1x。
        value = self.speed.get().removesuffix("x")

        # 用户可编辑下拉框，因此解析需要容错。
        try:
            base = float(value)
            if not math.isfinite(base):
                raise ValueError("playback speed must be finite")
            base = max(0.1, base)
        except (TypeError, ValueError, OverflowError):
            base = 1.0

        # ------------------------------- 叠加临时快进 -------------------------------

        # 按住快进时额外乘 2，松开后自动恢复基础倍率。
        factor = 2.0 if self.fast_forward_active else 1.0
        result = base * factor
        return result if math.isfinite(result) else factor

    def _format_speed_label(self: GuiRecorderDesktopApp, value: float) -> str:
        # 整数倍率不显示无意义小数，非整数保留一位。
        if abs(value - round(value)) < 1e-6:
            return f"{int(round(value))}x"
        return f"{value:.1f}x"
