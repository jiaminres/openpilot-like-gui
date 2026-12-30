"""审核进度条、缩略图画廊和输入状态检查器。"""

from __future__ import annotations

from bisect import bisect_left
from pathlib import Path
import tkinter as tk
from typing import TYPE_CHECKING, Mapping

from PIL import Image, ImageTk

if TYPE_CHECKING:
    from .desktop_controller import GuiRecorderDesktopApp

from .desktop_widgets import softened_hex_color
from .history_pages import step_bounds
from .theme import ACCENT, MUTED, SUBTLE, SURFACE, TEAL, TEXT
from .review_steps import (
    format_ms,
    gallery_keyframe_index_for_step,
    review_visual_state,
    review_nearest_step,
)
from .review_timeline import SILENT_BG, SILENT_INK, boundary_at


_JADE = TEAL
_VIOLET = ACCENT
_CARD_WIDTH = 118
_CARD_STRIDE = _CARD_WIDTH + 12
_HEADER_HEIGHT = 30


def _gallery_count(app):
    timeline = getattr(getattr(app, "window_review", None), "timeline", None)
    return len(timeline.cards) if timeline else len(app.gallery_keyframes)


def _current_card(app):
    panel = getattr(app, "window_review", None)
    timeline = getattr(panel, "timeline", None)
    if timeline:
        return panel.card_position()
    return gallery_keyframe_index_for_step(app.gallery_keyframes, app.selected_step)


class ReviewGalleryMixin:
    """绘制审核时间轴、虚拟化关键帧画廊和输入状态检查器。"""

    def render_progress(self: GuiRecorderDesktopApp) -> None:
        """仅在素材、可见范围、压缩标注或尺寸变化时重画静态轨道。"""
        canvas = self.progress_canvas
        width = canvas.winfo_width()
        state = self.review_state
        panel = getattr(self, "window_review", None)
        left, right, y = 10, max(11, width - 10), 14
        start, end = step_bounds(state) if state is not None else (0, 0)
        handle_x = left + round((right - left) * (self.selected_step - start) / max(1, end - start - 1))
        key = (id(canvas), width, id(state), start, end,
               panel.progress_marker_key() if panel is not None else None)
        if key == getattr(self, "_progress_track_key", None) and self._progress_handle_id is not None:
            canvas.coords(self._progress_handle_id, handle_x, y)
            canvas.delete("hint")
            return

        self._progress_track_key = None
        self._progress_handle_id = None
        self.progress_boundaries = {}
        self.progress_history_markers = {}
        canvas.delete("all")
        if width <= 1:
            return
        # 只读只禁止修改；任务标记和点击跳转不依赖编辑权限。
        self._draw_task_progress_track(canvas, left, right, y, draw_boundaries=True)
        if end <= start:
            return
        self._progress_handle_id = self._draw_progress_handle(canvas, handle_x, y, "progress_handle_photo")
        self._progress_track_key = key
        if panel is not None and panel.draw_history(canvas, left, right):
            return
        count = end - start
        for step, reset in getattr(self.review_state, "history_markers", ()):
            if not start <= step < end:
                continue
            x = left + round((right - left) * (step-start) / max(1, count - 1))
            self.progress_history_markers[x] = (step, reset)
            if reset:
                canvas.create_polygon(x-5, 1, x+5, 1, x+5, 6, x, 11, x-5, 6,
                                      fill="#C35412", tags="history_start")
            else:
                canvas.create_oval(x-4, 1, x+4, 9, outline=TEAL, fill=SURFACE, width=2, tags="history_link")

    def on_progress_click(
        self: GuiRecorderDesktopApp,
        event: tk.Event,
    ) -> None:
        """处理任务边界选择或普通进度跳转。"""

        # ------------------------------- 校验审核时间轴 -------------------------------

        # 没有时间轴时进度条点击不产生导航。
        if self.review_state is None or not self.review_state.steps:
            return

        # 拖动仅按位置连续定位；单击优先命中历史、静默等独立图层。
        panel = getattr(self, "window_review", None)
        dragging = getattr(event, "type", None) == tk.EventType.Motion
        if not dragging and panel is not None and panel.hit_history(event.x, event.y):
            return
        markers = getattr(self, "progress_history_markers", {})
        if not dragging and markers and event.y <= 11:
            x = min(markers, key=lambda p: abs(p - event.x))
            if abs(x - event.x) <= 6:
                step, reset = markers[x]
                self.pause_playback()
                indices = getattr(self.review_state, "navigation_steps", ())
                if indices:
                    at = bisect_left(indices, step)
                    if at < len(indices):
                        step = indices[at]
                self.select_step(step, redraw_gallery=False, clear_gallery_selection=True, sync_gallery_view=True)
                self.status.set("历史起点" if reset else "接续上次历史")
                return

        if not dragging:
            hit = boundary_at(self.progress_boundaries, event.x, event.y, self.selected_step)
            if hit:
                boundary, count = hit
                self.pause_playback()
                self.select_step(boundary.step, redraw_gallery=False, clear_gallery_selection=True,
                                 sync_gallery_view=True)
                extra = f"  ·  同位置 {count} 段，再次点击切换" if count > 1 else ""
                self.status.set(f"第 {boundary.number} 段  ·  {boundary.label}{extra}")
                return

        # ------------------------------- 映射普通进度位置 -------------------------------

        # width 至少为 1，避免布局初始化期间出现无效除数。
        width = max(1, self.progress_canvas.winfo_width())

        # count 是完整时间轴长度。
        start, end = step_bounds(self.review_state)
        count = end - start

        # 轨道左右边距必须与 render_progress 完全一致。
        left = 10
        right = max(left + 1, width - 10)

        # 点击位置裁剪到有效进度轨范围。
        x = max(left, min(event.x, right))

        # ------------------------------- 跳转目标帧 -------------------------------

        # 像素比例映射到 [0, count-1]，round 选择距离点击位置最近的帧。
        self.select_step(
            # 第一个参数是点击位置对应的最近 Step 下标。
            start + int(round((x - left) * (count - 1) / (right - left))),
            # 进度条点击只更新选中态，不立即重建画廊。
            redraw_gallery=False,
            # 普通跳转会结束原来的画廊多选范围。
            clear_gallery_selection=True,
            # 画廊视口需要跟随当前 Step。
            sync_gallery_view=True,
        )

    def render_gallery(self: GuiRecorderDesktopApp) -> None:
        """按当前横向视口虚拟化绘制关键帧卡片、缓存进度和选中状态。"""
        if getattr(getattr(self, "window_review", None), "_removing", False):
            return

        # ------------------------------- 合并待执行重绘 -------------------------------

        # 已登记的延迟重绘被本次同步绘制吸收，避免同一状态连续绘制两遍。
        sync_to_selected = False

        # 有待执行 after 时，本轮同步绘制接管其工作。
        if self.gallery_render_after_id is not None:
            # 保留延迟请求中的“同步当前帧”语义。
            sync_to_selected = self.gallery_render_sync_to_selected

            # 标记已由本轮消费。
            self.gallery_render_sync_to_selected = False

            try:
                # 取消尚未触发的旧回调。
                self.root.after_cancel(self.gallery_render_after_id)
            except Exception:
                # 回调已触发或 Tk 正在销毁时无需额外处理。
                pass

            # 清除 after 句柄，允许后续重新登记。
            self.gallery_render_after_id = None

        # ------------------------------- 清理上一轮视觉对象 -------------------------------

        # canvas 是画廊唯一绘制表面。
        canvas = self.gallery_canvas

        # 虚拟化每轮只重建当前视口中的少量对象。
        canvas.delete("all")

        # 清空 PhotoImage 强引用；本轮可见图片会重新加入。
        self.gallery_photos = []

        # 真实可见宽度至少按 1 处理。
        width = max(1, canvas.winfo_width())

        # ------------------------------- 绘制画廊标题 -------------------------------

        title_item = canvas.create_text(
            # 与可见进度条一起固定在视口左端。
            int(canvas.canvasx(0)) + 14,
            # y=10 是标题距离 Canvas 上边缘的间距。
            10,
            # 从左上角向右下排版。
            anchor="nw",
            # 固定标题。
            text="关键帧画廊",
            # 主文字色。
            fill=_VIOLET,
            # 紧凑标题字号。
            font=("Microsoft YaHei UI", 10, "bold"),
        )

        # track_y 是任务进度轨中心线。
        track_y = 39

        # ------------------------------- 处理空会话或空关键帧 -------------------------------

        if self.review_state is None or not _gallery_count(self):
            # viewport_left 是当前 Canvas 横向视口的内容坐标起点。
            viewport_left = int(canvas.canvasx(0))

            # 进度轨左右边界只覆盖可见视口。
            track_left = viewport_left + 14
            track_right = max(track_left + 1, viewport_left + width - 14)

            # The empty strip has no position or click targets.
            canvas.create_line(track_left, track_y, track_right, track_y, fill="#E6E3F6")
            center = viewport_left + width // 2
            if width >= 290:
                for offset, tint, edge in (
                    (-54, "#EAF0FE", "#A7BCEC"),
                    (0, "#DDF7F2", "#77CABC"),
                    (54, "#F1E9FE", "#C0ABE7"),
                ):
                    x = center + offset
                    self._draw_round_rect(canvas, x-22, 62, x+22, 93, 5,
                                          fill=tint, outline=edge, tags="empty_frames")
                    for pin_x in range(x-15, x+16, 10):
                        canvas.create_rectangle(pin_x-2, 66, pin_x+2, 68, fill=edge, outline="")
                        canvas.create_rectangle(pin_x-2, 87, pin_x+2, 89, fill=edge, outline="")

            # 未载入和已载入但无关键帧使用不同提示。
            empty_text = (
                "载入后可在这里浏览关键帧，拖动选择标注范围"
                if self.review_state is None
                else "当前录制没有可显示的关键帧"
            )

            # 在可见视口中央绘制空状态。
            canvas.create_text(
                # x 位于当前横向可见视口中心。
                viewport_left + width // 2,
                # y=98 位于标题和进度轨下方。
                119 if width >= 290 else 98,
                # 根据当前审核状态选择提示。
                text=empty_text,
                # 弱化空状态颜色。
                fill=MUTED,
                # 正文字号。
                font=("Microsoft YaHei UI", 9),
            )

            # 空画廊没有横向可滚动内容。
            canvas.configure(scrollregion=(0, 0, 0, 0))

            # 同步自动隐藏滚动条所需的完整可见比例。
            self.gallery_scroll_first = 0.0
            self.gallery_scroll_last = 1.0
            return

        # ------------------------------- 读取缩略图构建进度 -------------------------------

        with self.gallery_cache_lock:
            # 这里只读取进度标量；完整 cache path 表可能随长 session 很大，不能每次重绘都复制。
            cache_done = int(self.gallery_cache_done)
            cache_total = int(self.gallery_cache_total)
            cache_building = bool(self.gallery_cache_building)
            cache_message = str(self.gallery_cache_message)

        # ------------------------------- 计算卡片与视口几何 -------------------------------

        # count 是真实录制 Step 总数，用于当前位置映射。
        start, end = step_bounds(self.review_state)
        count = end - start

        # scrollregion 至少覆盖当前视口，并为每个关键帧保留固定步长。
        content_width = max(width, 20 + _gallery_count(self) * _CARD_STRIDE)

        # 高度固定为标题、进度轨、卡片和时间标签所需空间。
        canvas.configure(scrollregion=(0, 0, content_width, 162))
        # 外部请求同步时先把选中关键帧移动到视口附近。
        if sync_to_selected:
            self._sync_gallery_view_to_selected_step()

        # 同步滚动后重新读取视口内容坐标。
        viewport_left = int(canvas.canvasx(0))
        viewport_right = viewport_left + width
        canvas.coords(title_item, viewport_left + 14, 10)
        selection_count = len(self.gallery_selection)
        if _gallery_count(self) > 1:
            # 标题行是相对滑动区；只在静默导航和右侧状态之间显示提示。
            silent_bar = getattr(getattr(self, "window_review", None), "silent_bar", None)
            x1 = (111 + silent_bar.winfo_reqwidth() if silent_bar and silent_bar.winfo_manager() else 106)
            x2 = width - (252 if cache_building and not selection_count else 125)
            if x2 - x1 >= 152:
                canvas.create_text(viewport_left + (x1+x2)//2, 16, text="↔  拖动画廊 · 单击选帧",
                                   fill=MUTED, font=("Microsoft YaHei UI", -12), tags="pan_hint")
        if selection_count or (not cache_building and cache_done >= cache_total):
            status = f"已选 {selection_count} 帧" if selection_count else f"共 {_gallery_count(self)} 帧"
            canvas.create_text(viewport_right - 14, 10, text=status, anchor="ne",
                               fill=_JADE if selection_count else MUTED,
                               font=("Microsoft YaHei UI", 9, "bold"))

        # 任务进度轨只覆盖当前可见区域。
        track_left = viewport_left + 14
        track_right = max(track_left + 1, viewport_left + width - 14)

        # 绘制任务分段底轨。
        self._draw_task_progress_track(canvas, track_left, track_right, track_y)

        # ------------------------------- 绘制当前帧位置 -------------------------------

        if count > 1:
            # selected_step 按完整时间轴比例映射到当前可见进度轨。
            handle_x = track_left + int(
                (track_right - track_left) * (self.selected_step-start) / (count - 1)
            )

            # PhotoImage 强引用保存到控制器字段。
            self._draw_progress_handle(
                canvas, handle_x, track_y, "gallery_handle_photo"
            )

        # ------------------------------- 绘制缩略图缓存进度 -------------------------------

        if cache_total and (cache_building or cache_done < cache_total):
            # progress_x 是已完成缩略图数量对应的轨道位置。
            progress_x = track_left + int(
                (track_right - track_left)
                * min(cache_done, cache_total)
                / max(1, cache_total)
            )

            # 灰色线表示完整缓存任务。
            canvas.create_line(
                # x1=track_left 是缓存进度轨左端。
                track_left,
                # 缓存进度紧贴卡片上沿，不遮挡静默标记。
                track_y + 15,
                # x2=track_right 是缓存进度轨右端。
                track_right,
                # y2 与起点纵坐标相同，保持水平。
                track_y + 15,
                # fill 是尚未完成部分的中性颜色。
                fill="#E2E8F0",
                # width=3 是缓存进度轨线宽。
                width=3,
                # capstyle="round" 让进度轨两端圆润。
                capstyle="round",
            )

            # 绿色线表示已完成部分。
            canvas.create_line(
                # x1=track_left 是已完成进度起点。
                track_left,
                # y1 位于任务进度轨下方 12 像素。
                track_y + 15,
                # x2=progress_x 按缓存完成比例计算。
                progress_x,
                # y2 与起点纵坐标相同，保持水平。
                track_y + 15,
                # fill 使用绿色表达已完成状态。
                fill=TEAL,
                # width 与完整缓存底轨一致。
                width=3,
                # capstyle="round" 让已完成进度端点圆润。
                capstyle="round",
            )

            # 构建尚未结束时在标题右侧显示进度消息。
            if not selection_count:
                canvas.create_text(
                    # x=track_right 让文本右边缘对齐可见轨道终点。
                    track_right,
                    # y=10 与画廊标题使用相同顶部基线。
                    10,
                    # anchor="ne" 让文本从右上角向左下展开。
                    anchor="ne",
                    # 优先使用 worker 提供的具体状态。
                    text=cache_message or f"正在构建画廊 {cache_done} / {cache_total}",
                    # 次要文本色。
                    fill=MUTED,
                    # 紧凑状态字号。
                    font=("Microsoft YaHei UI", 9),
                )

        # 平移只移动卡片，标题和全局进度轨在补绘下一批缩略图之前也应保持固定。
        canvas.addtag_all("gallery_header")
        self._render_gallery_cards()

    def _render_gallery_cards(self, *, panning=False):
        """平移时保留标题和整条任务轨；只有移入新的缩略图时才重绘可见卡片。"""
        canvas = self.gallery_canvas
        y, item_w, item_h, item_stride = 60, _CARD_WIDTH, 74, _CARD_STRIDE
        width = max(1, canvas.winfo_width())
        viewport_left = int(canvas.canvasx(0))
        viewport_right = viewport_left + width

        # Canvas scrollregion 保留完整时间轴宽度，但只为视口及左右一个缓冲卡片创建对象和 PhotoImage。
        first_visible_index = max(0, (viewport_left - 10) // item_stride - 1)

        # 右边界额外包含一个缓冲卡片，横向滚动时不会短暂空白。
        last_visible_index = min(
            _gallery_count(self),
            max(first_visible_index + 1, (viewport_right - 10) // item_stride + 2),
        )
        span = (first_visible_index, last_visible_index)
        if panning:
            if span == getattr(self, "_gallery_drawn_span", None):
                return
            canvas.delete("!gallery_header")
            self.gallery_photos = []
        self._gallery_drawn_span = span

        # 只复制当前视口及缓冲区会访问的少量路径，render 成本与可见卡片数而不是总帧数相关。
        panel = getattr(self, "window_review", None)
        timeline = getattr(panel, "timeline", None)
        visible = slice(first_visible_index, last_visible_index)
        visible_step_indices = ([c.raw_step for c in timeline.cards[visible]]
                                if timeline else self.gallery_keyframes[visible])
        active_card = _current_card(self)
        missing = []

        # cache_paths 只复制当前可见 Step 对应的小型路径表。
        with self.gallery_cache_lock:
            cache_paths = {
                int(step_index): self.gallery_cache_paths[int(step_index)]
                for step_index in visible_step_indices
                if int(step_index) in self.gallery_cache_paths
            }

        # ------------------------------- 绘制可见卡片 -------------------------------

        # index 是稀疏关键帧下标，不是完整时间轴 Step 下标。
        for index in range(first_visible_index, last_visible_index):
            # x 由全局关键帧下标计算，虚拟化不会改变点击命中和滚动坐标。
            x = 10 + index * item_stride

            card = timeline.cards[index] if timeline else None
            current = index == active_card
            group = panel.gallery_group(card) if card else None
            if current and card and panel.index in card.groups:
                group = panel.index  # 共用起点跳组后，编号和状态都跟随当前组。
            silent = sum(panel.doc.row(i).context_only for i in card.groups) if card else 0
            marked = bool(card and not card.groups and panel.doc.capture_modes.at(timeline.action_time(index)) == "exclude")
            step_index = card.raw_step if card else self.gallery_keyframes[index]
            task = self._task_for_step(panel.doc.row(group).annotation_step if group is not None else step_index)

            # 缺失任务颜色时使用中性灰。
            color = task.get("color") or "#CBD5E1"

            # 卡片底色由任务色柔化得到。
            card_fill = softened_hex_color(str(color), 0.89)

            # gallery_selection 存储关键帧下标。
            selected = index in self.gallery_selection
            if selected:
                card_fill = "#C6F2EC"
            elif silent or marked:
                card_fill = SILENT_BG

            # 选中描边使用产品主色。
            selected_outline = _JADE

            # 外层圆角矩形提供卡片底色和默认描边。
            self._draw_round_rect(
                # 目标 Canvas。
                canvas,
                # x1 是卡片内容左侧外扩 4 像素后的边缘。
                x - 4,
                # y1 是卡片内容顶部外扩 4 像素后的边缘。
                y - 4,
                # x2 是卡片内容右边缘。
                x + item_w,
                # y2 是卡片内容下边缘。
                y + item_h,
                # 圆角半径。
                8,
                # 任务色柔化底色。
                fill=card_fill,
                # 选中时外层也使用蓝色描边。
                outline=selected_outline if selected else _VIOLET if current else card_fill,
                # 统一 tag 供点击命中。
                tags=f"gallery_{index}",
            )

            # 选中卡片增加内层蓝色描边，灰色排除蒙层绘制后仍会重画。
            if selected:
                self._draw_round_rect(
                    # canvas 是关键帧画廊绘图面。
                    canvas,
                    # x1 位于卡片内容左侧 1 像素。
                    x - 1,
                    # y1 位于卡片内容顶部 1 像素。
                    y - 1,
                    # x2 位于卡片右边缘内侧 3 像素。
                    x + item_w - 3,
                    # y2 位于卡片下边缘内侧 3 像素。
                    y + item_h - 3,
                    # radius=8 与卡片外层圆角一致。
                    8,
                    # fill 保持当前任务柔化底色。
                    fill=card_fill,
                    # outline 使用选中状态品牌蓝。
                    outline=selected_outline,
                    # tags 把内描边绑定到当前卡片点击目标。
                    tags=f"gallery_{index}",
                )

            # ------------------------------- 取得卡片缩略图 -------------------------------

            try:
                if card and step_index not in cache_paths:
                    key = (card.path, item_w - 20, item_h - 12)
                    photo = self.gallery_photo_cache.get(key)
                    if key not in self.gallery_photo_cache:
                        missing.append(key)
                    else:
                        self.gallery_photo_cache.move_to_end(key)
                else:
                    photo = self._gallery_photo_for_step(step_index, item_w=item_w,
                                                        item_h=item_h, cache_paths=cache_paths)
            except MemoryError:
                # 一个可见卡片分配失败后立即终止本轮绘制，避免对其余卡片重复触发内存分配。
                self.handle_image_memory_pressure(source="关键帧画廊")
                canvas.delete("all")

                # 用稳定错误文本替代部分绘制的画廊。
                canvas.create_text(
                    # x 位于当前 Canvas 可见宽度中心。
                    width // 2,
                    # y=68 位于画廊标题和轨道下方。
                    68,
                    # text 明确说明图片缓存已因内存压力释放。
                    text="可用内存不足，已释放图片缓存",
                    # fill 使用错误状态文字色。
                    fill="#B42318",
                    # font 指定提示文字字体和字号。
                    font=("Microsoft YaHei UI", 10),
                )
                canvas.configure(scrollregion=(0, 0, 0, 0))
                return

            # ------------------------------- 绘制缩略图或占位 -------------------------------

            if photo is None:
                # 缓存尚未生成时绘制任务色占位块。
                self._draw_round_rect(
                    # canvas 是关键帧画廊绘图面。
                    canvas,
                    # x1 在卡片左侧内缩 18 像素。
                    x + 18,
                    # y1 在卡片顶部内缩 16 像素。
                    y + 16,
                    # x2 在卡片右侧内缩 22 像素。
                    x + item_w - 22,
                    # y2 在卡片底部内缩 16 像素。
                    y + item_h - 16,
                    # radius=4 是缩略图占位块圆角。
                    4,
                    # fill 使用当前任务色的柔化版本。
                    fill=softened_hex_color(str(color), 0.55),
                    # outline 为空，避免占位块出现额外边框。
                    outline="",
                    # tags 把占位块绑定到当前卡片点击目标。
                    tags=f"gallery_{index}",
                )
            else:
                # 保存强引用，防止 Tk 在 Canvas 使用期间回收图片。
                self.gallery_photos.append(photo)

                # 图片在卡片区域内居中。
                canvas.create_image(
                    x + item_w // 2 - 2,
                    y + item_h // 2,
                    image=photo,
                    tags=(f"gallery_{index}",),
                )

            ts = (panel.display_time(panel.doc.row(group).target_start_us) // 1000 if group is not None else
                  panel.display_time(card.time_us) // 1000 if card else
                  int(self.review_state.steps[step_index]["timestamp_ms"]))
            caption = format_ms(ts)
            if group is not None:
                kind, ink = panel.gallery_status(group)
                caption = f"{kind} · {caption}"
                # 组号独立于时间行，避免四位组号或跨小时后挤到下一张卡片。
                tags = (f"gallery_{index}", "start_number")
                item = canvas.create_text(x+8, y+item_h-15, anchor="w", text=f"#{group+1}",
                                          fill=SURFACE, font=("Microsoft YaHei UI", -11, "bold"), tags=tags)
                right = canvas.bbox(item)[2] + 4
                badge = canvas.create_rectangle(x+4, y+item_h-24, right, y+item_h-6,
                                                fill=ink, outline="", tags=tags)
                canvas.tag_lower(badge, item)
            else:
                ink = MUTED
                caption = "原图 · " + caption
            if card and card.origin:
                badge_w = 14 + 12 * len(card.origin)
                canvas.create_rectangle(x+4, y+3, x+4+badge_w, y+23, fill="#263759", outline="",
                                        tags=f"gallery_{index}")
                canvas.create_text(x+4+badge_w//2, y+13, text=card.origin, fill=SURFACE,
                                   font=("Microsoft YaHei UI", -12, "bold"), tags=f"gallery_{index}")
            if silent or marked or (card and len(card.groups) > 1):
                # A single picture can supervise several groups. Always expose
                # silence, even if the representative caption is a normal group.
                if silent:
                    count = len(card.groups)
                    label = f"静默 {silent}/{count}" if silent < count else (
                        f"静默 ×{count}" if count > 1 else "静默")
                elif marked:
                    label = "静默区"
                else:
                    label = f"共 {len(card.groups)} 组"
                tags = (f"gallery_{index}", "silent_badge" if silent or marked else "shared_badge")
                right = x + item_w - 6
                item = canvas.create_text(right-5, y+13, anchor="e", text=label, fill=SURFACE,
                                          font=("Microsoft YaHei UI", -11, "bold"), tags=tags)
                left = canvas.bbox(item)[0] - 4
                bg = canvas.create_rectangle(left, y+3, right, y+23, outline="",
                                             fill=SILENT_INK if silent or marked else "#263759", tags=tags)
                canvas.tag_lower(bg, item)
            if selected:
                canvas.create_rectangle(x-1, y+item_h-5, x+item_w-3, y+item_h-2, outline="",
                                        fill=_JADE, tags=(f"gallery_{index}", "selected_card"))

            # 时间文本放在卡片下方。
            canvas.create_text(
                # x 位于卡片左边缘内侧 4 像素。
                x + 4,
                # y 位于卡片底边下方 14 像素。
                y + item_h + 14,
                # anchor="w" 让时间文字从给定位置向右展开。
                anchor="w",
                # text 是当前 Step 毫秒时间格式化后的显示值。
                text=caption,
                # fill 是卡片时间的次级文字颜色。
                fill=SILENT_INK if silent or marked else _JADE if selected else _VIOLET if current else ink,
                # font 使用画廊卡片紧凑字号。
                font=("Microsoft YaHei UI", -12, "bold" if current else "normal"),
                # tags 把时间文字绑定到当前卡片点击目标。
                tags=(f"gallery_{index}",),
            )

        if missing:
            panel.load_thumbnails(missing)

    def _gallery_photo_for_step(
        self: GuiRecorderDesktopApp,
        step_index: int,
        *,
        item_w: int,
        item_h: int,
        cache_paths: Mapping[int, Path],
    ) -> ImageTk.PhotoImage | None:
        """读取或复用指定关键帧尺寸对应的 Tk 缩略图。"""

        # ------------------------------- 查询 PhotoImage LRU -------------------------------

        # LRU key 同时绑定 step 和渲染尺寸，窗口布局变化后不会复用错误大小的 PhotoImage。
        key = (int(step_index), int(item_w), int(item_h))

        # cached 是仍由 Tcl 持有底层图像资源的 PhotoImage。
        cached = self.gallery_photo_cache.get(key)

        if cached is not None:
            # 当前命中项移动到 LRU 尾部。
            self.gallery_photo_cache.move_to_end(key)
            return cached

        # ------------------------------- 解析磁盘缓存路径 -------------------------------

        # cache_paths 只包含当前视口及缓冲区需要访问的少量路径。
        path = cache_paths.get(int(step_index))

        # 缩略图尚未生成或已被清理时由卡片绘制占位内容。
        if path is None or not path.exists():
            return None

        # ------------------------------- 解码并缩放缩略图 -------------------------------

        try:
            # PhotoImage 创建完成后即可关闭 Pillow 对象。
            with Image.open(path) as source_image:
                # 转为 RGB，消除源图调色板或透明通道对 Tk 的差异。
                image = source_image.convert("RGB")

            try:
                # thumbnail 保持原始宽高比并限制在卡片图片区域内。
                image.thumbnail(
                    (item_w - 20, item_h - 12),
                    Image.Resampling.BILINEAR,
                )

                # PhotoImage 必须在 Tk 主线程创建。
                photo = ImageTk.PhotoImage(image)
            finally:
                # Tk 已复制像素后立即释放 Pillow 图像内存。
                image.close()
        except MemoryError:
            # 内存不足必须由 Tk 主线程统一报告，不能显示成普通缺图占位后继续分配。
            raise
        except Exception:
            # 单张缓存损坏只让当前卡片显示占位，其他画廊卡片仍可正常审核。
            return None

        # ------------------------------- 发布有界 LRU -------------------------------

        # 有界 LRU 防止长 session 的画廊滚动把所有缩略图永久留在 Tcl 内存。
        self.gallery_photo_cache[key] = photo

        # 新建项作为最近使用项放到字典尾部。
        self.gallery_photo_cache.move_to_end(key)

        # 超过上限时从头部逐个释放最久未使用 PhotoImage 的 Python 引用。
        while len(self.gallery_photo_cache) > self.gallery_photo_cache_limit:
            self.gallery_photo_cache.popitem(last=False)

        # 返回本轮可直接交给 Canvas 的 Tk 图像。
        return photo

    def on_gallery_xscroll(self: GuiRecorderDesktopApp, first: str, last: str) -> None:
        """响应 Canvas 横向视口变化并调度虚拟化卡片重绘。"""

        # ------------------------------- 解析视口比例 -------------------------------

        # xscrollcommand 在视口移动后提供新的比例范围。
        next_first = float(first)
        next_last = float(last)

        # 过滤 Canvas 重复报告的相同比例，避免无效重绘。
        changed = (
            abs(next_first - self.gallery_scroll_first) > 1e-6
            or abs(next_last - self.gallery_scroll_last) > 1e-6
        )

        # 保存最新视口比例，供下一次回调比较。
        self.gallery_scroll_first = next_first
        self.gallery_scroll_last = next_last

        # ------------------------------- 调度虚拟化重绘 -------------------------------

        # 虚拟化画廊需要在滚动后重建新的可见卡片；16ms 合并连续滚轮/拖动事件。
        if (changed and self.current_page == "review" and not self._closing
                and self.gallery_drag_mode != "pan"):
            self._schedule_gallery_render(delay_ms=16)

    def _gallery_pan_cursor(self, event=None):
        canvas = self.gallery_canvas
        active = self.gallery_drag_mode == "pan" or (
            event and self.gallery_drag_mode is None and 0 <= event.y < _HEADER_HEIGHT
            and self.review_state and _gallery_count(self) > 1)
        cursor = "sb_h_double_arrow" if active else ""
        if canvas.cget("cursor") != cursor:
            canvas.configure(cursor=cursor)

    def on_gallery_press(
        self: GuiRecorderDesktopApp,
        event: tk.Event,
    ) -> None:
        """鼠标按下时决定手势，拖动途中跨过其他区域也不切换。"""
        self._end_gallery_drag()
        if self.review_state is None or getattr(self, "review_load_pending_dir", None):
            return
        if 0 <= event.y < _HEADER_HEIGHT:
            panel = getattr(self, "window_review", None)
            if _gallery_count(self) < 2 or (panel and not panel.can_navigate):
                return
            self.gallery_drag_mode = "pan"
            self._pan_origin_x = event.x
            self._pan_origin_left = int(self.gallery_canvas.canvasx(0))
            self._gallery_pan_cursor(event)
            return

        # ------------------------------- 命中进度轨 -------------------------------

        # 进度轨和卡片选择使用互斥 drag_mode，拖动过程中不会混淆两种语义。
        if self._gallery_progress_hit(event.x, event.y):
            # progress 模式后续拖动持续执行时间轴 seek。
            self.gallery_drag_mode = "progress"

            # 进度拖动不使用卡片选择起点。
            self.gallery_drag_start = None

            # 按下时立即跳转一次，不等待鼠标移动。
            self._seek_gallery_progress(event.x)
            return

        # ------------------------------- 命中关键帧卡片 -------------------------------

        # index 是当前鼠标位置对应的全局画廊关键帧索引。
        index = self._gallery_index_at(event.x, event.y)

        if index is None:
            # 卡片下方空白带用于明确清空当前多选集合。
            if self._gallery_clear_selection_hit(event.y):
                self.gallery_selection.clear()
                self.render_gallery()
            return
        panel = getattr(self, "window_review", None)
        timeline = getattr(panel, "timeline", None)
        # 只读限制的是写入，不是检查时间范围。暂停后再选，避免播放 tick 清空刚选的帧。
        if self.playing:
            self.pause_playback()
        self.gallery_drag_mode = "selection"
        self.gallery_drag_start = index
        self._toggle_gallery_selection(index)

        # 主播放器跳转到该关键帧，但本次统一在末尾重绘画廊。
        if timeline:
            panel.select_card(index, from_gallery=True)
        else:
            self.select_step(self.gallery_keyframes[index], redraw_gallery=False)

        # 立即更新卡片选择边框和进度手柄。
        self.render_gallery()

    def on_gallery_drag(
        self: GuiRecorderDesktopApp,
        event: tk.Event,
    ) -> None:
        """标题平移、全局进度定位和选择连续帧是互斥操作。"""
        if self.gallery_drag_mode == "pan":
            self._pan_gallery(event.x)
            return

        # ------------------------------- 处理进度拖动 -------------------------------

        # 进度拖动持续 seek；卡片拖动持续扩展一个连续选择区间。
        if self.gallery_drag_mode == "progress":
            self._seek_gallery_progress(event.x)
            return

        # ------------------------------- 校验卡片选择拖动 -------------------------------

        if self.gallery_drag_mode != "selection" or self.gallery_drag_start is None:
            return

        self._extend_gallery_selection(event.x)
        self._gallery_drag_x = event.x
        width = self.gallery_canvas.winfo_width()
        if self.gallery_scroll_after_id is None and (event.x < 16 or event.x >= width-16):
            self.gallery_scroll_after_id = self.root.after(240, self._scroll_gallery_drag)

    def _pan_gallery(self, x, *, finish=False):
        """只平移缩略图。焦点跟着原卡片移动，松手不换帧也不吸附到整格。"""
        delta = self._pan_origin_x - x
        canvas = self.gallery_canvas
        width = canvas.winfo_width()
        total = max(width, 20 + _gallery_count(self) * _CARD_STRIDE)
        left = max(0, min(total - width, self._pan_origin_left + delta))
        if self.gallery_drag_end is None:
            if abs(delta) < 4 or left == self._pan_origin_left:
                return  # 标题行轻点不定位、不暂停、不清空选区。
            if self.playing:
                self.pause_playback()
            if getattr(self, "window_review", None):
                self.window_review.pause()
            self.gallery_render_sync_to_selected = False
        previous = int(canvas.canvasx(0))
        if left != previous:
            canvas.xview_moveto(left / total)
            canvas.move("gallery_header", int(canvas.canvasx(0)) - previous, 0)
        # 平移的终点是像素偏移，不是目标帧。即便当前焦点在视口外也要补绘新卡片。
        self.gallery_drag_end = left
        if finish:
            if self.gallery_scroll_after_id is not None:
                self.root.after_cancel(self.gallery_scroll_after_id)
            self._render_gallery_pan()
        elif self.gallery_scroll_after_id is None and left != previous:
            self.gallery_scroll_after_id = self.root.after(16, self._render_gallery_pan)

    def _render_gallery_pan(self):
        self.gallery_scroll_after_id = None
        if self.gallery_drag_mode != "pan" or self._closing or self.current_page != "review":
            return
        self._render_gallery_cards(panning=True)

    def _extend_gallery_selection(self, x):
        # 拖出画布时只能选到可见边缘，不能越过未展示的卡片。
        x = min(max(x, 0), self.gallery_canvas.winfo_width() - 1)
        index = self._gallery_index_at(x, 0, dragging=True)
        if index is None or index == self.gallery_drag_end:
            return
        self.gallery_drag_end = index
        start, stop = sorted((self.gallery_drag_start, index))
        self.gallery_selection = set(range(start, stop + 1))
        self.render_gallery()

    def _scroll_gallery_drag(self):
        self.gallery_scroll_after_id = None
        if self.gallery_drag_mode != "selection" or self._closing or self.current_page != "review":
            return
        canvas = self.gallery_canvas
        x = self._gallery_drag_x
        direction = -1 if x < 16 else 1 if x >= canvas.winfo_width()-16 else 0
        first, last = canvas.xview()
        if direction == 0 or (direction < 0 and first <= 0) or (direction > 0 and last >= 1):
            return
        canvas.xview_scroll(direction, "units")
        self._extend_gallery_selection(x)
        self.gallery_scroll_after_id = self.root.after(115, self._scroll_gallery_drag)

    def _end_gallery_drag(self):
        pan = getattr(self, "gallery_drag_mode", None) == "pan"
        if getattr(self, "gallery_scroll_after_id", None) is not None:
            self.root.after_cancel(self.gallery_scroll_after_id)
        self.gallery_scroll_after_id = None
        self.gallery_drag_start = self.gallery_drag_end = None
        self.gallery_drag_mode = None
        if pan:
            self._gallery_pan_cursor()

    def on_gallery_release(self: GuiRecorderDesktopApp, event) -> None:
        if self.gallery_drag_mode == "pan":
            try:
                if event:
                    self._pan_gallery(event.x, finish=True)
            finally:
                self._end_gallery_drag()
                self._gallery_pan_cursor(event)
            return
        if event and self.gallery_drag_mode == "selection" and self.gallery_drag_start is not None:
            # 快速划过时 Windows 可能合并 Motion，松手坐标就是最终端点。
            end = self._gallery_index_at(event.x, event.y, dragging=True)
            if self.gallery_drag_end is not None or end != self.gallery_drag_start:
                self._extend_gallery_selection(event.x)
        self._end_gallery_drag()
        refresh = getattr(self, "_refresh_review_edit_controls", None)
        if callable(refresh):
            refresh()

    def _toggle_gallery_selection(self: GuiRecorderDesktopApp, index: int) -> None:
        # 单击卡片对其选择状态做集合异或，不影响其它已选卡片。
        if index in self.gallery_selection:
            self.gallery_selection.remove(index)
        else:
            self.gallery_selection.add(index)

    def _gallery_clear_selection_hit(self: GuiRecorderDesktopApp, y: int) -> bool:
        # 卡片文字下方空白区作为明确的“清空选择”命中带。
        return int(y) >= 157

    def _gallery_progress_hit(self: GuiRecorderDesktopApp, _x: int, y: int) -> bool:
        # 进度轨占据固定垂直带；x 会在 seek 时再夹到可用宽度。
        if self.review_state is None or not self.review_state.steps:
            return False
        return _HEADER_HEIGHT <= int(y) < 56

    def _seek_gallery_progress(self: GuiRecorderDesktopApp, x: int) -> None:
        """把画廊固定进度轨的局部 x 坐标映射为真实 step。"""

        # ------------------------------- 校验审核时间轴 -------------------------------

        # 画廊进度轨固定在可见视口内，使用事件局部 x 映射完整时间轴。
        if self.review_state is None or not self.review_state.steps:
            return

        # ------------------------------- 计算轨道坐标 -------------------------------

        # width 是可见 Canvas 宽度，不是完整 scrollregion 宽度。
        width = max(1, self.gallery_canvas.winfo_width())

        # 左右留白与 render_gallery 中固定进度轨一致。
        left = 14
        right = max(left + 1, width - 14)

        # 点击位置裁剪到有效轨道范围。
        bounded_x = max(left, min(int(x), right))

        # count 是完整真实 step 数量。
        start, end = step_bounds(self.review_state)
        count = end - start

        # 线性比例映射到最近的 step 下标。
        step_index = start + int(round((bounded_x - left) * (count - 1) / (right - left)))

        # ------------------------------- 跳转并同步画廊 -------------------------------

        self.select_step(
            # step_index 是拖动进度柄后映射得到的目标帧。
            step_index,
            # 拖动结束后立即刷新画廊选中样式。
            redraw_gallery=True,
            # 新的单帧选择会清除旧范围选择。
            clear_gallery_selection=True,
            # 画廊横向视口跟随新目标帧。
            sync_gallery_view=True,
        )

    def _gallery_index_at(self: GuiRecorderDesktopApp, x: int, y: int, *, dragging=False) -> int | None:
        """以 O(1) 把 Canvas 事件坐标映射为画廊卡片索引。"""

        # ------------------------------- 转换滚动坐标 -------------------------------

        # 横坐标先转换到可滚动画布坐标，再按固定卡片 stride 做 O(1) 命中测试。
        canvas_x = int(self.gallery_canvas.canvasx(x))

        # start 是第一张卡片命中区的水平起点。
        start = 6

        # ------------------------------- 排除卡片区域外坐标 -------------------------------

        count = _gallery_count(self)
        if dragging:
            return min(count - 1, max(0, (canvas_x - start + 4) // _CARD_STRIDE)) if count else None
        if y < 56 or y >= 157 or canvas_x < start:
            return None

        # ------------------------------- 计算候选卡片 -------------------------------

        # index 是固定 stride 对应的候选全局关键帧索引。
        index = (canvas_x - start) // _CARD_STRIDE

        # local 是鼠标在候选 stride 内的水平偏移。
        local = (canvas_x - start) % _CARD_STRIDE

        # 允许卡片右侧少量选择边框区域，但不把完整 gap 算作卡片。
        if 0 <= index < count and local <= _CARD_WIDTH + 4:
            return int(index)

        # 其它位置属于卡片间隙或 scrollregion 空白。
        return None

    def render_inspector(self: GuiRecorderDesktopApp) -> None:
        """浏览原图时保留实录状态；操作起点和主动回放按预测动作更新。"""

        # ------------------------------- 清理空审核状态 -------------------------------

        # 未载入时间轴时清空全部检查器控件，并使下次有效状态强制重绘键盘。
        if self.review_state is None or not self.review_state.steps:
            # 空态也展示键位布局，当前未选中任何动作。
            self.render_keyboard(set())
            self.render_mouse(set())
            self.mouse_label.configure(text="鼠标位置：—", foreground=_JADE, background="#ECF9F7")
            return

        # ------------------------------- 解析当前目标输入状态 -------------------------------

        # visual_state 是当前 step 对应 target 时刻的完整键鼠保持态和光标坐标。
        visual_state = review_visual_state(self.review_state, self.selected_step)

        # keys_down 转为 set，供键帽 O(1) 判断激活状态。
        keys_down = set(visual_state.get("keys_down", ()))
        self.render_keyboard(keys_down)

        # mouse_buttons_down 同样转为 set，供鼠标区域渲染。
        mouse_buttons_down = set(visual_state.get("mouse_buttons_down", ()))
        self.render_mouse(mouse_buttons_down)

        # ------------------------------- 检查目标光标坐标 -------------------------------

        # cursor 保存当前目标时刻的相对录制区域坐标。
        cursor = visual_state["cursor"]

        # cursor_x/cursor_y 保留 signed 值，录制区域外坐标不会在审核端丢失。
        cursor_x = int(cursor["x"])
        cursor_y = int(cursor["y"])

        # reference_width/reference_height 是录制目标坐标系尺寸。
        reference_width = int(cursor.get("reference_width", 1000))
        reference_height = int(cursor.get("reference_height", 1000))

        # outside 标记光标是否落在合法闭区间之外。
        outside = (
            cursor_x < 0
            or cursor_y < 0
            or cursor_x >= reference_width
            or cursor_y >= reference_height
        )

        # 越界说明同时解释原始数据和训练端 clamp 口径。
        self.mouse_warning_text = (
            f"鼠标在录制窗口外：当前为 {cursor_x},{cursor_y} / {reference_width}x{reference_height}。"
            "原始数据会保留 signed 坐标；训练绝对坐标目标会 clamp 到合法范围。"
            if outside
            else ""
        )

        # 光标恢复合法后立即关闭旧 tooltip。
        if not outside:
            self.hide_mouse_warning_tooltip()

        # 鼠标位置标签同时用红色提示越界状态。
        self.mouse_label.configure(
            text=f"鼠标位置：[{cursor_x},{cursor_y}] / {reference_width} × {reference_height}",
            foreground="#B23C31" if outside else _JADE,
            background="#FFF0EC" if outside else "#ECF9F7",
        )

        # All supervision indicators come from the current training projection.
        panel = getattr(self, "window_review", None)
        if panel is not None:
            panel.paint(force=True)

    def _inspector_visual_scale(self: GuiRecorderDesktopApp, width: int) -> float:
        # 只缩放键鼠几何尺寸，文字字号保持固定；窄检查器也能完整容纳最右侧按键。
        return max(0.82, min(1.35, width / 300.0))

    def render_mouse(self: GuiRecorderDesktopApp, buttons_down: set[str]) -> None:
        """按当前目标保持态绘制可点击鼠标按钮示意图。"""

        # ------------------------------- 准备自适应画布 -------------------------------

        # 鼠标示意图只有五个固定按钮区域，按当前检查器宽度同比缩放几何。
        canvas = self.mouse_canvas

        # width 至少为 1，兼容 Tk 初次布局阶段。
        width = max(1, canvas.winfo_width())
        signature = (frozenset(buttons_down), width)
        if getattr(self, "_mouse_render_signature", None) == signature:
            return
        canvas.delete("all")

        # scale 只影响几何，不随窗口缩放文字字号。
        scale = self._inspector_visual_scale(width)

        # target_height 让 Canvas 高度与缩放后的鼠标轮廓一致。
        target_height = int(68 * scale)

        if canvas.winfo_pixels(canvas.cget("height")) != target_height:
            canvas.configure(height=target_height)

        # ------------------------------- 计算鼠标区域几何 -------------------------------

        # body_w/body_h 是完整鼠标示意图尺寸。
        body_w = int(116 * scale)
        body_h = int(48 * scale)

        # x 让鼠标轮廓在检查器中水平居中。
        x = max(int(6 * scale), width // 2 - body_w // 2)

        # y 是鼠标轮廓顶边。
        y = int(6 * scale)

        # gap 分隔上方三键与下方侧键。
        gap = max(2, int(4 * scale))

        # radius 是各按钮区域圆角。
        radius = max(6, int(7 * scale))

        # font_size 保持固定，避免窄面板中文字跳变。
        font_size = -max(10, int(10 * scale))

        # top_h 是左键、中键和右键区域高度。
        top_h = int(24 * scale)

        # lower_y 是两个侧键区域顶边。
        lower_y = y + top_h + gap

        def active(button: str) -> bool:
            # ------------------------------- 查询按钮状态 -------------------------------

            # 当前按钮是否属于目标 input_state 的保持集合。
            return button in buttons_down

        def part(
            coords: tuple[int, int, int, int],
            button: str,
            label: str,
            part_radius: int | None = None,
        ) -> None:
            # ------------------------------- 解析按钮视觉状态 -------------------------------

            # 每个鼠标区域同时绘制状态色、文字和可点击 tag。
            is_active = active(button)

            side = button in {"MOUSE_X1", "MOUSE_X2"}
            ink = _VIOLET if side else _JADE
            fill = ink if is_active else "#F1EEFD" if side else "#E3F6F3"
            outline = ink if is_active else "#D4CCF0" if side else "#AADBD3"
            text_fill = SURFACE if is_active else ink

            # coords 是当前按钮区域边界。
            x1, y1, x2, y2 = coords

            # tag 把区域和文字绑定为同一个可点击目标。
            tag = f"target_mouse_{button}"

            # ------------------------------- 绘制按钮区域 -------------------------------

            self._draw_round_rect(
                # canvas 是鼠标状态图的目标绘图面。
                canvas,
                # x1 是当前鼠标按钮区域左边缘。
                x1,
                # y1 是当前鼠标按钮区域上边缘。
                y1,
                # x2 是当前鼠标按钮区域右边缘。
                x2,
                # y2 是当前鼠标按钮区域下边缘。
                y2,
                # part_radius 优先覆盖默认鼠标外形圆角。
                part_radius or radius,
                # fill 根据该鼠标按钮是否按下选择颜色。
                fill=fill,
                # outline 与当前按钮状态配套。
                outline=outline,
                # tags 同时登记通用鼠标图元和具体按钮命中目标。
                tags=("mouse", tag),
            )

            # 按钮文字居中显示。
            canvas.create_text(
                # x 位于当前鼠标按钮区域水平中心。
                (x1 + x2) // 2,
                # y 位于当前鼠标按钮区域垂直中心。
                (y1 + y2) // 2,
                # text 是紧凑鼠标按钮标签。
                text=label,
                # fill 根据按钮按下状态选择文字颜色。
                fill=text_fill,
                # font 随鼠标示意图缩放比例选择字号。
                font=("Segoe UI", font_size),
                # tags 与按钮区域一致，文字同样可点击。
                tags=("mouse", tag),
            )

            # ------------------------------- 绑定目标状态切换 -------------------------------

            # Read-only projection. Do not leak Tcl callbacks on each playback tick.

        # ------------------------------- 绘制五个鼠标按钮 -------------------------------

        # 顶部左键。
        part((x, y, x + int(44 * scale), y + top_h), "MOUSE_LEFT", "L")

        # 顶部右键。
        part((x + int(72 * scale), y, x + body_w, y + top_h), "MOUSE_RIGHT", "R")

        # 顶部中键/滚轮。
        part(
            # bounds 是中键在鼠标示意图中的可点击矩形。
            (x + int(47 * scale), y, x + int(69 * scale), y + top_h),
            # MOUSE_MIDDLE 是持久化输入状态中的按钮名称。
            "MOUSE_MIDDLE",
            # “滚轮”是按钮内部显示文本。
            "滚轮",
            # 最后一个参数收紧中键标签字号。
            max(5, int(6 * scale)),
        )

        # 底部第一侧键。
        part((x, lower_y, x + int(54 * scale), y + body_h), "MOUSE_X1", "侧1")

        # 底部第二侧键。
        part((x + int(62 * scale), lower_y, x + body_w, y + body_h), "MOUSE_X2", "侧2")
        self._mouse_render_signature = signature

    def show_mouse_warning_tooltip(
        self: GuiRecorderDesktopApp,
        _event: tk.Event,
    ) -> None:
        """在鼠标坐标标签下方显示录制区域越界说明。"""

        # ------------------------------- 校验提示状态 -------------------------------

        # 仅在存在越界说明且当前没有 tooltip 时创建一个无边框提示窗。
        if not self.mouse_warning_text or self.mouse_tooltip is not None:
            return

        # ------------------------------- 创建无边框提示窗 -------------------------------

        # tooltip 依附主窗口，但不进入常规窗口管理边框。
        tooltip = tk.Toplevel(self.root)
        tooltip.wm_overrideredirect(True)
        tooltip.configure(background="#991B1B")

        # ------------------------------- 定位到鼠标标签下方 -------------------------------

        # x 与鼠标标签左边对齐。
        x = self.mouse_label.winfo_rootx()

        # y 位于标签底部以下 6 像素。
        y = self.mouse_label.winfo_rooty() + self.mouse_label.winfo_height() + 6

        # geometry 只设置屏幕坐标，窗口尺寸由内部 Label 请求值决定。
        tooltip.geometry(f"+{x}+{y}")

        # ------------------------------- 绘制警告文本 -------------------------------

        tk.Label(
            # tooltip 是无标题栏警告窗口。
            tooltip,
            # text 是当前鼠标坐标越界说明。
            text=self.mouse_warning_text,
            # background 是错误提示深红底色。
            background="#991B1B",
            # foreground 是高对比白色文字。
            foreground=SURFACE,
            # justify="left" 让多行提示内部左对齐。
            justify="left",
            # wraplength 限制长提示的最大排版宽度。
            wraplength=360,
            # padx 是提示文字左右内边距。
            padx=10,
            # pady 是提示文字上下内边距。
            pady=7,
            # font 指定提示文字字体和字号。
            font=("Microsoft YaHei UI", 9),
        ).pack()

        # 保存引用，防止重复创建并供离开事件销毁。
        self.mouse_tooltip = tooltip

    def hide_mouse_warning_tooltip(
        self: GuiRecorderDesktopApp,
        _event: tk.Event | None = None,
    ) -> None:
        """关闭当前鼠标越界提示窗。"""

        # ------------------------------- 校验提示引用 -------------------------------

        # tooltip 不存在时保持幂等。
        if self.mouse_tooltip is None:
            return

        # ------------------------------- 销毁提示窗口 -------------------------------

        try:
            self.mouse_tooltip.destroy()
        except Exception:
            # 根窗口或 tooltip 已被 Tk 先行销毁时只需清除 Python 引用。
            pass

        # 无论 Tk 是否已销毁，都清除控制器引用。
        self.mouse_tooltip = None

    def render_keyboard(self: GuiRecorderDesktopApp, keys_down: set[str]) -> None:
        """按当前目标保持态绘制可点击键盘示意图。"""

        # ------------------------------- 判断是否需要重绘 -------------------------------

        # 键盘示意图按当前目标保持态和可见宽度绘制，稳定状态可直接复用旧 Canvas item。
        canvas = self.keyboard_canvas

        # 按控件真实宽度缩放键帽几何；虚构 280px 宽度会在最小窗口中裁掉右侧按键。
        canvas_width = max(1, canvas.winfo_width())

        # 回放多数帧的键盘保持态不变；宽度和有序按键集合都相同时直接复用现有 Canvas item。
        render_signature = (tuple(sorted(str(key) for key in keys_down)), canvas_width)
        if render_signature == self.keyboard_render_signature:
            return

        # ------------------------------- 重置并计算键帽几何 -------------------------------

        # 每个圆角键帽有多个 Canvas 图元。尺寸不变时只重画发生变化的键，
        # 同名的左右 Shift 共用一个 tag，先删旧的两个，再画新的两个。
        previous = self.keyboard_render_signature
        changed = None
        if previous is not None and previous[1] == canvas_width:
            changed = set(previous[0]) ^ keys_down
            for key in changed:
                canvas.delete(f"target_key_{key}")
        else:
            canvas.delete("all")

        # scale 只调整键帽几何。
        scale = self._inspector_visual_scale(canvas_width)

        # gap 是相邻键帽间距。
        gap = max(2, int(3 * scale))
        # The longest row plus the independent ↑ key needs just over 16 units.
        # Centre the capped keyboard when the inspector is dragged wider.
        pitch = max(13, min(int(19 * scale), int((canvas_width-6) / 16.35)))
        key_w = pitch - gap
        key_h = max(14, int(16 * scale))

        # radius 是键帽圆角。
        radius = max(4, int(4 * scale))

        # Keycap labels use pixel sizes so high DPI cannot push them over the sides.
        font_size = -max(9, int(10 * scale))

        # x0/y 是键盘首行起点。
        x0 = max(3, (canvas_width - int(16.35 * pitch)) // 2)
        y = max(4, int(4 * scale))

        target_height = 2*y + 6*key_h + 5*gap + int(2*scale)

        if canvas.winfo_pixels(canvas.cget("height")) != target_height:
            canvas.configure(height=target_height)

        def key_width(width_units: float) -> int:
            # ------------------------------- 换算逻辑键宽 -------------------------------

            # 逻辑键宽包含跨越多个单位时内部应占据的 gap。
            return int(key_w * width_units + gap * max(0, width_units - 1))

        def draw_key_px(label: str, key: str, x: int, y_pos: int, width: int) -> None:
            # ------------------------------- 解析键帽视觉状态 -------------------------------

            if changed is not None and key not in changed:
                return
            # 使用最终像素宽度绘制单个键帽，并为可编辑规范键绑定点击事件。
            is_active = key in keys_down

            # Tint rows by function, reserving solid colour for keys actually held.
            function = label.startswith("F") and label[1:].isdigit()
            special = len(label) > 1 or label in {"←", "↑", "↓", "→"}
            base, rim, ink = (
                ("#FFECE7", "#F5C5B8", "#AA4331") if label == "Esc" else
                ("#F1EDFC", "#DCD4F4", _VIOLET) if function else
                ("#E5F7F3", "#B4E2DA", _JADE) if special else
                ("#F4F7FE", "#D4DFF0", TEXT)
            )
            fill = _JADE if is_active else base
            outline = _JADE if is_active else rim
            text_fill = SURFACE if is_active else ink

            # 空 key 只作为视觉占位，不注册编辑 tag。
            tags = ("key", f"target_key_{key}") if key else ("key",)

            # ------------------------------- 绘制键帽和文字 -------------------------------

            self._draw_round_rect(
                # canvas 是键盘状态图的目标绘图面。
                canvas,
                # x1=x 是当前键帽左边缘。
                x,
                # y1=y_pos 是当前键帽上边缘。
                y_pos,
                # x2 是键帽左边缘加最终像素宽度。
                x + width,
                # y2 是键帽上边缘加统一键帽高度。
                y_pos + key_h,
                # radius 是按当前缩放比例计算的键帽圆角。
                radius,
                # fill 根据该键是否按下选择颜色。
                fill=fill,
                # outline 与当前按键状态配套。
                outline=outline,
                # tags 同时支持批量重绘和具体按键命中。
                tags=tags,
            )

            # 键帽标签在区域内居中。
            canvas.create_text(
                # x 位于当前键帽水平中心。
                x + width // 2,
                # y 位于当前键帽垂直中心。
                y_pos + key_h // 2,
                # text 是当前键帽显示名称。
                text="⌫" if label == "Backspace" else label,
                # fill 根据按键按下状态选择文字颜色。
                fill=text_fill,
                # font 随键盘示意图缩放比例选择字号。
                font=("Segoe UI", font_size),
                # tags 与键帽区域一致，文字同样可点击。
                tags=tags,
            )

            # ------------------------------- 绑定目标状态切换 -------------------------------

            # Read-only: key highlights are driven by the replay clock.

        def draw_key(
            label: str,
            key: str,
            x: int,
            y_pos: int,
            width_units: float = 1.0,
        ) -> int:
            # ------------------------------- 绘制逻辑宽度键帽 -------------------------------

            # 逻辑宽度转换为像素后绘制，并返回下一键的 x 起点。
            width = key_width(width_units)
            draw_key_px(
                # label 是键帽显示文字。
                label,
                # key 是可为空的规范训练按键名。
                key,
                # x 是键帽左边缘。
                x,
                # y_pos 是键帽上边缘。
                y_pos,
                # width 是逻辑单位换算后的最终像素宽度。
                width,
            )
            return x + width + gap

        # ------------------------------- 第一行：Esc 与功能键 -------------------------------

        # Esc 后额外留一个分组间距。
        x = x0
        x = (
            draw_key(
                # label 是键帽显示文字。
                "Esc",
                # key 是 Esc 的规范训练按键名。
                "KEY_ESC",
                # x 是当前行下一个键帽左边缘。
                x,
                # y 是当前功能键行上边缘。
                y,
                # width_units=1.25 让 Esc 略宽于标准字母键。
                1.25,
            )
            + gap
        )

        # F1-F12 使用标准单单位宽度。
        for i in range(1, 13):
            x = draw_key(f"F{i}", f"KEY_F{i}", x, y)

        # 推进到数字行。
        y += key_h + gap + int(2 * scale)

        # ------------------------------- 第二行：数字键 -------------------------------

        x = x0

        # Backspace 使用 2.45 个逻辑单位，其它数字/符号使用单单位。
        for label, key in [
            ("`", ""),
            *[(str(i), f"KEY_{i}") for i in range(1, 10)],
            ("0", "KEY_0"),
            ("-", ""),
            ("=", ""),
            ("Backspace", "KEY_BACKSPACE"),
        ]:
            x = draw_key(
                # label 是当前数字行键帽文字。
                label,
                # key 是可为空的规范训练按键名。
                key,
                # x 是当前行下一个键帽左边缘。
                x,
                # y 是数字行上边缘。
                y,
                # Backspace 使用 2.45 单位，其它按键使用标准宽度。
                2.45 if label == "Backspace" else 1.0,
            )

        # 推进到 QWERTY 行。
        y += key_h + gap

        # ------------------------------- 第三行：QWERTY -------------------------------

        x = x0
        x = draw_key(
            # label 是键帽显示文字。
            "Tab",
            # key 是 Tab 的规范训练按键名。
            "KEY_TAB",
            # x 是当前行首个键帽左边缘。
            x,
            # y 是 QWERTY 行上边缘。
            y,
            # width_units=1.5 模拟 Tab 的物理键宽。
            1.5,
        )

        # 十个字母键按物理布局顺序绘制。
        for letter in "QWERTYUIOP":
            x = draw_key(letter, f"KEY_{letter}", x, y)

        # 末尾符号键仅用于布局展示，不进入当前训练键集合。
        x = draw_key("[", "", x, y)
        x = draw_key("]", "", x, y)
        draw_key(
            # label 是反斜杠键帽文字。
            "\\",
            # 空 key 表示该视觉键不进入当前训练键集合。
            "",
            # x 是 QWERTY 行剩余位置左边缘。
            x,
            # y 是 QWERTY 行上边缘。
            y,
            # width_units=1.35 模拟行末符号键宽。
            1.35,
        )

        # 推进到 Home Row。
        y += key_h + gap

        # ------------------------------- 第四行：Home Row -------------------------------

        x = x0
        x = draw_key(
            # label 是键帽显示文字。
            "Caps",
            # key 是 Caps Lock 的规范训练按键名。
            "KEY_CAPSLOCK",
            # x 是 Home Row 首个键帽左边缘。
            x,
            # y 是 Home Row 上边缘。
            y,
            # width_units=1.75 模拟 Caps Lock 的物理键宽。
            1.75,
        )

        # A-L 字母键。
        for letter in "ASDFGHJKL":
            x = draw_key(letter, f"KEY_{letter}", x, y)

        # 行末符号和 Enter。
        x = draw_key(";", "", x, y)
        x = draw_key("'", "", x, y)
        draw_key(
            # label 是键帽显示文字。
            "Enter",
            # key 是 Enter 的规范训练按键名。
            "KEY_ENTER",
            # x 是 Home Row 剩余位置左边缘。
            x,
            # y 是 Home Row 上边缘。
            y,
            # width_units=1.9 模拟 Enter 的物理键宽。
            1.9,
        )

        # 推进到 Shift 行。
        y += key_h + gap

        # ------------------------------- 第五行：Shift 与底排字母 -------------------------------

        x = x0
        x = draw_key(
            # label 是键帽显示文字。
            "Shift",
            # key 是两侧 Shift 共用的规范训练按键名。
            "KEY_SHIFT",
            # x 是 Shift 行首个键帽左边缘。
            x,
            # y 是 Shift 行上边缘。
            y,
            # width_units=2.15 模拟左 Shift 的物理键宽。
            2.15,
        )

        # Z-M 字母键。
        for letter in "ZXCVBNM":
            x = draw_key(letter, f"KEY_{letter}", x, y)

        # 行末符号和右 Shift；两侧 Shift 映射同一规范键。
        x = draw_key(",", "", x, y)
        x = draw_key(".", "", x, y)
        x = draw_key("/", "", x, y)
        draw_key(
            # label 是键帽显示文字。
            "Shift",
            # key 与左 Shift 映射到同一规范训练按键名。
            "KEY_SHIFT",
            # x 是 Shift 行剩余位置左边缘。
            x,
            # y 是 Shift 行上边缘。
            y,
            # width_units=2.15 模拟右 Shift 的物理键宽。
            2.15,
        )

        # 推进到底部控制键行。
        y += key_h + gap

        # ------------------------------- 第六行：控制键、空格和方向键 -------------------------------

        x = x0
        x = draw_key(
            # label 是键帽显示文字。
            "Ctrl",
            # key 是 Ctrl 的规范训练按键名。
            "KEY_CTRL",
            # x 是控制键行首个键帽左边缘。
            x,
            # y 是控制键行上边缘。
            y,
            # width_units=1.35 模拟 Ctrl 的物理键宽。
            1.35,
        )
        x = draw_key(
            # label 是键帽显示文字。
            "Alt",
            # key 是 Alt 的规范训练按键名。
            "KEY_ALT",
            # x 是 Ctrl 后下一个键帽左边缘。
            x,
            # y 是控制键行上边缘。
            y,
            # width_units=1.35 模拟 Alt 的物理键宽。
            1.35,
        )

        # arrow_block_w 是三列方向键的总宽度。
        arrow_block_w = key_w * 3 + gap * 2

        # 方向键块尽量靠右，但不能覆盖 Ctrl/Alt 后的最小空格键宽度。
        arrow_x = max(
            x + key_width(3.0) + gap,
            canvas_width - arrow_block_w - x0,
        )

        # Space 填充控制键与方向键之间的可用区域。
        space_width = max(key_width(3.8), arrow_x - x - gap)
        draw_key_px(
            # label 是键帽显示文字。
            "Space",
            # key 是空格键的规范训练按键名。
            "KEY_SPACE",
            # x 是空格键左边缘。
            x,
            # y 是控制键行上边缘。
            y,
            # space_width 填满 Alt 与方向键块之间的可用区域。
            space_width,
        )

        # 上方向键位于三键底排中键上方。
        draw_key("↑", "KEY_UP", arrow_x + key_w + gap, y - key_h - gap)

        # 左、下、右构成方向键底排。
        draw_key("←", "KEY_LEFT", arrow_x, y)
        draw_key("↓", "KEY_DOWN", arrow_x + key_w + gap, y)
        draw_key("→", "KEY_RIGHT", arrow_x + (key_w + gap) * 2, y)

        # ------------------------------- 发布渲染签名 -------------------------------

        # 完整绘制结束后发布签名，异常中断时下一轮仍会重试。
        self.keyboard_render_signature = render_signature

    def update_time_label(self: GuiRecorderDesktopApp) -> None:
        """刷新播放器当前时间与会话总时长标签。"""

        # ------------------------------- 处理空时间轴 -------------------------------

        # 没有时间轴时显示稳定零值，不保留上一 session 的时间。
        if self.review_state is None or not self.review_state.steps:
            self.time_label.configure(text="00:00 / 00:00")
            return

        # ------------------------------- 读取当前与总时长 -------------------------------

        # current 是当前选中 Step 的会话时间戳。
        page = getattr(self.review_state, "history_page", None)
        current = int(self.review_state.steps[self.selected_step]["timestamp_ms"])

        # total 使用最后一个 Step 的时间戳表示录制总时长。
        total = int(self.review_state.steps[-1]["timestamp_ms"])
        if page:
            total = (page.end_us - page.start_us) // 1000
            current = max(0, min(total, current - page.start_us // 1000))

        # ------------------------------- 更新标签 -------------------------------

        # format_ms 把毫秒统一格式化为播放器使用的 mm:ss 文本。
        self.time_label.configure(text=f"{format_ms(current)} / {format_ms(total)}")

    def select_step(
        self: GuiRecorderDesktopApp,
        index: int,
        *,
        redraw_gallery: bool = True,
        clear_gallery_selection: bool | None = None,
        sync_gallery_view: bool = False,
    ) -> None:
        """选择一个真实 step，并按调用场景更新播放器和画廊。"""

        # ------------------------------- 校验并规范目标 Step -------------------------------

        # 没有有效时间轴时不能更新 selected_step 或触发图片解码。
        if self.review_state is None or not self.review_state.steps:
            return

        # 默认行为与 redraw_gallery 一致：显式画廊重绘通常来自普通单帧导航，需要清空多选。
        if clear_gallery_selection is None:
            clear_gallery_selection = redraw_gallery

        # previous_step 用于判断延迟画廊重绘是否确有状态变化。
        previous_step = self.selected_step
        if getattr(self, "playing", False) and self.playback_after_id is not None:
            # A manual seek during playback supersedes the previous clock and pending tick.
            self.pause_playback()
        panel = getattr(self, "window_review", None)
        if panel is not None and not getattr(self, "playing", False) and not getattr(panel, "_selecting", False):
            panel.reset_view()

        # 目标下标裁剪到真实时间轴范围。
        self.selected_step = review_nearest_step(self.review_state, int(index))

        # ------------------------------- 更新画廊选择与视口 -------------------------------

        if clear_gallery_selection:
            # 普通导航不保留批量标注卡片选择。
            self.gallery_selection.clear()

        if redraw_gallery and sync_gallery_view:
            # 同步重绘前先把视口移动到当前关键帧附近。
            self._sync_gallery_view_to_selected_step()

        # ------------------------------- 刷新当前帧工作区 -------------------------------

        # 播放器、进度、检查器、任务文本和时间标签统一由该入口刷新。
        self.render_selected_step(redraw_gallery=redraw_gallery)

        # ------------------------------- 延迟刷新虚拟化画廊 -------------------------------

        if not redraw_gallery and (
            previous_step != self.selected_step or sync_gallery_view
        ):
            # 高频播放/拖动路径合并画廊重绘，避免每帧重建可见 PhotoImage。
            self._schedule_gallery_render(sync_to_selected=sync_gallery_view)

    def _schedule_gallery_render(
        self: GuiRecorderDesktopApp,
        delay_ms: int = 140,
        *,
        sync_to_selected: bool = False,
    ) -> None:
        """合并连续画廊重绘请求，并保留是否需要同步当前帧。"""

        # ------------------------------- 合并同步视口请求 -------------------------------

        # 连续滚动/选帧只保留一个延迟重绘，并记住是否需要把视口同步到当前帧。
        if sync_to_selected:
            # 任一待合并请求要求同步时，最终回调都必须执行同步。
            self.gallery_render_sync_to_selected = True

        # ------------------------------- 取消旧定时器 -------------------------------

        if self.gallery_render_after_id is not None:
            try:
                self.root.after_cancel(self.gallery_render_after_id)
            except Exception:
                # Tk 已执行或销毁旧回调时继续注册新回调。
                pass

        # ------------------------------- 注册最终重绘 -------------------------------

        self.gallery_render_after_id = self.root.after(
            delay_ms,
            self._run_scheduled_gallery_render,
        )

    def _run_scheduled_gallery_render(self: GuiRecorderDesktopApp) -> None:
        """执行合并后的画廊重绘，并按需同步当前关键帧位置。"""

        # ------------------------------- 消费待执行状态 -------------------------------

        # 当前 after 已触发，冻结同步标记后执行一次最终状态绘制。
        self.gallery_render_after_id = None

        # 本地保存同步请求，避免 render_gallery 期间的新请求被本轮清除。
        sync_to_selected = self.gallery_render_sync_to_selected

        # 清空已消费标记，后续请求可以重新置 True。
        self.gallery_render_sync_to_selected = False

        # ------------------------------- 重绘画廊 -------------------------------

        # render_gallery 根据最终选择状态执行一次虚拟化绘制。
        self.render_gallery()

        # ------------------------------- 可选同步视口 -------------------------------

        # 调度期间若请求同步，则把当前关键帧滚动到可见区域。
        if sync_to_selected:
            self._sync_gallery_view_to_selected_step()

    def _sync_gallery_view_to_selected_step(self: GuiRecorderDesktopApp) -> None:
        """把当前关键帧滚动到画廊可见区域中央附近。"""

        # ------------------------------- 定位当前关键帧 -------------------------------

        # 只有当前帧本身属于画廊关键帧时才需要移动横向视口。
        if self.review_state is None or not _gallery_count(self):
            return

        # keyframe_index 是 selected_step 在稀疏关键帧序列中的精确位置。
        keyframe_index = _current_card(self)

        # 普通非关键帧播放不强制滚动画廊。
        if keyframe_index is None:
            return

        # ------------------------------- 计算目标视口左边界 -------------------------------

        # canvas 是带横向 scrollregion 的画廊画布。
        canvas = self.gallery_canvas

        # viewport_width 是当前可见宽度。
        viewport_width = max(1, int(canvas.winfo_width()))

        # 卡片宽度和间距必须与 render_gallery 保持一致。
        item_w = _CARD_WIDTH

        # item_x/item_center 是当前关键帧卡片在完整 scrollregion 中的位置。
        item_x = 10 + keyframe_index * _CARD_STRIDE
        item_center = item_x + item_w // 2

        # content_width 至少等于视口宽度，避免短画廊产生负滚动范围。
        content_width = max(
            viewport_width,
            20 + _gallery_count(self) * _CARD_STRIDE,
        )

        # max_left 是视口左边界能够达到的最大内容坐标。
        max_left = max(1, content_width - viewport_width)

        # target_left 尽量让目标卡片居中，并裁剪到合法滚动范围。
        target_left = max(0, min(item_center - viewport_width // 2, max_left))

        # ------------------------------- 应用 Canvas 滚动比例 -------------------------------

        # Tk expects a fraction of the entire scroll region, not of the
        # maximum offset. The latter hides the active card near the right.
        canvas.configure(scrollregion=(0, 0, content_width, 162))
        canvas.xview_moveto(target_left / content_width)
