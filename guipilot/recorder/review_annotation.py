"""审核页任务编排和截图时间范围监督。"""

from __future__ import annotations

from functools import wraps
import tkinter as tk
from tkinter import messagebox, simpledialog
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from .desktop_controller import GuiRecorderDesktopApp

from guipilot.capture import load_recording_session
from guipilot.task_hierarchy import task_history_starts

from .constants import TRAINING_MODE_EXCLUDE, TRAINING_MODE_INCLUDE
from .history_pages import step_bounds
from .review_metadata import (
    _join_notes,
    choose_task_color,
    normalize_task_ranges,
    task_heading,
    write_task_ranges,
)


def _review_edit_allowed(app, *, by_time=False) -> bool:
    """Reject before dialogs, in-memory changes or any filesystem writer."""
    state = getattr(app, "review_state", None)
    if state is None:
        return True  # Existing entry points retain their no-session behavior.
    panel = getattr(app, "window_review", None)
    if (getattr(app, "_closing", False) or getattr(app, "review_load_pending_dir", None) is not None
            or (panel and panel.busy)):
        status = getattr(app, "status", None)
        if status is not None:
            status.set("正在更新决策视图，暂不可编辑")
        return False
    from .review_steps import review_source_is_locked, review_step_is_read_only

    root = getattr(state, "session_dir", None)
    locked = bool(getattr(state, "read_only", False)) or (root is not None and review_source_is_locked(root))
    expected_versions = getattr(state, "source_versions", None)
    if not locked and root is not None and expected_versions is not None:
        from guipilot.decision_review import decision_review_source_versions
        try:
            unchanged = decision_review_source_versions(root) == expected_versions
        except OSError:
            unchanged = False
        if not unchanged:
            status = getattr(app, "status", None)
            if status is not None:
                status.set("素材已在外部改变，请重新载入决策视图后再编辑")
            return False
    if by_time and getattr(panel, "timeline", None):
        if locked:
            app.status.set("当前会话只读，不能设置监督范围")
        return not locked
    indices = [int(getattr(app, "selected_step", 0))]
    if getattr(panel, "timeline", None):
        return not locked and not review_step_is_read_only(state, indices[0])
    keyframes = getattr(app, "gallery_keyframes", ())
    for index in getattr(app, "gallery_selection", ()):
        if 0 <= int(index) < len(keyframes):
            indices.append(int(keyframes[int(index)]))
    blocked = locked or any(review_step_is_read_only(state, index) for index in indices)
    if blocked:
        status = getattr(app, "status", None)
        if status is not None:
            status.set("会话正在使用，只读浏览，未修改标注" if locked else "所选画面只读，不设置下一动作或标注")
    return not blocked


def _requires_review_edit(method):
    @wraps(method)
    def guarded(owner, *args, **kwargs):
        app = getattr(owner, "app", owner)
        if not _review_edit_allowed(app):
            return False
        return method(owner, *args, **kwargs)
    return guarded


def _annotation_key(app, raw_index: int | None = None) -> str:
    from .review_steps import review_annotation_step

    state = app.review_state
    panel = getattr(app, "window_review", None)
    if raw_index is None and panel and panel.training_image and panel.current:
        return str(panel.current.annotation_step)
    source = int(app.selected_step if raw_index is None else raw_index)
    mapped = review_annotation_step(state, source)
    return str(int(state.steps[mapped].get("step_index", mapped)))


def _task_boundary_step(app) -> int:
    panel = getattr(app, "window_review", None)
    if panel and panel.training_image and panel.current:
        return panel.current.annotation_step
    return app.selected_step


def _reload_canonical_review(app) -> bool:
    loader = getattr(app, "load_session", None)
    if getattr(app.review_state, "decision_projection", None) is not None and callable(loader):
        loader(preserve_step=True)
        return True
    return False


class ReviewAnnotationMixin:
    """为审核页提供任务、意图和训练有效性标注行为。"""

    def _draw_task_progress_track(
        self: GuiRecorderDesktopApp,
        canvas: tk.Canvas,
        left: int,
        right: int,
        y: int,
        *,
        width: int = 8,
        draw_boundaries: bool = False,
    ) -> None:
        """绘制任务颜色轨、训练排除纹理和可编辑任务边界。"""

        # ------------------------------- 绘制中性底轨 -------------------------------

        # 先画完整中性底轨，再叠加任务颜色、训练排除纹理和可选边界控制。
        canvas.create_line(
            # x1=left 是进度轨左端。
            left,
            # y1=y 是进度轨中心纵坐标。
            y,
            # x2=right 是进度轨右端。
            right,
            # y2=y 保持轨道水平。
            y,
            # fill 是尚无任务覆盖区域的中性底色。
            fill="#D5E9EB",
            # width 是调用方指定的轨道粗细。
            width=width,
            # capstyle="round" 让整个进度轨两端圆润。
            capstyle="round",
        )

        # 没有审核时间轴时保留底轨，不绘制任务或排除状态。
        if self.review_state is None or not self.review_state.steps:
            return

        # step_count 是进度轨映射使用的完整时间轴长度。
        origin, limit = step_bounds(self.review_state)
        step_count = limit - origin

        if step_count <= 0:
            return

        # ------------------------------- 映射任务区间 -------------------------------

        # track_width 至少为 1，避免窗口尚未完成布局时发生除零或反向宽度。
        track_width = max(1, right - left)

        # task_ranges 是已补齐空洞且互不重叠的派生任务区间。
        task_ranges = [task for task in self._task_ranges()
                       if task["start_step"] < limit and task["end_step"] > origin]

        for task in task_ranges:
            # start/end 裁剪到当前时间轴，并保持左闭右开范围。
            start = max(0, min(step_count, int(task["start_step"]) - origin))
            end = max(start, min(step_count, int(task["end_step"]) - origin))

            # 零长度或反向任务段不产生任何可见轨道。
            if end <= start:
                continue

            # x1/x2 把 step 比例投影到 Canvas 水平像素坐标。
            x1 = left + int(round(track_width * start / step_count))
            x2 = left + int(round(track_width * end / step_count))

            # 最后一段强制抵达 right，避免浮点舍入留下单像素空隙。
            if end == step_count:
                x2 = right

            # 极短任务至少绘制一个像素。
            if x2 <= x1:
                x2 = min(right, x1 + 1)

            # 缺失任务颜色时使用中性灰色。
            color = str(task.get("color") or "#CBD5E1")

            # 当前任务颜色覆盖对应底轨区间。
            canvas.create_line(
                # x1 是当前任务段映射后的左端。
                x1,
                # y1=y 与进度轨中心对齐。
                y,
                # x2 是当前任务段映射后的右端。
                x2,
                # y2=y 保持任务段水平。
                y,
                # fill 使用当前任务在 metadata 中的颜色。
                fill=color,
                # width 与底轨一致，完整覆盖对应区间。
                width=width,
                # capstyle="round" 保持首尾任务段端点圆润。
                capstyle="round",
            )

        # ------------------------------- 叠加训练状态与边界 -------------------------------

        # 排除训练区间使用斜纹覆盖，但保留底部任务颜色语义。
        self._draw_training_exclusion_progress_overlay(
            # canvas 是当前任务时间轴画布。
            canvas,
            # left 是进度轨可用区域的左边界。
            left,
            # right 是进度轨可用区域的右边界。
            right,
            # y 是进度轨中心线纵坐标。
            y,
            # width 是斜纹线宽，需要覆盖任务段原有描边。
            width=width + 2,
        )

        # 只有任务编辑进度条需要绘制可命中的内部边界控件。
        if draw_boundaries:
            self._draw_task_boundary_controls(
                # canvas 是接收边界线和命中区域的任务时间轴画布。
                canvas,
                # task_ranges 保存每个任务段的起止 Step。
                task_ranges,
                # left 是进度轨可用区域的左边界。
                left,
                # right 是进度轨可用区域的右边界。
                right,
                # y 是边界拖动柄的垂直中心。
                y,
                # step_count 是把 Step 下标换算为进度比例的分母。
                step_count=step_count,
            )

    def _draw_training_exclusion_progress_overlay(
        self: GuiRecorderDesktopApp,
        canvas: tk.Canvas,
        left: int,
        right: int,
        y: int,
        *,
        width: int,
    ) -> None:
        """在任务进度轨上绘制训练排除区间的斜纹覆盖。"""

        # ------------------------------- 准备时间轴映射 -------------------------------

        # 没有时间轴时不存在可映射到进度条的排除区间。
        if self.review_state is None or not self.review_state.steps:
            return

        # step_count 是所有区间端点的比例分母。
        origin, limit = step_bounds(self.review_state)
        step_count = limit - origin

        # track_width 是可绘制的水平像素跨度。
        track_width = max(1, right - left)

        # half 控制斜纹相对中心线的上下高度。
        half = max(4, width // 2)

        # ------------------------------- 绘制排除区间 -------------------------------

        # 排除区间在 session metadata 变化时预计算，滚动和播放重绘不再重复解析全部 segment。
        for start, end in self.review_training_exclusion_ranges:
            if start >= limit or end <= origin:
                continue
            start, end = max(start, origin) - origin, min(end, limit) - origin
            # x1 映射排除区间左边界。
            x1 = left + int(round(track_width * start / step_count))

            # 尾部区间强制抵达 right，其它区间按比例映射右开边界。
            x2 = (
                right
                if end >= step_count
                else left + int(round(track_width * end / step_count))
            )

            # 极短排除区间至少保留一个可见像素。
            if x2 <= x1:
                x2 = min(right, x1 + 1)

            # 灰色粗线先遮住任务色，建立排除区域底色。
            canvas.create_line(
                # x1 是排除区间映射后的左端。
                x1,
                # y1=y 与任务进度轨中心对齐。
                y,
                # x2 是排除区间映射后的右端。
                x2,
                # y2=y 保持排除底轨水平。
                y,
                # fill 是训练排除区间的中性底色。
                fill="#FDEAE1",
                # width 略宽于任务轨，以完整覆盖原任务颜色。
                width=width,
                # capstyle="butt" 避免相邻排除区间端点超出真实边界。
                capstyle="butt",
            )

            # stripe_step 是相邻斜纹起点间距。
            stripe_step = 9

            # stripe_len 是每条斜纹的水平投影长度。
            stripe_len = 7

            # 首条斜纹从区间左侧外开始，确保边缘也能被裁剪覆盖。
            sx = x1 - stripe_len

            while sx <= x2:
                # ax/bx 把斜纹裁剪到当前排除区间内。
                ax = max(x1, sx)
                bx = min(x2, sx + stripe_len)

                if bx > ax:
                    # 由左下到右上绘制一条黑色斜纹。
                    canvas.create_line(
                        # x1=ax 是裁剪后的斜纹左端。
                        ax,
                        # y1 位于进度轨中心下方。
                        y + half,
                        # x2=bx 是裁剪后的斜纹右端。
                        bx,
                        # y2 位于进度轨中心上方。
                        y - half,
                        # fill 是排除状态的高对比纹理色。
                        fill="#B04B39",
                        # width=1 保持斜纹细密且不遮住全部底色。
                        width=1,
                    )

                # 推进到下一条斜纹。
                sx += stripe_step

    def _draw_task_boundary_controls(
        self: GuiRecorderDesktopApp,
        canvas: tk.Canvas,
        task_ranges: Sequence[Mapping[str, Any]],
        left: int,
        right: int,
        y: int,
        *,
        step_count: int,
    ) -> None:
        """绘制内部任务边界，并登记进度条点击命中矩形。"""

        # ------------------------------- 校验边界可编辑性 -------------------------------

        # 少于两个 step 时没有合法的内部任务边界。
        if step_count <= 1:
            return

        # track_width 用于把 step 下标映射到进度轨像素。
        track_width = max(1, right - left)

        # ------------------------------- 绘制内部任务边界 -------------------------------

        # 首个任务从 step 0 开始，不属于可删除的内部边界，因此从第二段遍历。
        origin, _ = step_bounds(self.review_state)
        for task in task_ranges[1:]:
            # 边界下标被约束在 (0, step_count)。
            step_index = max(1, min(step_count - 1, int(task["start_step"]) - origin))

            # x 是任务边界在进度条中的水平位置。
            x = left + int(round(track_width * step_index / step_count))

            # 竖线显示边界主体。
            canvas.create_line(
                # x1=x 固定边界主体横坐标。
                x,
                # y1 位于进度轨中心上方 15 像素。
                y - 15,
                # x2=x 保持边界主体垂直。
                x,
                # y2 位于进度轨中心下方 15 像素。
                y + 15,
                # fill 是任务边界深色提示色。
                fill="#4C3C88",
                # width=2 保证边界在彩色进度轨上清晰可见。
                width=2,
            )

            # 顶部短横线增强边界的可拖拽视觉提示。
            canvas.create_line(
                # x1 位于边界中心左侧 5 像素。
                x - 5,
                # y1 与竖线顶端对齐。
                y - 15,
                # x2 位于边界中心右侧 5 像素。
                x + 5,
                # y2 与竖线顶端对齐，形成水平短柄。
                y - 15,
                # fill 与边界主体使用相同提示色。
                fill="#4C3C88",
                # width 与边界主体一致。
                width=2,
            )

            # 命中框比可见线更宽，便于鼠标准确点击。
            self.progress_boundary_hitboxes.append(
                (x - 8, y - 20, x + 8, y + 20, origin + step_index)
            )

    def _task_ranges(self: GuiRecorderDesktopApp) -> list[dict[str, Any]]:
        # 没有 session 时返回独立空列表，调用方可直接编辑。
        if self.review_state is None:
            return []

        # 编辑边界的调用方会修改返回对象，因此只复制任务数量级的小 dict，不暴露缓存本身。
        return [dict(task) for task in self.review_task_ranges]

    def _task_for_step(self: GuiRecorderDesktopApp, step_index: int) -> dict[str, Any]:
        # 高频画廊卡片查询直接遍历预计算 tuple，避免每张卡片重新排序和补齐任务范围。
        for task in self.review_task_ranges:
            if int(task["start_step"]) <= step_index < int(task["end_step"]):
                return task
        return {"color": "#CBD5E1", "user_instruction": ""}

    def refresh_review_range_cache(self: GuiRecorderDesktopApp) -> None:
        """在审核 session 元数据变化后重建任务和训练排除派生区间。"""

        # ------------------------------- 清理未载入状态 -------------------------------

        if self.review_state is None:
            # 卸载 session 时清空旧缓存，避免下一次载入前误用上一目录颜色或排除范围。
            self.review_task_ranges = ()
            self.review_training_exclusion_ranges = ()
            return

        # ------------------------------- 计算派生区间 -------------------------------

        # step_count 已经来自内存中的严格时间轴，不需要为了派生范围再次扫描 steps.jsonl。
        step_count = len(self.review_state.steps)

        # 任务区间会补齐空白范围并统一颜色/ID，供进度条、画廊和任务文本编辑共享。
        self.review_task_ranges = tuple(
            normalize_task_ranges(self.review_state.session, step_count)
        )

        # Draw selection bands from the same window projection as the
        # inspector. Raw step labels can refer to a different screenshot.
        review = getattr(self.review_state, "window_review", None)
        spans = []
        if review:
            for row in review.effective:
                if not row.context_only:
                    continue
                anchor = row.annotation_step
                if spans and anchor <= spans[-1][1]:
                    spans[-1] = (spans[-1][0], max(spans[-1][1], anchor + 1))
                else:
                    spans.append((anchor, anchor + 1))
        self.review_training_exclusion_ranges = tuple(spans)

    @_requires_review_edit
    def _commit_task_ranges(
        self: GuiRecorderDesktopApp,
        ranges: Sequence[Mapping[str, Any]],
        *,
        status: str,
    ) -> None:
        """原子保存任务区间，并按边界是否变化选择画廊刷新方式。"""

        # ------------------------------- 校验审核状态 -------------------------------

        # 所有任务边界和文本编辑最终都经过这个原子 metadata 提交入口。
        if self.review_state is None:
            return

        # ------------------------------- 保存旧边界签名 -------------------------------

        # 保存前记录左右边界；仅修改任务文字时无需重启整套画廊缓存构建。
        previous_boundaries = tuple(
            (int(task["start_step"]), int(task["end_step"]))
            for task in self.review_task_ranges
        )

        # ------------------------------- 阻止编辑未封口任务 -------------------------------

        # 崩溃恢复留下的 active task 仍属于可续录状态，标注页不能把它写成带固定 end_step 的矛盾区间。
        if any(
            isinstance(segment, Mapping) and str(segment.get("status", "")) == "active"
            for segment in self.review_state.session.get("task_segments", ())
        ):
            messagebox.showerror(
                "任务尚未封口",
                "当前录制包含未结束任务。请先使用相同任务继续录制并正常保存，再修改任务边界。",
            )
            return

        # ------------------------------- 提交任务元数据 -------------------------------

        panel = getattr(self, "window_review", None)
        if panel and panel.doc:
            panel.save_boundaries(ranges, status)
            return
        try:
            # write_task_ranges 基于磁盘最新 session 合并 task 字段并原子提交。
            write_task_ranges(self.review_state.session_dir, ranges)

            # 保存成功后只重读 session.json，同步 updated_at；长时间轴和图片缓存继续复用。
            self._reload_review_session_metadata()
        except Exception as exc:
            # 保存失败时保留当前已提交时间轴，不刷新派生缓存。
            messagebox.showerror("任务区间保存失败", str(exc))
            return

        if _reload_canonical_review(self):
            self.status.set(status + "；正在更新决策视图")
            return

        # ------------------------------- 选择画廊刷新范围 -------------------------------

        # task start/end 会改变强制关键帧集合；纯文本修改只需重绘现有卡片。
        current_boundaries = tuple(
            (int(task["start_step"]), int(task["end_step"]))
            for task in self.review_task_ranges
        )

        if current_boundaries != previous_boundaries:
            # 边界变化可能新增或删除画廊关键帧，需要重建关键帧索引。
            self.rebuild_gallery(preserve_selection=True)
        else:
            # 仅任务文字或颜色变化时复用现有关键帧和缩略图缓存。
            self.render_gallery()

        # ------------------------------- 刷新关联界面状态 -------------------------------

        # 进度条显示新的任务颜色和边界。
        self.render_progress()

        # 当前任务输入框同步 selected_step 所属任务说明。
        self.update_current_task_field()

        # 底部状态栏显示调用场景提供的成功信息。
        self.status.set(status)

    @_requires_review_edit
    def insert_task_boundary(self: GuiRecorderDesktopApp) -> None:
        """在当前选中帧处分割所属任务段。"""

        # ------------------------------- 校验插入位置 -------------------------------

        # 当前帧必须位于某个任务内部且不能是时间轴首尾。
        if self.review_state is None or not self.review_state.steps:
            return

        # boundary 是新右侧任务段的首个 step。
        boundary = _task_boundary_step(self)

        if boundary <= 0 or boundary >= len(self.review_state.steps):
            self.status.set("边界必须位于首尾之间")
            return

        # ------------------------------- 分割命中任务段 -------------------------------

        # ranges 是可安全原地编辑的任务段副本。
        ranges = self._task_ranges()

        # output 按原顺序收集分割后的任务段。
        output: list[dict[str, Any]] = []

        # changed 标记 boundary 是否严格落在某个任务内部。
        changed = False

        for task_index, task in enumerate(ranges):
            # start/end 是当前任务的左闭右开边界。
            start = int(task["start_step"])
            end = int(task["end_step"])

            if start < boundary < end:
                # left 保留原任务文本和颜色，只把末尾截到 boundary。
                left = {**task, "end_step": boundary}
                left.pop("ends_parent", None)  # The right half retains the scope end.

                # 新右段颜色避让原任务和后续相邻任务。
                avoid_colors = {str(task.get("color") or "")}

                if task_index + 1 < len(ranges):
                    avoid_colors.add(str(ranges[task_index + 1].get("color") or ""))

                # right 从 boundary 开始，清空任务文本和备注供人工重新标注。
                right = {
                    **task,
                    "task_id": "",
                    "start_step": boundary,
                    "user_instruction": "",
                    "notes": "",
                    "color": choose_task_color(
                        avoid=avoid_colors, preferred_index=len(output) + 1
                    ),
                }

                # 用左右两段替换原命中任务。
                right.pop("is_parent", None)
                output.extend([left, right])
                changed = True
            else:
                # 未命中任务保持不变。
                output.append(task)

        # ------------------------------- 提交分割结果 -------------------------------

        if not changed:
            self.status.set("当前帧已经是任务边界")
            return

        self._commit_task_ranges(output, status=f"任务边界已插入：帧 {boundary}")

    @_requires_review_edit
    def delete_task_boundary(self: GuiRecorderDesktopApp) -> None:
        """删除当前帧对应的内部任务边界并合并左右任务。"""

        # ------------------------------- 定位内部边界 -------------------------------

        # 删除边界会合并其左右两个任务段，并处理文本冲突。
        if self.review_state is None:
            return

        # boundary 必须等于某个非首任务的 start_step。
        boundary = _task_boundary_step(self)

        if boundary and boundary in task_history_starts(self.review_state.session):
            self.status.set("此处重置了历史，不能跨历史段合并任务")
            return
        # ranges 是当前规范任务段的可编辑副本。
        ranges = self._task_ranges()

        # index 是 boundary 右侧任务在 ranges 中的位置。
        index = next(
            (
                i
                for i, task in enumerate(ranges)
                if i > 0 and int(task["start_step"]) == boundary
            ),
            None,
        )

        if index is None:
            self.status.set("当前帧不是任务边界")
            return

        # ------------------------------- 合并左右任务内容 -------------------------------

        # left/right 是待合并边界两侧的相邻任务。
        left = ranges[index - 1]
        right = ranges[index]
        if left.get("ends_parent"):
            self.status.set("此处是长任务的结束边界，合并会改变下一段的角色")
            return
        if right.get("is_parent"):
            self.status.set("请先在任务编排中取消右段的长任务起点，再合并任务段")
            return

        # 两侧说明冲突时由用户选择保留内容。
        merged_text = self._merge_task_text(
            str(left.get("user_instruction", "")),
            str(right.get("user_instruction", "")),
        )

        # 返回 None 表示用户取消本次边界删除。
        if merged_text is None:
            return

        # merged 保留左侧任务身份和颜色，并扩展到右侧末尾。
        merged = {
            **left,
            "end_step": right["end_step"],
            "user_instruction": merged_text,
            "notes": _join_notes(
                str(left.get("notes", "")),
                str(right.get("notes", "")),
            ),
        }

        # ------------------------------- 提交合并结果 -------------------------------

        # 用 merged 替换左右两个相邻任务段。
        if right.get("ends_parent"):
            merged["ends_parent"] = True
        output = ranges[: index - 1] + [merged] + ranges[index + 1 :]

        self._commit_task_ranges(output, status=f"任务边界已删除：帧 {boundary}")

    def _merge_task_text(
        self: GuiRecorderDesktopApp,
        left: str,
        right: str,
    ) -> str | None:
        """合并两个任务说明；文本冲突时交由用户选择。"""

        # ------------------------------- 规范两侧文本 -------------------------------

        # 相同或单侧空文本可直接合并，不弹出冲突对话框。
        left = str(left).strip()
        right = str(right).strip()

        # 左侧为空或两侧相同时直接使用非空内容。
        if not left or left == right:
            return right or left

        # 只有右侧为空时保留左侧文本。
        if not right:
            return left

        # ------------------------------- 解决文本冲突 -------------------------------

        # 是/否分别保留左侧或右侧，取消进入手动合并输入。
        answer = messagebox.askyesnocancel(
            "任务说明冲突",
            "两个任务都有不同说明。\n是=保留左侧，否=保留右侧，取消=手动输入",
        )

        if answer is True:
            return left

        if answer is False:
            return right

        # 用户选择取消按钮时，提供带两侧原文的手动合并输入框。
        custom = simpledialog.askstring(
            "合并任务说明",
            "请输入合并后的任务说明",
            initialvalue=f"{left}；{right}",
        )

        # 手动输入框再次取消时中止整个边界删除操作。
        return None if custom is None else custom.strip()

    def update_current_task_field(self: GuiRecorderDesktopApp) -> None:
        # 决策图与标注锚点可能不同；显示的段号应与保存指令时使用的段号一致。
        screen = getattr(self.review_state, "screenshot_by_source", {}).get(self.selected_step) if self.review_state else None
        index = int(_annotation_key(self)) if self.review_state and self.review_state.steps else self.selected_step
        task = self._task_for_step(index)
        text = (screen.task_text if screen is not None and not getattr(self, "window_review", None)
                else str(task.get("user_instruction", "")))
        field = getattr(self, "review_task_field", None)
        if field is not None:
            # A redraw or a frame advance within the same task must not reset
            # the caret, undo stack, scroll position, or an unsaved edit.
            key = (getattr(self.review_state, "session_dir", None), task.get("task_id"),
                   task.get("start_step"), text)
            if getattr(self, "_review_task_key", None) != key:
                self._review_task_key = key
                editor = field.text
                state = editor.cget("state")
                editor.configure(state="normal")
                editor.replace("1.0", "end-1c", text)
                editor.mark_set("insert", "1.0")
                editor.yview_moveto(0)
                editor.edit_reset()
                editor.edit_modified(False)
                editor.configure(state=state)
        else:
            self.current_task_text.set(text)
        if hasattr(self, "review_task_heading"):
            doc = getattr(getattr(self, "window_review", None), "doc", None)
            task_id = task.get("task_id", "")
            # IDs stay stable when a boundary is removed; present the same
            # ordinal as the task-plan tree, even when there is an ID gap.
            number = doc.task_numbers.get(task_id) if doc else None
            title = task_heading(str(number) if number else task_id, text)
            if doc and number and text:
                role = doc.roles[task_id]
                if role.is_child:
                    title = f"任务段 {number}  ·  子任务意图"
                elif role.is_parent:
                    title = f"任务段 {number}  ·  长任务指令"
            self.review_task_heading.set(title)

    @_requires_review_edit
    def save_current_task_text(self: GuiRecorderDesktopApp) -> None:
        """保存当前选中帧所属任务段的说明文字。"""

        # ------------------------------- 定位当前任务段 -------------------------------

        # 只更新覆盖当前 selected_step 的任务段，其它边界保持不变。
        if self.review_state is None:
            return

        # ranges 是可修改任务副本。
        ranges = self._task_ranges()

        annotation_index = int(_annotation_key(self))
        for task in ranges:
            if int(task["start_step"]) <= annotation_index < int(task["end_step"]):
                # 输入框首尾空白不写入 session metadata。
                field = getattr(self, "review_task_field", None)
                task["user_instruction"] = field.value() if field is not None else self.current_task_text.get().strip()
                panel = getattr(self, "window_review", None)
                if panel and panel.doc:
                    panel.save_task_text(task, task["user_instruction"])
                    return
                break

        # ------------------------------- 提交文本修改 -------------------------------

        self._commit_task_ranges(ranges, status="当前任务说明已保存")

    def apply_gallery_training_exclude(self) -> None:
        return ReviewAnnotationMixin._apply_gallery_training_mode(self, TRAINING_MODE_EXCLUDE)

    def apply_gallery_training_include(self) -> None:
        return ReviewAnnotationMixin._apply_gallery_training_mode(self, TRAINING_MODE_INCLUDE)

    def _apply_gallery_training_mode(self, mode: str) -> None:
        if not _review_edit_allowed(self, by_time=True):
            return False
        panel = getattr(self, "window_review", None)
        if not panel or not panel.timeline or not self.gallery_selection:
            self.status.set("请先在下方画廊选择时间范围")
            return
        panel.paint_supervision(panel.timeline.selected_spans(self.gallery_selection), mode)

    def _gallery_selected_steps(self) -> list[int]:
        timeline = getattr(getattr(self, "window_review", None), "timeline", None)
        if timeline:
            return [timeline.cards[i].raw_step for i in sorted(self.gallery_selection)
                    if 0 <= i < len(timeline.cards) and timeline.cards[i].raw_step is not None]
        return [self.gallery_keyframes[i] for i in sorted(self.gallery_selection)
                if 0 <= i < len(self.gallery_keyframes)]

    def _reload_review_session_metadata(self: GuiRecorderDesktopApp) -> None:
        """重读 session.json，并保留已加载的步骤和图片缓存。"""

        # ------------------------------- 校验审核状态 -------------------------------

        # 只重读小型 session.json，并原地更新 dict；steps/stats/图片缓存继续复用。
        if self.review_state is None:
            return

        # ------------------------------- 原地替换元数据 -------------------------------

        # persisted_session 是磁盘上已经成功提交的最新会话元数据。
        persisted_session = load_recording_session(self.review_state.session_dir)

        # 原地更新让持有 session dict 引用的其它审核组件继续看到同一对象。
        self.review_state.session.clear()
        self.review_state.session.update(persisted_session)

        # ------------------------------- 重建派生区间 -------------------------------

        # task/training 派生区间与新 metadata 同步更新，后续画廊重绘不再重复全量解析。
        self.refresh_review_range_cache()
