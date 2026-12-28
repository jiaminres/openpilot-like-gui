"""审核会话载入、关键帧索引和画廊缓存构建。"""

from __future__ import annotations

import gc
import sys
import threading
import math
import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tkinter import messagebox
from typing import TYPE_CHECKING

from PIL import Image
from guipilot.config_defaults import resolve_gui_path

if TYPE_CHECKING:
    from .desktop_controller import GuiRecorderDesktopApp

from .review_metadata import training_action_space_from_session
from .recording_quality import check_alignment
from .decision_review_loader import load_canonical_review, review_cache_root
from guipilot.decision_review import decision_review_source_versions
from .review_steps import (
    DesktopReviewState,
    ReviewSessionLoadCancelled,
    gallery_cache_is_stale,
    gallery_keyframe_indices,
    input_down_step_indices,
    load_desktop_review_state,
    review_frame_indices,
    review_nearest_step,
)


_load_guard = threading.Lock()
_active_loads = 0


@contextmanager
def _responsive_review_load():
    """Yield to Tk during CPU-heavy parsing; avoid repeatedly walking all old rows.

    CPython's settings are process-wide. Scope them to the GUI's loader(s),
    leave young-generation GC enabled, and respect external changes on exit.
    """
    global _active_loads, _previous, _temporary
    with _load_guard:
        if not _active_loads:
            previous_interval, thresholds = _previous = (sys.getswitchinterval(), gc.get_threshold())
            interval = min(previous_interval, .0006)
            sys.setswitchinterval(interval)
            if sys.version_info < (3, 14) and thresholds[0] and thresholds[2]:
                gc.set_threshold(*thresholds[:2], max(800, thresholds[2]))
            _temporary = sys.getswitchinterval(), gc.get_threshold()
        _active_loads += 1
    try:
        yield
    finally:
        with _load_guard:
            _active_loads -= 1
            if not _active_loads:
                if sys.getswitchinterval() == _temporary[0]:
                    sys.setswitchinterval(_previous[0])
                if gc.get_threshold() == _temporary[1]:
                    gc.set_threshold(*_previous[1])


class ReviewLoadingMixin:
    """异步载入审核会话并构建可取消的画廊缩略图缓存。"""

    def load_session(
        self: GuiRecorderDesktopApp, *, preserve_step: bool = False, force: bool = False, deleted_page=None
    ) -> None:
        """异步载入当前目录中的审核会话，并合并快速目录切换请求。"""
        windows = getattr(self, "window_review", None)
        if windows and windows._saving:
            self.status.set("正在保存训练组标注，请稍后载入")
            return

        # ------------------------------- 阻止与 Step 写事务竞态 -------------------------------

        # 尚有 steps.jsonl 事务时禁止回读旧文件，否则界面会用旧内容覆盖刚完成的内存编辑。
        with self.steps_write_lock:
            # running 覆盖正在写盘，pending 覆盖尚未被 worker 消费的编辑。
            step_write_pending = self.steps_write_running or bool(
                self.pending_step_replacements
            )

        # 写事务结束前拒绝读取同一时间轴。
        if step_write_pending:
            self.status.set("录制标注仍在保存，请稍后再载入会话")
            return

        # ------------------------------- 固化目录请求 -------------------------------

        # requested_dir 在启动 worker 前固定，用户随后修改输入框不会改变当前任务的数据源。
        if not self.session_dir.get().strip():
            self.status.set("请选择录制目录后再载入")
            messagebox.showerror("目录不能为空", "请选择需要审核的录制目录。")
            return
        requested_dir = resolve_gui_path(self.session_dir.get())

        # 同一目录已经在解析时不再启动第二个磁盘扫描线程。
        if requested_dir == self.review_load_pending_dir and not force:
            self.status.set(f"会话正在载入 | 目录：{requested_dir}")
            return

        indicator = getattr(self, "review_load_progress", None)
        if indicator:
            if deleted_page is not None:
                indicator.show(0, "载入剩余素材", "正在读取新索引")
            else:
                indicator.start(_responsive_review_load())
            if self.review_state is None:
                self.player_canvas.delete("all")
        if getattr(self, "playing", False):
            self.pause_playback()
        if getattr(self, "gallery_drag_mode", None):
            self._end_gallery_drag()

        # 清除已经退出的 worker 引用，避免频繁切换目录时列表无限增长。
        self.review_load_threads = [
            thread for thread in self.review_load_threads if thread.is_alive()
        ]

        # 新请求先取消旧扫描；Pillow/文件系统当前调用返回后，旧 worker 会观察该事件并退出。
        if self.review_load_cancel_event is not None:
            # Event 只发出协作式取消，不强行中止 Python 线程。
            self.review_load_cancel_event.set()

        # 重复切换目录只保留一个待启动定时器。
        if self.review_load_restart_after_id is not None:
            try:
                # 取消尚未触发的旧重启回调。
                self.root.after_cancel(self.review_load_restart_after_id)
            except Exception:
                # after 已经触发或窗口销毁时句柄可能失效。
                pass

            # 清除句柄，后面可登记最新请求。
            self.review_load_restart_after_id = None

        # ------------------------------- 合并快速目录切换 -------------------------------

        if self.review_load_threads:
            # 立即使旧 worker 已排队的完成回调失效，不能让旧目录覆盖最新请求。
            self.review_load_generation += 1

            # pending_dir 始终保存最后一次用户确认的目录。
            self.review_load_pending_dir = requested_dir

            # preserve_step 同样以后一次请求为准。
            self.review_load_pending_preserve_step = bool(preserve_step)

            # 状态栏明确当前处于取消旧载入并等待切换阶段。
            self.status.set(f"正在切换会话 | 目录：{requested_dir}")

            # 由 Tk 主线程定时检查旧 worker 是否退出。
            self.review_load_restart_after_id = self.root.after(
                # 60ms 足够及时，同时避免忙轮询。
                60,
                # 回调只会启动最后一次请求。
                self._restart_session_load_after_previous,
            )
            return

        # ------------------------------- 启动唯一载入任务 -------------------------------

        # 每一代 worker 使用独立取消令牌。
        cancel_event = threading.Event()

        # 应用关闭和后续目录切换通过该引用通知当前 worker。
        self.review_load_cancel_event = cancel_event

        # preserve_step 只在原会话刷新时保留当前位置；普通载入从第 0 帧开始。
        previous_step = int(self.selected_step)

        # generation 每次请求递增，旧目录较晚完成时结果会被主线程丢弃。
        self.review_load_generation += 1

        # worker 固定本次 generation。
        generation = self.review_load_generation

        # pending_dir 同时承担同目录去重和快速切换恢复数据。
        self.review_load_pending_dir = requested_dir

        # 保存本次位置恢复策略。
        self.review_load_pending_preserve_step = bool(preserve_step)

        # 载入过程在底部状态栏可见。
        self.status.set(f"第 {deleted_page.number} 段已删除  ·  正在载入剩余素材" if deleted_page
                        else f"正在载入会话 | 目录：{requested_dir}")
        if windows:
            windows.pause()
            windows._cancel("_loading")
            windows._controls()
        refresh = getattr(self, "_refresh_review_edit_controls", None)
        if callable(refresh):
            refresh()

        panel = getattr(self, "quality_panel", None)
        run = panel.run if panel is not None and panel.directory == requested_dir else None
        width_var = getattr(self, "recording_prediction_window_ms", None)
        quality_width = int(width_var.get()) if width_var is not None else None
        previous_page = getattr(windows, "page", None)
        if windows and (getattr(windows, "_page_root", None) != requested_dir or windows._requested_window):
            previous_page = None
        snapshot = getattr(self, "review_state", None)
        if (force or snapshot is None or snapshot.session_dir != requested_dir or not snapshot.source_versions
                or not snapshot.decision_projection or not snapshot.window_review
                or snapshot.window_review.window_ms != quality_width or snapshot.history_page != previous_page):
            snapshot = None
        saved_timeline = windows.timeline if snapshot and windows and windows.doc is snapshot.window_review else None
        saved_pages = windows.pages if saved_timeline else None

        def progress(step, heading, note):
            def update():
                if generation == self.review_load_generation and not self._closing and self.review_load_pending_dir:
                    indicator.show(step, heading, note)
            if indicator and not cancel_event.is_set():
                self._post_ui_callback(update)

        def worker() -> None:
            # ------------------------------- 初始化后台载入结果 -------------------------------

            # worker 只做恢复文件和时间轴磁盘读取，不访问 Tk widget 或变量。
            recovered_pending_edits = False
            state: DesktopReviewState | None = None
            pages = timeline = None
            error_message = ""

            # ------------------------------- 恢复并解析会话 -------------------------------

            try:
                # 线程真正获得运行时间前可能已经发生目录切换或关闭；先检查取消状态。
                if cancel_event.is_set():
                    return

                # Only roll back a confirmed, interrupted file swap. Never
                # replay pending per-step changes merely because a user browses.
                from guipilot.capture.history_transaction import recover_interrupted_edit
                recovered_pending_edits = recover_interrupted_edit(requested_dir)
                if not recovered_pending_edits and snapshot and saved_timeline:
                    from .review_steps import review_source_is_locked
                    if (decision_review_source_versions(requested_dir) == snapshot.source_versions
                            and review_source_is_locked(requested_dir) == snapshot.read_only
                            and snapshot.alignment and snapshot.alignment.run == run):
                        progress(98, "复用已载入的素材", "截图、输入和标注版本一致")
                        self._post_ui_callback(lambda: self._finish_session_load(
                            generation=generation, requested_dir=requested_dir, state=snapshot,
                            recovered_pending_edits=False, preserve_step=preserve_step,
                            previous_step=previous_step, error_message="", timeline=saved_timeline,
                            pages=saved_pages))
                        return
                # A cold projection runs in a separate CPU process. Overlap
                # its startup and parsing with the two read-only log passes.
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="review-index") as pool:
                    index_percent = 0

                    def index_progress(value):
                        nonlocal index_percent
                        index_percent = value

                    index = pool.submit(load_canonical_review, requested_dir, cancel_event=cancel_event,
                                        progress=index_progress)
                    state = load_desktop_review_state(
                        requested_dir, cancel_event=cancel_event, allow_locked_read=True,
                        progress=lambda step, note: progress(step, "载入录制素材", note),
                    )
                    doc = None
                    if quality_width is not None:
                        from .window_review import load_window_review
                        from .recording_quality import training_pictures
                        def groups(done, total, count):
                            if cancel_event.is_set():
                                raise ReviewSessionLoadCancelled()
                            progress(35 + 34 * done/max(total, 1), "构建训练操作组",
                                     f"{quality_width} ms 窗口 · 已整理 {count:,} 组")
                        progress(35, "构建训练操作组", f"按 {quality_width} ms 合并密集操作")
                        doc = load_window_review(requested_dir, quality_width, state=state, progress=groups)
                    if cancel_event.is_set():
                        return
                    while not index.done():
                        progress(70 + .19*index_percent, "核对操作与画面",
                                 "正在建立决策索引" if index_percent < 68 else "正在校验决策索引")
                        if cancel_event.wait(.08):
                            return
                    projection = index.result()
                progress(89, "核对操作与画面", f"已获取 {len(projection.decisions):,} 个决策")
                if decision_review_source_versions(requested_dir) != state.source_versions:
                    raise RuntimeError("素材在载入期间发生变化，请重新载入")
                alignment = check_alignment(state, projection, run)
                if doc is not None:
                    alignment = replace(alignment, training=training_pictures(
                        doc.effective, quality_width, first_step=alignment.run.first_step if alignment.run else 0))
                if decision_review_source_versions(requested_dir) != state.source_versions:
                    raise RuntimeError("素材在构建训练组时发生变化，请重新载入")
                progress(94, "准备画廊", "正在整理历史段和缩略图索引")
                from .history_pages import history_pages
                from .review_timeline import ReviewTimeline
                pages = history_pages(state.session, state.steps, state.input_events)
                state = replace(state, decision_projection=projection, alignment=alignment, window_review=doc,
                                history_page=previous_page if previous_page in pages else None)
                timeline = ReviewTimeline(state, doc.rows) if doc else None
                progress(99, "准备画廊", "正在显示首屏")
            except ReviewSessionLoadCancelled:
                # 被新请求替代属于正常控制流，不向主线程排队错误弹窗。
                return
            except Exception as exc:
                # 异常文本交由主线程显示，后台线程不能调用 Tk messagebox。
                error_message = str(exc)

            # 载入完成后若已被替代，同样不发布整份过期 state 到回调队列。
            if cancel_event.is_set():
                return

            # ------------------------------- 发布主线程完成回调 -------------------------------

            # 所有 Tk 状态变更都经线程安全回调队列回到主线程。
            self._post_ui_callback(
                lambda: self._finish_session_load(
                    # generation 标识本次加载请求，过期 worker 结果会被丢弃。
                    generation=generation,
                    # requested_dir 是本次加载绑定的会话目录。
                    requested_dir=requested_dir,
                    # state 是成功解析的不可变审核状态，失败时为 None。
                    state=state,
                    # recovered_pending_edits 标记是否应用了关闭前恢复文件。
                    recovered_pending_edits=recovered_pending_edits,
                    # preserve_step 决定重载后是否尽量保留当前帧位置。
                    preserve_step=preserve_step,
                    # previous_step 是重载前选中的 Step 下标。
                    previous_step=previous_step,
                    # error_message 保存后台线程捕获的失败文本。
                    error_message=error_message,
                    timeline=timeline,
                    pages=pages,
                    deleted_page=deleted_page,
                )
            )

        # daemon 避免无法取消的网络盘/系统 I/O 在进程退出时永久阻塞 Python。
        load_thread = threading.Thread(
            # worker 执行全部阻塞磁盘读取。
            target=worker,
            # generation 进入线程名，便于调试过期任务。
            name=f"review-session-loader-{generation}",
            # 无法取消的底层 I/O 不应阻塞解释器退出。
            daemon=True,
        )

        # 保留引用，快速切换和关闭窗口需要判断线程是否仍存活。
        self.review_load_threads.append(load_thread)

        try:
            # start 成功后由主线程完成回调清理 pending 状态。
            load_thread.start()
        except Exception as exc:
            # 启动失败必须回滚 pending 状态，允许用户修复后立即重试。
            self.review_load_threads.remove(load_thread)

            # 仅当失败任务仍是最新代次时才清除共享请求状态。
            if generation == self.review_load_generation:
                self.review_load_pending_dir = None
                self.review_load_cancel_event = None

            # 同步状态和模态错误提示。
            reason = (f"第 {deleted_page.number} 段已永久删除，重新载入失败" if deleted_page
                      else "会话载入线程启动失败")
            self.status.set(reason)
            if indicator:
                indicator.stop()
            messagebox.showerror("载入失败", f"{reason}。\n{exc}")

    def _restart_session_load_after_previous(self: GuiRecorderDesktopApp) -> None:
        """等待被取消的旧会话载入线程退出，再启动最后一次目录请求。"""

        # ------------------------------- 回收旧定时器与线程 -------------------------------

        # 当前 after 已触发，先清空 ID；旧线程未退出时只登记唯一下一轮。
        self.review_load_restart_after_id = None

        # 删除已结束线程引用，使其 worker 闭包和临时解析对象可以回收。
        self.review_load_threads = [
            thread for thread in self.review_load_threads if thread.is_alive()
        ]

        # 窗口正在完成关闭时不再启动新的磁盘扫描；取消关闭路径会显式重新登记本回调。
        if self._closing:
            return
        refresh = getattr(self, "_refresh_review_edit_controls", None)
        if callable(refresh):
            refresh()

        # ------------------------------- 等待旧 Worker 退出 -------------------------------

        if self.review_load_threads:
            # Pillow 或文件系统调用尚未返回时继续使用同一条 Tk 轮询链。
            self.review_load_restart_after_id = self.root.after(
                60,
                self._restart_session_load_after_previous,
            )
            return

        # ------------------------------- 读取最后一次用户请求 -------------------------------

        # pending_dir/preserve_step 始终代表快速切换期间最后一次用户请求。
        requested_dir = self.review_load_pending_dir
        preserve_step = bool(self.review_load_pending_preserve_step)

        if requested_dir is None:
            return

        # ------------------------------- 丢弃输入框已变更请求 -------------------------------

        # 用户只修改输入框但未再次点击载入时，不应隐式扫描一个从未确认的新目录。
        current_requested_dir = resolve_gui_path(self.session_dir.get())

        if current_requested_dir != requested_dir:
            # 清空 pending 标记，让下一次显式载入从新目录开始。
            self.review_load_pending_dir = None
            self.review_load_pending_preserve_step = False
            self.review_load_cancel_event = None
            self.status.set("会话目录已变更，已取消过期载入请求")
            if getattr(self, "review_load_progress", None):
                self.review_load_progress.stop()
            return

        # ------------------------------- 启动最新载入请求 -------------------------------

        # 清除去重标记后复用正常载入入口；入口会重新执行待写事务校验并创建唯一 worker。
        self.review_load_pending_dir = None
        self.review_load_cancel_event = None
        self.load_session(preserve_step=preserve_step)

    def _resume_session_load_after_cancelled_close(self: GuiRecorderDesktopApp) -> None:
        """用户取消关闭窗口后，恢复先前被停止的会话载入请求。"""

        # ------------------------------- 校验待恢复请求 -------------------------------

        # 没有正在解析或等待重启的目录时无需恢复任何任务。
        if self.review_load_pending_dir is None:
            return

        # ------------------------------- 取消旧重启定时器 -------------------------------

        if self.review_load_restart_after_id is not None:
            try:
                # 取消关闭期间可能遗留的旧恢复回调。
                self.root.after_cancel(self.review_load_restart_after_id)
            except Exception:
                # 回调已触发或 Tk 已移除时可直接覆盖句柄。
                pass

        # ------------------------------- 登记统一恢复轮询 -------------------------------

        # 旧 worker 已收到 close cancellation；统一由重启回调等待其退出并恢复最后一次请求。
        self.review_load_restart_after_id = self.root.after(
            # 短周期等待被取消的 worker 自然退出。
            60,
            # 统一入口会重新校验目录与 pending 请求。
            self._restart_session_load_after_previous,
        )

    def _finish_session_load(
        self: GuiRecorderDesktopApp,
        *,
        generation: int,
        requested_dir: Path,
        state: DesktopReviewState | None,
        recovered_pending_edits: bool,
        preserve_step: bool,
        previous_step: int,
        error_message: str,
        timeline=None,
        pages=None,
        deleted_page=None,
    ) -> None:
        """在 Tk 主线程提交会话载入结果并重建可见审核状态。"""

        # ------------------------------- 校验结果代次 -------------------------------

        # 旧 generation 的结果不能覆盖用户后来选择的新目录。
        if generation != self.review_load_generation:
            return
        reused = state is not None and state is self.review_state
        indicator = getattr(self, "review_load_progress", None)
        if indicator and (self._closing or state is None or error_message):
            indicator.stop()

        # ------------------------------- 释放当前请求状态 -------------------------------

        # 当前请求已经完成，无论成功失败都解除目录去重标记。
        self.review_load_pending_dir = None

        # 清除本次保留位置策略。
        self.review_load_pending_preserve_step = False

        # worker 已完成，不再需要取消令牌。
        self.review_load_cancel_event = None

        # 窗口关闭流程开始后不再创建 PhotoImage、弹窗或重建画廊。
        if self._closing:
            return

        # 用户只修改了目录输入框但尚未再次点击载入时，也不能展示旧请求结果。
        current_requested_dir = resolve_gui_path(self.session_dir.get())
        if current_requested_dir != requested_dir or state is None or error_message:
            refresh = getattr(self, "_refresh_review_edit_controls", None)
            if callable(refresh):
                refresh()
            if getattr(self, "window_review", None):
                self.window_review._controls()

        # 输入框已经指向其它目录时丢弃旧结果。
        if current_requested_dir != requested_dir:
            if indicator:
                indicator.stop()
            self.status.set("会话目录已变更，已忽略过期载入结果")
            return

        # ------------------------------- 处理载入失败 -------------------------------

        if error_message:
            # 载入失败保留当前已打开会话，避免空白状态覆盖仍可工作的审核界面。
            if deleted_page:
                if getattr(self, "window_review", None):
                    self.window_review._empty("已永久删除 · 请重新载入剩余素材")
                error_message = f"第 {deleted_page.number} 段已永久删除，但重新载入剩余素材失败。\n{error_message}"
            self.status.set("删除已完成，重新载入失败" if deleted_page else "会话载入失败")
            messagebox.showerror("载入失败", error_message)
            return

        if state is None:
            # 防御 worker 未返回结果且未记录异常的不可达状态。
            self.status.set("会话载入失败")
            messagebox.showerror("载入失败", "会话载入任务没有返回审核状态")
            return

        # ------------------------------- 提交新审核状态 -------------------------------

        # 训练释放锁后，刷新同一份素材可继续处理只读期间圈出的范围。
        # 目录、素材版本、页面或合并口径改变时，旧索引不能用于新时间轴。
        previous = self.review_state
        windows = getattr(self, "window_review", None)
        keep_selection = (
            preserve_step and previous and windows and windows.timeline and timeline
            and previous.session_dir == state.session_dir and previous.history_page == state.history_page
            and state.source_versions and state.source_versions == previous.source_versions
            and windows.doc and state.window_review and windows.doc.window_ms == state.window_review.window_ms
        )
        selected = set(self.gallery_selection) if keep_selection else set()
        if selected and windows.timeline.cards != timeline.cards:
            selected.clear()
        # A prediction-only card may not be the original picture of the
        # nearest raw input. Restore its group as well as its selection.
        selected_group = windows.index if selected and windows.training_image else None
        if getattr(self, "gallery_drag_mode", None):
            self._end_gallery_drag()
        # review_state 成为标注、播放器和画廊的统一只读会话快照。
        self.review_state = state

        # 标记本次是否恢复了异常退出遗留编辑。
        self.review_recovered_pending_edits = bool(recovered_pending_edits)

        # 时间轴只在载入时完整扫描一次；后续上一/下一按下帧导航不再逐帧比较保持态。
        self.review_input_down_steps = (tuple(item.source_step for item in state.decision_projection.decisions)
            if state.decision_projection is not None else input_down_step_indices(state.steps, input_events=state.input_events))

        # 新载入快照的版本成为该 session 后续逐帧编辑的乐观并发基线。
        with self.steps_write_lock:
            # 后续异步 patch 必须从该精确文件版本开始。
            self.review_steps_file_versions[state.session_dir] = (
                state.steps_file_version
            )

        # 任务和监督时间范围从新 session 元数据重建。
        self.refresh_review_range_cache()

        # ------------------------------- 恢复选择与图像缓存 -------------------------------

        # 同目录刷新时尽量保留原选中帧。
        if preserve_step and state.steps:
            self.selected_step = review_nearest_step(state, previous_step)
        else:
            # Open on the first action for alignment review. A separate
            # opening observation remains reachable by moving one card left.
            self.selected_step = next(iter(state.decision_by_source),
                                      state.navigation_steps[0] if state.navigation_steps else 0)

        # 新时间轴不继承旧画廊多选下标。
        self.gallery_selection.clear()
        if getattr(self, "quality_panel", None) is not None:
            self.quality_panel.publish(state)

        # PhotoImage 绑定旧 session 帧，必须全部释放。
        self.player_photo_cache.clear()

        # 新图片尺寸尚未根据播放器 Canvas 计算。
        self.player_render_size = None

        # 取消旧 session 的邻帧预载回调。
        if self.player_preload_after_id is not None:
            try:
                self.root.after_cancel(self.player_preload_after_id)
            except Exception:
                # after 已触发或窗口正在销毁时无需额外处理。
                pass

            # 清除句柄，允许新会话重新登记。
            self.player_preload_after_id = None

        # ------------------------------- 同步动作空间 -------------------------------

        # session.json 中的动作空间覆盖训练页暂存选择。
        self.training_action_space.set(
            training_action_space_from_session(state.session)
        )

        # 刷新绝对/相对动作空间按钮样式。
        self.render_training_action_space_buttons()
        if state.decision_projection is not None:
            for name in ("absolute_action_space_button", "relative_action_space_button"):
                button = getattr(self, name, None)
                if button is not None:
                    button.configure(state="disabled")

        # ------------------------------- 只渲染当前可见标注页 -------------------------------
        if windows is not None:
            windows.attach(state, timeline=timeline, pages=pages)
        if selected and windows.timeline is timeline:
            self.gallery_selection = selected
            if selected_group is not None and selected_group in windows.visible_groups:
                windows._pin_group(selected_group)
                self.selected_step = windows._pin[0]
                windows.sync()
        if self.current_page == "review":
            # 当前页面可见，立即消费待渲染标志。
            self.review_render_pending = False

            # 允许画廊和播放器创建 PhotoImage。
            self.review_visuals_suspended = False

            # 重建关键帧索引并启动缩略图缓存。
            if reused:
                self._sync_gallery_view_to_selected_step()
                self.render_gallery()
            else:
                self.rebuild_gallery(preserve_selection=bool(self.gallery_selection))
                if self.gallery_selection:
                    self._sync_gallery_view_to_selected_step()

            # 播放器先绘制当前帧，画廊由 rebuild_gallery 单独绘制。
            self.render_selected_step(redraw_gallery=False)

            # 恢复提示只在实际恢复 sidecar 时追加。
            recovery_text = " | 已处理上次中断的历史段操作" if recovered_pending_edits else ""

            # 状态栏汇总目录和帧数。
            self.status.set(
                f"决策视图已载入 | 目录：{state.session_dir} | 决策：{len(state.decision_by_source)}"
                f" | 关键画面：{len(review_frame_indices(state))}"
                + (" | 素材正在使用，只读浏览" if state.read_only else "")
                + recovery_text
            )
        else:
            # 载入期间切到其它页面时只保留纯 Python 状态，进入标注页后再构建可视资源。
            self.review_render_pending = True

            # 后台读取已经完成，不能让全局状态栏长期停留在“正在载入”；图片资源仍延迟到进入标注页后创建。
            recovery_text = " | 已处理上次中断的历史段操作" if recovered_pending_edits else ""

            # 告知用户数据已就绪但视觉资源尚未构造。
            self.status.set(
                f"决策视图已载入 | 决策：{len(state.decision_by_source)}"
                f" | 关键画面：{len(review_frame_indices(state))}"
                + (" | 素材正在使用，只读浏览" if state.read_only else "")
                + f" | 切换到标注页查看{recovery_text}"
            )

        if indicator:
            indicator.finish()
        if deleted_page:
            messagebox.showinfo("历史段已删除", f"第 {deleted_page.number} 段已从磁盘永久删除。",
                                detail=f"已移除 {deleted_page.frames:,} 张原图和 {deleted_page.events:,} 条输入记录。",
                                parent=self.root)

    def rebuild_gallery(
        self: GuiRecorderDesktopApp, *, preserve_selection: bool = False
    ) -> None:
        """重算关键帧索引，清空视觉缓存并启动新的缩略图构建任务。"""

        # ------------------------------- 校验审核状态 -------------------------------

        # 没有审核状态时不存在可抽取关键帧或生成缩略图的时间轴。
        if self.review_state is None:
            return

        # ------------------------------- 保存可恢复选择 -------------------------------

        # 语义元数据更新时按真实 step 保存选择，关键帧列表重排后仍可恢复相同帧。
        timeline = getattr(getattr(self, "window_review", None), "timeline", None)
        selected_steps = set(self._gallery_selected_steps()) if preserve_selection and not timeline else set()

        # ------------------------------- 规范关键帧周期 -------------------------------

        try:
            interval_s = float(self.keyframe_interval_s.get())
            if not math.isfinite(interval_s) or not math.isfinite(interval_s * 1000.0):
                raise ValueError("keyframe interval must be finite")
            interval_s = max(1.0, interval_s)
        except (TypeError, ValueError, OverflowError):
            # 非法输入恢复界面默认值 10 秒。
            interval_s = 10.0
            self.keyframe_interval_s.set("10")

        # gallery_keyframe_indices 接收毫秒周期。
        interval_ms = int(interval_s * 1000)

        # ------------------------------- 重算语义关键帧 -------------------------------

        # 正常视图只用canonical锚点。周期索引仅保留给旧fixture/独立诊断。
        self.gallery_keyframes = (list(review_frame_indices(self.review_state))
            if self.review_state.decision_projection is not None else gallery_keyframe_indices(
            self.review_state.steps,
            self.review_state.session,
            interval_ms=interval_ms,
            input_events=self.review_state.input_events,
        ))

        # ------------------------------- 恢复选择并清理缓存 -------------------------------

        # 默认手工重建/切换 session 清空选择；语义刷新则把仍存在的 step 映射回新列表下标。
        if not (preserve_selection and timeline):
            self.gallery_selection = {
                keyframe_index
                for keyframe_index, step_index in enumerate(self.gallery_keyframes)
                if step_index in selected_steps
            }

        # 新关键帧布局不能沿用旧 PhotoImage LRU。
        self.gallery_photo_cache.clear()

        # cache_paths 与 worker 写入共享同一把锁，切换 session 时不能无锁替换 dict。
        with self.gallery_cache_lock:
            self.gallery_cache_paths = {}

        # ------------------------------- 取消旧延迟重绘 -------------------------------

        if self.gallery_render_after_id is not None:
            try:
                self.root.after_cancel(self.gallery_render_after_id)
            except Exception:
                # 已执行回调无需额外处理。
                pass
            self.gallery_render_after_id = None

        # ------------------------------- 重启缓存并绘制骨架 -------------------------------

        # 缩略图在后台生成。
        self._start_gallery_cache_build()

        # 立即绘制骨架和现有缓存，避免等待首轮 poll。
        self.render_gallery()

    def _start_gallery_cache_build(self: GuiRecorderDesktopApp) -> None:
        """启动唯一可取消缩略图 Worker，并由 generation 隔离旧任务。"""

        # ------------------------------- 校验审核数据 -------------------------------

        # 没有已载入 session 时不存在可生成缩略图的数据源。
        if self.review_state is None:
            return

        # ------------------------------- 取消旧重启与构建任务 -------------------------------

        # 重复重建只保留最新一次待启动请求，不能积累多个 Tk 定时器。
        if self.gallery_cache_restart_after_id is not None:
            try:
                # 取消尚未触发的旧重启回调。
                self.root.after_cancel(self.gallery_cache_restart_after_id)
            except Exception:
                # 回调已触发或窗口销毁时句柄可能失效。
                pass

            # 清除句柄供最新请求使用。
            self.gallery_cache_restart_after_id = None

        # 取消上一个 session/间隔的缓存线程；旧 worker 后续不能再发布路径。
        if self.gallery_cache_cancel_event is not None:
            # Event 让旧 worker 在下一次解码/发布边界协作退出。
            self.gallery_cache_cancel_event.set()

        # 清除已经结束的旧 worker 引用；仍存活的线程继续保留到其观察 cancellation 后退出。
        self.gallery_cache_threads = [
            thread for thread in self.gallery_cache_threads if thread.is_alive()
        ]

        if self.gallery_cache_poll_after_id is not None:
            try:
                # 取消旧 generation 的进度轮询。
                self.root.after_cancel(self.gallery_cache_poll_after_id)
            except Exception:
                # 已触发回调无需再次取消。
                pass

            # 清除句柄，后续只登记当前 generation。
            self.gallery_cache_poll_after_id = None

        # ------------------------------- 合并快速重复重建 -------------------------------

        # Pillow 当前解码不能安全中断；旧线程仍存活时由单个 Tk 定时器轮询退出，不再创建等待线程链。
        if self.gallery_cache_threads:
            with self.gallery_cache_lock:
                # 递增 generation 立即使旧 worker 的发布失效，即使其刚好越过 cancellation 检查也不会写入新状态。
                self.gallery_cache_generation += 1

                # 新任务尚未真正启动。
                self.gallery_cache_building = False

                # 状态栏说明当前在等待旧解码结束。
                self.gallery_cache_message = "正在切换画廊缓存"

            # 单一 after 链等待旧 worker 退出。
            self.gallery_cache_restart_after_id = self.root.after(
                60,
                self._restart_gallery_cache_after_previous,
            )
            return

        # ------------------------------- 固化本轮缓存输入 -------------------------------

        # 本轮独立 cancellation token 会被 worker 在解码前和发布前同时检查。
        cancel_event = threading.Event()

        # 应用关闭或下一次 rebuild 通过该引用取消本轮。
        self.gallery_cache_cancel_event = cancel_event

        # keyframes 使用副本，后台线程不读取可变界面列表。
        keyframes = list(self.gallery_keyframes)

        # session_dir 固定源图和缩略图根目录。
        session_dir = self.review_state.session_dir

        # steps 是本轮不可变会话快照中的时间轴。
        steps = self.review_state.steps

        # 缩略图内容只由源帧决定，与抽帧间隔无关；所有间隔复用同一缓存，避免磁盘目录持续膨胀。
        # Removing a history can reuse an index for an older image. File
        # modification time alone cannot distinguish that from a cache hit.
        source_key = hashlib.sha256(str((session_dir.resolve(), self.review_state.steps_file_version))
                                    .encode("utf-8")).hexdigest()
        cache_dir = review_cache_root() / "thumbnails" / source_key

        with self.gallery_cache_lock:
            # generation 更新和 worker 的发布校验使用同一把锁，旧代次不能在新任务启动后覆盖缓存。
            self.gallery_cache_generation += 1

            # worker 固定刚发布的新 generation。
            generation = self.gallery_cache_generation

            # 进度从 0 开始。
            self.gallery_cache_done = 0

            # total 是本轮关键帧总数。
            self.gallery_cache_total = len(keyframes)

            # 空关键帧不创建线程。
            self.gallery_cache_building = bool(keyframes)

            # 初始状态供首轮 poll 展示。
            self.gallery_cache_message = "正在构建画廊" if keyframes else ""

        # 没有关键帧时状态已经完整提交。
        if not keyframes:
            return

        def worker() -> None:
            # ------------------------------- 后台生成画廊缩略图 -------------------------------

            # skipped_count 汇总单帧数据错误，不把整批判定为失败。
            skipped_count = 0

            # fatal_error 只记录批次级目录、权限或索引异常。
            fatal_error = ""

            def record_skipped_frame(step_index: int, offset: int) -> bool:
                # ------------------------------- 登记单帧解码失败 -------------------------------

                # 源帧缺失或损坏只影响当前卡片；返回 False 表示本代次已取消，应立即结束整个 worker。
                nonlocal skipped_count

                # skipped_count 只由当前 worker 写入。
                skipped_count += 1

                # 状态发布与 generation 校验位于同一把锁内。
                with self.gallery_cache_lock:
                    if (
                        cancel_event.is_set()
                        or generation != self.gallery_cache_generation
                    ):
                        return False

                    # done 推进到当前 offset，避免 UI 进度因坏帧停滞。
                    self.gallery_cache_done = offset

                    # 状态保留损坏源帧的真实 step 下标。
                    self.gallery_cache_message = f"画廊缓存已跳过损坏帧 {step_index}"

                # True 表示当前 generation 仍有效，可以继续处理后续帧。
                return True

            try:
                # worker 启动后先校验代次；窗口关闭或页面切换可能发生在线程真正获得运行时间之前。
                if cancel_event.is_set() or generation != self.gallery_cache_generation:
                    return

                # 目录创建也在保护范围内；权限或磁盘错误不能让 building 状态永久悬挂。
                cache_dir.mkdir(parents=True, exist_ok=True)

                # offset 用于进度，step_index 用于访问真实时间轴。
                for offset, step_index in enumerate(keyframes, start=1):
                    # 切换 session、重建间隔或关闭应用后立即停止旧任务。
                    if (
                        cancel_event.is_set()
                        or generation != self.gallery_cache_generation
                    ):
                        return

                    # step 是对应关键帧的录制 JSON 对象。
                    step = steps[step_index]

                    # source_path 指向原始高分辨率录制帧。
                    source_path = session_dir / step["frame"]["path"]

                    # cache_path 只由真实 step 下标决定，可跨抽帧间隔复用。
                    cache_path = cache_dir / f"frame_{int(step_index):06d}.png"

                    try:
                        cache_is_stale = gallery_cache_is_stale(source_path, cache_path)
                    except OSError:
                        # 源文件缺失或不可读属于单帧数据问题；不让一个坏帧阻断其它可审核帧。
                        if not record_skipped_frame(step_index, offset):
                            return
                        continue

                    if cache_is_stale:
                        # image 在异常分支中显式关闭，因此先使用可空引用。
                        image = None

                        try:
                            # 源图只在解码阶段打开；convert 后立即关闭文件句柄，避免长 session 累积句柄。
                            with Image.open(source_path) as source_image:
                                image = source_image.convert("RGB")

                            # 原地缩放到画廊卡片上限。
                            image.thumbnail((220, 138), Image.Resampling.BILINEAR)
                        except (OSError, ValueError):
                            # Pillow 无法识别/解码当前源图时只跳过该帧；MemoryError 等系统错误仍向外终止批次。
                            if image is not None:
                                image.close()
                            if not record_skipped_frame(step_index, offset):
                                return
                            continue

                        try:
                            # 每个代次/线程使用独占临时文件，取消中的旧 worker 不会与新 worker 争用同一路径。
                            temp_cache_path = cache_path.with_name(
                                f".{cache_path.name}.{generation}.{threading.get_ident()}.tmp"
                            )

                            try:
                                # 保存或 replace 失败通常表示磁盘/权限故障，必须终止本批，不能对剩余帧重复刷盘。
                                image.save(
                                    # 临时文件与最终文件位于同一目录，保证 replace 原子性。
                                    temp_cache_path,
                                    # 统一缓存格式。
                                    format="PNG",
                                    # 低压缩级别优先缩略图构建速度。
                                    compress_level=1,
                                )

                                # 代次校验与原子 replace 必须位于同一临界区，彻底关闭检查后被新任务抢占的窗口。
                                with self.gallery_cache_lock:
                                    if (
                                        cancel_event.is_set()
                                        or generation != self.gallery_cache_generation
                                    ):
                                        return

                                    # 同目录原子替换，不暴露半写文件。
                                    temp_cache_path.replace(cache_path)
                            finally:
                                # 取消或保存失败后删除本线程临时文件。
                                temp_cache_path.unlink(missing_ok=True)
                        finally:
                            # convert 产生的独立 Pillow 图像在每轮结束时释放。
                            image.close()

                    # 解码期间可能发生 session 切换；发布前必须重新校验 generation/cancel。
                    if (
                        cancel_event.is_set()
                        or generation != self.gallery_cache_generation
                    ):
                        return

                    with self.gallery_cache_lock:
                        # 锁内再做一次校验，防止检查后到写 dict 之间发生重建。
                        if (
                            cancel_event.is_set()
                            or generation != self.gallery_cache_generation
                        ):
                            return
                        self.gallery_cache_paths[int(step_index)] = cache_path

                        # 已完成数量推进到当前 offset。
                        self.gallery_cache_done = offset

                        # 状态文本供 Tk poller 读取。
                        self.gallery_cache_message = (
                            f"正在构建画廊 {offset} / {len(keyframes)}"
                        )

            except Exception as exc:
                # 目录创建、索引结构等批次级错误统一在 finally 中结束状态。
                fatal_error = str(exc)
            finally:
                # ------------------------------- 收敛后台状态 -------------------------------
                if cancel_event.is_set() or generation != self.gallery_cache_generation:
                    return

                with self.gallery_cache_lock:
                    # 当前 generation 不再有后台写入。
                    self.gallery_cache_building = False

                    # 批次级错误优先显示。
                    if fatal_error:
                        self.gallery_cache_message = f"画廊缓存失败：{fatal_error}"
                    else:
                        # 成功或仅跳过坏帧时把进度推进到总数。
                        self.gallery_cache_done = len(keyframes)

                        # 有坏帧时在完成状态中追加数量。
                        suffix = (
                            "" if skipped_count == 0 else f"，跳过 {skipped_count} 帧"
                        )
                        self.gallery_cache_message = (
                            f"画廊缓存完成 {len(keyframes)} / {len(keyframes)}{suffix}"
                        )

        self.gallery_cache_thread = threading.Thread(
            # worker 串行解码，避免多个 Pillow 线程争用磁盘。
            target=worker,
            # 固定名称便于线程诊断。
            name="gallery-cache-builder",
            # 应用关闭会发送取消；daemon 处理无法中断的底层解码。
            daemon=True,
        )
        # 先登记再启动，thread.start 抛错时关闭流程仍能看到这个对象且不会误判为存活。
        self.gallery_cache_threads.append(self.gallery_cache_thread)

        try:
            # start 成功后由 poller 观察 building 状态。
            self.gallery_cache_thread.start()
        except Exception as exc:
            # 启动失败时立即回滚 worker 引用和 building 状态，poller 不会无限等待。
            self.gallery_cache_threads.remove(self.gallery_cache_thread)

            with self.gallery_cache_lock:
                # 没有活跃 worker。
                self.gallery_cache_building = False

                # 错误文本供状态栏展示。
                self.gallery_cache_message = f"画廊缓存线程启动失败：{exc}"

            # 同步报告线程启动故障。
            self.status.set(self.gallery_cache_message)

            # 清除当前线程引用。
            self.gallery_cache_thread = None
            return

        # 首轮较快轮询，让已有缓存尽快出现在画廊。
        self.gallery_cache_poll_after_id = self.root.after(
            # 80ms 首次延迟。
            80,
            # 默认参数固定当前 generation，避免闭包读取后续值。
            lambda token=generation: self._poll_gallery_cache_build(token),
        )

    def _restart_gallery_cache_after_previous(self: GuiRecorderDesktopApp) -> None:
        """等待旧缩略图 Worker 退出，再按当前状态启动唯一新任务。"""

        # ------------------------------- 回收定时器与旧线程 -------------------------------

        # 当前 after 已触发，先清空 ID，后续若旧线程未退出会登记唯一下一轮。
        self.gallery_cache_restart_after_id = None

        # 只保留仍存活 worker；退出线程及其闭包中持有的旧 steps/session 引用可以立即回收。
        self.gallery_cache_threads = [
            thread for thread in self.gallery_cache_threads if thread.is_alive()
        ]

        # 关闭中、离开标注页或 session 已被清空时不再恢复不可见的缩略图任务。
        if self._closing or self.current_page != "review" or self.review_state is None:
            return

        # ------------------------------- 等待旧 Worker 退出 -------------------------------

        if self.gallery_cache_threads:
            # 当前图片解码尚未返回；继续复用同一个主线程轮询链，后台线程数量始终保持为一。
            self.gallery_cache_restart_after_id = self.root.after(
                60,
                self._restart_gallery_cache_after_previous,
            )
            return

        # ------------------------------- 启动最新缓存任务 -------------------------------

        # 旧 worker 已完全退出，此时从应用当前状态读取最新 session/keyframes 并启动唯一新任务。
        self._start_gallery_cache_build()

    def _poll_gallery_cache_build(self: GuiRecorderDesktopApp, generation: int) -> None:
        """轮询当前缩略图构建进度并刷新可见画廊。"""

        # ------------------------------- 消费当前定时器 -------------------------------

        # 当前 after 已触发，先清空 ID；下一轮若仍 building 会重新登记。
        self.gallery_cache_poll_after_id = None

        # ------------------------------- 丢弃过期代次 -------------------------------

        if generation != self.gallery_cache_generation:
            return

        # ------------------------------- 读取线程安全进度 -------------------------------

        with self.gallery_cache_lock:
            building = self.gallery_cache_building
            message = self.gallery_cache_message

        # ------------------------------- 刷新可见审核页 -------------------------------

        # 后台线程可继续构建缓存，但隐藏标注页不更新全局状态，也不创建不可见 Canvas 对象。
        if not self._closing and self.current_page == "review":
            if message:
                self.status.set(message)
            self.render_gallery()

        # ------------------------------- 安排下一轮轮询 -------------------------------

        if building:
            self.gallery_cache_poll_after_id = self.root.after(
                160,
                lambda token=generation: self._poll_gallery_cache_build(token),
            )
