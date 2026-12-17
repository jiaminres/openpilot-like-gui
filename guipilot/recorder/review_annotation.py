"""审核页任务边界、意图文本和训练有效性标注。"""

from __future__ import annotations

from bisect import bisect_left
from functools import wraps
import tkinter as tk
from tkinter import messagebox, simpledialog
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from .desktop_controller import GuiRecorderDesktopApp

from guipilot.capture import load_recording_session

from .constants import TRAINING_MODE_EXCLUDE, TRAINING_MODE_INCLUDE
from .desktop_widgets import AutoHideScrollbar
from .aurora import set_panel_heading
from .theme import CANVAS, INK, SURFACE, TEXT
from .review_metadata import (
    _join_notes,
    apply_training_segment,
    choose_task_color,
    intent_text_presets_from_session,
    normalize_task_ranges,
    normalize_training_mode,
    remove_intent_text_preset,
    remove_training_ranges_from_session,
    training_exclusion_ranges,
    upsert_intent_text_preset,
    write_recording_session_metadata,
    write_task_ranges,
)


def _review_edit_allowed(app) -> bool:
    """Reject before dialogs, in-memory changes or any filesystem writer."""
    state = getattr(app, "review_state", None)
    if state is None:
        return True  # Existing entry points retain their no-session behavior.
    if getattr(app, "_closing", False) or getattr(app, "review_load_pending_dir", None) is not None:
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
    indices = [int(getattr(app, "selected_step", 0))]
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
    source = int(app.selected_step if raw_index is None else raw_index)
    mapped = review_annotation_step(state, source)
    return str(int(state.steps[mapped].get("step_index", mapped)))


def _reload_canonical_review(app) -> bool:
    loader = getattr(app, "load_session", None)
    if getattr(app.review_state, "decision_projection", None) is not None and callable(loader):
        loader(preserve_step=True)
        return True
    return False


class IntentTextDialog:
    """编辑单帧意图文本并维护会话级常用文本预设。"""

    def __init__(
        self,
        app: GuiRecorderDesktopApp,
        *,
        title: str,
        initial_text: str,
    ) -> None:
        # ------------------------------- 保存宿主与返回状态 -------------------------------

        # app 提供统一主题、当前 review state 和元数据写入入口。
        self.app = app

        # result=None 区分取消；空字符串是用户显式设置的空意图。
        self.result: str | None = None

        # ------------------------------- 创建模态顶层窗口 -------------------------------

        # transient + grab_set 建立模态编辑，防止主窗口同时修改同一帧标注。
        self.window = tk.Toplevel(app.root)

        # title 显示调用场景，例如“文字覆盖”。
        self.window.title(title)

        # 对话框背景沿用审核工作台浅色主题。
        self.window.configure(background=CANVAS)

        # transient 让对话框保持在主窗口上方，并随主窗口最小化。
        self.window.transient(app.root)

        # grab_set 把键鼠输入限制在当前编辑对话框内。
        self.window.grab_set()

        # 允许用户放大预设列表和文本编辑区。
        self.window.resizable(True, True)

        # 初始尺寸提供足够的文本编辑和预设浏览空间。
        self.window.geometry("620x430")

        # ------------------------------- 构造根内容区 -------------------------------

        # root 统一承载编辑框、preset 列表和底部命令区。
        root = tk.Frame(
            self.window,
            background=CANVAS,
            padx=18,
            pady=16,
        )

        # 根内容区填满整个顶层窗口。
        root.pack(fill="both", expand=True)

        # 标题说明上方文本框编辑的是当前帧意图。
        set_panel_heading(root, "当前帧意图", "review", size=11).pack(anchor="w")

        # text 是支持多行编辑的当前帧意图输入框。
        self.text = tk.Text(
            # root 是多行编辑框的父容器。
            root,
            # height 是初始可见文本行数，窗口放大后仍可扩展。
            height=5,
            # wrap="word" 按单词或中文字符边界换行。
            wrap="word",
            # relief="flat" 去掉原生立体边框。
            relief="flat",
            # borderwidth=0 由 highlight 边框统一表达边界。
            borderwidth=0,
            padx=8, pady=5, spacing3=2,
            # highlightthickness 是输入框边框宽度。
            highlightthickness=1,
            # highlightbackground 是未聚焦时的边框色。
            highlightbackground="#C1DADA",
            # highlightcolor 是聚焦时的边框色。
            highlightcolor="#057D86",
            # background 是文本编辑区域底色。
            background=SURFACE,
            # foreground 是已输入文字颜色。
            foreground=INK,
            # insertbackground 是文本插入光标颜色。
            insertbackground=INK,
            # font 指定标注意图正文的字体和字号。
            font=("Microsoft YaHei UI", 10),
        )

        # 文本框横向占满对话框，并与预设区保留垂直间距。
        self.text.pack(fill="x", pady=(8, 14))

        # initial_text 可能为空，仍保留可编辑 intention 槽位。
        self.text.insert("1.0", initial_text)

        # ------------------------------- 构造文本预设区 -------------------------------

        # middle 左侧展示可复用文本，右侧放置保留/删除命令。
        middle = tk.Frame(root, background=CANVAS)

        # 预设区吸收窗口增加的全部高度。
        middle.pack(fill="both", expand=True)

        # left 承载可滚动预设列表。
        left = tk.Frame(middle, background=CANVAS)
        left.pack(side="left", fill="both", expand=True)

        # right 固定承载“保留”和“删除选项”命令。
        right = tk.Frame(middle, background=CANVAS)
        right.pack(side="left", fill="y", padx=(12, 0))

        # 预设列表标题。
        tk.Label(
            # left 是预设列表所在的左侧容器。
            left,
            # text 说明列表内容来自已保留意图文本。
            text="保留的意图文本",
            # background 与预设区背景一致。
            background=CANVAS,
            # foreground 使用次级标题色。
            foreground=TEXT,
            # font 指定预设列表标题字体和字号。
            font=("Microsoft YaHei UI", 10),
        ).pack(anchor="w")

        # list_frame 提供列表边框，并共同容纳 Listbox 与自动隐藏滚动条。
        list_frame = tk.Frame(
            left,
            background=SURFACE,
            highlightthickness=1,
            highlightbackground="#C1DADA",
        )

        # 列表容器填满预设区剩余空间。
        list_frame.pack(fill="both", expand=True, pady=(6, 0))

        # listbox 按 session metadata 顺序展示去重后的文本预设。
        self.listbox = tk.Listbox(
            # list_frame 提供列表边框和滚动条容器。
            list_frame,
            # relief="flat" 去掉原生立体边框。
            relief="flat",
            # borderwidth=0 避免与外层 list_frame 边框重复。
            borderwidth=0,
            # activestyle="none" 去掉当前行默认下划线。
            activestyle="none",
            # background 是列表内容区底色。
            background=SURFACE,
            # foreground 是普通预设文字颜色。
            foreground=INK,
            # selectbackground 是当前预设的选中底色。
            selectbackground="#DDF7F2",
            # selectforeground 保持选中文字清晰。
            selectforeground=INK,
            # font 指定预设列表统一字体和字号。
            font=("Microsoft YaHei UI", 10),
            # height 是无滚动时默认可见行数。
            height=7,
        )

        # scrollbar 只在预设数量超过可见高度时出现。
        scrollbar = AutoHideScrollbar(
            list_frame,
            orient="vertical",
            command=self.listbox.yview,
        )

        # Listbox 滚动位置反向驱动自动隐藏滚动条。
        self.listbox.configure(yscrollcommand=scrollbar.set)

        # 列表占据容器主体，并留出内边距。
        self.listbox.pack(
            # side="left" 让列表位于右侧滚动条之前。
            side="left",
            # fill="both" 允许列表填满可用宽高。
            fill="both",
            # expand=True 把预设区剩余空间分配给列表。
            expand=True,
            # padx 是列表与外层边框的水平内边距。
            padx=8,
            # pady 是列表与外层边框的垂直内边距。
            pady=8,
        )

        # 滚动条固定在列表右侧；隐藏时 Listbox 自动取得释放的宽度。
        scrollbar.pack(side="right", fill="y", before=self.listbox)

        # 单击选择和双击都把预设文本写入上方编辑框。
        self.listbox.bind("<<ListboxSelect>>", self._apply_selected)
        self.listbox.bind("<Double-Button-1>", self._apply_selected)

        # “保留”把当前编辑文本置顶写入会话预设。
        app.record_button(right, "保留", self._keep_current_text, primary=True).pack(
            fill="x",
            ipadx=18,
            ipady=4,
            pady=(26, 8),
        )

        # “删除选项”只删除 Listbox 中明确选中的预设。
        app.record_button(
            right,
            "删除选项",
            self._delete_selected,
            primary=False,
        ).pack(
            fill="x",
            ipadx=18,
            ipady=4,
        )

        # ------------------------------- 构造确认命令区 -------------------------------

        # bottom 让确认和取消按钮与编辑内容保持独立布局。
        bottom = tk.Frame(root, background=CANVAS)
        bottom.pack(fill="x", pady=(16, 0))

        # “确定”发布编辑结果并关闭模态窗口。
        app.record_button(bottom, "确定", self._ok, primary=True).pack(
            side="right",
            ipadx=28,
            ipady=4,
        )

        # “取消”不发布任何文本结果。
        app.record_button(bottom, "取消", self._cancel, primary=False).pack(
            side="right",
            padx=(0, 10),
            ipadx=22,
            ipady=4,
        )

        # ------------------------------- 绑定窗口交互 -------------------------------

        # 标题栏关闭按钮与显式取消使用同一语义。
        self.window.protocol("WM_DELETE_WINDOW", self._cancel)

        # Ctrl+Enter 提交当前文本。
        self.window.bind("<Control-Return>", lambda _event: self._ok())

        # Escape 取消编辑。
        self.window.bind("<Escape>", lambda _event: self._cancel())

        # ------------------------------- 填充数据并定位窗口 -------------------------------

        # 列表先从当前 session metadata 构造，再把焦点放到文本编辑器。
        self._refresh_list()
        self.text.focus_set()

        # 先完成几何计算，才能读取实际窗口请求尺寸。
        self.window.update_idletasks()

        # 使用实际请求尺寸相对主窗口居中，避免固定 geometry 在不同 DPI 下偏移。
        width = self.window.winfo_width()
        height = self.window.winfo_height()

        # x/y 是对话框左上角在虚拟桌面上的位置。
        x = app.root.winfo_rootx() + max(0, (app.root.winfo_width() - width) // 2)
        y = app.root.winfo_rooty() + max(0, (app.root.winfo_height() - height) // 2)

        # 保留实际尺寸并应用居中坐标。
        self.window.geometry(f"{width}x{height}+{x}+{y}")

    def show(self) -> str | None:
        """等待对话框关闭，并返回确认文本或取消标记。"""

        # ------------------------------- 运行模态事件循环 -------------------------------

        # wait_window 只运行 Tk 嵌套事件循环，不阻塞界面重绘；窗口关闭后返回用户结果。
        self.app.root.wait_window(self.window)

        # result=None 表示取消，其它字符串表示用户确认的文本。
        return self.result

    def _current_text(self) -> str:
        """读取去除 Tk 末尾隐式换行的编辑文本。"""

        # ------------------------------- 规范文本值 -------------------------------

        # Tk Text 自动附带末尾换行，strip 后才是规范意图文本。
        return self.text.get("1.0", "end").strip()

    def _set_text(self, value: str) -> None:
        """用预设值替换编辑框内容。"""

        # ------------------------------- 替换编辑内容 -------------------------------

        # preset 选择替换全部内容，并把键盘焦点送回编辑器便于继续修改。
        self.text.delete("1.0", "end")
        self.text.insert("1.0", value)
        self.text.focus_set()

    def _refresh_list(self) -> None:
        """用当前会话中的意图预设重建 Listbox。"""

        # ------------------------------- 清空旧列表 -------------------------------

        # 每次刷新先清空旧项，避免新增/删除后列表重复。
        self.listbox.delete(0, "end")

        # 没有载入审核会话时保持空列表。
        if self.app.review_state is None:
            return

        # ------------------------------- 写入规范预设 -------------------------------

        for item in intent_text_presets_from_session(self.app.review_state.session):
            # preset 已在 helper 中完成去空和去重，这里保持元数据顺序展示。
            self.listbox.insert("end", item)

    def _apply_selected(self, _event: tk.Event | None = None) -> None:
        """把当前 Listbox 选项应用到编辑框。"""

        # ------------------------------- 读取当前选择 -------------------------------

        # 没有有效选择时不改写用户正在编辑的文本。
        selection = self.listbox.curselection()

        if not selection:
            return

        # ------------------------------- 应用预设文本 -------------------------------

        # Listbox 允许多选配置扩展，但当前界面只应用第一个选项。
        self._set_text(str(self.listbox.get(selection[0])))

    @_requires_review_edit
    def _keep_current_text(self) -> None:
        """把当前编辑文本保存为会话级意图预设。"""

        # ------------------------------- 校验待保存文本 -------------------------------

        # 空文本不进入 preset；空意图通过对话框“确定”表达，不作为可复用文案。
        text = self._current_text()

        if not text or self.app.review_state is None:
            return

        # ------------------------------- 提交预设元数据 -------------------------------

        # preset 只修改 session.json；直接更新本地 metadata，不能为此重读全部 steps.jsonl。
        try:
            upsert_intent_text_preset(self.app.review_state.session_dir, text)
        except Exception as exc:
            # 保存异常显示在模态对话框上方，避免错误窗口被主界面遮挡。
            messagebox.showerror("保留失败", str(exc), parent=self.window)
            return

        # ------------------------------- 刷新本地会话与列表 -------------------------------

        # helper 基于磁盘最新版本提交；成功后重读小型 session.json，同步 updated_at 和其它并发元数据。
        self.app._reload_review_session_metadata()
        self._refresh_list()
        _reload_canonical_review(self.app)

    @_requires_review_edit
    def _delete_selected(self) -> None:
        """删除 Listbox 中当前选中的意图预设。"""

        # ------------------------------- 校验预设选择 -------------------------------

        # 删除只作用于明确选中的 preset，不推断当前编辑框文本。
        selection = self.listbox.curselection()

        if not selection or self.app.review_state is None:
            return

        # text 是预设列表当前第一个选中项。
        text = str(self.listbox.get(selection[0]))

        # ------------------------------- 提交删除事务 -------------------------------

        # 删除 preset 后只同步 annotation 字段，保留已经加载的长时间轴和图片索引。
        try:
            remove_intent_text_preset(self.app.review_state.session_dir, text)
        except Exception as exc:
            # 删除失败时保留当前列表和编辑内容。
            messagebox.showerror("删除失败", str(exc), parent=self.window)
            return

        # ------------------------------- 刷新本地会话与列表 -------------------------------

        # 与新增路径保持一致，不能只更新 annotation 而留下旧 metadata 版本号。
        self.app._reload_review_session_metadata()
        self._refresh_list()
        _reload_canonical_review(self.app)

    def _ok(self) -> None:
        """确认当前文本并关闭模态窗口。"""

        # ------------------------------- 发布确认结果 -------------------------------

        # 确认时保留空字符串语义，然后销毁模态窗口解除 grab。
        self.result = self._current_text()
        self.window.destroy()

    def _cancel(self) -> None:
        """取消编辑并关闭模态窗口。"""

        # ------------------------------- 发布取消结果 -------------------------------

        # 取消保持 result=None，调用方据此不写入任何帧覆盖。
        self.result = None
        self.window.destroy()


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
        step_count = len(self.review_state.steps)

        if step_count <= 0:
            return

        # ------------------------------- 映射任务区间 -------------------------------

        # track_width 至少为 1，避免窗口尚未完成布局时发生除零或反向宽度。
        track_width = max(1, right - left)

        # task_ranges 是已补齐空洞且互不重叠的派生任务区间。
        task_ranges = self._task_ranges()

        for task in task_ranges:
            # start/end 裁剪到当前时间轴，并保持左闭右开范围。
            start = max(0, min(step_count, int(task["start_step"])))
            end = max(start, min(step_count, int(task["end_step"])))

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
        step_count = len(self.review_state.steps)

        # track_width 是可绘制的水平像素跨度。
        track_width = max(1, right - left)

        # half 控制斜纹相对中心线的上下高度。
        half = max(4, width // 2)

        # ------------------------------- 绘制排除区间 -------------------------------

        # 排除区间在 session metadata 变化时预计算，滚动和播放重绘不再重复解析全部 segment。
        for start, end in self.review_training_exclusion_ranges:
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
        for task in task_ranges[1:]:
            # 边界下标被约束在 (0, step_count)。
            step_index = max(1, min(step_count - 1, int(task["start_step"])))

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
                (x - 8, y - 20, x + 8, y + 20, step_index)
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

        # 训练排除区间按所有 segment/单帧覆盖边界一次归并，后续绘制复杂度只与排除段数相关。
        self.review_training_exclusion_ranges = tuple(
            training_exclusion_ranges(self.review_state.session, step_count)
        )

    def review_step_is_excluded(self: GuiRecorderDesktopApp, step_index: int) -> bool:
        """使用已归并区间以 O(log N) 判断单帧是否排除训练。"""

        # ------------------------------- 二分定位候选区间 -------------------------------

        # query=(step+1,) 会落在最后一个 start<=step 的区间之后，前一个元素就是唯一候选区间。
        index = int(step_index)

        # candidate_position 是起点不晚于 index 的最后一个排除区间位置。
        candidate_position = (
            bisect_left(
                self.review_training_exclusion_ranges,
                (index + 1,),
            )
            - 1
        )

        # 没有更早区间时当前帧一定未被排除。
        if candidate_position < 0:
            return False

        # ------------------------------- 校验右开边界 -------------------------------

        # 归并区间互不相交，只需检查候选的右开边界。
        start, end = self.review_training_exclusion_ranges[candidate_position]
        return int(start) <= index < int(end)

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
        boundary = self.selected_step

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
        boundary = self.selected_step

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
        # 选帧后把所属任务文本同步到编辑框。
        screen = getattr(self.review_state, "screenshot_by_source", {}).get(self.selected_step) if self.review_state else None
        if screen is not None:
            self.current_task_text.set(screen.task_text)
            return
        task = self._task_for_step(self.selected_step)
        self.current_task_text.set(str(task.get("user_instruction", "")))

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
                task["user_instruction"] = self.current_task_text.get().strip()
                break

        # ------------------------------- 提交文本修改 -------------------------------

        self._commit_task_ranges(ranges, status="当前任务说明已保存")

    @_requires_review_edit
    def apply_gallery_intent(self: GuiRecorderDesktopApp) -> None:
        # 批量意图只作用于画廊中明确选择的关键帧。
        if self.review_state is None:
            return

        text = self.gallery_intent_text.get().strip()
        if not text:
            messagebox.showerror("标注失败", "意图不能为空")
            return

        selected_steps = self._gallery_selected_steps()
        if not selected_steps:
            self.status.set("尚未选择画廊帧")
            return

        # ------------------------------- 批量提交意图标注 -------------------------------
        # 一次性更新内存 mapping 并原子写一份 session.json，避免每帧重复读取和写盘。
        raw_overrides = self.review_state.session.get("frame_intent_overrides", {})
        overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}
        for step_index in selected_steps:
            overrides[_annotation_key(self, int(step_index))] = {"mode": "text", "text": text}
        self.review_state.session["frame_intent_overrides"] = overrides
        if self._write_review_session_and_refresh(
            redraw_gallery=True, rebuild_keyframes=True
        ):
            self.status.set(f"已为 {len(selected_steps)} 个画廊帧设置意图")

    @_requires_review_edit
    def clear_gallery_intent(self: GuiRecorderDesktopApp) -> None:
        """清除当前画廊选择中所有关键帧的单帧意图覆盖。"""

        # ------------------------------- 校验画廊选择 -------------------------------

        # 清除批量意图时保留其它未选帧覆盖。
        if self.review_state is None:
            return

        # selected_steps 是画廊卡片对应的离散真实 step 下标。
        selected_steps = self._gallery_selected_steps()

        if not selected_steps:
            self.status.set("尚未选择画廊帧")
            return

        # ------------------------------- 批量删除意图覆盖 -------------------------------

        # 删除同样合并成一个 metadata 事务，长录制不会因选择帧数线性增加文件 I/O。
        raw_overrides = self.review_state.session.get("frame_intent_overrides", {})

        # 损坏的非对象覆盖字段按空 mapping 修复。
        overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}

        for step_index in selected_steps:
            # pop(..., None) 让重复清除保持幂等。
            overrides.pop(_annotation_key(self, int(step_index)), None)

        # 整个覆盖表作为一次内存修改发布。
        self.review_state.session["frame_intent_overrides"] = overrides

        # ------------------------------- 提交并刷新关键帧 -------------------------------

        if self._write_review_session_and_refresh(
            redraw_gallery=True,
            rebuild_keyframes=True,
        ):
            self.status.set(f"已清除 {len(selected_steps)} 个画廊帧的意图覆盖")

    @_requires_review_edit
    def apply_gallery_training_exclude(self: GuiRecorderDesktopApp) -> None:
        # 画廊排除按钮映射到统一训练模式提交入口。
        self._apply_gallery_training_mode(TRAINING_MODE_EXCLUDE)

    @_requires_review_edit
    def apply_gallery_training_include(self: GuiRecorderDesktopApp) -> None:
        # 画廊纳入按钮与排除按钮共享范围规范化逻辑。
        self._apply_gallery_training_mode(TRAINING_MODE_INCLUDE)

    @_requires_review_edit
    def _apply_gallery_training_mode(self: GuiRecorderDesktopApp, mode: str) -> None:
        # 没有审核状态或选择区间时不修改 session metadata。
        if self.review_state is None:
            return
        ranges = self._gallery_selected_ranges()
        if not ranges:
            self.status.set("尚未选择画廊帧")
            return

        normalized = normalize_training_mode(mode)

        # ------------------------------- 批量提交训练有效区间 -------------------------------
        # step_count 已在 review_state 中确定；不能为每个选择范围重新扫描 steps.jsonl。
        step_count = len(self.review_state.steps)
        for start_step, end_step in ranges:
            apply_training_segment(
                self.review_state.session,
                {
                    "start_step": start_step,
                    "end_step": end_step,
                    "mode": normalized,
                    "reason": "manual_gallery_range",
                },
                step_count=step_count,
            )

        if self._write_review_session_and_refresh(redraw_gallery=True):
            mode_label = (
                "参与训练" if normalized == TRAINING_MODE_INCLUDE else "排除训练"
            )
            self.status.set(f"已将 {len(ranges)} 个画廊区间设置为{mode_label}")

    @_requires_review_edit
    def clear_gallery_training_validity(self: GuiRecorderDesktopApp) -> None:
        """清除当前画廊选择范围内的训练区间和单帧覆盖。"""

        # ------------------------------- 校验画廊范围 -------------------------------

        # 清除选择区间内的人工训练覆盖，恢复任务/session 默认口径。
        if self.review_state is None:
            return

        # ranges 把连续卡片选择折算为真实 step 左闭右开区间。
        ranges = self._gallery_selected_ranges()

        if not ranges:
            self.status.set("尚未选择画廊帧")
            return

        # ------------------------------- 裁剪并提交覆盖 -------------------------------

        # 清除区间在内存中一次完成，再写一份 session.json。
        remove_training_ranges_from_session(self.review_state.session, ranges)

        if self._write_review_session_and_refresh(redraw_gallery=True):
            self.status.set(f"已清除 {len(ranges)} 个画廊区间的训练覆盖")

    def _gallery_selected_ranges(self: GuiRecorderDesktopApp) -> list[tuple[int, int]]:
        """把连续画廊卡片选择合并成真实时间轴区间。"""

        # ------------------------------- 规范选择下标 -------------------------------

        # 把连续画廊卡片选择合并为最少数量的真实 step 左闭右开区间。
        if self.review_state is None or not self.gallery_selection:
            return []

        # selected 是升序且去重后的画廊索引。
        selected = sorted(self.gallery_selection)

        # ranges 收集不相邻选择形成的独立真实 step 区间。
        ranges: list[tuple[int, int]] = []

        # start/previous 跟踪当前连续画廊索引段。
        start = selected[0]
        previous = selected[0]

        # ------------------------------- 合并连续画廊索引 -------------------------------

        for index in selected[1:]:
            # 相邻卡片继续扩展当前连续段。
            if index == previous + 1:
                previous = index
                continue

            # 遇到断点时发布前一连续段。
            ranges.append(self._gallery_index_range_to_step_range(start, previous))

            # 新连续段从当前索引开始。
            start = previous = index

        # 循环结束后发布最后一段。
        ranges.append(self._gallery_index_range_to_step_range(start, previous))

        # ------------------------------- 返回真实 Step 区间 -------------------------------

        return ranges

    def _gallery_selected_steps(self: GuiRecorderDesktopApp) -> list[int]:
        """返回画廊当前离散选中项对应的真实 Step 下标。"""

        # ------------------------------- 校验画廊选择 -------------------------------

        # 意图标注使用离散关键帧 step，不扩展到相邻关键帧之间的区间。
        if self.review_state is None or not self.gallery_selection:
            return []

        # ------------------------------- 映射真实 Step -------------------------------

        # sorted 保持结果按时间轴升序，便于后续批量写入稳定执行。
        return [
            int(self.gallery_keyframes[index])
            for index in sorted(self.gallery_selection)
        ]

    def _gallery_index_range_to_step_range(
        self: GuiRecorderDesktopApp,
        start_index: int,
        end_index: int,
    ) -> tuple[int, int]:
        """把画廊卡片索引范围映射为真实 step 左闭右开区间。"""

        # ------------------------------- 映射区间起点 -------------------------------

        # 一个画廊卡片代表从自身关键帧到下一关键帧之前的真实时间轴范围。
        start_step = self.gallery_keyframes[start_index]

        # ------------------------------- 映射区间终点 -------------------------------

        if end_index + 1 < len(self.gallery_keyframes):
            # 选择段之后仍有关键帧时，下一关键帧就是右开终点。
            end_step = self.gallery_keyframes[end_index + 1]
        elif self.review_state is not None:
            # 最后一张画廊卡片延伸到完整时间轴末尾。
            end_step = len(self.review_state.steps)
        else:
            # 防御性回退保证返回非空左闭右开区间。
            end_step = start_step + 1

        # ------------------------------- 返回非空区间 -------------------------------

        return start_step, max(start_step + 1, end_step)

    def effective_intent_for_step(
        self: GuiRecorderDesktopApp, step_index: int
    ) -> tuple[str, str]:
        """返回指定 step 的有效单帧意图及来源标签。"""

        # ------------------------------- 校验审核状态 -------------------------------

        # 返回有效意图文本及其来源标签，显式置空与未标注保持可区分。
        if self.review_state is None:
            return "", "未载入"

        # ------------------------------- 查询单帧覆盖 -------------------------------

        # overrides 使用十进制 step 字符串作为 JSON object key。
        overrides = self.review_state.session.get("frame_intent_overrides", {})

        # 非对象旧字段按没有覆盖处理。
        override = (
            overrides.get(_annotation_key(self, int(step_index))) if isinstance(overrides, Mapping) else None
        )

        if isinstance(override, Mapping):
            # mode=empty 明确覆盖为空，不回退其它意图来源。
            if override.get("mode") == "empty":
                return "", "显式置空"

            # mode=text 返回人工录入文本。
            if override.get("mode") == "text":
                return str(override.get("text", "")), "单帧覆盖"

        # ------------------------------- 返回未标注状态 -------------------------------

        screen = getattr(self.review_state, "screenshot_by_source", {}).get(int(step_index))
        text = None if screen is None else screen.intention_text
        if text == "":
            return "", "显式置空"
        return (str(text), "决策意图") if text is not None else ("", "未标注")

    @_requires_review_edit
    def save_frame_intent_override(self: GuiRecorderDesktopApp) -> None:
        """通过模态对话框保存当前帧的文字意图覆盖。"""

        # ------------------------------- 读取当前意图 -------------------------------

        # 单帧文字覆盖通过模态对话框编辑；取消不会产生 metadata 写入。
        if self.review_state is None:
            return

        # current_text 作为编辑器初始值；来源标签在该操作中无需展示。
        current_text, _source = self.effective_intent_for_step(self.selected_step)

        # ------------------------------- 打开意图编辑器 -------------------------------

        text = IntentTextDialog(
            self,
            title="文字覆盖",
            initial_text=current_text,
        ).show()

        # 对话框取消时不修改 metadata。
        if text is None:
            return

        # 意图覆盖不保留首尾空白。
        text = text.strip()

        if not text:
            messagebox.showerror(
                "保存失败", "文字覆盖不能为空；如需空意图请使用显式置空"
            )
            return

        # ------------------------------- 提交单帧覆盖 -------------------------------

        if self._set_frame_intent_override_fast({"mode": "text", "text": text}):
            self.status.set(f"当前帧意图已保存：{self.selected_step}")

    @_requires_review_edit
    def set_frame_intent_empty(self: GuiRecorderDesktopApp) -> None:
        # 显式空意图写入 mode=empty，与完全没有 override 的 None 语义不同。
        if self.review_state is None:
            return
        if self._set_frame_intent_override_fast({"mode": "empty"}):
            self.status.set(f"当前帧意图已显式置空：{self.selected_step}")

    @_requires_review_edit
    def clear_frame_intent_override(self: GuiRecorderDesktopApp) -> None:
        # 移除单帧覆盖后恢复未标注状态。
        if self.review_state is None:
            return
        if self._clear_frame_intent_override_fast():
            self.status.set(f"当前帧意图覆盖已移除：{self.selected_step}")

    @_requires_review_edit
    def set_current_frame_training_override(
        self: GuiRecorderDesktopApp, mode: str
    ) -> None:
        """设置当前帧高于区间规则的训练有效性覆盖。"""

        # ------------------------------- 规范覆盖模式 -------------------------------

        # 单帧训练覆盖优先于范围 segment，模式在写入前统一规范化。
        if self.review_state is None:
            return

        # normalized 只能是 include 或 exclude。
        normalized = normalize_training_mode(mode)

        # ------------------------------- 提交单帧覆盖 -------------------------------

        saved = self._set_frame_training_override_fast(
            {"mode": normalized, "reason": "manual_frame_override", "notes": ""}
        )

        if saved:
            # 用户状态栏使用中文模式名称。
            mode_label = (
                "参与训练" if normalized == TRAINING_MODE_INCLUDE else "排除训练"
            )
            self.status.set(
                f"当前帧训练状态已保存：帧 {self.selected_step}，{mode_label}"
            )

    @_requires_review_edit
    def clear_current_frame_training_override(self: GuiRecorderDesktopApp) -> None:
        # 删除当前帧覆盖后重新使用范围 segment 或默认 include。
        if self.review_state is None:
            return
        if self._clear_frame_training_override_fast():
            self.status.set(f"当前帧训练覆盖已移除：{self.selected_step}")

    @_requires_review_edit
    def _set_frame_intent_override_fast(
        self: GuiRecorderDesktopApp, override: Mapping[str, Any]
    ) -> bool:
        """在内存会话中设置当前帧意图并执行一次元数据事务。"""

        # ------------------------------- 校验审核状态 -------------------------------

        # 在内存副本上替换当前 step 后一次原子提交，并重建语义关键帧画廊。
        if self.review_state is None:
            return False

        # ------------------------------- 更新意图覆盖表 -------------------------------

        # 非对象旧字段按空覆盖表修复。
        raw_overrides = self.review_state.session.get("frame_intent_overrides", {})
        overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}

        # 当前 selected_step 使用十进制字符串作为持久化 key。
        overrides[_annotation_key(self)] = dict(override)

        # 发布修改后的完整覆盖表。
        self.review_state.session["frame_intent_overrides"] = overrides

        # ------------------------------- 提交并重建关键帧 -------------------------------

        return self._write_review_session_and_refresh(
            redraw_gallery=False,
            rebuild_keyframes=True,
        )

    @_requires_review_edit
    def _clear_frame_intent_override_fast(self: GuiRecorderDesktopApp) -> bool:
        """删除当前帧意图覆盖并执行一次元数据事务。"""

        # ------------------------------- 校验审核状态 -------------------------------

        # 只删除当前 step 的意图键，其它帧覆盖保持原样。
        if self.review_state is None:
            return False

        # ------------------------------- 删除意图覆盖 -------------------------------

        # 非对象旧字段按空覆盖表修复。
        raw_overrides = self.review_state.session.get("frame_intent_overrides", {})
        overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}

        # pop(..., None) 让清除操作保持幂等。
        overrides.pop(_annotation_key(self), None)

        # 发布修改后的完整覆盖表。
        self.review_state.session["frame_intent_overrides"] = overrides

        # ------------------------------- 提交并重建关键帧 -------------------------------

        return self._write_review_session_and_refresh(
            redraw_gallery=False,
            rebuild_keyframes=True,
        )

    @_requires_review_edit
    def _set_frame_training_override_fast(
        self: GuiRecorderDesktopApp, override: Mapping[str, Any]
    ) -> bool:
        """设置当前帧训练覆盖并刷新训练排除派生状态。"""

        # ------------------------------- 校验并规范覆盖 -------------------------------

        # 写入固定 mode/reason/notes 结构，避免任意 Mapping 字段进入 session schema。
        if self.review_state is None:
            return False

        # mode 必须符合训练元数据协议。
        mode = normalize_training_mode(override.get("mode", TRAINING_MODE_INCLUDE))

        # ------------------------------- 更新训练覆盖表 -------------------------------

        # 非对象旧字段按空覆盖表修复。
        raw_overrides = self.review_state.session.get("frame_training_overrides", {})
        overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}

        # 只持久化训练协议允许的三个字段。
        overrides[_annotation_key(self)] = {
            "mode": mode,
            "reason": str(override.get("reason", "")),
            "notes": str(override.get("notes", "")),
        }

        # 发布修改后的完整覆盖表。
        self.review_state.session["frame_training_overrides"] = overrides

        # ------------------------------- 提交并重绘训练状态 -------------------------------

        return self._write_review_session_and_refresh(redraw_gallery=True)

    @_requires_review_edit
    def _clear_frame_training_override_fast(self: GuiRecorderDesktopApp) -> bool:
        """删除当前帧训练覆盖并刷新训练排除派生状态。"""

        # ------------------------------- 校验审核状态 -------------------------------

        # 删除当前单帧训练覆盖后重绘排除纹理和检查器状态。
        if self.review_state is None:
            return False

        # ------------------------------- 删除训练覆盖 -------------------------------

        # 非对象旧字段按空覆盖表修复。
        raw_overrides = self.review_state.session.get("frame_training_overrides", {})
        overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}

        # pop(..., None) 让重复清除保持幂等。
        overrides.pop(_annotation_key(self), None)

        # 发布修改后的完整覆盖表。
        self.review_state.session["frame_training_overrides"] = overrides

        # ------------------------------- 提交并重绘训练状态 -------------------------------

        return self._write_review_session_and_refresh(redraw_gallery=True)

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

    @_requires_review_edit
    def _write_review_session_and_refresh(
        self: GuiRecorderDesktopApp,
        *,
        redraw_gallery: bool,
        rebuild_keyframes: bool = False,
    ) -> bool:
        """提交当前内存元数据，并按变更类型刷新审核界面。"""

        # ------------------------------- 校验审核状态 -------------------------------

        # 没有载入 session 时不存在可提交的 metadata 对象。
        if self.review_state is None:
            return False

        # ------------------------------- 提交元数据事务 -------------------------------

        try:
            write_recording_session_metadata(
                self.review_state.session_dir,
                self.review_state.session,
            )
        except Exception as exc:
            # 当前内存对象已先行修改；写盘失败时从已提交文件回滚，不能继续展示未保存状态。
            try:
                self._reload_review_session_metadata()
            except Exception:
                # 回滚失败不覆盖原始保存错误；下一次重新载入会话仍会从磁盘恢复。
                pass

            # 向用户显示最初的提交失败原因。
            messagebox.showerror("保存失败", str(exc))
            return False

        if _reload_canonical_review(self):
            return True

        # ------------------------------- 刷新派生缓存 -------------------------------

        # write_recording_session_metadata 已更新调用方 updated_at；成功后刷新依赖 metadata 的两个区间缓存。
        self.refresh_review_range_cache()

        # ------------------------------- 刷新审核视图 -------------------------------

        if rebuild_keyframes:
            # task/intention 语义可能新增或移除强制关键帧；保留仍然存在的画廊选择。
            self.rebuild_gallery(preserve_selection=True)

            # rebuild_gallery 已经绘制画廊，当前帧刷新时避免重复创建同一批 Canvas 对象。
            self.render_selected_step(redraw_gallery=False)
        else:
            # 训练有效性等不改变关键帧集合，只需按调用方要求重绘现有列表。
            self.render_selected_step(redraw_gallery=redraw_gallery)

        # True 表示磁盘提交和必要界面刷新均已完成。
        return True
