"""审核页导航和工作区控件构造。"""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .desktop_controller import GuiRecorderDesktopApp

from .constants import TRAINING_MODE_EXCLUDE, TRAINING_MODE_INCLUDE
from .desktop_widgets import AutoHideScrollbar, RoundedDropdown
from guipilot.config_defaults import resolve_gui_path
from .review_steps import review_step_is_read_only
from .aurora import set_panel_heading
from .theme import ACCENT, ACCENT_HOVER, BORDER, CANVAS, INK, MUTED, SUBTLE, SURFACE, TEXT

_DEEP = "#07695F"
_MINT = "#E6F7F2"
_NOTICE = "#FFF3DF"
_NOTICE_INK = "#99500B"


def _review_action(button, *, soft: bool = False, warning: bool = False) -> None:
    """Distinguish primary commands, non-destructive actions and excludes."""
    fill, hover, text, edge = (
        (_NOTICE, "#FFE6BB", _NOTICE_INK, "#F4D5A2") if warning else
        (_MINT, "#C3F0E8", _DEEP, "#ABE6DA") if soft else
        (ACCENT, ACCENT_HOVER, SURFACE, ACCENT)
    )
    button.configure(background=fill, activebackground=hover, foreground=text,
                     activeforeground=text, highlightbackground=edge)


class ReviewPageMixin:
    """构造审核工作区，并提供仅在非编辑控件中生效的键盘导航。"""

    def _refresh_review_edit_controls(self) -> None:
        """Keep read-only state visible independently of transient status text."""
        state = getattr(self, "review_state", None)
        pending = bool(getattr(self, "review_load_pending_dir", None))
        reason = ""
        if state is None:
            reason = "尚未载入素材 · 标注操作暂不可用"
        elif pending:
            reason = "正在载入或刷新决策视图 · 暂不可编辑"
        elif state.read_only:
            reason = "当前会话只读 · 任务、意图和训练范围不可修改"
        elif review_step_is_read_only(state, self.selected_step):
            if state.screenshot_by_source[self.selected_step].role == "observation":
                reason = "观察画面只读 · 本图没有待执行动作"
            else:
                reason = "结果画面只读 · 仅供观察，不构成待执行动作"
        else:
            selected = getattr(self, "_gallery_selected_steps", None)
            if callable(selected) and any(review_step_is_read_only(state, index) for index in selected()):
                reason = "所选范围包含只读画面 · 请先取消该画面的选择"
        for widget in getattr(self, "review_edit_widgets", ()):
            target = getattr(widget, "entry", widget)
            target.configure(state="disabled" if reason else "normal")
        banner = getattr(self, "review_read_only_banner", None)
        if banner is not None:
            banner.configure(text=reason or "可编辑标注 · 修改将保存到当前素材",
                background=_NOTICE if reason else _MINT, foreground=_NOTICE_INK if reason else _DEEP)
        if getattr(self, "quality_panel", None) is not None:
            self.quality_panel.refresh_navigation()

    def _review_frame_navigation_allowed(self: GuiRecorderDesktopApp) -> bool:
        """判断左右方向键是否应由审核时间轴接管。"""

        # ------------------------------- 校验页面与时间轴 -------------------------------

        # 快捷键只服务已经载入时间轴的标注页。
        panel = getattr(self, "window_review", None)
        if self.current_page != "review":
            return False
        if panel is not None and panel.active:
            if not panel.can_navigate:
                return False
        elif self.review_state is None or not self.review_state.steps:
            return False

        # ------------------------------- 读取当前焦点控件 -------------------------------

        # 没有焦点控件时可以正常导航。
        focus = self.root.focus_get()

        if focus is None:
            return True

        # ------------------------------- 识别控件类型 -------------------------------

        # 某些控件销毁期间查询 class 会失败，此时不阻断全局导航。
        try:
            widget_class = str(focus.winfo_class())
        except Exception:
            return True

        # ------------------------------- 保护编辑控件按键语义 -------------------------------

        # 文本输入、下拉列表等控件保留自身方向键语义。
        return widget_class not in {
            "Entry",
            "TEntry",
            "Text",
            "Spinbox",
            "TSpinbox",
            "Listbox",
        }

    def on_review_previous_frame_key(
        self: GuiRecorderDesktopApp,
        event: tk.Event | None = None,
    ) -> str | None:
        """处理审核页普通 Left 快捷键。"""

        # ------------------------------- 避让 Ctrl 组合键 -------------------------------

        # Ctrl+Left 由“上一输入边缘”处理器负责，普通处理器不能重复执行。
        if event is not None and int(getattr(event, "state", 0)) & 0x0004:
            return None

        # ------------------------------- 校验焦点并导航 -------------------------------

        # 当前焦点不允许导航时把事件继续交给原控件。
        if not self._review_frame_navigation_allowed():
            return None

        # 导航成功后返回 break，停止 Tk 继续传播同一按键。
        if getattr(getattr(self, "window_review", None), "active", False):
            self.window_review.move(-1)
        else:
            self.previous_frame()
        return "break"

    def on_review_next_frame_key(
        self: GuiRecorderDesktopApp,
        event: tk.Event | None = None,
    ) -> str | None:
        """处理审核页普通 Right 快捷键。"""

        # ------------------------------- 避让 Ctrl 组合键 -------------------------------

        # Ctrl+Right 由“下一输入边缘”处理器负责。
        if event is not None and int(getattr(event, "state", 0)) & 0x0004:
            return None

        # ------------------------------- 校验焦点并导航 -------------------------------

        if not self._review_frame_navigation_allowed():
            return None

        # 导航成功后停止事件继续传播。
        if getattr(getattr(self, "window_review", None), "active", False):
            self.window_review.move(1)
        else:
            self.next_frame()
        return "break"

    def on_review_previous_input_down_key(
        self: GuiRecorderDesktopApp,
        _event: tk.Event | None = None,
    ) -> str | None:
        """处理审核页 Ctrl+Left 输入边缘导航。"""

        # ------------------------------- 校验焦点并导航 -------------------------------

        # Ctrl+Left 跳到上一处初始按住态或 press edge。
        if not self._review_frame_navigation_allowed():
            return None

        # 执行预计算输入边缘导航。
        if getattr(getattr(self, "window_review", None), "active", False):
            self.window_review.move(-1, changed_only=True)
        else:
            self.previous_input_down_frame()
        return "break"

    def on_review_next_input_down_key(
        self: GuiRecorderDesktopApp,
        _event: tk.Event | None = None,
    ) -> str | None:
        """处理审核页 Ctrl+Right 输入边缘导航。"""

        # ------------------------------- 校验焦点并导航 -------------------------------

        # Ctrl+Right 跳到下一处初始按住态或 press edge。
        if not self._review_frame_navigation_allowed():
            return None

        # 执行预计算输入边缘导航。
        if getattr(getattr(self, "window_review", None), "active", False):
            self.window_review.move(1, changed_only=True)
        else:
            self.next_input_down_frame()
        return "break"

    def _build_review_tab(self: GuiRecorderDesktopApp) -> None:
        """构造标注页的配置栏、播放器、检查器和虚拟化关键帧画廊。"""

        # ------------------------------- 标注页三段布局 -------------------------------

        # root 是标注页的全尺寸背景容器。
        from .window_review_page import WindowReviewPanel
        self.window_review = WindowReviewPanel(self)
        root = ttk.Frame(self.window_review.legacy, style="App.TFrame", padding=(20, 14))

        # root 填满导航栏下方全部可用空间。
        root.pack(fill="both", expand=True)
        self.review_edit_widgets = []
        banner_row = tk.Frame(root, background=CANVAS)
        banner_row.pack(fill="x", pady=(0, 10))
        if getattr(self, "quality_panel", None) is not None:
            self.quality_panel.attach_navigation(banner_row)
        self.review_read_only_banner = tk.Label(banner_row, text="尚未载入素材 · 标注操作暂不可用",
            background=_NOTICE, foreground=_NOTICE_INK, anchor="w", justify="left",
            font=("Microsoft YaHei UI", 9), padx=14, pady=6, wraplength=1040)
        self.review_read_only_banner.pack(side="left", fill="x", expand=True)
        body = ttk.Frame(root, style="App.TFrame")
        body.pack(fill="both", expand=True)
        root = body

        # ------------------------------- 左侧配置栏外壳 -------------------------------

        # 左侧滚动栏保存 session、任务、训练有效性和意图批量操作。
        left_shell, left = self._rounded_container(
            # 左栏与播放器工作区并列放入 root。
            root,
            # 固定宽度保证字段在窗口缩放时保持可读。
            width=330,
            # 左栏真实内容使用白色背景。
            fill=SURFACE,
            # 圆角外部与页面底色一致。
            bg=CANVAS,
            # 14 像素圆角与录制页配置栏统一。
            radius=14,
            # 浅灰边框明确工具栏范围。
            border=BORDER,
            # 为圆角描边保留内部安全边距。
            pad=8,
        )

        # 左栏固定在页面左侧，只沿垂直方向填满。
        left_shell.pack(side="left", fill="y", padx=(0, 16))

        # 禁止内容反向改变左栏固定宽度。
        left.pack_propagate(False)

        # left_scroll 承载高度可能超过窗口的全部标注工具。
        left_scroll = tk.Canvas(left, background=SURFACE, highlightthickness=0, bd=0)

        # ------------------------------- 左栏纵向滚动 -------------------------------

        # 标注工具数量超过一屏时保持显式滚动入口，不能只依赖用户猜测鼠标滚轮可用。
        left_scrollbar = AutoHideScrollbar(
            # 滚动条与 Canvas 共享左栏父容器。
            left,
            # 左栏只允许纵向滚动。
            orient="vertical",
            # 拖动滚动条时直接控制 Canvas 纵向视口。
            command=left_scroll.yview,
            # 10 像素宽度保持可发现性且不挤压字段。
            width=10,
            # flat 样式避免系统立体边框破坏面板视觉。
            relief="flat",
            # 关闭控件自身边框。
            bd=0,
            # 关闭焦点高亮边框。
            highlightthickness=0,
        )

        # Canvas 滚动时反向同步滚动条滑块。
        left_scroll.configure(yscrollcommand=left_scrollbar.set)

        # Canvas 占据滚动条之外的全部左栏空间。
        left_scroll.pack(
            # side="left" 让表单 Canvas 位于滚动条左侧。
            side="left",
            # fill="both" 允许 Canvas 填满可用宽高。
            fill="both",
            # expand=True 把左栏剩余空间分配给表单 Canvas。
            expand=True,
            # padx 为左侧内容和右侧滚动条分别保留间距。
            padx=(12, 10),
            # pady 是表单 Canvas 的上下内边距。
            pady=10,
        )

        # 滚动条固定在右侧，并在无溢出时由 AutoHideScrollbar 自动隐藏。
        left_scrollbar.pack(
            # side="right" 把滚动条固定到左栏右边缘。
            side="right",
            # fill="y" 让滚动条覆盖左栏可用高度。
            fill="y",
            # padx 在滚动条右侧保留 8 像素面板内边距。
            padx=(0, 8),
            # pady 与左侧表单 Canvas 使用相同上下边距。
            pady=10,
            # before 确保滚动条在 left_scroll 之前参与 pack 顺序。
            before=left_scroll,
        )

        # left_inner 是放入 Canvas Window Item 的真实表单容器。
        left_inner = tk.Frame(left_scroll, background=SURFACE)

        # left_window 保存 Canvas Window Item id，窗口缩放时据此同步内部宽度。
        left_window = left_scroll.create_window(0, 0, anchor="nw", window=left_inner)

        def update_left_scrollregion(_event: tk.Event | None = None) -> None:
            # ------------------------------- 同步左栏滚动范围 -------------------------------

            # 内部内容高度变化后更新纵向滚动范围。
            try:
                # bbox("all") 返回左栏全部 Canvas Item 的边界。
                left_scroll.configure(scrollregion=left_scroll.bbox("all"))

                # 自定义滚动条同步当前纵向视口比例。
                left_scrollbar.set(*left_scroll.yview())
            except tk.TclError:
                # 窗口销毁期间可能仍有一个已排队的 Configure 回调。
                return

        def resize_left_inner(event: tk.Event) -> None:
            # ------------------------------- 同步左栏内容宽度 -------------------------------

            # 内部 frame 宽度始终跟随 Canvas，可避免出现水平滚动条。
            left_scroll.itemconfigure(left_window, width=max(1, event.width))

            # 宽度变化可能改变文本换行和总高度，因此重新计算滚动范围。
            update_left_scrollregion()

        def on_left_mousewheel(event: tk.Event) -> str:
            # ------------------------------- 转换滚轮位移 -------------------------------

            # Windows wheel delta 按 120 一格转换成 Tk unit。
            left_scroll.yview_scroll(int(-1 * (event.delta / 120)), "units")

            # 阻止滚轮继续传播到根窗口或相邻工作区。
            return "break"

        # ------------------------------- 绑定左栏尺寸与滚轮事件 -------------------------------

        # 表单内容高度变化后更新滚动范围。
        left_inner.bind("<Configure>", update_left_scrollregion)

        # Canvas 宽度变化后同步内部 Frame 宽度。
        left_scroll.bind("<Configure>", resize_left_inner)

        # 指针直接位于 Canvas 时响应滚轮。
        left_scroll.bind("<MouseWheel>", on_left_mousewheel)

        # 指针位于空白表单 Frame 时同样响应滚轮。
        left_inner.bind("<MouseWheel>", on_left_mousewheel)

        # ------------------------------- 标注配置标题 -------------------------------

        # config_title 标识左栏当前职责。
        config_title = set_panel_heading(left_inner, "原始素材标注", "review", size=12)

        # 标题左对齐，并与第一个目录字段保留间距。
        config_title.pack(anchor="w", pady=(0, 10))

        # ------------------------------- 会话目录与载入命令 -------------------------------

        # 录制目录标签说明下方会话路径输入框。
        self._record_label(left_inner, "录制目录")

        # session_dir StringVar 允许直接输入或由目录选择器更新。
        self._record_entry(left_inner, self.session_dir, path_field=True).pack(fill="x")

        # btn_row 让“打开录制”和“载入”并排显示。
        btn_row = tk.Frame(left_inner, background=SURFACE)

        # 目录命令行横向铺满左栏。
        btn_row.pack(fill="x", pady=(4, 8))

        # choose_session_button 只选择目录，不立即读取大型时间轴。
        choose_session_button = self.record_button(
            # 按钮放在目录命令行左侧。
            btn_row,
            # 文本表示打开系统目录选择器。
            "打开录制",
            # choose_session_dir 只更新 session_dir。
            self.choose_session_dir,
            # 目录选择是次级命令。
            primary=False,
        )

        # 选择按钮保持内容宽度，并与载入按钮留出间隔。
        choose_session_button.pack(side="left", fill="x", expand=True, padx=(0, 6))

        # load_session_button 启动异步 session/steps 读取。
        load_session_button = self.record_button(
            # 按钮位于命令行右侧。
            btn_row,
            # “载入”表示提交当前输入框路径。
            "载入",
            # load_session 负责 generation、取消旧 worker 和发布新状态。
            self.load_session,
            primary=True,
        )

        # 载入按钮占据命令行剩余宽度。
        load_session_button.pack(side="left", fill="x", expand=True)

        # ------------------------------- 训练决策投影 -------------------------------

        # 刷新保留已浏览的位置，和从头载入区分。
        rebuild_gallery_button = self.record_button(
            btn_row,
            # 文本明确会重建底部画廊。
            "刷新",
            # rebuild_gallery 会取消旧缓存 worker 并创建新 generation。
            lambda: self.load_session(preserve_step=True),
            # 重建属于次级工具命令。
            primary=False,
        )

        rebuild_gallery_button.pack(side="left", fill="x", expand=True, padx=(6, 0))

        # ------------------------------- 训练坐标空间 -------------------------------

        # 训练坐标空间标签说明鼠标动作编码口径。
        self._record_label(left_inner, "训练坐标空间")

        # action_space_row 承载两个互斥模式按钮。
        action_space_row = tk.Frame(left_inner, background=SURFACE)

        # 模式按钮横向均分可用宽度。
        action_space_row.pack(fill="x", pady=(2, 8))

        # absolute_action_space_button 选择屏幕绝对坐标。
        self.absolute_action_space_button = self.record_button(
            # 按钮位于模式行左侧。
            action_space_row,
            # 文本使用人工可读的模式名称。
            "绝对坐标",
            # 回调通过统一元数据入口写入 absolute_pointer。
            lambda: self.set_training_action_space("absolute_pointer"),
            # 初始样式随后由状态渲染器修正。
            primary=True,
        )

        # 绝对坐标按钮占据一半宽度。
        self.absolute_action_space_button.pack(
            side="left", fill="x", expand=True, padx=(0, 8)
        )

        # relative_action_space_button 选择相对鼠标位移。
        self.relative_action_space_button = self.record_button(
            # 按钮位于模式行右侧。
            action_space_row,
            # 文本说明训练动作不再使用屏幕绝对点。
            "相对坐标",
            # 回调写入 relative_mouse 协议值。
            lambda: self.set_training_action_space("relative_mouse"),
            # 构造时先使用未选中样式。
            primary=False,
        )

        # 相对坐标按钮占据另一半宽度。
        self.relative_action_space_button.pack(side="left", fill="x", expand=True)

        # 根据当前 session 元数据同步两个按钮的选中样式。
        self.render_training_action_space_buttons()

        # ------------------------------- 任务切分工具 -------------------------------

        # task_box 聚合任务边界和任务文本操作。
        tk.Frame(left_inner, background=BORDER, height=1).pack(fill="x", pady=(8, 4))
        task_box = tk.Frame(left_inner, background=SURFACE)

        # 与上下工具组保持统一垂直间距。
        task_box.pack(fill="x", pady=(8, 6))

        # task_title 标识当前工具组。
        task_title = set_panel_heading(task_box, "任务切分", "layers", size=10)

        # 任务组标题左对齐。
        task_title.pack(anchor="w", pady=(0, 10))

        # insert_task_button 在当前 Step 前插入新任务边界。
        insert_task_button = self.record_button(
            # 按钮放在任务工具组中。
            task_box,
            # 文本明确边界位置来自当前帧。
            "从当前帧新建任务",
            # insert_task_boundary 负责更新 session metadata。
            self.insert_task_boundary,
            # 新建任务是该组主命令。
            primary=True,
        )

        # 主命令横向铺满并增加点击高度。
        _review_action(insert_task_button, soft=True)
        insert_task_button.pack(fill="x", ipady=1)

        # delete_task_button 删除当前 Step 上已有的任务边界。
        delete_task_button = self.record_button(
            # 按钮与新建命令共享任务组。
            task_box,
            # 文本明确只删除当前边界。
            "删除当前边界",
            # delete_task_boundary 会重新编号剩余任务段。
            self.delete_task_boundary,
            # 删除属于次级命令。
            primary=False,
        )

        # 删除命令与主命令间留出 6 像素。
        _review_action(delete_task_button, warning=True)
        delete_task_button.pack(fill="x", pady=(6, 0), ipady=1)

        # 当前任务标签说明可编辑文本字段。
        self._record_label(task_box, "当前任务")

        # current_task_text 与当前选中 Step 所属任务段双向同步。
        task_text_entry = self._record_entry(task_box, self.current_task_text)
        task_text_entry.pack(fill="x")

        # save_task_button 把输入框文本写回当前任务段。
        save_task_button = self.record_button(
            # 按钮位于任务输入框下方。
            task_box,
            # 文本明确提交范围是当前任务。
            "保存当前任务",
            # save_current_task_text 负责规范空文本和原子写入。
            self.save_current_task_text,
            # 保存文本是次级命令。
            primary=False,
        )

        # 保存按钮横向铺满。
        _review_action(save_task_button)
        save_task_button.pack(fill="x", pady=(6, 0), ipady=1)
        # ------------------------------- 批量训练有效性工具 -------------------------------

        # training_box 聚合画廊范围的训练有效性命令。
        tk.Frame(left_inner, background=BORDER, height=1).pack(fill="x", pady=(8, 4))
        training_box = tk.Frame(left_inner, background=SURFACE)

        # 与任务工具组保持统一间距。
        training_box.pack(fill="x", pady=(8, 6))

        # training_title 标识该组操作的是训练有效性。
        training_title = set_panel_heading(training_box, "选中范围 · 训练有效性", "settings", size=10)

        # 标题左对齐，并为首个命令保留间距。
        training_title.pack(anchor="w", pady=(0, 4))
        range_row = tk.Frame(training_box, background=SURFACE)
        range_row.pack(fill="x", pady=(4, 0))

        # exclude_range_button 把当前画廊选择映射为废弃区间。
        exclude_range_button = self.record_button(
            # 按钮位于训练有效性工具组。
            range_row,
            # 文本明确操作范围来自画廊选择。
            "设为废弃",
            # 回调写入 exclude 训练区间。
            self.apply_gallery_training_exclude,
            # 范围覆盖属于次级标注操作。
            primary=False,
        )

        _review_action(exclude_range_button, warning=True)
        exclude_range_button.pack(side="left", fill="x", expand=True, padx=(0, 6))

        # include_range_button 把当前画廊选择显式设为参与训练。
        include_range_button = self.record_button(
            # 与废弃按钮共享工具组。
            range_row,
            # 文本说明会覆盖已有废弃范围。
            "设为使用",
            # 回调写入 include 训练区间。
            self.apply_gallery_training_include,
            # 使用与废弃相同的次级样式。
            primary=False,
        )

        _review_action(include_range_button, soft=True)
        include_range_button.pack(side="left", fill="x", expand=True)

        # clear_training_range_button 删除当前选择范围内的显式覆盖。
        clear_training_range_button = self.record_button(
            # 按钮仍位于同一训练工具组。
            training_box,
            # 文本说明恢复上层默认或区间继承。
            "清除范围覆盖",
            # 回调删除相交的显式训练区间。
            self.clear_gallery_training_validity,
            # 清除是次级命令。
            primary=False,
        )

        # 清除按钮位于工具组底部。
        clear_training_range_button.pack(fill="x", pady=(6, 0), ipady=1)

        # ------------------------------- 批量意图标注工具 -------------------------------

        # intent_box 聚合画廊选择的意图输入和批量命令。
        tk.Frame(left_inner, background=BORDER, height=1).pack(fill="x", pady=(8, 12))
        intent_box = tk.Frame(left_inner, background=SURFACE)

        # 意图组横向铺满，不增加额外底部滚动空间。
        intent_box.pack(fill="x")

        # gallery_intent_title 标识输入框服务画廊选择。
        gallery_intent_title = set_panel_heading(intent_box, "选中范围 · 批量意图", "gallery", size=10)

        # 标题左对齐。
        gallery_intent_title.pack(anchor="w", pady=(0, 4))

        # gallery_intent_text 保存即将应用到选中关键帧的文本。
        gallery_intent_entry = self._record_entry(intent_box, self.gallery_intent_text)
        gallery_intent_entry.pack(
            fill="x", pady=(6, 8)
        )

        # apply_gallery_intent_button 把输入文本写入全部选中关键帧。
        apply_gallery_intent_button = self.record_button(
            # 按钮位于意图输入框下方。
            intent_box,
            # 文本明确批量作用对象。
            "应用到选中缩略图",
            # apply_gallery_intent 负责离散 Step 映射和元数据写入。
            self.apply_gallery_intent,
            # 应用是该组主命令。
            primary=True,
        )

        # 主命令横向铺满。
        apply_gallery_intent_button.pack(fill="x", ipady=1)

        # clear_gallery_intent_button 删除选中关键帧上的显式意图。
        clear_gallery_intent_button = self.record_button(
            # 按钮与应用命令共享意图组。
            intent_box,
            # 文本明确清除范围。
            "清除选中意图",
            # clear_gallery_intent 只清除显式 Step 覆盖。
            self.clear_gallery_intent,
            # 清除是次级命令。
            primary=False,
        )

        # 清除按钮位于应用按钮下方。
        clear_gallery_intent_button.pack(fill="x", pady=(6, 0), ipady=1)

        # ------------------------------- 递归绑定左栏滚轮 -------------------------------

        # 页面进入事件循环后递归给现有子控件绑定同一滚轮处理器。
        self.root.after(
            0, lambda: self._bind_mousewheel_tree(left_inner, on_left_mousewheel)
        )

        # ------------------------------- 中央工作区骨架 -------------------------------

        # workspace 承载上方播放器/检查器和下方关键帧画廊。
        workspace = ttk.Frame(root, style="App.TFrame")

        # workspace 占据左栏之外的全部剩余空间。
        workspace.pack(side="left", fill="both", expand=True)

        # top_work 允许用户调整播放器和右侧检查器的宽度比例。
        top_work = tk.PanedWindow(
            # 分栏控件位于中央工作区上部。
            workspace,
            # 播放器与检查器沿水平方向排列。
            orient="horizontal",
            # 背景融入页面底色。
            background=CANVAS,
            # 关闭 PanedWindow 默认边框。
            bd=0,
            # 实际 sash 保持窄线，另行提供可见拖动柄。
            sashwidth=2,
            # flat 样式避免系统立体分隔线。
            sashrelief="flat",
            # 拖动时实时更新两个面板尺寸。
            opaqueresize=True,
        )

        # 上方工作区占据画廊之外的全部剩余高度。
        top_work.pack(fill="both", expand=True)

        # 保存引用供拖动柄和后续布局同步使用。
        self.review_paned = top_work

        # ------------------------------- 中央播放器与回放控制 -------------------------------

        # center 是 PanedWindow 的播放器 Pane。
        center = ttk.Frame(top_work, style="App.TFrame")

        # player_shell 提供圆角边框，player_panel 承载画布和控制条。
        player_shell, player_panel = self._rounded_container(
            # 播放器面板放入 center Pane。
            center,
            # 内部使用白色媒体背景。
            fill=SURFACE,
            # 圆角外部与工作区底色一致。
            bg=CANVAS,
            # 12 像素圆角与检查器一致。
            radius=12,
            # 浅灰描边划分媒体区域。
            border=BORDER,
            # 预留圆角内部边距。
            pad=10,
        )

        # 播放器圆角面板填满 center Pane。
        player_shell.pack(fill="both", expand=True)

        # player_canvas 显示当前录制帧和可拖动鼠标目标标记。
        self.player_canvas = tk.Canvas(
            # Canvas 放在播放器真实内容面板。
            player_panel,
            # 留白区域与操作组预览统一，避免宽高比不同的画面出现白色闪边。
            background="#101C34",
            # 关闭焦点高亮边框。
            highlightthickness=0,
            # 340 像素是窗口最小高度下的初始媒体高度。
            height=340,
        )

        # Canvas 占据控制条之外的全部播放器空间。
        # 下方工具条优先于播放器分配空间。

        # 尺寸变化通过去抖入口重新缩放当前帧。
        self.player_canvas.bind("<Configure>", self._schedule_player_resize_render)

        # 鼠标按下用于命中游标标记或左右导航区。
        self.player_canvas.bind("<ButtonPress-1>", self.on_player_mouse_down)

        # 按住拖动时预览新的目标鼠标坐标。
        self.player_canvas.bind("<B1-Motion>", self.on_player_mouse_drag)

        # 松开时一次性持久化实际发生位移的目标坐标。
        self.player_canvas.bind("<ButtonRelease-1>", self.on_player_mouse_up)

        # ------------------------------- 播放控制条 -------------------------------

        # controls 横向承载左侧播放命令和右侧时间/速度信息。
        controls = ttk.Frame(player_panel, style="Panel.TFrame")

        # 控制条位于播放器画布下方。
        controls.pack(side="bottom", fill="x", pady=(4, 1))

        # control_left 保存播放和快进图标。
        control_left = ttk.Frame(controls, style="Panel.TFrame")

        # 左侧命令靠左排列。
        control_left.pack(side="left")

        # control_right 保存时间标签和速度下拉框。
        control_right = ttk.Frame(controls, style="Panel.TFrame")

        # 状态信息靠右排列。
        control_right.pack(side="right")

        # play_pause_button 根据 playing 状态切换图标和命令语义。
        self.play_pause_button = self._icon_button(
            # 图标按钮位于左侧命令容器。
            control_left,
            # play_pause 图标由绘制器根据 playing 状态渲染。
            "play_pause",
            # toggle_play 在播放和暂停之间切换。
            self.toggle_play,
        )

        # 播放按钮与快进按钮保留 6 像素间隔。
        self.play_pause_button.pack(side="left", padx=(0, 6))

        # fast_forward_button 临时提高当前基础播放倍率。
        self.fast_forward_button = self._icon_button(
            # 图标按钮仍位于左侧命令容器。
            control_left,
            # fast_forward 使用双箭头图标。
            "fast_forward",
            # 点击切换临时快进状态。
            self.fast_forward_playback,
        )

        # 快进按钮右侧留出与状态信息的视觉间隔。
        self.fast_forward_button.pack(side="left", padx=(0, 8))

        # time_label 显示当前 Step 时间和会话总时长。
        self.time_label = ttk.Label(
            # 标签位于右侧状态容器。
            control_right,
            # 数据载入前使用稳定零值。
            text="00:00 / 00:00",
            # 使用弱化文字样式。
            style="Muted.TLabel",
        )

        # 时间标签靠左放入右侧状态容器。
        self.time_label.pack(side="left", padx=(0, 6))

        # controls 别名改为右侧容器，保持后续速度控件代码简洁。
        controls = control_right

        # speed_label 标识下拉框控制播放倍率。
        speed_label = ttk.Label(
            # 标签位于右侧状态容器。
            controls,
            # 文本保持简短。
            text="速度",
            # 使用弱化样式。
            style="Muted.TLabel",
        )

        # 速度标签与时间文本留出间隔。
        speed_label.pack(side="left", padx=(10, 4))

        # speed StringVar 保存下拉框当前基础倍率。
        self.speed = tk.StringVar(value="1.0x")
        # speed_dropdown 提供固定倍率选项并允许当前值渲染。
        self.speed_dropdown = RoundedDropdown(
            # 下拉框放入右侧状态容器。
            control_right,
            # 控件与 speed StringVar 双向绑定。
            self.speed,
            # 录制回放只提供四档稳定倍率。
            choices=("0.5x", "1.0x", "2.0x", "4.0x"),
            # 选择后立即刷新播放调度和倍率提示。
            command=self.on_speed_selected,
        )

        # 速度下拉框靠左接在标签后。
        self.speed_dropdown.pack(side="left")

        # ------------------------------- 播放进度条 -------------------------------

        # progress_canvas 绘制任务段、训练排除区间、当前进度和可点击边界。
        self.progress_canvas = tk.Canvas(
            # 进度条位于控制条下方。
            player_panel,
            # 固定高度保持任务轨道紧凑。
            height=28,
            # 背景与播放器面板一致。
            background=SURFACE,
            # 关闭默认焦点边框。
            highlightthickness=0,
        )

        # 进度条横向铺满播放器。
        self.progress_canvas.pack(side="bottom", fill="x", pady=(5, 0))
        self.player_canvas.pack(fill="both", expand=True)

        # 宽度变化时根据新像素范围重绘全部轨道。
        self.progress_canvas.bind("<Configure>", lambda _event: self.render_progress())

        # 单击进度条跳转到对应时间位置或任务边界。
        self.progress_canvas.bind("<Button-1>", self.on_progress_click)

        # 按住拖动时连续更新时间轴位置。
        self.progress_canvas.bind("<B1-Motion>", self.on_progress_click)

        # ------------------------------- 右侧检查器外层与拖动柄 -------------------------------

        # right_wrapper 同时承载可见拖动柄和实际检查器面板。
        right_wrapper = tk.Frame(top_work, background=CANVAS)

        # resize_grip 提供比 2px sash 更大的可见拖动命中区。
        resize_grip = tk.Canvas(
            # 拖动柄位于 right_wrapper 左边缘。
            right_wrapper,
            # 12 像素宽度提供可靠命中区域。
            width=12,
            # 背景融入工作区。
            background=CANVAS,
            # 关闭焦点高亮。
            highlightthickness=0,
            # 关闭 Canvas 边框。
            bd=0,
            # 水平双向箭头提示可调整宽度。
            cursor="sb_h_double_arrow",
        )

        # 拖动柄沿检查器完整高度铺开。
        resize_grip.pack(side="left", fill="y", padx=(0, 2))

        def draw_inspector_resize_grip(event: tk.Event) -> None:
            # ------------------------------- 重绘检查器拖动柄 -------------------------------

            # 每次高度变化后把握柄重新居中。
            resize_grip.delete("all")

            # cy 是拖动柄垂直中心，至少留出顶部工具区。
            cy = max(44, event.height // 2)

            # 绘制浅色圆角竖条。
            self._draw_round_rect(
                # resize_grip 是检查器分隔柄的窄 Canvas。
                resize_grip,
                # x1=4 是竖条左边缘。
                4,
                # y1 位于分隔柄中心上方 32 像素。
                cy - 32,
                # x2=8 是竖条右边缘。
                8,
                # y2 位于分隔柄中心下方 32 像素。
                cy + 32,
                # radius=3 让窄竖条两端圆润。
                3,
                # fill 是分隔柄浅色主体。
                fill="#D8E2EF",
                # outline 与填充一致，避免额外边缘。
                outline="#D8E2EF",
                # tags 便于尺寸变化时统一清除。
                tags="grip",
            )

            # 三个深色圆点提供熟悉的拖拽视觉提示。
            for offset in (-14, 0, 14):
                # 当前圆点相对握柄中心沿垂直方向偏移 offset。
                resize_grip.create_oval(
                    # x1=4 与竖条左边缘对齐。
                    4,
                    # y1 是当前圆点中心上方 2 像素。
                    cy + offset - 2,
                    # x2=8 与竖条右边缘对齐。
                    8,
                    # y2 是当前圆点中心下方 2 像素。
                    cy + offset + 2,
                    # fill 是圆点的深色提示色。
                    fill="#8EA0B8",
                    # outline 为空，避免小圆点边缘加粗。
                    outline="",
                    # tags 便于尺寸变化时统一清除。
                    tags="grip",
                )

        def drag_inspector_resize_grip(event: tk.Event) -> None:
            # ------------------------------- 更新检查器分隔位置 -------------------------------

            # 把屏幕坐标转换成 PanedWindow 局部 x，并夹紧两侧最小宽度。
            total_width = max(1, top_work.winfo_width())

            # sash_x 是鼠标在 PanedWindow 内的水平坐标。
            sash_x = event.x_root - top_work.winfo_rootx()

            # 中央播放器至少 360 像素，右侧检查器至少 300 像素。
            sash_x = max(360, min(sash_x, total_width - 300))

            # 第 0 个 sash 只沿水平方向移动。
            top_work.sash_place(0, sash_x, 0)

        # ------------------------------- 绑定检查器拖动事件 -------------------------------

        # 高度变化后重绘居中的可见握柄。
        resize_grip.bind("<Configure>", draw_inspector_resize_grip)

        # 鼠标按下时立即把 sash 移动到当前指针位置。
        resize_grip.bind("<ButtonPress-1>", drag_inspector_resize_grip)

        # 按住拖动时持续更新检查器宽度。
        resize_grip.bind("<B1-Motion>", drag_inspector_resize_grip)

        # ------------------------------- 右侧检查器圆角面板 -------------------------------

        # right_shell 提供固定请求宽度的检查器边框。
        right_shell, right = self._rounded_container(
            # 检查器圆角面板放入 right_wrapper。
            right_wrapper,
            # 500 像素覆盖键盘图和三列命令按钮。
            width=352,
            # 内部使用白色背景。
            fill=SURFACE,
            # 圆角外部融入工作区。
            bg=CANVAS,
            # 圆角与播放器一致。
            radius=12,
            # 浅灰边框分隔检查器。
            border=BORDER,
            # 预留较宽内部边距。
            pad=12,
        )

        # 面板占据拖动柄之外的全部 right_wrapper 空间。
        right_shell.pack(side="left", fill="both", expand=True)

        # 固定内部请求宽度，不允许子控件反向撑大检查器。
        right.pack_propagate(False)

        # right_scroll 承载高度可能超过窗口的检查器内容。
        right_scroll = tk.Canvas(
            # Canvas 放入检查器真实内容容器。
            right,
            # 背景与检查器一致。
            background=SURFACE,
            # 关闭焦点高亮。
            highlightthickness=0,
            # 关闭 Canvas 自身边框。
            bd=0,
        )

        # ------------------------------- 右侧检查器纵向滚动 -------------------------------

        # 右侧检查器在窄高窗口中仍包含键盘、鼠标、训练和意图四组控件，提供固定纵向滚动条。
        right_scrollbar = AutoHideScrollbar(
            # 滚动条与 Canvas 共享检查器父容器。
            right,
            # 检查器只进行纵向滚动。
            orient="vertical",
            # 拖动滚动条直接更新 Canvas yview。
            command=right_scroll.yview,
            # 10 像素宽度与左栏滚动条一致。
            width=10,
            # flat 样式保持面板简洁。
            relief="flat",
            # 关闭控件边框。
            bd=0,
            # 关闭焦点高亮。
            highlightthickness=0,
        )

        # Canvas 滚动时同步滚动条滑块。
        right_scroll.configure(yscrollcommand=right_scrollbar.set)

        # Canvas 占据滚动条之外的全部检查器空间。
        right_scroll.pack(side="left", fill="both", expand=True, padx=(0, 6))

        # 滚动条固定在右侧，内容未溢出时自动隐藏。
        right_scrollbar.pack(
            side="right",
            fill="y",
            before=right_scroll,
        )

        # right_inner 是放入 Canvas Window Item 的真实检查器容器。
        right_inner = tk.Frame(right_scroll, background=SURFACE)

        # right_window 保存内部 Frame 对应的 Canvas Item id。
        right_window = right_scroll.create_window(0, 0, anchor="nw", window=right_inner)

        def update_right_scrollregion(_event: tk.Event | None = None) -> None:
            # ------------------------------- 同步右栏滚动范围 -------------------------------

            # 键盘图和标注控件高度变化后同步滚动范围。
            try:
                # bbox("all") 返回检查器全部 Canvas Item 的边界。
                right_scroll.configure(scrollregion=right_scroll.bbox("all"))

                # 自定义滚动条同步当前纵向视口比例。
                right_scrollbar.set(*right_scroll.yview())
            except tk.TclError:
                # 窗口销毁期间可能仍有一个已排队的 Configure 回调。
                return

        def resize_right_inner(event: tk.Event) -> None:
            # ------------------------------- 同步检查器内容宽度 -------------------------------

            # 检查器内容宽度随右栏变化，不引入横向滚动。
            right_scroll.itemconfigure(right_window, width=max(1, event.width))

            # 宽度变化可能改变内容高度，因此重新计算滚动范围。
            update_right_scrollregion()

        def on_right_mousewheel(event: tk.Event) -> str:
            # ------------------------------- 转换检查器滚轮位移 -------------------------------

            # 鼠标位于检查器任意子控件时统一滚动右栏。
            right_scroll.yview_scroll(int(-1 * (event.delta / 120)), "units")

            # 阻止滚轮传播到播放器或根窗口。
            return "break"

        # ------------------------------- 绑定检查器尺寸与滚轮事件 -------------------------------

        # 内容高度变化后更新滚动范围。
        right_inner.bind("<Configure>", update_right_scrollregion)

        # Canvas 宽度变化后同步内部 Frame 宽度。
        right_scroll.bind("<Configure>", resize_right_inner)

        # 指针位于 Canvas 空白处时响应滚轮。
        right_scroll.bind("<MouseWheel>", on_right_mousewheel)

        # 指针位于内部 Frame 空白处时同样响应滚轮。
        right_inner.bind("<MouseWheel>", on_right_mousewheel)

        # 后续检查器控件直接放入 right_inner。
        right = right_inner

        # ------------------------------- 当前帧输入检查 -------------------------------

        # inspector_title 标识右侧面板展示当前选中 Step。
        inspector_title = set_panel_heading(right, "动作检查", "keyboard", size=11)

        # 标题左对齐。
        inspector_title.pack(fill="x")
        tk.Label(inspector_title, text="只读", padx=9, pady=2, background=_MINT,
                 foreground=_DEEP, font=("Microsoft YaHei UI", 9)).pack(side="right")

        # keyboard_canvas 绘制当前目标 Step 的键盘保持态。
        self.keyboard_canvas = tk.Canvas(
            # Canvas 位于检查器标题下方。
            right,
            # 固定高度容纳完整紧凑键盘布局。
            height=116,
            # 背景与检查器一致。
            background=SURFACE,
            # 关闭焦点边框。
            highlightthickness=0,
        )

        # 键盘图横向铺满检查器。
        self.keyboard_canvas.pack(fill="x", pady=(8, 4))

        # 宽度变化时按新几何重新绘制键帽。
        self.keyboard_canvas.bind("<Configure>", lambda _event: self.render_inspector())

        # mouse_canvas 绘制鼠标按键保持态。
        self.mouse_canvas = tk.Canvas(
            # Canvas 位于键盘图下方。
            right,
            # 固定高度容纳鼠标示意图。
            height=68,
            # 背景与检查器一致。
            background=SURFACE,
            # 关闭焦点边框。
            highlightthickness=0,
        )

        # 鼠标图横向铺满检查器。
        self.mouse_canvas.pack(fill="x", pady=(0, 4))

        # 宽度变化时重新计算鼠标图比例。
        self.mouse_canvas.bind("<Configure>", lambda _event: self.render_inspector())

        # 手型光标提示键盘图可点击切换目标保持态。
        self.keyboard_canvas.configure(cursor="arrow")

        # 鼠标图同样支持点击切换目标鼠标键。
        self.mouse_canvas.configure(cursor="arrow")

        # mouse_label 展示目标坐标、位移、按键和越界警告摘要。
        self.mouse_label = tk.Label(
            # 标签位于鼠标示意图下方。
            right,
            # 数据载入前显示稳定空值。
            text="鼠标：-",
            # 背景与检查器一致。
            background=SURFACE,
            # 使用弱化文字颜色。
            foreground=MUTED,
            # 文本在可用宽度内左对齐。
            anchor="w",
            # 9pt 字号保持信息密度。
            font=("Microsoft YaHei UI", 9),
        )

        # 标签横向铺满检查器。
        self.mouse_label.configure(background="#ECF9F7", padx=9, pady=5)
        self.mouse_label.pack(fill="x")

        # 指针进入标签时显示完整越界说明。
        self.mouse_label.bind("<Enter>", self.show_mouse_warning_tooltip)

        # 指针离开标签时销毁提示窗。
        self.mouse_label.bind("<Leave>", self.hide_mouse_warning_tooltip)

        # 鼠标示意图同样触发越界提示。
        self.mouse_canvas.bind("<Enter>", self.show_mouse_warning_tooltip)

        # 离开鼠标图时关闭提示。
        self.mouse_canvas.bind("<Leave>", self.hide_mouse_warning_tooltip)

        # ------------------------------- 派生操作预览 -------------------------------

        # action_title 标识下面只读文本是当前 Step 到下一 Step 的训练动作。
        action_title = tk.Label(
            # 标题放在鼠标摘要下方。
            right,
            # 文本保持简短。
            text="操作",
            # 背景与检查器一致。
            background=SURFACE,
            # 深色粗体建立小节层级。
            foreground=INK,
            # 9pt 粗体与右栏其他小节标题一致。
            font=("Microsoft YaHei UI", 9, "bold"),
        )

        # 标题左对齐并与操作框保留间距。
        action_title.pack(anchor="w", pady=(8, 5))

        # action_shell 提供只读操作预览的圆角边框。
        action_shell, action_box = self._rounded_container(
            # 圆角框位于检查器内容中。
            right,
            # Provide a usable local viewport; longer paths remain scrollable.
            height=130,
            # 操作只读，底色与可编辑输入区分。
            fill="#F0F8FB",
            # 圆角外部与检查器背景一致。
            bg=SURFACE,
            # 10 像素圆角匹配紧凑工具卡。
            radius=10,
            # 浅灰边框区分只读区域。
            border="#CDEAE8",
            # 为文本保留内部边距。
            pad=10,
        )

        # 操作预览框横向铺满检查器。
        action_shell.pack(fill="x")

        # action_text 支持多行展示派生动作。
        self.action_text = tk.Text(
            # Text 放入圆角内容容器。
            action_box,
            height=8,
            # 长动作说明按单词边界换行。
            wrap="word",
            font=("Microsoft YaHei UI", 9), foreground=TEXT,
            padx=7, pady=5, spacing3=3, highlightthickness=0,
            # 关闭 Text 自身边框。
            borderwidth=0,
            # 使用极浅灰底区分只读文本。
            background="#F0F8FB",
        )

        # Text 横向铺满圆角框。
        self.action_text.pack(side="left", fill="both", expand=True)
        self.action_scrollbar = AutoHideScrollbar(action_box, orient="vertical", command=self.action_text.yview,
            width=10, bd=0, relief="flat")
        self.action_scrollbar.pack(side="right", fill="y", before=self.action_text)
        self.action_text.configure(yscrollcommand=self.action_scrollbar.set)
        tk.Label(right, text="可上下滚动查看完整合并操作", background=SURFACE, foreground=MUTED,
            font=("Microsoft YaHei UI", 8), anchor="w").pack(fill="x", pady=(3, 0))
        def scroll_action_text(event):
            delta = int(getattr(event, "delta", 0))
            if delta:
                self.action_text.yview_scroll((-1 if delta > 0 else 1) * max(1, abs(delta) // 120), "units")
            return "break"  # Do not scroll the inspector instead of this text.
        self.action_text.bind("<MouseWheel>", scroll_action_text)

        # 操作预览由录制状态派生，禁止用户在未持久化的 Text 控件内直接修改。
        self.action_text.configure(state="disabled")

        # ------------------------------- 单帧训练有效性覆盖 -------------------------------

        # frame_training_title 标识下方命令只影响当前 Step。
        frame_training_title = tk.Label(
            # 标题位于操作预览下方。
            right,
            # 文本区分左栏的批量范围操作。
            text="当前帧训练",
            # 背景与检查器一致。
            background=SURFACE,
            # 深色粗体建立小节层级。
            foreground=INK,
            # 字体与“操作”标题一致。
            font=("Microsoft YaHei UI", 9, "bold"),
        )

        # 标题左对齐。
        frame_training_title.pack(anchor="w", pady=(10, 5))

        # training_shell 提供单帧训练状态和命令的浅红工具卡。
        training_shell, training_frame = self._rounded_container(
            # 卡片位于检查器内容中。
            right,
            # 固定高度容纳状态标签和三列按钮。
            height=104,
            # 浅红背景提示该组会改变训练样本有效性。
            fill=SURFACE,
            # 圆角外部仍使用白色。
            bg=SURFACE,
            # 10 像素圆角。
            radius=10,
            # 红灰边框加强语义分组。
            border=BORDER,
            # 为内部控件预留空间。
            pad=10,
        )

        # 训练卡片横向铺满检查器。
        training_shell.pack(fill="x")

        # effective_training_label 显示当前 Step 最终解析后的训练模式。
        self.effective_training_label = tk.Label(
            # 标签只在选中真实决策时显示训练状态。
            training_frame,
            text="未选择画面",
            background=SUBTLE,
            # 深色文字保证可读性。
            foreground=INK,
            # 9pt 字号适配单行状态。
            font=("Microsoft YaHei UI", 9),
            # 状态文本居中。
            anchor="center",
            # 增加垂直点击区与视觉高度。
            pady=6,
        )

        # 状态标签横向铺满卡片。
        self.effective_training_label.pack(fill="x", pady=(4, 7))

        # training_commands 并排承载三种当前帧覆盖命令。
        training_commands = tk.Frame(training_frame, background=SURFACE)

        # 命令行横向铺满卡片。
        training_commands.pack(fill="x")
        training_commands.columnconfigure((0, 1, 2), weight=1, uniform="actions")

        # force_include_button 显式让当前帧参与训练。
        force_include_button = self.record_button(
            # 按钮位于三列命令行左侧。
            training_commands,
            # 文本说明会覆盖继承结果。
            "强制使用",
            # 回调写入 include Step 覆盖。
            lambda: self.set_current_frame_training_override(TRAINING_MODE_INCLUDE),
            # 三个命令保持同级次要样式。
            primary=False,
        )

        # 左列均分可用宽度。
        _review_action(force_include_button, soft=True)
        force_include_button.grid(row=0, column=0, sticky="ew", padx=0)

        # force_exclude_button 显式废弃当前帧。
        force_exclude_button = self.record_button(
            # 按钮位于命令行中间。
            training_commands,
            # 文本说明目标模式。
            "强制废弃",
            # 回调写入 exclude Step 覆盖。
            lambda: self.set_current_frame_training_override(TRAINING_MODE_EXCLUDE),
            # 保持同级样式。
            primary=False,
        )

        # 中列均分宽度并与右列留出间隔。
        _review_action(force_exclude_button, warning=True)
        force_exclude_button.grid(row=0, column=1, sticky="ew", padx=4)

        # inherit_training_button 删除当前帧显式覆盖。
        inherit_training_button = self.record_button(
            # 按钮位于命令行右侧。
            training_commands,
            # 文本说明恢复任务/范围默认。
            "恢复继承",
            # 回调清除当前 Step override。
            self.clear_current_frame_training_override,
            # 保持同级样式。
            primary=False,
        )

        # 右列均分剩余宽度。
        inherit_training_button.grid(row=0, column=2, sticky="ew", padx=0)

        # ------------------------------- 单帧意图覆盖 -------------------------------

        # frame_intent_title 标识下方命令只影响当前 Step 的意图。
        frame_intent_title = tk.Label(
            # 标题位于训练卡片下方。
            right,
            # 文本保持简短。
            text="当前帧意图",
            # 背景与检查器一致。
            background=SURFACE,
            # 深色粗体建立小节层级。
            foreground=INK,
            # 字体与其他小节标题一致。
            font=("Microsoft YaHei UI", 9, "bold"),
        )

        # 标题左对齐。
        frame_intent_title.pack(anchor="w", pady=(10, 5))

        # intent_shell 提供当前帧意图状态和三种覆盖命令。
        intent_shell, intent_frame = self._rounded_container(
            # 卡片位于检查器内容中。
            right,
            # 固定高度与训练卡片一致。
            height=104,
            # 内部使用白色。
            fill=SURFACE,
            # 圆角外部同样为白色。
            bg=SURFACE,
            # 10 像素圆角。
            radius=10,
            # 浅灰边框分隔意图工具。
            border=BORDER,
            # 预留内部边距。
            pad=10,
        )

        # 意图卡片横向铺满检查器。
        intent_shell.pack(fill="x")

        # effective_intent_label 显示继承或覆盖后的最终意图。
        self.effective_intent_label = tk.Label(
            # 标签位于意图卡片顶部。
            intent_frame,
            # 数据载入前显示未标注。
            text="未标注：-",
            # 浅绿色底区分于训练有效性状态。
            background=SUBTLE,
            # 深色文字保证可读性。
            foreground=INK,
            # 9pt 字号适配单行摘要。
            font=("Microsoft YaHei UI", 9),
            # 状态文本居中。
            anchor="center",
            # 增加垂直留白。
            pady=6,
        )

        # 状态标签横向铺满卡片。
        self.effective_intent_label.pack(fill="x", pady=(4, 7))

        # intent_commands 并排承载文字覆盖、显式置空和恢复继承。
        intent_commands = tk.Frame(intent_frame, background=SURFACE)

        # 命令行横向铺满卡片。
        intent_commands.pack(fill="x")
        intent_commands.columnconfigure((0, 1, 2), weight=1, uniform="actions")

        # text_override_button 打开单帧意图编辑对话框。
        text_override_button = self.record_button(
            # 按钮位于命令行左侧。
            intent_commands,
            # 文本说明会写入显式文字。
            "文字覆盖",
            # 回调读取对话框并保存 Step override。
            self.save_frame_intent_override,
            # 三个命令保持同级样式。
            primary=False,
        )

        # 左列均分宽度。
        _review_action(text_override_button, soft=True)
        text_override_button.grid(row=0, column=0, sticky="ew", padx=0)

        # empty_intent_button 写入显式空意图，区别于没有标注。
        empty_intent_button = self.record_button(
            # 按钮位于命令行中间。
            intent_commands,
            # 文本明确语义是显式置空。
            "显式置空",
            # 回调写入空字符串 override。
            self.set_frame_intent_empty,
            # 保持同级样式。
            primary=False,
        )

        # 中列均分宽度。
        empty_intent_button.grid(row=0, column=1, sticky="ew", padx=4)

        # inherit_intent_button 删除当前帧显式意图。
        inherit_intent_button = self.record_button(
            # 按钮位于命令行右侧。
            intent_commands,
            # 文本说明恢复任务或上游意图。
            "恢复继承",
            # 回调清除 Step override。
            self.clear_frame_intent_override,
            # 保持同级样式。
            primary=False,
        )

        # 右列均分剩余宽度。
        inherit_intent_button.grid(row=0, column=2, sticky="ew", padx=0)

        # 长意图及高 DPI 下的状态摘要可换行，右栏整体滚动，避免遮住下方命令。
        def fit_summary(label, commands, shell):
            def resize_summary(_event):
                available = max(64, label.winfo_width() - 14)
                if label.winfo_pixels(label.cget("wraplength")) != available:
                    label.configure(wraplength=available)
                desired = max(104, label.winfo_reqheight() + commands.winfo_reqheight() + 34)
                if shell.winfo_pixels(shell.cget("height")) != desired:
                    shell.configure(height=desired)
            label.bind("<Configure>", resize_summary, add="+")

        fit_summary(self.effective_training_label, training_commands, training_shell)
        fit_summary(self.effective_intent_label, intent_commands, intent_shell)

        # ------------------------------- 递归绑定检查器滚轮 -------------------------------

        # 页面进入事件循环后给全部检查器子控件绑定统一滚轮处理器。
        self.root.after(
            0, lambda: self._bind_mousewheel_tree(right_inner, on_right_mousewheel)
        )

        # ------------------------------- 发布上方分栏 -------------------------------

        # 播放器吸收窗口新增宽度；检查器保持请求宽度，最大化时不会被无意义拉伸。
        top_work.add(center, minsize=360, stretch="always")

        # 默认优先给播放器留空间，保留用户手动拉宽检查器的能力。
        top_work.add(right_wrapper, minsize=316, width=368, stretch="never")

        # ------------------------------- 底部虚拟化关键帧画廊 -------------------------------

        # gallery_shell 提供固定高度的底部圆角画廊。
        gallery_shell, gallery_panel = self._rounded_container(
            # 画廊放入中央 workspace 下方。
            workspace,
            # 固定外壳高度，播放器获得其余空间。
            height=182,
            # 内部使用白色卡片背景。
            fill=SURFACE,
            # 圆角外部与页面底色一致。
            bg=CANVAS,
            # 圆角与播放器一致。
            radius=12,
            # 浅灰边框分隔画廊。
            border=BORDER,
            # 为缩略图卡片保留内边距。
            pad=10,
        )

        # 画廊横向铺满 workspace，并与上方分栏保留 22 像素。
        gallery_shell.pack(side="bottom", fill="x", pady=(16, 0), before=top_work)

        # gallery_canvas 只创建可见范围内的缩略图和覆盖层。
        self.gallery_canvas = tk.Canvas(
            # Canvas 位于画廊真实内容容器。
            gallery_panel,
            # 固定高度容纳缩略图、标题和状态轨。
            height=162,
            # 背景与画廊一致。
            background=SURFACE,
            # 关闭焦点高亮边框。
            highlightthickness=0,
        )

        # Canvas 横向视口变化时触发虚拟化重绘。
        self.gallery_canvas.configure(xscrollcommand=self.on_gallery_xscroll)

        # 画廊 Canvas 横向铺满面板。
        self.gallery_canvas.pack(fill="x")

        # 宽度变化后重新计算可见卡片数量。
        self.gallery_canvas.bind("<Configure>", lambda _event: self.render_gallery())

        # 初始横向视口覆盖画廊起点。
        self.gallery_scroll_first = 0.0

        # 初始末端比例设为 1，空画廊视为完整可见。
        self.gallery_scroll_last = 1.0

        # 鼠标按下决定单选、框选或进度轨跳转。
        self.gallery_canvas.bind("<ButtonPress-1>", self.on_gallery_press)

        # 按住拖动扩展或收缩关键帧选择。
        self.gallery_canvas.bind("<B1-Motion>", self.on_gallery_drag)

        # 松开结束当前框选事务。
        self.gallery_canvas.bind("<ButtonRelease-1>", self.on_gallery_release)

        # Tk events do not bubble through parent Frames. Bind form descendants
        # too, while keeping Text widgets' own local scrolling intact.
        def bind_panel_wheel(widget, callback):
            if not isinstance(widget, (tk.Text, tk.Scrollbar)):
                widget.bind("<MouseWheel>", callback, add="+")
            for child in widget.winfo_children():
                bind_panel_wheel(child, callback)
        bind_panel_wheel(left_inner, on_left_mousewheel)
        bind_panel_wheel(right_inner, on_right_mousewheel)
        self.review_edit_widgets.extend((insert_task_button, delete_task_button, save_task_button,
            task_text_entry, exclude_range_button, include_range_button, clear_training_range_button,
            gallery_intent_entry, apply_gallery_intent_button, clear_gallery_intent_button,
            force_include_button, force_exclude_button, inherit_training_button,
            text_override_button, empty_intent_button, inherit_intent_button))
        self._refresh_review_edit_controls()

    def choose_session_dir(self: GuiRecorderDesktopApp) -> None:
        """打开会话目录选择器，并把结果写入标注页路径输入框。"""

        # ------------------------------- 打开目录选择器 -------------------------------

        # 标注会话选择器只更新输入框；用户点击载入后才异步读取时间轴。
        selected = filedialog.askdirectory(
            initialdir=str(resolve_gui_path(self.session_dir.get()).parent)
        )

        # ------------------------------- 提交用户选择 -------------------------------

        # 用户取消时 selected 为空，保留原有输入框内容。
        if selected:
            self.session_dir.set(selected)
