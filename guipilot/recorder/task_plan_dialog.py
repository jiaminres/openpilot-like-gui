"""Arrange user goals and assistant intentions without rewriting recorded segments."""
from __future__ import annotations

from bisect import bisect_right
import tkinter as tk
from tkinter import font, messagebox, ttk

from PIL import ImageTk

from guipilot.task_hierarchy import task_history_starts, task_parent_indices, task_roles
from guipilot.subtask_text import split_subtask
from .aurora import silk
from .desktop_geometry import desktop_monitor_rectangles
from .desktop_widgets import RoundedButton, RoundedDropdown
from .intent_wheel import fit
from .quick_tasks import TaskTextField
from .theme import ACCENT, BORDER, CANVAS, FONT, INK, MUTED, SUBTLE, SURFACE, TEAL, TEXT, TINT, glyph
from .window_review import WindowReview

_MINT = "#E0F6F1"
_WARNING = "#A84712"
_PEACH = "#FFF0E0"
_PURPLE = "#5145B8"


def _label(parent, text="", *, size=13, bold=False, fg=TEXT, **kw):
    return tk.Label(parent, text=text, fg=fg, bg=parent.cget("bg"), bd=0, anchor="w",
                    padx=0, pady=0, font=(FONT, -size, "bold" if bold else "normal"), **kw)


def _geometry(root):
    """Keep the whole dialog on its owner's monitor, including a negative-coordinate one."""
    x, y = root.winfo_rootx() + root.winfo_width()//2, root.winfo_rooty() + root.winfo_height()//2
    monitors = desktop_monitor_rectangles(root)
    left, top, right, bottom = next((m for m in monitors if m[0] <= x < m[2] and m[1] <= y < m[3]),
                                    monitors[0])
    width = min(1180, right-left-40, max(964, round(root.winfo_width()*.74)))
    height = min(820, bottom-top-94, max(662, round(root.winfo_height()*.76)))
    x = min(right-width-12, max(left+12, x-width//2))
    y = min(bottom-height-58, max(top+34, y-height//2))
    return width, height, x, y


class TaskPlanDialog:
    def __init__(self, app, doc: WindowReview, current: int | None, on_apply, *, pages=(), page=None,
                 draft=None):
        self.doc = doc
        self.on_apply = on_apply
        self.originals = doc.session["task_segments"]
        self.tasks = [dict(task) for task in self.originals]
        self._history_starts = task_history_starts(doc.session)
        # Assign each task once, even when there are no supervised rows in it.
        # Page breaks come from recording metadata, never from lost focus or compact.
        groups = {}
        for i, task in enumerate(self.tasks):
            start = task.get("start_step", 0)
            history = self._history_starts[bisect_right(self._history_starts, start) - 1]
            groups.setdefault(history, []).append(i)
        self._groups = tuple(tuple(indices) for indices in groups.values())
        by_start = {p.start_step: p for p in pages if p.frames}
        self.pages = tuple(by_start.get(start) for start in groups)
        self._page_for = {i: pos for pos, group in enumerate(self._groups) for i in group}
        self._last_selected = {}
        key = doc.rows[current].task_id if current is not None and doc.rows else None
        if draft and not doc.read_only:
            key, text, supervise = draft
            task = self.tasks[doc.task_numbers[key] - 1]
            task["user_instruction"] = text
            if supervise:
                task.pop("supervise_think_open", None)
            else:
                task["supervise_think_open"] = False
        selected_step = getattr(app, "selected_step", 0)
        initial = next((i for i, t in enumerate(self.tasks) if t["task_id"] == key), None)
        if initial is None:
            initial = next((i for i, t in enumerate(self.tasks) if t.get("start_step", 0) <= selected_step
                            and (t.get("end_step") is None or selected_step < t["end_step"])), 0)
        self.page_index = self._page_for[initial]
        if page in self.pages and page is not None:
            self.page_index = self.pages.index(page)
        self.visible = self._groups[self.page_index]
        self.page = self.pages[self.page_index]
        self.first, self.supervised = {}, {}
        for i, row in enumerate(doc.rows):
            self.first.setdefault(row.task_id, i)
            if doc.row(i).loss_enabled:
                self.supervised.setdefault(row.task_id, i)
        self.selected = None
        self.busy = False
        self._changing = False
        self._refresh_id = None
        top = self.window = tk.Toplevel(app.root, bg=CANVAS)
        top.withdraw()
        top.title("任务编排  ·  GuiPilot")
        top.transient(app.root)
        top.workbench_page = "review"
        width, height, x, y = _geometry(app.root)
        top.geometry(f"{width}x{height}+{x}+{y}" if app.root.winfo_viewable() else f"{width}x{height}")
        top.minsize(min(width, 900), min(height, 604))
        top.protocol("WM_DELETE_WINDOW", self.close)
        top.bind("<Escape>", lambda _: self.close())
        top.bind("<Control-s>", self._save_key)
        top.bind("<Destroy>", self._destroy)
        self.header = tk.Canvas(top, height=62, bg="#111735", highlightthickness=0, bd=0)
        self.header.pack(fill="x")
        self.header.bind("<Configure>", self._paint_header)
        self._logo = ImageTk.PhotoImage(glyph("brand", SURFACE, 33), master=top)
        self._header_count = ""
        footer = tk.Frame(top, bg=SURFACE, padx=20, pady=9)
        footer.pack(side="bottom", fill="x")
        self.submit = RoundedButton(footer, "定位" if doc.read_only else "保存并定位", self.apply,
                                    primary=True, font_px=14)
        self.submit.configure(width=max(125, self.submit.winfo_reqwidth()), height=36)
        self.submit.pack(side="right")
        self.cancel = RoundedButton(footer, "关闭" if doc.read_only else "取消", self.close,
                                    primary=False, font_px=14)
        self.cancel.configure(height=36)
        self.cancel.pack(side="right", padx=8)
        self.notice = _label(footer, fg=MUTED)
        self.notice.pack(side="left", fill="x", expand=True)
        body = tk.Frame(top, bg=CANVAS)
        body.pack(fill="both", expand=True, padx=14, pady=12)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=61, uniform="content")
        body.columnconfigure(1, weight=39, uniform="content")
        list_shell, left = app._rounded_container(body, pad=14)
        list_shell.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        form_shell, right = app._rounded_container(body, pad=18)
        form_shell.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        self._build_list(left)
        self._build_form(right)
        self._select_index(initial if initial in self.visible else self.visible[0])
        top.deiconify()
        top.grab_set()
        self.tree.focus_set()
        self.tree.after_idle(self._reveal)

    def _paint_header(self, _event=None):
        strip = self.header
        w, h = strip.winfo_width(), strip.winfo_height()
        if w < 4 or h < 4:
            return
        if getattr(self, "_last_size", None) != (w, h):
            self._last_size = w, h
            self._ribbon = ImageTk.PhotoImage(silk(w, h, "header"), master=strip)
            strip.delete("all")
            strip.create_image(0, 0, image=self._ribbon, anchor="nw")
            strip.create_image(36, h//2, image=self._logo)
            strip.create_text(66, h//2, text="任务编排", fill=SURFACE, font=(FONT, -21, "bold"), anchor="w")
            strip.create_line(169, 22, 169, h-22, fill="#4C547E")
            strip.create_text(189, h//2, fill="#CCDBFF", font=(FONT, -14), anchor="w", tags="counts")
            strip.create_text(w-22, h//2, fill="#F2F4FF", font=(FONT, -13, "bold"), anchor="e",
                              text="只读浏览" if self.doc.read_only else "Ctrl + ↑ ↓  切换任务段     ·     Ctrl + S  保存")
        strip.itemconfigure("counts", text=self._header_count)

    def _build_list(self, parent):
        title = tk.Frame(parent, bg=SURFACE)
        title.pack(fill="x", padx=6, pady=(3, 12))
        if len(self._groups) > 1:
            self.page_names = tuple(
                f"历史段 {pg.number if pg else n}  ·  任务 {g[0]+1}–{g[-1]+1}"
                for n, (pg, g) in enumerate(zip(self.pages, self._groups, strict=True), 1))
            self.page_label = tk.StringVar(self.window, self.page_names[self.page_index])
            self.page_picker = RoundedDropdown(title, self.page_label, choices=self.page_names,
                                               command=lambda: self.show_page(self.page_names.index(self.page_label.get())))
            self.page_picker.configure(width=223, height=32)
            self.page_picker.pack(side="left")
            self.next_page = RoundedButton(title, "下一页", lambda: self.show_page(self.page_index+1),
                                           primary=False, font_px=13)
            self.prev_page = RoundedButton(title, "上一页", lambda: self.show_page(self.page_index-1),
                                           primary=False, font_px=13)
            for button in (self.next_page, self.prev_page):
                button.configure(width=66, height=32)
                button.pack(side="right", padx=(6, 0))
            self.page_count = _label(title, fg=MUTED, size=13)
            self.page_count.pack(side="right", padx=6)
        else:
            _label(title, "录制顺序", size=16, bold=True, fg=INK).pack(side="left")
        if len(self._groups) == 1 and not self.doc.read_only:
            _label(title, "双击「文字用途」可切换长任务起点", size=12, fg=MUTED).pack(side="right")
        self._hint = _label(parent, fg=MUTED, size=12)
        self._hint.pack(side="bottom", fill="x", padx=6, pady=(9, 1))
        scrollbar = ttk.Scrollbar(parent, orient="vertical")
        scrollbar.pack(side="right", fill="y")
        style = ttk.Style(self.window)
        style.layout("TaskPlan.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
        style.configure("TaskPlan.Treeview", font=(FONT, -14), rowheight=42,
                        fieldbackground=SURFACE, background=SURFACE, foreground=INK,
                        borderwidth=0, relief="flat", lightcolor=SURFACE, darkcolor=SURFACE)
        style.configure("TaskPlan.Treeview.Heading", foreground="#506085", background=SUBTLE,
                        lightcolor=SUBTLE, darkcolor=SUBTLE, bordercolor=SUBTLE, relief="flat",
                        padding=(1, 8), font=(FONT, -12, "bold"))
        style.map("TaskPlan.Treeview.Heading", background=[("active", SUBTLE)])
        style.map("TaskPlan.Treeview", background=[("selected", "#DDE6FF")],
                  foreground=[("selected", "#213F93")])
        self.tree = ttk.Treeview(parent, columns=("n", "role", "text", "think", "group"), show="headings",
                                 style="TaskPlan.Treeview", selectmode="browse", yscrollcommand=scrollbar.set)
        scrollbar.configure(command=self.tree.yview)
        self._text_font = font.Font(root=self.tree, family=FONT, size=-14)
        self._bold_font = font.Font(root=self.tree, family=FONT, size=-14, weight="bold")
        role_width = max(132, self._text_font.measure(f"↳ 推导＋意图 · 第 {len(self.tasks)} 段")+6)
        # 从可用的最小宽度伸展文字列。初始总宽度太大时 Treeview 会把最右列裁掉。
        for col, name, size in (("n", "段号", max(48, self._text_font.measure(str(len(self.tasks)))+22)),
                                ("role", "文字用途", role_width), ("text", "任务文字", 48),
                                ("think", "思考策略", 82), ("group", "首个监督组", 88)):
            anchor = "center" if col in ("n", "think", "group") else "w"
            self.tree.heading(col, text=name, anchor=anchor)
            self.tree.column(col, width=size, minwidth=45, anchor=anchor, stretch=col == "text")
        self.tree.tag_configure("parent", foreground=_PURPLE, background="#F1F0FF", font=(FONT, -14, "bold"))
        self.tree.tag_configure("child", foreground=TEAL)
        self.tree.tag_configure("blank", foreground=MUTED)
        self.tree.tag_configure("missing", foreground=_WARNING, background=_PEACH)
        self.tree.tag_configure("even", background="#F8FAFF")
        self.tree.pack(side="left", fill="both", expand=True)
        self._caption_width = self.tree.column("text", "width")
        self.tree.bind("<<TreeviewSelect>>", self.select)
        self.tree.bind("<Button-1>", self._click_supervision)
        self.tree.bind("<space>", self._toggle_selected)
        self.tree.bind("<Double-Button-1>", self._double_click)
        self.tree.bind("<Configure>", self._resize_list)
        self.tree.bind("<ButtonRelease-1>", self._resize_list, add="+")
        self.tree.bind("<Return>", lambda _: self.editor.focus_set())
        for i in self.visible:
            self.tree.insert("", "end", iid=str(i))

    def show_page(self, pos):
        if self.busy or pos == self.page_index or not 0 <= pos < len(self._groups):
            return
        self._stash()
        self._last_selected[self.page_index] = self.selected
        self.selected = None
        self.tree.delete(*self.tree.get_children())
        self.page_index = pos
        self.page = self.pages[pos]
        self.page_label.set(self.page_names[pos])
        self.visible = self._groups[pos]
        for i in self.visible:
            self.tree.insert("", "end", iid=str(i))
        self._select_index(self._last_selected.get(pos, self.visible[0]))
        self._reveal()

    def _build_form(self, parent):
        self.form = parent
        title = tk.Frame(parent, bg=SURFACE)
        title.pack(fill="x", pady=(0, 8))
        self.segment = _label(title, size=17, bold=True, fg=INK)
        self.segment.pack(side="left")
        self.role = _label(title, size=13, bold=True)
        self.role.configure(padx=10, pady=4)
        self.role.pack(side="right")
        self.range = _label(parent, size=13, bold=True)
        self.range.pack(fill="x")
        self.description = _label(parent, size=13, fg=MUTED, justify="left", wraplength=278)
        self.description.pack(fill="x", pady=(4, 8))
        self.toggle = RoundedButton(parent, "设为长任务起点", self.toggle_parent, primary=False, font_px=14)
        self.toggle.configure(height=36)
        self.toggle.pack(fill="x", pady=(0, 9))
        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x")
        self._preview = tk.Frame(parent, bg=SUBTLE, padx=12, pady=8)
        self._preview.pack(side="bottom", fill="x", pady=(9, 0))
        self.preview_title = _label(self._preview, fg=TEAL, size=12, bold=True)
        self.preview_title.pack(fill="x")
        self.preview = _label(self._preview, fg=INK, size=13, justify="left", wraplength=258)
        self.preview.pack(fill="x", pady=(4, 0))
        self._preview_font = font.Font(root=parent, font=self.preview.cget("font"))
        bar = tk.Frame(parent, bg=SURFACE)
        bar.pack(fill="x", pady=(12, 7))
        self.field_title = _label(bar, "任务文字", size=14, bold=True, fg=INK)
        self.field_title.pack(side="left")
        self.counter = _label(bar, size=12, fg=MUTED)
        self.counter.pack(side="right")
        self.think_supervision = tk.BooleanVar(master=parent, value=True)
        from .think_choice import ThinkChoice
        self.think_toggle = ThinkChoice(parent, self.think_supervision, self._change_supervision)
        self.field = TaskTextField(parent, "", self.apply, changed=self._typing)
        self.field.pack(fill="both", expand=True)
        self.editor = self.field.text
        self.editor.bind("<Control-Up>", lambda _: self._step(-1))
        self.editor.bind("<Control-Down>", lambda _: self._step(1))
        parent.bind("<Configure>", self._resize_form)

    def _resize_form(self, event):
        self.description.configure(wraplength=max(100, event.width-3))
        if self.selected is not None:
            self._explain()

    def _resize_list(self, _event):
        if self.tree.column("text", "width") == self._caption_width:
            return
        if self._refresh_id is None:
            self._refresh_id = self.tree.after(80, self._redraw_rows)

    def _redraw_rows(self):
        self._refresh_id = None
        self._caption_width = self.tree.column("text", "width")
        for i in self.visible:
            self._update_row(i)

    def _destroy(self, event):
        if event.widget is not self.window:
            return
        if self._refresh_id is not None:
            self.window.after_cancel(self._refresh_id)
            self._refresh_id = None
        # Tk 只清理已注册的 Tcl 命令。自绘按钮和编辑器还会持有本窗口的
        # Python 回调；在 UI 线程解除环，避免后台加载时析构 StringVar / PhotoImage。
        self.field.changed = None
        self.on_apply = None
        for button in (self.submit, self.cancel, self.toggle):
            button._command = None
        if hasattr(self, "page_picker"):
            self.page_picker._command = self.prev_page._command = self.next_page._command = None

    def _reveal(self):
        if self.selected is not None:
            self.tree.see(str(self.selected))

    def _step(self, delta):
        i = self.selected + delta
        if i in self.visible and not self.busy:
            self._select_index(i)
            self._reveal()
        return "break"

    def _select_index(self, index):
        self.tree.selection_set(str(index))
        self.tree.focus(str(index))
        self.select()

    def _save_key(self, _event):
        self.apply()
        return "break"

    def _stash(self):
        if self.selected is not None and not self.busy and not self.doc.read_only:
            task = self.tasks[self.selected]
            value = self.field.value()
            if task.get("user_instruction", "").strip() != value:
                task["user_instruction"] = value
                if not value.startswith("<think>"):
                    task.pop("supervise_think_open", None)

    def _click_supervision(self, event):
        if (self.tree.identify_region(event.x, event.y) != "cell"
                or self.tree.identify_column(event.x) != "#4"):
            return
        row = self.tree.identify_row(event.y)
        if not row or self.busy:
            return "break"
        self.tree.focus_set()
        self._select_index(int(row))
        return self._toggle_selected()

    def _toggle_selected(self, _event=None):
        if (not self.doc.read_only and not self.busy and self.selected is not None
                and self.think_toggle.winfo_manager()):
            self.think_toggle.invoke()
        return "break"

    def _change_supervision(self):
        if self._changing or self.busy or self.doc.read_only or self.selected is None:
            return
        task = self.tasks[self.selected]
        if self.think_supervision.get():
            task.pop("supervise_think_open", None)
        else:
            task["supervise_think_open"] = False
        self._typing()

    def _typing(self):
        if self._changing or self.busy or self.doc.read_only or self.selected is None:
            return
        self._stash()
        self._update_row(self.selected)
        self._explain()
        self._summary()

    def _update_row(self, i):
        task = self.tasks[i]
        key = task["task_id"]
        text = task.get("user_instruction", "").strip()
        parent = self._parents[i]
        group = self.supervised.get(key)
        if i == parent:
            label, tag = "◆  用户长指令", "parent" if text else "missing"
        elif parent is not None:
            kind = "意图" if text else "仅动作"
            if group is None:
                kind = "子任务"
            label = f"↳ {kind} · 第 {i+1} 段"
            tag = "child" if text and group is not None else "blank"
        else:
            label, tag = "独立用户指令", "" if text else "blank"
        where = (f"第 {group+1} 组" if group is not None else
                 "无监督组" if key in self.first else "无有效操作")
        empty = "请填写长指令" if i == parent else ("未填写意图" if parent is not None else "未命名段")
        metric = self._bold_font if tag == "parent" else self._text_font
        try:
            note, visible = split_subtask(text)
        except ValueError:
            note, visible = "", text  # The draft may be halfway through a tag.
        # 第一次填表时窗口还未映射，列宽仅是避免水平溢出的最小占位宽度。
        width = self.tree.column("text", "width") if self.tree.winfo_width() > 1 else 156
        caption = fit(visible or note or empty, metric, max(24, width-8))
        supervision = "—"
        if note and group is not None and parent is not None and parent != i:
            kind = "推导＋意图" if visible else "仅推导"
            label = f"↳ {kind} · 第 {i+1} 段"
            supervision = "鼓励思考" if task.get("supervise_think_open", True) else "抑制思考"
        tags = [tag] if tag else []
        if i % 2 and tag not in ("parent", "missing"):
            tags.append("even")
        number = f"{i+1:02}" + (" •" if task != self.originals[i] else "")
        self.tree.item(str(i), values=(number, label, caption, supervision, where), tags=tags)

    def _summary(self):
        pending = sum(t.get("is_parent", False) and not t.get("user_instruction", "").strip() for t in self.tasks)
        changes = len(self._edits())
        scope = f"历史段 {self.page.number}  ·  " if self.page else ""
        goals = {self._parents[i] for i in self.visible if self._parents[i] is not None}
        self._header_count = f"{scope}{len(self.visible)} 个任务段    /    {len(goals)} 个长任务"
        self._paint_header()
        if self.busy:
            status = "正在保存…" if changes else "正在定位…"
        elif self.doc.read_only:
            status = "只读模式 · 可定位查看，不能修改"
        elif pending:
            missing = next(i+1 for i in self._starts if not self.tasks[i].get("user_instruction", "").strip())
            status = f"第 {missing} 段缺少长任务指令，请填写或取消起点"
            if pending > 1:
                status += f"（共 {pending} 处）"
        elif changes:
            status = f"已修改 {changes} 段  ·  翻页保留草稿，保存时一并提交"
        else:
            status = "选中任务段后，可定位到它的首个监督组"
        self.notice.configure(text=status, fg=_WARNING if pending else TEAL if changes else MUTED)
        self._hint.configure(text="单击「思考策略」或按空格切换  ·  — 不适用  ·  • 未保存" if not self.doc.read_only
                             else "只读  ·  思考策略仅用于带推导的子任务  ·  — 不适用")

    def _explain(self):
        i = self.selected
        task = self.tasks[i]
        text = task.get("user_instruction", "").strip()
        parent = self._parents[i]
        group = self.supervised.get(task["task_id"])
        self.segment.configure(text=f"第 {i+1} 段")
        self.counter.configure(text=f"{len(text)} 字")
        marked = parent == i
        available = max(260, self.form.winfo_width()-4)
        intention = False
        note = ""
        if parent is None:
            color, bg = ACCENT, TINT
            role, label = "user  ·  用户输入", "独立用户指令"
            span = "仅用于当前任务段"
            help_text = "这段文字作为用户指令输入模型，不是模型要生成的答案。"
            title = "用户输入  /  user"
            body = text or "未命名，不会把“未命名段”写入训练文本。"
        else:
            end = self._ends[parent]
            scope = f"第 {parent+1}–{end} 段" if end > parent+1 else f"第 {end} 段"
            if marked:
                color, bg = _PURPLE, TINT
                role, label = "user  ·  用户输入", "长任务指令"
                span = f"长任务  ·  覆盖{scope}"
                help_text = ("本段和后续子任务共用这条用户指令。模型生成动作，不复述指令。" if end > parent+1
                             else "这条用户指令只覆盖本段，目前没有后续子任务。")
                title = "用户输入  /  user"
                body = text or "请填写长任务指令，或取消此起点。"
                if not text:
                    color, bg = _WARNING, _PEACH
            else:
                color, bg = TEAL, _MINT
                role, label = "assistant  ·  模型输出", "子任务意图"
                span = f"属于第 {parent+1} 段的长任务"
                goal = self.tasks[parent].get("user_instruction", "").strip()
                help_text = "用户指令：" + (goal or "尚未填写，请先补全长任务。")
                label = "子任务 · <think>推导</think> 与正文均可选"
                title = f"输出示意  ·  仅第 {group+1} 组附加意图" if group is not None else "本段不生成意图"
                if group is None:
                    role = "无监督组"
                    color, bg = MUTED, SUBTLE
                    body = "本段没有可监督的操作组，意图不会移到下一段。"
                elif text:
                    try:
                        note, visible = split_subtask(text)
                        if visible:
                            body = fit(visible, self._preview_font, available-34, 2) + "\n＋ 本组录制动作"
                        else:
                            role = "assistant  ·  仅推导"
                            body = "推导后直接接本组动作，不发送聊天意图。"
                        if note:
                            mode = "鼓励思考 · 首词正监督 ×4" if task.get("supervise_think_open", True) else "抑制思考 · 示范＋直接动作，首词负监督"
                            title = f"第 {group+1} 组 · {mode}"
                    except ValueError as exc:
                        body = str(exc)
                        color, bg = _WARNING, _PEACH
                    intention = True
                else:
                    role = "assistant  ·  仅动作"
                    title = f"输出示意  ·  第 {group+1} 组"
                    body = "留空只生成动作。只写 <think>推导</think> 时不会产生聊天意图；需要公开子目标时再写正文。"
        if group is None and (parent is None or marked):
            body = "本段无监督组。" + body
        if note:
            self.think_supervision.set(task.get("supervise_think_open", True))
            self.think_toggle.set_enabled(not (self.busy or self.doc.read_only or group is None))
            if not self.think_toggle.winfo_manager():
                self.think_toggle.pack(before=self.field, fill="x", pady=(0, 5))
        else:
            self.think_toggle.pack_forget()
        self.role.configure(text=role, bg=bg, fg=color)
        self.range.configure(text=span, fg=color)
        self.description.configure(text=fit(help_text, self._preview_font, available, 2))
        self.field_title.configure(text=label)
        self._preview.configure(bg=bg)
        self.preview_title.configure(text=title, bg=bg, fg=color)
        self.preview.configure(text=body if intention else fit(body, self._preview_font, available-22, 3),
                               wraplength=available-18, bg=bg)
        self.toggle.configure(text="取消长任务起点" if marked else "设为长任务起点",
                              background=TINT if marked else SURFACE, foreground=_PURPLE,
                              highlightbackground="#D5D4FB", activebackground="#E0DFFF")

    def _refresh(self):
        self._starts = [i for i, task in enumerate(self.tasks) if task.get("is_parent")]
        self._parents = task_parent_indices(self.tasks, history_starts=self._history_starts)
        self._ends = {parent: i+1 for i, parent in enumerate(self._parents) if parent is not None}
        for i in self.visible:
            self._update_row(i)
        self._summary()
        self._explain()
        state = "disabled" if self.doc.read_only or self.busy else "normal"
        if len(self._groups) > 1:
            self.page_count.configure(text=f"{self.page_index+1} / {len(self._groups)}")
            self.page_picker.configure(state="disabled" if self.busy else "normal")
            self.prev_page.configure(state="disabled" if self.busy or not self.page_index else "normal")
            self.next_page.configure(state="disabled" if self.busy or self.page_index+1 == len(self._groups) else "normal")
        for widget in (self.editor, self.toggle):
            widget.configure(state=state)
        self.cancel.configure(state="disabled" if self.busy else "normal")
        self.tree.state(["disabled" if self.busy else "!disabled"])

    def select(self, _event=None):
        if self.busy or not self.tree.selection():
            return
        index = int(self.tree.selection()[0])
        if index == self.selected:
            return
        new_page = self.selected is None
        self._stash()
        self.selected = index
        self._changing = True
        self.editor.configure(state="normal")
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", self.tasks[index].get("user_instruction", ""))
        self.editor.mark_set("insert", "1.0")
        self.editor.yview_moveto(0)
        self.editor.edit_reset()
        self.editor.edit_modified(False)
        self._changing = False
        if new_page:
            self._refresh()
        else:
            # 选中行变化不改变任何父子关系，无需重排数百段文本。
            self._explain()
            if self.doc.read_only:
                self.editor.configure(state="disabled")

    def _double_click(self, event):
        row = self.tree.identify_row(event.y)
        if row and self.tree.identify_column(event.x) == "#4":
            return "break"  # 双击只切换一次，不要撤销首次单击。
        if row and self.tree.identify_column(event.x) == "#2" and not self.busy and not self.doc.read_only:
            self._select_index(int(row))
            self.toggle_parent()
            return "break"

    def toggle_parent(self):
        if self.doc.read_only or self.busy:
            return
        self._stash()
        task = self.tasks[self.selected]
        if task.get("is_parent"):
            task.pop("is_parent")
        else:
            task["is_parent"] = True
        self._refresh()
        if not task.get("user_instruction"):
            self.editor.focus_set()

    def _edits(self):
        return {t["task_id"]: (t.get("user_instruction", ""), t.get("is_parent", False),
                               t.get("supervise_think_open", True))
                for t, orig in zip(self.tasks, self.originals, strict=True) if t != orig}

    def close(self):
        if self.busy:
            return
        self._stash()
        if self._edits() and not messagebox.askyesno("任务编排", "放弃尚未保存的任务修改？", parent=self.window):
            return
        self.window.destroy()

    def apply(self):
        if self.busy:
            return
        self._stash()
        try:
            task_roles(self.tasks, history_starts=self._history_starts)
        except ValueError as exc:
            missing = next((i for i in self._starts if not self.tasks[i].get("user_instruction", "").strip()), None)
            if missing is not None:
                self.show_page(self._page_for[missing])
                self._select_index(missing)
                self._reveal()
                self.editor.focus_set()
            messagebox.showwarning("任务编排", str(exc), parent=self.window)
            return
        key = self.tasks[self.selected]["task_id"]
        self.busy = True
        self._refresh()
        self.submit.configure(state="disabled")
        self.on_apply(self, self._edits(), self.supervised.get(key, self.first.get(key)))

    def failed(self, error):
        self.busy = False
        self.submit.configure(state="normal")
        self._refresh()
        messagebox.showerror("任务编排", str(error), parent=self.window)
