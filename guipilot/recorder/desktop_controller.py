"""统一桌面客户端控制器与 Tk 生命周期入口。"""

from __future__ import annotations

import argparse
import queue
import subprocess
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import tkinter as tk
from tkinter import messagebox, ttk
from PIL import ImageTk

from .theme import ACCENT, ACCENT_HOVER, BORDER, CANVAS, FIELD_EDGE, FONT, INK, MUTED, SUBTLE, SURFACE, TEXT, TINT, glyph

if TYPE_CHECKING:
    from PIL import Image

    from .live_annotation import LiveRecordingOverlay
    from .review_timeline import TaskBoundary

from guipilot.capture import configure_windows_dpi_awareness
from guipilot.config_defaults import TRAINING_DEFAULTS, training_form_defaults

from .constants import (
    RECORDER_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS,
    STEP_WRITE_CLOSE_TIMEOUT_SECONDS,
)
from .desktop_geometry import desktop_monitor_rectangles
from .desktop_selector import DesktopRegionSelector
from .desktop_widgets import DesktopUiMixin
from .aurora import MIDNIGHT, PAGE_COLORS, pill, silk
from .live_annotation_state import load_live_annotation_preferences
from .processes import terminate_process_tree, write_recorder_control_command
from .recording_page import RecordingPageMixin
from .recording_config import (
    DEFAULT_CAPTURE_MAX_BUFFER_MIB,
    DEFAULT_CONTINUOUS_CAPTURE_FPS,
    DEFAULT_MOUSE_MOVE_INTERVAL_MS,
)
from .review_steps import (
    DesktopReviewState,
    clear_image_reference_collections,
    patch_recording_steps,
    recording_steps_file_version,
    save_pending_step_edits_recovery,
)
from .review_annotation import ReviewAnnotationMixin
from .review_gallery import ReviewGalleryMixin
from .review_loading import ReviewLoadingMixin
from .review_page import ReviewPageMixin
from .review_player import ReviewPlayerMixin
from .training_page import TrainingPageMixin
from .training_ui import default_training_output_dir, training_loss_weighting_label_for_value, TRAINING_MODE_LABELS
from .execution_page import ExecutionPageMixin


class GuiRecorderDesktopApp(
    DesktopUiMixin,
    TrainingPageMixin,
    ExecutionPageMixin,
    RecordingPageMixin,
    ReviewPageMixin,
    ReviewLoadingMixin,
    ReviewPlayerMixin,
    ReviewGalleryMixin,
    ReviewAnnotationMixin,
):
    """组合录制、标注和训练页面，并统一管理 Tk 与后台资源生命周期。"""

    def __init__(self, root: tk.Tk, args: argparse.Namespace) -> None:
        # ------------------------------- 窗口与进程生命周期 -------------------------------
        # root 是整个桌面应用唯一的 Tk 根窗口。
        self.root = root

        # title 设置系统标题栏和任务栏显示的应用名称。
        self.root.title("数智员工工作台")

        # geometry 格式为“宽度x高度+左边距+上边距”，这里初始为 1420x880，并放在桌面坐标 (40, 40)。
        self.root.geometry("1420x880+40+40")

        # minsize 限制用户缩放时允许的最小窗口尺寸，避免三页布局和操作按钮互相挤压。
        self.root.minsize(1180, 760)

        # configure 设置根窗口底色，显示在页面容器之间以及尚未被子控件覆盖的区域。
        self.root.configure(background=CANVAS)

        # show_in_screenshots=True 时不为录制控制浮层设置 Windows 截图排除，便于界面问题反馈。
        # 主工作台在录制期间仍会隐藏，防止其进入真实训练截图。
        self.show_in_screenshots = bool(args.show_in_screenshots)

        # _closing 在 WM_DELETE_WINDOW 开始后阻止后台线程继续向 Tk 投递回调。
        self._closing = False

        # ui_callback_queue 是后台线程到 Tk 主线程的唯一回调通道。
        self.ui_callback_queue: queue.SimpleQueue[Callable[[], None]] = (
            queue.SimpleQueue()
        )
        self.ui_callback_after_id = None

        # recording_process/training_process 只在 Tk 主线程创建和清空，避免双击启动竞态。
        self.recording_process: subprocess.Popen | None = None
        self.training_process: subprocess.Popen | None = None
        self.training_launch_preflight_process: subprocess.Popen | None = None
        self.training_launch_preflight_thread: threading.Thread | None = None
        self.training_launch_preflight_pending = False
        self._training_launch_preflight_generation = 0

        # worker 引用用于关闭时短暂 join，避免 daemon 线程继续访问已销毁窗口。
        self.recording_worker_thread: threading.Thread | None = None
        self.training_worker_thread: threading.Thread | None = None

        # training_stop_thread 在后台终止训练进程树，停止按钮不会阻塞 Tk 主线程。
        self.training_stop_thread: threading.Thread | None = None

        # training_stop_process 绑定终止线程对应的 Popen，旧回调不能清空新一轮停止任务。
        self.training_stop_process: subprocess.Popen | None = None

        # training_termination_lock 串行化停止按钮和窗口关闭发出的终止请求。
        self.training_termination_lock = threading.Lock()

        # recording_process_poll_after_id 只在录制 waiter 失效后启用，由 Tk 主线程兜底观察子进程退出。
        self.recording_process_poll_after_id = None

        # active_recording_output_dir 绑定当前录制进程的输出目录，兜底轮询完成时不读取可能已被编辑的输入框。
        self.active_recording_output_dir: Path | None = None

        # active_control_file 保存当前录制控制文件，关闭主窗口时先发 finish 再强制终止。
        self.active_control_file: Path | None = None

        # active_control_generation 必须与子进程启动参数一致，旧进程命令不能进入新录制。
        self.active_control_generation: str | None = None

        self.control_window = None

        # live_recording_overlay 统一持有顶部命令条、右侧任务历史、底部时间轴和全局圆盘热键。
        self.live_recording_overlay: LiveRecordingOverlay | None = None

        # control_*_button 只在轻量录制控制窗存在时赋值，用于阻止与当前状态矛盾的重复命令。
        self.control_pause_button = None

        # control_resume_button 只在录制暂停后可用。
        self.control_resume_button = None

        # control_finish_button 在 finish 命令入队后立即禁用。
        self.control_finish_button = None

        # control_status_label 显示运行、暂停、保存或监控异常状态。
        self.control_status_label = None

        # ------------------------------- 标注与播放器状态 -------------------------------

        # review_state 保存当前已加载会话及其完整步骤、统计和元数据。
        self.review_state: DesktopReviewState | None = None

        # review_load_generation 标识最近一次异步载入请求；较早 worker 完成后不能覆盖新会话。
        self.review_load_generation = 0

        # review_load_pending_dir 用于抑制同一目录的重复全量 JSONL 解析。
        self.review_load_pending_dir: Path | None = None

        # review_load_threads 保留尚未退出的历代载入线程，关闭窗口时会统一短暂回收。
        self.review_load_threads: list[threading.Thread] = []

        # review_load_cancel_event 让新目录请求尽快中止旧 JSONL 扫描，避免多份完整 steps 同时驻留。
        self.review_load_cancel_event: threading.Event | None = None

        # review_load_restart_after_id 合并快速目录切换；旧解析退出后只启动最后一次请求。
        self.review_load_restart_after_id = None

        # pending_preserve_step 保存待启动请求是否需要在同一会话刷新后保留当前帧位置。
        self.review_load_pending_preserve_step = False

        # initial_review_load_pending 只在 CLI 显式给出 session-dir 时为真，首次进入标注页再执行磁盘读取。
        self.initial_review_load_pending = args.session_dir is not None

        # review_render_pending 表示审核数据已在隐藏页完成载入，画廊和 PhotoImage 延迟到标注页可见后构造。
        self.review_render_pending = False

        # review_visuals_suspended 表示离开标注页时已暂停纯展示任务；返回页面后需要恢复画廊缓存构建。
        self.review_visuals_suspended = False

        # review_recovered_pending_edits 保留后台恢复结果，隐藏页稍后显示时仍能明确提示用户。
        self.review_recovered_pending_edits = False

        # review_task_ranges/review_training_exclusion_ranges 只随 session metadata 变化，画廊滚动时直接复用。
        self.review_task_ranges: tuple[dict[str, Any], ...] = ()

        # 训练排除区间按左闭右闭 step 范围缓存。
        self.review_training_exclusion_ranges: tuple[tuple[int, int], ...] = ()

        # review_input_down_steps 是初始按住态和新增按下 transition 的有序 current step 索引，导航使用二分查找。
        self.review_input_down_steps: tuple[int, ...] = ()

        # ------------------------------- 标注选择与播放器图片缓存 -------------------------------

        # selected_step 是播放器和检查器当前展示的步骤下标。
        self.selected_step = 0

        # keyframe_interval_s 控制画廊按多少秒抽取一张关键帧。
        self.keyframe_interval_s = tk.StringVar(value="10")

        # gallery_keyframes 保存画廊当前显示的原始步骤下标。
        self.gallery_keyframes: list[int] = []

        # gallery_selection 保存画廊当前批量选中的卡片下标。
        self.gallery_selection: set[int] = set()

        # gallery_drag_start 是鼠标框选开始时的画廊卡片下标。
        self.gallery_drag_start: int | None = None

        # 标题平移、进度跳转和缩略图框选三种手势互斥。
        self.gallery_drag_mode: str | None = None
        self.gallery_drag_end: int | None = None
        self.gallery_scroll_after_id = None
        self._pan_origin_x = self._pan_origin_left = 0

        # player_photo 持有当前播放器 PhotoImage 强引用。
        self.player_photo = None

        # player_photo_cache 按会话、步骤和显示宽度缓存播放器图片及其原尺寸。
        self.player_photo_cache: OrderedDict[
            tuple[str, int, int], tuple[Any, tuple[int, int]]
        ] = OrderedDict()

        # 24 张播放器缓存足以覆盖顺序回放邻帧，同时把高分辨率 PhotoImage 常驻内存控制在合理范围。
        self.player_photo_cache_limit = 24

        # ------------------------------- 播放器重绘与指针拖动状态 -------------------------------

        # player_resize_after_id 对连续 Configure 事件去抖，拖动窗口时不会逐像素重复解码 PNG。
        self.player_resize_after_id = None

        # player_preload_after_id 合并相邻帧预加载请求。
        self.player_preload_after_id = None

        # player_preload_queue 保存等待解码的相邻步骤下标。
        self.player_preload_queue: list[int] = []

        # player_render_size 保存当前播放器图片实际渲染宽高。
        self.player_render_size: tuple[int, int] | None = None

        # player_image_bounds 保存图片在 Canvas 内的左上右下坐标。
        self.player_image_bounds: tuple[int, int, int, int] | None = None

        # player_cursor_marker 保存当前鼠标标记的 Canvas 坐标和目标步骤下标。
        self.player_cursor_marker: tuple[float, float, int] | None = None

        # cursor_dragging 表示当前正在拖动鼠标目标点。
        self.cursor_dragging = False

        # cursor_drag_moved 区分单击导航与真正发生位移的拖动。
        self.cursor_drag_moved = False

        # cursor_drag_target_index 是本次拖动要修改的目标步骤。
        self.cursor_drag_target_index: int | None = None

        # ------------------------------- 画廊图片与后台缓存状态 -------------------------------

        # gallery_photos 持有当前可见画廊 PhotoImage 引用。
        self.gallery_photos: list[Any] = []

        # gallery_photo_cache 按步骤和卡片尺寸缓存已生成缩略图。
        self.gallery_photo_cache: OrderedDict[tuple[int, int, int], Any] = OrderedDict()

        # 最大保留 256 张缩略图，防止长会话无限增加 Tcl 图片对象。
        self.gallery_photo_cache_limit = 256

        # gallery_cache_paths 把原始步骤下标映射到磁盘缩略图路径。
        self.gallery_cache_paths: dict[int, Path] = {}

        # gallery_cache_lock 保护缓存 worker 与 Tk 主线程共享的进度和路径映射。
        self.gallery_cache_lock = threading.Lock()

        # gallery_cache_generation 标识最近一次缩略图构建请求。
        self.gallery_cache_generation = 0

        # gallery_cache_done 是当前 generation 已处理图片数。
        self.gallery_cache_done = 0

        # gallery_cache_total 是当前 generation 计划处理图片总数。
        self.gallery_cache_total = 0

        # gallery_cache_building 表示当前是否仍有有效 worker 在构建缓存。
        self.gallery_cache_building = False

        # gallery_cache_message 保存画廊状态栏提示。
        self.gallery_cache_message = ""

        # gallery_cache_cancel_event 让旧 session/间隔的缓存线程停止发布结果。
        self.gallery_cache_cancel_event: threading.Event | None = None
        self.gallery_cache_thread: threading.Thread | None = None

        # gallery_cache_threads 保留所有尚未退出的历代 worker，快速重复重建时关闭流程也能逐一回收。
        self.gallery_cache_threads: list[threading.Thread] = []

        # gallery_cache_poll_after_id 是缓存进度轮询的 Tk after 句柄。
        self.gallery_cache_poll_after_id = None

        # gallery_cache_restart_after_id 在旧解码线程退出后启动最新请求；重复重建只保留一个 Tk 定时器。
        self.gallery_cache_restart_after_id = None

        # ------------------------------- 异步 step 编辑持久化 -------------------------------

        # steps_write_lock 保护待写替换表和写线程状态。
        self.steps_write_lock = threading.Lock()

        # steps_write_running 保证任意时刻只有一个 steps.jsonl 后台写线程。
        self.steps_write_running = False

        # pending_step_replacements 按 session 聚合被编辑 step 的深拷贝，不复制完整时间轴。
        self.pending_step_replacements: OrderedDict[Path, dict[int, dict[str, Any]]] = (
            OrderedDict()
        )

        # pending_step_status 保存每个 session 最近一次编辑提示，连续拖动只展示最终状态。
        self.pending_step_status: dict[Path, str] = {}

        # pending_step_expected_versions 把每个待写批次绑定到其来源 steps.jsonl 版本，拒绝旧窗口覆盖新时间轴。
        self.pending_step_expected_versions: dict[Path, tuple[int, int]] = {}

        # review_steps_file_versions 保存各已载入会话最近一次成功提交版本，连续异步编辑据此串行推进。
        self.review_steps_file_versions: dict[Path, tuple[int, int]] = {}

        # steps_write_thread 指向当前唯一的后台写盘线程，窗口关闭时需要等待其释放文件。
        self.steps_write_thread: threading.Thread | None = None

        # ------------------------------- 标注渲染与播放控制 -------------------------------

        # 以下字段只服务画廊重绘、时间轴手柄和帧播放，不由 steps 写盘线程读取或修改。

        # gallery_render_after_id 合并同一事件循环内重复画廊重绘。
        self.gallery_render_after_id = None

        # gallery_render_sync_to_selected 表示下次画廊重绘后需要滚动到当前步骤。
        self.gallery_render_sync_to_selected = False

        # progress_handle_photo 缓存顶部任务时间轴手柄图片。
        self.progress_handle_photo = None

        # gallery_handle_photo 缓存画廊时间轴手柄图片。
        self.gallery_handle_photo = None

        # 边界仅用于浏览；同一像素可对应多个任务段。
        self.progress_boundaries: dict[int, list[TaskBoundary]] = {}
        self._progress_track_key = None
        self._progress_handle_id = None

        # playing 表示播放器是否正在按时间戳推进。
        self.playing = False

        # playback_after_id 保证任意时刻最多只有一个播放定时器。
        self.playback_after_id = None

        self._playback_clock = None
        self._playback_frames = None

        # current_page 标记当前可见工作页，用于暂停隐藏页面的图片解码和定时刷新。
        self.current_page = "record"

        # ------------------------------- 录制区域选择状态 -------------------------------

        # desktop_viewport_rect 保存当前已提交给录制器的截图边界，格式为 (left, top, right, bottom)。
        # 四个值属于 Windows 虚拟桌面物理像素坐标而非 Canvas 坐标，左侧/上方副屏可产生负数。
        # 边界采用左闭右开区间；None 表示尚未根据 Canvas 生成默认区域，也没有确认过桌面选区。
        self.desktop_viewport_rect: tuple[int, int, int, int] | None = None

        # desktop_selector 存在期间主窗口隐藏，透明顶层独占桌面取框交互。
        self.desktop_selector: DesktopRegionSelector | None = None

        # desktop_selector_transition_after_id 串行等待主窗口隐藏或取框层销毁后的桌面合成。
        self.desktop_selector_transition_after_id = None

        # owner_state 保存取框前 normal/zoomed 状态，关闭透明层后按原样恢复主窗口。
        self.desktop_selector_owner_state = "normal"

        # 显示器物理矩形用于主界面桌面预览，打开取框层时还会重新枚举一次。
        self.desktop_monitor_rectangles = desktop_monitor_rectangles(self.root)

        # record_desktop_image 保存取框开始前的完整虚拟桌面 RGB 快照，不写入录制目录。
        self.record_desktop_image: Image.Image | None = None

        # record_desktop_snapshot_bounds 绑定快照对应的显示器物理坐标布局。
        self.record_desktop_snapshot_bounds: tuple[int, int, int, int] | None = None

        # record_desktop_photo 保存当前录制预览 Canvas 使用的 Tk 图片强引用。
        self.record_desktop_photo: ImageTk.PhotoImage | None = None

        # record_viewport_render_after_id 合并窗口连续缩放产生的桌面快照重绘。
        self.record_viewport_render_after_id = None

        # ------------------------------- 录制页面 Tk 状态 -------------------------------
        # StringVar/BooleanVar 是输入控件与业务配置之间的唯一状态源，控件修改会立即反映到这些变量。

        # output_dir 是新录制或续录写入 session.json、steps.jsonl 和 frames/ 的目录。
        self.output_dir = tk.StringVar(value=str(args.output_dir))

        # session_dir 是标注页当前打开的会话目录，未指定时与录制输出目录一致。
        self.session_dir = tk.StringVar(value=str(args.session_dir or args.output_dir))

        # system_prompt 是整个录制会话唯一的系统级模型定位；续录会覆盖目录中的旧值。
        self.system_prompt = tk.StringVar(value=args.system_prompt)

        # annotation_hotkey 从用户级偏好恢复；会话启动后可在录制浮层设置中继续修改。
        annotation_preferences = load_live_annotation_preferences()
        self.recording_annotation_hotkey = tk.StringVar(
            value=annotation_preferences.hotkey
        )

        # output_mode 在续录现有目录和覆盖后从第 0 帧开始之间切换。
        self.output_mode = tk.StringVar(
            value="overwrite" if args.overwrite else "continue"
        )

        from guipilot.window_policy import DEFAULT_PREDICTION_WINDOW_MS

        self.recording_prediction_window_ms = tk.StringVar(
            value=str(getattr(args, "recording_prediction_window_ms", DEFAULT_PREDICTION_WINDOW_MS))
        )
        self.recording_mouse_move_interval_ms = tk.StringVar(
            value=str(getattr(args, "recording_mouse_move_interval_ms", DEFAULT_MOUSE_MOVE_INTERVAL_MS))
        )
        self.recording_continuous_capture_fps = tk.StringVar(
            value=str(
                getattr(
                    args,
                    "recording_continuous_capture_fps",
                    DEFAULT_CONTINUOUS_CAPTURE_FPS,
                )
            )
        )
        self.recording_capture_max_buffer_mib = tk.StringVar(
            value=str(
                getattr(
                    args,
                    "recording_capture_max_buffer_mib",
                    DEFAULT_CAPTURE_MAX_BUFFER_MIB,
                )
            )
        )

        # status 是三个工作页共用的底部状态栏文本。
        self.status = tk.StringVar(value="就绪")

        # ------------------------------- 标注页面 Tk 状态 -------------------------------

        # current_task_text 是标注页当前选中任务区间的任务文本。
        self.current_task_text = tk.StringVar(value="")


        # frame_intent_text 是当前单帧意图编辑框的文本。
        self.frame_intent_text = tk.StringVar(value="")

        # ------------------------------- 训练页面 Tk 状态 -------------------------------

        # training_action_space 决定训练动作使用绝对指针坐标还是相对鼠标位移。
        self.training_action_space = tk.StringVar(value="absolute_pointer")

        # training_session_dirs 保存一个或多个待构建训练样本的录制会话目录。
        self.training_session_dirs = tk.StringVar(
            value=str(args.training_session_dirs or args.session_dir or args.output_dir)
        )

        # training_model_path 是生产训练加载的本地 Qwen 模型目录。
        form_defaults = training_form_defaults(args)
        self.training_initial_frozen_compute = getattr(args, "training_frozen_compute", "bf16")
        self.training_model_path = tk.StringVar(
            value=str(form_defaults["model_path"])
        )

        # 未显式指定训练输出目录时，为本次启动生成新的默认目录。
        training_output_dir = args.training_output_dir or default_training_output_dir()

        # training_output_dir 保存指标与可恢复检查点的输出位置。
        self.training_output_dir = tk.StringVar(value=str(training_output_dir))

        # training_target_epochs 是训练计划最终要完成的总轮数。
        self.training_target_epochs = tk.StringVar(
            value=str(
                args.training_target_epochs
                if args.training_target_epochs is not None
                else TRAINING_DEFAULTS.target_epochs
            )
        )

        # training_max_context_tokens 限制单条训练样本的完整上下文长度。
        self.training_max_context_tokens = tk.StringVar(value=str(form_defaults["max_context_tokens"]))

        # R 是常驻层数与重算段宽共同使用的唯一配置。
        self.training_max_resident_layers = tk.StringVar(
            value=str(form_defaults["max_resident_layers"])
        )

        # training_pinned_frozen_parameter_gb 限制冻结参数可使用的 CPU 锁页内存。
        self.training_pinned_frozen_parameter_gb = tk.StringVar(
            value=str(args.training_pinned_frozen_parameter_gb)
        )

        self.training_full_save_interval_windows = tk.StringVar(value=str(form_defaults["full_save_interval_windows"]))

        # training_learning_rate 是 CPU AdamW 更新 LoRA 和常驻参数时使用的学习率。
        self.training_learning_rate = tk.StringVar(value=str(form_defaults["learning_rate"]))

        # training_micro_batch_size 是每个真实训练 Batch 的最大样本行数。
        self.training_micro_batch_size = tk.StringVar(
            value=str(
                args.training_micro_batch_size
                if args.training_micro_batch_size is not None
                else TRAINING_DEFAULTS.micro_batch_size
            )
        )

        # training_gradient_accumulation_steps 是每次参数更新累计的 Batch 步数。
        self.training_gradient_accumulation_steps = tk.StringVar(
            value=str(
                args.training_gradient_accumulation_steps
                if args.training_gradient_accumulation_steps is not None
                else TRAINING_DEFAULTS.gradient_accumulation_steps
            )
        )

        # training_lora_rank 是 Qwen QKV LoRA Adapter 的秩。
        self.training_lora_rank = tk.StringVar(
            value=str(
                args.training_lora_rank if args.training_lora_rank is not None else TRAINING_DEFAULTS.lora_rank
            )
        )

        self.training_max_steps = tk.StringVar(value=str(form_defaults["max_steps"]))
        self.training_shared_mlp_lora_rank = tk.StringVar(value=str(form_defaults["shared_mlp_lora_rank"]))
        self.training_expert_lora_rank = tk.StringVar(value=str(form_defaults["expert_lora_rank"]))
        self.training_dense_mlp_lora_rank = tk.StringVar(value=str(form_defaults["dense_mlp_lora_rank"]))
        self.training_head_lora_rank = tk.StringVar(value=str(form_defaults["head_lora_rank"]))
        self.training_native_vision_checkpointing = tk.BooleanVar(value=form_defaults["native_vision_checkpointing"])
        self.training_train_start_tokens = tk.BooleanVar(value=form_defaults["train_start_tokens"])
        # A user/app choice must survive Continue; untouched forms may inherit
        # the checkpoint's saved loss policy without importing the trainer.
        self.training_train_start_tokens_explicit = getattr(args, "training_train_start_tokens", None) is not None
        self.training_loss_weighting = tk.StringVar(value=form_defaults["loss_weighting"])
        self.training_loss_weighting_label = tk.StringVar(value=training_loss_weighting_label_for_value(
            form_defaults["loss_weighting"]))
        self.training_loss_weighting_explicit = getattr(args, "training_loss_weighting", None) is not None
        self.training_training_mode = tk.StringVar(value=form_defaults["training_mode"])
        self.training_training_mode_label = tk.StringVar(value=TRAINING_MODE_LABELS[form_defaults["training_mode"]])
        self.training_training_mode_explicit = getattr(args, "training_training_mode", None) is not None
        self.training_inherit_optimizer = tk.BooleanVar(value=form_defaults["inherit_optimizer"])
        self.training_start_new_data_phase = tk.BooleanVar(
            value=bool(getattr(args, "training_start_new_data_phase", False)))

        # training_debug_profile 控制训练步骤耗时与显存采样是否启用。
        self.training_debug_profile = tk.BooleanVar(
            value=bool(args.training_debug_profile)
        )

        # training_profile_steps 限制详细 Profile 覆盖训练开始后的前 N 步。
        self.training_profile_steps = tk.StringVar(
            value=str(
                args.training_profile_steps
                if args.training_profile_steps is not None
                else TRAINING_DEFAULTS.profile_steps
            )
        )

        # training_metrics_path 允许显式指定训练指标 JSONL，空值时由输出目录推导。
        self.training_metrics_path = tk.StringVar(
            value=""
            if args.training_metrics_path is None
            else str(args.training_metrics_path)
        )

        # training_progress_text 是训练页进度条旁展示的完成比例文本。
        self.training_progress_text = tk.StringVar(value="未开始")

        # training_status_text 是训练页当前阶段或异常摘要。
        self.training_status_text = tk.StringVar(value="等待训练")

        # training_latest_full_save_text 保存最近一次完整检查点日志的紧凑摘要。
        self.training_latest_full_save_text = "-"

        # ------------------------------- 训练数据摘要异步缓存 -------------------------------
        # cache_key 同时绑定目录、监督策略和 session/steps 文件版本，录制内容变化后不会继续展示旧摘要。
        self.training_summary_cache_key: tuple[object, ...] = ()

        # training_summary_cache 保存最近一次成功构建的训练数据规模与时间轴摘要。
        self.training_summary_cache = None

        # pending_key 标识正在计算的版本；Tk 重绘期间不会为同一版本重复启动线程。
        self.training_summary_pending_key: tuple[object, ...] | None = None

        # generation 让较早启动但较晚完成的 worker 无法覆盖新目录的摘要。
        self.training_summary_generation = 0

        # threads 保留仍在读取 session 的历代 worker，关闭窗口时可以统一回收。
        self.training_summary_threads: list[threading.Thread] = []

        # error 只保存最近一次摘要失败原因，界面仍可使用会话数量绘制降级时间轴。
        self.training_summary_error = ""

        # requested_key 始终记录界面最近一次所需摘要；已有 worker 时只更新请求，不并发启动全量扫描。
        self.training_summary_requested_key: tuple[object, ...] = ()

        # ------------------------------- 训练指标读取与页面刷新 -------------------------------

        # metrics_cache_key 绑定指标文件大小、mtime 和尾行数量，文件变化时才重新解析。
        self.training_metrics_cache_key: tuple[object, ...] | None = None

        # training_metrics_cache 保存一次解析后供三个训练图表共同读取的记录。
        self.training_metrics_cache: tuple[dict[str, Any], ...] = ()

        # training_metrics_poll_after_id 是训练指标定时轮询的 Tk after 句柄。
        self.training_metrics_poll_after_id = None

        # training_page_render_after_id 合并同一事件循环内重复发起的训练页重绘。
        self.training_page_render_after_id = None

        # ------------------------------- 训练进程停止状态 -------------------------------

        # training_stop_requested 防止用户连续点击停止而重复发送终止请求。
        self.training_stop_requested = False

        # ------------------------------- 训练日志跨线程合并 -------------------------------

        # training_output_lock 保护训练 stdout worker 与 Tk 主线程之间的合并缓冲区。
        self.training_output_lock = threading.Lock()

        # pending_training_output_lines 只保留最近一批待显示日志，避免无限堆积 Tk 回调。
        self.pending_training_output_lines: tuple[str, ...] = ()

        # training_output_callback_pending 保证任意时刻最多排队一个日志刷新回调。
        self.training_output_callback_pending = False

        # ------------------------------- 回放输入可视化缓存 -------------------------------

        # mouse_warning_text 保存当前回放帧的鼠标越界说明，空字符串表示坐标合法。
        self.mouse_warning_text = ""

        # mouse_tooltip 引用当前越界提示顶层窗口，None 表示未显示。
        self.mouse_tooltip = None

        # keyboard_render_signature 缓存键集合和 Canvas 宽度，回放中状态不变时不重复创建整套键帽 item。
        self.keyboard_render_signature: tuple[tuple[str, ...], int] | None = None

        # ------------------------------- 构建界面并启动回调泵 -------------------------------

        # 所有状态字段就绪后一次性构建三个工作页及其控件。
        self._init_execution_state(args)
        self._build_ui()
        self._init_recording_directory(args)

        # 启动 Tk 主线程回调泵；后台线程不再直接调用 root.after。
        self.ui_callback_after_id = self.root.after(25, self._drain_ui_callbacks)

        # ------------------------------- 选择首次工作页 -------------------------------

        # start_tab 是命令行显式指定的首次工作页。
        start_tab = args.start_tab

        # 未指定 start_tab 时，传入会话目录则进入标注页，否则进入录制页。
        initial_page = start_tab or (
            "review" if args.session_dir is not None else "record"
        )

        # 页面先完成 pack 后再触发首次渲染；训练/录制起始页不会为隐藏标注页读取完整时间轴。
        self.root.after(0, lambda page=initial_page: self.switch_page(page))

    def _build_ui(self) -> None:
        """构造全局导航、四个工作页、状态栏和应用级事件绑定。"""

        # ------------------------------- 配置统一主题 -------------------------------

        # 先配置统一主题，再创建任何 ttk 控件。
        self._setup_style()

        # ------------------------------- 顶部导航与页面容器 -------------------------------

        self.nav_items = {}
        self.page_frames = {}
        self._brand_image = ImageTk.PhotoImage(glyph("brand", SURFACE, 43), master=self.root)
        self.root.iconphoto(True, self._brand_image)
        header = tk.Canvas(self.root, height=66, background=MIDNIGHT, highlightthickness=0, bd=0)
        header.pack(fill="x")
        header.pack_propagate(False)
        def header_resize(event):
            if event.width < 4 or event.height < 4:
                return
            header.delete("art")
            header.ribbon = ImageTk.PhotoImage(silk(event.width, event.height, "header"), master=header)
            header.create_image(0, 0, anchor="nw", image=header.ribbon, tags="art")
            header.tag_lower("art")

        header.bind("<Configure>", header_resize)
        header.create_image(43, 33, image=self._brand_image)
        header.create_text(76, 32, text="GuiPilot", fill="#F7F8FF", font=("Segoe UI", -25, "bold"), anchor="w")
        header.create_line(203, 18, 203, 48, fill="#384267")
        nav = tk.Frame(header, background=MIDNIGHT)
        header.create_window(224, 33, window=nav, anchor="w")
        for key, label in (("record", "录制"), ("review", "标注"),
                           ("training", "训练"), ("execution", "执行")):
            self._make_nav_item(nav, key, label)
        self.content_root = tk.Frame(self.root, background=CANVAS)
        self.content_root.pack(fill="both", expand=True)
        self.page_frames = {key: tk.Frame(self.content_root, background=CANVAS) for key in PAGE_COLORS}
        for key, page in self.page_frames.items():
            page.workbench_page = key
        self.record_tab = self.page_frames["record"]
        self.review_tab = self.page_frames["review"]
        self.training_tab = self.page_frames["training"]
        self.execution_tab = self.page_frames["execution"]

        # ------------------------------- 一次构造完整工作区 -------------------------------

        # 构造录制配置和桌面选区预览。
        self._build_record_tab()

        # 构造标注播放器、检查器和关键帧画廊。
        self._build_review_tab()

        # 构造训练配置、指标图表和进程状态栏。
        self._build_training_tab()
        self.window_review.connect()
        self._build_execution_tab()

        # __init__ 会根据 CLI start_tab 再切换；这里先建立稳定初始页。
        self.switch_page("record")

        # ------------------------------- 底部全局状态栏 -------------------------------

        footer = tk.Frame(self.root, background=SURFACE)
        footer.pack(fill="x")
        tk.Frame(footer, height=1, background=BORDER).pack(fill="x")
        self._page_indicator = tk.Canvas(footer, width=10, height=10,
                                         background=SURFACE, bd=0, highlightthickness=0)
        self._page_indicator.pack(side="left", padx=(21, 0))
        self._page_indicator.create_oval(1, 1, 9, 9, fill=PAGE_COLORS[self.current_page][1],
                                         outline="", tags="page")
        self.page_status_label = ttk.Label(footer, textvariable=self.status, anchor="w",
                                          padding=(8, 5, 20, 5), style="Status.TLabel")
        self.page_status_label.pack(side="left", fill="x", expand=True)

        # ------------------------------- 应用级键盘导航 -------------------------------

        # 全局方向键仅在标注页且焦点不位于输入控件时生效。
        self.root.bind_all("<Left>", self.on_review_previous_frame_key, add="+")
        self.root.bind_all("<Right>", self.on_review_next_frame_key, add="+")
        self.root.bind_all(
            "<Control-Left>", self.on_review_previous_input_down_key, add="+"
        )
        self.root.bind_all(
            "<Control-Right>", self.on_review_next_input_down_key, add="+"
        )

        # ------------------------------- 统一关闭入口 -------------------------------

        # 关闭窗口必须经过统一资源回收入口。
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _post_ui_callback(self, callback: Callable[[], None]) -> None:
        """把后台完成回调放入 Tk 主线程消费的线程安全队列。"""

        # ------------------------------- 发布主线程回调 -------------------------------

        # 后台线程只向线程安全队列写入 callable；Tk widget 永远由主线程操作。
        # 关闭期间暂停 drain 但保留少量完成回调，若关闭因保存超时被取消，进程/缓存状态仍能正常收敛。
        self.ui_callback_queue.put(callback)

    def _drain_ui_callbacks(self) -> None:
        """在 Tk 主线程分批消费后台线程发布的完成回调。"""

        # ------------------------------- 消费当前定时任务 -------------------------------

        # 当前 after 已经触发，先清空 ID，便于 on_close 判断是否需要取消。
        self.ui_callback_after_id = None

        # ------------------------------- 拒绝关闭期回调 -------------------------------

        # 窗口关闭流程已经接管资源状态时不再执行界面更新。
        if self._closing:
            return

        # ------------------------------- 分批执行队列回调 -------------------------------

        # 单轮最多执行 256 个回调，避免大量训练日志长期占住 Tk 事件循环。
        for _index in range(256):
            try:
                # get_nowait 不阻塞 Tk 主线程；队列为空时立即结束本轮。
                callback = self.ui_callback_queue.get_nowait()
            except queue.Empty:
                break

            try:
                # 所有可能访问 Tk 控件的代码只在这里的主线程执行。
                callback()
            except Exception as exc:
                # UI 回调异常显示在底部状态栏，但不终止后续回调泵。
                self.status.set(f"界面后台任务失败：{exc}")

        # ------------------------------- 调度下一轮消费 -------------------------------

        # 以短周期继续轮询，兼顾线程安全和界面响应速度。
        if not self._closing:
            self.ui_callback_after_id = self.root.after(25, self._drain_ui_callbacks)

    def _setup_style(self) -> None:
        """配置工作台使用的 ttk 主题、文字、按钮和输入控件样式。"""

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=(FONT, 9), foreground=TEXT, background=SURFACE)
        style.configure("App.TFrame", background=CANVAS)
        for name in ("Rail.TFrame", "Panel.TFrame", "TNotebook"):
            style.configure(name, background=SURFACE, borderwidth=0)
        for name in ("Muted.TLabel", "RailMuted.TLabel", "Status.TLabel"):
            style.configure(name, foreground=MUTED, background=SURFACE)
        style.configure("PanelTitle.TLabel", foreground=INK, font=(FONT, 11, "bold"))
        for name, primary in (("TButton", False), ("Compact.TButton", False), ("Primary.TButton", True)):
            face = ACCENT if primary else SURFACE
            fg = SURFACE if primary else TEXT
            style.configure(name, background=face, foreground=fg, bordercolor=ACCENT if primary else FIELD_EDGE,
                            lightcolor=face, darkcolor=face, relief="flat", padding=(10, 6), focuscolor=ACCENT)
            style.map(name, background=[("disabled", SUBTLE), ("pressed", ACCENT_HOVER if primary else TINT),
                                        ("active", ACCENT_HOVER if primary else SUBTLE)],
                      foreground=[("disabled", MUTED), ("active", fg)])
        for name in ("TEntry", "TCombobox"):
            style.configure(name, fieldbackground=SURFACE, foreground=INK, background=SURFACE,
                            bordercolor=FIELD_EDGE, lightcolor=SURFACE, darkcolor=SURFACE, padding=(7, 5))
            style.map(name, bordercolor=[("focus", ACCENT)], fieldbackground=[("readonly", SURFACE)])
        style.configure("TLabelframe", background=SURFACE, bordercolor=BORDER)
        style.configure("TLabelframe.Label", foreground=MUTED, background=SURFACE)
        for name in ("TRadiobutton", "TCheckbutton"):
            style.configure(name, foreground=TEXT, background=SURFACE, indicatorcolor=SURFACE)
            style.map(name, background=[("active", SURFACE)], indicatorcolor=[("selected", ACCENT)])
        for orient in ("Vertical", "Horizontal"):
            name = orient + ".TScrollbar"
            style.configure(name, gripcount=0, arrowsize=10, troughcolor=SUBTLE,
                            bordercolor=SUBTLE, arrowcolor=MUTED, background=FIELD_EDGE,
                            lightcolor=FIELD_EDGE, darkcolor=FIELD_EDGE)
            style.map(name, background=[("pressed", MUTED), ("active", "#ACBCD1")])

    def _make_nav_item(self, parent: tk.Misc, key: str, label: str) -> None:
        """A fixed hit area keeps the tab in place when its font weight changes."""
        width, height = 105, 42
        glow, _, _ = PAGE_COLORS[key]
        tab = tk.Canvas(parent, width=width, height=height, bd=0, background=MIDNIGHT,
                        cursor="hand2", takefocus=1, highlightthickness=0)
        tab.pack(side="left", padx=3)
        images = {color: ImageTk.PhotoImage(glyph(key, color, 20), master=tab)
                  for color in ("#ADB9DE", glow)}
        hovered = False

        def draw(_event=None):
            active = self.current_page == key
            focus = tab.focus_get() == tab
            tab.delete("all")
            if active or hovered or focus:
                face = pill(width, height, "#34406E" if active else "#212947",
                            "#252956" if active else "#212947", radius=12,
                            edge=glow if focus else "#555B8D" if active else None)
                tab.face = ImageTk.PhotoImage(face, master=tab)
                tab.create_image(0, 0, anchor="nw", image=tab.face)
            tab.create_image(29, height//2, image=images[glow if active or hovered else "#ADB9DE"])
            tab.create_text(48, height//2, anchor="w", text=label, fill=SURFACE if active or hovered else "#D2DAF3",
                            font=(FONT, -16, "bold" if active else "normal"))
            if active:
                tab.create_line(37, height-2, 68, height-2, width=3, capstyle="round", fill=glow)

        def hover(value):
            nonlocal hovered
            hovered = value
            draw()

        def activate(_event):
            self.switch_page(key)
            return "break"

        for action in ("<Button-1>", "<Return>", "<space>"):
            tab.bind(action, activate)
        tab.bind("<Enter>", lambda _e: hover(True))
        tab.bind("<Leave>", lambda _e: hover(False))
        tab.bind("<FocusIn>", draw)
        tab.bind("<FocusOut>", draw)
        self.nav_items[key] = draw

    def switch_page(self, key: str) -> None:
        """切换唯一可见工作页，并暂停或恢复对应后台展示任务。"""

        # ------------------------------- 校验目标页面 -------------------------------

        # 未注册页面是内部调用错误，不能静默显示空工作区。
        if key not in self.page_frames:
            raise ValueError(f"unknown desktop page: {key}")

        # ------------------------------- 暂停离开的标注页 -------------------------------

        # 离开标注页时暂停所有纯展示解码；隐藏页不能继续与录制或训练争用 CPU、磁盘和图片内存。
        previous_page = self.current_page

        # 只有真正从标注页切向其它页面时需要释放展示资源。
        if previous_page == "review" and key != "review":
            self.suspend_review_visual_work()

        # ------------------------------- 切换页面布局 -------------------------------

        # current_page 同时控制标注快捷键和画廊滚动重绘。
        self.current_page = key

        # 所有页面先隐藏，再显示目标页，避免重复 pack 累积布局状态。
        for page in self.page_frames.values():
            # pack_forget 仅移出布局，不销毁页面及其业务状态。
            page.pack_forget()

        # 目标页占满导航栏和状态栏之间的工作区。
        self.page_frames[key].pack(fill="both", expand=True)

        # ------------------------------- 同步导航视觉状态 -------------------------------

        for draw in self.nav_items.values():
            draw()
        if hasattr(self, "_page_indicator"):
            self._page_indicator.itemconfigure("page", fill=PAGE_COLORS[key][1])
        self._bind_page_status()

        # ------------------------------- 激活训练页 -------------------------------

        # 训练摘要可能加载模型数据模块，只在训练页真正可见后执行一次空闲回调。
        if key == "training":
            # 已存在待执行重绘时先取消，快速切页不会重复构建图表。
            if self.training_page_render_after_id is not None:
                try:
                    self.root.after_cancel(self.training_page_render_after_id)
                except Exception:
                    # 回调已开始或 Tk 正在销毁时无需继续取消。
                    pass

            # Tk 空闲后再读取指标和训练摘要，先让页面布局完成。
            self.training_page_render_after_id = self.root.after_idle(
                self._render_training_page
            )

        # ------------------------------- 激活标注页 -------------------------------

        # 标注页重新显示时提交后台画廊的最新状态；隐藏期间不做无效 Canvas 重绘。
        elif key == "review":
            if self.window_review._removing:
                return  # The progress overlay owns the viewer until the file swap completes.
            self.window_review.activate()
            # 尚未载入审核数据时按需触发首次 CLI 会话目录载入。
            if self.review_state is None:
                # CLI 显式 session-dir 仅在用户真正进入标注页时自动载入一次。
                if (
                    self.initial_review_load_pending
                    and self.review_load_pending_dir is None
                ):
                    # 首次请求只消费一次。
                    self.initial_review_load_pending = False

                    # 读取当前 session_dir 指向的会话。
                    self.load_session()

            # 隐藏页后台载入完成后，首次可见时才创建重型图片资源。
            elif self.review_render_pending:
                # 隐藏页载入结果首次可见时才创建画廊缓存、PhotoImage 和全部检查器 Canvas 对象。
                self.review_render_pending = False

                # 页面重新进入活动展示状态。
                self.review_visuals_suspended = False

                # 根据当前关键帧间隔重建画廊索引和缓存任务。
                self.rebuild_gallery(preserve_selection=bool(self.gallery_selection))

                # 首次显示当前步骤，不重复触发已经安排的画廊重绘。
                self.render_selected_step(redraw_gallery=False)

                # recovery_text 只在载入时恢复过待提交编辑时追加提示。
                recovery_text = (
                    " | 已处理上次中断的历史段操作"
                    if self.review_recovered_pending_edits
                    else ""
                )

                # 正常界面只汇总canonical决策，不暴露原始轮询时间轴。
                self.status.set(
                    f"决策视图已载入 | 目录：{self.review_state.session_dir} | "
                    f"决策：{len(self.review_state.decision_by_source)} | "
                    f"关键画面：{len(self.review_state.navigation_steps)}"
                    + (" | 素材正在使用，只读浏览" if self.review_state.read_only else "")
                    + recovery_text
                )

            # 审核数据仍在内存，但离页时已经释放展示图片资源。
            elif self.review_visuals_suspended:
                # 离页时只释放展示资源；原审核数据和磁盘缩略图仍有效，恢复构建会快速跳过新鲜缓存。
                self.review_visuals_suspended = False

                # 恢复磁盘缩略图检查与缺失项构建。
                self._start_gallery_cache_build()

                # 重建当前播放器、检查器和画廊可见内容。
                self.render_selected_step()

            # 页面始终可见且资源未暂停时只刷新当前步骤。
            else:
                self.render_selected_step()

                # 缓存消息由 worker 和主线程共同维护，读取时需要持锁。
                with self.gallery_cache_lock:
                    gallery_message = str(self.gallery_cache_message)

                # 非空消息同步到底部状态栏。
                if gallery_message:
                    self.status.set(gallery_message)

    def _bind_page_status(self):
        if not hasattr(self, "page_status_label"):
            return
        status = self.status
        if self.current_page == "training":
            status = self.training_status_text
        self.page_status_label.configure(textvariable=status)

    def suspend_review_visual_work(self) -> None:
        """离开标注页时停止纯展示任务并释放所有 Tk/Pillow 图片引用。"""
        if getattr(self, "window_review", None) is not None:
            self.window_review.pause()
        self._end_gallery_drag()

        # ------------------------------- 停止标注页定时任务 -------------------------------

        # 播放链先停止，隐藏页面不能继续推进 selected_step 或创建播放器图片。
        self.playing = False

        # 取消唯一播放 Tick。
        self._cancel_playback_tick()

        # 以下 after 都只服务标注页视觉展示。
        for attr_name in (
            "player_resize_after_id",
            "player_preload_after_id",
            "gallery_render_after_id",
            "gallery_scroll_after_id",
            "gallery_cache_poll_after_id",
            "gallery_cache_restart_after_id",
        ):
            # 读取当前 Tk after 句柄。
            after_id = getattr(self, attr_name, None)

            # 未登记的任务直接跳过。
            if after_id is None:
                continue

            try:
                # 取消尚未触发的展示回调。
                self.root.after_cancel(after_id)
            except Exception:
                # 回调可能已经进入 Tk 事件队列；清空本地 ID 后，各入口仍会根据 current_page/_closing 拒绝重启。
                pass

            # 无论取消是否成功都清除 Python 句柄；入口还会检查 current_page。
            setattr(self, attr_name, None)

        # ------------------------------- 取消后台缩略图构建 -------------------------------
        # worker 在当前图片解码结束后观察 cancellation；磁盘上已经完成的原子缓存继续保留。
        if self.gallery_cache_cancel_event is not None:
            # 协作式取消在当前 Pillow 解码返回后生效。
            self.gallery_cache_cancel_event.set()

        with self.gallery_cache_lock:
            # 旧 worker 的 finally 看到 cancel 后不会再发布进度，这里同步收敛隐藏页状态。
            self.gallery_cache_building = False

            # 返回标注页后可重新启动，不把暂停误报为失败。
            self.gallery_cache_message = "画廊缓存已暂停"

        # ------------------------------- 释放展示图片引用 -------------------------------
        clear_image_reference_collections(
            # 待预载 Step 队列。
            player_preload_queue=self.player_preload_queue,
            # 播放器 PhotoImage LRU。
            player_photo_cache=self.player_photo_cache,
            # 当前画廊 Canvas 可见图片引用。
            gallery_photos=self.gallery_photos,
            # 画廊 PhotoImage LRU。
            gallery_photo_cache=self.gallery_photo_cache,
        )

        # 当前播放器图片强引用单独释放。
        self.player_photo = None

        # mouse_tooltip 是独立 Toplevel，页面 pack_forget 不保证触发 Label/Canvas 的 Leave 事件。
        self.hide_mouse_warning_tooltip()

        # Canvas item 在返回标注页时会完整重绘；隐藏期间直接删除可解除 Tcl 对图片名称的引用。
        self.player_canvas.delete("all")
        self.gallery_canvas.delete("all")

        # 有会话时标记返回页面需要恢复视觉资源。
        self.review_visuals_suspended = self.review_state is not None

    def on_close(self) -> None:
        """安全收敛定时器、标注事务、录制/训练进程和后台 Worker 后销毁窗口。"""
        if getattr(getattr(self, "window_review", None), "_removing", False):
            self.status.set("正在删除历史段，请等待完成后再关闭工作台")
            return

        # ------------------------------- 进入幂等关闭状态 -------------------------------

        # close 幂等；第一次进入后暂停主线程回调泵，后台线程只可把完成状态留在安全队列中。
        if self._closing:
            return
        if not ExecutionPageMixin._execution_close_gate(self):
            return

        # 后续回调入口据此拒绝创建新视觉资源或任务。
        self._closing = True
        if (getattr(self, "training_launch_preflight_pending", False)
                or getattr(self, "training_launch_preflight_process", None) is not None):
            TrainingPageMixin._cancel_training_launch_preflight(self)

        # ------------------------------- 取消 Tk 定时任务 -------------------------------

        # 先停止播放器状态机。
        self.playing = False

        # 取消唯一播放 Tick。
        self._cancel_playback_tick()

        # 逐项取消应用其余 after/after_idle 回调。
        for attr_name in (
            "ui_callback_after_id",
            "recording_process_poll_after_id",
            "desktop_selector_transition_after_id",
            "record_viewport_render_after_id",
            "player_resize_after_id",
            "player_preload_after_id",
            "gallery_render_after_id",
            "gallery_scroll_after_id",
            "gallery_cache_poll_after_id",
            "gallery_cache_restart_after_id",
            "training_page_render_after_id",
            "_training_resource_after",
            "execution_poll_after_id",
            "review_load_restart_after_id",
        ):
            # 读取属性中保存的 Tk after ID。
            after_id = getattr(self, attr_name, None)

            # None 表示该任务当前未登记。
            if after_id is None:
                continue

            try:
                # 取消尚未进入事件队列的回调。
                self.root.after_cancel(after_id)
            except Exception:
                # 回调已触发或窗口正在销毁时句柄可能失效。
                pass

            # 清除 Python 句柄，取消关闭后可按需重建。
            setattr(self, attr_name, None)

        # 指标轮询由独立 helper 保证幂等取消。
        self._stop_training_metrics_poll()

        # ------------------------------- 通知后台读取任务取消 -------------------------------

        # 通知画廊 worker 停止解码并禁止发布旧 session 缓存。
        if self.gallery_cache_cancel_event is not None:
            self.gallery_cache_cancel_event.set()

        # 中止可能仍在逐行解析旧审核目录的 worker；线程会在当前 JSONL 行结束后退出。
        if self.review_load_cancel_event is not None:
            self.review_load_cancel_event.set()

        # ------------------------------- 保存尚未提交的交互编辑 -------------------------------

        # 当前流式事务必须完整结束；原文件虽由原子 replace 保护，但提前退出会丢失用户最后一次编辑。
        if self.steps_write_thread is not None and self.steps_write_thread.is_alive():
            # 状态栏说明关闭正在等待磁盘事务。
            self.status.set("正在保存最后的录制标注…")

            # 立即刷新状态文字，不进入完整事件循环。
            self.root.update_idletasks()

            # 后台事务通常只流式重写一个 JSONL；设置上限可避免磁盘或网络目录失效时永久阻塞界面关闭。
            self.steps_write_thread.join(timeout=STEP_WRITE_CLOSE_TIMEOUT_SECONDS)

            # 超时后不能销毁仍拥有待提交编辑的进程。
            if self.steps_write_thread.is_alive():
                # 正在执行的原子替换不能由 Python 安全中断；保留窗口和 worker，完成后用户可以再次关闭。
                self._closing = False

                # 恢复统一 UI 回调泵。
                self.ui_callback_after_id = self.root.after(
                    25, self._drain_ui_callbacks
                )

                # 关闭已取消时恢复被暂停的轻量后台工作；播放器仍保持暂停，避免状态继续跳动。
                if self.training_process is not None:
                    self._start_training_metrics_poll()

                # 恢复关闭前可能被取消的会话载入请求。
                self._resume_session_load_after_cancelled_close()

                # 标注页可见时恢复缩略图任务。
                if self.review_state is not None and self.current_page == "review":
                    self._start_gallery_cache_build()

                # 明确说明窗口为何仍保留。
                self.status.set("关闭已取消：仍在保存录制标注")

                # 用户可等待写盘完成后再次关闭。
                messagebox.showwarning(
                    "录制标注仍在保存",
                    "磁盘写入尚未在 10 秒内结束。窗口将继续保留，写入完成后请再次关闭。",
                )
                return

        # ------------------------------- 冻结尚未启动的待写队列 -------------------------------

        with self.steps_write_lock:
            # 列表保存每个 session 的 replacement 和乐观文件版本。
            pending_step_replacements_list = []

            # 队列按用户编辑顺序遍历。
            for session_dir, replacements in self.pending_step_replacements.items():
                # 每个恢复批次沿用原编辑版本；仅防御性缺失时才读取磁盘当前版本。
                expected_file_version = self.pending_step_expected_versions.get(
                    session_dir
                )
                if expected_file_version is None:
                    # 第二优先级是应用已知的最近成功提交版本。
                    expected_file_version = self.review_steps_file_versions.get(
                        session_dir
                    )

                if expected_file_version is None:
                    # 最后回退磁盘实时版本。
                    expected_file_version = recording_steps_file_version(session_dir)

                # 固化本 session 写任务。
                pending_step_replacements_list.append(
                    (session_dir, replacements, expected_file_version)
                )

            # 冻结待处理列表后再清空共享队列，关闭路径后续不再持有 steps_write_lock。
            pending_step_replacements = tuple(pending_step_replacements_list)

            # 共享队列清空，关闭路径成为这些快照的唯一所有者。
            self.pending_step_replacements.clear()
            self.pending_step_status.clear()
            self.pending_step_expected_versions.clear()

        # ------------------------------- 同步提交或保存恢复 Sidecar -------------------------------

        # recovery_failures 只记录“JSONL 和 sidecar 都写失败”的会话；这种情况禁止继续销毁窗口。
        recovery_failures: list[
            tuple[Path, dict[int, dict[str, Any]], tuple[int, int], str]
        ] = []
        for (
            session_dir,
            replacements,
            expected_file_version,
        ) in pending_step_replacements:
            try:
                # 首选直接把少量 replacement 流式提交到 steps.jsonl。
                patch_recording_steps(
                    session_dir,
                    replacements,
                    expected_file_version=expected_file_version,
                )
            except Exception as patch_error:
                try:
                    # 原时间轴保持完整时，把未提交编辑原子保存为下次载入可恢复的 sidecar。
                    save_pending_step_edits_recovery(
                        session_dir,
                        replacements,
                        expected_file_version=expected_file_version,
                    )
                except Exception as recovery_error:
                    # 两条持久化路径都失败时保留完整快照并取消关闭。
                    recovery_failures.append(
                        (
                            session_dir,
                            dict(replacements),
                            expected_file_version,
                            f"JSONL 写入失败：{patch_error}；恢复文件写入失败：{recovery_error}",
                        )
                    )

        if recovery_failures:
            # ------------------------------- 取消关闭并恢复待写状态 -------------------------------

            with self.steps_write_lock:
                # 把失败快照重新合并回共享待写队列。
                for (
                    session_dir,
                    replacements,
                    expected_file_version,
                    _message,
                ) in recovery_failures:
                    # 同一 session 复用现有待写字典。
                    pending_for_session = self.pending_step_replacements.setdefault(
                        session_dir, {}
                    )

                    # replacement 恢复到队列。
                    pending_for_session.update(replacements)

                    # 状态提示说明数据尚未安全落盘。
                    self.pending_step_status[session_dir] = "录制标注尚未保存"

                    # 保留原始乐观版本，禁止静默改绑新时间轴。
                    self.pending_step_expected_versions[session_dir] = (
                        expected_file_version
                    )

            # 重新开放后台回调泵；播放保持暂停，避免错误对话框关闭后状态继续跳动。
            self._closing = False

            # 恢复 Tk 回调泵。
            self.ui_callback_after_id = self.root.after(25, self._drain_ui_callbacks)

            # 训练仍在运行时恢复指标轮询；画廊缓存可从当前 session 重新开始构建。
            if self.training_process is not None:
                self._start_training_metrics_poll()

            # 恢复会话载入取消前的最后请求。
            self._resume_session_load_after_cancelled_close()

            # 恢复可见标注页缩略图任务。
            if self.review_state is not None and self.current_page == "review":
                self._start_gallery_cache_build()

            # 汇总每个无法保存的会话和双重错误。
            details = "\n".join(
                f"{session_dir}：{message}"
                for session_dir, _replacements, _expected_file_version, message in recovery_failures
            )

            # 状态栏和模态框同步说明安全关闭失败。
            self.status.set("关闭已取消：录制标注无法安全保存")
            messagebox.showerror(
                "无法安全关闭",
                "录制标注既无法写入时间轴，也无法创建恢复文件。窗口已保留，请检查磁盘空间和目录权限。\n\n"
                f"{details}",
            )
            return

        # ------------------------------- 优雅停止录制进程 -------------------------------

        # 列表收集无法确认退出的录制或训练进程。
        process_shutdown_failures: list[str] = []
        preflight_error = TrainingPageMixin._close_training_launch_preflight(self)
        if preflight_error:
            process_shutdown_failures.append(preflight_error)

        # ------------------------------- 停止录制进程 -------------------------------

        if self.recording_process is not None:
            # 先让 record_session flush 异步 PNG/JSONL 队列并正常结束录制。
            try:
                if self.active_control_file is not None:
                    # finish 命令要求 recorder 刷新 PNG/JSONL 队列并退出。
                    write_recorder_control_command(
                        self.active_control_file,
                        "finish",
                        control_generation=self.active_control_generation,
                    )

                # 等待录制器在宽限期内正常退出。
                self.recording_process.wait(
                    timeout=RECORDER_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS
                )
            except subprocess.TimeoutExpired:
                # 15 秒内仍未结束通常意味着 I/O 或子进程卡死，此时才强制终止完整进程树。
                try:
                    # 超时后终止完整录制进程树。
                    terminate_process_tree(self.recording_process)
                except Exception as exc:
                    process_shutdown_failures.append(f"录制进程无法终止：{exc}")
            except Exception as graceful_error:
                try:
                    # 控制命令或 wait 发生其它异常时同样尝试强制终止。
                    terminate_process_tree(self.recording_process)
                except Exception as terminate_error:
                    process_shutdown_failures.append(
                        f"录制进程结束失败：{graceful_error}；强制终止失败：{terminate_error}"
                    )

            # terminate_process_tree 即使没有抛错也必须以 poll 结果为最终依据。
            if self.recording_process.poll() is None and not any(
                message.startswith("录制进程") for message in process_shutdown_failures
            ):
                process_shutdown_failures.append("录制进程在终止请求后仍然运行")

        # ------------------------------- 停止训练进程 -------------------------------

        # 训练没有轻量控制协议，关闭客户端时直接终止训练进程树。
        if self.training_process is not None:
            try:
                # 若停止按钮线程仍在运行，此处会等待同一把锁；锁释放后 terminate_process_tree 会先检查 poll。
                with self.training_termination_lock:
                    # 与停止按钮线程串行终止同一进程树。
                    terminate_process_tree(self.training_process)
            except Exception as exc:
                process_shutdown_failures.append(f"训练进程无法终止：{exc}")

            # GPU 训练进程仍存活时绝不能销毁客户端并把资源泄漏到后台。
            if self.training_process.poll() is None and not any(
                message.startswith("训练进程") for message in process_shutdown_failures
            ):
                process_shutdown_failures.append("训练进程在终止请求后仍然运行")

        if process_shutdown_failures:
            # ------------------------------- 子进程仍存活时取消关闭 -------------------------------

            # 恢复正常运行状态。
            self._closing = False

            # 重启主线程回调泵。
            self.ui_callback_after_id = self.root.after(25, self._drain_ui_callbacks)

            # 恢复仍有意义的轮询任务；播放器保持暂停，避免错误对话框关闭后自动推进。
            if (
                self.recording_process is not None
                and self.recording_process.poll() is None
                and self.recording_worker_thread is None
            ):
                # 无 waiter 的录制进程由轻量 poller 继续观察。
                self._start_recording_process_poll()

            if (
                self.training_process is not None
                and self.training_process.poll() is None
            ):
                # 训练仍存活时恢复指标和退出轮询。
                self._start_training_metrics_poll()

            # 恢复会话载入请求。
            self._resume_session_load_after_cancelled_close()

            # 恢复可见画廊任务。
            if self.review_state is not None and self.current_page == "review":
                self._start_gallery_cache_build()

            # 合并全部进程终止错误。
            details = "\n".join(process_shutdown_failures)

            # 保留窗口和所有进程句柄，供用户重试。
            self.status.set("关闭已取消：后台进程仍在运行")
            messagebox.showerror(
                "无法安全关闭",
                "仍有录制或训练进程未能结束。窗口已保留，避免进程在后台继续占用输入设备、磁盘或 GPU。\n\n"
                f"{details}",
            )
            return

        # 子进程结束后 waiter/output reader 应很快退出；短暂 join 避免其持有文件句柄。
        # gallery_cache_threads 包含快速重建后仍在退出途中的历代 worker，不能只 join 最新引用。
        background_threads = (
            self.recording_worker_thread,
            self.training_worker_thread,
            getattr(self, "training_launch_preflight_thread", None),
            self.training_stop_thread,
            getattr(self, "execution_worker_thread", None),
            self.steps_write_thread,
            *self.review_load_threads,
            *self.gallery_cache_threads,
            *self.training_summary_threads,
        )

        # seen_thread_ids 防止同一个线程同时出现在专用字段和历代列表中而重复 join。
        seen_thread_ids: set[int] = set()

        # 逐个短暂等待后台线程释放文件和图片句柄。
        for thread in background_threads:
            # 跳过空引用和已经处理的同一线程。
            if thread is None or id(thread) in seen_thread_ids:
                continue

            # 记录对象身份。
            seen_thread_ids.add(id(thread))

            # 仅等待仍存活线程；daemon I/O 超时后不继续阻塞关闭。
            if thread is not None and thread.is_alive():
                thread.join(timeout=0.5)

        # ------------------------------- 销毁控制窗与根窗口 -------------------------------

        # 录制悬浮控制窗可能独立于主窗口存在。
        self.close_control_window()

        # 释放录制页持有的桌面截图和 Tk 图片，避免等待进程退出时依赖垃圾回收。
        self._release_record_desktop_snapshot()

        # 所有可确认资源收敛后销毁唯一 Tk 根窗口。
        self.root.destroy()


def run_desktop_app(args: argparse.Namespace) -> None:
    """配置物理像素坐标，构造工作台并进入唯一 Tk 事件循环。"""

    # ------------------------------- 启用物理像素坐标 -------------------------------

    # DPI awareness 必须先于首个 Tk 窗口，保证选区和截图使用同一物理像素坐标。
    if not configure_windows_dpi_awareness():
        raise RuntimeError("无法启用 Windows DPI 感知，录制选框与屏幕坐标可能错位")

    # ------------------------------- 构造并运行桌面应用 -------------------------------

    # 控制器构造全部工作页；mainloop 随后统一分发 Tk 事件。
    root = tk.Tk()

    # 应用对象由 Tk 控件回调和根窗口间接持有，无需额外全局引用。
    GuiRecorderDesktopApp(root, args)

    # 主线程进入 Tk 事件循环，直到统一 on_close 销毁根窗口。
    root.mainloop()
