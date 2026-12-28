"""录制器桌面客户端的兼容入口。

具体业务分别位于录制、审核、训练和桌面组件模块；本文件只保留 CLI、
延迟启动桌面界面以及原有公开符号的兼容导出。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from guipilot.config_defaults import TRAINING_DEFAULTS, default_recording_output_dir

from guipilot.capture import (
    PENDING_STEP_EDITS_RECOVERY_NAME,
    RecordingDirectoryLockedError,
    configure_windows_dpi_awareness,
    iter_recording_steps,
    load_recording_session,
    next_session_metadata_updated_at,
    recording_output_lock,
    validate_recording_step_payload,
    validate_session_payload,
)

from .constants import (
    DEFAULT_TRAINING_PINNED_FROZEN_PARAMETER_GB,
    MOUSE_BUTTON_ORDER,
    PROCESS_TERMINATION_TIMEOUT_SECONDS,
    RECORDER_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS,
    RECORD_SESSION_MODULE,
    STEP_WRITE_CLOSE_TIMEOUT_SECONDS,
    TASK_COLORS,
    TRAINING_MODE_EXCLUDE,
    TRAINING_MODE_INCLUDE,
    TRAINING_MODES,
    TRAINING_MODULE,
)
from .desktop_geometry import (
    clamp_desktop_rectangle,
    desktop_monitor_rectangles,
    snap_desktop_rectangle_edges,
    snap_moved_desktop_rectangle,
    virtual_screen_bounds,
    visible_window_snap_rectangles,
    windows_exclude_window_from_capture,
    windows_process_is_admin,
)
from .desktop_widgets import softened_hex_color
from .processes import terminate_process_tree, write_recorder_control_command
from .recording_config import (
    DEFAULT_CAPTURE_MAX_BUFFER_MIB,
    DEFAULT_CONTINUOUS_CAPTURE_FPS,
    DEFAULT_MOUSE_MOVE_INTERVAL_MS,
    RecorderLaunchConfig,
    RecordingPrefill,
    build_launch_config_from_values,
    build_record_session_argv,
    validate_capture_region,
    validate_recorder_launch_config,
)
from .review_data import (
    DesktopReviewState,
    ReviewSessionLoadCancelled,
    _append_human_input_diff,
    _human_input_event,
    _human_key_name,
    _human_mouse_button,
    _join_notes,
    _renumber_task_ranges,
    _renumber_training_ranges,
    _stats,
    action_preview_for_step,
    apply_training_segment,
    choose_task_color,
    clear_frame_intent_override,
    clear_frame_training_override,
    clear_image_reference_collections,
    derived_events_for_step,
    format_ms,
    gallery_cache_is_stale,
    gallery_keyframe_index_for_step,
    gallery_keyframe_indices,
    input_down_step_indices,
    intent_text_presets_from_session,
    load_desktop_review_state,
    normalize_task_ranges,
    normalize_training_mode,
    patch_recording_steps,
    patch_recording_steps_under_lock,
    prepend_failed_step_replacements,
    recording_steps_file_version,
    remove_intent_text_preset,
    remove_training_ranges,
    remove_training_ranges_from_session,
    resolved_training_validity,
    restore_pending_step_edits,
    save_pending_step_edits_recovery,
    set_frame_intent_override,
    set_frame_training_override,
    set_target_cursor_for_step,
    step_has_press_edge_target,
    step_is_input_down_navigation_target,
    target_input_state_for_step,
    target_step_index_for_step,
    toggle_target_input_down,
    training_action_space_from_session,
    training_exclusion_ranges,
    upsert_intent_text_preset,
    upsert_training_segment,
    write_recording_session_metadata,
    write_recording_session_metadata_under_lock,
    write_task_ranges,
    write_training_action_space,
)
from .training_ui import (
    _compact_training_artifact_line,
    _format_int_field,
    _format_seconds_field,
    _metrics_payload_has_profile_stage_seconds,
    _read_text_tail_lines,
    build_production_training_command,
    default_training_output_dir,
    inspect_session_training_sequence,
    summarize_training_metrics_bottlenecks,
    training_memory_rows_from_metrics,
    training_profile_config_line,
    training_profile_summary_lines_from_records,
    training_sequence_summary_cache_key,
    training_status_from_output_lines,
    training_step_time_lines_from_metrics,
)

# ------------------------------- 兼容公共接口 -------------------------------

# app 曾是录制器单文件实现；拆分后通过显式导出表维持原有测试、脚本和第三方调用入口。
__all__ = (
    # ------------------------------- CLI 与标准库兼容引用 -------------------------------
    "build_arg_parser",
    "run_desktop_app",
    "main",
    "subprocess",
    "sys",
    # ------------------------------- Capture 协议 -------------------------------
    "PENDING_STEP_EDITS_RECOVERY_NAME",
    "RecordingDirectoryLockedError",
    "configure_windows_dpi_awareness",
    "iter_recording_steps",
    "load_recording_session",
    "next_session_metadata_updated_at",
    "recording_output_lock",
    "validate_recording_step_payload",
    "validate_session_payload",
    # ------------------------------- 稳定常量 -------------------------------
    "DEFAULT_TRAINING_PINNED_FROZEN_PARAMETER_GB",
    "MOUSE_BUTTON_ORDER",
    "PROCESS_TERMINATION_TIMEOUT_SECONDS",
    "RECORDER_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS",
    "RECORD_SESSION_MODULE",
    "STEP_WRITE_CLOSE_TIMEOUT_SECONDS",
    "TASK_COLORS",
    "TRAINING_MODE_EXCLUDE",
    "TRAINING_MODE_INCLUDE",
    "TRAINING_MODES",
    "TRAINING_MODULE",
    # ------------------------------- 桌面几何与控件 -------------------------------
    "clamp_desktop_rectangle",
    "desktop_monitor_rectangles",
    "snap_desktop_rectangle_edges",
    "snap_moved_desktop_rectangle",
    "virtual_screen_bounds",
    "visible_window_snap_rectangles",
    "windows_exclude_window_from_capture",
    "windows_process_is_admin",
    "softened_hex_color",
    # ------------------------------- 子进程与录制配置 -------------------------------
    "terminate_process_tree",
    "write_recorder_control_command",
    "RecorderLaunchConfig",
    "build_launch_config_from_values",
    "build_record_session_argv",
    "validate_capture_region",
    "validate_recorder_launch_config",
    # ------------------------------- 审核步骤与元数据 -------------------------------
    "DesktopReviewState",
    "ReviewSessionLoadCancelled",
    "_append_human_input_diff",
    "_human_input_event",
    "_human_key_name",
    "_human_mouse_button",
    "_join_notes",
    "_renumber_task_ranges",
    "_renumber_training_ranges",
    "_stats",
    "action_preview_for_step",
    "apply_training_segment",
    "choose_task_color",
    "clear_frame_intent_override",
    "clear_frame_training_override",
    "clear_image_reference_collections",
    "derived_events_for_step",
    "format_ms",
    "gallery_cache_is_stale",
    "gallery_keyframe_index_for_step",
    "gallery_keyframe_indices",
    "input_down_step_indices",
    "intent_text_presets_from_session",
    "load_desktop_review_state",
    "normalize_task_ranges",
    "normalize_training_mode",
    "patch_recording_steps",
    "patch_recording_steps_under_lock",
    "prepend_failed_step_replacements",
    "recording_steps_file_version",
    "remove_intent_text_preset",
    "remove_training_ranges",
    "remove_training_ranges_from_session",
    "resolved_training_validity",
    "restore_pending_step_edits",
    "save_pending_step_edits_recovery",
    "set_frame_intent_override",
    "set_frame_training_override",
    "set_target_cursor_for_step",
    "step_has_press_edge_target",
    "step_is_input_down_navigation_target",
    "target_input_state_for_step",
    "target_step_index_for_step",
    "toggle_target_input_down",
    "training_action_space_from_session",
    "training_exclusion_ranges",
    "upsert_intent_text_preset",
    "upsert_training_segment",
    "write_recording_session_metadata",
    "write_recording_session_metadata_under_lock",
    "write_task_ranges",
    "write_training_action_space",
    # ------------------------------- 训练页纯函数 -------------------------------
    "_compact_training_artifact_line",
    "_format_int_field",
    "_format_seconds_field",
    "_metrics_payload_has_profile_stage_seconds",
    "_read_text_tail_lines",
    "build_production_training_command",
    "default_training_output_dir",
    "inspect_session_training_sequence",
    "summarize_training_metrics_bottlenecks",
    "training_memory_rows_from_metrics",
    "training_profile_config_line",
    "training_profile_summary_lines_from_records",
    "training_sequence_summary_cache_key",
    "training_status_from_output_lines",
    "training_step_time_lines_from_metrics",
)


def build_arg_parser() -> argparse.ArgumentParser:
    """构造统一桌面客户端的命令行参数。"""

    # ------------------------------- 创建顶层参数解析器 -------------------------------

    # 录制相关参数只负责预填桌面表单，真正启动时仍由强类型配置统一校验。
    parser = argparse.ArgumentParser(
        description="Open the unified GUI recorder desktop app",
    )

    # ------------------------------- 会话与录制页参数 -------------------------------

    # session-dir 非空时默认从标注页启动并载入指定会话。
    parser.add_argument("--session-dir", type=Path, default=None)

    # output-dir 是录制页默认输出目录，也作为未指定 session-dir 时的标注目录初值。
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_recording_output_dir(),
    )

    # system-prompt 只预填录制页；真正开始录制时必须为非空文本。
    parser.add_argument("--system-prompt", default="")
    parser.add_argument(
        "--recording-region", nargs=4, type=int, metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"),
        help="预填首次打开的录制目录的桌面选区（物理像素），不自动开始录制",
    )

    from guipilot.window_policy import DEFAULT_PREDICTION_WINDOW_MS, PREDICTION_WINDOWS_MS
    parser.add_argument(
        "--recording-prediction-window-ms",
        action=RecordingPrefill,
        type=int,
        choices=PREDICTION_WINDOWS_MS,
        default=DEFAULT_PREDICTION_WINDOW_MS,
    )
    parser.add_argument(
        "--recording-mouse-move-interval-ms", action=RecordingPrefill,
        type=int, default=DEFAULT_MOUSE_MOVE_INTERVAL_MS,
        help="预填鼠标移动和拖动的采样间隔（毫秒），0 表示原始频率",
    )
    parser.add_argument(
        "--recording-continuous-capture-fps",
        action=RecordingPrefill,
        type=float,
        default=DEFAULT_CONTINUOUS_CAPTURE_FPS,
    )
    parser.add_argument(
        "--recording-capture-max-buffer-mib",
        action=RecordingPrefill,
        type=int,
        default=DEFAULT_CAPTURE_MAX_BUFFER_MIB,
    )

    # overwrite 选择覆盖现有会话目录，否则默认续录。
    parser.add_argument("--overwrite", action="store_true")

    # show-in-screenshots 仅用于界面排查：让录制控制浮层出现在系统截图和第三方截图工具中。
    parser.add_argument(
        "--show-in-screenshots",
        action="store_true",
        help=(
            "debug only: show live controls in screenshots; controls overlapping "
            "the capture region may also enter recorded frames"
        ),
    )

    # start-tab 显式指定首次显示录制、标注或训练页。
    parser.add_argument(
        "--start-tab",
        choices=("record", "review", "training", "execution"),
        default=None,
    )

    # ------------------------------- 训练页路径与计划参数 -------------------------------

    # training-* 参数只预填训练页；跨字段约束由生产训练 CLI 负责。

    # training-output-dir 是指标和检查点输出目录。
    parser.add_argument("--training-output-dir", type=Path, default=None)
    parser.add_argument("--training-model-path", type=Path, default=None)
    parser.add_argument("--training-frozen-compute", choices=("bf16", "mxfp8"), default="bf16",
                        help="Prefill frozen projection precision without starting training")
    parser.add_argument("--training-training-mode", choices=("action_only", "history_only", "joint"), default=None,
                        help="Prefill training stage; omitted inherits a checkpoint, otherwise action-only")
    parser.add_argument("--training-inherit-optimizer", action=argparse.BooleanOptionalAction, default=None,
                        help="Independently prefill whether to inherit compatible Adam states from the selected source")
    parser.add_argument(
        "--training-start-new-data-phase", action="store_true", default=False,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--execution-model-path", type=Path, default=None)
    parser.add_argument("--execution-intention-mode", choices=("disabled", "required", "optional"), default="optional")
    parser.add_argument("--execution-max-history-prefix-tokens", type=int,
                        default=TRAINING_DEFAULTS.max_history_prefix_tokens)
    parser.add_argument("--training-learning-rate", type=float, default=None)
    parser.add_argument("--training-max-steps", type=int, default=None)
    parser.add_argument("--training-max-history-prefix-tokens", type=int, default=None,
                        help="Per-sample history-prefix budget; current image/context and prediction are additional")
    parser.add_argument("--training-shared-mlp-lora-rank", type=int, default=None)
    parser.add_argument("--training-expert-lora-rank", type=int, default=None)
    parser.add_argument("--training-dense-mlp-lora-rank", type=int, default=None)
    parser.add_argument("--training-head-lora-rank", type=int, default=None,
                        help="仅旧saved LoRA输出头使用；fresh输出头冻结旧词行、全参训练新增词行，此秩不生效")
    parser.add_argument("--training-native-vision-checkpointing", action=argparse.BooleanOptionalAction,
                        default=None)
    parser.add_argument("--training-train-start-tokens", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Prefill whether fixed output-start tokens contribute to loss; omitted inherits the source checkpoint")
    parser.add_argument("--training-loss-weighting", choices=("uniform", "inverse_frequency"), default=None,
                        help="Prefill loss objective; omitted inherits the source checkpoint or shared fresh-training default")

    # training-target-epochs 是训练计划目标总轮数。
    parser.add_argument("--training-target-epochs", type=int, default=None)

    # training-metrics-path 可覆盖输出目录下默认 metrics.jsonl 路径。
    parser.add_argument("--training-metrics-path", type=Path, default=None)

    # training-session-dirs 使用平台路径分隔符连接一个或多个会话目录。
    parser.add_argument("--training-session-dirs", type=str, default=None)

    # 单一 R 同时决定最大常驻层数和重算段宽。
    parser.add_argument(
        "--training-max-resident-layers",
        type=int,
        default=TRAINING_DEFAULTS.max_resident_layers,
    )

    # training-pinned-frozen-parameter-gb 限制冻结参数使用的 CPU 锁页内存。
    parser.add_argument(
        "--training-pinned-frozen-parameter-gb",
        type=float,
        default=DEFAULT_TRAINING_PINNED_FROZEN_PARAMETER_GB,
    )

    parser.add_argument(
        "--training-full-save-interval-windows",
        type=int,
        default=None,
    )

    # training-micro-batch-size 是每个真实训练 Batch 的最大样本行数。
    parser.add_argument("--training-micro-batch-size", type=int, default=None)

    # training-gradient-accumulation-steps 是每次参数更新累计的 Batch 步数。
    parser.add_argument(
        "--training-gradient-accumulation-steps",
        type=int,
        default=None,
    )

    # training-lora-rank 是注意力主要投影的 LoRA 秩，其余角色独立配置。
    parser.add_argument("--training-lora-rank", type=int, default=None)

    # training-debug-profile 启用训练阶段耗时和显存采样。
    parser.add_argument("--training-debug-profile", action="store_true")

    # training-profile-steps 限制详细 Profile 采集的训练起始步数。
    parser.add_argument("--training-profile-steps", type=int, default=TRAINING_DEFAULTS.profile_steps)

    # ------------------------------- 返回解析器 -------------------------------

    # 调用方可以继续扩展、打印帮助或直接解析参数。
    return parser


def run_desktop_app(args: argparse.Namespace) -> None:
    """延迟导入 Tk/Pillow 桌面实现并进入事件循环。"""

    # ------------------------------- 延迟导入桌面实现 -------------------------------

    # 命令行帮助和纯函数测试导入本模块时不加载桌面依赖。
    from .desktop_controller import run_desktop_app as run

    # ------------------------------- 启动 Tk 工作台 -------------------------------

    # 把已经解析的命名空间原样交给桌面控制器。
    run(args)


def main(argv: list[str] | None = None) -> int:
    """解析桌面客户端参数并启动应用。"""

    # ------------------------------- 解析命令行 -------------------------------

    # argv=None 时 argparse 自动读取当前进程 sys.argv。
    args = build_arg_parser().parse_args(argv)

    # ------------------------------- 运行桌面客户端 -------------------------------

    # GUI 关闭后 run_desktop_app 返回。
    run_desktop_app(args)

    # 正常关闭使用进程退出码 0。
    return 0


# 直接执行模块时把 main 返回值转换为进程退出状态。
if __name__ == "__main__":
    raise SystemExit(main())
