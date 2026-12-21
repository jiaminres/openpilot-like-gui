"""录制器桌面端跨模块共享的稳定常量。"""

from __future__ import annotations
from guipilot.config_defaults import TRAINING_DEFAULTS

# ------------------------------- 子进程模块入口 -------------------------------

# RECORD_SESSION_MODULE 是桌面客户端启动生产录制子进程时使用的 Python 模块路径。
RECORD_SESSION_MODULE = "guipilot.recorder.record_session"

# TRAINING_MODULE 是训练页启动生产训练子进程时使用的 Python 模块路径。
TRAINING_MODULE = "guipilot.training.entrypoint"

# ------------------------------- 标注页面视觉常量 -------------------------------

# TASK_COLORS 按稳定顺序为任务分段分配颜色；颜色用尽后由调用方循环复用。
TASK_COLORS = (
    # 蓝色。
    "#2F80ED",
    # 绿色。
    "#27AE60",
    # 紫色。
    "#9B51E0",
    # 橙色。
    "#F2994A",
    # 红色。
    "#EB5757",
    # 青色。
    "#00A3A3",
    # 靛蓝色。
    "#6C63FF",
    # 棕灰色。
    "#8A6A4F",
)

# MOUSE_BUTTON_ORDER 固定鼠标按钮的 UI 展示和序列化排序。
MOUSE_BUTTON_ORDER = {
    # 左键优先展示。
    "MOUSE_LEFT": 0,
    # 右键排在左键之后。
    "MOUSE_RIGHT": 1,
    # 中键排在常用左右键之后。
    "MOUSE_MIDDLE": 2,
    # 第一个侧键。
    "MOUSE_X1": 3,
    # 第二个侧键。
    "MOUSE_X2": 4,
}

# ------------------------------- 训练监督模式 -------------------------------

# TRAINING_MODE_INCLUDE 表示当前范围参与训练监督。
TRAINING_MODE_INCLUDE = "include"

# TRAINING_MODE_EXCLUDE 表示当前范围不参与训练监督。
TRAINING_MODE_EXCLUDE = "exclude"

# TRAINING_MODES 是训练有效性字段允许的完整取值集合。
TRAINING_MODES = {TRAINING_MODE_INCLUDE, TRAINING_MODE_EXCLUDE}

# 默认锁页冻结参数预算与生产训练 CLI 默认值保持一致。
DEFAULT_TRAINING_PINNED_FROZEN_PARAMETER_GB = TRAINING_DEFAULTS.pinned_frozen_parameter_gb

# ------------------------------- 录制控制协议 -------------------------------

NEW_TASK_HOTKEY = "F7"
RECORDER_ANNOTATION_HOTKEYS = tuple(f"F{index}" for index in range(1, 13) if f"F{index}" != NEW_TASK_HOTKEY)

# DEFAULT_RECORDER_ANNOTATION_HOTKEY 是新安装首次启动时使用的标注圆盘快捷键。
DEFAULT_RECORDER_ANNOTATION_HOTKEY = "F8"

# RECORDER_LIFECYCLE_CONTROL_COMMANDS 控制录制进程运行、暂停和正常结束。
RECORDER_LIFECYCLE_CONTROL_COMMANDS = frozenset({"pause", "resume", "finish"})
RECORDER_WHEEL_COMMANDS = frozenset({"wheel_open", "wheel_close"})

# RECORDER_TASK_CONTROL_COMMANDS 在已提交 Step 边界维护实时任务段和常用意图。
RECORDER_TASK_CONTROL_COMMANDS = frozenset(
    {
        "task_switch",
        "set_context_only",
        "task_rename",
        "task_move_boundary",
        "set_intent_presets",
        "set_annotation_hotkey",
    }
)

# RECORDER_CONTROL_COMMANDS 是跨进程原子命令队列允许的完整命令集合。
RECORDER_CONTROL_COMMANDS = (
    RECORDER_LIFECYCLE_CONTROL_COMMANDS | RECORDER_TASK_CONTROL_COMMANDS | RECORDER_WHEEL_COMMANDS
)

# 录制子进程在没有 Raw Input 事件时检查跨进程控制命令的内部等待周期。
RECORDING_CONTROL_POLL_INTERVAL_MS = 5

# 拖拽中间态最多按 20 FPS 截图；按下、释放和其它离散输入边沿不受该间隔限制。
MOUSE_DRAG_CAPTURE_MIN_INTERVAL_MS = 50

# 写盘队列瞬时满时允许消费者恢复的时间；持续拥塞仍会中止以保护图像与输入时序。
RECORDING_WRITER_QUEUE_RECOVERY_TIMEOUT_SECONDS = 0.1

# ------------------------------- 桌面预览时序 -------------------------------

# 主窗口隐藏或透明取框层销毁后，让出数个桌面合成帧再继续窗口枚举或截图。
DESKTOP_COMPOSITION_SETTLE_DELAY_MS = 80

# 窗口连续缩放期间合并桌面快照重绘，避免反复缩放完整虚拟桌面图像。
RECORD_VIEWPORT_RESIZE_DEBOUNCE_MS = 50

# ------------------------------- 生命周期超时 -------------------------------

# 录制窗口关闭时允许子进程完成 flush 和提交的最长时间。
RECORDER_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS = 15.0

# 关闭客户端时等待异步步骤编辑线程完成写盘的最长时间。
STEP_WRITE_CLOSE_TIMEOUT_SECONDS = 10.0

# 强制终止录制或训练进程树后等待句柄退出的最长时间。
PROCESS_TERMINATION_TIMEOUT_SECONDS = 5.0
