"""Recording, review and supervised-window timing. Pure, safe for the GUI."""

DEFAULT_PREDICTION_WINDOW_MS = 500
PREDICTION_WINDOWS_MS = (500, 750, 1000)
PREDICTION_LEAD_MS = 320
DEFAULT_MOUSE_MOVE_INTERVAL_MS = 100


def validate_mouse_move_interval(value: int) -> int:
    """Zero preserves every recorded pointer event; edge timing is independent."""
    if type(value) is not int or value < 0:
        raise ValueError("鼠标移动间隔必须是非负整数（毫秒），0 表示不限制")
    return value


def validate_prediction_window(value: int) -> int:
    if type(value) is not int or value not in PREDICTION_WINDOWS_MS:
        raise ValueError("密集操作合并窗口必须是 500、750 或 1000 毫秒")
    return value
