"""Recording, review and supervised-window timing. Pure, safe for the GUI."""

from hashlib import blake2b

DEFAULT_PREDICTION_WINDOW_MS = 500
PREDICTION_WINDOWS_MS = (500, 750, 1000)
PREDICTION_LEAD_MS = 320
DEFAULT_MOUSE_MOVE_INTERVAL_MS = 100
LOOKBACK_SEED = 20261229


def draw_lookback_ms(session_id: str, group_id: str, epoch: int, seed: int = LOOKBACK_SEED) -> int:
    """An independent reproducible draw per group. No mutable RNG/cursor state."""
    if type(epoch) is not int or epoch < 0 or type(seed) is not int:
        raise ValueError("回看轮次应从 0 开始，随机种子须为整数")
    data = f"{seed}:{epoch}:{session_id}:{group_id}".encode("utf8")
    draw = int.from_bytes(blake2b(data, digest_size=8, person=b"gp-edge-v1").digest(), "little")
    # Separate the mixture choice from the uniform interior draw.
    if draw % 4 == 0:
        return 0
    if draw % 4 == 1:
        return 1 + (draw >> 2) % (PREDICTION_LEAD_MS - 1)
    return PREDICTION_LEAD_MS


def validate_mouse_move_interval(value: int) -> int:
    """Zero preserves every recorded pointer event; edge timing is independent."""
    if type(value) is not int or value < 0:
        raise ValueError("鼠标移动间隔必须是非负整数（毫秒），0 表示不限制")
    return value


def validate_prediction_window(value: int) -> int:
    if type(value) is not int or value not in PREDICTION_WINDOWS_MS:
        raise ValueError("密集操作合并窗口必须是 500、750 或 1000 毫秒")
    return value
