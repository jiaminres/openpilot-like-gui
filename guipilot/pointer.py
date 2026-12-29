"""Absolute Qwen coordinates. The reference is a divisor, not an image dimension."""
from __future__ import annotations

POINTER_SCALE = 1000
POINTER_MAX = POINTER_SCALE - 1


def rescale_axis(value: int, source: int, target: int = POINTER_SCALE) -> int:
    """Round to nearest; preserve actual off-viewport observations in the recording."""
    if source <= 0 or target <= 0:
        raise ValueError("cursor reference size must be positive")
    scaled = round(value * target / source)
    if 0 <= value < source:
        return min(target - 1, scaled)
    return min(-1, scaled) if value < 0 else scaled


def action_axis(value: int, source: int) -> int:
    """A model target never points outside the selected viewport."""
    return min(POINTER_MAX, max(0, rescale_axis(value, source)))
