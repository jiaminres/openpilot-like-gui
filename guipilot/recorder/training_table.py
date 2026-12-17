"""Display-only model-compute filtering; raw metrics/cursors remain unchanged."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

EFFECTIVE = "effective"
ALL = "all"
TABLE_SCOPE_LABELS = {EFFECTIVE: "有效", ALL: "全部"}


def _positive(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(number) and number.is_integer() and number > 0


def model_compute_kind(metrics: Mapping[str, Any]) -> str | None:
    """Use execution evidence, not elapsed time, cache sizes or Adam updates.

    A known zero-supervision fast path may be only cursor bookkeeping. Its
    label alone cannot prove that a history forward/replay really occurred.
    Old logs without that marker used the complete forward, even with no loss.
    """
    if (metrics.get("prefix_vjp_flushed_before_optimizer") is True
            and ("prefix_vjp_recorded_transitions" not in metrics
                 or _positive(metrics["prefix_vjp_recorded_transitions"]))):
        return "历史梯度回放"
    if _positive(metrics.get("cache_history_forward_tokens")) or _positive(metrics.get("cache_replay_prefix_tokens")):
        return "历史前向"
    if (_positive(metrics.get("supervised_token_count"))
            or metrics.get("private_prediction_suffix_executed") is True
            or metrics.get("private_native_visual_executed") is True):
        return "模型前向"
    if metrics.get("zero_supervision_fast_path") is None:
        return "旧版完整路径"
    return None


def row_has_model_compute(metrics: Mapping[str, Any]) -> bool:
    return model_compute_kind(metrics) is not None


def training_table_rows(records: Sequence, scope: str = EFFECTIVE) -> tuple:
    if scope not in TABLE_SCOPE_LABELS:
        raise ValueError("table scope must be effective or all")
    return tuple(records) if scope == ALL else tuple(row for row in records if row_has_model_compute(row[2]))
