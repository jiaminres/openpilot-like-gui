"""Display-only selection/axis metadata for effective supervised losses."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from .training_ui import training_loss_definition


def chart_loss_is_valid(loss: Any, metrics: Mapping[str, Any]) -> bool:
    if isinstance(loss, bool) or metrics.get("loss_skipped"):
        return False
    try:
        if not math.isfinite(float(loss)):
            return False
        if "supervised_token_count" not in metrics:
            return True  # Known legacy logs did not record counts; do not invent EMA weights.
        count = metrics["supervised_token_count"]
        if isinstance(count, bool):
            return False
        number = float(count)
        return math.isfinite(number) and number.is_integer() and number > 0
    except (ValueError, TypeError, OverflowError):
        return False


@dataclass(frozen=True, slots=True)
class EffectiveLossRow:
    position: int
    raw_position: int
    step: int
    loss: float
    metrics: Mapping[str, Any]
    segment: int


def effective_loss_rows(records: Sequence) -> tuple[EffectiveLossRow, ...]:
    """Keep phase/run transitions from ALL rows, then discard non-loss rows.

    An unsupervised row does not occupy horizontal space. A phase change on
    that same row still prevents joining unrelated objectives/runs later.
    """
    result = []
    previous = None
    has_previous = False
    segment = 0
    for raw_position, (step, loss, metrics) in enumerate(records):
        metrics = metrics if isinstance(metrics, Mapping) else {}
        key = training_loss_definition(metrics), metrics.get("training_run_id")
        if has_previous and key != previous:
            segment += 1
        previous, has_previous = key, True
        if chart_loss_is_valid(loss, metrics):
            result.append(EffectiveLossRow(len(result), raw_position, step, float(loss), metrics, segment))
    return tuple(result)
