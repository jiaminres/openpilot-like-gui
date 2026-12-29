"""Display-only selection/axis metadata for effective supervised losses."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from .training_ui import training_display_step, training_loss_definition, uses_top1_loss, uses_think_loss

RECENT_LOSS_STEPS = 500
RECENT_LOSS_LABEL = f"最近 {RECENT_LOSS_STEPS} 个有效步"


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


@dataclass(frozen=True, slots=True)
class LossChartView:
    """Data shared by all canvas sizes; positions refer to effective rows, not step IDs."""
    rows: tuple[EffectiveLossRow, ...]
    trend: tuple
    ema: dict[int, float]
    label: str
    markers: tuple[EffectiveLossRow, ...]

    @classmethod
    def select(cls, entries, green, *, full: bool):
        selected = entries if full else entries[-RECENT_LOSS_STEPS:]
        if not selected:
            return cls((), (), {}, "", ())
        if not full:
            # At most one EMA point per effective record.
            green = tuple(p for p in green[-RECENT_LOSS_STEPS:] if p[0] >= selected[0].position)
        modes = set()
        markers = []
        previous = None
        for row in selected:
            m = row.metrics
            modes.add("top1" if uses_top1_loss(m) else "think" if uses_think_loss(m) else m.get("loss_weighting"))
            key = (m.get("configured_micro_batch_size"), m.get("gradient_accumulation_steps"), row.segment)
            if key != previous:
                markers.append(row)
                previous = key
        labels = {"top1": "CE+惩罚", "think": "CE+思考", "uniform": "普通CE", "inverse_frequency": "加权目标", None: "损失"}
        label = labels.get(next(iter(modes))) if len(modes) == 1 else None
        return cls(selected, green, {p[0]: p[1] for p in green},
                   label or "训练损失（分段）", tuple(markers))


@dataclass(frozen=True, slots=True)
class LossInspection:
    """Project only the point under the cursor, including points skipped by drawing."""
    view: LossChartView
    bounds: tuple[int, int, int, int]
    minimum: float
    maximum: float

    def __len__(self):
        return len(self.view.rows)

    def __getitem__(self, index):
        row = self.view.rows[index]
        left, top, right, bottom = self.bounds
        x = left + (right-left)*(row.position-self.view.rows[0].position)/max(1, len(self)-1)
        y = bottom - (row.loss-self.minimum)*(bottom-top)/(self.maximum-self.minimum)
        return (x, y, training_display_step(row.step, row.metrics), row.loss,
                self.view.ema.get(row.position), row.metrics.get("step_seconds"))
