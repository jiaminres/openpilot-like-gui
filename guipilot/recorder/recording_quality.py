"""Read-only alignment checks on the same source pictures as training."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from guipilot.recording_segments import action_stop_exclusive_us


def _rate(value) -> float | None:
    """Optional metrics must not invalidate an otherwise usable save receipt."""
    if type(value) not in (int, float) or value < 0:
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


@dataclass(frozen=True, slots=True)
class SavedRun:
    directory: Path
    session_id: str
    first_step: int
    first_event: int
    steps: int
    events: int
    wait_timeouts: int
    boundary_drops: int
    terminal_missing: bool
    capture_backend: str | None = None
    sample_fps: float | None = None
    present_fps: float | None = None
    capture_fallback: bool = False

    def capture_summary(self) -> str:
        if not self.capture_backend:
            return ""
        label = {"dxgi": "DXGI", "pillow": "Pillow", "dxgi+pillow": "DXGI → Pillow"}
        parts = [label[self.capture_backend]]
        if self.sample_fps is not None:
            parts.append(f"采样 {self.sample_fps:.1f} 次/秒")
        if self.present_fps is not None:
            parts.append(f"桌面更新 {self.present_fps:.1f} 帧/秒（不含复用）")
        return "  ·  ".join(parts)

    def matches(self, state):
        if (self.directory != state.session_dir or self.session_id != state.session["session"]["session_id"]
                or self.steps != len(state.steps) or self.events != len(state.input_events)
                or not 0 <= self.first_step <= self.steps or not 0 <= self.first_event <= self.events):
            return False
        if (self.first_step, self.first_event) == (self.steps, self.events):
            return True
        segments = state.session["session"]["recorder"].get("recording_segments", ())
        return any((s["start_step"], s["start_event"]) == (self.first_step, self.first_event)
                   for s in segments) if segments else (self.first_step, self.first_event) == (0, 0)


def read_saved_run(output: str, directory: Path, generation: str | None) -> SavedRun | None:
    """Only a successful matching child may scope an inspection to the latest append."""
    if not generation or not output:
        return None
    try:
        # The recorder prints indented JSON; stderr warnings may precede it.
        payload = json.loads(output[output.rfind("\n{") + 1:].lstrip())
        if (not isinstance(payload, dict) or payload.get("ok") is not True
                or payload.get("control_generation") != generation
                or Path(payload["output_dir"]).resolve() != directory.resolve()):
            return None
        m = payload["recording_metrics"]
        steps, events = payload["step_count"], payload["event_count"]
        first, start = m["run_start_step"], m["run_start_event"]
        timeouts = m.get("capture_watermark_timeout_count", 0)
        drops = (m.get("raw_input_late_control_boundary_events_dropped", 0),
                 m.get("recorder_late_source_boundary_events_discarded", 0))
        if (any(type(n) is not int or n < 0 for n in (first, start, steps, events, timeouts, *drops))
                or first > steps or start > events or not isinstance(payload["session_id"], str)):
            return None
        backend = m.get("capture_backend")
        if backend not in ("dxgi", "pillow", "dxgi+pillow"):
            backend = None
        reason = m.get("capture_fallback_reason")
        return SavedRun(
            directory.resolve(), payload["session_id"], first, start, steps, events,
            timeouts, sum(drops), m.get("terminal_frame_missing") is True,
            capture_backend=backend,
            sample_fps=_rate(m.get("sample_fps")) if backend else None,
            present_fps=_rate(m.get("present_fps")) if backend == "dxgi" else None,
            capture_fallback=(backend == "dxgi+pillow" or
                              (backend == "pillow" and isinstance(reason, str) and bool(reason.strip()))),
        )
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return None


@dataclass(frozen=True, slots=True)
class AlignmentMeasurement:
    source: int
    age_us: int


@dataclass(frozen=True, slots=True)
class TrainingPictures:
    window_ms: int
    used: int
    skipped: int
    warmup: int
    p95_us: int | None
    maximum_us: int | None
    review_id: str | None
    context_only: int = 0

    def summary(self):
        parts = [f"{self.window_ms} ms 合并 · 可训练 {self.used} 组", f"不可用 {self.skipped} 组"]
        if self.context_only:
            parts.append(f"静默 {self.context_only} 组")
        if self.warmup:
            parts.append(f"回看短于上限 {self.warmup} 组")
        if self.p95_us is not None:
            parts.append(f"取图偏差 P95 {self.p95_us / 1000:.1f} ms · 最大 {self.maximum_us / 1000:.1f} ms")
        return "  ·  ".join(parts)


def training_pictures(rows, window_ms, *, first_step=0):
    """Use the very same selected picture/annotation as the training sample."""
    selected = [row for row in rows if row.annotation_step >= first_step]
    used = [row for row in selected if row.loss_enabled]
    quiet = sum(row.context_only for row in selected)
    measured = [row for row in used if row.image_age_us is not None]
    ages = sorted(row.image_age_us for row in measured)
    worst = max(measured, key=lambda row: row.image_age_us, default=None)
    chosen = worst or next(iter(used or selected), None)
    return TrainingPictures(window_ms, len(used), len(selected)-len(used)-quiet,
                            sum(row.warmup for row in used),
                            ages[math.ceil(len(ages)*.95)-1] if ages else None,
                            ages[-1] if ages else None, chosen.window_id if chosen else None, quiet)


@dataclass(frozen=True, slots=True)
class AlignmentReview:
    measurements: tuple[AlignmentMeasurement, ...]
    mean_age_us: float | None
    p95_age_us: int | None
    max_age_us: int | None
    run: SavedRun | None
    events: int
    frames: int
    before_first: int
    after_last: int
    supported: bool
    # After an append, the card and navigation cover only that run. Gallery
    # selection can still show a previous decision's own measured age.
    earlier: tuple[AlignmentMeasurement, ...] = ()
    training: TrainingPictures | None = None

    @property
    def checked(self) -> int:
        return len(self.measurements)

    def summary(self) -> str:
        if self.training is not None:
            prefix = "本次已保存" if self.run else "当前会话"
            capture = self.run.capture_summary() if self.run else ""
            text = f"{prefix}  ·  {self.training.summary()}"
            if self.p95_age_us is not None:
                text += f"\n操作前截图 · P95 {self.p95_age_us / 1000:.3f} ms"
            return text + ("\n" + capture if capture else "")
        parts = ["本次已保存" if self.run else "当前会话",
                 f"{self.frames} 张截图，{self.events} 个输入事件"]
        if not self.supported:
            parts.append("没有可核对的事前截图时间")
        elif self.checked:
            parts.append(f"{self.checked} 张决策图")
            parts.append(f"截图提前量：平均 {self.mean_age_us / 1000:.3f} ms"
                         f"  ·  P95 {self.p95_age_us / 1000:.3f} ms"
                         f"  ·  最大 {self.max_age_us / 1000:.3f} ms")
        elif not self.events:
            parts.append("未录到键鼠操作")
        else:
            parts.append("没有可核对的操作决策图")
        summary = "  ·  ".join(parts)
        capture = self.run.capture_summary() if self.run else ""
        return f"{summary}\n{capture}" if capture else summary

    def notes(self) -> str:
        parts = []
        if self.run and self.run.capture_fallback:
            parts.append("录制中已切换至 Pillow" if self.run.capture_backend == "dxgi+pillow"
                         else "DXGI 不可用，已改用 Pillow")
        if self.before_first:
            parts.append(f"本段首图前有 {self.before_first} 个事件")
        if self.after_last:
            parts.append(f"末图后有 {self.after_last} 个事件")
        elif self.run and self.run.terminal_missing:
            parts.append("未取得结束画面")
        if self.run and self.run.wait_timeouts:
            parts.append(f"等待采图超时 {self.run.wait_timeouts} 次")
        if self.run and self.run.boundary_drops:
            parts.append(f"控制边界丢弃 {self.run.boundary_drops} 个迟到事件")
        return "  ·  ".join(parts)


def _event_us(event):
    return event["timestamp_us"] if "timestamp_us" in event else event["timestamp_ms"] * 1000


def _picture_us(observation):
    if "capture_ended_us" in observation:
        return observation["capture_ended_us"]
    if "capture_ended_ms" in observation:
        return observation["capture_ended_ms"] * 1000
    return observation.get("observation_timestamp_us")


def check_alignment(state, projection, run=None) -> AlignmentReview:
    """Run in the review worker after validating the recording's versions.

    A single picture can serve a burst of edges. Use the effective start time
    of the canonical decision, not necessarily the event that saved the PNG.
    Exclude missing clocks and annotation-only transitions. Ignore flags and
    thresholds in older recordings: only measured timestamps participate.
    """
    if run and not run.matches(state):
        run = None
    first, start = (run.first_step, run.first_event) if run else (0, 0)
    config = state.session["session"].get("recorder", {}).get("continuous_capture") or {}
    supported = config.get("observation_timing") == "pre_event"
    early = late = 0
    measurements = []
    earlier = []
    if supported and state.steps:
        initial = _picture_us(state.steps[first].get("input_observation") or {}) if first < len(state.steps) else None
        last = _picture_us(state.steps[-1].get("input_observation") or {})
        # A real stop can close a decision after the last available picture.
        # Do not drop that decision just because the optional terminal grab failed.
        segments = state.session["session"]["recorder"].get("recording_segments")
        if (segments and segments[-1]["end_step"] == len(state.steps)
                and segments[-1]["end_event"] == len(state.input_events)):
            segment = segments[-1]
            last_event = (_event_us(state.input_events[-1])
                          if segment["end_event"] > segment["start_event"] else None)
            last = action_stop_exclusive_us(segment["end_us"], last_event)
        event_times = set()
        for pos, event in enumerate(state.input_events):
            stamp = _event_us(event)
            if pos < start:
                event_times.add(stamp)
            elif initial is not None and stamp <= initial:
                early += 1
            elif last is not None and stamp >= last:
                late += 1
            else:
                event_times.add(stamp)
        for d in projection.decisions:
            if d.decision_start_us not in event_times:
                continue
            obs = state.steps[d.source_step].get("input_observation") or {}
            image_us = _picture_us(obs)
            if type(image_us) is not int:
                continue
            gap = d.decision_start_us - image_us
            if gap <= 0:
                continue
            group = earlier if d.source_step < first else measurements
            group.append(AlignmentMeasurement(d.source_step, gap))
    ages = sorted(item.age_us for item in measurements)
    # Nearest-rank P95: an actual observation even for a short recording.
    return AlignmentReview(
        measurements=tuple(measurements), earlier=tuple(earlier),
        mean_age_us=sum(ages) / len(ages) if ages else None,
        p95_age_us=ages[math.ceil(.95 * len(ages)) - 1] if ages else None,
        max_age_us=ages[-1] if ages else None,
        run=run, events=len(state.input_events) - start, frames=len(state.steps) - first,
        before_first=early, after_last=late, supported=supported,
    )
