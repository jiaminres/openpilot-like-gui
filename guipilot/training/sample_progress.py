"""Pure sample-coordinate progress, independent of batch/accumulation schedules."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

SAMPLE_PROGRESS_FORMAT = "sample_cursor"
SAMPLE_PROGRESS_VERSION = 1
_SAMPLE_FIELDS = frozenset({"progress_format", "progress_version", "sample_cursor", "sample_fingerprint",
                            "epoch_sample_count", "gradient_window_complete", "dataset_start_global_step",
                            "data_phase_id", "data_phase_receipts"})


def has_sample_progress_fields(state: Mapping[str, Any]) -> bool:
    return bool(_SAMPLE_FIELDS.intersection(state))


def is_sample_cursor_state(state: Mapping[str, Any]) -> bool:
    return state.get("progress_format") == SAMPLE_PROGRESS_FORMAT


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class SampleProgress:
    sample_fingerprint: str
    sample_cursor: int
    epoch_sample_count: int
    global_step: int = 0
    current_epoch_step: int = 0
    dataset_start_global_step: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.sample_fingerprint, str) or not self.sample_fingerprint:
            raise ValueError("sample_fingerprint must be nonempty")
        _integer(self.sample_cursor, "sample_cursor")
        _integer(self.epoch_sample_count, "epoch_sample_count", 1)
        _integer(self.global_step, "global_step")
        _integer(self.current_epoch_step, "current_epoch_step")
        _integer(self.dataset_start_global_step, "dataset_start_global_step")
        if self.dataset_start_global_step > self.global_step:
            raise ValueError("dataset origin exceeds global step")
        within = self.sample_cursor % self.epoch_sample_count
        if ((within == 0 and self.current_epoch_step != 0)
                or (within > 0 and not 0 < self.current_epoch_step <= within)
                or self.current_epoch_step > self.stage_microsteps
                or self.stage_microsteps > self.sample_cursor
                or self.completed_epochs > self.stage_microsteps - self.current_epoch_step):
            raise ValueError("inconsistent sample/microstep progress")

    @property
    def stage_microsteps(self) -> int:
        return self.global_step - self.dataset_start_global_step

    @property
    def completed_epochs(self) -> int:
        return self.sample_cursor // self.epoch_sample_count

    def advance(self, sample_cursor: int) -> SampleProgress:
        cursor = _integer(sample_cursor, "sample_cursor")
        if not self.sample_cursor < cursor <= (self.completed_epochs + 1) * self.epoch_sample_count:
            raise ValueError("a microbatch must consume samples without crossing an epoch")
        return SampleProgress(
            self.sample_fingerprint, cursor, self.epoch_sample_count, self.global_step + 1,
            0 if cursor % self.epoch_sample_count == 0 else self.current_epoch_step + 1,
            self.dataset_start_global_step,
        )

    def to_state(self) -> dict[str, Any]:
        result = dict(progress_format=SAMPLE_PROGRESS_FORMAT, progress_version=SAMPLE_PROGRESS_VERSION,
                    sample_fingerprint=self.sample_fingerprint, sample_cursor=self.sample_cursor,
                    epoch_sample_count=self.epoch_sample_count, global_step=self.global_step,
                    current_epoch_step=self.current_epoch_step, completed_epochs=self.completed_epochs)
        if self.dataset_start_global_step:
            result["dataset_start_global_step"] = self.dataset_start_global_step
        return result


def sample_progress_from_state(state: Mapping[str, Any], *,
                               completed_epochs: int, global_step: int) -> SampleProgress:
    _integer(completed_epochs, "completed_epochs")
    _integer(global_step, "global_step")
    if (not is_sample_cursor_state(state) or type(state.get("progress_version")) is not int
            or state["progress_version"] != SAMPLE_PROGRESS_VERSION):
        raise ValueError("unsupported sample cursor progress format/version")
    if "gradient_window_complete" in state and state["gradient_window_complete"] is not True:
        raise ValueError("checkpoint has an incomplete gradient window")
    progress = SampleProgress(state.get("sample_fingerprint") or "",
                              state.get("sample_cursor"), state.get("epoch_sample_count"),
                              state.get("global_step"), state.get("current_epoch_step"),
                              state.get("dataset_start_global_step", 0))
    if progress.global_step != global_step or progress.completed_epochs != completed_epochs:
        raise ValueError("manifest and sample progress disagree")
    if state.get("completed_epochs", completed_epochs) != completed_epochs:
        raise ValueError("sample progress completed_epochs disagree")
    if any(name in state for name in ("dataset_start_global_step", "data_phase_id", "data_phase_receipts")):
        from guipilot.training.data_phase import validate_data_phase_receipts
        validate_data_phase_receipts(state, completed_epochs=completed_epochs, global_step=global_step)
    return progress


def legacy_progress_signature(state: Mapping[str, Any], *, completed_epochs: int, global_step: int) -> str:
    """Read-only retired-plan provenance, never permission to run its old sampler."""
    if has_sample_progress_fields(state):
        raise ValueError("sample progress cannot be reinterpreted as a legacy checkpoint")
    names = ("training_run_id", "dataset_fingerprint", "epoch_steps_at_save", "micro_batch_size",
             "max_context_tokens", "supervision_policy", "history_turn_sample_ratio",
             "gradient_accumulation_steps", "lora_rank", "lora_recipe", "current_epoch_step")
    if any(name not in state for name in names):
        raise ValueError("legacy source lacks fields required for a migration receipt")
    payload = {name: state[name] for name in names}
    payload.update(completed_epochs=completed_epochs, global_step=global_step)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def legacy_migration_receipt(state: Mapping[str, Any], progress: SampleProgress) -> dict[str, Any]:
    """Call only after validating the old dataset/plan and seeking its real cycler."""
    return dict(legacy_source_signature=legacy_progress_signature(
        state, completed_epochs=progress.completed_epochs, global_step=progress.global_step),
        sample_fingerprint=progress.sample_fingerprint, sample_cursor=progress.sample_cursor,
        epoch_sample_count=progress.epoch_sample_count, global_step=progress.global_step,
        training_run_id=state["training_run_id"])
