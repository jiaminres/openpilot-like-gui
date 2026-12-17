"""Pure bindings for an explicitly confirmed Continue dataset restart."""
from __future__ import annotations

import re
from typing import Any, Sequence

from guipilot.config_defaults import TRAINING_DEFAULTS, resolve_gui_path


def capture_training_form(owner) -> tuple[tuple[str, Any], ...]:
    """Call on Tk's thread, before checkpoint defaults can replace form values."""
    fields = set(TRAINING_DEFAULTS.__dataclass_fields__) | {
        "model_path", "output_dir", "session_dirs", "metrics_path", "max_context_tokens",
        "full_save_interval_windows", "supervision_scope_label", "training_mode_label",
        "loss_weighting_label", "prediction_window_ms", "frozen_compute", "mx_attention",
    }
    values = []
    for field in sorted(fields):
        name = "training_" + field
        variable = getattr(owner, name, None)
        if variable is not None and callable(getattr(variable, "get", None)):
            values.append((name, variable.get()))
    return tuple(values)


def restore_training_form(owner, values, *, source_checkpoint: str) -> None:
    # Source first: its traces may prefill defaults; restore the actual request
    # afterwards and make its chosen policy explicit for the confirmed launch.
    owner.training_model_path.set(source_checkpoint)
    for name, value in values:
        if name in {"training_model_path", "training_metrics_path"}:
            continue
        variable = getattr(owner, name, None)
        if variable is not None:
            variable.set(value)
    for name in ("training_train_start_tokens_explicit", "training_loss_weighting_explicit",
                 "training_training_mode_explicit"):
        setattr(owner, name, True)


def matching_dataset_mismatch(lines: Sequence[str], argv: Sequence[str]) -> dict | None:
    """Only a scoped machine marker from this exact Continue command can prompt."""
    from guipilot.training.continue_errors import (
        parse_continue_dataset_mismatch, training_request_fingerprint,
    )

    argv = tuple(str(value) for value in argv)
    if len(argv) < 4 or argv[1:3] != ("-m", "guipilot.training.entrypoint"):
        return None
    if "--restart-data-phase" in argv:
        return None  # A confirmed retry never loops into another confirmation.

    def argument(name):
        try:
            return argv[argv.index(name) + 1]
        except (ValueError, IndexError):
            return None

    if argument("--training-operation") != "continue":
        return None
    output, source = argument("--output-dir"), argument("--model-path")
    if not output or not source:
        return None
    fingerprint = training_request_fingerprint(argv[3:])
    for line in reversed(lines):
        marker = parse_continue_dataset_mismatch(line)
        if marker is None or marker.get("request_sha256") != fingerprint:
            continue
        try:
            marker_source = resolve_gui_path(marker["source_checkpoint"])
            marker_output = resolve_gui_path(marker["output_dir"])
            if (marker_source != resolve_gui_path(source) or marker_output != resolve_gui_path(output)
                    or marker_source.parent != marker_output):
                continue
        except (KeyError, TypeError, ValueError, OSError):
            continue
        digest = marker.get("source_manifest_sha256")
        if not isinstance(digest, str) or re.fullmatch("[0-9a-f]{64}", digest) is None:
            continue
        scope = argument("--supervision-scope")
        if scope is not None and marker.get("supervision_scope") != scope:
            continue
        return marker
    return None
