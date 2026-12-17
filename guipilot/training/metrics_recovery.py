"""Conservative repair of the default metrics stream after checkpoint rollback.

The caller must first validate the output run and dataset/training-plan identity,
and hold the production output/source locks. No checkpoint or model is modified.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from guipilot.training.metrics import _validate_metrics_payload
from guipilot.training.production_checkpoint import (
    ProductionCheckpointMetadata,
    is_production_checkpoint_metadata_verified,
)
from guipilot.training.sample_progress import has_sample_progress_fields, sample_progress_from_state
from guipilot.training.context_resume import checkpoint_context_budget_kind, has_context_budget_fields

CANONICAL_METRICS_FILENAME = "qwen-production-session-metrics.jsonl"
_INCOMPLETE_NUMBER = re.compile(
    r'(?<=[\[:,])\s*(-|-?(?:0|[1-9][0-9]*)\.|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?[eE][+-]?)\Z'
)


@dataclass(frozen=True, slots=True)
class MetricsRecoveryResult:
    checkpoint_step: int
    retained_records: int
    last_retained_step: int | None
    trimmed_records: int
    partial_tail: bool
    newline_added: bool
    diagnostic_path: Path
    diagnostic_bytes: int


def recover_canonical_training_metrics(
    *, output_dir: str | Path, metrics_path: str | Path,
    resume: ProductionCheckpointMetadata | None,
) -> MetricsRecoveryResult | None:
    """Archive an uncommitted tail, then atomically publish the legal <=K prefix.

    Only a verified artifact directly inside this output and its default metrics
    filename qualify. Missing records (including K itself) are never fabricated.
    Validation failures occur before creating files; I/O failures never replace
    the canonical file until the diagnostic and replacement are fully flushed.
    """
    output = Path(output_dir).resolve()
    canonical = output / CANONICAL_METRICS_FILENAME
    path = Path(metrics_path)
    # Resolve the *file*, too: a default-name symlink must not grant permission
    # to rewrite an unrelated external stream.
    if path.resolve() != canonical or not canonical.is_file():
        return None
    if (resume is None or not getattr(resume, "verified", False)
            or resume.artifact_dir.resolve().parent != output):
        return None
    if not is_production_checkpoint_metadata_verified(resume):
        return None
    checkpoint_step = resume.global_step
    if type(checkpoint_step) is not int or checkpoint_step < 0:
        raise ValueError("metrics recovery requires a nonnegative checkpoint step")
    state = resume.training_state
    if has_context_budget_fields(state):
        checkpoint_context_budget_kind(state)
    if has_sample_progress_fields(state) or has_context_budget_fields(state):
        if state.get("gradient_window_complete") is not True:
            raise ValueError("metrics recovery requires a completed gradient window checkpoint")
        sample_progress_from_state(state, completed_epochs=resume.completed_epochs, global_step=checkpoint_step)
    elif (state.get("global_step") != checkpoint_step
            or checkpoint_step != resume.completed_epochs * state["epoch_steps_at_save"]
            + state["current_epoch_step"]):
        raise ValueError("metrics recovery checkpoint progress is inconsistent")

    keep_end = 0
    tail_start = None
    last_kept_start = 0
    retained = trimmed = 0
    previous_step = None
    partial_tail = False
    prefix_has_newline = True
    with canonical.open("rb") as source:
        original_stat = os.fstat(source.fileno())
        offset = 0
        for number, raw in enumerate(source, 1):
            start = offset
            offset += len(raw)
            if not raw.strip():
                if tail_start is None:
                    keep_end = offset
                    last_kept_start = start
                    prefix_has_newline = raw.endswith(b"\n")
                continue
            try:
                text = raw.decode("utf-8")
                payload = json.loads(text)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                if not raw.endswith(b"\n") and _is_truncated_final_object(raw, error):
                    # readline reaches EOF for a non-newline-terminated line.
                    tail_start = start if tail_start is None else tail_start
                    partial_tail = True
                    continue
                raise ValueError(f"{canonical}:{number}: corrupt metrics; recovery refused") from error
            _validate_metrics_payload(payload, path=canonical, line_number=number)
            step = payload["step"]
            if type(step) is not int or step <= 0:
                raise ValueError(f"{canonical}:{number}: metrics step must be an integer")
            loss = payload["loss"]
            if (isinstance(loss, bool) or not isinstance(loss, (int, float))
                    or not math.isfinite(loss)):
                raise ValueError(f"{canonical}:{number}: metrics loss must be finite")
            if step <= checkpoint_step:
                if tail_start is not None or (previous_step is not None and step <= previous_step):
                    raise ValueError(f"{canonical}:{number}: duplicate/out-of-order committed metrics")
                retained += 1
                previous_step = step
                last_kept_start = start
                keep_end = offset
                prefix_has_newline = raw.endswith(b"\n")
            else:
                tail_start = start if tail_start is None else tail_start
                trimmed += 1
        if _stat_identity(os.fstat(source.fileno())) != _stat_identity(original_stat):
            raise RuntimeError("metrics changed during recovery validation")

    newline_added = bool(retained and not prefix_has_newline)
    if tail_start is None and not newline_added:
        return None
    # A newline-only repair backs up the original final line. A rollback backs
    # up exactly the raw removed suffix, so prefix+diagnostic recovers the input.
    diagnostic_start = last_kept_start if tail_start is None else tail_start
    diagnostic = output / (
        f"qwen-production-session-metrics.recovery-step-{checkpoint_step:09d}-"
        f"{uuid.uuid4().hex}.tail.jsonl"
    )
    temporary = None
    try:
        _assert_source_unchanged(canonical, original_stat)
        with canonical.open("rb") as source, diagnostic.open("xb") as backup:
            source.seek(diagnostic_start)
            shutil.copyfileobj(source, backup, length=1024 * 1024)
            backup.flush()
            os.fsync(backup.fileno())
        # No replacement is attempted until the diagnostic has closed cleanly.
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=output, prefix=".metrics-recovery-", suffix=".tmp", delete=False,
        ) as replacement:
            temporary = Path(replacement.name)
            with canonical.open("rb") as source:
                remaining = keep_end
                while remaining:
                    chunk = source.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise RuntimeError("metrics shortened during recovery")
                    replacement.write(chunk)
                    remaining -= len(chunk)
            if newline_added:
                replacement.write(b"\n")
            replacement.flush()
            os.fsync(replacement.fileno())
        _assert_source_unchanged(canonical, original_stat)
        os.replace(temporary, canonical)
        temporary = None
    except BaseException as error:
        # A failed backup/replace leaves the canonical untouched and keeps any
        # diagnostic for inspection; do not hide the original I/O exception.
        error.add_note(f"metrics recovery diagnostic (may be incomplete): {diagnostic}")
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as cleanup_error:
                error.add_note(f"metrics recovery temporary cleanup also failed: {cleanup_error}")
        raise
    return MetricsRecoveryResult(
        checkpoint_step, retained, previous_step, trimmed, partial_tail,
        newline_added, diagnostic, original_stat.st_size - diagnostic_start,
    )


def _is_truncated_final_object(raw: bytes, error: Exception) -> bool:
    """Recognize incomplete final JSON objects, not arbitrary malformed records."""
    if not raw.lstrip().startswith(b"{"):
        return False
    if isinstance(error, UnicodeDecodeError):
        if error.reason != "unexpected end of data" or error.end != len(raw):
            return False
        # A torn multibyte character cannot excuse corruption earlier on this
        # final line. The decoded preceding bytes must themselves be a possible
        # unfinished object (usually an unterminated string).
        prefix = raw[:error.start]
        try:
            json.loads(prefix.decode("utf-8"))
        except json.JSONDecodeError as prefix_error:
            return _is_truncated_final_object(prefix, prefix_error)
        return False
    if not isinstance(error, json.JSONDecodeError):
        return False
    text = error.doc.rstrip()
    if error.pos >= len(text):
        return True
    if error.msg.startswith("Unterminated string"):
        return True
    # The decoder points at the beginning of an unfinished literal, or after
    # the valid numeric part of an unfinished decimal/exponent. Require that
    # the *entire remaining token* can be completed by appending bytes; do not
    # accept corrupt tokens, whitespace inside them, or a closing bad object.
    if error.msg == "Expecting value":
        suffix = error.doc[error.pos:]
        if suffix and any(literal.startswith(suffix) and suffix != literal
                          for literal in ("true", "false", "null")):
            return True
    number = _INCOMPLETE_NUMBER.search(error.doc)
    if (error.msg in ("Expecting value", "Expecting ',' delimiter")
            and number is not None and number.start(1) <= error.pos):
        return True
    # An interrupted four-hex-digit escape is also a possible torn final write.
    if error.msg.startswith("Invalid \\uXXXX escape"):
        suffix = text[error.pos + 1:]
        return len(suffix) < 4 and all(c in "0123456789abcdefABCDEF" for c in suffix)
    return False


def _stat_identity(stat: os.stat_result) -> tuple[int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _assert_source_unchanged(path: Path, original_stat: os.stat_result) -> None:
    if path.resolve().parent != path.parent or _stat_identity(path.stat()) != _stat_identity(original_stat):
        raise RuntimeError("metrics changed during recovery; canonical file was not replaced")
