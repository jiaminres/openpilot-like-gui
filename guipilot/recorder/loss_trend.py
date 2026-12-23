"""Read-only, incremental JSONL history for display-only token-time EMA.

Only rows/points are bounded; the EMA has consumed the whole valid file, not
just its visible tail. Files are never rewritten. Appends cost the new bytes
plus fixed-size prefix/committed-tail/read-tail probes. These probes detect
normal truncate-and-regrow/replacement, not adversarial middle rewrites that
preserve every probed byte and file identity/stat metadata.
"""
from __future__ import annotations

from collections import deque
import json
import math
import os
from pathlib import Path
from typing import Any, BinaryIO

from .training_ui import LOSS_TREND_HALF_LIFE_TOKENS, TokenLossEma

_CHUNK_BYTES = 64 * 1024
_PROBE_BYTES = 256
_MAX_LINE_BYTES = 16 * 1024 * 1024
Row = tuple[int, float, dict[str, Any]]
Point = tuple[int, float, int]

# Older rows keep only the display fields, not per-layer/profiler payloads.
_HISTORY_FIELDS = (
    "epoch", "sequence_position", "sequence_position_ms", "session_id", "session_index", "session",
    "train_step_seconds", "step_seconds", "loss_skipped", "loss_weighting", "training_mode",
    "train_start_tokens", "supervision_scope", "loss_objective_checksum", "loss_mask_policy", "phase_id",
    "training_run_id", "configured_micro_batch_size", "gradient_accumulation_steps", "phase_start_global_step",
    "checkpoint_dataset_label", "data_phase_id", "phase_step",
    "supervised_token_count", "loss_formula", "unweighted_loss", "wrong_top1_penalty",
    "zero_supervision_fast_path", "empty_supervision_window", "private_prediction_suffix_executed",
    "private_native_visual_executed", "cache_history_forward_tokens", "cache_replay_prefix_tokens",
    "prefix_vjp_flushed_before_optimizer", "prefix_vjp_recorded_transitions",
)


def _identity(info: os.stat_result) -> tuple[int, int]:
    return int(info.st_dev), int(info.st_ino)


def _version(info: os.stat_result) -> tuple[object, ...]:
    return (*_identity(info), int(info.st_size), int(info.st_mtime_ns), int(info.st_ctime_ns))


class _FileChangedDuringRead(OSError):
    pass


class LossEmaFileReader:
    """One metrics file at a time, with no imports of Torch or model code."""

    def __init__(self, max_records: int = 240, *, half_life_tokens: int = LOSS_TREND_HALF_LIFE_TOKENS,
                 retain_history: bool = False):
        if type(max_records) is not int or max_records <= 0:
            raise ValueError("max_records must be a positive integer")
        self.max_records = max_records
        self.retain_history = retain_history
        self._ema = TokenLossEma(half_life_tokens=half_life_tokens)
        self._reset()

    def _reset(self) -> None:
        self._ema.reset()
        self._records: deque[Row] = deque(maxlen=self.max_records)
        self._points: deque[Point] = deque(maxlen=self.max_records)
        self.history: list[Row] = []
        self.history_points: list[Point] = []
        self.history_point_positions: list[int] = []
        self._path: Path | None = None
        self._file_identity: tuple[int, int] | None = None
        self._cache_version: tuple[object, ...] | None = None
        self._offset = self._committed_offset = 0
        self._pending = b""
        self._discard_line = False
        self._head = self._read_tail = self._committed_tail = b""
        self._probes: tuple[tuple[int, bytes], ...] = ()
        self._warning = ""

    @property
    def points(self) -> tuple[Point, ...]:
        return tuple(self._points)

    @property
    def warning(self) -> str:
        return self._warning

    def _rows(self, include_skipped: bool) -> tuple[Row, ...]:
        return tuple(row for row in self._records if include_skipped or not row[2].get("loss_skipped"))

    def read(self, path: str | Path, include_skipped: bool = False) -> tuple[Row, ...]:
        if type(include_skipped) is not bool:
            raise ValueError("include_skipped must be a boolean")
        return self._read(Path(path).resolve(strict=False), include_skipped, retries=1)

    def _read(self, path: Path, include_skipped: bool, *, retries: int) -> tuple[Row, ...]:
        try:
            info = path.stat()
        except FileNotFoundError:
            self._reset()
            return ()
        except OSError:
            self._reset()
            self._warning = "指标文件暂时无法读取"
            return ()
        if self._path == path and self._cache_version == _version(info):
            return self._rows(include_skipped)
        try:
            with path.open("rb") as stream:
                opened = os.fstat(stream.fileno())
                # On Windows fstat's ctime can be last-write time while
                # Path.stat reports creation time. Never compare those two
                # meanings as if they were the same cache-version field.
                opened_version = (*_identity(opened), int(opened.st_size),
                    int(opened.st_mtime_ns), int(info.st_ctime_ns))
                changed = (self._path != path or self._file_identity != _identity(opened)
                    or opened.st_size < self._offset
                    or opened.st_size == self._offset and self._cache_version != opened_version)
                if not changed and not self._probes_match(stream):
                    changed = True
                if changed:
                    self._reset()
                self._path, self._file_identity = path, _identity(opened)
                stream.seek(self._offset)
                remaining = opened.st_size - self._offset
                # Read only this stat snapshot. Bytes appended during parsing
                # remain for the next poll and must not be marked as cached.
                while remaining:
                    chunk = stream.read(min(_CHUNK_BYTES, remaining))
                    if not chunk:
                        raise _FileChangedDuringRead("metrics truncated during read")
                    self._consume(chunk)
                    remaining -= len(chunk)
                self._remember_probes()
                if not self._probes_match(stream):
                    raise _FileChangedDuringRead("metrics rewritten during read")
                current = path.stat()
                if _identity(current) != self._file_identity or current.st_size < self._offset:
                    raise _FileChangedDuringRead("metrics replaced during read")
                # Cache only the byte snapshot actually consumed. Current
                # path size/mtime may already include an unread concurrent
                # append; only its path-stat ctime supplies the correct API.
                self._cache_version = (*_identity(opened), int(opened.st_size),
                    int(opened.st_mtime_ns), int(current.st_ctime_ns))
        except FileNotFoundError:
            self._reset()
            return ()
        except _FileChangedDuringRead:
            self._reset()
            if retries:
                return self._read(path, include_skipped, retries=retries - 1)
            self._warning = "指标文件正在轮换，等待下次读取"
            return ()
        except OSError:
            self._reset()
            self._warning = "指标文件暂时无法读取"
            return ()
        return self._rows(include_skipped)

    def _remember_probes(self) -> None:
        probes = ((0, self._head),
                  (self._committed_offset - len(self._committed_tail), self._committed_tail),
                  (self._offset - len(self._read_tail), self._read_tail))
        self._probes = tuple(dict.fromkeys((start, data) for start, data in probes if data))

    def _probes_match(self, stream: BinaryIO) -> bool:
        for start, data in self._probes:
            stream.seek(start)
            if stream.read(len(data)) != data:
                return False
        return True

    def _consume(self, chunk: bytes) -> None:
        if len(self._head) < _PROBE_BYTES:
            self._head += chunk[:_PROBE_BYTES - len(self._head)]
        self._read_tail = (self._read_tail + chunk)[-_PROBE_BYTES:]
        base = self._offset - len(self._pending)
        data = self._pending + chunk
        self._offset += len(chunk)
        self._pending = b""
        position = 0
        while True:
            end = data.find(b"\n", position)
            if end < 0:
                break
            line = data[position:end]
            self._committed_offset = base + end + 1
            self._committed_tail = (line + b"\n")[-_PROBE_BYTES:]
            if self._discard_line:
                self._discard_line = False
            elif len(line) > _MAX_LINE_BYTES:
                self._warning = "已忽略过长的指标行"
            else:
                self._accept_line(line)
            position = end + 1
        tail = data[position:]
        if self._discard_line:
            return
        if len(tail) > _MAX_LINE_BYTES:
            self._warning = "已忽略过长的指标行"
            self._discard_line = True
        else:
            self._pending = tail

    def _accept_line(self, raw: bytes) -> None:
        if not raw.strip():
            return
        try:
            payload = json.loads(raw.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._warning = "已忽略无法解析的完整指标行"
            return
        if not isinstance(payload, dict):
            self._warning = "已忽略非对象指标行"
            return
        try:
            raw_step, raw_loss = payload["step"], payload["loss"]
            if isinstance(raw_step, bool) or isinstance(raw_loss, bool):
                raise ValueError("invalid step/loss")
            if isinstance(raw_step, int):
                step = raw_step  # Do not round large exact JSON integers through float.
            else:
                number = float(raw_step)
                if not math.isfinite(number) or not number.is_integer():
                    raise ValueError("invalid step")
                step = int(number)
            loss = float(raw_loss)
            if step <= 0 or not math.isfinite(loss):
                raise ValueError("invalid step/loss")
        except (KeyError, TypeError, ValueError, OverflowError):
            self._warning = "已忽略非有限或无效损失/步数指标，请检查训练日志"
            return
        metrics = payload.get("metrics")
        metrics = dict(metrics) if isinstance(metrics, dict) else {}
        self._records.append((step, loss, metrics))
        if self.retain_history:
            reduced = {name: metrics[name] for name in _HISTORY_FIELDS if name in metrics}
            phase_config = metrics.get("phase_config")
            if isinstance(phase_config, dict):
                for name in ("training_mode", "loss_objective_checksum", "loss_mask_policy", "supervision_scope", "loss_formula"):
                    if name in phase_config:
                        reduced.setdefault(name, phase_config[name])
            self.history.append((step, loss, reduced))
        point = self._ema.update(step, loss, metrics)
        if point is not None:
            self._points.append(point)
            if self.retain_history:
                self.history_points.append(point)
                self.history_point_positions.append(len(self.history) - 1)
