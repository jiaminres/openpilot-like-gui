"""Incremental EMA display reads no model state and never rewrites metrics."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from guipilot.recorder.loss_trend import LossEmaFileReader
from guipilot.recorder.training_ui import training_token_weighted_loss_trend


def row(step, loss, *, count=1, **metrics):
    return {"step": step, "loss": loss, "metrics": {"training_run_id": "run", "phase_id": "phase",
        "loss_weighting": "uniform", "supervised_token_count": count, **metrics}}


def line(payload):
    return json.dumps(payload, ensure_ascii=False, allow_nan=True).encode("utf-8") + b"\n"


def expected(payloads, *, half_life=2048):
    return training_token_weighted_loss_trend(tuple((item["step"], item["loss"], item["metrics"])
        for item in payloads), half_life_tokens=half_life)


def test_full_history_affects_ema_after_visible_records_are_evicted_and_file_is_unchanged(tmp_path):
    path = tmp_path / "metrics.jsonl"
    payloads = [row(index, 10. if index <= 260 else 1.) for index in range(1, 501)]
    path.write_bytes(b"".join(map(line, payloads)))
    before = path.read_bytes()
    reader = LossEmaFileReader(max_records=240)
    result = reader.read(path)
    assert len(result) == len(reader.points) == 240
    assert result[0][0] == 261 and result[-1][0] == 500
    assert reader.points[-1] == expected(payloads)[-1]
    assert reader.points[-1][2] == 500
    assert reader.points[-1][1] > 1.  # Not an EMA restarted at visible record261.
    assert hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(before).digest()
    assert list(tmp_path.iterdir()) == [path]


def test_unchanged_stat_returns_cache_without_reopening_and_append_only_reads_tail(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    payloads = [row(index, index / 100) for index in range(1, 1001)]
    path.write_bytes(b"".join(map(line, payloads)))
    reader = LossEmaFileReader()
    reader.read(path)
    real_open, calls = Path.open, []
    def checked_open(file, mode="r", *args, **kwargs):
        assert mode == "rb"
        handle = real_open(file, mode, *args, **kwargs)
        class ReadSpy:
            def __enter__(self): return self
            def __exit__(self, *args): return handle.__exit__(*args)
            def fileno(self): return handle.fileno()
            def seek(self, *args): return handle.seek(*args)
            def read(self, count=-1):
                value = handle.read(count)
                calls.append((count, len(value)))
                return value
        return ReadSpy()
    monkeypatch.setattr(Path, "open", checked_open)
    reader.read(path)
    assert calls == []
    with real_open(path, "ab") as stream:
        stream.write(line(row(1001, 0.1)))
    reader.read(path)
    assert sum(length for _count, length in calls) < 4096
    assert all(count > 0 for count, _length in calls)
    assert reader.points[-1] == expected([*payloads, row(1001, 0.1)])[-1]


def test_cache_does_not_mix_windows_path_creation_ctime_with_fstat_write_ctime(tmp_path, monkeypatch):
    import guipilot.recorder.loss_trend as module
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(line(row(1, 1.)))
    real_fstat = os.fstat
    class DifferentCtime:
        def __init__(self, info): self.info = info
        def __getattr__(self, name):
            if name == "st_ctime_ns":
                return self.info.st_ctime_ns + 123_456_700
            return getattr(self.info, name)
    monkeypatch.setattr(module.os, "fstat", lambda fd: DifferentCtime(real_fstat(fd)))
    reader = LossEmaFileReader()
    initial = reader.read(path)
    def forbidden_open(*_args, **_kwargs):
        pytest.fail("unchanged Path.stat version must use cache, regardless of fstat ctime semantics")
    monkeypatch.setattr(Path, "open", forbidden_open)
    assert reader.read(path) == initial
    assert reader.points == expected([row(1, 1.)])


def test_append_during_read_is_not_marked_cached_before_its_bytes_are_consumed(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    first, second = row(1, 9.), row(2, 1.)
    path.write_bytes(line(first))
    real_open, appended = Path.open, []
    def concurrent_open(file, mode="r", *args, **kwargs):
        assert mode == "rb"
        handle = real_open(file, mode, *args, **kwargs)
        class AppendDuringRead:
            def __enter__(self): return self
            def __exit__(self, *args): return handle.__exit__(*args)
            def fileno(self): return handle.fileno()
            def seek(self, *args): return handle.seek(*args)
            def read(self, count=-1):
                value = handle.read(count)
                if not appended:
                    with real_open(path, "ab") as writer:
                        writer.write(line(second))
                    appended.append(True)
                return value
        return AppendDuringRead()
    monkeypatch.setattr(Path, "open", concurrent_open)
    reader = LossEmaFileReader()
    assert [item[0] for item in reader.read(path)] == [1]
    assert reader.points == expected([first])
    assert [item[0] for item in reader.read(path)] == [1, 2]
    assert reader.points == expected([first, second])


def test_incomplete_utf8_and_json_line_are_pending_until_newline_without_double_consumption(tmp_path):
    path = tmp_path / "metrics.jsonl"
    first, second = row(1, 9.), row(2, 1., caption="中文")
    raw = line(second)
    split = raw.index("中".encode("utf-8")) + 1
    path.write_bytes(line(first) + raw[:split])
    reader = LossEmaFileReader()
    assert [item[0] for item in reader.read(path)] == [1]
    assert reader.warning == "" and reader.points[-1][2] == 1
    with path.open("ab") as stream:
        stream.write(raw[split:-1])  # Valid JSON but still no committing newline.
    assert [item[0] for item in reader.read(path)] == [1]
    with path.open("ab") as stream:
        stream.write(b"\n")
    assert [item[0] for item in reader.read(path)] == [1, 2]
    assert reader.points == expected([first, second])
    assert reader.read(path)[-1][0] == 2 and reader.points[-1][2] == 2


def test_truncate_missing_and_path_change_reset_ema(tmp_path):
    path, other = tmp_path / "metrics.jsonl", tmp_path / "other.jsonl"
    path.write_bytes(line(row(1, 9.)) + line(row(2, 8.)))
    reader = LossEmaFileReader()
    reader.read(path)
    path.write_bytes(line(row(1, 1.)))
    assert reader.read(path)[-1][1] == 1. and reader.points == expected([row(1, 1.)])
    other.write_bytes(line(row(3, 3.)))
    assert reader.read(other)[-1][0] == 3 and reader.points == expected([row(3, 3.)])
    other.unlink()
    assert reader.read(other) == () and reader.points == () and reader.warning == ""


def test_atomic_replacement_even_with_same_size_and_mtime_resets_file_identity(tmp_path):
    path, replacement = tmp_path / "metrics.jsonl", tmp_path / "replacement.jsonl"
    path.write_bytes(line(row(1, 9.)))
    info = path.stat()
    reader = LossEmaFileReader()
    reader.read(path)
    replacement.write_bytes(line(row(1, 1.)))
    os.utime(replacement, ns=(info.st_atime_ns, info.st_mtime_ns))
    replacement.replace(path)
    assert reader.read(path)[-1][1] == 1.
    assert reader.points == expected([row(1, 1.)])


def test_same_size_in_place_rewrite_resets(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(line(row(1, 9.)))
    reader = LossEmaFileReader()
    reader.read(path)
    previous = path.stat()
    with path.open("r+b") as stream:
        stream.write(line(row(1, 1.)))
    os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000))
    assert reader.read(path)[-1][1] == 1. and reader.points == expected([row(1, 1.)])


def test_same_inode_truncate_and_regrow_past_old_offset_is_detected_by_byte_probe(tmp_path):
    path = tmp_path / "metrics.jsonl"
    old = [row(index, 9.) for index in range(1, 8)]
    new = [row(index, 1.) for index in range(1, 12)]
    path.write_bytes(b"".join(map(line, old)))
    before_inode = path.stat().st_ino
    reader = LossEmaFileReader()
    reader.read(path)
    with path.open("wb") as stream:
        stream.write(b"".join(map(line, new)))
    assert path.stat().st_ino == before_inode
    assert len(reader.read(path)) == 11
    assert reader.points == expected(new)


def test_last_committed_probe_detects_rewrite_even_when_head_and_pending_read_tail_match(tmp_path):
    path = tmp_path / "metrics.jsonl"
    old = [row(index, 9.) for index in range(1, 11)]
    pending = row(11, 2., caption="x" * 700)
    prefix = b"".join(map(line, old))
    old_data = prefix + line(pending)[:-1]
    path.write_bytes(old_data)
    reader = LossEmaFileReader()
    reader.read(path)
    changed = [*old[:-1], row(10, 1.)]
    new_data = b"".join(map(line, changed)) + line(pending) + line(row(12, 3.))
    assert old_data[:256] == new_data[:256]
    assert old_data[-256:] == new_data[len(old_data)-256:len(old_data)]
    with path.open("wb") as stream:
        stream.write(new_data)
    assert len(reader.read(path)) == 12
    assert reader.points == expected([*changed, pending, row(12, 3.)])


def test_oversized_pending_line_is_bounded_and_following_valid_rows_recover(tmp_path, monkeypatch):
    import guipilot.recorder.loss_trend as module
    monkeypatch.setattr(module, "_MAX_LINE_BYTES", 512)
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b"x" * 600)
    reader = LossEmaFileReader()
    assert reader.read(path) == () and reader.warning
    assert len(reader._pending) <= 512
    with path.open("ab") as stream:
        stream.write(b"x" * 600 + b"\n" + line(row(1, 1.)))
    assert len(reader.read(path)) == 1
    assert reader.points == expected([row(1, 1.)])


def test_exact_json_step_integer_is_not_rounded_via_float(tmp_path):
    path = tmp_path / "metrics.jsonl"
    step = 2**60 + 1
    path.write_bytes(line(row(step, 1.)))
    reader = LossEmaFileReader()
    assert reader.read(path)[0][0] == step and reader.points[0][0] == step


@pytest.mark.parametrize("bad", [row(0, 1.), row(True, 1.), row(1.5, 1.), row(1, float("nan")), row(1, True)])
def test_invalid_step_or_loss_warns_without_mutating_file_or_ema(tmp_path, bad):
    path = tmp_path / "metrics.jsonl"
    valid = row(2, 2.)
    data = line(bad) + line(valid)
    path.write_bytes(data)
    reader = LossEmaFileReader()
    assert reader.read(path) == ((2, 2., valid["metrics"]),)
    assert reader.warning and reader.points == expected([valid])
    assert path.read_bytes() == data


def test_skipped_records_are_retained_only_on_request_and_do_not_advance_ema(tmp_path):
    path = tmp_path / "metrics.jsonl"
    values = [row(1, 3.), row(2, 0., loss_skipped=True), row(3, 1.)]
    path.write_bytes(b"".join(map(line, values)))
    reader = LossEmaFileReader()
    assert [item[0] for item in reader.read(path)] == [1, 3]
    points = reader.points
    assert [item[0] for item in reader.read(path, include_skipped=True)] == [1, 2, 3]
    assert reader.points == points == expected(values)


def test_run_and_phase_resets_are_delegated_to_the_same_ema_core(tmp_path):
    path = tmp_path / "metrics.jsonl"
    values = [row(1, 9.), row(2, 1., phase_id="next"), row(3, 2., training_run_id="another")]
    path.write_bytes(b"".join(map(line, values)))
    reader = LossEmaFileReader()
    reader.read(path)
    assert reader.points == expected(values)
    assert [point[2] for point in reader.points] == [1, 1, 1]


@pytest.mark.parametrize("ce_field", ["loss_token_sum", "unweighted_loss"])
def test_inverse_frequency_weight_mass_and_weighted_sum_do_not_change_ce_ema(tmp_path, ce_field):
    baseline_path, weighted_path = tmp_path / "plain.jsonl", tmp_path / "weighted.jsonl"
    counts, ce_values = (16, 32, 48), (2., 1., 4.)
    raw_objectives, weight_masses = (31., .01, 127.), (1e-10, 1e10, 1e-6)
    plain, weighted = [], []
    for step, (count, ce, objective, mass) in enumerate(zip(counts, ce_values, raw_objectives, weight_masses), 1):
        plain.append(row(step, ce, count=count, loss_token_sum=ce * count))
        fields = {ce_field: ce * count if ce_field == "loss_token_sum" else ce}
        if ce_field == "loss_token_sum":
            fields["unweighted_loss"] = 999.  # The recorded CE sum has priority.
        weighted.append(row(step, objective, count=count, loss_weighting="inverse_frequency",
            supervised_weight_mass=mass, weighted_loss_sum=objective * mass, **fields))
    baseline_path.write_bytes(b"".join(map(line, plain)))
    weighted_path.write_bytes(line(weighted[0]))
    data_before_append = weighted_path.read_bytes()
    baseline, reader = LossEmaFileReader(), LossEmaFileReader()
    baseline.read(baseline_path)
    reader.read(weighted_path)
    assert reader.points[0][1] == pytest.approx(ce_values[0])
    with weighted_path.open("ab") as stream:
        stream.write(b"".join(map(line, weighted[1:])))
    rows = reader.read(weighted_path)
    assert [item[1] for item in rows] == list(raw_objectives)  # Raw training objectives stay untouched.
    assert [point[0] for point in reader.points] == [point[0] for point in baseline.points]
    assert [point[2] for point in reader.points] == [point[2] for point in baseline.points]
    assert [point[1] for point in reader.points] == pytest.approx([point[1] for point in baseline.points])
    assert weighted_path.read_bytes() == data_before_append + b"".join(map(line, weighted[1:]))


def test_inverse_frequency_missing_ce_never_falls_back_to_weighted_training_loss(tmp_path):
    path = tmp_path / "metrics.jsonl"
    missing_ce = row(1, 99., count=500, loss_weighting="inverse_frequency",
        supervised_weight_mass=1e10, weighted_loss_sum=99e10)
    path.write_bytes(line(missing_ce))
    reader = LossEmaFileReader()
    assert reader.read(path)[0][1] == 99.  # Still a valid raw training metric.
    assert reader.points == ()
    valid_ce = row(2, 77., count=3, loss_weighting="inverse_frequency",
        supervised_weight_mass=1e-10, weighted_loss_sum=77e-10, unweighted_loss=1.5)
    with path.open("ab") as stream:
        stream.write(line(valid_ce))
    reader.read(path)
    assert len(reader.points) == 1
    assert reader.points[0][0] == 2 and reader.points[0][2] == 3
    assert reader.points[0][1] == pytest.approx(1.5)


@pytest.mark.parametrize("maximum", [0, -1, True, 2.5])
def test_invalid_bounds_rejected(maximum):
    with pytest.raises(ValueError):
        LossEmaFileReader(maximum)


def test_reader_import_is_pure_no_model_or_torch():
    code = ('import sys; from guipilot.recorder.loss_trend import LossEmaFileReader; '
            'LossEmaFileReader(); assert "torch" not in sys.modules; assert "guipilot.models" not in sys.modules')
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
