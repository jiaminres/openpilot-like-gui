"""CPU-only checks for opt-in smoke diagnostics, never importing Torch."""
import importlib.util
import logging
import os
from pathlib import Path
import subprocess
import sys

import pytest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "smoke_renewal_gpu.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("smoke_gpu_diagnostics", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("option,value", [
    ("--pinned-frozen-gib", "nan"),
    ("--pinned-frozen-gib", "-1"),
    ("--traceback-after-seconds", "inf"),
    ("--traceback-after-seconds", "-1"),
])
def test_invalid_diagnostic_options_fail_before_gpu_import(tmp_path, option, value):
    result = subprocess.run([
        sys.executable, str(TOOL), "--allow-gpu", "--model-path", str(tmp_path),
        "--session-dir", str(tmp_path), option, value,
    ], capture_output=True, text=True, timeout=15)
    assert result.returncode == 2
    assert "finite nonnegative" in result.stderr
    assert "Traceback" not in result.stderr


def test_retired_backend_is_rejected_before_gpu_initialization(tmp_path, capsys):
    module = _load_tool()
    with pytest.raises(SystemExit) as exc:
        module.main(["--allow-gpu", "--model-path", str(tmp_path), "--session-dir", str(tmp_path),
                     "--frozen-compute", "pearl", "--measure-replay"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_replay_capture_requires_one_mx_window(tmp_path, capsys):
    module = _load_tool()
    with pytest.raises(SystemExit) as exc:
        module.main(["--allow-gpu", "--model-path", str(tmp_path), "--session-dir", str(tmp_path),
                     "--frozen-compute", "mxfp8", "--measure-replay", "--steps", "3", "--accumulation", "2"])
    assert exc.value.code == 2
    assert "--steps equal to --accumulation" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_diagnostics_restore_logger_environment_and_cancel_traceback(tmp_path, monkeypatch):
    module = _load_tool()
    scheduled = []
    cancelled = []
    monkeypatch.setattr(module.faulthandler, "dump_traceback_later",
                        lambda *args, **kwargs: scheduled.append((args, kwargs)))
    monkeypatch.setattr(module.faulthandler, "cancel_dump_traceback_later",
                        lambda: cancelled.append(True))
    monkeypatch.setenv("GUIPILOT_TRAIN_BUCKET_LIVE", "previous")
    logger = logging.getLogger("guipilot.training")
    previous_level = logger.level
    previous_handlers = list(logger.handlers)
    output = tmp_path / "debug.log"
    with pytest.raises(RuntimeError, match="test failure"):
        with module.smoke_diagnostics(output, 30):
            assert os.environ["GUIPILOT_TRAIN_BUCKET_LIVE"] == "1"
            logger.debug("diagnostic evidence")
            raise RuntimeError("test failure")
    assert "diagnostic evidence" in output.read_text(encoding="utf-8")
    assert logger.level == previous_level
    assert logger.handlers == previous_handlers
    assert os.environ["GUIPILOT_TRAIN_BUCKET_LIVE"] == "previous"
    assert scheduled[0][0] == (30,)
    assert scheduled[0][1]["repeat"] is True
    assert cancelled == [True]


def test_diagnostics_refuse_to_overwrite_previous_log(tmp_path):
    module = _load_tool()
    output = tmp_path / "debug.log"
    output.write_text("previous evidence", encoding="utf-8")
    with pytest.raises(FileExistsError):
        with module.smoke_diagnostics(output, 0):
            pass
    assert output.read_text(encoding="utf-8") == "previous evidence"


def test_smoke_holds_source_lock_and_releases_it_on_failure(tmp_path, monkeypatch):
    from guipilot.capture import recording_output_lock, RecordingDirectoryLockedError
    module = _load_tool()
    model = tmp_path / 'model'
    source = tmp_path / 'source'
    model.mkdir()
    source.mkdir()
    (source/'session.json').write_text('{}', encoding='utf-8')
    monkeypatch.setenv('TRITON_CACHE_DIR', str(tmp_path/'triton'))
    monkeypatch.setenv('TORCH_EXTENSIONS_DIR', str(tmp_path/'torch'))
    def fail(_args):
        with pytest.raises(RecordingDirectoryLockedError):
            with recording_output_lock(source):
                raise AssertionError('source must remain protected')
        raise RuntimeError('no GPU was imported or run')
    monkeypatch.setattr(module, 'run_smoke', fail)
    with pytest.raises(RuntimeError, match='no GPU'):
        module.main(['--allow-gpu', '--model-path', str(model), '--session-dir', str(source)])
    with recording_output_lock(source):
        pass


@pytest.mark.parametrize("resident_layers", ["0", "-1"])
def test_invalid_resident_layers_fail_before_gpu_import(tmp_path, resident_layers):
    result = subprocess.run([
        sys.executable, str(TOOL), "--allow-gpu", "--model-path", str(tmp_path),
        "--session-dir", str(tmp_path), "--max-resident-layers", resident_layers,
    ], capture_output=True, text=True, timeout=15)
    assert result.returncode == 2
    assert "max-resident-layers must be positive" in result.stderr
    assert "Traceback" not in result.stderr
