"""Regressions for GUI stop, immediate resume and simultaneous writers."""
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from guipilot.training import cli
from guipilot.training.output_guard import TrainingOutputBusy, output_writer_guard


def test_forced_exit_with_open_process_handle_can_resume(tmp_path):
    # A Windows venv launcher may have a different PID than the real lock owner.
    script = """
import os, sys
from pathlib import Path
from guipilot.training.output_guard import output_writer_guard
root = Path(sys.argv[1])
with output_writer_guard(root):
    import json
    (root/"training.lock").write_text(json.dumps(dict(pid=os.getpid())), encoding="utf-8")
    print(os.getpid(), flush=True)
    sys.stdin.readline()
    os._exit(1)  # bypass finally just like a forced GUI stop
"""
    with contextlib.ExitStack() as stack, subprocess.Popen([sys.executable, "-B", "-c", script, str(tmp_path)],
                          cwd=Path(__file__).resolve().parents[1],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        try:
            owner = int(child.stdout.readline())
            if os.name == "nt":
                import _winapi
                handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, owner)
                stack.callback(_winapi.CloseHandle, handle)
            assert cli._process_exists(owner)
            with pytest.raises(TrainingOutputBusy):
                with output_writer_guard(tmp_path):
                    pytest.fail("another writer holds the OS guard")
            with pytest.raises(TrainingOutputBusy):
                with cli._production_training_output_lock(tmp_path):
                    pytest.fail("must not take over a live writer")
        finally:
            child.stdin.close()
            child.wait(timeout=10)
        assert child.returncode == 1
        assert not cli._process_exists(owner)
        with cli._production_training_output_lock(tmp_path) as lock:
            assert json.loads(lock.read_text(encoding="utf-8"))["pid"] == os.getpid()
        assert not lock.exists()


def test_same_directory_exclusive_and_exception_releases_guard(tmp_path):
    with pytest.raises(ValueError, match="abort"):
        with cli._production_training_output_lock(tmp_path) as lock:
            with pytest.raises(TrainingOutputBusy):
                with output_writer_guard(tmp_path.resolve()):
                    pytest.fail("same directory")
            with cli._production_training_output_lock(tmp_path / "other"):
                assert lock.exists()
            raise ValueError("abort")
    with cli._production_training_output_lock(tmp_path):
        pass


@pytest.mark.skipif(os.name != "nt", reason="Windows process permissions")
def test_access_denied_does_not_steal_lock(tmp_path, monkeypatch):
    import _winapi

    path = tmp_path / "training.lock"
    original = b'{"pid": 76543}'
    path.write_bytes(original)
    def deny(*args):
        raise OSError(13, "access denied", None, 5)
    monkeypatch.setattr(_winapi, "OpenProcess", deny)
    with pytest.raises(TrainingOutputBusy, match="76543"):
        with cli._production_training_output_lock(tmp_path):
            pytest.fail("cannot verify old owner")
    assert path.read_bytes() == original
