"""Build canonical review metadata in a cancellable GPU-hidden CPU child."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import threading

from guipilot.decision_review import (
    decision_review_cache_key, decision_review_source_versions, load_decision_review,
)
from .processes import terminate_process_tree


def review_cache_root() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".cache"))) / "GuiPilot" / "review-cache"


def load_canonical_review(session_dir: str | Path, *, cancel_event: threading.Event | None = None,
                          progress=None):
    root = Path(session_dir).resolve()
    before = decision_review_source_versions(root)
    key = decision_review_cache_key(root)
    output = review_cache_root() / "decisions" / f"{key}.json"
    projection = None
    if output.is_file():
        try:
            projection = load_decision_review(output)
        except (OSError, ValueError, KeyError, TypeError):
            projection = None
    if projection is None or projection.cache_key != key or Path(projection.session_dir).resolve() != root:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("review projection cancelled")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        env.setdefault("LOCALAPPDATA", str(Path.home() / ".cache"))
        command = [sys.executable, "-m", "guipilot.decision_review", "--session-dir", str(root),
                   "--output", str(output)]
        if progress:
            command.append("--progress")
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        # On Windows communicate(timeout=...) does not expose partial stdout.
        # Drain progress separately while communicate handles stderr and cancellation.
        reader = None
        if progress:
            stream, process.stdout = process.stdout, None
            def read_progress():
                with stream:
                    for line in stream:
                        key, _, value = line.strip().partition(":")
                        if key == "progress" and value.isdecimal():
                            progress(min(89, int(value)))
            reader = threading.Thread(target=read_progress, daemon=True, name="review-index-progress")
            reader.start()
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    terminate_process_tree(process)
                    process.communicate()
                    raise InterruptedError("review projection cancelled")
                try:
                    _stdout, stderr = process.communicate(timeout=.15)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if process.returncode:
                raise RuntimeError("决策画面载入失败：" + stderr[-1200:])
        finally:
            if process.poll() is None:
                terminate_process_tree(process)
                process.communicate()
            if reader:
                reader.join(timeout=1)
        if progress:
            progress(90)
        projection = load_decision_review(output)
    if (cancel_event is not None and cancel_event.is_set()):
        raise InterruptedError("review projection cancelled")
    if (decision_review_source_versions(root) != before or projection.cache_key != key
            or Path(projection.session_dir).resolve() != root):
        raise RuntimeError("素材在决策视图载入期间发生变化，请重新载入")
    return projection
