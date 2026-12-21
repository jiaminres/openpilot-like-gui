"""Focus gate for a single recording; foreground state is not a UI command."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

from .foreground_watch import TargetWatch


class RecordingFocus:
    def __init__(self, args):
        self.watch = TargetWatch(args.target_hwnd, args.target_pid)
        self.generation = getattr(args, "control_generation", None)
        self.path = (Path(str(args.control_file) + ".focus.json")
                     if self.generation and args.control_file else None)
        self.target = f"PID {args.target_pid}"
        try:
            import psutil
            try:
                self.target = psutil.Process(args.target_pid).name()
            except psutil.Error:
                pass
        except (ImportError, OSError):
            pass
        self.manual = False
        self.closed = False
        self.has_recorded = False
        self.pauses = 0
        self._sent = None
        self._pending = None

    def __enter__(self):
        self.watch.start()
        return self

    def __exit__(self, *_):
        self.watch.close()
        if self.path is not None:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("generation") == self.generation:
                    self.path.unlink(missing_ok=True)
            except (OSError, ValueError):
                pass

    def publish(self, state, reason=""):
        if state == "recording":
            self.has_recorded = True
        if self._sent == (state, reason):
            return
        if self.path is None:
            print(f"录制焦点 {self.target}: {state} {reason}", file=sys.stderr, flush=True)
        else:
            # The UI can miss a very short "recording" interval before a pause.
            data = dict(generation=self.generation, state=state, reason=reason, target=self.target,
                        has_recorded=self.has_recorded)
            tmp = None
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent,
                        prefix="guipilot-focus-", suffix=".tmp", encoding="utf-8", delete=False) as fp:
                    tmp = Path(fp.name)
                    json.dump(data, fp, ensure_ascii=False)
                os.replace(tmp, self.path)
            except OSError:
                # A status display failure must never bypass the input gate.
                if tmp is not None:
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
                return
        self._sent = (state, reason)

    def poll(self):
        reason, when = self.watch.poll()
        if reason == "closed":
            self.closed = True
            self.publish("closed", reason)
        return reason, when

    def loss(self):
        """Latch until the recorder acknowledges the cut, even on instant return."""
        if self._pending is None:
            state, stamp = self.poll()
            if state != "active":
                self._pending = state, stamp
        return self._pending

    def acknowledge(self):
        self._pending = None

    def ready(self, *, starting=False):
        state, _ = self.poll()
        if self.closed:
            return False
        if self.manual:
            self.publish("manual_paused", "manual")
        elif state != "active":
            self.publish("waiting" if starting else "auto_paused", state)
        else:
            return True
        return False
