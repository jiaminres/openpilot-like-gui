"""Temporary, target-scoped clock instrumentation for the production recorder.

``undo = install_probe(target_hwnd, events)`` patches only this Python process.
Always call ``undo()`` in a finally block. No windows, hooks, input injection,
recording sessions, files, model imports, or GPU work are started here.

Each accepted production edge appends a dictionary with:
  kind: mouse_left_down / mouse_left_up / key_a_down / key_a_up
  msg_ms: GetMessageTime's raw DWORD, unsigned and not unwrapped/rebased
  qpc_s: callback arrival, sampled by this comparison probe only
  recorded_event_s: message-derived time actually used by the recorder
  dispatch_qpc_s: perf_counter sampled when the WM_INPUT dispatcher is entered
  packet_id: process-local sequence linking edges from one WM_INPUT packet

GetMessageTime is sampled on the original message thread, while dispatching
the message most recently removed by its PeekMessageW. It is NOT sampled on
the recorder's later FIFO-draining thread. Instrumentation adds some overhead.
The supplied list never receives coordinates, text, other keys/buttons, titles,
or foreground-window identities. ``undo.errors`` contains error type names only
if best-effort observation or restoration was unable to complete.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import itertools
import math
import os
import threading
import time
from typing import Callable


_MARKER = "_guipilot_raw_clock_probe_undo"


def install_probe(target_hwnd: int, events: list) -> Callable[[], None]:
    """Observe accepted A/left-button edges without replacing their clocks.

    The original dispatcher and queue append method are always called exactly
    once; their exceptions and return values are preserved. Probe failures do
    not stop the recorder. Teardown is idempotent and does not overwrite any
    unrelated instrumentation installed after this one.
    """
    if isinstance(target_hwnd, bool) or not isinstance(target_hwnd, int) or target_hwnd <= 0:
        raise ValueError("target_hwnd must be a positive integer HWND")
    if not isinstance(events, list):
        raise TypeError("events must be a list")
    if os.name != "nt":
        raise OSError("The raw-clock probe requires Windows")

    from guipilot.capture import input_state

    if getattr(input_state, _MARKER, None) is not None:
        raise RuntimeError("A recorder raw-clock probe is already installed")

    # An independent DLL wrapper avoids modifying production ctypes signatures.
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    get_message_time = user32.GetMessageTime
    get_message_time.argtypes = ()
    get_message_time.restype = wintypes.LONG
    get_foreground_window = user32.GetForegroundWindow
    get_foreground_window.argtypes = ()
    get_foreground_window.restype = wintypes.HWND

    original_dispatch = input_state._dispatch_raw_input
    poller_type = input_state.WindowsRawInputStatePoller
    original_append = poller_type._append_pending_state_event
    local = threading.local()
    packet_ids = itertools.count(1)
    errors: list[str] = []
    state_lock = threading.Lock()
    active = True

    def note_error(exc: BaseException) -> None:
        # No messages/URLs/input values are copied into error diagnostics.
        with state_lock:
            if len(errors) < 32:
                errors.append(type(exc).__name__)

    def target_is_foreground() -> bool:
        return int(get_foreground_window() or 0) == target_hwnd

    def dispatch(dispatch_user32, lparam, *, event_timestamp_s, on_keyboard, on_mouse):
        context = None
        if active:
            try:
                if target_is_foreground():
                    context = {
                        "packet_id": next(packet_ids),
                        "msg_ms": int(get_message_time()) & 0xFFFFFFFF,
                        "dispatch_qpc_s": time.perf_counter(),
                        "key_kind": None,
                        "left_flags": 0,
                        "previous_left": None,
                    }
            except Exception as exc:
                note_error(exc)
        if context is None:
            # Nested unrelated dispatches must not inherit an outer packet.
            prior = getattr(local, "packet", None)
            local.packet = None
            try:
                return original_dispatch(dispatch_user32, lparam, event_timestamp_s=event_timestamp_s,
                                         on_keyboard=on_keyboard, on_mouse=on_mouse)
            finally:
                local.packet = prior

        prior = getattr(local, "packet", None)
        local.packet = context

        def keyboard(*args, **kwargs):
            context["arrival_s"] = time.perf_counter()
            try:
                if not args and int(kwargs.get("vkey", -1)) == 0x41:
                    edge = input_state._raw_keyboard_event_type(
                        flags=int(kwargs["flags"]), message=int(kwargs["message"]))
                    if edge in ("down", "up"):
                        context["key_kind"] = "key_a_" + edge
            except Exception as exc:
                note_error(exc)
            return on_keyboard(*args, **kwargs)

        def mouse(*args, **kwargs):
            context["arrival_s"] = time.perf_counter()
            try:
                if not args:
                    context["left_flags"] = int(kwargs.get("button_flags", 0)) & 0x0003
                    owner = getattr(on_mouse, "__self__", None)
                    if owner is not None:
                        context["previous_left"] = "MOUSE_LEFT" in owner.mouse_buttons_down
            except Exception as exc:
                note_error(exc)
            return on_mouse(*args, **kwargs)

        try:
            return original_dispatch(dispatch_user32, lparam, event_timestamp_s=event_timestamp_s,
                                     on_keyboard=keyboard, on_mouse=mouse)
        finally:
            local.packet = prior

    def append(poller, event):
        # Observe only events the production implementation actually accepted.
        result = original_append(poller, event)
        if not poller.pending_state_events or poller.pending_state_events[-1] is not event:
            return result
        context = getattr(local, "packet", None)
        if not active or context is None:
            return result
        try:
            queue = poller.pending_state_events
            if not queue or queue[-1] is not event:
                # A full production queue records its failure and returns
                # without accepting this event; do not report it as queued.
                return result
            kind = None
            reason = event.capture_reason
            expected_key = context["key_kind"]
            if expected_key is not None:
                expected_reason = "key_press" if expected_key.endswith("down") else "key_release"
                is_down = "KEY_A" in event.keys_down
                if reason == expected_reason and is_down == expected_key.endswith("down"):
                    kind = expected_key
            elif context["left_flags"]:
                is_down = "MOUSE_LEFT" in event.mouse_buttons_down
                previous_left = context["previous_left"]
                context["previous_left"] = is_down
                # A packet can contain left and right edges. A generic
                # mouse_press reason is not enough to identify the left edge.
                if previous_left is not None and is_down != previous_left:
                    flag = 0x0001 if is_down else 0x0002
                    expected_reason = "mouse_press" if is_down else "mouse_release"
                    if context["left_flags"] & flag and reason == expected_reason:
                        kind = "mouse_left_down" if is_down else "mouse_left_up"
            if kind is not None and target_is_foreground():
                qpc_s = float(event.timestamp_s)
                if not math.isfinite(qpc_s):
                    raise ValueError("Non-finite production event timestamp")
                events.append({
                    "kind": kind,
                    "msg_ms": context["msg_ms"],
                    "qpc_s": context["arrival_s"],
                    "recorded_event_s": qpc_s,
                    "dispatch_qpc_s": context["dispatch_qpc_s"],
                    "packet_id": context["packet_id"],
                })
        except Exception as exc:
            note_error(exc)
        return result

    def undo() -> None:
        nonlocal active
        with state_lock:
            if not active:
                return
            active = False
            if input_state._dispatch_raw_input is dispatch:
                input_state._dispatch_raw_input = original_dispatch
            else:
                errors.append("DispatcherChangedAfterInstallation")
            if poller_type._append_pending_state_event is append:
                poller_type._append_pending_state_event = original_append
            else:
                errors.append("AppenderChangedAfterInstallation")
            if getattr(input_state, _MARKER, None) is undo:
                delattr(input_state, _MARKER)

    undo.errors = errors
    # Nothing above this point changes production callables.
    input_state._dispatch_raw_input = dispatch
    poller_type._append_pending_state_event = append
    setattr(input_state, _MARKER, undo)
    return undo
