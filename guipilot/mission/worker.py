"""Private stdin/stdout worker for the execution page. One model, one active turn.

No listening socket or history files. A reader thread can interrupt decoding
without waiting for the model thread. Losing the parent pipe always disarms.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import threading
import time

from guipilot.mission.dialogue import Conversation
from guipilot.mission.policy import STOP_HOTKEY, execution_window_metadata


@dataclass
class Request:
    values: dict
    cancel: threading.Event = field(default_factory=threading.Event)
    reason: str = ""

    def interrupt(self, reason):
        if not self.cancel.is_set():
            self.reason = reason
            self.cancel.set()


class Mailbox:
    """Only a fresh, monotonically increasing, explicit send may start input."""
    def __init__(self):
        self.changed = threading.Condition()
        self.latest = 0
        self.active = self.pending = None
        self.closed = False

    def put(self, values):
        cmd = values["command"]
        with self.changed:
            if self.closed:
                return
            if cmd == "send":
                ident = values["id"]
                if type(ident) is not int or ident <= self.latest:
                    raise ValueError("拒绝过期轮次")
                self.latest = ident
            elif cmd not in ("pause", "close", "clear"):
                raise ValueError("未知推理命令")
            if self.active:
                self.active.interrupt("superseded" if cmd == "send" else cmd)
            if cmd == "pause" and self.pending:
                # Keep an already cancelled request in the queue solely to
                # acknowledge its turn ID. Never start a cancelled turn.
                self.pending.interrupt("pause")
            else:
                self.pending = Request(values) if cmd in ("send", "clear") else None
            self.closed = cmd == "close"
            self.changed.notify_all()

    def take(self):
        with self.changed:
            self.changed.wait_for(lambda: self.closed or self.pending is not None)
            self.active, self.pending = self.pending, None
            return self.active

    def read(self, stream):
        try:
            for line in stream:
                self.put(json.loads(line))
                if self.closed:
                    return
        finally:
            self.put({"command": "close"})


def command_lines(fd):
    """Chunked raw input does not lock sys.stdin or read long chats one byte at a time."""
    import os
    buffer = bytearray()
    while chunk := os.read(fd, 65536):
        buffer.extend(chunk)
        while (end := buffer.find(b"\n")) >= 0:
            line = bytes(buffer[:end])
            del buffer[:end+1]
            yield line


def validate_target(values, guard):
    if type(values.get("allow_thinking", True)) is not bool:
        raise ValueError("推导开关必须为布尔值")
    if values.get("command") != "send" or type(values.get("id")) is not int or values["id"] <= 0:
        raise ValueError("只有发送新指令才能启动执行")
    target = guard.identity
    if (target.hwnd != values["hwnd"] or target.process_id != values["pid"]
            or target.bbox != tuple(values["bounds"])):
        raise ValueError("目标窗口身份、位置或尺寸已改变，请重新选择")
    x, y, w, h = values["region"]
    if any(type(n) is not int for n in (x, y, w, h)) or w <= 0 or h <= 0:
        raise ValueError("目标区域无效")
    l, top, r, b = target.bbox
    if not (l <= x < x + w <= r and top <= y < y + h <= b):
        raise ValueError("目标区域超出绑定窗口")
    for key, upper in (("actions", 512), ("prefix", 32768)):
        if type(values[key]) is not int or not 1 <= values[key] <= upper:
            raise ValueError(f"运行参数越界：{key}")
    return (target.hwnd, target.process_id, target.bbox, (x, y, w, h))


def check_training_owner(model_path):
    """Also catch a different workbench using the checkpoint directory; never take its lock."""
    # This must run before importing Torch or any training modules.
    from psutil import pid_exists
    for base in (model_path, model_path.parent):
        lock = base / "training.lock"
        if not lock.exists():
            continue
        owner = json.loads(lock.read_text(encoding="utf-8"))
        pid = owner.get("pid") if isinstance(owner, dict) else None
        if type(pid) is not int or not 0 < pid <= 0xffffffff:
            raise RuntimeError("无法确认训练锁状态，请先确认训练已经退出")
        if pid_exists(pid):
            raise RuntimeError(f"训练进程 {pid} 仍在使用此输出目录，请等待训练结束后加载")


def execute_turn(request, live, handle, tokenizer, schema, emit):
    from guipilot.actions import GuiActionDecodeConfig, GuiActionTokenController
    from guipilot.capture import PillowScreenSource, ScreenCaptureRegion
    from guipilot.controls.safety import SafetyLimits
    from guipilot.executor import (ExecutionViewport, WindowGuard, REAL_INPUT_ARMING_PHRASE,
                                   build_keyboard_mouse_executor)
    from guipilot.executor.plan import ActionPlanCancelled
    from guipilot.executor.window_guard import WindowGuardWatchdog, WindowGuardViolation
    from guipilot.inference.runtime import GuiAgentRuntimeConfig
    from guipilot.mission.runner import Stuck
    from guipilot.mission.timeline import PlanExpired
    from guipilot.recorder.live_annotation_hotkey import WindowsGlobalHotkey

    v = request.values
    chat = Conversation.from_payload(v["chat"])
    if not chat.last or not chat.last.user:
        raise ValueError("只有新的用户消息才能启动执行")
    guard = WindowGuard.bind(v["hwnd"])
    identity = validate_target(v, guard)
    controller = GuiActionTokenController(limits=SafetyLimits(max_mouse_delta=4))
    cfg = GuiAgentRuntimeConfig.from_text(
        tokenizer=tokenizer, system_prompt=chat.system(), task_text=chat.last.content(active=True),
        max_history_prefix_tokens=v["prefix"], device=handle.device, token_schema=schema,
        allow_thinking=v.get("allow_thinking", True),
        action_representation=handle.model.action_representation, training_mode=handle.model.training_mode,
        decode_config=GuiActionDecodeConfig(max_steps=v["actions"], stop_at_message_end=True))
    cancel = request.cancel
    with ExitStack() as stack:
        if cancel.is_set():
            return request.reason
        hotkey = WindowsGlobalHotkey(STOP_HOTKEY, on_pressed=lambda: request.interrupt("hotkey")).start()
        stack.callback(hotkey.close)
        emit("focus")
        # The desktop has already hidden its setup window. Give Windows time
        # to focus the selected game; never ask for input against a fallback.
        until = time.monotonic() + 5
        while not cancel.is_set():
            try:
                guard.assert_safe()
                break
            except WindowGuardViolation:
                if time.monotonic() >= until:
                    return "focus_lost"
                cancel.wait(.04)
        if cancel.is_set():
            return request.reason
        viewport = ExecutionViewport(left=v["region"][0], top=v["region"][1],
                                     width=v["region"][2], height=v["region"][3])
        # The private worker accepts input only for this explicit, target-bound
        # send. Do not pass an authorization phrase through the conversation.
        executor = build_keyboard_mouse_executor(
            "native", allow_real_input=True, arming_phrase=REAL_INPUT_ARMING_PHRASE,
            safety_limits=controller.limits, viewport=viewport, window_guard=guard)
        stack.callback(executor.close)
        source = PillowScreenSource(region=ScreenCaptureRegion(*v["region"]),
                                    target_size=(handle.expected_rgb_width, handle.expected_rgb_height))

        def violation():
            request.interrupt("focus_lost")
            executor.release_all_best_effort()

        def capture():
            guard.assert_safe()
            image = source.frame()
            guard.assert_safe()
            return image

        watcher = WindowGuardWatchdog(guard, on_violation=violation, external_cancel_event=cancel)
        try:
            watcher.start()
            emit("running")
            return live.run(chat=chat, config=cfg, target=identity, executor=executor, controller=controller,
                            capture=capture, emit=emit, cancel=cancel)
        except Stuck as exc:
            emit("blocked", reason=str(exc))
            return "needs_user"
        except WindowGuardViolation:
            return "focus_lost"
        except PlanExpired:
            return "expired"
        except ActionPlanCancelled:
            return request.reason or "pause"
        finally:
            watcher.close()
            executor.release_all_best_effort()
            if executor.keys_down or executor.mouse_buttons_down:
                raise RuntimeError("未能确认释放全部键鼠，请立即检查")


def serve(box, handle, tokenizer, schema, publish):
    from guipilot.mission.live_chat import LiveConversation

    live = LiveConversation(handle.model)
    publish("loaded", prefill_graph=getattr(handle.model, "execution_prefill", None) is not None)
    while (request := box.take()) is not None:
        if request.values["command"] == "clear":
            live.clear()
            continue
        ident = request.values["id"]

        def emit(kind, **fields):
            # One state per simultaneous group. Do not expose raw action
            # tokens, relative motion, coordinates or planned events to Tk.
            if kind == "action":
                publish("keys", id=ident, keys=fields["keys"], buttons=fields["buttons"], wheel=fields["wheel"])
            elif kind in ("intent", "message", "focus", "running", "blocked", "compacted", "metrics", "context"):
                publish(kind, id=ident, **fields)

        reason = "error"
        try:
            if not request.cancel.is_set():
                reason = execute_turn(request, live, handle, tokenizer, schema, emit)
        except Exception as exc:
            publish("fault", id=ident, reason=str(exc)[:480])
        finally:
            publish("paused", id=ident, reason=request.reason or reason)
    live.clear()


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--model-path", type=Path, required=True)
    args = parser.parse_args()
    lock = threading.Lock()

    def publish(event, **fields):
        with lock:
            print("chat=" + json.dumps(dict(event=event, **fields), ensure_ascii=True), flush=True)

    box = Mailbox()
    handle = None
    try:
        check_training_owner(args.model_path)
        metadata = execution_window_metadata(args.model_path, mission=True, intention_mode="optional")
        if metadata is None:
            raise ValueError("会话模式需要双词元窗口模型，请选用当前训练产物")
        from guipilot.capture import configure_windows_dpi_awareness
        if not configure_windows_dpi_awareness():
            raise RuntimeError("无法建立物理像素坐标")
        from guipilot.inference.cli import load_runtime_tokenizer, load_runtime_token_schema
        from guipilot.inference.runtime_models import build_runtime_model
        from guipilot.models.backbone import ModelSpec
        schema = load_runtime_token_schema(args.model_path)
        tokenizer = load_runtime_tokenizer("gui-vla", args.model_path, token_schema=schema)
        layers = ModelSpec.from_model_path(args.model_path).num_layers
        handle = build_runtime_model("gui-vla", model_path=args.model_path, device="cuda",
                                     qwen_resident_chunk_layers=layers)
        from guipilot.inference.resident_prefill import prepare_execution_prefill
        publish("warming")
        prepare_execution_prefill(handle, tokenizer, schema)
        # No input is possible before this point. If loading failed there
        # must be no blocked reader keeping the worker alive at shutdown.
        threading.Thread(target=box.read, args=(command_lines(sys.stdin.fileno()),),
                         name="chat-control", daemon=True).start()
        serve(box, handle, tokenizer, schema, publish)
    except Exception as exc:
        publish("fault", reason=str(exc)[:512])
        return 1
    finally:
        if handle:
            handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
