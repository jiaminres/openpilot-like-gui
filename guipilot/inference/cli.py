from __future__ import annotations

import argparse
import os
import json
from math import isfinite
import time
from pathlib import Path
import threading

from guipilot.actions import GuiActionTokenController, GuiActionDecodeConfig
from guipilot.capture import PillowScreenSource, ScreenCaptureRegion, configure_windows_dpi_awareness
from guipilot.controls.safety import SafetyLimits
from guipilot.executor import build_keyboard_mouse_executor
from guipilot.executor import ExecutionViewport
from guipilot.executor import WindowGuard, REAL_INPUT_ARMING_PHRASE
from guipilot.executor.plan import ActionPlanCancelled
from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID, GuiTokenSchema
from guipilot.inference import GuiAgentRuntime, GuiAgentRuntimeConfig, RuntimeModelHandle, build_runtime_model
from guipilot.config_defaults import runtime_cache_environment
from guipilot.mission.advisor import DEFAULT_MODEL, RescueSettings
from guipilot.mission.policy import MAX_SECONDS, MAX_OBSERVATIONS, STOP_HOTKEY, execution_window_metadata
from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1, saved_action_representation


DEFAULT_GUI_AGENT_SYSTEM_PROMPT = (
  "You are a careful GUI automation agent. Follow the user task and avoid irreversible actions."
)


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Run a trained GUI agent against a bound window with real input", allow_abbrev=False)
  parser.add_argument("--steps", type=int, default=2)
  parser.add_argument("--action-steps", type=int, default=64)
  parser.add_argument("--interval-ms", type=int, default=0)
  parser.add_argument("--source", choices=("screen",), default="screen")
  parser.add_argument("--width", type=int, default=1344)
  parser.add_argument("--height", type=int, default=768)
  parser.add_argument("--left", type=int)
  parser.add_argument("--top", type=int)
  parser.add_argument("--capture-width", type=int)
  parser.add_argument("--capture-height", type=int)
  parser.add_argument("--max-history-prefix-tokens", type=int, default=32768)
  parser.add_argument("--task", default="")
  parser.add_argument("--system-prompt", default=DEFAULT_GUI_AGENT_SYSTEM_PROMPT)
  parser.add_argument("--max-mouse-delta", type=int, default=4)
  parser.add_argument("--model", choices=("gui-vla",), default="gui-vla")
  parser.add_argument("--model-path", type=Path, default=DEFAULT_QWEN36_LOCAL_PATH)
  parser.add_argument("--qwen-resident-chunk-layers", type=int, default=6)
  parser.add_argument("--checkpoint", type=Path)
  parser.add_argument("--device", default="cuda")
  parser.add_argument("--disable-incremental-cache", action="store_true")
  parser.add_argument("--intention-mode", choices=("optional", "disabled", "required"), default="optional")
  parser.add_argument("--max-intention-tokens", type=int, default=64)
  parser.add_argument("--no-thinking", action="store_true", help="窗口模式下禁止新生成推导块")
  parser.add_argument("--max-native-new-tokens", type=int, default=2048)
  parser.add_argument("--json", action="store_true", dest="json_output")
  parser.add_argument("--executor", choices=("native",), required=True, help="Explicitly select real keyboard/mouse execution")
  parser.add_argument("--allow-real-input", action="store_true")
  parser.add_argument("--real-input-arming-phrase", default="")
  parser.add_argument("--target-hwnd", type=lambda value: int(value, 0))
  parser.add_argument("--dpi-scale", type=float, default=1.0)
  parser.add_argument("--region-coordinates", choices=("physical", "logical"), default="physical")
  parser.add_argument("--control-file", type=Path)
  parser.add_argument("--control-generation", default="")
  parser.add_argument("--max-wall-seconds", type=float, default=300.0)
  parser.add_argument("--startup-delay-seconds", type=float, default=0.0)
  parser.add_argument("--mission", action="store_true", help="持续目标、实时计划和窗口动作调度")
  parser.add_argument("--rescue", choices=("off", "text", "image"), default="off")
  parser.add_argument("--rescue-model", default=DEFAULT_MODEL)
  parser.add_argument("--rescue-budget", type=int, default=3)
  return parser


def main(argv: list[str] | None = None) -> int:
  os.environ.update(runtime_cache_environment())
  args = build_arg_parser().parse_args(argv)
  _validate_args(args)
  token_schema = load_runtime_token_schema(args.model_path)
  if not configure_windows_dpi_awareness():
    raise RuntimeError("Unable to establish physical DPI coordinates; native input remains disabled")
  # Cheap configuration/window checks happen before a large model is loaded.
  controller = GuiActionTokenController(limits=SafetyLimits(max_mouse_delta=args.max_mouse_delta))
  region = _region_from_args(args)
  viewport = ExecutionViewport(
    left=region.left, top=region.top, width=region.width, height=region.height)
  window_guard = WindowGuard.bind(args.target_hwnd)
  left, top, right, bottom = window_guard.identity.bbox
  if not (left <= region.left and top <= region.top
          and region.left + region.width <= right and region.top + region.height <= bottom):
    raise ValueError("capture viewport must stay inside the bound target window")
  monitor = RuntimeStopMonitor(args.control_file, args.control_generation, args.max_wall_seconds)
  monitor.start()

  handle = None
  hotkey = None
  executor = None
  step_payloads = []
  shutdown_events: list[str] = []
  try:
    if args.mission:
      from guipilot.recorder.live_annotation_hotkey import WindowsGlobalHotkey
      hotkey = WindowsGlobalHotkey(STOP_HOTKEY, on_pressed=lambda: monitor.stop("hotkey_stop")).start()
    if args.mission and monitor.cancel_event.is_set():
      raise ActionPlanCancelled("启动已取消")
    print("execution_stage=loading_model", flush=True) if not args.json_output else None
    handle = build_runtime_model(
      args.model, device=args.device, checkpoint_path=args.checkpoint,
      model_path=args.model_path, qwen_resident_chunk_layers=args.qwen_resident_chunk_layers)
    if args.mission and monitor.cancel_event.is_set():
      raise ActionPlanCancelled("模型装载时已取消")
    _validate_runtime_dimensions(args, handle)
    executor = build_keyboard_mouse_executor(
      args.executor,
      allow_real_input=args.allow_real_input,
      arming_phrase=args.real_input_arming_phrase,
      safety_limits=controller.limits,
      viewport=viewport,
      window_guard=window_guard,
    )
    source = build_frame_source(args)
    tokenizer = load_runtime_tokenizer(args.model, args.model_path, token_schema=token_schema)
    runtime_config = GuiAgentRuntimeConfig.from_text(
        tokenizer=tokenizer,
        system_prompt=args.system_prompt,
        task_text=args.task,
        max_history_prefix_tokens=args.max_history_prefix_tokens,
        device=handle.device,
        use_incremental_cache=not args.disable_incremental_cache,
        token_schema=token_schema,
        intention_mode=args.intention_mode,
        allow_thinking=not args.no_thinking,
        max_intention_tokens=args.max_intention_tokens,
        max_native_new_tokens=args.max_native_new_tokens,
        decode_config=GuiActionDecodeConfig(max_steps=args.action_steps, stop_at_message_end=True),
      )
    if args.mission:
      return _execute_mission(args, handle, controller, executor, runtime_config, source, window_guard, monitor)
    runtime = GuiAgentRuntime(model=handle.model, executor=executor, controller=controller, config=runtime_config)
    if args.startup_delay_seconds:
      if not args.json_output:
        print(f"execution_stage=focus_target delay_seconds={args.startup_delay_seconds:g}", flush=True)
      monitor.cancel_event.wait(args.startup_delay_seconds)
    for step_index in range(args.steps):
      if monitor.cancel_event.is_set():
        break
      window_guard.assert_safe()
      capture_watchdog = executor.create_window_watchdog(monitor.cancel_event)
      if capture_watchdog is not None:
        capture_watchdog.start()
      try:
        frame, observation_started_at = _capture_observation(source, now=runtime.scheduler.now)
        if capture_watchdog is not None:
          capture_watchdog.raise_if_failed()
      finally:
        if capture_watchdog is not None:
          capture_watchdog.close()
      result = runtime.step(frame, observation_started_at=observation_started_at, cancel_event=monitor.cancel_event)
      step_payloads.append(
        {
          "step_index": result.step_index,
          "frame_shape": list(frame.shape),
          "action_representation": runtime.action_representation,
          "token_offsets": (list(result.action_result.token_offsets)
                            if runtime.action_representation == GUI_TOKENS_V1 else None),
          "native_token_ids": (list(result.action_result.token_ids)
                               if runtime.action_representation == NATIVE_TEXT_V1 else None),
          "native_text": getattr(result.action_result, "decoded_text", None),
          "semantic_action_token_ids": list(getattr(result.action_result, "semantic_action_token_ids", ())),
          "forced_insertions": list(getattr(result.action_result, "forced_insertions", ())),
          "events": list(result.events),
          "history_clips_shape": list(result.history_clips_shape),
          "action_history_before": result.action_history_token_count_before,
          "action_history_after": result.action_history_token_count_after,
          "prompt_token_count": len(result.prompt.token_ids),
          "visual_memory_count": result.prompt.visual_memory_count,
          "inference_elapsed_ms": result.inference_elapsed_ms,
          "scheduled_wait_ms": result.scheduled_wait_ms,
        }
      )
      if not args.json_output:
        print(f"execution_step={step_index + 1} controls={len(result.action_result.controls)} "
              f"inference_ms={result.inference_elapsed_ms:.1f} wait_ms={result.scheduled_wait_ms:.1f}", flush=True)
      if args.interval_ms > 0 and step_index + 1 < args.steps:
        _wait_between_observations(args.interval_ms / 1000.0, monitor.cancel_event, window_guard)
  except ActionPlanCancelled:
    if not monitor.cancel_event.is_set():
      raise
    if args.mission:
      print("execution_stopped_reason=" + (monitor.reason or "user_stop"), flush=True)
      return 0
  finally:
    try:
      if executor is not None:
        executor.close()
        shutdown_events.extend(executor.drain())
    finally:
      try:
        if handle is not None:
          handle.close()
      finally:
        monitor.close()
        if hotkey:
          hotkey.close()

  payload = {
    "ok": True,
    "source": args.source,
    "executor": args.executor,
    "model": handle.name,
    "target_size": [args.width, args.height],
    "region_bbox": _region_bbox_for_payload(args),
    "steps": step_payloads,
    "model_call_count": getattr(handle.model, "call_count", None),
    "last_history_shape": getattr(handle.model, "last_history_shape", None),
    "last_frame_indices": getattr(handle.model, "last_frame_indices", None),
    "last_pixel_values_shape": getattr(handle.model, "last_pixel_values_shape", None),
    "shutdown_events": shutdown_events,
    "cancelled": monitor.cancel_event.is_set(),
    "stop_reason": monitor.reason,
  }
  if args.json_output:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
  else:
    print("GUI agent live loop")
    if monitor.cancel_event.is_set():
      print(f"execution_stopped_reason={monitor.reason}")
    print(
      f"source={payload['source']} executor={payload['executor']} "
      f"model={payload['model']} target_size={tuple(payload['target_size'])}"
    )
    print(f"model_call_count={payload['model_call_count']}")
    for step in step_payloads:
      print(
        "step="
        f"{step['step_index']},frame_shape={tuple(step['frame_shape'])},"
        f"history_shape={tuple(step['history_clips_shape'])},"
        f"action_history={step['action_history_before']}->{step['action_history_after']},"
        f"events={step['events']}"
      )
    print("gui_agent_live=ok")
  return 0


def _execute_mission(args, handle, controller, executor, config, source, guard, monitor):
  from guipilot.mission.advisor import Advisor
  from guipilot.mission.runner import Mission
  from guipilot.executor.window_guard import WindowGuardWatchdog, WindowGuardViolation
  from guipilot.mission.timeline import PlanExpired

  started = time.perf_counter()
  output_lock = threading.Lock()

  def emit(kind, **fields):
    with output_lock:
      event = dict(event=kind, elapsed_ms=int(1000*(time.perf_counter()-started)), **fields)
      print("mission=" + json.dumps(event, ensure_ascii=True, separators=(",", ":")), flush=True)

  def capture(_index):
    guard.assert_safe()
    frame, _ = _capture_observation(source, now=time.monotonic)
    guard.assert_safe()
    return frame

  window = getattr(args, "mission_metadata", None)
  window_ms = window["sample_contract"]["prediction_window_ms"] if window else None
  advisor = Advisor(RescueSettings(args.rescue, args.rescue_model, args.rescue_budget))
  emit("ready", task=config.task_text, window_ms=window_ms, backend=handle.name, native=True, rescue=args.rescue)
  watchdog = None
  reason = "user_stop"
  try:
    if args.startup_delay_seconds:
      emit("focus", seconds=args.startup_delay_seconds)
      monitor.cancel_event.wait(args.startup_delay_seconds)
    if not monitor.cancel_event.is_set():
      guard.assert_safe()

      def violation():
        executor.release_all_best_effort()
        if not monitor.cancel_event.is_set():
          monitor.stop("focus_lost")

      watchdog = WindowGuardWatchdog(guard, on_violation=violation,
                                     external_cancel_event=monitor.cancel_event)
      watchdog.start()
    job = Mission(
      model=handle.model, executor=executor, controller=controller, config=config, capture=capture,
      emit=emit, cancel=monitor.cancel_event, window_ms=window_ms,
      advisor=advisor)
    reason = job.run(observations=args.steps, interval_ms=args.interval_ms)
  except ActionPlanCancelled:
    if not monitor.cancel_event.is_set():
      raise
  except PlanExpired:
    monitor.stop("plan_expired")
  except WindowGuardViolation:
    if not monitor.cancel_event.is_set():
      monitor.stop("focus_lost")
  finally:
    if watchdog:
      watchdog.close()
    executor.release_all_best_effort()
    if executor.keys_down or executor.mouse_buttons_down:
      raise RuntimeError("有按键未能确认释放，请手动检查键盘和鼠标")
  emit("end", reason=monitor.reason or reason, rescues=advisor.used)
  return 0


class RuntimeStopMonitor:
  """Request-local cooperative stop/deadline; never manipulates other processes."""

  def __init__(self, path: Path | None, generation: str, seconds: float):
    self.path, self.generation, self.seconds = path, generation, float(seconds)
    self.cancel_event = threading.Event()
    self._closed = threading.Event()
    self.reason = ""
    self._thread = None

  def start(self):
    self._thread = threading.Thread(target=self._run, name="guipilot-execution-stop", daemon=True)
    self._thread.start()

  def stop(self, reason):
    self.reason = reason
    self.cancel_event.set()
    self._closed.set()

  def _run(self):
    deadline = time.monotonic() + self.seconds
    while not self._closed.is_set():
      if time.monotonic() >= deadline:
        self.reason = "wall_time_limit"
        self.cancel_event.set()
        return
      if self.path is not None:
        try:
          command = json.loads(self.path.read_text(encoding="utf-8"))
          if command.get("command") == "stop" and command.get("generation") == self.generation:
            self.reason = "user_stop"
            self.cancel_event.set()
            return
        except (OSError, ValueError, AttributeError):
          pass  # Atomic publication may not have happened yet.
      self._closed.wait(0.05)

  def close(self):
    self._closed.set()
    if self._thread is not None:
      self._thread.join(timeout=1.0)


def _wait_between_observations(seconds, cancel_event, window_guard=None):
  deadline = time.monotonic() + seconds
  while not cancel_event.is_set():
    if window_guard is not None:
      window_guard.assert_safe()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
      return
    cancel_event.wait(min(remaining, 0.05))


def _capture_observation(source, *, now):
  """Capture one frame and anchor action timing at capture completion.

  Current recording defines an observation timestamp as the end of capture. Taking
  the clock sample afterwards prevents screenshot latency from being deducted
  from the model's first source-observation-to-action delay.
  """

  frame = source.frame()
  return frame, float(now())


def build_frame_source(args):
  return PillowScreenSource(region=_region_from_args(args), target_size=(args.width, args.height))


def _validate_args(args) -> None:
  if (args.model, args.source, args.executor) != ("gui-vla", "screen", "native"):
    raise ValueError("Native execution requires a trained GUI VLA model and real target-window frames")
  if args.steps <= 0:
    raise ValueError("steps must be positive")
  if not 1 <= args.action_steps <= 512:
    raise ValueError("action-steps must be in [1, 512]")
  if type(args.max_history_prefix_tokens) is not int or not 1 <= args.max_history_prefix_tokens <= 32768:
    raise ValueError("max-history-prefix-tokens must be in [1,32768]")
  if args.interval_ms < 0:
    raise ValueError("interval-ms cannot be negative")
  if args.width <= 0 or args.height <= 0 or args.width % 2 or args.height % 2:
    raise ValueError("width and height must be positive even integers")
  if args.checkpoint is not None:
    raise ValueError("--checkpoint is obsolete; pass the complete artifact directory via --model-path")
  if not str(args.task).strip():
    raise ValueError("task cannot be empty")
  if not str(args.system_prompt).strip():
    raise ValueError("system-prompt cannot be empty")
  if not isfinite(float(args.dpi_scale)) or args.dpi_scale <= 0:
    raise ValueError("dpi-scale must be positive")
  if args.max_intention_tokens < 0:
    raise ValueError("max-intention-tokens cannot be negative")
  if not 1 <= getattr(args, "max_native_new_tokens", 2048) <= 16384:
    raise ValueError("max-native-new-tokens must be in [1,16384]")
  if args.qwen_resident_chunk_layers <= 0:
    raise ValueError("qwen-resident-chunk-layers must be positive")
  SafetyLimits(max_mouse_delta=args.max_mouse_delta).validate()
  limit = MAX_SECONDS if args.mission else 1800
  if not isfinite(args.max_wall_seconds) or not 0 < args.max_wall_seconds <= limit:
    raise ValueError(f"max-wall-seconds must be in (0, {limit}]")
  if args.mission:
    if args.json_output or args.steps > MAX_OBSERVATIONS:
      raise ValueError("持续任务使用独立事件流，且不能超过观察次数限制")
    RescueSettings(args.rescue, args.rescue_model, args.rescue_budget).validate()
    if args.rescue != "off" and not os.environ.get("OPENAI_API_KEY", "").strip():
      raise ValueError("未配置 OPENAI_API_KEY；请配置环境变量或关闭救场")
  elif args.rescue != "off":
    raise ValueError("救场仅支持 --mission")
  if not isfinite(args.startup_delay_seconds) or not 0 <= args.startup_delay_seconds <= 30:
    raise ValueError("startup-delay-seconds must be in [0, 30]")
  if args.control_file is not None and not args.control_generation.strip():
    raise ValueError("control-generation is required with control-file")
  region_values = [args.left, args.top, args.capture_width, args.capture_height]
  if any(value is not None for value in region_values) and any(value is None for value in region_values):
    raise ValueError("left, top, capture-width, and capture-height must be provided together")
  if args.capture_width is not None and (args.capture_width <= 0 or args.capture_height <= 0):
    raise ValueError("capture-width and capture-height must be positive")
  if args.left is None:
    raise ValueError("native execution requires an explicit capture region viewport")
  if args.target_hwnd is None or args.target_hwnd <= 0:
    raise ValueError("native execution requires --target-hwnd")
  if not args.allow_real_input or args.real_input_arming_phrase != REAL_INPUT_ARMING_PHRASE:
    raise RuntimeError("Native execution requires explicit real-input arming before model loading")
  args.mission_metadata = execution_window_metadata(
    args.model_path, mission=args.mission, intention_mode=args.intention_mode)


def _validate_runtime_dimensions(args, handle: RuntimeModelHandle) -> None:
  if handle.expected_rgb_width is None or handle.expected_rgb_height is None:
    return
  if args.width != handle.expected_rgb_width or args.height != handle.expected_rgb_height:
    raise ValueError(
      f"{handle.name} expects RGB size {handle.expected_rgb_width}x{handle.expected_rgb_height}; "
      f"got {args.width}x{args.height}"
    )


def _region_from_args(args) -> ScreenCaptureRegion | None:
  if args.left is None:
    return None
  scale = args.dpi_scale if args.region_coordinates == "logical" else 1.0
  return ScreenCaptureRegion(
    int(round(args.left * scale)),
    int(round(args.top * scale)),
    int(round(args.capture_width * scale)),
    int(round(args.capture_height * scale)),
  )


def _region_bbox_for_payload(args) -> list[int] | None:
  region = _region_from_args(args)
  return list(region.bbox) if region is not None else None


def load_runtime_tokenizer(model_name: str, model_path: Path, *, token_schema: GuiTokenSchema):
  if model_name != "gui-vla":
    raise ValueError("Live execution requires a GUI VLA tokenizer")
  from transformers import AutoTokenizer
  from guipilot.models.gui_tokens import extend_tokenizer_for_gui
  tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
  if load_runtime_action_representation(model_path) == GUI_TOKENS_V1:
    extend_tokenizer_for_gui(tokenizer, schema=token_schema)
  return tokenizer


def load_runtime_token_schema(model_path: Path) -> GuiTokenSchema:
  config_path = Path(model_path) / "config.json"
  manifest_path = Path(model_path) / "guipilot_production_manifest.json"
  if not config_path.exists():
    if manifest_path.exists():
      raise RuntimeError("Training artifact is missing config.json token schema metadata")
    return GuiTokenSchema()
  payload = json.loads(config_path.read_text(encoding="utf-8"))
  training_payload = payload.get("guipilot_training")
  if not training_payload:
    if manifest_path.exists():
      raise RuntimeError("Training artifact is missing guipilot_training token schema metadata")
    return GuiTokenSchema()
  representation = saved_action_representation(training_payload)
  if representation == NATIVE_TEXT_V1:
    # Native decoding uses the built-in Qwen message/vision boundaries.
    # The training-only GUI action schema is not a runtime dependency.
    return GuiTokenSchema()
  if not isinstance(training_payload.get("token_schema"), dict):
    raise ValueError("guipilot_training.token_schema must be an object")
  schema = GuiTokenSchema.from_dict(training_payload["token_schema"])
  # Parser/decoder token ranges are canonical today; reject a future remap instead of silently decoding wrong IDs.
  canonical = GuiTokenSchema()
  if schema != canonical or schema.base_token_id != GUI_BASE_TOKEN_ID:
    raise RuntimeError("This runtime decoder does not support the artifact GUI token remap")
  return schema


def load_runtime_action_representation(model_path: Path) -> str:
  config_path = Path(model_path) / "config.json"
  if not config_path.is_file():
    return GUI_TOKENS_V1
  payload = json.loads(config_path.read_text(encoding="utf-8"))
  training = payload.get("guipilot_training")
  return saved_action_representation(training) if training else NATIVE_TEXT_V1


if __name__ == "__main__":
  raise SystemExit(main())
