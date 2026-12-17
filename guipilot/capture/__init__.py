# capture 包对外导出屏幕捕获、输入采样、图像预处理和录制 session 接口。
from importlib import import_module

from guipilot.capture.input_state import (
  GuiInputSnapshot,
  WindowsRawInputStatePoller,
)
from guipilot.capture.continuous import (
  CapturedFrameLease,
  ContinuousCaptureConfig,
  ContinuousCaptureBufferError,
  ContinuousFrameSampler,
  ContinuousFrameTimeline,
  EventFrameSelection,
)
from guipilot.capture.screen import (
  PillowScreenSource,
  ScreenCaptureRegion,
  SyntheticRgbScreenSource,
  configure_windows_dpi_awareness,
)
from guipilot.capture.session_lock import (
  RecordingDirectoryLockedError,
  read_recording_lock_payload,
  recording_output_lock,
)
from guipilot.capture.session_recording import (
  DEFAULT_COORDINATE_REFERENCE_HEIGHT,
  DEFAULT_COORDINATE_REFERENCE_WIDTH,
  DEFAULT_EVENTS_NAME,
  PENDING_STEP_EDITS_RECOVERY_NAME,
  RECORDING_CAPTURE_MODE_CONTINUOUS_FRAMES,
  RECORDING_CURSOR_COORDINATE,
  RECORDING_SESSION_SCHEMA,
  RecordingSessionWriter,
  RecordingInputEvent,
  RecordingStepCommitError,
  RecordingStep,
  RecordingTimelineSummary,
  default_recording_keymap,
  input_state_from_snapshot,
  iter_recording_steps,
  iter_recording_input_events,
  load_recording_session,
  next_session_metadata_updated_at,
  normalize_assistant_intent,
  normalize_input_observation,
  normalize_recording_input_state,
  normalize_wheel_delta,
  validate_recording_step_payload,
  validate_session_payload,
)

# 图像预处理模块会加载 PyTorch；纯录制/标注客户端不应为未使用的模型张量功能承担启动成本。
_LAZY_PREPROCESS_EXPORTS = frozenset(
  {
    "QWEN_NATIVE_IMAGE_TOKEN_ID",
    "QwenNativeImageFeatures",
    "qwen_smart_resize",
    "rgb_frame_to_qwen_native_image_features",
    "rgb_frames_to_yuv420_history_clips",
    "rgb_pair_to_yuv420_12ch",
    "rgb_to_yuv420_6ch",
  }
)


def __getattr__(name: str):
  # 首次访问预处理导出时才加载 torch，并把结果缓存到模块 globals 供后续 O(1) 读取。
  if name in _LAZY_PREPROCESS_EXPORTS:
    preprocess = import_module("guipilot.capture.preprocess")
    value = getattr(preprocess, name)
    globals()[name] = value
    return value

  # 与普通模块缺失属性保持相同错误语义。
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
  # 交互式检查和 IDE 补全仍能看到尚未实际导入的公开预处理符号。
  return sorted(set(globals()) | _LAZY_PREPROCESS_EXPORTS)

__all__ = [
  "DEFAULT_COORDINATE_REFERENCE_HEIGHT",
  "DEFAULT_COORDINATE_REFERENCE_WIDTH",
  "DEFAULT_EVENTS_NAME",
  "CapturedFrameLease",
  "ContinuousCaptureConfig",
  "ContinuousCaptureBufferError",
  "ContinuousFrameSampler",
  "ContinuousFrameTimeline",
  "EventFrameSelection",
  "PENDING_STEP_EDITS_RECOVERY_NAME",
  "GuiInputSnapshot",
  "PillowScreenSource",
  "QWEN_NATIVE_IMAGE_TOKEN_ID",
  "QwenNativeImageFeatures",
  "RECORDING_CAPTURE_MODE_CONTINUOUS_FRAMES",
  "RECORDING_CURSOR_COORDINATE",
  "RECORDING_SESSION_SCHEMA",
  "RecordingDirectoryLockedError",
  "RecordingSessionWriter",
  "RecordingInputEvent",
  "RecordingStepCommitError",
  "RecordingStep",
  "RecordingTimelineSummary",
  "default_recording_keymap",
  "input_state_from_snapshot",
  "iter_recording_steps",
  "iter_recording_input_events",
  "load_recording_session",
  "next_session_metadata_updated_at",
  "normalize_assistant_intent",
  "normalize_input_observation",
  "normalize_recording_input_state",
  "normalize_wheel_delta",
  "read_recording_lock_payload",
  "recording_output_lock",
  "validate_recording_step_payload",
  "validate_session_payload",
  "qwen_smart_resize",
  "rgb_frame_to_qwen_native_image_features",
  "rgb_frames_to_yuv420_history_clips",
  "rgb_pair_to_yuv420_12ch",
  "rgb_to_yuv420_6ch",
  "ScreenCaptureRegion",
  "SyntheticRgbScreenSource",
  "WindowsRawInputStatePoller",
  "configure_windows_dpi_awareness",
]
