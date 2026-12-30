from __future__ import annotations

import logging
import math
import struct
import hashlib
import json
import threading
import weakref
from collections import Counter, OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import lru_cache
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from bisect import bisect_left

import numpy as np
import torch

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

from guipilot.capture import (
    iter_recording_input_events,
    iter_recording_steps,
    load_recording_session,
)
from guipilot.capture.preprocess import history_rgb, qwen_smart_resize, rgb_to_yuv420_6ch
from guipilot.capture.session_recording import validate_task_coverage
from guipilot.data.recording_segments import is_terminal, recording_spans
from guipilot.recording_segments import action_stop_exclusive_us
from guipilot.data.recording_session import (
    input_event_sequence_action_token_ids,
    input_state_target_action_token_ids,
    quantized_action_dt_ms,
    recording_input_event_timestamp_us,
    recording_observation_timestamp_us,
    recording_observation_available_timestamp_us,
)
from guipilot.data.text_pair import (
    GuiTextPairBatch,
    IGNORE_INDEX,
    build_continuous_prefix_replay_batch,
)
from guipilot.data.intent_memory import IntentMemory, IntentRequest, SUMMARY_LIMIT, memory_ids, summary_reservation
from guipilot.inference import conversation as shared_conversation
from guipilot.models.gui_tokens import (
    GuiTokenSchema,
    GUI_ACTION_STEP_BEGIN,
    GUI_FRAME_MEMORY_PAD_ID,
    QWEN_NATIVE_IMAGE_TOKEN_ID,
    QWEN_IM_END_TOKEN_ID,
    QWEN_IM_START_TOKEN_ID,
    SEQUENCE_MARKER_NAMES,
    ABS_X_START, ABS_X_END, ABS_Y_START, ABS_Y_END,
)
from guipilot.sample_contract import current_sample_contract
from guipilot.window_policy import LOOKBACK_SEED, validate_prediction_window
from guipilot.task_hierarchy import session_task_roles
from guipilot.subtask_text import THINK_OPEN_ID, subtask_prefix, visible_intent
from guipilot.model_training_mode import ACTION_ONLY, JOINT, history_images_enabled, normalize_training_mode
from guipilot.action_protocol import (ActionProtocol,build_action_protocol,
    has_full_mouse_coordinate_protocol,validate_action_protocol_for_schema,validate_coordinate_system_prompt_budget)
from guipilot.training.token_loss_policy import LOSS_WEIGHTINGS, TokenLossPolicy,loss_mask_policy_for_scope
from guipilot.supervision_scope import (MOUSE_COORDINATES_ONLY,resolve_supervision_scope,train_start_tokens_for_scope)
from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1, normalize_action_representation
from guipilot.native_gui_codec import encode_assistant_target, NATIVE_HISTORY_ANCHOR_ID

# 会话训练告警复用统一训练 logger，确保 CLI 中文格式和级别过滤同时生效。
LOG = logging.getLogger("guipilot.training")


def _turn_contract(mode, window_ms):
    if window_ms is None:
        return current_sample_contract(mode)
    return current_sample_contract(mode, window_ms)


def _action_protocol_payload(value: ActionProtocol | Mapping[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    return (value if isinstance(value, ActionProtocol) else ActionProtocol.from_dict(value)).to_dict()

# 只在训练前缀溢出、重新选取当前子任务时使用，不是逐样本的滑动上限。
TRAINING_SUBTASK_RETAIN_TOKENS = 6_400
TRAINING_SUBTASK_OLDER_FRAMES = 3_600
# 仅旧版历史截断按比例保留。
DEFAULT_HISTORY_CONTEXT_RATIO = 0.30

HISTORY_PREFIX_BUDGET = "history_prefix"
LEGACY_TOTAL_CONTEXT_BUDGET = "total_context"
CONTEXT_BUDGET_KINDS = (HISTORY_PREFIX_BUDGET, LEGACY_TOTAL_CONTEXT_BUDGET)

# 每个 tokenizer 最多缓存 4096 段短文本，避免长时间 GUI 进程因不断出现的新意图文本无限增长。
_TOKENIZER_ENCODE_CACHE_MAX_ENTRIES = 4096

# key 使用 tokenizer 对象 id，但 value 同时保存弱引用；id 被复用时不会误用旧 tokenizer 的编码结果。
_TOKENIZER_ENCODE_CACHES: dict[
    int,
    tuple[weakref.ReferenceType[object], OrderedDict[tuple[str, str], tuple[int, ...]]],
] = {}

# GUI 录制和训练预览可能并发构造样本，缓存读写需要串行保护。
_TOKENIZER_ENCODE_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class SessionBoundary:
    # session_index 是多个 session 拼接后的序号。
    session_index: int
    # session_dir 是当前 session 的磁盘目录。
    session_dir: Path
    # session_id 来自 session.json，用于 GUI 和日志显示。
    session_id: str
    # start_ms 是该 session 在拼接后长序列中的起始时间。
    start_ms: int
    # end_ms 是该 session 在拼接后长序列中的结束时间。
    end_ms: int
    # step_count 是原始 steps.jsonl 中的帧/step 数。
    step_count: int
    # transition_count 是可训练 transition 数，通常为 step_count - 1。
    transition_count: int
    omitted_event_count: int = 0


@dataclass(frozen=True, slots=True)
class TrainingMode:
    # mode 当前只允许 include/exclude，决定目标 token 是否参与 loss。
    mode: str
    # source 标记该模式来自 frame override、segment 还是默认规则。
    source: str
    # reason 保存人工标注的训练有效性原因。
    reason: str = ""
    # notes 保存人工标注补充说明，不参与训练逻辑。
    notes: str = ""

    @property
    def loss_enabled(self) -> bool:
        # exclude 只屏蔽 loss，样本仍会进入历史上下文。
        return self.mode != "exclude"


@dataclass(frozen=True, slots=True)
class SessionTrainingTurn:
    # sequence_index 是所有 session 拼接后的 transition 序号。
    sequence_index: int
    # session_index 标记 turn 来自第几个 session。
    session_index: int
    # session_dir 指向该 turn 的原始录制目录。
    session_dir: Path
    # session_id 是可读 session 标识。
    session_id: str
    # system_prompt 是来源会话唯一的系统级模型定位，续录覆盖后会统一作用于全部 Step。
    system_prompt: str
    # source_step 是当前状态所在 step。
    source_step: int
    # target_step identifies the real completed-result observation, not an invented future frame.
    target_step: int | None
    # timestamp_ms 是 source_step 在原 session 内的时间戳。
    timestamp_ms: int
    # sequence_position_ms 是多 session 拼接后的全局时间位置。
    sequence_position_ms: int
    # dt_ms is the raw decision action/hold duration, excluding pre-event image age.
    dt_ms: int
    # task_text 是当前 user task 文本，来自 task_segments。
    task_text: str
    # 可含手写推导。没有标注或显式留空都直接学习动作，不写占位标签。
    assistant_intent_text: str | None
    # current_input_state 是 source_step 的完整键鼠状态，历史 turn 聚合时作为累计 transition 起点。
    current_input_state: Mapping[str, Any]
    # target_input_state 是 target_step 的完整键鼠状态，历史 turn 聚合时提供最终状态和当前区间滚轮量。
    target_input_state: Mapping[str, Any]
    # 轨迹统一使用截图内的绝对位置。
    action_space: str
    # action_token_ids 是由输入状态差分生成的 GUI action token 序列。
    action_token_ids: tuple[int, ...]
    # training_mode 决定当前 turn 的 target 是否参与 loss。
    training_mode: TrainingMode
    # current_frame_path 是当前 Qwen native 高保真帧路径。
    current_frame_path: str
    # previous_frame_path is legacy provenance, not an encoder input.
    previous_frame_path: str
    # current_image_token_count 是当前帧在 Qwen 原生视觉块中占用的 image_pad 数。
    current_image_token_count: int
    # supervision_keyframe 标记该 turn 是否是 keyframe 策略下的监督边界。
    supervision_keyframe: bool = True
    # supervision_reason 记录 keyframe 触发原因，例如 key_press/key_release。
    supervision_reason: str = "decision_span"

    # Events are recorded independently from visual observations.
    raw_input_event_count: int = 0
    raw_input_event_types: tuple[str, ...] = ()
    explicit_no_input: bool = False
    dt_quantization_errors_ms: tuple[int, ...] = ()
    post_event_observation_delay_ms: int | None = 0
    recording_capture_policy: str = ""
    result_frame_path: str | None = None
    source_observation_us: int = 0
    result_observation_us: int | None = None
    decision_start_us: int = 0
    decision_end_us: int = 0
    source_event_gap_us: int = 0
    raw_input_event_indices: tuple[int, ...] = ()
    annotation_step: int | None = None
    task_id: str = ""
    recording_segment_index: int = 0
    prediction_window_ms: int | None = None
    window_id: str = ""
    assistant_prefix_ids: tuple[int, ...] = ()
    executed_history_ids: tuple[int, ...] = ()
    window_coordinate_positions: tuple[int, ...] = ()
    window_chain: int = 0
    archived_at_stop: bool = False
    linked_history_index: int | None = None
    # Physical recorder segment, distinct from the user-facing parent task.
    subtask_id: str | None = None
    supervise_think_open: bool = True
    # 仅推导段是动作示范，不是聊天中的新目标。压缩时沿用前一公开子目标。
    history_subtask_id: str | None = None

    @property
    def memory_subtask(self) -> str | None:
        return self.history_subtask_id or self.subtask_id

    @property
    def history_key(self) -> tuple[int, int]:
        if self.prediction_window_ms:
            return self.session_index, self.window_chain
        return self.session_index, (self.recording_segment_index if self.linked_history_index is None
                                    else self.linked_history_index)

    @property
    def loss_enabled(self) -> bool:
        # loss_enabled 直接透传训练有效性标注结果。
        return self.training_mode.loss_enabled


@dataclass(frozen=True, slots=True)
class SessionTrainingSample:
    # turn 保存该样本对应的原始 transition 元数据。
    turn: SessionTrainingTurn

    # Original system message; a compacted segment also includes its user task and memory here.
    base_context_ids: tuple[int, ...]

    # history_state 是不可变历史链尾节点；相邻样本共享旧节点，只为新增历史分配一个节点。
    history_state: "HistoryContextState | None"

    # current_suffix_ids 是当前 tool observation 和 assistant role start。
    current_suffix_ids: tuple[int, ...]

    # target_ids 是当前 assistant 监督输出：可选推导、意图正文、动作和 im_end。
    target_ids: tuple[int, ...]

    # This sample's entire reusable logical history, including system/tasks.
    # A batch shares only its FIRST sample's prefix; later rows can be longer.
    continuous_prefix_token_count: int

    # current_context_suffix_token_count 是当前 observation + assistant start 的 token 长度。
    current_context_suffix_token_count: int

    # continuous_suffix_token_count 是当前样本私有 suffix 长度，即 current suffix + target。
    continuous_suffix_token_count: int

    # current_image_path 是当前 Qwen native 图像帧路径。
    current_image_path: str

    # continuous_segment_id 标记稳定前缀段；新 session 或 context compact 会开启新段，batch 不能跨段。
    continuous_segment_id: int = 0

    # history_frame_height 是历史帧 resize 后输入 openpilot_like 的高度。
    history_frame_height: int = 768

    # history_frame_width 是历史帧 resize 后输入 openpilot_like 的宽度。
    history_frame_width: int = 1344

    # current_image_token_id 是 Qwen native 图像占位 token id。
    current_image_token_id: int = QWEN_NATIVE_IMAGE_TOKEN_ID

    # Shared immutable provenance from the complete raw turn stream, before
    # compact/budget planning. It deliberately does not enter the legacy hashes.
    ordered_data_fingerprint: str | None = field(default=None, repr=False, compare=False)
    # Exact tokenizer-produced separator fragment; loss-only metadata, not input identity.
    program_separator_token_ids: tuple[int, ...] = field(default=(), repr=False, compare=False)
    # Hand-built legacy samples used joint history. Production always passes its explicit mode.
    training_mode: str = JOINT
    # Immutable full metadata, before any stage-specific visual selection or Compact.
    uncropped_history_state: HistoryContextState | None = field(default=None, repr=False, compare=False)
    has_uncropped_history_metadata: bool = field(default=False, repr=False, compare=False)
    action_representation: str = GUI_TOKENS_V1
    # Constructed spans, never a global mask over native subword IDs. An intent
    # may mention the same coordinate tag without supervising that prose.
    coordinate_target_positions: tuple[int, ...] = field(default=(), repr=False, compare=False)
    intent_request: IntentRequest | None = field(default=None, repr=False, compare=False)
    summary_reserve: int = 0
    current_intent_ids: tuple[int, ...] = ()
    partial_subtask: bool = False

    @property
    def context_ids(self) -> tuple[int, ...]:
        # context_ids 只在调试/检查时临时展开；生产 batch 使用 offset helper，不构造完整前缀。
        return (
                tuple(self.base_context_ids)
                + history_context_token_ids(self.history_state)
                + tuple(self.current_suffix_ids)
        )

    @property
    def history_token_count(self) -> int:
        # 历史 token 数已累计在链尾节点，读取是 O(1)。
        return 0 if self.history_state is None else int(self.history_state.token_count)

    @property
    def history_frame_count(self) -> int:
        # 历史视觉槽位数已累计在链尾节点，读取不扫描历史条目。
        return 0 if self.history_state is None else int(self.history_state.visual_count)


def _ignored_start_token_positions(
        target_ids: Sequence[int], *, separator_token_ids: tuple[int, ...] = (),
) -> tuple[int, ...]:
    """Mask the legacy GUI step entry and exact program separators, not plain text."""
    ignored: list[int] = []
    for index in range(len(target_ids)):
        if int(target_ids[index]) == GUI_ACTION_STEP_BEGIN:
            # Later step starts decide whether a trajectory continues. They
            # remain supervised along with EOS; only the response start is fixed.
            ignored.append(index)
            start = index - len(separator_token_ids)
            if separator_token_ids and start >= 0 and tuple(target_ids[start:index]) == separator_token_ids:
                ignored.extend(range(start, index))
            break
    if separator_token_ids:
        last_eos = next((i for i in range(len(target_ids)-1, -1, -1)
                         if int(target_ids[i]) == QWEN_IM_END_TOKEN_ID), None)
        if last_eos is not None and tuple(target_ids[last_eos+1:]) == separator_token_ids:
            ignored.extend(range(last_eos+1, len(target_ids)))
    return tuple(sorted(ignored))


def _ignore_think_open(sample: SessionTrainingSample) -> bool:
    # 仅屏蔽目标的第一个标签；不碰输入、推导正文、闭标签或随后动作。
    if sample.turn.supervise_think_open:
        return False
    if not sample.target_ids or sample.target_ids[0] != THINK_OPEN_ID:
        raise ValueError("抑制思考的示范必须以原生 <think> 词元开头")
    return True


def _think_policy(sample, scope):
    """+1: encourage, -1: teacher + action-only, 0: normal action CE."""
    if (scope == MOUSE_COORDINATES_ONLY or not sample.turn.loss_enabled
            or not sample.turn.prediction_window_ms or sample.action_representation != NATIVE_TEXT_V1):
        return 0
    if _ignore_think_open(sample):
        return -1
    return int(bool(sample.target_ids and sample.target_ids[0] == THINK_OPEN_ID))


def _training_branches(samples, scope):
    """Expand only after deciding the logical batch and its reusable KV root.

    The second row never becomes a new observation, user turn or history item.
    Even a public intent in the example is absent from the direct action row.
    """
    for source, sample in enumerate(samples):
        policy = _think_policy(sample, scope)
        yield sample, source, max(0, policy)
        if policy < 0:
            target = sample.turn.action_token_ids + (QWEN_IM_END_TOKEN_ID,)
            if len(target) <= 1 or sample.target_ids[-len(target):] != target:
                raise ValueError("抑制思考的示范缺少对应的实录动作")
            yield replace(sample, target_ids=target,
                          turn=replace(sample.turn, supervise_think_open=True, assistant_intent_text=None),
                          coordinate_target_positions=sample.turn.window_coordinate_positions,
                          continuous_suffix_token_count=len(sample.current_suffix_ids)+len(target)), source, -1


def session_training_supervised_target_count(
        sample: SessionTrainingSample, *, train_start_tokens: bool = True, supervision_scope: str | None = None,
) -> int:
    """Exact loss-token count for a target, independent of its input/history IDs."""
    scope=resolve_supervision_scope(supervision_scope,train_start_tokens=train_start_tokens)
    if not sample.turn.loss_enabled:
        return 0
    if sample.action_representation == NATIVE_TEXT_V1:
        if scope == MOUSE_COORDINATES_ONLY:
            return sum(token != IGNORE_INDEX for token in session_training_target_labels(
                sample, supervision_scope=scope))
        if _think_policy(sample, scope) < 0:
            # Teacher minus first label, plus a second action stream with EOS.
            return len(sample.target_ids) - 1 + len(sample.turn.action_token_ids) + 1
        return len(sample.target_ids) - int(_ignore_think_open(sample))
    if scope==MOUSE_COORDINATES_ONLY:
        return sum(token!=IGNORE_INDEX for token in session_training_target_labels(
            sample,train_start_tokens=False,supervision_scope=scope))
    train_start_tokens=train_start_tokens_for_scope(scope)
    count = len(sample.target_ids)
    return count if train_start_tokens else count - len(_ignored_start_token_positions(
        sample.target_ids, separator_token_ids=sample.program_separator_token_ids))


def session_training_target_labels(
        sample: SessionTrainingSample, *, train_start_tokens: bool = True, ignore_index: int = IGNORE_INDEX,
        supervision_scope: str | None = None,
) -> tuple[int, ...]:
    """Mask only prediction labels; callers must retain every target input ID."""
    scope=resolve_supervision_scope(supervision_scope,train_start_tokens=train_start_tokens)
    if not sample.turn.loss_enabled:
        return (ignore_index,) * len(sample.target_ids)
    if sample.action_representation == NATIVE_TEXT_V1:
        if scope != MOUSE_COORDINATES_ONLY:
            if _ignore_think_open(sample):
                return (ignore_index, *sample.target_ids[1:])
            return tuple(sample.target_ids)
        positions = set(sample.coordinate_target_positions)
        if (len(positions)!=len(sample.coordinate_target_positions)
                or any(type(index) is not int or not 0<=index<len(sample.target_ids) for index in positions)):
            raise ValueError("native coordinate target span is outside its target")
        return tuple(int(token) if index in positions else ignore_index
                     for index,token in enumerate(sample.target_ids))
    if scope==MOUSE_COORDINATES_ONLY:
        end=len(sample.target_ids)
        separator=sample.program_separator_token_ids
        if separator and tuple(sample.target_ids[end-len(separator):])==separator:
            end-=len(separator)
        if end and sample.target_ids[end-1]==QWEN_IM_END_TOKEN_ID:
            end-=1
        actions=tuple(sample.turn.action_token_ids)
        start=end-len(actions)
        if start<0 or tuple(sample.target_ids[start:end])!=actions:
            raise ValueError("coordinate supervision requires exact target/action-fragment alignment")
        ranges = ((ABS_X_START, ABS_X_END), (ABS_Y_START, ABS_Y_END))
        return tuple(int(token) if start<=index<end and any(low<=int(token)<=high for low,high in ranges)
                     else ignore_index for index,token in enumerate(sample.target_ids))
    train_start_tokens=train_start_tokens_for_scope(scope)
    if train_start_tokens:
        return tuple(sample.target_ids)
    ignored = set(_ignored_start_token_positions(
        sample.target_ids, separator_token_ids=sample.program_separator_token_ids))
    return tuple(ignore_index if index in ignored else int(token)
                 for index, token in enumerate(sample.target_ids))


@dataclass(frozen=True, slots=True)
class SessionTrainingTokenMarker:
    # position 是 marker 在 context+target 拼接序列中的绝对位置。
    position: int
    # section 标记该 marker 属于 context 还是 target。
    section: str
    # token_id 是匹配到的特殊 token id。
    token_id: int
    # name 是该特殊 token 的可读名称。
    name: str


@dataclass(frozen=True, slots=True)
class SessionStreamingBatchMetadata:
    """A cursor-bound batch preview with no image reads or tensor allocation."""
    raw_cursor: int
    indices: tuple[int, ...]
    segment_id: int
    shared_prefix_token_count: int
    shared_prefix_history_count: int
    selected_safe_total_tokens: int
    selected_safe_history_count: int
    selected_safe_sample_index: int
    logical_lengths: tuple[int, ...]
    prefix_lengths: tuple[int, ...]
    history_lengths: tuple[int, ...]
    current_context_suffix_lengths: tuple[int, ...]
    target_lengths: tuple[int, ...]
    supervised_counts: tuple[int, ...]
    supervised_count: int
    supervised_weight_mass: float
    input_plan_fingerprint: str

    @property
    def metrics(self) -> dict[str, Any]:
        return dict(batch_size=len(self.indices),full_batch_seq_len=max(self.logical_lengths),
            full_batch_nonpad_tokens=sum(self.logical_lengths),logical_input_tokens_values=self.logical_lengths,
            logical_input_tokens_max=max(self.logical_lengths),history_prefix_tokens_values=self.prefix_lengths,
            history_prefix_tokens_max=max(self.prefix_lengths),supervised_token_count=self.supervised_count,
            supervised_weight_mass=self.supervised_weight_mass)


@dataclass(frozen=True, slots=True)
class SessionTrainingSummary:
    # session_dirs 是本次训练选择的 session 目录集合。
    session_dirs: tuple[Path, ...]
    # session_boundaries 描述多个 session 在拼接长序列中的边界。
    session_boundaries: tuple[SessionBoundary, ...]
    # turn_count 是所有 transition 数。
    turn_count: int
    # included_turn_count 是未被 exclude 的 transition 数。
    included_turn_count: int
    # excluded_turn_count 是被标注为 exclude 的 transition 数。
    excluded_turn_count: int
    # total_duration_ms 是拼接后序列总时长。
    total_duration_ms: int
    # keyframe_turn_count 是 keyframe 策略识别出的边界数量。
    keyframe_turn_count: int = 0
    # keyframe_included_turn_count 是 keyframe 中仍参与 loss 的数量。
    keyframe_included_turn_count: int = 0

    @property
    def decision_sample_count(self) -> int:
        return self.included_turn_count


@dataclass(frozen=True, slots=True, init=False)
class SessionTrainingBuildConfig:
    prediction_window_ms: int | None = None
    max_history_prefix_tokens: int = 32_768
    context_budget_kind: str = HISTORY_PREFIX_BUDGET

    # 仅非窗口和旧版兼容路径按固定比例截断；新版窗口不读取该比例。
    history_context_ratio: float = DEFAULT_HISTORY_CONTEXT_RATIO

    # include_history_visual_memory 控制历史 observation 是否带 openpilot_like 视觉 memory。
    include_history_visual_memory: bool = True

    # history_frame_height 是历史帧解码后 resize 高度。
    history_frame_height: int = 768

    # history_frame_width 是历史帧解码后 resize 宽度。
    history_frame_width: int = 1344

    # This changes loss positions only, never recorded targets or history tokens.
    train_start_tokens: bool = True
    loss_weighting: str = "uniform"
    action_protocol: dict[str, Any] | None = None
    training_mode: str = ACTION_ONLY
    supervision_scope: str | None = None
    action_representation: str = GUI_TOKENS_V1

    def __init__(self, max_context_tokens: int | None = None,
                 history_context_ratio: float = DEFAULT_HISTORY_CONTEXT_RATIO,
                 include_history_visual_memory: bool = True,
                 history_frame_height: int = 768, history_frame_width: int = 1344, *,
                 max_history_prefix_tokens: int | None = None, context_budget_kind: str | None = None,
                 train_start_tokens: bool = True, loss_weighting: str = "uniform",
                 action_protocol: ActionProtocol | Mapping[str, Any] | None = None,
                 training_mode: str = ACTION_ONLY, supervision_scope: str | None = None,
                 action_representation: str = GUI_TOKENS_V1, prediction_window_ms: int | None = None):
        # An explicit old keyword is a controlled legacy constructor, never a
        # silent reinterpretation of a source checkpoint's total-sequence N.
        if (max_context_tokens is not None and max_history_prefix_tokens is not None
                and max_context_tokens != max_history_prefix_tokens):
            raise ValueError('conflicting history-prefix and legacy context budgets')
        budget = (max_history_prefix_tokens if max_history_prefix_tokens is not None else
                  max_context_tokens if max_context_tokens is not None else 32_768)
        kind = (context_budget_kind if context_budget_kind is not None else
                LEGACY_TOTAL_CONTEXT_BUDGET if max_context_tokens is not None and max_history_prefix_tokens is None
                else HISTORY_PREFIX_BUDGET)
        scope=resolve_supervision_scope(supervision_scope,train_start_tokens=train_start_tokens)
        representation=normalize_action_representation(action_representation)
        protocol=_action_protocol_payload(action_protocol)
        if prediction_window_ms is not None:
            validate_prediction_window(prediction_window_ms)
            if representation != NATIVE_TEXT_V1:
                raise ValueError("键鼠动作窗口只支持 Qwen 原生词表")
            from guipilot.action_protocol import build_window_action_protocol
            expected = build_window_action_protocol(prediction_window_ms).to_dict()
            if protocol is not None and protocol != expected:
                raise ValueError("保存的动作协议与预测窗口配置不一致")
            protocol = expected
        object.__setattr__(self, "prediction_window_ms", prediction_window_ms)
        if scope==MOUSE_COORDINATES_ONLY and representation==GUI_TOKENS_V1:
            if protocol is None:
                protocol=build_action_protocol(supervision_scope=scope).to_dict()
            if not has_full_mouse_coordinate_protocol(protocol):
                raise ValueError("coordinate supervision requires the complete frozen mouse-coordinate protocol")
        for name, value in dict(max_history_prefix_tokens=budget, context_budget_kind=kind,
                history_context_ratio=history_context_ratio,
                include_history_visual_memory=include_history_visual_memory,
                history_frame_height=history_frame_height, history_frame_width=history_frame_width,
                train_start_tokens=train_start_tokens_for_scope(scope), loss_weighting=loss_weighting,
                supervision_scope=scope,
                training_mode=normalize_training_mode(training_mode),
                action_protocol=protocol,action_representation=representation).items():
            object.__setattr__(self, name, value)

    @property
    def max_context_tokens(self) -> int:
        """Compatibility numeric alias; its meaning is always given by kind."""
        return self.max_history_prefix_tokens

    def validate(self) -> None:
        scope=resolve_supervision_scope(self.supervision_scope,train_start_tokens=self.train_start_tokens)
        if train_start_tokens_for_scope(scope)!=self.train_start_tokens:
            raise ValueError("supervision_scope disagrees with train_start_tokens")
        normalize_training_mode(self.training_mode)
        normalize_action_representation(self.action_representation)
        if self.action_representation==NATIVE_TEXT_V1 and self.loss_weighting!="uniform":
            raise ValueError("native_text_v1 uses equal-weight cross entropy, not a token-frequency table")
        if not isinstance(self.include_history_visual_memory, bool):
            raise ValueError("include_history_visual_memory must be a bool")
        if history_images_enabled(self.training_mode) and not self.include_history_visual_memory:
            raise ValueError("historical image modes require visual memory; select action_only for text-only history")
        _action_protocol_payload(self.action_protocol)
        if not isinstance(self.train_start_tokens, bool):
            raise ValueError("train_start_tokens must be a bool")
        if self.loss_weighting not in LOSS_WEIGHTINGS:
            raise ValueError(f"loss_weighting must be one of {LOSS_WEIGHTINGS}")
        # 上下文长度必须为正，才能容纳 system/user/current suffix。
        if (isinstance(self.max_context_tokens, bool) or not isinstance(self.max_context_tokens, Integral)
                or self.max_context_tokens <= 0):
            # 非正上下文会让截断和 batch padding 无法定义。
            raise ValueError("max_context_tokens must be positive")
        if self.context_budget_kind not in CONTEXT_BUDGET_KINDS:
            raise ValueError(f'unsupported context budget kind: {self.context_budget_kind}')
        # history_context_ratio 必须在 (0, 1]，表示历史最多占用的比例。
        if not (0.0 < self.history_context_ratio <= 1.0):
            # 0 会删除全部历史，>1 会超过总上下文预算。
            raise ValueError("history_context_ratio must be in (0, 1]")
        # 历史帧尺寸必须为正，后续 YUV420 转换还要求偶数裁剪。
        if self.history_frame_height <= 0 or self.history_frame_width <= 0:
            # 非正尺寸无法 resize 图像。
            raise ValueError("history frame size must be positive")


class LazySessionTrainingInputPlan(Sequence[SessionTrainingSample]):
    """Stable decisions plus disposable, stage-specific metadata-only inputs.

    No RGB tensors live here. Metadata budget scans may walk this sequence,
    but clear_cached_input_plan discards their cuts before real cursor use.
    A new mode/budget creates a new plan over the SAME decisions.
    """

    def __init__(self, decisions: Sequence[SessionTrainingSample], config: SessionTrainingBuildConfig,
                 *, tokenizer=None, epoch_source=None):
        config.validate()
        self.decisions = tuple(decisions)
        self.config = config
        # Only plans built from actual recordings can resample. Tuples and
        # caller-supplied fixtures deliberately keep their static decisions.
        self.epoch_source = epoch_source
        self.training_mode = config.training_mode
        self.memory = (IntentMemory(tokenizer) if tokenizer is not None and config.prediction_window_ms
                       and config.context_budget_kind == HISTORY_PREFIX_BUDGET else None)
        self.clear_cached_input_plan()

    def __len__(self) -> int:
        return len(self.decisions)

    def __eq__(self, other) -> bool:
        if not isinstance(other,Sequence):
            return NotImplemented
        return len(self)==len(other) and all(left==right for left,right in zip(self,other,strict=True))

    @property
    def cached_plan_count(self) -> int:
        return len(self._cache)

    def clear_cached_input_plan(self) -> None:
        self._cache: list[SessionTrainingSample] = []
        self._state = None
        self._raw_tail = None
        self._session = None
        self._segment = -1
        self._tasks: dict[str, HistoryContextEntry] = {}
        self._request = None
        self._base_task: HistoryContextEntry | None = None
        self._pinned_intent = None
        self._partial = False
        self._reserve = 0

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[item] for item in range(*index.indices(len(self))))
        if not isinstance(index, Integral):
            raise TypeError('sample index must be an integer')
        index = int(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        while len(self._cache) <= index:
            self._append_next()
        sample = self._cache[index]
        if sample.intent_request is not None:
            ids = self.memory.messages.get(sample.intent_request.key)
            if ids is not None:
                # Before generation the pinned intent is already real text,
                # not part of the empty summary reservation. Insert the
                # summary between the parent and that intent exactly once.
                split = len(sample.base_context_ids) - len(sample.current_intent_ids)
                return replace(sample, base_context_ids=sample.base_context_ids[:split]+ids+sample.current_intent_ids,
                               continuous_prefix_token_count=sample.continuous_prefix_token_count+len(ids),
                               summary_reserve=0, current_intent_ids=())
        return sample

    def _split_task_history(self, turn):
        # 上次压缩把一条 user 消息和可能被单独保留的意图移到了固定前缀。
        # 此后的 TASK 都是按时间追加的真实用户消息；即使文字相同也不能合并。
        task = self._base_task
        pinned = self._pinned_intent
        past_tasks = []
        turns = []
        for entry in history_context_entries(self._state):
            if entry.entry_kind == HistoryContextEntryKind.TURN:
                turns.append(entry)
                continue
            if task is not None:
                intents = tuple(e.intent for e in turns if e.intent)
                if pinned is not None:
                    intents = (pinned.intent,) + intents
                    pinned = None
                if task.task_text or intents:
                    past_tasks.append((task.task_text or "", intents))
            task, turns = entry, []
        if task is None or task.task_text != turn.task_text:
            raise ValueError("压缩历史缺少当前用户指令")

        # 只从已归档的操作取意图。当前监督目标尚未执行，不能提供给摘要模型。
        active = turn.memory_subtask
        current = [e for e in turns if e.subtask_id == active]
        old = tuple(e.intent for e in turns if e.subtask_id != active and e.intent)
        if pinned is not None and pinned.subtask_id != active:
            old = (pinned.intent,) + old
            pinned = None
        self._base_task, self._pinned_intent = task, pinned
        return tuple(past_tasks), old, current

    def _compact_subtasks(self, sample, budget):
        """Summarize prior instructions and intents; keep the active task verbatim."""
        tokenizer = self.memory.tokenizer
        turn = sample.turn
        past_tasks, old, current = self._split_task_history(turn)
        capacity = budget - len(sample.base_context_ids) - len(self._base_task.ids)
        if capacity < 0:
            raise RuntimeError("系统提示词与父任务超过历史前缀上限")
        overhead = len(memory_ids(tokenizer, ""))
        if past_tasks or old:
            # A small test or custom prefix must leave room for the active
            # subtask, too. Normal 32K runs reserve the full generation budget.
            limit = summary_reservation(capacity-overhead)
            if limit < 1:
                raise RuntimeError("历史预算不足以容纳当前指令和任务摘要")
            # Never read turn.assistant_intent_text here: at a segment's
            # first supervised observation it is the answer, not history.
            active_intent = next((e.intent for e in current if e.intent), None)
            if not active_intent and self._pinned_intent:
                active_intent = self._pinned_intent.intent
            self._request = IntentRequest.create(turn.task_id, turn.task_text, old, self._request,
                                                 (turn.history_key, turn.sequence_index), limit,
                                                 past_tasks=past_tasks, active_intent=active_intent or "")
        self._reserve = overhead+self._request.limit if self._request else 0
        available = capacity-self._reserve
        retain = min(available, TRAINING_SUBTASK_RETAIN_TOKENS)
        total = sum(len(e.ids) for e in current)
        self._partial = bool(self._pinned_intent) or total > retain or any(e.frame_only for e in current)
        if self._partial:
            # 首组完整保留时意图仍在截图之后。只有丢弃含意图的组时才单独保留。
            intent = next((e.intent for e in current if e.intent), None)
            if intent:
                self._pinned_intent = HistoryContextEntry(
                    ids=memory_ids(tokenizer, intent, current=True), subtask_id=turn.memory_subtask,
                    parent_id=turn.task_id, intent=intent)
            pinned_size = len(self._pinned_intent.ids) if self._pinned_intent else 0
            available -= pinned_size
            if available < 0:
                raise RuntimeError("历史预算不足以容纳父任务、摘要与当前子任务意图")
            remaining = min(retain, available)
            newest = []
            for entry in reversed(current):
                if entry.frame_only or entry.intent or len(entry.ids) > remaining:
                    break
                newest.append(entry)
                remaining -= len(entry.ids)
            older = []
            if history_images_enabled(self.training_mode):
                # No overlap: only frames preceding the intact suffix. An
                # earlier strip is rebuilt from metadata, not wrapped again.
                cut = len(current) - len(newest)
                free = available - sum(len(entry.ids) for entry in newest)
                older = _frame_only_strip(tokenizer, current[:cut], free)
            current = older + list(reversed(newest))
        return history_context_state_from_entries(current)

    def _entry_for_mode(self, entry: HistoryContextEntry) -> HistoryContextEntry:
        if entry.frame_pair is None or history_images_enabled(self.training_mode):
            return entry
        # No empty fake observation in action-only history. Remove exactly
        # the first observation MESSAGE, retaining the full assistant payload.
        start = next(index for index,token in enumerate(entry.ids) if index>0 and token==QWEN_IM_START_TOKEN_ID)
        ids = entry.ids[start:]
        return replace(entry, ids=ids, frame_pair=None, frame_index=None, visual_memory_positions=())

    def _compact(self, sample: SessionTrainingSample, budget: int,
                 private: tuple[int, ...]) -> HistoryContextState | None:
        current_task = self._tasks[sample.turn.task_text]
        retained = select_retained_history_entries(
            base_context_ids=sample.base_context_ids+current_task.ids,
            history_entries=history_context_entries(self._state), current_suffix_ids=private,
            max_context_tokens=budget, history_context_ratio=self.config.history_context_ratio)
        while True:
            restored = retained
            if retained and retained[0].entry_kind != HistoryContextEntryKind.TASK:
                first_task = retained[0].task_text
                restored = (self._tasks[sample.turn.task_text if first_task is None else first_task],)+retained
            last_task = next((entry for entry in reversed(restored)
                              if entry.entry_kind == HistoryContextEntryKind.TASK), None)
            if last_task is None or last_task.task_text != sample.turn.task_text:
                restored += (current_task,)
            if len(sample.base_context_ids)+len(private)+sum(len(entry.ids) for entry in restored) <= budget:
                return history_context_state_from_entries(restored)
            if not retained:
                raise RuntimeError('fixed system/current task exceed the history-prefix budget')
            retained = retained[1:]

    def _append_next(self) -> None:
        sample = self.decisions[len(self._cache)]
        if self._session != sample.turn.history_key:
            self._session = sample.turn.history_key
            self._state, self._raw_tail = None, None
            self._tasks = {}
            self._request, self._base_task, self._pinned_intent = None, None, None
            self._partial, self._reserve = False, 0
            self._segment += 1
        raw = sample.uncropped_history_state
        delta = []
        cursor = raw
        while cursor is not None and cursor is not self._raw_tail:
            delta.append(cursor.entry)
            cursor = cursor.previous
        if self._raw_tail is not None and cursor is None:
            raise ValueError('uncropped history is not a persistent append-only decision stream')
        for original in reversed(delta):
            entry = self._entry_for_mode(original)
            # 换父任务只追加 user 消息。上一个压缩前缀及其摘要保持不变，
            # 直到真正溢出或显式重置历史。旧版连续裁剪另需按文本查找指令。
            if self.memory is None and entry.entry_kind == HistoryContextEntryKind.TASK and entry.task_text is not None:
                self._tasks[entry.task_text] = entry
            self._state = append_history_context_state(self._state, entry)
        self._raw_tail = raw
        legacy = self.config.context_budget_kind == LEGACY_TOTAL_CONTEXT_BUDGET
        budget = max(1,self.config.max_context_tokens-len(sample.target_ids)) if legacy else self.config.max_history_prefix_tokens
        private = sample.current_suffix_ids if legacy else ()
        prefix = self._prefix_size(sample)
        if prefix+self._reserve+len(private) > budget:
            self._segment += 1
            if not legacy and self.memory is not None:
                self._state = self._compact_subtasks(sample, budget)
            else:
                self._state = self._compact(sample,budget,private)
            prefix = self._prefix_size(sample)
        if prefix+self._reserve+len(private) > budget:
            raise RuntimeError('fixed system/current task exceed the history-prefix budget')
        pinned = self._pinned_intent.ids if self._pinned_intent else ()
        base = sample.base_context_ids + (self._base_task.ids if self._base_task else ())
        self._cache.append(replace(sample,history_state=self._state,continuous_prefix_token_count=prefix,
            base_context_ids=base+pinned, intent_request=self._request,
            current_intent_ids=pinned if self._request else (), partial_subtask=self._partial,
            summary_reserve=self._reserve,
            continuous_segment_id=self._segment,training_mode=self.training_mode))

    def _prefix_size(self, sample):
        return (len(sample.base_context_ids) + (len(self._base_task.ids) if self._base_task else 0)
                + (len(self._pinned_intent.ids) if self._pinned_intent else 0)
                + (0 if self._state is None else self._state.token_count))


@dataclass(slots=True)
class SessionTrainingBatchCycler:
    # samples 是已经从 session 实时数据构造出的训练样本序列。
    samples: Sequence[SessionTrainingSample]

    # max_context_tokens 用于最终 batch 打包长度校验。
    max_context_tokens: int = 32_768

    # ignore_index 是 labels 中不参与 loss 的位置标记。
    ignore_index: int = IGNORE_INDEX

    # pad_token_id 是 input_ids 右侧 padding 使用的 token。
    pad_token_id: int = 248_044

    # micro_batch_size 是每次 batch_for_step 取出的样本数。
    micro_batch_size: int = 1

    # Direct old-style sample construction remains a compatibility API.
    # The production builder always propagates its explicit budget kind.
    context_budget_kind: str = LEGACY_TOTAL_CONTEXT_BUDGET

    # root 预留给 GUI/CLI 记录数据根目录，不参与当前 batch 逻辑。
    root: Path | None = None

    # _cursor 记录下一次读取的样本位置。
    _cursor: int = 0

    # _last_sample_indices 保存最近一次 batch 的样本下标，供 metrics 输出。
    _last_sample_indices: tuple[int, ...] = ()

    # _last_batch_segment_id 记录上一批所在稳定前缀段；段变化时不能复用旧 history 起点。
    _last_batch_segment_id: int | None = None

    # _epoch_batches 是按 compact/session 段预先切好的真实 epoch batch 计划；init=False 禁止调用方伪造派生状态。
    _epoch_batches: tuple[tuple[int, ...], ...] = field(init=False, repr=False)

    # Legacy canonical plan only; a resumed sample cursor need not be one of its starts.
    _epoch_batch_by_start: dict[int, tuple[int, ...]] = field(init=False, repr=False)

    # Every sample points to its real session/compact segment's exclusive end.
    _segment_end_by_sample: tuple[int, ...] = field(init=False, repr=False)

    _last_batch_start_sample_cursor: int | None = field(default=None, init=False, repr=False)

    # _max_continuous_suffix_tokens 在初始化时一次计算；该派生上界不接受构造参数，也不进入对象 repr。
    _max_continuous_suffix_tokens: int = field(init=False, repr=False)

    # _max_batch_size 是真实分段计划中的最大 batch 行数；KV working block 预留不能仅观察首批大小。
    _max_batch_size: int = field(init=False, repr=False)

    # _dataset_fingerprint 绑定样本内容、顺序、图像文件版本和 batch 约束；该摘要只允许初始化逻辑生成。
    _dataset_fingerprint: str = field(init=False, repr=False)

    # Existing context-plan hash excludes B/G but intentionally still binds N/compact.
    _sample_fingerprint: str = field(init=False, repr=False)
    _context_plan_fingerprint: str = field(init=False, repr=False)
    _ordered_data_fingerprint: str = field(init=False, repr=False)
    _has_ordered_data_provenance: bool = field(init=False, repr=False)
    _max_logical_input_tokens: int = field(init=False, repr=False)

    # _segment_stride 把 epoch generation 与 compact segment 合成不重复 cache ID；值来自当前样本段号上界。
    _segment_stride: int = field(init=False, repr=False)

    # A phase's loss policy is independent of raw data/input-plan fingerprints.
    train_start_tokens: bool = True
    loss_weighting: str = "uniform"
    token_loss_policy: TokenLossPolicy | None = None
    action_protocol: dict[str, Any] | None = None
    training_mode: str | None = None
    supervision_scope: str | None = None
    _training_mode_identity: str = field(init=False, repr=False)
    _sample_weight_masses: tuple[float, ...] = field(init=False, repr=False)
    _sample_supervised_counts: tuple[int, ...] = field(init=False, repr=False)
    _branch_counts: tuple[int, ...] = field(init=False, repr=False)
    has_think_objective: bool = field(init=False, default=False)
    _epoch_source: tuple | None = field(init=False, default=None, repr=False)
    _planned_epoch: int = field(init=False, default=0)
    stop_sample_cursor: int | None = field(init=False, default=None)
    _loss_policy_identity: tuple[str, bool, str | None, str] = field(init=False, repr=False)
    _action_protocol_identity: str | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.supervision_scope=resolve_supervision_scope(self.supervision_scope,train_start_tokens=self.train_start_tokens)
        self.train_start_tokens=train_start_tokens_for_scope(self.supervision_scope)
        if not self.samples:
            raise ValueError("samples cannot be empty")
        sample_modes = ({self.samples.training_mode} if isinstance(self.samples, LazySessionTrainingInputPlan)
                        else {normalize_training_mode(sample.training_mode) for sample in self.samples})
        if len(sample_modes) != 1:
            raise ValueError("samples must have exactly one model training_mode")
        inferred_mode = next(iter(sample_modes))
        self.training_mode = normalize_training_mode(inferred_mode if self.training_mode is None else self.training_mode)
        if self.training_mode != inferred_mode:
            raise ValueError("cycler training_mode disagrees with its samples")
        self._training_mode_identity = self.training_mode
        self._epoch_source = getattr(self.samples, "epoch_source", None)
        decisions=self.samples.decisions if isinstance(self.samples,LazySessionTrainingInputPlan) else self.samples
        policies = tuple(_think_policy(s, self.supervision_scope) for s in decisions)
        self._branch_counts = tuple(2 if mode < 0 else 1 for mode in policies)
        self.has_think_objective = any(policies)
        representations={normalize_action_representation(sample.action_representation) for sample in decisions}
        if len(representations)!=1:
            raise ValueError("one cycler cannot mix native-text and added-token action representations")
        if next(iter(representations))==NATIVE_TEXT_V1 and self.loss_weighting!="uniform":
            raise ValueError("native_text_v1 requires equal-weight cross entropy")
        self.action_protocol = _action_protocol_payload(self.action_protocol)
        if (self.supervision_scope==MOUSE_COORDINATES_ONLY and self.action_representation==GUI_TOKENS_V1
                and any(sample.has_uncropped_history_metadata for sample in self.samples)
                and not has_full_mouse_coordinate_protocol(self.action_protocol)):
            raise ValueError("coordinate supervision must rebuild its inputs with the complete coordinate protocol")
        self._action_protocol_identity = None if self.action_protocol is None else self.action_protocol["checksum"]
        # The descriptor describes the action codec, not additional prompt text.
        # Recording content participates in the input fingerprint independently.
        if not isinstance(self.train_start_tokens, bool):
            raise ValueError("train_start_tokens must be a bool")
        if self.loss_weighting not in LOSS_WEIGHTINGS:
            raise ValueError(f"loss_weighting must be one of {LOSS_WEIGHTINGS}")
        # 直接构造与 from_samples 使用同一套生产约束。
        if not self.samples:
            # 空 cycler 无法生成 epoch batch，也无法计算最大 suffix 等派生属性。
            raise ValueError("samples cannot be empty")

        if (isinstance(self.max_context_tokens, bool) or not isinstance(self.max_context_tokens, Integral)
                or self.max_context_tokens <= 0):
            # 非正上下文长度无法约束 input_ids、prefix 和 suffix 的总 token 数。
            raise ValueError("max_context_tokens must be positive")

        if self.micro_batch_size <= 0:
            # 非正 batch size 会使 range 步长和 epoch step 计划失效。
            raise ValueError("micro_batch_size must be positive")
        if self.context_budget_kind not in CONTEXT_BUDGET_KINDS:
            raise ValueError(f'unsupported context budget kind: {self.context_budget_kind}')

        self._plan_segments()
        self._init_identity_and_loss(policies)

    def _plan_segments(self):
        # 每个连续 segment 单独按 micro_batch_size 分批，禁止 compact/session 边界落入同一 batch。
        # batches 中每个 tuple 保存一批连续样本在 self.samples 中的下标。
        batches: list[tuple[int, ...]] = []
        segment_ends = [0] * len(self.samples)
        maximum_suffix = 0
        maximum_logical = 0

        # segment_start 指向当前尚未分批的稳定前缀段首样本。
        segment_start = 0

        # 逐段扫描全部样本，直到最后一个样本被纳入 batch 计划。
        while segment_start < len(self.samples):
            # segment_id 标识 compact 前缀版本；不同 id 的样本不能共享 continuous cache。
            segment_id = int(self.samples[segment_start].continuous_segment_id)

            # session_dir 标识录制会话；不同 session 即使 segment id 相同也不能合批。
            session_dir = self.samples[segment_start].turn.session_dir

            # segment_end 使用左闭右开语义，初始至少包含 segment_start 当前样本。
            segment_end = segment_start + 1

            # 向后寻找同时属于同一 compact segment 和同一录制 session 的连续范围。
            while (
                    segment_end < len(self.samples)
                    and int(self.samples[segment_end].continuous_segment_id) == segment_id
                    and self.samples[segment_end].turn.session_dir == session_dir
            ):
                # 当前候选样本仍可共享 prefix，继续扩展稳定段末尾。
                segment_end += 1

            # Any sample can be the first one after a batch-size change. A
            # rolling prefix minimum covers every legal start, not only the
            # old prepartitioned starts, in O(N) time even for a large B.
            prefix_minima: deque[int] = deque()
            for index in range(segment_start, segment_end):
                segment_ends[index] = segment_end
                earliest = max(segment_start, index-self.micro_batch_size+1)
                while prefix_minima and prefix_minima[0] < earliest:
                    prefix_minima.popleft()
                prefix = int(self.samples[index].continuous_prefix_token_count)
                if self.context_budget_kind == HISTORY_PREFIX_BUDGET and prefix > self.max_context_tokens:
                    raise ValueError('sample history prefix exceeds max_history_prefix_tokens')
                while (prefix_minima and
                       int(self.samples[prefix_minima[-1]].continuous_prefix_token_count) >= prefix):
                    prefix_minima.pop()
                prefix_minima.append(index)
                full_length = (session_sample_context_token_count(self.samples[index])
                               + len(self.samples[index].target_ids))
                maximum_logical = max(maximum_logical, full_length+self.samples[index].summary_reserve)
                maximum_suffix = max(
                    maximum_suffix, full_length
                    - int(self.samples[prefix_minima[0]].continuous_prefix_token_count),
                )

            # 只在当前稳定段内部按 micro_batch_size 切片，段末允许产生短 batch。
            batch_start = segment_start
            while batch_start < segment_end:
                batch_end = self._batch_end(batch_start, segment_end)
                batches.append(tuple(range(batch_start, batch_end)))
                batch_start = batch_end

            # 当前稳定段已经全部分批，下次从 segment_end 继续扫描。
            segment_start = segment_end

        # Retain the canonical old-B plan for exact legacy epoch-step decoding.
        self._epoch_batches = tuple(batches)
        self._segment_end_by_sample = tuple(segment_ends)

        # Legacy lookup remains available to diagnostics; runtime starts are dynamic.
        self._epoch_batch_by_start = {indices[0]: indices for indices in self._epoch_batches}

        # 真实最大 batch 可能小于配置值，例如所有 segment 都短于 micro_batch_size。
        self._max_batch_size = max(sum(self._branch_counts[i] for i in indices) for indices in self._epoch_batches)

        # 单个 epoch 内 segment id 范围为 [0, _segment_stride)，跨 epoch 时用该跨度生成不重复 id。
        self._segment_stride = (len(self.samples) + 1 if self.samples[0].turn.prediction_window_ms
                                else max(int(s.continuous_segment_id) for s in self.samples) + 1)

        self._max_continuous_suffix_tokens = maximum_suffix
        self._max_logical_input_tokens = maximum_logical

    def _init_identity_and_loss(self, policies):
        # Fingerprints bind the canonical first epoch, source files and sampling
        # policy. Later draws are reproducible views, not a replacement dataset.
        _old_dataset_plan, self._context_plan_fingerprint = _session_training_fingerprints(
            # samples 已固定为有序 tuple，指纹必须保留训练消费顺序。
            self.samples,
            # max_context_tokens 会改变 compact 边界和 continuous prefix 坐标。
            max_context_tokens=self.max_context_tokens,
            # micro_batch_size 会改变 epoch batch 切分，因此属于 resume 身份的一部分。
            micro_batch_size=self.micro_batch_size,
            pad_token_id=self.pad_token_id,
            ignore_index=self.ignore_index,
        )
        self._sample_fingerprint = _stable_decision_sample_fingerprint(self.samples)
        self._dataset_fingerprint = hashlib.sha256(
            ("guipilot-stable-decision-dataset-v1:" + self._sample_fingerprint).encode()).hexdigest()
        provenance = {sample.ordered_data_fingerprint for sample in self.samples}
        if provenance == {None}:
            # Custom from_samples callers describe only their own ordered
            # turn stream. Production factories always supply full provenance.
            self._has_ordered_data_provenance = False
            self._ordered_data_fingerprint = _ordered_turn_data_fingerprint(
                tuple(sample.turn for sample in self.samples),
                tuple(sample.target_ids for sample in self.samples),
                tuple(True for _ in self.samples), tokenizer_fingerprint='custom-samples', training_mode=self.training_mode)
        elif None in provenance or len(provenance) != 1 or not all(isinstance(x, str) and x for x in provenance):
            raise ValueError('samples have inconsistent raw ordered-data provenance')
        else:
            self._has_ordered_data_provenance = True
            self._ordered_data_fingerprint = next(iter(provenance))
        self._sample_supervised_counts=tuple(session_training_supervised_target_count(
            sample,train_start_tokens=self.train_start_tokens,supervision_scope=self.supervision_scope)
            for sample in self.samples)
        if self.loss_weighting == "uniform":
            if self.token_loss_policy is not None:
                raise ValueError("uniform loss cannot use an inverse-frequency policy")
            self._sample_weight_masses = tuple(
                float(count + (3 if mode > 0 else 1 if mode < 0 else 0))
                for count, mode in zip(self._sample_supervised_counts, policies, strict=True))
        else:
            if self.token_loss_policy is None:
                counts: Counter[int] = Counter()
                for sample in self.samples:
                    counts.update(token for token in session_training_target_labels(
                        sample, train_start_tokens=self.train_start_tokens,supervision_scope=self.supervision_scope) if token != IGNORE_INDEX)
                if self.supervision_scope==MOUSE_COORDINATES_ONLY and not counts:
                    raise ValueError("selected dataset contains no supervised mouse-coordinate positions")
                self.token_loss_policy = TokenLossPolicy.from_counts(counts,
                    ordered_data_fingerprint=self.ordered_data_fingerprint,
                    train_start_tokens=self.train_start_tokens,supervision_scope=self.supervision_scope)
            policy = self.token_loss_policy
            if (not isinstance(policy, TokenLossPolicy)
                    or policy.ordered_data_fingerprint != self.ordered_data_fingerprint
                    or policy.train_start_tokens != self.train_start_tokens
                    or policy.supervision_scope != self.supervision_scope
                    or policy.mask_policy != loss_mask_policy_for_scope(self.supervision_scope)):
                raise ValueError("frozen token loss policy does not match data/mask identity")
            # Match the exact F32 values placed in batch.loss_weights. Summing
            # those values in CPU float64 avoids an avoidable F32 reduction mismatch.
            by_id = {token: struct.unpack("f", struct.pack("f", policy.weight_for_token(token)))[0]
                     for token, _count in policy.counts}
            if any(not math.isfinite(value) or value <= 0 for value in by_id.values()):
                raise ValueError("inverse-frequency weights must be representable as positive F32 values")
            masses: list[float] = []
            for sample in self.samples:
                labels = session_training_target_labels(sample, train_start_tokens=self.train_start_tokens,
                    supervision_scope=self.supervision_scope)
                if any(token != IGNORE_INDEX and token not in by_id for token in labels):
                    raise ValueError("active label absent from frozen token loss policy")
                masses.append(math.fsum(by_id[token] for token in labels if token != IGNORE_INDEX))
            self._sample_weight_masses = tuple(masses)
        if self.supervision_scope==MOUSE_COORDINATES_ONLY and not any(self._sample_weight_masses):
            raise ValueError("selected dataset contains no supervised mouse-coordinate positions")
        self._loss_policy_identity = (self.loss_weighting, self.train_start_tokens,
            None if self.token_loss_policy is None else self.token_loss_policy.checksum,self.supervision_scope)
        if isinstance(self.samples, LazySessionTrainingInputPlan):
            # The scan above establishes allocation bounds only. Do not retain
            # startup Compact cuts: actual inputs are planned on cursor access.
            self.samples.clear_cached_input_plan()

    def _assert_frozen_loss_policy(self) -> None:
        if self.training_mode != self._training_mode_identity:
            raise RuntimeError("training_mode is frozen for this cycler; construct a new input phase")
        protocol = _action_protocol_payload(self.action_protocol)
        if (None if protocol is None else protocol["checksum"]) != self._action_protocol_identity:
            raise RuntimeError("action protocol is frozen for this cycler; construct a new input phase")
        current = (self.loss_weighting, self.train_start_tokens,
            None if self.token_loss_policy is None else self.token_loss_policy.checksum,self.supervision_scope)
        if current != self._loss_policy_identity:
            raise RuntimeError("loss policy is frozen for this cycler; construct a new phase/cycler to change it")

    @property
    def may_use_visual_memory(self) -> bool:
        # 只要任一样本存在历史帧，就说明训练 batch 可能需要视觉 memory bridge。
        return any(sample.history_frame_count > 0 for sample in self.samples)

    @property
    def epoch_step_count(self) -> int:
        # Canonical from-epoch-start plan, retained for legacy checkpoint migration.
        # Actual microstep progress across B changes is not inferred from this value.
        return len(self._epoch_batches)

    @property
    def max_continuous_suffix_tokens(self) -> int:
        # Shared-prefix suffix bound for any legal start, not an external Smax limit.
        return self._max_continuous_suffix_tokens

    @property
    def max_batch_size(self) -> int:
        # 返回 compact/session 分段后的最大真实 batch 行数，最后短 batch 不会错误缩小 KV pool。
        return self._max_batch_size

    @property
    def dataset_fingerprint(self) -> str:
        # checkpoint 保存该值；resume 必须与当前 cycler 完全一致后才能恢复 epoch cursor。
        return self._dataset_fingerprint

    @property
    def sample_fingerprint(self) -> str:
        return self._sample_fingerprint

    @property
    def ordered_data_fingerprint(self) -> str:
        return self._ordered_data_fingerprint

    @property
    def has_ordered_data_provenance(self) -> bool:
        return self._has_ordered_data_provenance

    @property
    def ordered_sample_keys(self) -> tuple[tuple[int, int, int, int | None], ...]:
        return tuple((s.turn.session_index, s.turn.sequence_index, s.turn.source_step, s.turn.target_step)
                     for s in self.samples)

    @property
    def input_plan_fingerprint(self) -> str:
        payload = dict(format='guipilot-input-plan-v2', context_budget_kind=self.context_budget_kind,
                       token_budget=self.max_context_tokens, sample_fingerprint=self.sample_fingerprint,
                       micro_batch_size=self.micro_batch_size, context_plan_fingerprint=self._context_plan_fingerprint,
                       history_context_ratio=(self.samples.config.history_context_ratio
                           if isinstance(self.samples,LazySessionTrainingInputPlan) else DEFAULT_HISTORY_CONTEXT_RATIO),
                       sample_contract=self.sample_contract)
        if self.action_representation!=GUI_TOKENS_V1:
            payload["action_representation"]=self.action_representation
        if isinstance(self.samples, LazySessionTrainingInputPlan) and self.samples.memory is not None:
            payload["lookback_seed"] = LOOKBACK_SEED
            payload.pop("history_context_ratio")
            payload["intent_summary_limit"] = SUMMARY_LIMIT
            payload["training_subtask_retain_tokens"] = TRAINING_SUBTASK_RETAIN_TOKENS
            payload["training_subtask_older_frames"] = TRAINING_SUBTASK_OLDER_FRAMES
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    @property
    def sample_contract(self) -> dict[str, str | int]:
        return _turn_contract(self.training_mode, self.samples[0].turn.prediction_window_ms)

    @property
    def action_representation(self) -> str:
        decisions=self.samples.decisions if isinstance(self.samples,LazySessionTrainingInputPlan) else self.samples
        return decisions[0].action_representation

    @property
    def sample_identity_kind(self) -> str:
        return 'stable_decision_v1'

    @property
    def max_history_prefix_tokens(self) -> int:
        return self.max_context_tokens

    @property
    def max_logical_input_tokens(self) -> int:
        """Derived full-sequence bound; unlike the history budget it includes the private suffix."""
        return self._max_logical_input_tokens

    @property
    def epoch_sample_count(self) -> int:
        return len(self.samples)

    @property
    def sample_cursor(self) -> int:
        """Absolute number of consumed samples, including completed epochs."""
        return int(self._cursor)

    @property
    def next_sample_index(self) -> int:
        """Next sample's local index; zero at an exact epoch boundary."""
        return self.sample_cursor % self.epoch_sample_count

    def _batch_end(self, start: int, segment_end: int) -> int:
        # A dual-path decision is indivisible, even for configured B=1.
        end, cost = start+1, self._branch_counts[start]
        while end < segment_end and cost + self._branch_counts[end] <= self.micro_batch_size:
            cost += self._branch_counts[end]
            end += 1
        return end

    def prepare_epoch(self) -> None:
        """Rebuild the whole causal chain before reading a new epoch's first batch."""
        epoch = self.sample_cursor // self.epoch_sample_count
        if self._epoch_source is None or epoch == self._planned_epoch:
            return
        dirs, tokenizer, limit = self._epoch_source
        LOG.info("为第 %d 轮重建操作前缀与历史（种子 %d）", epoch+1, LOOKBACK_SEED)
        plan = build_session_training_samples(dirs, tokenizer=tokenizer, config=self.samples.config,
                                              limit=limit, epoch=epoch)
        if len(plan) != self.epoch_sample_count:
            raise RuntimeError("随机回看不能改变监督样本数量")
        for old, new in zip(self.samples.decisions, plan.decisions, strict=True):
            if (old.turn.session_id != new.turn.session_id or old.turn.window_id != new.turn.window_id
                    or old.turn.window_chain != new.turn.window_chain or old.target_ids != new.target_ids
                    or old.turn.supervise_think_open != new.turn.supervise_think_open):
                raise RuntimeError("随机回看不能改变实录目标、历史边界或首标签监督")
        # Compute the new bounds without the previous epoch's generated text.
        # The checkpoint callback holds the original shared memory object.
        memory = self.samples.memory
        self.samples = plan
        self._plan_segments()
        plan.clear_cached_input_plan()
        if memory is not None:
            memory.prepare_epoch(epoch)
        plan.memory = memory
        self._planned_epoch = epoch
        self._last_batch_segment_id = None

    def _indices_for_sample_cursor(self, sample_cursor: int) -> tuple[int, ...]:
        if sample_cursor < 0:
            raise RuntimeError('session training sample cursor cannot be negative')
        start = int(sample_cursor) % len(self.samples)
        end = self._batch_end(start, self._segment_end_by_sample[start])
        return tuple(range(start, end))

    def seek_sample_cursor(self, sample_cursor: int) -> None:
        if isinstance(sample_cursor, bool) or not isinstance(sample_cursor, Integral) or sample_cursor < 0:
            raise ValueError('sample_cursor must be a nonnegative integer')
        self._cursor = int(sample_cursor)
        self._last_sample_indices = ()
        self._last_batch_segment_id = None
        self._last_batch_start_sample_cursor = None
        if isinstance(self.samples, LazySessionTrainingInputPlan):
            self.samples.clear_cached_input_plan()
        self.prepare_epoch()

    def remaining_batch_count(self, target_epochs: int) -> int:
        """Count the current epoch exactly and estimate later epochs.

        The first partial segment is regrouped from the next unconsumed sample;
        later session/compact segments and epoch wraps remain hard boundaries.
        New observations can change future Compact cuts, so the actual stop
        criterion is the logical sample cursor, not this progress estimate.
        """
        if isinstance(target_epochs, bool) or not isinstance(target_epochs, Integral) or target_epochs < 0:
            raise ValueError('target_epochs must be a nonnegative integer')
        generation, start = divmod(self.sample_cursor, len(self.samples))
        if generation >= int(target_epochs):
            return 0
        self.prepare_epoch()
        count = 0
        while start < len(self.samples):
            start = self._batch_end(start, self._segment_end_by_sample[start])
            count += 1
        return count+(int(target_epochs)-generation-1)*self.epoch_step_count

    def next_accumulation_window_size(
            self,
            max_microbatches: int,
            remaining_steps: int,
            *,
            steps_until_save: int | None = None,
    ) -> tuple[int, int]:
        """Peek a segment-bounded optimizer window and its token denominator.

        Returns ``(actual_microbatches, supervised_tokens)``. No batch/image
        tensors are built and no cursor or last-batch metadata is advanced.
        ``steps_until_save`` is a positive *distance in microbatches* from
        this cursor, not an absolute training/global/epoch step number.
        """
        self._assert_frozen_loss_policy()
        for name, value, minimum in (
                ("max_microbatches", max_microbatches, 1),
                ("remaining_steps", remaining_steps, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if steps_until_save is not None and (
                isinstance(steps_until_save, bool)
                or not isinstance(steps_until_save, Integral)
                or steps_until_save <= 0
        ):
            raise ValueError("steps_until_save must be a positive integer when provided")
        limit = min(int(max_microbatches), int(remaining_steps))
        self.prepare_epoch()
        if steps_until_save is not None:
            limit = min(limit, int(steps_until_save))
        if limit == 0:
            return 0, 0

        local_cursor = int(self._cursor)
        initial_generation = local_cursor // len(self.samples)
        initial_segment: tuple[Path, int] | None = None
        actual_microbatches = 0
        supervised_tokens = 0
        for _ in range(limit):
            # An epoch wrap invalidates every old cache, even when its first
            # sample happens to use the same local segment/session number.
            if local_cursor // len(self.samples) != initial_generation:
                break
            indices = self._indices_for_sample_cursor(local_cursor)
            sample = self.samples[indices[0]]
            segment = (sample.turn.session_dir, int(sample.continuous_segment_id))
            if initial_segment is None:
                initial_segment = segment
            elif segment != initial_segment:
                break
            supervised_tokens += sum(self._sample_supervised_counts[index] for index in indices)
            actual_microbatches += 1
            local_cursor += len(indices)
        return actual_microbatches, supervised_tokens

    def supervised_token_count_for_next_batches(self, batch_count: int) -> int:
        self._assert_frozen_loss_policy()
        # batch_count 是当前梯度累积窗口还将消费的真实 batch 数。

        # count 把调用方传入值标准化为整数，避免后续 range 和边界判断使用不同类型。
        count = int(batch_count)

        # 至少预览一个 batch；空窗口无法为梯度归一化提供有效监督 token 分母。
        if count <= 0:
            # 非正 batch 数属于调度错误，不能静默返回 0。
            raise ValueError("batch_count must be positive")

        # local_cursor 只预览未来 batch，不推进生产 cursor。
        local_cursor = int(self._cursor)

        # supervised_tokens 累积整个梯度窗口内真正参与 loss 的 target token 数。
        supervised_tokens = 0

        # 每次循环预览一个未来真实 batch，短 segment batch 同样只计作一个 batch。
        for _batch_offset in range(count):
            # epoch 回绕后继续使用同一份稳定 batch 计划。

            # Resolve the same dynamic start as actual consumption, including wraps.
            indices = self._indices_for_sample_cursor(local_cursor)

            # Preview the exact same target mask used by batch construction;
            # fixed starts and whole-turn exclusions must not enter the denominator.
            supervised_tokens += sum(self._sample_supervised_counts[index] for index in indices)

            # 按当前真实 batch 的行数推进预览游标，兼容 compact/session 边界产生的短 batch。
            local_cursor += len(indices)

        # 返回未来整个梯度累积窗口的监督 token 总数，供各 micro-batch 使用统一分母缩放 loss。
        return supervised_tokens

    def supervised_weight_mass_for_next_batches(self, batch_count: int) -> float:
        self._assert_frozen_loss_policy()
        if type(batch_count) is not int or batch_count <= 0:
            raise ValueError("batch_count must be positive")
        cursor = int(self._cursor)
        masses: list[float] = []
        for _ in range(batch_count):
            indices = self._indices_for_sample_cursor(cursor)
            masses.extend(self._sample_weight_masses[index] for index in indices)
            cursor += len(indices)
        return math.fsum(masses)

    def next_accumulation_window_weight_mass(
            self, max_microbatches: int, remaining_steps: int, *, steps_until_save: int | None = None,
    ) -> tuple[int, float]:
        size, _tokens = self.next_accumulation_window_size(
            max_microbatches, remaining_steps, steps_until_save=steps_until_save)
        return size, self.supervised_weight_mass_for_next_batches(size) if size else 0.0

    def seek_epoch_step(self, epoch_step: int) -> None:
        # resume 位置以真实 batch step 表达；直接乘 micro_batch_size 会在 compact 边界后错位。
        # step 统一转换为整数，后续所有边界判断都使用 cycler 的 epoch batch 坐标。
        step = int(epoch_step)

        # 合法范围是闭区间 [0, epoch_step_count]；右端点表示当前 epoch 已经全部消费。
        if step < 0 or step > self.epoch_step_count:
            # 越界位置不存在对应 batch，不能通过取模或截断静默修正。
            raise ValueError(f"epoch_step must be in [0, {self.epoch_step_count}]")

        if step == self.epoch_step_count:
            # epoch 末端使用 len(samples) 作为哨兵，下一次读取时由既有 epoch 回绕逻辑进入新一轮。
            cursor = len(self.samples)
        else:
            # 普通恢复位置直接取预规划 batch 的首样本下标，兼容 compact 边界产生的短 batch。
            cursor = self._epoch_batches[step][0]

        # seek 后旧批次下标不再代表当前游标位置，必须清空以免 metrics 或保存逻辑读取陈旧数据。
        self.seek_sample_cursor(cursor)

    @classmethod
    def from_samples(
            cls,
            samples: Sequence[SessionTrainingSample],
            *,
            max_context_tokens: int = 32_768,
            micro_batch_size: int = 1,
            pad_token_id: int = 248_044,
            max_history_prefix_tokens: int | None = None,
            context_budget_kind: str | None = None,
            train_start_tokens: bool = True,
            loss_weighting: str = "uniform",
            token_loss_policy: TokenLossPolicy | None = None,
            action_protocol: ActionProtocol | Mapping[str, Any] | None = None,
            training_mode: str | None = None,
            history_context_ratio: float | None = None,
            supervision_scope: str | None = None,
    ) -> "SessionTrainingBatchCycler":
        # cycler 必须有至少一个样本，否则无法产生任何 batch。
        if not samples:
            # 空样本通常说明 session 没有 transition 或 keyframe 策略过滤过度。
            raise ValueError("samples cannot be empty")

        # max_context_tokens 必须为正，保证 batch 打包长度校验有意义。
        if max_history_prefix_tokens is not None:
            max_context_tokens = max_history_prefix_tokens
        if (isinstance(max_context_tokens, bool) or not isinstance(max_context_tokens, Integral)
                or max_context_tokens <= 0):
            # 非正上下文长度无法支持任何输入序列。
            raise ValueError("max_context_tokens must be positive")

        # micro_batch_size 必须为正，保证每次 batch 至少取一个样本。
        if micro_batch_size <= 0:
            # 非正 batch size 会让游标无法推进。
            raise ValueError("micro_batch_size must be positive")

        resolved_kind = (context_budget_kind if context_budget_kind is not None else
            HISTORY_PREFIX_BUDGET if max_history_prefix_tokens is not None else LEGACY_TOTAL_CONTEXT_BUDGET)
        if isinstance(samples, LazySessionTrainingInputPlan) or all(
                sample.has_uncropped_history_metadata for sample in samples):
            previous_config = (samples.config if isinstance(samples,LazySessionTrainingInputPlan)
                               else SessionTrainingBuildConfig(training_mode=samples[0].training_mode,
                                   action_representation=samples[0].action_representation,
                                   history_frame_height=samples[0].history_frame_height,
                                   history_frame_width=samples[0].history_frame_width))
            decisions = samples.decisions if isinstance(samples,LazySessionTrainingInputPlan) else samples
            mode = normalize_training_mode(previous_config.training_mode if training_mode is None else training_mode)
            plan_config = SessionTrainingBuildConfig(max_history_prefix_tokens=max_context_tokens,
                context_budget_kind=resolved_kind,training_mode=mode,
                history_context_ratio=(previous_config.history_context_ratio if history_context_ratio is None
                                       else history_context_ratio),
                history_frame_height=previous_config.history_frame_height,
                history_frame_width=previous_config.history_frame_width,
                train_start_tokens=train_start_tokens,loss_weighting=loss_weighting,supervision_scope=supervision_scope,
                action_protocol=action_protocol,action_representation=previous_config.action_representation,
                prediction_window_ms=samples[0].turn.prediction_window_ms)
            action_protocol=plan_config.action_protocol
            memory = getattr(samples, "memory", None)
            samples = LazySessionTrainingInputPlan(decisions, plan_config,
                tokenizer=memory.tokenizer if memory is not None else None,
                epoch_source=getattr(samples, "epoch_source", None))

        # 返回标准化后的 cycler，内部 samples 固定为 tuple。
        return cls(
            samples=samples if isinstance(samples, LazySessionTrainingInputPlan) else tuple(samples),
            max_context_tokens=max_context_tokens,
            micro_batch_size=micro_batch_size,
            pad_token_id=pad_token_id,
            action_protocol=_action_protocol_payload(action_protocol),
            training_mode=training_mode,
            context_budget_kind=resolved_kind,
            train_start_tokens=train_start_tokens,
            supervision_scope=supervision_scope,
            loss_weighting=loss_weighting,
            token_loss_policy=token_loss_policy,
        )

    def reconfigured_for_input_plan(self, *, training_mode: str | None = None,
            max_history_prefix_tokens: int | None = None, micro_batch_size: int | None = None,
            history_context_ratio: float | None = None) -> SessionTrainingBatchCycler:
        """Metadata-only replacement at a SAVED checkpoint boundary.

        This does not touch a model/optimizer or a live KV cache. The caller
        must discard that runtime and restore its saved weights independently.
        No consumed decision is trained or skipped by this replan.
        """
        if not isinstance(self.samples,LazySessionTrainingInputPlan):
            raise ValueError('replanning needs the original uncropped production decision metadata')
        canonical = self.samples
        if self._epoch_source and self._planned_epoch:
            # Fingerprints are always built on the canonical first draw.
            dirs, tokenizer, limit = self._epoch_source
            canonical = build_session_training_samples(dirs, tokenizer=tokenizer,
                config=self.samples.config, limit=limit, epoch=0)
        result = type(self).from_samples(canonical,
            max_history_prefix_tokens=self.max_context_tokens if max_history_prefix_tokens is None else max_history_prefix_tokens,
            context_budget_kind=self.context_budget_kind,
            micro_batch_size=self.micro_batch_size if micro_batch_size is None else micro_batch_size,
            training_mode=self.training_mode if training_mode is None else training_mode,
            history_context_ratio=history_context_ratio,
            train_start_tokens=self.train_start_tokens,loss_weighting=self.loss_weighting,supervision_scope=self.supervision_scope,
            token_loss_policy=self.token_loss_policy,action_protocol=self.action_protocol)
        result.stop_sample_cursor = self.stop_sample_cursor
        result.seek_sample_cursor(self.sample_cursor)
        if self.samples.memory is not None and result.samples.memory is not None:
            result.samples.memory.restore(self.samples.memory.checkpoint())
        if (result.sample_fingerprint != self.sample_fingerprint
                or result.ordered_data_fingerprint != self.ordered_data_fingerprint):
            raise RuntimeError('input replanning changed stable decision identity')
        return result

    def batch_for_step(
            self,
            *,
            loaded_history_start: int | None = None,
            loaded_prefix_token_count: int | None = None,
    ) -> GuiTextPairBatch:
        # 先预览本轮同段样本下标，batch 构造成功后才提交 cursor。
        raw_cursor, indices = self.next_batch_indices()

        # 按下标构造 batch，所有 prefix/history 对齐逻辑集中在 cycler 内部。
        batch = self.build_batch_for_indices(
            indices,
            loaded_history_start=loaded_history_start,
            loaded_prefix_token_count=loaded_prefix_token_count,
        )

        # 构造成功后提交 cursor 和最近 batch 元数据。
        self.commit_batch_indices(raw_cursor, indices)
        return batch

    def next_batch_indices(self) -> tuple[int, tuple[int, ...]]:
        self.prepare_epoch()
        # raw_cursor 是当前持久游标，batch 构造成功后才会提交。
        raw_cursor = int(self._cursor)

        # At an epoch end the next batch begins at local sample zero, never across it.
        indices = self._indices_for_sample_cursor(raw_cursor)

        # 返回当前 batch 样本下标。
        return raw_cursor, indices

    def next_streaming_batch_metadata(self) -> SessionStreamingBatchMetadata:
        """Preview the actual next batch using cached objective counts only."""
        self._assert_frozen_loss_policy()
        raw_cursor,indices=self.next_batch_indices()
        selected=tuple(self.samples[index] for index in indices)
        shared_tokens,shared_history=streaming_shared_continuous_prefix_metadata(selected)
        prefixes=tuple(int(sample.continuous_prefix_token_count) for sample in selected)
        histories=tuple(int(sample.history_frame_count) for sample in selected)
        # This is exactly the old core selector's max positive suffix rule:
        # all rows have one shared/base offset, and max() keeps the first tie.
        row=max(range(len(selected)),key=lambda index:prefixes[index])
        counts=tuple(self._sample_supervised_counts[index] for index in indices)
        return SessionStreamingBatchMetadata(raw_cursor,indices,self._runtime_segment_id(raw_cursor,indices[0]),
            shared_tokens,shared_history,prefixes[row],histories[row],row,
            tuple(session_sample_context_token_count(sample)+len(sample.target_ids) for sample in selected),
            prefixes,histories,tuple(session_sample_context_token_count(sample)-shared_tokens for sample in selected),
            tuple(len(sample.target_ids) for sample in selected),counts,sum(counts),
            math.fsum(self._sample_weight_masses[index] for index in indices),self.input_plan_fingerprint)

    def build_unsupervised_streaming_history(self, metadata: SessionStreamingBatchMetadata, *,
            loaded_prefix_token_count: int | None = None, loaded_history_start: int | None = None,
            loaded_segment_id: int | None = None) -> tuple[GuiTextPairBatch | None, GuiTextPairBatch | None]:
        """Build only a required B1 history root/delta, never current native pixels.

        The caller decides whether a later supervised microbatch needs this
        boundary. All-empty windows and final empty microbatches simply do not
        call this method. No sample cursor is committed here.
        """
        if not isinstance(metadata,SessionStreamingBatchMetadata) or metadata!=self.next_streaming_batch_metadata():
            raise RuntimeError("stale or foreign streaming batch metadata")
        if metadata.supervised_count or metadata.supervised_weight_mass:
            raise ValueError("unsupervised history view requires an empty-supervision batch")
        if loaded_segment_id is not None and loaded_segment_id!=metadata.segment_id:
            raise ValueError("streaming history base belongs to another segment")
        if (loaded_prefix_token_count is None)!=(loaded_history_start is None):
            raise ValueError("streaming history base needs both token and image-slot counts")
        first=self.samples[metadata.indices[0]]
        selected=self.samples[metadata.indices[metadata.selected_safe_sample_index]]
        expected=_session_history_prefix_ids(first,0)
        for index in metadata.indices[1:]:
            if _session_history_prefix_ids(self.samples[index],0)[:metadata.shared_prefix_token_count]!=expected:
                raise ValueError("continuous prefix replay requires identical prefix tokens across samples")
        weighted=self.token_loss_policy is not None
        root=None
        if loaded_prefix_token_count is None:
            if metadata.shared_prefix_token_count<=0:
                raise ValueError("streaming history root must have a nonempty prefix")
            root=_build_session_history_replay_view(first,start_tokens=0,start_history=0,
                segment_id=metadata.segment_id,weighted=weighted)
            start_tokens=metadata.shared_prefix_token_count
            start_history=metadata.shared_prefix_history_count
        else:
            if (type(loaded_prefix_token_count) is not int or type(loaded_history_start) is not int
                    or not 0<=loaded_prefix_token_count<=metadata.shared_prefix_token_count
                    or not 0<=loaded_history_start<=metadata.shared_prefix_history_count):
                raise ValueError("streaming history base is outside the shared safe prefix")
            start_tokens,start_history=loaded_prefix_token_count,loaded_history_start
        delta=_build_session_history_replay_view(selected,start_tokens=start_tokens,start_history=start_history,
            segment_id=metadata.segment_id,weighted=False)
        return root,delta

    def prepare_streaming_window_start(self) -> tuple[GuiTextPairBatch, GuiTextPairBatch]:
        """Build a B1 replay and B private suffixes without a B-wide history.

        This stages a new window, not reuse of an already committed cache.
        Neither the cursor nor the previous segment is published until both
        inputs are ready. The caller must replay the returned prefix before
        executing the suffix batch.
        """
        self._assert_frozen_loss_policy()
        raw_cursor, indices = self.next_batch_indices()
        selected_samples = [self.samples[index] for index in indices]
        shared_prefix_len, shared_history_count = streaming_shared_continuous_prefix_metadata(selected_samples)
        current_segment_id = self._runtime_segment_id(raw_cursor, indices[0])

        # The old B-wide replay builder checked prefix token equality even
        # for hand-constructed from_samples callers. Retain that exact check
        # without allocating any B-wide pixels (or retaining B text tuples).
        first = selected_samples[0]
        shared_tokens = (session_sample_context_ids_from_offset(first, 0) + tuple(first.target_ids))[:shared_prefix_len]
        for sample in selected_samples[1:]:
            row_prefix = (session_sample_context_ids_from_offset(sample, 0) + tuple(sample.target_ids))[:shared_prefix_len]
            if row_prefix != shared_tokens:
                raise ValueError("continuous prefix replay requires identical prefix tokens across samples")
        del shared_tokens
        if len(selected_samples) > 1:
            del row_prefix

        if first.turn.prediction_window_ms and first.action_representation == NATIVE_TEXT_V1:
            # The root never sees a target. Building a full first row here
            # would decode its current image twice, and for a combat start
            # would transiently allocate two copies of the entire history.
            prefix_replay_batch = _build_session_history_replay_view(
                first, start_tokens=0, start_history=0, segment_id=current_segment_id,
                weighted=_think_policy(first, self.supervision_scope) > 0)
            if prefix_replay_batch is None:
                raise ValueError("continuous prefix replay requires a nonzero prefix")
        else:
            first_row = self.build_batch_for_indices((indices[0],))
            prefix_replay_batch = build_continuous_prefix_replay_batch(first_row)
            del first_row

        # Do not pass these staged offsets through build_batch_for_indices:
        # its committed-cache guard correctly rejects them for a new segment.
        suffix_batch = build_session_training_batch(
            selected_samples,
            max_context_tokens=self.max_context_tokens,
            context_budget_kind=self.context_budget_kind,
            ignore_index=self.ignore_index,
            # Match build_continuous_suffix_batch's historical padding even
            # for compatibility callers with a custom full-batch pad token.
            pad_token_id=248_044,
            shared_prefix_token_count=shared_prefix_len,
            shared_prefix_history_count=shared_history_count,
            loaded_history_start=shared_history_count,
            loaded_prefix_token_count=shared_prefix_len,
            continuous_segment_id=current_segment_id,
            train_start_tokens=self.train_start_tokens,
            supervision_scope=self.supervision_scope,
            token_loss_policy=self.token_loss_policy,
        )
        if self.ignore_index != IGNORE_INDEX:
            suffix_batch.labels.masked_fill_(suffix_batch.attention_mask == 0, IGNORE_INDEX)
        suffix_batch = replace(
            suffix_batch,
            continuous_prefix_history_lengths=(0,) * suffix_batch.input_ids.shape[0],
        )
        self.commit_batch_indices(raw_cursor, indices)
        return prefix_replay_batch, suffix_batch

    def _runtime_segment_id(self, sample_cursor: int, sample_index: int) -> int:
        # Runtime cache identities must distinguish epochs even at an
        # arbitrary resumed sample cursor, not only canonical batch starts.
        epoch_generation = int(sample_cursor) // len(self.samples)
        return epoch_generation * self._segment_stride + int(self.samples[sample_index].continuous_segment_id)

    def build_batch_for_indices(
            self,
            indices: Sequence[int],
            *,
            loaded_history_start: int | None = None,
            loaded_prefix_token_count: int | None = None,
    ) -> GuiTextPairBatch:
        self._assert_frozen_loss_policy()
        # ------------------------------- 标准化并校验 Batch 样本下标 -------------------------------
        # indices 是 next_batch_indices 预览出的同段样本下标，空序列没有训练语义。
        indices = tuple(int(index) for index in indices)

        if not indices:
            raise ValueError("indices cannot be empty")

        # ------------------------------- 解析运行期连续 Segment 身份 -------------------------------
        # selected_samples 是本次要打包的样本，后续共享 prefix 元数据都来自它。
        selected_samples = [self.samples[index] for index in indices]

        # current_segment_id 是本 batch 所属稳定前缀段；next_batch_indices 已保证同 batch 不跨段。
        # current_segment_id 在当前进程生命周期内不会跨 epoch 重复。
        current_segment_id = self._runtime_segment_id(self._cursor, indices[0])

        # ------------------------------- 标准化已提交 Cache 起点 -------------------------------
        # loaded_prefix_token_count 是已提交到 KV cache 的 token 前缀长度；None 表示本轮构造完整输入。
        effective_loaded_prefix_len = None \
            if loaded_prefix_token_count is None else int(loaded_prefix_token_count)

        # loaded_history_start 是当前 batch 统一的 history cache 起点；None 表示从第 0 个 history slot 加载。
        if loaded_history_start is None:
            # 没有传入旧 prefix 的 history 起点时，后续会完整加载当前 batch 的视觉历史。
            effective_loaded_history_start = None
        else:
            # 生产 continuous batch 要求 batch 内所有样本共享同一个已加载 history 起点。
            effective_loaded_history_start = int(loaded_history_start)

        # ------------------------------- 拦截跨 Segment 或 Epoch Cache 复用 -------------------------------
        # 如果进入新稳定段，旧 token/history cache 都不能沿用。
        if (
                (effective_loaded_history_start is not None or effective_loaded_prefix_len is not None)
                and (
                self._last_batch_segment_id is None
                or int(self._last_batch_segment_id) != current_segment_id
        )
        ):
            # 缺少上一批段记录或段变化时，都必须从当前段真实 prefix 重新加载。
            effective_loaded_history_start = None

            # token prefix 和 visual history prefix 必须来自同一个 committed cache；换段后不能只省略 token。
            effective_loaded_prefix_len = None

        # ------------------------------- 读取当前 Batch 共享前缀边界 -------------------------------
        # 生产流已经由 segment 保证共享 prefix，直接使用首样本 safe prefix，避免逐 token 重扫。
        shared_prefix_len, shared_history_count = (
            streaming_shared_continuous_prefix_metadata(selected_samples))

        # ------------------------------- 校验已加载 Token 前缀边界 -------------------------------
        # 已提交 prefix 可以短于当前共享 prefix，短出的部分正是本轮需要追加的 delta；只有越过共享边界才失配。
        if (effective_loaded_prefix_len is not None and
                int(effective_loaded_prefix_len) > int(shared_prefix_len)):
            # warning 记录越界 cache，便于定位 epoch wrap、compact 或错误 resume 状态。
            LOG.warning(
                "连续缓存 Token 前缀越界，已禁用本批复用 | 已加载：%d | 共享上限：%d | "
                "分段：%d | 样本下标：%s",
                int(effective_loaded_prefix_len),
                int(shared_prefix_len),
                int(current_segment_id),
                tuple(int(index) for index in indices),
            )

            # token prefix 不匹配时不能继续省略输入。
            effective_loaded_prefix_len = None

            # token prefix 和 visual history prefix 必须成对来自同一个 committed cache。
            effective_loaded_history_start = None

        # ------------------------------- 校验已加载视觉历史边界 -------------------------------
        # 已加载 history 可以短于共享 history，剩余视觉槽位会作为 delta 加载；只有超过共享 history 才失配。
        if (effective_loaded_history_start is not None
                and int(effective_loaded_history_start) > int(shared_history_count)):
            # warning 记录越界视觉 cache，方便排查旧 state 与当前 segment 不一致的问题。
            LOG.warning(
                "连续缓存视觉历史越界，已禁用本批复用 | 已加载：%d | 共享上限：%d | "
                "分段：%d | 样本下标：%s",
                int(effective_loaded_history_start),
                int(shared_history_count),
                int(current_segment_id),
                tuple(int(index) for index in indices),
            )

            # 清空 loaded start，后续 continuous cache prepare 会重新 replay 当前 batch 的真实 prefix。
            effective_loaded_history_start = None

            # history 起点不匹配时，token prefix 也不能继续省略。
            effective_loaded_prefix_len = None

        # ------------------------------- 校验 Token 与视觉 Cache 成对关系 -------------------------------
        # 当前 batch 有共享视觉 history 时，省略 token prefix 必须同时有有效 history 起点。
        if (effective_loaded_prefix_len is not None
                and effective_loaded_history_start is None
                and shared_history_count > 0):
            # 只省略 token 不省略对应 history，会让 <|gui_frame_memory_pad|> 与 history_clips 错位。
            LOG.warning(
                "连续缓存缺少视觉历史起点，已回退完整重放 | 已加载 Token：%d | "
                "共享视觉历史：%d | 分段：%d | 样本下标：%s",
                int(effective_loaded_prefix_len),
                int(shared_history_count),
                int(current_segment_id),
                tuple(int(index) for index in indices),
            )

            # 退回完整 batch，交给 continuous cache prepare 重新 replay。
            effective_loaded_prefix_len = None

        # ------------------------------- 构造生产连续训练 batch -------------------------------
        # 根据同一稳定 segment 内的样本下标构造 GuiTextPairBatch。
        return build_session_training_batch(
            # ------------------------------- 样本与基础打包配置 -------------------------------
            # selected_samples 是当前 batch 按时间顺序排列的同 session、同 compact segment 样本。
            selected_samples,

            # max_context_tokens 校验每行完整 context + target 不超过训练上下文上限。
            max_context_tokens=self.max_context_tokens,
            context_budget_kind=self.context_budget_kind,

            # ignore_index 填充 context、padding 和关闭监督位置的 labels。
            ignore_index=self.ignore_index,

            # pad_token_id 用于把 batch 内较短的本地增量序列右侧补齐到相同长度。
            pad_token_id=self.pad_token_id,

            # ------------------------------- 当前 batch 共享边界 -------------------------------
            # shared_prefix_token_count 是首样本提供的当前 batch 最远共享 token 前缀。
            shared_prefix_token_count=shared_prefix_len,

            # shared_prefix_history_count 是共享 token 前缀内已经包含的历史视觉 slot 数。
            shared_prefix_history_count=shared_history_count,

            # ------------------------------- 已提交 cache 起点 -------------------------------
            # loaded_history_start 是旧 committed state 已覆盖的历史视觉 slot 数；None 表示从 0 replay。
            loaded_history_start=effective_loaded_history_start,

            # loaded_prefix_token_count 是旧 committed state 已覆盖的 token 数；None 表示构造完整输入。
            loaded_prefix_token_count=effective_loaded_prefix_len,

            # ------------------------------- 连续轨迹身份 -------------------------------
            # continuous_segment_id 绑定 session、compact 段和 epoch generation，禁止跨边界复用 cache。
            continuous_segment_id=current_segment_id,
            train_start_tokens=self.train_start_tokens,
            supervision_scope=self.supervision_scope,
            token_loss_policy=self.token_loss_policy,
        )

    def commit_batch_indices(self, raw_cursor: int, indices: Sequence[int]) -> None:
        # indices 是 build_batch_for_indices 已成功构造的样本下标。
        indices = tuple(int(index) for index in indices)

        if not indices:
            raise ValueError("indices cannot be empty")
        if isinstance(raw_cursor, bool) or not isinstance(raw_cursor, Integral) or raw_cursor < 0:
            raise ValueError('raw_cursor must be a nonnegative integer')

        # Validate before publishing any last-batch metadata. A batch-size
        # change must never align by skipping or replaying samples.
        if int(self._cursor) != int(raw_cursor):
            raise RuntimeError("session training cycler cursor changed while building batch")
        if indices != self._indices_for_sample_cursor(int(raw_cursor)):
            raise ValueError('indices do not match the next contiguous segment-bounded batch')

        # 保存最近 batch 下标，供 metrics_for_last_batch 回看；只有 batch 构造成功才更新。
        self._last_sample_indices = indices
        self._last_batch_start_sample_cursor = int(raw_cursor)

        # 保存最近 batch 的运行期稳定段；epoch 回绕也会得到新 ID，因此旧 cache 必然失效。
        self._last_batch_segment_id = self._runtime_segment_id(raw_cursor, indices[0])

        # cursor 只有在 batch 构造成功后才前进，避免异常重试跳过样本。
        self._cursor += len(indices)

    def metrics_for_last_batch(self) -> dict[str, Any]:
        # 没有生成过 batch 时没有可报告指标。
        if not self._last_sample_indices:
            # 返回空 dict，调用方可以直接 merge。
            return {}

        # metrics 以第一个样本作为主样本，保持单样本 GUI 显示兼容。
        sample = self.samples[self._last_sample_indices[0]]

        # turn 保存该样本对应的 session/step/时间等元数据。
        turn = sample.turn

        # metrics 保存当前 batch 的进度、训练有效性和 continuous batch 长度信息。
        metrics = {
            "sample_cursor": self.sample_cursor,
            "logical_batch_size": len(self._last_sample_indices),
            "direct_action_branches": sum(self._branch_counts[i]-1 for i in self._last_sample_indices),
            "actual_lead_ms_values": [(self.samples[i].turn.decision_start_us -
                self.samples[i].turn.source_observation_us)/1000 for i in self._last_sample_indices
                if self.samples[i].turn.prediction_window_ms],
            "batch_start_sample_cursor": self._last_batch_start_sample_cursor,
            "epoch_sample_count": self.epoch_sample_count,
            "context_budget_kind": self.context_budget_kind,
            "max_history_prefix_tokens": self.max_history_prefix_tokens,
            "train_start_tokens": self.train_start_tokens,
            "loss_weighting": self.loss_weighting,
            "loss_mask_policy": loss_mask_policy_for_scope(self.supervision_scope),
            "supervision_scope": self.supervision_scope,
            "loss_objective_checksum": None if self.token_loss_policy is None else self.token_loss_policy.checksum,
            "action_protocol_checksum": None if self.action_protocol is None else self.action_protocol["checksum"],
            "history_prefix_tokens_values": [int(self.samples[i].continuous_prefix_token_count)
                                              for i in self._last_sample_indices],
            "history_prefix_tokens_max": max(int(self.samples[i].continuous_prefix_token_count)
                                              for i in self._last_sample_indices),
            # ------------------------------- 主样本与全局序列定位 -------------------------------
            # sample_index 是主样本在 cycler.samples 中的下标。
            "sample_index": int(self._last_sample_indices[0]),

            # sequence_index 是主样本在所有已拼接 session transition 中的全局顺序。
            "sequence_index": int(turn.sequence_index),

            # ------------------------------- Session 与 Transition 定位 -------------------------------
            # session_index 是当前录制会话在本次训练数据集中的顺序。
            "session_index": int(turn.session_index),

            # session_id 是录制器写入的稳定会话标识。
            "session_id": turn.session_id,

            # source_step/target_step 标识当前监督 transition 的起点帧和目标帧。
            "source_step": int(turn.source_step),
            "target_step": turn.target_step,
            "recording_segment_index": turn.recording_segment_index,

            # ------------------------------- 时间轴信息 -------------------------------
            # timestamp_ms 是 source step 在原始 session 内的时间戳。
            "timestamp_ms": int(turn.timestamp_ms),

            # sequence_position_ms 是多个 turn 按顺序拼接后的训练时间轴位置。
            "sequence_position_ms": int(turn.sequence_position_ms),

            # dt_ms 是 source step 到 target step 的实际时间间隔。
            "dt_ms": int(turn.dt_ms),

            # ------------------------------- 监督与训练状态 -------------------------------
            # loss_enabled 表示主样本 target token 是否真正参与 loss。
            "loss_enabled": bool(turn.loss_enabled),

            # Model stage and per-sample supervision annotations are different policies.
            "training_mode": self.training_mode,
            "sample_supervision_mode": turn.training_mode.mode,

            # supervision_keyframe/reason 描述该 transition 是否为关键监督边界及其原因。
            "supervision_keyframe": bool(turn.supervision_keyframe),
            "supervision_reason": turn.supervision_reason,
            "raw_input_event_count": int(turn.raw_input_event_count),
            "explicit_no_input": bool(turn.explicit_no_input),
            "dt_quantization_errors_ms": tuple(
                int(value) for value in turn.dt_quantization_errors_ms
            ),
            "post_event_observation_delay_ms": turn.post_event_observation_delay_ms,

            # ------------------------------- Continuous Cache 长度 -------------------------------
            # continuous_prefix_tokens 是当前样本可作为稳定共享前缀提交的 token 数。
            "continuous_prefix_tokens": int(sample.continuous_prefix_token_count),

            # current_context_suffix_tokens 是当前 observation 和 assistant 起始部分的 token 数。
            "current_context_suffix_tokens": int(sample.current_context_suffix_token_count),

            # continuous_suffix_tokens 是共享前缀后需要为当前样本执行的完整 suffix token 数。
            "continuous_suffix_tokens": int(sample.continuous_suffix_token_count),
        }

        if turn.prediction_window_ms is not None:
            metrics.update(prediction_window_ms=turn.prediction_window_ms,
                           window_id=turn.window_id, prediction_start_us=turn.decision_start_us,
                           prediction_end_us=turn.decision_end_us)
        # 多样本 batch 额外输出每个样本的关键字段序列。
        if len(self._last_sample_indices) > 1:
            # update 保留单样本字段，同时补充 batch 级 tuple。
            metrics.update(
                {
                    # ------------------------------- Batch 样本与序列定位 -------------------------------
                    # sample_indices 按 batch 行顺序记录每个样本在 cycler.samples 中的下标。
                    "sample_indices": tuple(int(index) for index in self._last_sample_indices),

                    # sequence_indices 按相同行顺序记录每个样本的全局 transition 序号。
                    "sequence_indices": tuple(
                        int(self.samples[index].turn.sequence_index) for index in self._last_sample_indices),

                    # ------------------------------- Batch 时间轴信息 -------------------------------
                    # sequence_position_ms_values 保存每行样本在拼接训练时间轴中的位置。
                    "sequence_position_ms_values": tuple(
                        int(self.samples[index].turn.sequence_position_ms) for index in self._last_sample_indices),

                    # ------------------------------- Batch 监督状态 -------------------------------
                    # loss_enabled_values 标识每行 target 是否参与当前 batch 的 loss。
                    "loss_enabled_values": tuple(
                        bool(self.samples[index].turn.loss_enabled) for index in self._last_sample_indices),

                    # supervision_reason_values 保存每行成为关键帧或普通 buffer 的原因。
                    "supervision_reason_values": tuple(
                        self.samples[index].turn.supervision_reason for index in self._last_sample_indices),

                    # ------------------------------- Batch Continuous Suffix -------------------------------
                    # continuous_suffix_tokens_values 保存每行共享前缀后的实际执行长度。
                    "continuous_suffix_tokens_values": tuple(
                        int(self.samples[index].continuous_suffix_token_count) for index in self._last_sample_indices),
                }
            )

        # 返回可 JSON 化的指标 dict。
        return metrics


def session_training_dataset_fingerprint(
        samples: Sequence[SessionTrainingSample],
        *,
        max_context_tokens: int,
        micro_batch_size: int,
        pad_token_id: int = 248_044,
        ignore_index: int = IGNORE_INDEX,
) -> str:
    """Stable decision dataset identity; batching belongs only to input_plan."""
    return hashlib.sha256(("guipilot-stable-decision-dataset-v1:"+
        _stable_decision_sample_fingerprint(samples)).encode()).hexdigest()


def session_training_sample_fingerprint(
        samples: Sequence[SessionTrainingSample],
        *,
        max_context_tokens: int,
        pad_token_id: int = 248_044,
        ignore_index: int = IGNORE_INDEX,
) -> str:
    """Stable decisions/targets, independent of every historical input plan."""
    return _stable_decision_sample_fingerprint(samples)


def _stable_recording_policy(value: str) -> object:
    try:
        payload = json.loads(value)
    except (TypeError, ValueError):
        return value
    if not isinstance(payload, dict):
        return payload
    return {key:item for key,item in payload.items() if key not in (
        'version','training_mode','history_visual_encoding','history_visual_alignment','compact_policy')}


def _raw_material_identity(root) -> dict[str, str | None]:
    result = {}
    for name in ('session.json','steps.jsonl','events.jsonl'):
        try:
            result[name] = hashlib.sha256((root/name).read_bytes()).hexdigest()
        except (OSError, AttributeError):
            result[name] = None
    return result


def _stable_decision_sample_fingerprint(samples: Sequence[SessionTrainingSample]) -> str:
    decisions = samples.decisions if isinstance(samples, LazySessionTrainingInputPlan) else samples
    digest = hashlib.sha256(b'guipilot-stable-decision-samples-v1')
    seen_roots = set()
    for sample in decisions:
        turn = sample.turn
        root = turn.session_dir.resolve(strict=False)
        if str(root) not in seen_roots:
            seen_roots.add(str(root))
            digest.update(json.dumps(_raw_material_identity(root),sort_keys=True).encode())
        payload = dict(root=str(root),session_id=turn.session_id,session_index=turn.session_index,
            sequence_index=turn.sequence_index,source_step=turn.source_step,target_step=turn.target_step,
            timestamp_ms=turn.timestamp_ms,decision_start_us=turn.decision_start_us,
            decision_end_us=turn.decision_end_us,source_observation_us=turn.source_observation_us,
            result_observation_us=turn.result_observation_us,raw_event_indices=turn.raw_input_event_indices,
            task=turn.task_text,task_id=turn.task_id,intent=turn.assistant_intent_text,
            supervision_mode=turn.training_mode.mode,supervision_source=turn.training_mode.source,
            action_token_ids=turn.action_token_ids,target_ids=sample.target_ids)
        if turn.prediction_window_ms is not None:
            payload.update(window=turn.window_id,assistant_prefix_ids=turn.assistant_prefix_ids,window_chain=turn.window_chain,
                           executed_ids=turn.executed_history_ids, supervise_think_open=turn.supervise_think_open)
        images = []
        for relative in (turn.current_frame_path,turn.result_frame_path):
            if not relative:
                continue
            path = (root/relative).resolve(strict=False)
            try:
                stat = path.stat()
                version = (int(stat.st_size),int(stat.st_mtime_ns))
            except OSError:
                version = (-1,-1)
            images.append((str(path),version))
        payload['images'] = images
        encoded = json.dumps(payload,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
        digest.update(len(encoded).to_bytes(8,'little'))
        digest.update(encoded)
    return digest.hexdigest()


def _tokenizer_ordered_data_identity(tokenizer: object) -> str:
    """Tokenizer semantics, excluding mutable batching padding/truncation state."""
    backend = getattr(tokenizer, 'backend_tokenizer', None)
    if backend is not None and callable(getattr(backend, 'to_str', None)):
        payload = json.loads(backend.to_str())
        payload.pop('padding', None)
        payload.pop('truncation', None)
    elif callable(getattr(tokenizer, 'get_vocab', None)):
        payload = dict(vocab=tokenizer.get_vocab(), special_tokens=getattr(tokenizer, 'special_tokens_map', {}))
    else:
        # Explicit small test/custom tokenizers have no serialized vocabulary.
        # Their actual target IDs are still bound below, never invented here.
        payload = dict(custom_tokenizer=f'{type(tokenizer).__module__}.{type(tokenizer).__qualname__}')
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def _ordered_turn_data_fingerprint(
        turns: Sequence[SessionTrainingTurn], targets: Sequence[tuple[int, ...]],
        selected: Sequence[bool], *, tokenizer_fingerprint: str, training_mode: str = JOINT,
) -> str:
    """Raw ordered supervision/history identity, before any input-plan compact.

    Every raw turn and its actual image *version* is bound, including turns
    which keyframe supervision never emits. No image pixels are read. N,
    history retention/compact, B and G are intentionally absent.
    """
    if not len(turns) == len(targets) == len(selected):
        raise ValueError('ordered data fingerprint streams have different lengths')
    digest = hashlib.sha256()

    def canonical(value):
        if isinstance(value, Mapping):
            return {str(key): canonical(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [canonical(item) for item in value]
        if isinstance(value, (set, frozenset)):
            return sorted((canonical(item) for item in value), key=repr)
        if isinstance(value, np.generic):
            return value.item()
        return value

    def update(payload):
        data = json.dumps(canonical(payload), sort_keys=True, ensure_ascii=False,
                          separators=(',', ':'), allow_nan=False).encode('utf-8')
        digest.update(len(data).to_bytes(8, 'little'))
        digest.update(data)

    update(dict(format='guipilot-ordered-supervised-data-v3', tokenizer=tokenizer_fingerprint,
                decision_contract=_stable_recording_policy(json.dumps(_turn_contract(
                    training_mode, turns[0].prediction_window_ms if turns else None))),
                raw_turns=len(turns), selected_samples=sum(selected)))
    for root in dict.fromkeys(turn.session_dir for turn in turns):
        update(dict(root=str(root.resolve(strict=False)),raw_material_identity=_raw_material_identity(root)))
    seen_paths: set[Path] = set()
    for turn, target, emits in zip(turns, targets, selected, strict=True):
        if turn.prediction_window_ms is not None:
            update(dict(window=turn.window_id,assistant_prefix_ids=turn.assistant_prefix_ids,
                        executed_ids=turn.executed_history_ids, supervise_think_open=turn.supervise_think_open))
        update(dict(session_dir=str(turn.session_dir.resolve(strict=False)), session_id=turn.session_id,
                    session_index=turn.session_index, sequence_index=turn.sequence_index,
                    source_step=turn.source_step, target_step=turn.target_step,
                    timestamp_ms=turn.timestamp_ms, sequence_position_ms=turn.sequence_position_ms, dt_ms=turn.dt_ms,
                    system_prompt=turn.system_prompt, task=turn.task_text, task_id=turn.task_id,
                    intent=turn.assistant_intent_text,
                    current_input=turn.current_input_state, target_input=turn.target_input_state,
                    action_space=turn.action_space, action_ids=turn.action_token_ids, target_ids=target,
                    loss_mode=turn.training_mode.mode, loss_enabled=turn.loss_enabled, emits_sample=emits,
                    keyframe=turn.supervision_keyframe, keyframe_reason=turn.supervision_reason,
                    raw_event_count=turn.raw_input_event_count, raw_event_types=turn.raw_input_event_types,
                    explicit_no_input=turn.explicit_no_input, dt_errors=turn.dt_quantization_errors_ms,
                    post_event_delay=turn.post_event_observation_delay_ms,
                    capture_policy=_stable_recording_policy(turn.recording_capture_policy),
                    current_frame=turn.current_frame_path, previous_frame=turn.previous_frame_path,
                    result_frame=turn.result_frame_path, source_us=turn.source_observation_us,
                    result_us=turn.result_observation_us, decision_start_us=turn.decision_start_us,
                    decision_end_us=turn.decision_end_us, source_event_gap_us=turn.source_event_gap_us,
                    event_indices=turn.raw_input_event_indices, annotation_step=turn.annotation_step,
                    current_image_tokens=turn.current_image_token_count))
        for relative in (turn.previous_frame_path, turn.current_frame_path, turn.result_frame_path):
            if not relative:
                continue
            path = (turn.session_dir/relative).resolve(strict=False)
            if path in seen_paths:
                continue
            seen_paths.add(path)
            try:
                stat = path.stat()
                version = (int(stat.st_size), int(stat.st_mtime_ns))
            except OSError:
                version = (-1, -1)
            update(dict(path=str(path), size=version[0], mtime_ns=version[1]))
    return digest.hexdigest()


def _session_training_fingerprints(
        samples: Sequence[SessionTrainingSample],
        *,
        max_context_tokens: int,
        micro_batch_size: int,
        pad_token_id: int = 248_044,
        ignore_index: int = IGNORE_INDEX,
) -> tuple[str, str]:
    """Hash both protocols in one traversal/stat pass, preserving v1 encoding."""

    # SHA-256 只在 cycler 初始化时计算一次，不进入逐 step 热路径。
    dataset_digest, sample_digest = hashlib.sha256(), hashlib.sha256()
    modes = {normalize_training_mode(sample.training_mode) for sample in samples}
    if len(modes) != 1:
        raise ValueError("fingerprints require exactly one model training_mode")
    contract_bytes = json.dumps(_turn_contract(next(iter(modes)),
        samples[0].turn.prediction_window_ms if samples else None), sort_keys=True).encode()
    dataset_digest.update(contract_bytes)
    sample_digest.update(contract_bytes)
    digests = (dataset_digest, sample_digest)

    def update_bytes(value: bytes) -> None:
        # 长度前缀消除字段拼接歧义，例如 ("ab", "c") 与 ("a", "bc") 不会碰撞。
        for digest in digests:
            digest.update(len(value).to_bytes(8, byteorder="little", signed=False))
            # Length then payload, exactly as the original dataset-v1 protocol.
            digest.update(value)

    def update_text(value: object) -> None:
        # 所有文本统一按 UTF-8 编码；None 使用独立标记，不能与空字符串混淆。
        update_bytes(b"<none>" if value is None else str(value).encode("utf-8"))

    def update_int(value: int) -> None:
        # 有符号 64 位足以覆盖 token id、step、时间戳和文件尺寸。
        encoded = int(value).to_bytes(8, byteorder="little", signed=True)
        for digest in digests:
            digest.update(encoded)

    def update_token_ids(values: Sequence[int]) -> None:
        # 先写长度，再逐 token 写固定宽度整数，避免构造大型中间字符串。
        update_int(len(values))

        # token 顺序直接影响模型输入语义，必须按原序逐项写入摘要。
        for value in values:
            update_int(int(value))

    def update_file_version(path: Path) -> None:
        # 路径之外再记录 size/mtime，替换同名截图时 resume 也会拒绝旧进度。
        resolved = path.resolve(strict=False)

        # 先写绝对规范路径，避免不同工作目录下相同相对路径产生假一致。
        update_text(resolved)

        # stat 读取文件版本元数据，不读取完整图片内容，避免初始化阶段重复扫描大文件。
        try:
            stat = resolved.stat()
        except OSError:
            # 测试构造的虚拟路径可以不存在；缺失状态本身仍是稳定指纹的一部分。
            update_int(-1)
            update_int(-1)
            return

        # st_size 捕获同路径文件长度变化。
        update_int(int(stat.st_size))

        # st_mtime_ns 捕获长度不变但内容被重新写入的常见情况。
        update_int(int(stat.st_mtime_ns))

    # 版本标记确保未来字段协议改变时不会与旧指纹偶然兼容。
    for digest, marker in zip(digests, ("guipilot-session-dataset-v1", "guipilot-session-samples-v1"), strict=True):
        encoded_marker = marker.encode('utf-8')
        digest.update(len(encoded_marker).to_bytes(8, byteorder='little', signed=False))
        digest.update(encoded_marker)

    # max_context_tokens 会改变 compact 位置和每个样本可复用的 prefix。
    update_int(max_context_tokens)

    # micro_batch_size 会改变同段样本分组和真实 epoch step 计划。
    dataset_digest.update(int(micro_batch_size).to_bytes(8, byteorder="little", signed=True))
    update_int(pad_token_id)
    update_int(ignore_index)

    # 样本总数先进入摘要，避免尾部样本删除后仅依赖字段拼接差异。
    update_int(len(samples))

    # seen_image_paths 避免相邻 history frame pair 对同一图片重复执行 stat。
    seen_image_paths: set[Path] = set()
    seen_history_node_ids: set[int] = set()

    # samples 按实际训练消费顺序遍历，任何重排都会得到不同摘要。
    for sample in samples:
        # 每个历史节点已在 append 时累计链摘要；这里精确绑定当前样本链尾且无需重扫历史。
        update_bytes(
            # 空历史使用独立常量，不能与任意真实 SHA-256 digest 混淆。
            b"<empty-history>"
            if sample.history_state is None
            else sample.history_state.content_fingerprint
        )

        # turn 保存当前监督 transition 的原始 session、时间、输入和标签语义。
        turn = sample.turn

        # session 路径和稳定 ID 共同区分不同录制来源。
        update_text(turn.session_dir.resolve(strict=False))
        update_text(turn.session_id)

        # sequence/session/source/target 下标绑定 transition 的全局顺序和原始位置。
        update_int(turn.sequence_index)
        update_int(turn.session_index)
        update_int(turn.source_step)
        update_int(-1 if turn.target_step is None else turn.target_step)

        # 时间戳、拼接位置和 dt 共同绑定动作时间语义。
        update_int(turn.timestamp_ms)
        update_int(turn.sequence_position_ms)
        update_int(turn.dt_ms)

        # task、可选 intention 和 action token 是当前监督目标的核心内容。
        update_text(turn.task_text)
        update_text(turn.assistant_intent_text)
        if turn.prediction_window_ms:
            update_int(int(turn.supervise_think_open))
        update_token_ids(turn.action_token_ids)

        # training mode 与 loss/keyframe 标记决定该 turn 是否及为何参与监督。
        update_text(turn.training_mode.mode)
        update_int(1 if turn.loss_enabled else 0)
        update_int(1 if turn.supervision_keyframe else 0)
        update_text(turn.supervision_reason)
        update_int(turn.raw_input_event_count)
        update_int(1 if turn.explicit_no_input else 0)
        update_int(len(turn.raw_input_event_types))
        for event_type in turn.raw_input_event_types:
            update_text(event_type)
        update_int(len(turn.dt_quantization_errors_ms))
        for error_ms in turn.dt_quantization_errors_ms:
            update_int(error_ms)
        update_int(-1 if turn.post_event_observation_delay_ms is None else turn.post_event_observation_delay_ms)
        update_text(turn.recording_capture_policy)

        # 前后帧路径和 native image token 数共同绑定视觉输入结构。
        update_text(turn.previous_frame_path)
        update_text(turn.current_frame_path)
        update_int(turn.current_image_token_count)

        # 样本自身 token 和连续分段边界决定 batch/KV 坐标，也必须严格一致。
        update_token_ids(sample.base_context_ids)
        if sample.intent_request:
            update_text(sample.intent_request.key)
            update_int(sample.summary_reserve)
            update_token_ids(sample.current_intent_ids)
        update_token_ids(sample.current_suffix_ids)
        update_token_ids(sample.target_ids)

        # 三个长度分别约束 committed prefix、当前 observation suffix 和完整私有 suffix。
        update_int(sample.continuous_prefix_token_count)
        update_int(sample.current_context_suffix_token_count)
        update_int(sample.continuous_suffix_token_count)

        # segment ID 和视觉历史槽位数参与 batch/KV cache 对齐。
        update_int(sample.continuous_segment_id)
        update_int(sample.history_frame_count)
        update_int(sample.history_frame_height)
        update_int(sample.history_frame_width)
        update_int(sample.current_image_token_id)

        # 同一路径只 stat 一次，避免相邻帧对重复触发文件系统查询。
        for relative_path in (turn.previous_frame_path, turn.current_frame_path, sample.current_image_path):
            # 所有图片路径都相对当前 turn 的 session 根目录解析。
            image_path = (turn.session_dir / relative_path).resolve(strict=False)

            # 已处理路径的版本元数据已经进入摘要，无需重复写入。
            if image_path in seen_image_paths:
                continue

            # 先登记再 stat，保持每个唯一文件只处理一次。
            seen_image_paths.add(image_path)
            update_file_version(image_path)

        # Keyframe supervision can retain visual history from buffer/excluded
        # turns that never become standalone samples.  Bind every unique linked
        # history node's real frame files without repeatedly walking shared
        # prefixes across adjacent samples.
        history_cursor = sample.history_state
        while history_cursor is not None and id(history_cursor) not in seen_history_node_ids:
            seen_history_node_ids.add(id(history_cursor))
            frame_pair = history_cursor.entry.frame_pair
            if frame_pair is not None:
                for relative_path in frame_pair:
                    if relative_path is None:
                        continue
                    image_path = (turn.session_dir / relative_path).resolve(
                        strict=False
                    )
                    if image_path not in seen_image_paths:
                        seen_image_paths.add(image_path)
                        update_file_version(image_path)
            history_cursor = history_cursor.previous

    # 十六进制摘要可直接写入 JSON checkpoint manifest 并用于字符串比较。
    return dataset_digest.hexdigest(), sample_digest.hexdigest()


def load_qwen_tokenizer_for_gui(model_path: str | Path, *,
        action_representation: str = GUI_TOKENS_V1) -> PreTrainedTokenizerBase:
    # Qwen tokenizer 来自 transformers，生产训练需要真实词表和特殊 token。
    try:
        # 延迟导入避免没有 transformers 的轻量测试环境导入失败。
        from transformers import AutoTokenizer
    # transformers 缺失时给出训练入口可读错误。
    except ImportError as exc:
        # 保留原始异常用于定位安装问题。
        raise RuntimeError("transformers is required to load the Qwen tokenizer") from exc

    # GUI 特殊 token 扩展逻辑放在模型 token 模块中。
    from guipilot.models.gui_tokens import extend_tokenizer_for_gui

    # local_files_only=True 保证训练只读取本地模型目录，不在运行时联网。
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)

    # 兼容扩表模型的 GUI 动作编号。意图使用原生词表。
    if normalize_action_representation(action_representation)==GUI_TOKENS_V1:
        extend_tokenizer_for_gui(tokenizer)
    else:
        # No add_tokens/add_special_tokens, vocabulary resize, or schema rows.
        # A native artifact must not silently reuse an extended saved tokenizer.
        vocabulary=tokenizer.get_vocab() if callable(getattr(tokenizer,"get_vocab",None)) else {}
        from guipilot.models.gui_tokens import GUI_ADDED_TOKENS, GUI_BASE_TOKEN_ID
        if any(int(vocabulary.get(text,-1))>=GUI_BASE_TOKEN_ID for text in GUI_ADDED_TOKENS):
            raise ValueError("native_text_v1 cannot load a tokenizer with registered added GUI words")
        if tuple(tokenizer.encode("<|vision_pad|>",add_special_tokens=False))!=(NATIVE_HISTORY_ANCHOR_ID,):
            raise ValueError("native history anchor differs from the original Qwen vision_pad vocabulary row")
        sample=encode_assistant_target(tokenizer,action_token_ids=(GUI_ACTION_STEP_BEGIN,))
        if not sample.token_ids:
            raise ValueError("native GUI protocol text has no native BPE encoding")

    # 返回扩展完成的 Transformers tokenizer。
    return tokenizer


class HistoryContextEntryKind(str, Enum):
    """流式历史上下文条目的语义类型。"""

    # TURN 是完整观察与已执行动作，原生窗口按真实子任务边界压缩。
    TURN = "turn"

    # TASK 保留 user 角色；意图摘要不改变原始 system 和当前父任务。
    TASK = "task"


@dataclass(frozen=True, slots=True)
class HistoryContextEntry:
    # ids 是该历史 turn 写入文本上下文的 token 序列。
    ids: tuple[int, ...]

    # Only the source supplies pixels. An explicit stop can close a turn
    # without a result picture; never invent one from a later run.
    frame_pair: tuple[str, str | None] | None = None

    # frame_index 是历史 observation/action 条目对应的 source_step；纯文本消息为 None。
    frame_index: int | None = None

    # force_keep=True 表示关键历史条目，历史帧抽样时必须保留并重置非关键计数。
    force_keep: bool = False

    # entry_kind 标记条目语义；枚举值定义了 task/turn 在压缩和抽样中的不同处理方式。
    entry_kind: HistoryContextEntryKind = HistoryContextEntryKind.TURN

    # task_text 记录该条历史属于哪个用户任务；压缩后需要把当前任务条目放回正确位置。
    task_text: str | None = None
    # Relative token offsets owned by this real image slot, not a reserved-ID
    # scan. Native text may contain the very same reserved ID in ordinary prose.
    visual_memory_positions: tuple[int, ...] = ()
    parent_id: str | None = None
    subtask_id: str | None = None
    intent: str | None = None
    frame_only: bool = False


def _frame_only_strip(tokenizer, older: Sequence[HistoryContextEntry],
                      available: int) -> list[HistoryContextEntry]:
    """One ordinary tool observation, one explicitly owned embedding per old frame."""
    if available <= 0 or not older:
        return []
    # Preserve the original observation grammar. Split at the one slot
    # structurally, never by scanning the rendered history for a token ID.
    prefix, pad, suffix = shared_conversation.history_observation_parts(
        tokenizer, action_representation=NATIVE_TEXT_V1)
    slots = min(TRAINING_SUBTASK_OLDER_FRAMES, available - len(prefix) - len(suffix))
    if slots <= 0:
        return []
    frames = [entry for entry in older if entry.frame_pair is not None][-slots:]
    result = []
    for i, entry in enumerate(frames):
        if entry.frame_index is None:
            raise ValueError("compact history frame is missing its index")
        left = prefix if i == 0 else ()
        right = suffix if i + 1 == len(frames) else ()
        result.append(replace(entry, ids=left + (pad,) + right,
                              visual_memory_positions=(len(left),), intent=None, frame_only=True))
    return result


def _window_intention_ids(tokenizer, turn, *, history=False) -> tuple[int, ...]:
    """Only the first supervised target contains the optional worked example."""
    text = subtask_prefix(getattr(turn, "assistant_intent_text", None), history=history)
    return encode_raw_text(tokenizer, text) if text else ()


def history_entry_from_completed_turn(
        tokenizer: PreTrainedTokenizerBase,
        turn: SessionTrainingTurn,
        *,
        include_visual_memory: bool,
        action_representation: str = GUI_TOKENS_V1,
        legacy_gui_wrappers: bool = False,
) -> HistoryContextEntry:
    """Archive a closed turn; an explicit stop never borrows the following run's image."""
    if not turn.result_frame_path and not getattr(turn, "archived_at_stop", False):
        raise ValueError("a completed history transition needs a real result picture")
    if include_visual_memory:
        # Only the first path supplies pixels. A missing stop picture stays
        # local to the old run, with no new image or cross-run dependency.
        pair = (turn.current_frame_path, turn.result_frame_path)
        left, pad, right = shared_conversation.history_observation_parts(
            tokenizer, action_representation=action_representation, legacy_gui_wrappers=legacy_gui_wrappers)
        observation = left + (pad,) + right
        memory_positions = (len(left),)
        index = turn.sequence_index if turn.prediction_window_ms else turn.source_step
    else:
        pair, index = None, None
        observation = ()
        memory_positions=()
    if (turn.prediction_window_ms and not turn.executed_history_ids
            and getattr(turn, "result_observation_us", None) != getattr(turn, "source_observation_us", -1)):
        raise ValueError("missing executed actions at the next observation boundary")
    intent = visible_intent(turn.assistant_intent_text)
    response = (_window_intention_ids(tokenizer, turn, history=True) + turn.executed_history_ids + message_end_ids(tokenizer)
                if turn.prediction_window_ms else
                assistant_target_ids(tokenizer, intent, turn.action_token_ids,
                                     action_representation=action_representation))
    return HistoryContextEntry(
        ids=observation + message_start_ids(tokenizer, "assistant") + response,
        frame_pair=pair, frame_index=index, force_keep=False,
        entry_kind=HistoryContextEntryKind.TURN, task_text=turn.task_text,
        parent_id=getattr(turn, "task_id", None),
        subtask_id=getattr(turn, "memory_subtask", getattr(turn, "subtask_id", None)),
        intent=intent or None,
        visual_memory_positions=memory_positions,
    )


@dataclass(frozen=True, slots=True)
class HistoryContextState:
    """不可变历史链节点；每个样本只持有当前链尾。"""

    # entry 是本节点新增的 task 或 observation/action 历史条目。
    # 节点不复制此前条目，完整历史通过 previous 逐级追溯。
    entry: HistoryContextEntry

    # previous 指向新增 entry 之前的历史状态，相邻样本因此共享绝大多数节点。
    # None 表示当前节点是本 session/compact 段的链首。
    previous: "HistoryContextState | None"

    # entry_count 是从当前 session/compact 段起累计的历史条目数。
    # 它使用“条目”坐标，不等同于 token 数或视觉槽位数。
    entry_count: int

    # token_count 是链上全部 entry.ids 的累计 token 数，供上下文预算 O(1) 读取。
    # token offset API 使用 [0, token_count] 作为合法局部坐标范围。
    token_count: int

    # visual_count 是链上带 frame_pair 的历史视觉槽位数。
    # 非视觉 task/turn 条目不会增加该计数。
    visual_count: int

    # content_fingerprint 是从链首到当前节点的累计 SHA-256，resume 指纹可 O(1) 绑定精确历史前缀。
    # 摘要包含 previous fingerprint 和当前 entry 全部语义字段，因此条目顺序变化也会改变结果。
    content_fingerprint: bytes


def append_history_context_state(
        state: HistoryContextState | None,
        entry: HistoryContextEntry,
) -> HistoryContextState:
    # ------------------------------- 读取旧链累计状态 -------------------------------
    # previous_entries 是追加前已有的历史条目数；空链从 0 开始。
    previous_entries = 0 if state is None else int(state.entry_count)

    # previous_tokens 是追加前已有的历史 token 数，作为新节点 token_count 的基数。
    previous_tokens = 0 if state is None else int(state.token_count)

    # previous_visual 是追加前已有的视觉槽位数，只有新 entry 带 frame_pair 时才会加 1。
    previous_visual = 0 if state is None else int(state.visual_count)

    # previous_fingerprint 绑定旧链内容；空链使用固定版本前缀。
    previous_fingerprint = b"" if state is None else state.content_fingerprint

    # ------------------------------- 累计当前条目指纹 -------------------------------
    # entry_hasher 只处理新增 entry，避免每次 append 重扫整条历史链。
    entry_hasher = hashlib.sha256()

    # 版本前缀隔离未来可能采用不同字段编码规则的 history state 协议。
    entry_hasher.update(b"guripilot-histoy-state-v1")

    # 先写入旧链摘要，使当前 digest 同时绑定全部历史内容和顺序。
    entry_hasher.update(previous_fingerprint)

    def update_text(value: object) -> None:
        # 长度前缀区分 None、空字符串和不同字段拼接方式。
        # None 使用专用字节串，不能与文本 "None" 或空字符串产生相同编码。
        encoded = b"<none>" if value is None else str(value).encode("utf-8")

        # 固定 8 字节小端长度作为字段边界，避免相邻可变长文本拼接歧义。
        entry_hasher.update(len(encoded).to_bytes(8, byteorder="little", signed=False))

        # 长度之后写入字段内容本身。
        entry_hasher.update(encoded)

    # entry 的全部语义字段进入累计摘要。
    # entry_kind 区分 task 和普通 turn，即使二者 token ids 恰好相同也不会得到相同摘要。
    update_text(entry.entry_kind.value)

    # ids 数量先进入摘要，用于明确后续 token_id 序列边界。
    entry_hasher.update(len(entry.ids).to_bytes(8, byteorder="little", signed=False))

    # 每个 token id 使用有符号 8 字节编码，保持不同整数序列一一对应。
    for token_id in entry.ids:
        # int() 统一 numpy/torch/Python 整数类型后再编码。
        entry_hasher.update(int(token_id).to_bytes(8, byteorder="little", signed=True))

    # task_text 包含 task 条目的自然语言内容；None 和显式空字符串必须可区分。
    update_text(entry.task_text)

    # force_keep 使用单字节布尔值，绑定常态抽样和 compact 保留优先级，不代表可以突破历史预算。
    entry_hasher.update((1 if entry.force_keep else 0).to_bytes(1, byteorder="little"))

    # frame_index=None 编码为 -1；真实帧序号按有符号 8 字节写入。
    entry_hasher.update(int(-1 if entry.frame_index is None else entry.frame_index).to_bytes(
        8, byteorder="little", signed=True))

    # frame_pair 缺失时连续写入两个 None 字段，保持与双路径结构相同的字段数量。
    if entry.frame_pair is None:
        # 第一个 None 对应 previous frame path。
        update_text(None)

        # 第二个 None 对应 current frame path。
        update_text(None)
    else:
        # Source A is the only encoded picture.
        update_text(entry.frame_pair[0])

        # Result B remains causal provenance and contributes to identity, not pixels.
        update_text(entry.frame_pair[1])

    # ------------------------------- 创建不可变新链尾 -------------------------------
    # 新节点只保存新增 entry、累计标量和累计摘要，不复制旧历史 tuple。
    return HistoryContextState(
        # 当前节点持有本次新增条目。
        entry=entry,

        # previous 复用旧链尾；相邻样本由此共享此前全部历史节点。
        previous=state,

        # 每次 append 固定增加一个历史条目。
        entry_count=previous_entries + 1,

        # token_count 增加当前 entry.ids 的长度。
        token_count=previous_tokens + len(entry.ids),

        # 只有带 frame_pair 的条目代表一个可加载视觉槽位。
        visual_count=previous_visual + (1 if entry.frame_pair is not None else 0),

        # digest() 固化“旧链摘要 + 当前条目”的新累计 SHA-256。
        content_fingerprint=entry_hasher.digest(),
    )


def history_context_state_from_entries(
        entries: Sequence[HistoryContextEntry],
) -> HistoryContextState | None:
    # ------------------------------- 按时间顺序重建链 -------------------------------
    # compact 事件才需要从保留条目重建新链；正常逐帧增长只调用一次 O(1) append。
    # state=None 表示重建前还没有链首节点。
    state: HistoryContextState | None = None

    # entries 必须按历史发生顺序遍历，最终 state 才会指向时间上最新的链尾。
    for entry in entries:
        # 每次 append 复用前一轮 state，并更新累计计数和 fingerprint。
        state = append_history_context_state(state, entry)

    # 空 entries 返回 None；非空时返回最后一个条目对应的链尾。
    return state


def history_context_entries(state: HistoryContextState | None) -> tuple[HistoryContextEntry, ...]:
    # ------------------------------- 展开完整历史条目 -------------------------------
    # 压缩和人工检查需要时间正序条目；生产逐 step batch 不调用该全量展开函数。
    # 链只能从尾部沿 previous 回溯，因此先按逆时间顺序收集。
    reversed_entries: list[HistoryContextEntry] = []

    # cursor 从调用方提供的当前链尾开始。
    cursor = state

    # previous=None 时已经到达链首之前，结束回溯。
    while cursor is not None:
        # 当前 entry 比下一轮 cursor.entry 更新，所以先进入 reversed_entries。
        reversed_entries.append(cursor.entry)

        # 沿 previous 移动到更早一个历史节点。
        cursor = cursor.previous

    # 反转后恢复链首到链尾的真实时间顺序。
    reversed_entries.reverse()

    # tuple 防止调用方修改展开结果；节点本身仍与原链共享 entry 对象。
    return tuple(reversed_entries)


def history_context_token_ids(state: HistoryContextState | None) -> tuple[int, ...]:
    # ------------------------------- 展开完整历史 token -------------------------------
    # 该函数只服务调试 context_ids；生产 batch 使用按 offset 提取函数。
    # 先按时间顺序展开 entry，再按每个 entry 内部顺序平铺 token ids。
    return tuple(
        # token_id 保持 entry.ids 内原始顺序。
        token_id
        # history_context_entries 会遍历整条链，因此本函数复杂度是 O(全部历史条目+token)。
        for entry in history_context_entries(state)
        for token_id in entry.ids
    )


def history_context_token_ids_from_offset(
        state: HistoryContextState | None,
        start_token_count: int,
) -> tuple[int, ...]:
    # ------------------------------- 校验 token 局部坐标 -------------------------------
    # start 是历史局部坐标，表示链首已有多少 token 被 committed cache 覆盖。
    start = int(start_token_count)

    # total 是当前链累计 token 数；空链的合法范围只有 [0, 0]。
    total = 0 if state is None else int(state.token_count)

    # start 必须落在闭区间 [0, total]，total 表示全部历史均已提交。
    if start < 0 or start > total:
        # 越界通常表示 reusable cache 元数据与当前样本历史链不匹配。
        raise ValueError(f"history token offset {start} is outside [0, {total}]")

    # 空链或 start==total 都没有尚未提交的 token。
    if state is None or start == total:
        # 返回空 tuple，避免进入下面至少需要一个节点的逻辑。
        return ()

    # ------------------------------- 从链尾定位 token 起点 -------------------------------
    # 从链尾向前只收集累计 token 终点超过 start 的节点；delta 路径复杂度与新增历史成正比。
    # reversed_nodes 当前按“新到旧”顺序保存命中的节点。
    reversed_nodes: list[HistoryContextState] = []

    # cursor 从最新链尾开始回溯。
    cursor: HistoryContextState | None = state

    # cursor.token_count<=start 表示该节点及更早历史已全部被 committed cache 覆盖。
    while cursor is not None and int(cursor.token_count) > start:
        # 当前节点至少包含一个位于 start 之后的 token，纳入增量范围。
        reversed_nodes.append(cursor)

        # 继续检查更早节点，直到找到 start 所在节点或 committed 边界。
        cursor = cursor.previous

    # 恢复为旧到新的时间顺序，便于直接拼接模型输入。
    reversed_nodes.reverse()

    # first_previous_tokens 用于把全局历史 offset 转成第一个保留 entry 内的局部 offset。
    # start<total 已保证 reversed_nodes 至少包含一个节点。
    first = reversed_nodes[0]

    # first.previous.token_count 是第一个保留 entry 之前累计的 token 数。
    first_previous_tokens = 0 if first.previous is None else int(first.previous.token_count)

    # first_offset 落在 first.entry.ids 内，可处理 committed 边界位于 entry 中间的情况。
    first_offset = start - first_previous_tokens

    # 第一个 entry 只保留局部 offset 之后的 token。
    output: list[int] = list(first.entry.ids[first_offset:])

    # 后续节点全部位于 committed 边界之后，因此完整追加其 entry.ids。
    for node in reversed_nodes[1:]:
        # extend 保持节点和节点内部的时间顺序。
        output.extend(node.entry.ids)

    # 返回不可变 token tuple，作为当前 suffix 需要新增计算的历史 token。
    return tuple(output)


def history_visual_entries_from_offset(
        state: HistoryContextState | None,
        start_visual_count: int,
) -> tuple[HistoryContextEntry, ...]:
    # ------------------------------- 校验视觉槽位坐标 -------------------------------
    # start 是全局历史视觉槽位起点；已提交槽位之前的节点无需再次扫描或加载图片。
    start = int(start_visual_count)

    # total 使用 visual_count 坐标，只统计带 frame_pair 的 entry，不等于 entry_count。
    total = 0 if state is None else int(state.visual_count)

    # start 必须落在闭区间 [0, total]，total 表示所有视觉槽位已在 prefix cache 中。
    if start < 0 or start > total:
        # 越界说明 cache 声称加载的视觉槽位数与当前历史链不一致。
        raise ValueError(f"history visual offset {start} is outside [0, {total}]")

    # 空链或所有视觉槽位均已提交时，不需要加载任何 history clip。
    if state is None or start == total:
        # 三方调用可用空 tuple 直接跳过图片解码。
        return ()

    # ------------------------------- 从链尾提取未提交视觉条目 -------------------------------
    # 从尾部回溯到 visual_count==start，期间只收集真正带帧对的条目。
    # reversed_entries 初始按新到旧顺序收集视觉 entry。
    reversed_entries: list[HistoryContextEntry] = []

    # cursor 从当前链尾开始，可能先经过不增加 visual_count 的 task 条目。
    cursor: HistoryContextState | None = state

    # visual_count<=start 时，当前节点及更早视觉槽位都已被 committed prefix 覆盖。
    while cursor is not None and int(cursor.visual_count) > start:
        # 只有带 frame_pair 的节点才对应一个需要编码的视觉 history slot。
        if cursor.entry.frame_pair is not None:
            # Source indices preserve provenance; sequence positions are handled by the backbone.
            if cursor.entry.frame_index is None:
                # frame_pair 与 frame_index 不完整会造成 clips 和索引错位，必须直接失败。
                raise ValueError("visual history entry must include frame_index")

            # 当前视觉条目位于 start 之后，先按逆时间顺序收集。
            reversed_entries.append(cursor.entry)

        # 无论当前节点是否含视觉帧，都要继续沿 previous 向前移动。
        cursor = cursor.previous

    # 恢复为旧到新的时间顺序，使 frame clips、frame_indices 与 token 序列一致。
    reversed_entries.reverse()

    # 返回尚未被 prefix cache 覆盖的视觉 entry，不复制图片数据。
    return tuple(reversed_entries)




def inspect_session_training_sequence(session_dirs: Sequence[str | Path], *,
                                      prediction_window_ms: int | None = None) -> SessionTrainingSummary:
    # 先校验 session 目录，确保每个目录都有 session.json 和 steps.jsonl。
    dirs = validate_session_dirs(session_dirs)
    # _load_turns 把多个 session 的相邻 step 转换成拼接长序列 turn。
    turns, boundaries = (load_turns(dirs) if prediction_window_ms is None
                         else load_window_turns(dirs, prediction_window_ms))
    # included 统计参与 loss 的 turn 数。
    included = sum(1 for turn in turns if turn.loss_enabled)
    # excluded 统计只进入上下文但不参与 loss 的 turn 数。
    excluded = len(turns) - included
    # keyframes 统计 keyframe 策略可监督的边界数。
    keyframes = sum(1 for turn in turns if turn.supervision_keyframe)
    # included_keyframes 统计 keyframe 中未被训练有效性排除的数量。
    included_keyframes = sum(1 for turn in turns if turn.loss_enabled and turn.supervision_keyframe)
    # total_duration_ms 使用最后一个 session boundary 的结束时间。
    total_duration_ms = boundaries[-1].end_ms if boundaries else 0
    # 返回摘要对象，供 GUI 训练页展示 session 拼接进度。
    return SessionTrainingSummary(
        session_dirs=dirs,
        session_boundaries=boundaries,
        turn_count=len(turns),
        included_turn_count=included,
        excluded_turn_count=excluded,
        total_duration_ms=total_duration_ms,
        keyframe_turn_count=keyframes,
        keyframe_included_turn_count=included_keyframes,
    )


def inspect_session_training_sample_markers(sample: SessionTrainingSample) -> tuple[SessionTrainingTokenMarker, ...]:
    # context_len 用于把拼接后的 token 位置分成 context/target 两段。
    context_len = len(sample.context_ids)
    # token_ids 是完整训练输入序列，等于 context + target。
    token_ids = tuple(sample.context_ids) + tuple(sample.target_ids)
    # markers 收集可读特殊 token 位置，供测试和人工检查序列结构。
    markers: list[SessionTrainingTokenMarker] = []
    # 遍历完整 token 序列，寻找已知特殊 token。
    for position, token_id in enumerate(token_ids):
        # name 为 None 表示普通文本或 action 数值 token，不作为 marker 输出。
        name = SEQUENCE_MARKER_NAMES.get(int(token_id))
        # 普通 token 跳过。
        if name is None:
            # 继续扫描后续 token。
            continue
        # 记录特殊 token 的位置、所属段和可读名称。
        markers.append(
            SessionTrainingTokenMarker(
                position=position,
                section="context" if position < context_len else "target",
                token_id=int(token_id),
                name=name,
            )
        )
    # 返回不可变 marker 列表，便于测试断言。
    return tuple(markers)


def build_session_training_cycler(
        session_dirs: Sequence[str | Path],
        *,
        tokenizer: PreTrainedTokenizerBase,
        config: SessionTrainingBuildConfig = SessionTrainingBuildConfig(),
        limit: int | None = None,
        micro_batch_size: int = 1,
) -> SessionTrainingBatchCycler:
    # 先从 session 原始数据构造训练样本。
    samples = build_session_training_samples(
        session_dirs,
        tokenizer=tokenizer,
        config=config,
        limit=limit,
    )
    # 再把样本序列包装成按 step 取 batch 的 cycler。
    cycler = SessionTrainingBatchCycler.from_samples(
        samples,
        max_context_tokens=config.max_context_tokens,
        micro_batch_size=micro_batch_size,
        context_budget_kind=config.context_budget_kind,
        train_start_tokens=config.train_start_tokens,
        supervision_scope=config.supervision_scope,
        loss_weighting=config.loss_weighting,
        action_protocol=config.action_protocol,
        training_mode=config.training_mode,
    )
    return cycler


def build_session_training_samples(
        session_dirs: Sequence[str | Path],
        *,
        tokenizer: PreTrainedTokenizerBase,
        config: SessionTrainingBuildConfig = SessionTrainingBuildConfig(),
        limit: int | None = None,
        epoch: int = 0,
) -> Sequence[SessionTrainingSample]:
    config.validate()
    if config.action_protocol is not None:
        validate_action_protocol_for_schema(config.action_protocol, GuiTokenSchema())
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive when provided")
    if tokenizer is None:
        raise ValueError("tokenizer is required")
    dirs = validate_session_dirs(session_dirs)
    if config.prediction_window_ms is not None:
        from guipilot.window_actions import validate_window_tokenizer
        validate_window_tokenizer(tokenizer)
        turns, _ = load_window_turns(dirs, config.prediction_window_ms, action_protocol=config.action_protocol,
                                    training_mode=config.training_mode, epoch=epoch)
    else:
        turns, _ = load_turns(dirs, action_protocol=config.action_protocol, training_mode=config.training_mode)
    if config.supervision_scope==MOUSE_COORDINATES_ONLY and config.action_representation==GUI_TOKENS_V1:
        for prompt in {turn.system_prompt for turn in turns}:
            budget=validate_coordinate_system_prompt_budget(tokenizer,prompt,config.action_protocol)
            if budget["system_token_count"]>=config.max_history_prefix_tokens:
                raise ValueError("coordinate system prompt uses "
                    f"{budget['system_token_count']} tokens before the task, but max_history_prefix_tokens="
                    f"{config.max_history_prefix_tokens}; increase the history-prefix budget before training")
    if limit is not None:
        turns = turns[:limit]
    if not turns:
        raise ValueError("selected sessions contain no closed causal decision spans")
    encodings=(tuple(encode_assistant_target(tokenizer,action_token_ids=turn.action_token_ids,
        intention_text=turn.assistant_intent_text) for turn in turns)
        if config.action_representation==NATIVE_TEXT_V1 and config.prediction_window_ms is None else None)
    targets = (tuple(_window_intention_ids(tokenizer, turn) + turn.action_token_ids
                     + (QWEN_IM_END_TOKEN_ID,) for turn in turns)
        if config.prediction_window_ms else
        tuple(encoding.token_ids for encoding in encodings) if encodings is not None else
        tuple(assistant_target_ids(tokenizer, turn.assistant_intent_text, turn.action_token_ids) for turn in turns))
    program_separator = tuple(shared_conversation.encode_raw_text(tokenizer, "\n"))
    selected = tuple(turn.loss_enabled for turn in turns)
    identity = _ordered_turn_data_fingerprint(
        turns, targets, selected, tokenizer_fingerprint=_tokenizer_ordered_data_identity(tokenizer),
        training_mode=config.training_mode)
    samples: list[SessionTrainingSample] = []
    history: HistoryContextState | None = None
    previous: SessionTrainingTurn | None = None
    active_session: tuple[int, int] | None = None
    active_task: tuple[str, str] | None = None
    segment = -1
    base: tuple[int, ...] = ()
    for turn_index,(turn, target, emits) in enumerate(zip(turns, targets, selected, strict=True)):
        if active_session != turn.history_key:
            history, previous, active_task = None, None, None
            active_session = turn.history_key
            segment += 1
            base = tuple(shared_conversation.system_message_ids(tokenizer, turn.system_prompt))
        if previous is not None:
            # The result picture is observable now, never in the previous
            # sample's own input. Archive one whole completed decision.
            closed_us = previous.decision_end_us if previous.archived_at_stop else previous.result_observation_us
            if closed_us is None or closed_us > turn.source_observation_us:
                raise ValueError("completed transition result would leak a future picture")
            history = append_history_context_state(
                history, history_entry_from_completed_turn(
                    tokenizer, previous, include_visual_memory=True, action_representation=config.action_representation))
        if active_task != (turn.task_id, turn.task_text):
            history = append_history_context_state(history, task_history_entry(tokenizer, turn.task_text,
                action_representation=config.action_representation))
            active_task = (turn.task_id, turn.task_text)
        if emits:
            observation = current_observation_content_ids(turn.current_image_token_count)
            # Already scheduled events are user-supplied decoder context, not
            # targets. No separator, EOS or role boundary before continuation.
            current = (tool_response_message_ids(tokenizer, observation)
                       + message_start_ids(tokenizer, "assistant") + turn.assistant_prefix_ids)
            prefix = len(base) + (0 if history is None else history.token_count)
            # No Compact or stage-specific visual selection at dataset construction.
            # These are disposable inputs planned lazily for the consuming cursor.
            samples.append(SessionTrainingSample(
                turn=turn, base_context_ids=base, history_state=history,
                current_suffix_ids=current, target_ids=target,
                continuous_prefix_token_count=prefix,
                current_context_suffix_token_count=len(current),
                continuous_suffix_token_count=len(current) + len(target),
                current_image_path=turn.current_frame_path, continuous_segment_id=segment,
                history_frame_height=config.history_frame_height, history_frame_width=config.history_frame_width,
                ordered_data_fingerprint=identity, program_separator_token_ids=program_separator,
                training_mode=config.training_mode, uncropped_history_state=history,
                has_uncropped_history_metadata=True,action_representation=config.action_representation,
                coordinate_target_positions=(
                    tuple(i + len(target) - len(turn.action_token_ids) - 1 for i in turn.window_coordinate_positions)
                    if config.prediction_window_ms else () if encodings is None
                    else encodings[turn_index].coordinate_positions)))
        previous = turn
    if not samples:
        if all(turn.training_mode.source == "context_only" for turn in turns):
            raise ValueError("所有可用操作组都已静默，没有监督样本。请恢复部分操作组的监督，或接续录制正常操作。")
        raise ValueError("selected sessions contain no effective decision samples")
    return LazySessionTrainingInputPlan(tuple(samples), config, tokenizer=tokenizer,
        epoch_source=(dirs, tokenizer, limit) if config.prediction_window_ms and epoch == 0 else None)


def build_session_training_batch(
        samples: Sequence[SessionTrainingSample],
        *,
        max_context_tokens: int,
        context_budget_kind: str = LEGACY_TOTAL_CONTEXT_BUDGET,
        shared_prefix_token_count: int,
        shared_prefix_history_count: int,
        ignore_index: int = IGNORE_INDEX,
        pad_token_id: int = 248_044,
        loaded_history_start: int | None = None,
        loaded_prefix_token_count: int | None = None,
        continuous_segment_id: int,
        train_start_tokens: bool = True,
        token_loss_policy: TokenLossPolicy | None = None,
        supervision_scope: str | None = None,
) -> GuiTextPairBatch:
    # ------------------------------- 校验 batch 输入 -------------------------------
    # 至少需要一个样本才能形成 batch。
    if not samples:
        # 空 batch 没有任何可训练 token。
        raise ValueError("samples cannot be empty")
    scope=resolve_supervision_scope(supervision_scope,train_start_tokens=train_start_tokens)
    train_start_tokens=train_start_tokens_for_scope(scope)
    if token_loss_policy is not None and (
            not isinstance(token_loss_policy, TokenLossPolicy)
            or token_loss_policy.train_start_tokens != train_start_tokens
            or token_loss_policy.supervision_scope != scope
            or token_loss_policy.mask_policy != loss_mask_policy_for_scope(scope)):
        raise ValueError("batch token loss policy does not match its loss mask")

    decisions = samples
    branches = tuple(_training_branches(samples, scope))
    samples, sources, policies = zip(*branches)
    dual = -1 in policies

    # ------------------------------- 解析 continuous cache 坐标 -------------------------------
    # prefix_len 由生产流 segment 元数据提供，避免在这里逐 token 推导。
    prefix_len = int(shared_prefix_token_count)

    # prefix_history_count 同样由生产流 segment 元数据提供。
    prefix_history_count = int(shared_prefix_history_count)

    # loaded_prefix_token_count 为 None 时构造完整 replay batch；非 None 时从已提交 prefix 后构造 delta/suffix。
    loaded_prefix_token_count = 0 if loaded_prefix_token_count is None else int(loaded_prefix_token_count)

    # ------------------------------- 初始化逐样本打包容器 -------------------------------
    # packed_inputs 保存每个样本实际送入模型的 token 序列；delta 路径不包含已提交 prefix。
    packed_inputs: list[list[int]] = []

    # packed_labels 保存每个样本实际送入模型的 loss mask 后标签序列。
    packed_labels: list[list[int]] = []

    # full_context_lengths 保存完整坐标系下的 context 长度，用于 continuous metadata。
    full_context_lengths: list[int] = []

    # local_context_lengths 保存实际 input_ids 中、target 之前的上下文长度。
    local_context_lengths: list[int] = []

    # ------------------------------- 构造每行本地 token 与 labels -------------------------------
    # 逐样本打包 input_ids 和 labels。
    for sample in samples:
        # full_context_len 只通过组件长度求和，不展开完整 context_ids。
        if sample.summary_reserve:
            raise RuntimeError("历史意图摘要尚未生成，不能把规划占位长度送入模型")
        full_context_len = session_sample_context_token_count(sample)

        # 完整样本长度用于校验 max_context_tokens，即使当前实际只构造 delta/suffix。
        full_input_len = full_context_len + len(sample.target_ids)

        # 单样本长度不能超过训练配置的最大上下文长度。
        if context_budget_kind not in CONTEXT_BUDGET_KINDS:
            raise ValueError(f'unsupported context budget kind: {context_budget_kind}')
        if (context_budget_kind == HISTORY_PREFIX_BUDGET
                and int(sample.continuous_prefix_token_count) > max_context_tokens):
            raise ValueError('sample history prefix exceeds max_history_prefix_tokens')
        if context_budget_kind == LEGACY_TOTAL_CONTEXT_BUDGET and full_input_len > max_context_tokens:
            # 超长说明截断逻辑或配置有问题，不能静默裁剪 target。
            raise ValueError(f"packed input length {full_input_len} exceeds max_context_tokens {max_context_tokens}")

        # local_context_ids 从 loaded_prefix_token_count 后开始，避免重复展开已提交到 KV cache 的长前缀。
        local_context_ids = session_sample_context_ids_from_offset(sample, loaded_prefix_token_count)

        # input_ids 是本次实际模型输入：[local_context, target]。
        input_ids = tuple(local_context_ids) + tuple(sample.target_ids)

        # labels 的本地 context 部分全部忽略，不参与 loss。
        labels = [ignore_index] * len(local_context_ids)

        # Loss policy affects labels only: target_ids remain in input_ids so
        # subsequent DT/action/text positions see the identical true prefix.
        labels.extend(session_training_target_labels(
            sample, train_start_tokens=train_start_tokens, ignore_index=ignore_index,supervision_scope=scope))

        # 保存当前样本 input_ids。
        packed_inputs.append(list(input_ids))

        # 保存当前样本 labels。
        packed_labels.append(labels)

        # 记录完整 context 长度。
        full_context_lengths.append(full_context_len)

        # 记录实际输入中的 context 长度。
        local_context_lengths.append(len(local_context_ids))

    # ------------------------------- 右侧 padding 到统一序列长度 -------------------------------
    # max_len 是 batch 内最长序列长度，用于右侧 padding。
    max_len = max(len(row) for row in packed_inputs)

    # batch_input_ids 保存 padding 后 [B, T] token。
    batch_input_ids: list[list[int]] = []

    # batch_labels 保存 padding 后 [B, T] labels。
    batch_labels: list[list[int]] = []

    # batch_attention 保存 padding 后 [B, T] attention mask。
    batch_attention: list[list[int]] = []

    # 对每个样本右侧 padding 到 max_len。
    for input_ids, labels in zip(packed_inputs, packed_labels, strict=True):
        # pad_count 是当前样本需要补齐的 token 数。
        pad_count = max_len - len(input_ids)

        # input_ids 右侧使用 pad_token_id。
        batch_input_ids.append(input_ids + [pad_token_id] * pad_count)

        # labels 右侧 padding 全部 ignore，不参与 loss。
        batch_labels.append(labels + [ignore_index] * pad_count)

        # attention mask 中真实 token 为 1，padding 为 0。
        batch_attention.append([1] * len(input_ids) + [0] * pad_count)

    # ------------------------------- 转换文本 batch 张量 -------------------------------
    # tensor_input_ids: [B, T] long。
    tensor_input_ids = torch.tensor(batch_input_ids, dtype=torch.long)

    # tensor_labels: [B, T] long，ignore_index 位置不参与 loss。
    tensor_labels = torch.tensor(batch_labels, dtype=torch.long)
    history_memory_mask = None
    if samples[0].action_representation==NATIVE_TEXT_V1:
        history_memory_mask=torch.zeros_like(tensor_input_ids,dtype=torch.bool)
        for row,sample in enumerate(samples):
            for position in session_sample_history_memory_positions(sample,start_token_count=loaded_prefix_token_count):
                history_memory_mask[row,position]=True
        if torch.any(tensor_input_ids[history_memory_mask]!=NATIVE_HISTORY_ANCHOR_ID):
            raise ValueError("native history slot does not contain its original reserved anchor")

    # attention_mask: [B, T] long，padding 位置为 0。
    attention_mask = torch.tensor(batch_attention, dtype=torch.long)
    loss_weights = None
    if token_loss_policy is not None:
        loss_weights = torch.tensor([
            [0.0 if token == ignore_index else token_loss_policy.weight_for_token(int(token))
             for token in row] for row in batch_labels], dtype=torch.float32)
    elif 1 in policies:
        loss_weights = (tensor_labels != ignore_index).float()
        for row, mode in enumerate(policies):
            if mode == 1:
                loss_weights[row, local_context_lengths[row]] = 4.0

    # ------------------------------- 构造历史视觉增量 -------------------------------
    # loaded_history_start 标记整个 batch 从哪个共享历史 slot 开始实际加载视觉张量。
    loaded_history_start = normalize_loaded_history_start_count(samples, loaded_history_start)

    # history_clips: [B, M_tail, 6, H/2, W/2] or None.
    history_clips, frame_indices = build_history_batch_tensors(
        samples,
        loaded_history_start=loaded_history_start,
    )

    # ------------------------------- 构造当前 Qwen 原生视觉输入 -------------------------------
    # pixel_values/image_grid_thw/mm_token_type_ids 描述当前 Qwen native 帧。
    if dual:
        # Decode a photograph once. The rotary layout is still per physical
        # row; only the projection inputs are compacted.
        primary = [i for i, mode in enumerate(policies) if mode >= 0]
        pixel_values, grid, mm = build_current_image_batch_tensors(decisions, tensor_input_ids[primary])
        image_grid_thw = grid[list(sources)]
        mm_token_type_ids = mm[list(sources)]
    else:
        pixel_values, image_grid_thw, mm_token_type_ids = build_current_image_batch_tensors(samples, tensor_input_ids)

    # ------------------------------- 汇总统一训练 batch -------------------------------
    # 返回完整 GuiTextPairBatch，训练循环会根据 continuous 字段切分 prefix/suffix。
    return GuiTextPairBatch(
        # ------------------------------- 文本 token 张量 -------------------------------
        # input_ids 是实际送入 Qwen 的本地序列；delta 路径下不包含已提交 prefix。
        input_ids=tensor_input_ids,
        # labels 与 input_ids 对齐，context/pad 位置使用 ignore_index。
        labels=tensor_labels,
        loss_weights=loss_weights,
        suppress_think_rows=tuple(mode < 0 for mode in policies) if dual else (),
        vision_sources=sources if dual else (),
        # attention_mask 标记真实 token 和右侧 padding。
        attention_mask=attention_mask,
        # context_lengths 是当前 input_ids 中 target 之前的本地 context 长度。
        context_lengths=tuple(local_context_lengths),
        # Physical target lengths include fixed starts even when their labels
        # are ignored; supervised counts must come from the loss mask.
        target_lengths=tuple(len(sample.target_ids) for sample in samples),
        # target_chunk_starts 当前生产路径不切分 target，统一从 0 开始。
        target_chunk_starts=tuple(0 for _sample in samples),

        # ------------------------------- 历史视觉 memory 输入 -------------------------------
        # Single-source C6 history; already-loaded prefix slots are omitted.
        history_clips=history_clips,
        history_memory_mask=history_memory_mask,
        # frame_indices 与 history_clips 的 history slot 对齐。
        frame_indices=frame_indices,

        # ------------------------------- 当前 Qwen 原生视觉输入 -------------------------------
        # pixel_values 是当前帧的 Qwen native vision 输入。
        pixel_values=pixel_values,
        # image_grid_thw 描述当前帧视觉 token 网格。
        image_grid_thw=image_grid_thw,
        # mm_token_type_ids 与 input_ids 对齐，用于区分文本和多模态 token。
        mm_token_type_ids=mm_token_type_ids,

        # ------------------------------- continuous cache token 元数据 -------------------------------
        # continuous_prefix_lengths 使用完整 context 坐标，表示可复用的共享 token prefix。
        continuous_prefix_lengths=tuple(prefix_len for _sample in samples),
        # continuous_suffix_lengths 使用完整 context 坐标，表示 prefix 之后需要本轮处理的 token 数。
        continuous_suffix_lengths=tuple(
            full_context_len - prefix_len + len(sample.target_ids)
            for sample, full_context_len in zip(samples, full_context_lengths, strict=True)
        ),
        # current_context_suffix_lengths 表示当前 observation + assistant start 的上下文尾段长度。
        current_context_suffix_lengths=tuple(
            full_context_len - prefix_len for full_context_len in full_context_lengths),

        # ------------------------------- continuous cache 历史视觉元数据 -------------------------------
        # continuous_prefix_history_lengths 是共享 prefix 中已经包含的历史视觉 slot 数。
        continuous_prefix_history_lengths=tuple(prefix_history_count for _sample in samples),
        # continuous_suffix_history_lengths 是 prefix 后本轮仍需处理的历史视觉 slot 数。
        continuous_suffix_history_lengths=tuple(
            sample.history_frame_count - prefix_history_count for sample in samples),
        # loaded_history_start_lengths 是本轮实际从哪个历史 slot 开始加载 history_clips。
        loaded_history_start_lengths=tuple(loaded_history_start for _sample in samples),

        # continuous_segment_ids 同时编码 compact/session 段和 epoch generation，跨轮次不能复用旧 cache。
        continuous_segment_ids=tuple(int(continuous_segment_id) for _sample in samples),

        # ------------------------------- safe commit 边界 -------------------------------
        # continuous_safe_commit_lengths 表示本 step 后最多可提交进 reusable prefix 的 token 边界。
        continuous_safe_commit_lengths=tuple(sample.continuous_prefix_token_count for sample in samples),
        # continuous_safe_commit_history_lengths 是 safe commit 边界对应的历史视觉 slot 数。
        continuous_safe_commit_history_lengths=tuple(sample.history_frame_count for sample in samples),
    )


def _session_history_prefix_ids(sample: SessionTrainingSample, start: int) -> tuple[int, ...]:
    if sample.summary_reserve:
        raise RuntimeError("历史意图摘要尚未生成，不能重放未完成的历史")
    end=int(sample.continuous_prefix_token_count)
    if not 0<=start<=end:
        raise ValueError("history replay offset exceeds the safe prefix")
    base=len(sample.base_context_ids)
    if start<base:
        return tuple(sample.base_context_ids[start:])+history_context_token_ids(sample.history_state)
    return history_context_token_ids_from_offset(sample.history_state,start-base)


def session_sample_history_memory_positions(sample: SessionTrainingSample, *,
        start_token_count: int = 0, end_token_count: int | None = None) -> tuple[int, ...]:
    """Explicit slot offsets relative to the requested local token slice.

    Walk only retained history metadata. Text containing the same reserved
    vocabulary row does not acquire ownership of a visual embedding.
    """
    end=session_sample_context_token_count(sample) if end_token_count is None else int(end_token_count)
    if not 0<=start_token_count<=end<=session_sample_context_token_count(sample):
        raise ValueError("history memory slice exceeds its context")
    positions=[]
    base=len(sample.base_context_ids)
    cursor=sample.history_state
    while cursor is not None:
        entry_start=base+cursor.token_count-len(cursor.entry.ids)
        if entry_start+len(cursor.entry.ids)<=start_token_count:
            break
        offsets=cursor.entry.visual_memory_positions
        if cursor.entry.frame_pair is not None and not offsets:
            if sample.action_representation==NATIVE_TEXT_V1:
                raise ValueError("native history image is missing its explicit anchor position")
            offsets=tuple(i for i,token in enumerate(cursor.entry.ids) if token==GUI_FRAME_MEMORY_PAD_ID)
        for offset in offsets:
            if type(offset) is not int or not 0<=offset<len(cursor.entry.ids):
                raise ValueError("history anchor offset is outside its entry")
            absolute=entry_start+offset
            if start_token_count<=absolute<end:
                positions.append(absolute-start_token_count)
        cursor=cursor.previous
    return tuple(sorted(positions))


def _build_session_history_replay_view(sample: SessionTrainingSample, *, start_tokens: int,
        start_history: int, segment_id: int, weighted: bool) -> GuiTextPairBatch | None:
    end=int(sample.continuous_prefix_token_count)
    history=int(sample.history_frame_count)
    if not 0<=start_history<=history:
        raise ValueError("history replay slot offset exceeds the safe prefix")
    tokens=_session_history_prefix_ids(sample,start_tokens)
    if len(tokens)!=end-start_tokens:
        raise ValueError("history replay token length differs from its safe boundary")
    if sample.current_image_token_id in tokens:
        raise ValueError("history replay cannot include native current-image tokens")
    history_delta=history-start_history
    positions=session_sample_history_memory_positions(sample,start_token_count=start_tokens,end_token_count=end)
    if len(positions)!=history_delta:
        raise ValueError("history replay token/slot offsets do not describe the same boundary")
    if not tokens:
        return None
    # Only genuine retained historical A images may be decoded here. This
    # never calls build_current_image_batch_tensors or reads current native B.
    clips,indices=build_history_batch_tensors((sample,),loaded_history_start=start_history)
    ids=cast(torch.LongTensor,torch.tensor((tokens,),dtype=torch.long))
    memory_mask=None
    if sample.action_representation==NATIVE_TEXT_V1:
        memory_mask=torch.zeros_like(ids,dtype=torch.bool)
        memory_mask[0,list(positions)]=True
        if torch.any(ids[memory_mask]!=NATIVE_HISTORY_ANCHOR_ID):
            raise ValueError("native replay slot is not its reserved history anchor")
    length=len(tokens)
    return GuiTextPairBatch(input_ids=ids,labels=cast(torch.LongTensor,torch.full_like(ids,IGNORE_INDEX)),
        attention_mask=cast(torch.LongTensor,torch.ones_like(ids)),context_lengths=(length,),target_lengths=(0,),
        target_chunk_starts=(0,),history_clips=clips,frame_indices=indices,history_memory_mask=memory_mask,pixel_values=None,image_grid_thw=None,
        mm_token_type_ids=cast(torch.IntTensor,torch.zeros_like(ids,dtype=torch.int32)),
        continuous_prefix_lengths=(start_tokens,),continuous_suffix_lengths=(length,),
        current_context_suffix_lengths=(length,),continuous_prefix_history_lengths=(start_history,),
        continuous_suffix_history_lengths=(history_delta,),continuous_safe_commit_lengths=(end,),
        continuous_safe_commit_history_lengths=(history,),loaded_history_start_lengths=(start_history,),
        continuous_segment_ids=(segment_id,),loss_weights=torch.zeros_like(ids,dtype=torch.float32) if weighted else None)


def session_sample_context_token_count(sample: SessionTrainingSample) -> int:
    # context 长度按 base/history/current suffix 组件求和，避免构造完整 context_ids tuple。
    return (
            len(sample.base_context_ids)
            + sample.history_token_count
            + len(sample.current_suffix_ids)
    )


def session_sample_context_ids_from_offset(sample: SessionTrainingSample, start_token_count: int) -> tuple[int, ...]:
    # start_token_count 是完整 context 坐标系下已由 committed KV cache 覆盖的 token 数。
    start = int(start_token_count)

    # 起点不能为负。
    if start < 0:
        raise ValueError("start_token_count cannot be negative")

    # 三段长度来自累计元数据，不展开历史节点。
    base_len = len(sample.base_context_ids)
    history_len = sample.history_token_count
    suffix_len = len(sample.current_suffix_ids)
    total = base_len + history_len + suffix_len

    # 起点最多等于 context 末尾。
    if start > total:
        raise ValueError(f"start_token_count {start} exceeds context length {total}")

    # start 落在 base 内时保留 base 尾部、完整历史和 current suffix。
    if start < base_len:
        return (
                tuple(sample.base_context_ids[start:])
                + history_context_token_ids(sample.history_state)
                + tuple(sample.current_suffix_ids)
        )

    # start 落在历史内时只回溯 committed prefix 之后的链节点。
    history_start = start - base_len
    if history_start < history_len:
        return (
                history_context_token_ids_from_offset(sample.history_state, history_start)
                + tuple(sample.current_suffix_ids)
        )

    # start 已越过历史时，只切 current suffix。
    suffix_start = history_start - history_len
    return tuple(sample.current_suffix_ids[suffix_start:])


def streaming_shared_continuous_prefix_metadata(samples: Sequence[SessionTrainingSample]) -> tuple[int, int]:
    # 生产流必须至少有一个样本。
    if not samples:
        # 空序列没有可复用 prefix。
        raise ValueError("samples cannot be empty")

    # first 是当前 batch 的流式起点，后续样本必须和它处在同一个稳定前缀段。
    first = samples[0]

    # segment_id 标记 compact/session 分段；同一 batch 不允许跨段。
    segment_id = int(first.continuous_segment_id)

    # session_dir 用于阻止不同录制轨迹共享 continuous prefix。
    session_dir = first.turn.session_dir

    # 逐样本只检查流式段元数据，不展开 context_ids 做全量 token 比较。
    for sample in samples:
        # 段不同说明中间发生了 compact 或 session 切换，必须拆 batch。
        if int(sample.continuous_segment_id) != segment_id:
            raise ValueError("production continuous batch cannot cross compact/session segment")

        # 不同 session 不能共享同一个 continuous prefix。
        if sample.turn.session_dir != session_dir:
            raise ValueError("production continuous batch samples must come from the same session trajectory")

    # 共享 token prefix 就是 batch 首样本的 safe prefix；后续样本由流式构造保证在它之后继续增长。
    prefix_len = int(first.continuous_prefix_token_count)

    # 共享历史视觉前缀是首样本 prefix 中已经包含的全部 history slot。
    prefix_history_count = first.history_frame_count

    # 返回无需重扫推导的共享前缀元数据。
    return prefix_len, prefix_history_count


def normalize_loaded_history_start_count(
        samples: Sequence[SessionTrainingSample],
        loaded_history_start: int | None,
) -> int:
    # 未指定时，每个样本都从第 0 个历史 slot 开始加载。
    start = 0 if loaded_history_start is None else int(loaded_history_start)

    # 起点不能为负。
    if start < 0:
        # 负起点会造成 Python 反向切片，必须禁止。
        raise ValueError("loaded_history_start cannot be negative")

    # 逐样本校验同一个共享起点范围。
    for sample in samples:
        # 起点最多等于历史 slot 数，表示不再加载任何历史视觉。
        if start > sample.history_frame_count:
            # 超出 slot 数说明 cache/loaded history 计数和样本不一致。
            raise ValueError(
                "loaded history start exceeds available history slots: "
                f"start={start} slots={sample.history_frame_count}"
            )
    # 生产 continuous batch 内所有样本共用一个 history cache 起点。
    return start




def supervision_keyframe_for_transition(
        *,
        current_input_state: Mapping[str, Any],
        target_input_state: Mapping[str, Any],
        semantic_keyframe_reason: str,
) -> tuple[bool, str]:
    # reasons 收集当前 transition 作为 keyframe 的原因。
    reasons: list[str] = []

    # current_keys 是当前 step 按下的键集合。
    current_keys = input_state_set(current_input_state, "keys_down")

    # target_keys 是下一 step 按下的键集合。
    target_keys = input_state_set(target_input_state, "keys_down")

    # current_buttons 是当前 step 鼠标按键集合。
    current_buttons = input_state_set(current_input_state, "mouse_buttons_down")

    # target_buttons 是下一 step 鼠标按键集合。
    target_buttons = input_state_set(target_input_state, "mouse_buttons_down")

    # target 新增的键表示 key press 边界。
    if target_keys - current_keys:
        # 记录按键按下事件。
        reasons.append("key_press")

    # current 中消失的键表示 key release 边界。
    if current_keys - target_keys:
        # 记录按键释放事件。
        reasons.append("key_release")

    # target 新增的鼠标按键表示 mouse press 边界。
    if target_buttons - current_buttons:
        # 记录鼠标按下事件。
        reasons.append("mouse_press")

    # current 中消失的鼠标按键表示 mouse release 边界。
    if current_buttons - target_buttons:
        # 记录鼠标释放事件。
        reasons.append("mouse_release")

    # held_buttons 是 current/target 两端都保持按下的按钮；只有这种状态才属于按住后的拖拽过程。
    held_buttons = current_buttons & target_buttons

    if held_buttons:
        # current_cursor/target_cursor 分别描述拖拽 transition 两端的鼠标坐标。
        current_cursor = current_input_state.get("cursor")
        target_cursor = target_input_state.get("cursor")

        # 两端 cursor 都合法且 x/y 发生变化时，当前帧是必须监督的拖拽轨迹帧。
        if (
                isinstance(current_cursor, Mapping)
                and isinstance(target_cursor, Mapping)
                and (
                int(current_cursor["x"]) != int(target_cursor["x"])
                or int(current_cursor["y"]) != int(target_cursor["y"])
        )
        ):
            # mouse_drag 与 press/release 分开记录，便于统计拖拽轨迹监督覆盖率。
            reasons.append("mouse_drag")

    # wheel_delta 是 target snapshot 记录的 current->target 区间瞬时滚轮动作，非零时必须监督。
    target_wheel_delta = target_input_state.get("wheel_delta", {})
    if isinstance(target_wheel_delta, Mapping) and (
            int(target_wheel_delta.get("dx", 0)) != 0
            or int(target_wheel_delta.get("dy", 0)) != 0
    ):
        # 纯滚轮没有键鼠按压边缘，必须单独标记，否则 keyframes 策略会漏掉该动作。
        reasons.append("wheel")

    # 人工语义边界也可以把当前 transition 提升为 keyframe。
    if semantic_keyframe_reason:
        # 追加语义边界原因，例如 frame_intent/task_boundary。
        reasons.append(semantic_keyframe_reason)

    # 没有任何边界原因时，当前 transition 是 buffer 帧。
    if not reasons:
        # 返回 False，并标记为 buffer，表示可进入历史但默认不监督。
        return False, "buffer"

    # 返回 True 和拼接后的边界原因。
    return True, "+".join(reasons)


def input_state_set(input_state: Mapping[str, Any], field: str) -> frozenset[str]:
    # raw_values 是 input_state 中的 keys_down 或 mouse_buttons_down。
    raw_values = input_state.get(field, ())
    # 字符串虽然是 Sequence，但这里应视为坏类型并返回空集合。
    if not isinstance(raw_values, Sequence) or isinstance(raw_values, (str, bytes)):
        # 非序列字段不能可靠解析成输入集合。
        return frozenset()
    # 将所有输入值转换为字符串，保证集合比较稳定。
    return frozenset(str(value) for value in raw_values)


def semantic_keyframe_reason(session: Mapping[str, Any], step_index: int) -> str:
    # reasons 收集人工语义层面的 keyframe 原因。
    reasons: list[str] = []

    # frame_override 检查当前帧是否有单帧意图覆盖。
    frame_override = frame_intent_override_for_step(session, step_index)

    # 非空单帧意图表示当前帧是人工指定语义边界。
    if frame_override is not None and str(frame_override.get("text", "")).strip():
        # 标记单帧意图边界。
        reasons.append("frame_intent")

    # task segment 起止边界也需要保留为 keyframe。
    if step_is_segment_boundary(session.get("task_segments", ()), step_index):
        # 标记任务段边界。
        reasons.append("task_boundary")

    # 返回 + 拼接结果；空字符串表示没有语义边界。
    return "+".join(reasons)


def step_is_segment_boundary(segments: Any, step_index: int) -> bool:
    # segments 必须是序列，非序列直接视为无边界。
    if not isinstance(segments, Sequence):
        # 返回 False 表示当前 step 不是该类边界。
        return False
    # index 是当前 step 下标。
    index = int(step_index)
    # 遍历所有 segment，检查当前 step 是否在任一段起止边界。
    for segment in segments:
        # segment 必须是 Mapping 才能读取 start/end。
        if not isinstance(segment, Mapping):
            # 跳过坏 segment。
            continue
        # start 是段起始 step。
        start = int(segment.get("start_step", 0))
        # raw_end 是段结束 step，通常为右开边界。
        raw_end = segment.get("end_step", None)
        # 没有 end 的段无法判断边界。
        if raw_end is None:
            # 跳过不完整段。
            continue
        # end 是段右开边界。
        end = int(raw_end)
        # 当前 step 等于 start 或 end-1 时视为语义边界。
        if index == start or index == max(start, end - 1):
            # 命中任一段边界即可返回 True。
            return True
    # 没有命中任何段边界。
    return False


def resolve_training_mode(session: Mapping[str, Any], step_index: int) -> TrainingMode:
    # index 是当前 step 的整数下标。
    index = int(step_index)
    # frame_training_overrides 优先级高于 training_segments。
    overrides = session.get("frame_training_overrides", {})
    # override 只在 overrides 是 Mapping 时按字符串 step 查询。
    override = overrides.get(str(index)) if isinstance(overrides, Mapping) else None
    # 单帧覆盖存在时直接返回该模式。
    if isinstance(override, Mapping):
        # frame_override 可以精确控制单帧是否参与 loss。
        return TrainingMode(
            mode=validate_training_mode(str(override.get("mode", "include"))),
            source="frame_override",
            reason=str(override.get("reason", "")),
            notes=str(override.get("notes", "")),
        )
    # segment 规则从后往前检查，保证后写入的标注覆盖先前标注。
    for segment in reversed(tuple(session.get("training_segments", ()))):
        # segment 必须是 Mapping 才能读取训练有效性字段。
        if not isinstance(segment, Mapping):
            # 跳过坏 segment，继续检查更早的 segment。
            continue
        # start 是训练有效性段的左闭边界。
        start = int(segment.get("start_step", 0))
        # end 是训练有效性段的右开边界。
        end = int(segment.get("end_step", 0))
        # 当前 step 落入该段时，使用该段配置。
        if start <= index < end:
            # 返回 segment 级训练模式，source 用于日志解释标注来源。
            return TrainingMode(
                mode=validate_training_mode(str(segment.get("mode", "include"))),
                source="segment",
                reason=str(segment.get("reason", "")),
                notes=str(segment.get("notes", "")),
            )
    # 没有 frame override 或 segment 命中时，默认参与 loss。
    return TrainingMode(mode="include", source="default")


def resolve_task_text(session: Mapping[str, Any], step_index: int) -> str:
    # task_segments 决定当前 step 所属 user task。
    segment = segment_for_step(session.get("task_segments", ()), step_index)

    # 没有 task segment 时返回空任务文本。
    if segment is None:
        # 原生格式只保留 user 消息边界，不补写任务内容。
        return ""

    # user_instruction 是当前模型需要执行的用户任务。
    return str(segment.get("user_instruction", "")).strip()


def resolve_system_prompt(session: Mapping[str, Any]) -> str:
    """读取录制页写入的会话级系统提示词，不提供训练默认值。"""

    # session metadata 保存 session_id、录制配置和唯一 system_prompt。
    session_metadata = session.get("session")

    # 缺少规范 session object 时无法确定训练上下文来源。
    if not isinstance(session_metadata, Mapping):
        raise ValueError("recording session metadata must be an object")

    # system_prompt 必须由录制页显式设置；旧会话需要先续录覆盖或补齐元数据。
    system_prompt = session_metadata.get("system_prompt")

    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError(
            "recording session is missing a non-empty session.system_prompt; "
            "set it from the recorder page before training"
        )

    return system_prompt


def resolve_assistant_intent_text(session: Mapping[str, Any], step_index: int) -> str | None:
    # 原始帧的意图覆盖；长任务在按段构造训练样本时另行投影。
    override = frame_intent_override_for_step(session, step_index)

    # 存在覆盖时，根据 mode 决定显式置空或使用覆盖文本。
    if override is not None:
        # mode=empty 表示人工明确不提供意图正文。
        return "" if override.get("mode") == "empty" else str(override.get("text", "")).strip()

    # 没有单帧覆盖时返回 None，target 仅含动作。
    return None


def _turns_in_recording_span(
        *, session: Mapping[str, Any], root: Path, session_index: int,
        segment_index: int, prompt: str, sequence_offset: int, sequence_ms: int,
        training_mode: str, steps: Sequence[Mapping[str, Any]], events: Sequence[Mapping[str, Any]],
        times: Sequence[int], available_times: Sequence[int], event_times: Sequence[int],
        recorded_stop_us: int | None,
) -> list[SessionTrainingTurn]:
    """Only this segment's pictures, action state and events are visible here."""
    if not steps:
        return []
    stop_us = (times[-1] if recorded_stop_us is None else
               action_stop_exclusive_us(recorded_stop_us, event_times[-1] if event_times else None))
    local_turns: list[SessionTrainingTurn] = []
    candidates: dict[int, dict[str, Any]] = {}

    def candidate(timestamp: int, frame: int, reason: str, *, hard: bool = False,
                  annotation: int | None = None) -> None:
        if frame < 0 or timestamp >= stop_us or is_terminal(steps[frame]):
            return
        item = candidates.setdefault(timestamp, dict(time=timestamp, frame=frame,
            annotation=frame, hard=False, reasons=[]))
        item["frame"] = min(item["frame"], frame)
        item["hard"] = item["hard"] or hard
        item["reasons"].append(reason)
        if annotation is not None:
            item["annotation"] = annotation

    previous_state = steps[0]["input_state"]
    started = False
    for event, timestamp in zip(events, event_times, strict=True):
        state = event["input_state"]
        edge = (
            input_state_set(previous_state, "keys_down") != input_state_set(state, "keys_down")
            or input_state_set(previous_state, "mouse_buttons_down") != input_state_set(state, "mouse_buttons_down"))
        focus = previous_state.get("focus") != state.get("focus")
        wheel = state.get("wheel_delta", {})
        impulse = bool(wheel.get("dx") or wheel.get("dy"))
        motion = (event.get("event_type") in ("mouse_move", "mouse_drag")
                  or state.get("cursor") != previous_state.get("cursor"))
        if (not started or edge or focus or impulse or motion) and times:
            frame = bisect_left(times, timestamp) - 1
            while frame >= 0 and available_times[frame] >= timestamp:
                frame -= 1
            if frame >= 0 and timestamp < stop_us:
                candidate(timestamp, frame, "input_edge" if edge else "focus" if focus else
                          "wheel" if impulse else "pointer_motion" if motion else "first_input",
                          hard=focus)
                started = True
        previous_state = state

    previous_policy = None
    for index, step in enumerate(steps):
        step_id = int(step["step_index"])
        task_segment = segment_for_step(session.get("task_segments", ()), step_id)
        policy = ("" if task_segment is None else task_segment.get("task_id", ""),
                  resolve_task_text(session, step_id), resolve_training_mode(session, step_id).mode,
                  step["input_state"].get("focus"))
        intent = frame_intent_override_for_step(session, step_id)
        changed = previous_policy is not None and policy != previous_policy
        # An event-owned frame at a task boundary is not an additional
        # observation-only action. The event itself starts the new task.
        is_edge_frame = (step.get("input_observation") or {}).get("strategy") == "event_primary"
        if (intent is not None or changed) and not is_edge_frame:
            candidate(available_times[index], index, "annotation_boundary", hard=True, annotation=index)
        previous_policy = policy

    ordered = sorted(candidates.values(), key=lambda item: item["time"])
    if ordered:
        current = ordered[0]
        # A sealed stop closes the action without a final picture.
        final_index = len(steps) - 1 if recorded_stop_us is None or is_terminal(steps[-1]) else None
        terminal = dict(time=stop_us, frame=final_index, hard=True)
        for following in [*ordered[1:], terminal]:
            start_us, end_us = int(current["time"]), int(following["time"])
            lo, hi = bisect_left(event_times, start_us), bisect_left(event_times, end_us)
            interval = events[lo:hi]
            source_index, result_index = current["frame"], following["frame"]
            result_us = times[result_index] if result_index is not None else None
            if result_index is None:
                closed = bool(interval) and end_us > start_us
            else:
                closed = (result_index > source_index and end_us > start_us
                          and (not interval or result_us > event_times[hi-1]))
            if not closed:
                if following["hard"]:
                    LOG.warning("未闭合决策已省略 | session=%s | start_us=%d | end_us=%d | events=%d",
                                root, start_us, end_us, len(interval))
                    current = following
                # A physical edge with no intervening observed result stays
                # inside the response, preserving its down/up ordering.
                continue
            source = steps[source_index]
            result = steps[result_index] if result_index is not None else None
            annotation = steps[int(current["annotation"])]
            annotation_id = int(annotation["step_index"])
            initial_position = bisect_left(event_times, start_us) - 1
            initial_state = events[initial_position]["input_state"] if initial_position >= 0 else source["input_state"]
            action_space = resolve_action_space(session)
            if interval:
                action_ids, errors = input_event_sequence_action_token_ids(
                    interval, current_input_state=initial_state,
                    source_timestamp_ms=int(source["timestamp_ms"]), source_timestamp_us=times[source_index],
                    end_timestamp_us=end_us, action_space=action_space)
                effective_start = event_times[lo]
            else:
                # Only an explicit semantic boundary can create this hold;
                # arbitrary late/periodic screenshots never create samples.
                persistent = dict(initial_state)
                persistent["wheel_delta"] = {"dx": 0, "dy": 0}
                duration = max(1, int(round((end_us - start_us) / 1000)))
                action_ids = input_state_target_action_token_ids(
                    persistent, current_input_state=persistent, dt_ms=duration, action_space=action_space)
                errors = (quantized_action_dt_ms(duration) - duration,)
                effective_start = start_us
            mode = resolve_training_mode(session, annotation_id)
            if mode.source == "default" and any(event.get("context_only", False) for event in interval):
                mode = TrainingMode("exclude", "context_only", "静默录制")
            task_segment = segment_for_step(session.get("task_segments", ()), annotation_id)
            if (not bool(initial_state.get("focus", {}).get("focused", True))
                    or any(not bool(event["input_state"].get("focus", {}).get("focused", True))
                           for event in interval)):
                mode = TrainingMode("exclude", "focus", "source_not_focused")
            turn = SessionTrainingTurn(
                sequence_index=sequence_offset + len(local_turns), session_index=session_index,
                recording_segment_index=segment_index,
                session_dir=root, session_id=session_id(session), system_prompt=prompt,
                source_step=int(source["step_index"]), target_step=int(result["step_index"]) if result else None,
                timestamp_ms=int(source["timestamp_ms"]),
                sequence_position_ms=sequence_ms + int(source["timestamp_ms"]),
                dt_ms=max(1, int(round((end_us-effective_start)/1000))),
                task_text=resolve_task_text(session, annotation_id),
                assistant_intent_text=resolve_assistant_intent_text(session, annotation_id),
                current_input_state=initial_state,
                target_input_state=(result or interval[-1])["input_state"],
                action_space=action_space, action_token_ids=action_ids, training_mode=mode,
                current_frame_path=str(source["frame"]["path"]),
                previous_frame_path=(local_turns[-1].current_frame_path if local_turns
                                     else str(source["frame"]["path"])),
                result_frame_path=str(result["frame"]["path"]) if result else None,
                current_image_token_count=current_image_token_count(source["frame"]),
                supervision_keyframe=True, supervision_reason="+".join(current["reasons"]),
                raw_input_event_count=len(interval),
                raw_input_event_types=tuple(str(event["event_type"]) for event in interval),
                raw_input_event_indices=tuple(int(event["event_index"]) for event in interval),
                explicit_no_input=not bool(interval), dt_quantization_errors_ms=tuple(errors),
                source_observation_us=times[source_index], result_observation_us=result_us,
                decision_start_us=effective_start, decision_end_us=end_us,
                source_event_gap_us=effective_start-times[source_index], annotation_step=annotation_id,
                task_id="" if task_segment is None else str(task_segment.get("task_id", "")),
                post_event_observation_delay_ms=(None if result_us is None else
                    int(round((result_us-event_times[hi-1])/1000)) if interval else 0),
                recording_capture_policy=json.dumps(current_sample_contract(training_mode), sort_keys=True))
            local_turns.append(turn)
            current = following
    return local_turns


def load_window_turns(session_dirs: tuple[Path, ...], window_ms: int, *,
                      action_protocol=None, training_mode: str = JOINT, epoch: int = 0
                      ) -> tuple[tuple[SessionTrainingTurn, ...], tuple[SessionBoundary, ...]]:
    """Build one decision per cluster of input edges, never per elapsed tick."""
    from guipilot.window_samples import build_window_samples

    validate_prediction_window(window_ms)
    policy = json.dumps(current_sample_contract(training_mode, window_ms), sort_keys=True)
    turns, boundaries = [], []
    base_ms = 0
    for session_index, root in enumerate(session_dirs):
        session = load_recording_session(root)
        prompt = resolve_system_prompt(session)
        rows = build_window_samples(session, root, window_ms=window_ms, epoch=epoch)
        origin = rows[0].observation_us if rows else 0
        stop = rows[-1].target_end_us if rows else origin
        chain = -1
        prev = None
        active_subtask = None
        for row in rows:
            if not row.keep_in_context:
                prev = None
                continue
            if not row.image_path or not row.target_ids or row.target_ids[-1] != QWEN_IM_END_TOKEN_ID:
                raise ValueError(f"窗口 {row.window_id} 缺少有效画面或动作结束符")
            if not prev or row.history_break:
                chain += 1
            elif row.continued_history:
                # The old run ends at its own stop; the new picture is not
                # a result image of the old action, even with a shared history.
                turns[-1] = replace(turns[-1], executed_history_ids=prev.executed_history_ids,
                                    archived_at_stop=True)
            else:
                turns[-1] = replace(turns[-1], target_step=row.source_step,
                                    result_frame_path=row.image_path, result_observation_us=row.observation_us,
                                    executed_history_ids=prev.executed_history_ids)
            # 仅实际出现的公开意图切换历史目标，静默和仅推导沿用原目标。
            # 不把尚未生成的正文传入历史；每个父任务与新历史各有独立起点。
            if (not prev or row.history_break or row.parent_task_id != prev.parent_task_id
                    or row.parent_task_id is None):
                active_subtask = row.parent_task_id
            if row.parent_task_id is not None and visible_intent(row.subtask_intent):
                active_subtask = row.task_id
            turns.append(SessionTrainingTurn(
                sequence_index=len(turns), session_index=session_index, session_dir=root,
                session_id=session_id(session), system_prompt=prompt, source_step=row.source_step,
                target_step=None, timestamp_ms=row.observation_us//1000,
                sequence_position_ms=base_ms+(row.observation_us-origin)//1000, dt_ms=row.duration_ms,
                task_text=row.task_text, task_id=row.parent_task_id or row.task_id,
                subtask_id=row.task_id if row.parent_task_id is not None else None,
                history_subtask_id=active_subtask,
                assistant_intent_text=row.subtask_intent,
                supervise_think_open=row.supervise_think_open,
                current_input_state=row.initial_state, target_input_state=row.final_state,
                action_space=row.action_space, action_token_ids=tuple(row.target_ids[:-1]),
                training_mode=(TrainingMode("exclude", "context_only", "静默录制") if row.context_only
                               else TrainingMode("include", "prediction_window")),
                current_frame_path=row.image_path, previous_frame_path=row.image_path,
                current_image_token_count=current_image_token_count(
                    dict(width=row.image_width, height=row.image_height)),
                supervision_reason="edge_group", raw_input_event_count=len(row.target_events),
                explicit_no_input=not row.target_changes, recording_capture_policy=policy,
                source_observation_us=row.observation_us, decision_start_us=row.target_start_us,
                decision_end_us=row.target_end_us, annotation_step=row.annotation_step,
                recording_segment_index=row.recording_segment_index, prediction_window_ms=window_ms,
                window_chain=chain, window_id=row.window_id, assistant_prefix_ids=row.prefix_ids,
                window_coordinate_positions=tuple(i for i, flag in enumerate(row.coordinate_mask) if flag)))
            prev = row
        end_ms = base_ms + max(0, (stop-origin)//1000)
        valid = sum(row.loss_enabled for row in rows)
        silent = sum(row.context_only for row in rows)
        LOG.info("事件触发 | session=%s | 合并=%d ms | 总组数=%d | 监督=%d | 静默=%d | 跳过=%d | 历史起点=%d",
                 root, window_ms, len(rows), valid, silent, len(rows)-valid-silent, chain + 1)
        for i, row in enumerate(rows):
            if row.history_break and row.keep_in_context and row.history_reason not in ("会话开始", "录制段指定重置"):
                LOG.warning("训练历史重新开始 | 组=%d | 原因=%s", i+1, row.history_reason)
        boundaries.append(SessionBoundary(session_index=session_index, session_dir=root,
            session_id=session_id(session), start_ms=base_ms, end_ms=end_ms,
            step_count=len(rows), transition_count=valid))
        base_ms = end_ms
    return tuple(turns), tuple(boundaries)



def load_turns(
        session_dirs: tuple[Path, ...],
        *, action_protocol: ActionProtocol | Mapping[str, Any] | None = None,
        training_mode: str = ACTION_ONLY,
        raw_task_labels: bool = False,
        _review_steps: tuple[Mapping[str, Any], ...] | None = None,
) -> tuple[tuple[SessionTrainingTurn, ...], tuple[SessionBoundary, ...]]:
    """Derive closed decisions from real events and already available pictures.

    Keyboard, mouse button, pointer and wheel edges can begin decisions. Edges
    without an intervening result picture share one response, never a fake
    duplicate result. Hard annotation/focus boundaries cannot be merged away.
    """
    training_mode = normalize_training_mode(training_mode)
    if _review_steps is not None and (len(session_dirs) != 1 or not raw_task_labels):
        raise ValueError("A review snapshot must belong to one recording")
    turns: list[SessionTrainingTurn] = []
    boundaries: list[SessionBoundary] = []
    sequence_ms = 0
    for session_index, root in enumerate(session_dirs):
        session = load_recording_session(root)
        prompt = resolve_system_prompt(session)
        steps = _review_steps if _review_steps is not None else tuple(iter_recording_steps(root))
        validate_task_coverage(session["task_segments"], len(steps))
        events = tuple(iter_recording_input_events(root, recording_session=session))
        times = tuple(recording_observation_timestamp_us(step) for step in steps)
        available_times = tuple(recording_observation_available_timestamp_us(step) for step in steps)
        event_times = tuple(recording_input_event_timestamp_us(event) for event in events)
        if any(a > b for a, b in zip(times, times[1:])) or any(a > b for a, b in zip(event_times, event_times[1:])):
            raise ValueError("recording clocks must be ordered")
        local_turns: list[SessionTrainingTurn] = []
        used_events: set[int] = set()
        spans = recording_spans(session, steps, event_times)
        history_index = 0
        for segment_index, span in enumerate(spans):
            # 空段不补成动作，也不因有输入而重置；显式重置即使没有决策也须保留。
            if span.history_break:
                history_index = segment_index
            pictures = slice(span.start_step, span.end_step)
            inputs = slice(span.start_event, span.end_event)
            batch = _turns_in_recording_span(
                session=session, root=root, session_index=session_index, segment_index=segment_index,
                prompt=prompt, sequence_offset=len(turns) + len(local_turns), sequence_ms=sequence_ms,
                training_mode=training_mode, steps=steps[pictures], events=events[inputs],
                times=times[pictures], available_times=available_times[pictures],
                event_times=event_times[inputs], recorded_stop_us=span.end_us,
            )
            if history_index != segment_index and batch:
                if local_turns and local_turns[-1].history_key == (session_index, history_index):
                    local_turns[-1] = replace(local_turns[-1], archived_at_stop=True)
                    batch = [replace(t, linked_history_index=history_index) for t in batch]
                else:
                    history_index = segment_index
            local_turns.extend(batch)
            for turn in batch:
                used_events.update(turn.raw_input_event_indices)
        omitted = len(events) - len(used_events)
        if omitted:
            LOG.warning("无有效前图或段内结束依据的事件未用于监督 | session=%s | omitted=%d", root, omitted)
        if not raw_task_labels and any(t.get("is_parent") for t in session["task_segments"]):
            # The single-decision training path must not treat a child answer as
            # another user instruction. Raw annotation keeps the source labels.
            roles = session_task_roles(session)
            emitted = set()
            for i, turn in enumerate(local_turns):
                role = roles[turn.task_id]
                if role.parent_id is not None:
                    intent = role.take_intention(emitted, supervised=turn.loss_enabled)
                    local_turns[i] = replace(turn, task_id=role.parent_id, task_text=role.instruction,
                                             assistant_intent_text=intent or turn.assistant_intent_text)
        turns.extend(local_turns)
        last_stop = max((span.end_us or 0 for span in spans), default=0)
        duration_ms = max(0, int((max(times[-1], last_stop) - times[0])/1000)) if times else 0
        boundaries.append(SessionBoundary(
            session_index=session_index, session_dir=root, session_id=session_id(session),
            start_ms=sequence_ms, end_ms=sequence_ms + duration_ms, step_count=len(steps),
            transition_count=len(local_turns), omitted_event_count=omitted))
        sequence_ms += duration_ms
    return tuple(turns), tuple(boundaries)


def validate_session_dirs(session_dirs: Sequence[str | Path]) -> tuple[Path, ...]:
    # 至少需要一个 session 目录才能构造训练数据。
    if not session_dirs:
        # 空目录列表通常来自 GUI 未选择数据。
        raise ValueError("session_dirs cannot be empty")

    # 统一转换为 Path，后续文件检查不再处理 str。
    output = tuple(Path(path) for path in session_dirs)

    # 逐个目录检查必要录制文件。
    for path in output:
        # session 目录本身必须存在。
        if not path.exists():
            # 直接指出缺失目录。
            raise FileNotFoundError(f"session directory does not exist: {path}")

        # session.json 保存任务、意图和训练有效性标注。
        if not (path / "session.json").exists():
            # 缺 session.json 无法解析标注和元数据。
            raise FileNotFoundError(f"session directory missing session.json: {path}")

        # steps.jsonl 保存逐帧输入状态和图像路径。
        if not (path / "steps.jsonl").exists():
            # 缺 steps.jsonl 无法形成 current->target transition。
            raise FileNotFoundError(f"session directory missing steps.jsonl: {path}")

    # 返回标准化后的目录 tuple。
    return output


def segment_for_step(segments: Any, step_index: int) -> dict[str, Any] | None:
    # segments 必须是序列，非序列表示没有可用段标注。
    if not isinstance(segments, Sequence):
        # 返回 None 表示当前 step 没有匹配 segment。
        return None
    # 按写入顺序查找包含 step_index 的 segment。
    for segment in segments:
        # segment 必须是 Mapping 才能读取 start/end。
        if not isinstance(segment, Mapping):
            # 跳过坏 segment。
            continue
        # start 是左闭边界。
        start = int(segment.get("start_step", 0))
        # raw_end 是右开边界，缺失时无法匹配。
        raw_end = segment.get("end_step", None)
        # 没有 end_step 的段视为无效。
        if raw_end is None:
            # 继续检查后续段。
            continue
        # 当前 step 落入 [start, end) 时命中。
        if start <= int(step_index) < int(raw_end):
            # 返回普通 dict，避免后续修改影响原 session payload。
            return dict(segment)
    # 没有匹配任何 segment。
    return None


def frame_intent_override_for_step(session: Mapping[str, Any], step_index: int) -> dict[str, Any] | None:
    # frame_intent_overrides 保存按 step 精确覆盖的意图标注。
    overrides = session.get("frame_intent_overrides", {})

    # 覆盖表必须是 Mapping。
    if not isinstance(overrides, Mapping):
        # 类型错误时视为没有覆盖。
        return None

    # 覆盖 key 使用字符串 step_index。
    override = overrides.get(str(int(step_index)))

    # 单帧覆盖必须是 Mapping 才能读取 mode/text。
    if not isinstance(override, Mapping):
        # 当前 step 没有覆盖。
        return None

    # mode 控制使用文本还是显式清空意图；缺省按 empty 处理，连续操作默认不要求输出意图。
    mode = str(override.get("mode", "empty"))

    # empty 表示人工确认当前帧意图为空。
    if mode == "empty":
        # 返回标准化空意图覆盖。
        return {"mode": "empty", "text": ""}

    # 默认按 text 模式返回去空白后的覆盖文本。
    return {"mode": "text", "text": str(override.get("text", "")).strip()}


def validate_training_mode(value: str) -> str:
    # 只接受 include/exclude，其他值回退 include 保持旧数据容错。
    return value if value in {"include", "exclude"} else "include"


def resolve_action_space(session: Mapping[str, Any]) -> str:
    # session["training"] 保存录制后标注的训练配置。
    training = session.get("training", {})

    # training 不是 Mapping 时回退默认绝对指针空间。
    if not isinstance(training, Mapping):
        # absolute_pointer 是当前稳定默认 action space。
        return "absolute_pointer"

    # 从 session training 配置读取 action_space。
    return str(training.get("action_space", "absolute_pointer"))


def session_id(session: Mapping[str, Any]) -> str:
    # session payload 保存基础 session 元数据。
    payload = session.get("session", {})

    # payload 不是 Mapping 时无法读取 session_id。
    if not isinstance(payload, Mapping):
        # 返回空字符串，避免摘要构造失败。
        return ""

    # 返回 session_id 字段的字符串形式。
    return str(payload.get("session_id", ""))


def current_image_token_count(frame: Mapping[str, Any]) -> int:
    # height 是原始当前帧高度。
    height = int(frame["height"])
    # width 是原始当前帧宽度。
    width = int(frame["width"])
    # grid_h/grid_w 是 Qwen smart resize 后的 patch 网格大小。
    grid_h, grid_w = qwen_grid_hw(height=height, width=width)
    # Qwen merge_size=2 时 image_pad token 数为 patch 数除以 4。
    return int(grid_h * grid_w // 4)


def qwen_grid_hw(*, height: int, width: int, patch_size: int = 16, merge_size: int = 2) -> tuple[int, int]:
    # resized_height/resized_width 是满足 Qwen factor 约束后的图像尺寸。
    resized_height, resized_width = qwen_smart_resize(height, width, factor=patch_size * merge_size)
    # 返回 patch 网格 [H/patch, W/patch]。
    return resized_height // patch_size, resized_width // patch_size


def encode_text(tokenizer: PreTrainedTokenizerBase, text: str) -> tuple[int, ...]:
    # 普通文本先 strip，避免首尾空白意外产生 token。
    text = text.strip()

    # 空文本不产生 token。
    if not text:
        # 返回空 tuple，便于和其他 token tuple 拼接。
        return ()

    # strip 模式进入缓存，避免大量重复任务/意图文本重复编码。
    return cached_tokenizer_encode(tokenizer, text, mode="strip")


def encode_raw_text(tokenizer: PreTrainedTokenizerBase, text: str) -> tuple[int, ...]:
    # raw 文本保留换行等格式，适合 role header 和 message end。
    if not text:
        # 空 raw 文本返回空 tuple。
        return ()
    # raw 模式单独缓存，避免和 strip 模式混淆。
    return cached_tokenizer_encode(tokenizer, text, mode="raw")


def cached_tokenizer_encode(tokenizer: PreTrainedTokenizerBase, text: str, *, mode: str) -> tuple[int, ...]:
    # tokenizer_id 只用于定位候选 cache；弱引用还会验证对象身份，避免 Python id 复用造成串词表。
    tokenizer_id = id(tokenizer)
    cache_key = (mode, text)

    with _TOKENIZER_ENCODE_CACHE_LOCK:
        cache_record = _TOKENIZER_ENCODE_CACHES.get(tokenizer_id)
        if cache_record is not None and cache_record[0]() is tokenizer:
            cache = cache_record[1]
            cached = cache.get(cache_key)
            if cached is not None:
                # LRU 命中后移到末尾，优先淘汰长期未使用文本。
                cache.move_to_end(cache_key)
                return cached
        else:
            cache = None

    # encode 可能执行 tokenizer 内部较重逻辑，不占用全局 cache 锁。
    encoded = tuple(int(token_id) for token_id in tokenizer.encode(text, add_special_tokens=False))

    # 某些极简扩展对象不支持弱引用；这种对象直接返回结果，不创建无法安全回收的全局 cache。
    if cache is None:
        try:
            tokenizer_ref = weakref.ref(tokenizer)
        except TypeError:
            return encoded

        # 弱引用回调用 identity 检查清理记录；即使 id 后来复用，也不会删除新对象的 cache。
        def remove_tokenizer_cache(expired_ref: weakref.ReferenceType[object], *, key: int = tokenizer_id) -> None:
            with _TOKENIZER_ENCODE_CACHE_LOCK:
                current = _TOKENIZER_ENCODE_CACHES.get(key)
                if current is not None and current[0] is expired_ref:
                    _TOKENIZER_ENCODE_CACHES.pop(key, None)

        tokenizer_ref = weakref.ref(tokenizer, remove_tokenizer_cache)
        cache = OrderedDict()
        with _TOKENIZER_ENCODE_CACHE_LOCK:
            current = _TOKENIZER_ENCODE_CACHES.get(tokenizer_id)
            if current is None or current[0]() is not tokenizer:
                _TOKENIZER_ENCODE_CACHES[tokenizer_id] = (tokenizer_ref, cache)
            else:
                cache = current[1]

    with _TOKENIZER_ENCODE_CACHE_LOCK:
        cache[cache_key] = encoded
        cache.move_to_end(cache_key)
        while len(cache) > _TOKENIZER_ENCODE_CACHE_MAX_ENTRIES:
            cache.popitem(last=False)

    return encoded


def message_start_ids(tokenizer: PreTrainedTokenizerBase, role: str) -> tuple[int, ...]:
    return shared_conversation.message_start_ids(tokenizer, role)


def message_end_ids(tokenizer: PreTrainedTokenizerBase) -> tuple[int, ...]:
    return shared_conversation.message_end_ids(tokenizer)


def message_ids(tokenizer: PreTrainedTokenizerBase, role: str, content_ids: Sequence[int]) -> tuple[int, ...]:
    return shared_conversation.message_ids(tokenizer, role, content_ids)




def task_history_entry(tokenizer: PreTrainedTokenizerBase, task_text: str, *,
        action_representation: str = GUI_TOKENS_V1, legacy_gui_wrappers: bool = False) -> HistoryContextEntry:
    # 原生摘要模式也保留当前 user 指令原文。
    return HistoryContextEntry(
        ids=message_ids(
            tokenizer,
            "user",
            task_content_ids(tokenizer, task_text, action_representation=action_representation,
                             legacy_gui_wrappers=legacy_gui_wrappers),
        ),
        force_keep=True,
        entry_kind=HistoryContextEntryKind.TASK,
        task_text=task_text,
    )




def tool_response_message_ids(tokenizer: PreTrainedTokenizerBase, content_ids: Sequence[int]) -> tuple[int, ...]:
    return shared_conversation.tool_response_message_ids(tokenizer, content_ids)


def task_content_ids(tokenizer: PreTrainedTokenizerBase, task_text: str, *,
        action_representation: str = GUI_TOKENS_V1, legacy_gui_wrappers: bool = False) -> tuple[int, ...]:
    left, right = shared_conversation.task_delimiters(
        tokenizer, action_representation=action_representation, legacy_gui_wrappers=legacy_gui_wrappers)
    return left + encode_text(tokenizer, task_text) + right


def current_observation_content_ids(image_token_count: int) -> tuple[int, ...]:
    return shared_conversation.current_observation_content_ids(
        image_token_count
    )


def history_observation_content_ids(tokenizer=None, *, action_representation: str = GUI_TOKENS_V1) -> tuple[int, ...]:
    return shared_conversation.history_observation_content_ids(tokenizer,action_representation=action_representation)


def assistant_target_ids(tokenizer: PreTrainedTokenizerBase,
                         intent_text: str | None,
                         action_token_ids: Sequence[int], *,
                         action_representation: str = GUI_TOKENS_V1) -> tuple[int, ...]:
    return shared_conversation.assistant_payload_ids(
        tokenizer,
        action_token_ids=action_token_ids,
        intention_text=intent_text,
        include_message_end=True,
        action_representation=action_representation,
    )


def history_observation_ids() -> tuple[int, ...]:
    return shared_conversation.history_observation_content_ids()


def select_retained_history_entries(
        *,
        base_context_ids: tuple[int, ...],
        history_entries: tuple[HistoryContextEntry, ...],
        current_suffix_ids: tuple[int, ...],
        max_context_tokens: int,
        history_context_ratio: float,
) -> tuple[HistoryContextEntry, ...]:
    """Retain a contiguous suffix of whole entries, never skip a newer entry."""
    fixed = len(base_context_ids) + len(current_suffix_ids)
    if fixed > max_context_tokens:
        raise RuntimeError("Fixed session context exceeds the context token budget")
    available = min(int(max_context_tokens * history_context_ratio), max_context_tokens - fixed)
    total = 0
    first = len(history_entries)
    for index in range(len(history_entries)-1, -1, -1):
        size = len(history_entries[index].ids)
        if total + size > available:
            break
        total += size
        first = index
    return tuple(history_entries[first:])


def compress_stream_history_for_context_budget(
        *,
        tokenizer: PreTrainedTokenizerBase,
        base_context_ids: tuple[int, ...],
        history_entries: tuple[HistoryContextEntry, ...],
        current_suffix_ids: tuple[int, ...],
        max_context_tokens: int,
        history_context_ratio: float,
        current_task_text: str,
) -> tuple[HistoryContextEntry, ...]:
    # Restore the real task scope of a suffix that begins inside a task. Task
    # instructions stay user messages; they never become success claims.
    task = task_history_entry(tokenizer, current_task_text)
    retained = select_retained_history_entries(
        base_context_ids=tuple(base_context_ids) + task.ids,
        history_entries=history_entries, current_suffix_ids=current_suffix_ids,
        max_context_tokens=max_context_tokens, history_context_ratio=history_context_ratio)
    while True:
        restored = retained
        if retained and retained[0].entry_kind != HistoryContextEntryKind.TASK:
            first_task = retained[0].task_text
            restored = (task_history_entry(tokenizer, current_task_text if first_task is None else first_task),) + retained
        last_task = next((entry for entry in reversed(restored)
                          if entry.entry_kind == HistoryContextEntryKind.TASK), None)
        if last_task is None or last_task.task_text != current_task_text:
            restored += (task,)
        if len(base_context_ids) + len(current_suffix_ids) + sum(len(entry.ids) for entry in restored) <= max_context_tokens:
            return restored
        if not retained:
            raise RuntimeError("fixed system/current task exceed the history-prefix budget")
        retained = retained[1:]


def _parallel_history_frames(samples, start, clips, indices, workers):
    """Decode each distinct source once into its own final slot, then copy aliases.

    Only the worker count bounds the number of in-flight pictures. No future
    retains a decoded frame; shutdown joins all workers before returning/raising.
    """
    from concurrent.futures import ThreadPoolExecutor

    height, width = samples[0].history_frame_height, samples[0].history_frame_width
    destinations = {}
    for row, sample in enumerate(samples):
        if (sample.history_frame_height, sample.history_frame_width) != (height, width):
            raise ValueError("history frame dimensions must be identical within a batch")
        entries = history_visual_entries_from_offset(sample.history_state, start)
        for column, entry in enumerate(entries):
            if entry.frame_pair is None or entry.frame_index is None:
                raise RuntimeError("history visual entry is missing frame metadata")
            # The second path is the result observation, never this token's input.
            path = sample.turn.session_dir / entry.frame_pair[0]
            destinations.setdefault(path, []).append((row, column))
            indices[row, column] = int(entry.frame_index)

    pending = deque(destinations.items())
    failed = threading.Event()

    def decode():
        while not failed.is_set():
            try:
                path, slots = pending.popleft()
            except IndexError:
                return
            try:
                rgb = load_history_rgb(path, height=height, width=width)
                clips[slots[0]] = rgb_to_yuv420_6ch(rgb)
                del rgb
                for slot in slots[1:]:
                    clips[slot] = clips[slots[0]]
            except BaseException:
                failed.set()
                raise

    count = min(workers, len(pending))
    if count <= 1:
        decode()
    else:
        with ThreadPoolExecutor(count, thread_name_prefix="history-rgb") as pool:
            jobs = [pool.submit(decode) for _ in range(count)]
            for job in jobs:
                job.result()


def build_history_batch_tensors(
        samples: Sequence[SessionTrainingSample],
        *,
        loaded_history_start: int,
) -> tuple[torch.Tensor | None, torch.LongTensor | None]:
    if any(not history_images_enabled(getattr(sample, "training_mode", JOINT)) for sample in samples):
        if any(sample.history_frame_count for sample in samples):
            raise ValueError("action_only samples must not contain historical image slots")
        return None, None
    # 所有样本都没有历史帧时，openpilot_like 视觉分支不需要 batch 输入。
    if not any(sample.history_frame_count > 0 for sample in samples):
        # clips 和 frame_indices 都返回 None。
        return None, None

    # max_slots 是本 batch 中私有历史 suffix 的最大槽位数。
    max_slots = max(sample.history_frame_count - int(loaded_history_start) for sample in samples)

    # 如果全部历史都已经在共享 prefix 中加载，则当前 suffix 不再需要视觉张量。
    if max_slots <= 0:
        # 返回 None，让训练侧跳过本轮 visual memory suffix 编码。
        return None, None

    # sample_shape is [M, 6, H/2, W/2], one action-source image per token.
    sample_shape = (
        max_slots,
        6,
        samples[0].history_frame_height // 2,
        samples[0].history_frame_width // 2,
    )

    # Batch C6 source pictures; unused slots stay zero padding.
    batch_clips = np.zeros((len(samples), *sample_shape), dtype=np.uint8)

    # frame_indices 是每个 history slot 的源 step 序号，形状 [B, M]。
    frame_indices = np.zeros((len(samples), max_slots), dtype=np.int64)

    # Tiny fixtures/short deltas are cheaper inline. Respect a diagnostic
    # override without setting thread counts in the rest of the application.
    if max_slots >= 4 and samples[0].history_frame_height * samples[0].history_frame_width >= 256 * 256:
        import os
        workers = int(os.environ.get("GUIPILOT_HISTORY_DECODE_WORKERS", min(8, os.cpu_count() or 1)))
        if not 1 <= workers <= 16:
            raise ValueError("GUIPILOT_HISTORY_DECODE_WORKERS must be between 1 and 16")
        if workers > 1:
            _parallel_history_frames(samples, loaded_history_start, batch_clips, frame_indices, workers)
            return torch.from_numpy(batch_clips), cast(torch.LongTensor, torch.from_numpy(frame_indices))

    # Reuse identical source pictures even when completed-result provenance differs.
    clip_slot_by_key: dict[tuple[Path, str, int, int], tuple[int, int]] = {}

    # RGB 解码已有独立的 8 帧 LRU；这里只保留最多 2 帧转换结果，复用
    # (f0,f1),(f1,f2) 的共同一半，不让 YUV 缓存随历史长度增长。
    frame_yuv_by_key: OrderedDict[tuple[Path, str, int, int], np.ndarray] = OrderedDict()

    def load_frame_yuv(sample: SessionTrainingSample, relative_path: str) -> np.ndarray:
        key = (sample.turn.session_dir, relative_path,
               int(sample.history_frame_height), int(sample.history_frame_width))
        cached = frame_yuv_by_key.get(key)
        if cached is not None:
            frame_yuv_by_key.move_to_end(key)
            return cached
        # 先驱逐再计算，连本次新返回值也不产生第 3 份常驻 YUV 帧。
        if len(frame_yuv_by_key) >= 2:
            frame_yuv_by_key.popitem(last=False)
        rgb = load_history_rgb(
            sample.turn.session_dir / relative_path,
            height=sample.history_frame_height, width=sample.history_frame_width,
        )
        converted = rgb_to_yuv420_6ch(rgb)
        frame_yuv_by_key[key] = converted
        return converted

    # 逐样本填充私有 history suffix。
    for batch_index, sample in enumerate(samples):
        # 所有行共享同一输出形状；不同尺寸混入一个 tensor batch 必须直接失败。
        if (
                sample.history_frame_height != samples[0].history_frame_height
                or sample.history_frame_width != samples[0].history_frame_width
        ):
            raise ValueError("history frame dimensions must be identical within a batch")

        # loaded_entries 只回溯共享 cache 起点之后的视觉节点，不构造完整帧路径 tuple。
        loaded_entries = history_visual_entries_from_offset(sample.history_state, loaded_history_start)

        # 逐个私有 history slot 加载并转换帧对。
        for slot_index, entry in enumerate(loaded_entries):
            # history_visual_entries_from_offset 已校验视觉条目同时具备 frame_pair/frame_index。
            if entry.frame_pair is None or entry.frame_index is None:
                raise RuntimeError("history visual entry is missing frame metadata")

            source_path, _result_path = entry.frame_pair

            # clip_key 同时包含 session、相对路径和目标尺寸，避免跨 session 同名帧错误复用。
            clip_key = (
                sample.turn.session_dir,
                source_path,
                int(sample.history_frame_height),
                int(sample.history_frame_width),
            )

            # Shared source image bytes need no second decode/convert.
            existing_slot = clip_slot_by_key.get(clip_key)

            if existing_slot is not None:
                source_batch_index, source_slot_index = existing_slot
                batch_clips[batch_index, slot_index] = batch_clips[source_batch_index, source_slot_index]
                frame_indices[batch_index, slot_index] = int(entry.frame_index)
                continue

            # Never read B's pixels: it remains a real causal archive boundary.
            batch_clips[batch_index, slot_index] = load_frame_yuv(sample, source_path)

            # 记录已转换输出所在槽位；后续重复 frame pair 直接从 batch_clips 内复制。
            clip_slot_by_key[clip_key] = (batch_index, slot_index)

            # frame_indices 与刚写入的视觉 slot 一一对应，尾部 padding 保持 0。
            frame_indices[batch_index, slot_index] = int(entry.frame_index)

    # clip_tensor: [B, M, 6, H/2, W/2].
    clip_tensor = torch.from_numpy(batch_clips)

    # frame_index_tensor: [B, M]，dtype=torch.long。
    frame_index_tensor = cast(
        torch.LongTensor,
        torch.from_numpy(frame_indices).to(dtype=torch.long),
    )

    # clips=[B, M, 6, H/2, W/2], frame_indices=[B, M].
    return clip_tensor, frame_index_tensor


def build_current_image_batch_tensors(
        samples: Sequence[SessionTrainingSample],
        input_ids: torch.LongTensor,
) -> tuple[torch.Tensor, torch.LongTensor, torch.IntTensor]:
    # 延迟导入避免无图像路径的测试初始化 PIL/vision 依赖。
    from guipilot.data.gui_action import _load_native_current_image

    # mm_token_type_ids 标记每个 batch 样本的 Qwen image token，形状 [B, T]。
    mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)

    # pixel_values 收集每个样本的 Qwen native vision patch 特征，单项形状 [N_i, D]。
    pixel_values: list[torch.Tensor] = []

    # image_grid_thw 收集每个样本的视觉网格，单项形状 [3]。
    image_grid_thw: list[torch.Tensor] = []

    # 逐样本加载当前帧并校验 token 数。
    for batch_index, sample in enumerate(samples):
        # payload 包含当前样本的 pixel_values=[N_i, D] 和 image_grid_thw=[3]。
        payload = _load_native_current_image(
            sample.turn.session_dir / sample.current_image_path,
            image_token_id=sample.current_image_token_id,
        )

        # 仅标记当前 batch 行中属于该样本图像占位的 token。
        mm_token_type_ids[batch_index][input_ids[batch_index] == sample.current_image_token_id] = 1

        # expected_image_tokens 是当前图像 grid 对应的 image_pad token 数。
        expected_image_tokens = int(np.prod(payload["image_grid_thw"]) // 4)

        # actual_image_tokens 是当前 batch 行中被标记为图像 token 的数量。
        actual_image_tokens = int((mm_token_type_ids[batch_index] == 1).sum().item())

        # 文本 image_pad 数必须和 vision tower 输入 grid 对齐。
        if expected_image_tokens != actual_image_tokens:
            # 立即报错，避免 Qwen 多模态 merge 时静默错位。
            raise ValueError(
                f"current image token count mismatch: expected {expected_image_tokens}, got {actual_image_tokens}")

        # 追加当前样本视觉 patch 矩阵，后面按 token 维拼接为 [sum_i N_i, D]。
        pixel_values.append(torch.from_numpy(payload["pixel_values"]))

        # 追加当前样本网格，后面堆叠为 [B, 3]。
        image_grid_thw.append(torch.from_numpy(payload["image_grid_thw"]).to(dtype=torch.long))

    # 返回 pixel_values=[sum_i N_i, D]、image_grid_thw=[B, 3]、mm_token_type_ids=[B, T]。
    return (
        torch.cat(pixel_values, dim=0),
        torch.stack(image_grid_thw, dim=0),
        mm_token_type_ids,
    )


@lru_cache(maxsize=8)
def load_history_rgb(path: Path, *, height: int = 768, width: int = 1344) -> np.ndarray:
    # 默认单帧约 3 MiB；只缓存相邻 batch 最可能复用的 8 帧，避免旧上限长期占用约 2.2 GiB。
    # 延迟导入 PIL，避免无图像测试路径提前加载图像库。
    from PIL import Image

    # 打开历史帧文件，并统一转换为 RGB。
    with Image.open(path) as image:
        # resized 是固定尺寸 RGB 图像，形状语义为 [height, width, 3]。
        frame = history_rgb(np.asarray(image.convert("RGB"), dtype=np.uint8), height=height, width=width)

    # YUV420 要求高度为偶数。
    if frame.shape[0] % 2:
        # 删除最后一行，使 H 变为偶数。
        frame = frame[:-1, :, :]

    # YUV420 要求宽度为偶数。
    if frame.shape[1] % 2:
        # 删除最后一列，使 W 变为偶数。
        frame = frame[:, :-1, :]

    # 返回缓存后的 RGB 帧，供多个相邻样本复用磁盘读取结果。
    return frame
