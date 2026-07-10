from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import torch

from guipilot.actions.parser import GUI_ACTION_STEP_BEGIN, GUI_ACTION_STEP_END
from guipilot.capture import iter_recording_steps, load_recording_session
from guipilot.capture.preprocess import qwen_smart_resize, rgb_pair_to_yuv420_12ch
from guipilot.data.recording_session import input_state_target_action_token_ids
from guipilot.data.text_pair import GuiTextPairBatch, IGNORE_INDEX
from guipilot.inference.prompt import (
    GUI_FRAME_MEMORY_PAD,
    GUI_TASK_BEGIN,
    GUI_TASK_END,
    GUI_VISUAL_MEMORY_BEGIN,
    GUI_VISUAL_MEMORY_END,
)
from guipilot.models.gui_tokens import (
    INTENTION_BEGIN_TOKEN_ID,
    INTENTION_END_TOKEN_ID,
    QWEN_IM_END_TOKEN_ID,
    QWEN_IM_START_TOKEN_ID,
    QWEN_NATIVE_IMAGE_TOKEN_ID,
    QWEN_TOOL_RESPONSE_BEGIN_TEXT,
    QWEN_TOOL_RESPONSE_END_TEXT,
    QWEN_VISION_END_TOKEN_ID,
    QWEN_VISION_START_TOKEN_ID,
    SEQUENCE_MARKER_NAMES,
)

LOG = logging.getLogger("guipilot.data.session_training")

DEFAULT_SYSTEM_PROMPT = "You are a GUI action model."
# 历史上下文超长时，默认最多保留 max_context_tokens 的 30% 给近端历史。
DEFAULT_HISTORY_CONTEXT_RATIO = 0.30

# all 表示每个相邻 step transition 都产生监督样本。
SUPERVISION_POLICY_ALL = "all"

# keyframes 表示只在按键/鼠标边缘和语义边界上产生监督样本。
SUPERVISION_POLICY_KEYFRAMES = "keyframes"

# 训练样本构造只允许这两个监督策略，避免脚本传入未定义策略。
SUPERVISION_POLICIES = (SUPERVISION_POLICY_ALL, SUPERVISION_POLICY_KEYFRAMES)

# tokenizer encode 以 tokenizer 对象 id、strip/raw 模式和文本为 key 做进程内缓存。
_TOKENIZER_ENCODE_CACHE: dict[tuple[int, str, str], tuple[int, ...]] = {}


class TextTokenizer(Protocol):
    # encode 是本文件需要的 tokenizer 最小协议，兼容 Qwen tokenizer 和测试 tokenizer。
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Protocol 只声明接口，不提供实现。
        ...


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
    # source_step 是当前状态所在 step。
    source_step: int
    # target_step 是下一状态所在 step，action token 由 current->target 生成。
    target_step: int
    # timestamp_ms 是 source_step 在原 session 内的时间戳。
    timestamp_ms: int
    # sequence_position_ms 是多 session 拼接后的全局时间位置。
    sequence_position_ms: int
    # dt_ms 是 source_step 到 target_step 的时间间隔。
    dt_ms: int
    # task_text 是当前 user task 文本，来自 task_segments。
    task_text: str
    # assistant_intent_text 为 None 表示没有意图标注；空字符串表示人工显式输出空 intention。
    assistant_intent_text: str | None
    # action_token_ids 是由输入状态差分生成的 GUI action token 序列。
    action_token_ids: tuple[int, ...]
    # training_mode 决定当前 turn 的 target 是否参与 loss。
    training_mode: TrainingMode
    # current_frame_path 是当前 Qwen native 高保真帧路径。
    current_frame_path: str
    # previous_frame_path 用于和 current_frame 组成 openpilot_like 历史帧对。
    previous_frame_path: str
    # current_image_token_count 是当前帧在 Qwen 原生视觉块中占用的 image_pad 数。
    current_image_token_count: int
    # supervision_keyframe 标记该 turn 是否是 keyframe 策略下的监督边界。
    supervision_keyframe: bool = True
    # supervision_reason 记录 keyframe 触发原因，例如 key_press/key_release。
    supervision_reason: str = "all"

    @property
    def loss_enabled(self) -> bool:
        # loss_enabled 直接透传训练有效性标注结果。
        return self.training_mode.loss_enabled


@dataclass(frozen=True, slots=True)
class SessionTrainingSample:
    # turn 保存该样本对应的原始 transition 元数据。
    turn: SessionTrainingTurn

    # base_context_ids 是不可截断前缀，包含 system、已完成任务摘要和当前 user task。
    base_context_ids: tuple[int, ...]

    # history_entries 只保存 retained 历史条目的引用，不把历史 token 展开复制到每个 sample。
    history_entries: tuple["HistoryContextEntry", ...]

    # history_frame_pairs 是当前 sample 实际需要的历史视觉帧对，构造 sample 时一次性从 history_entries 提取。
    history_frame_pairs: tuple[tuple[str, str], ...]

    # history_frame_indices 与 history_frame_pairs 一一对应，保存每个历史视觉槽位的 source_step。
    history_frame_indices: tuple[int, ...]

    # current_suffix_ids 是当前 tool observation 和 assistant role start。
    current_suffix_ids: tuple[int, ...]

    # target_ids 是当前 assistant 监督输出，包含意图标签、action token 和 im_end。
    target_ids: tuple[int, ...]

    # continuous_prefix_token_count 是可被 base_state/KV cache 复用的共享前缀长度。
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

    @property
    def context_ids(self) -> tuple[int, ...]:
        # context_ids 只在打 batch 或调试时临时展开，避免每个 sample 常驻一份完整历史 token 副本。
        return (
                tuple(self.base_context_ids)
                + tuple(token_id for entry in self.history_entries for token_id in entry.ids)
                + tuple(self.current_suffix_ids)
        )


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


@dataclass(frozen=True, slots=True)
class SessionTrainingBuildConfig:
    # max_context_tokens 是构造 token 序列时允许的最大上下文长度。
    max_context_tokens: int = 32_768

    # history_context_ratio 是截断时留给近端历史的上下文比例。
    history_context_ratio: float = DEFAULT_HISTORY_CONTEXT_RATIO

    # history_frame_sample_ratio 控制非关键历史帧的抽样比例；1.0 表示不抽样，0.1 表示每 10 个非关键历史保留 1 个。
    history_frame_sample_ratio: float = 1.0

    # include_history_visual_memory 控制历史 observation 是否带 openpilot_like 视觉 memory。
    include_history_visual_memory: bool = True

    # supervision_policy 控制 all 或 keyframes 两种样本生成策略。
    supervision_policy: str = SUPERVISION_POLICY_ALL

    # system_prompt 是每个 session 流式上下文起点的 system role 文本。
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    # history_frame_height 是历史帧解码后 resize 高度。
    history_frame_height: int = 768

    # history_frame_width 是历史帧解码后 resize 宽度。
    history_frame_width: int = 1344

    def validate(self) -> None:
        # 上下文长度必须为正，才能容纳 system/user/current suffix。
        if self.max_context_tokens <= 0:
            # 非正上下文会让截断和 batch padding 无法定义。
            raise ValueError("max_context_tokens must be positive")
        # history_context_ratio 必须在 (0, 1]，表示历史最多占用的比例。
        if not (0.0 < self.history_context_ratio <= 1.0):
            # 0 会删除全部历史，>1 会超过总上下文预算。
            raise ValueError("history_context_ratio must be in (0, 1]")
        # history_frame_sample_ratio 是非关键历史帧抽样比例；0 表示只保留关键历史，1 表示全部保留。
        if not (0.0 <= self.history_frame_sample_ratio <= 1.0):
            # 负数或超过 1 都无法映射为稳定的历史抽样步长。
            raise ValueError("history_frame_sample_ratio must be in [0, 1]")
        # supervision_policy 必须是显式支持的策略。
        if self.supervision_policy not in SUPERVISION_POLICIES:
            # 未知策略会改变样本生成语义，直接拒绝。
            raise ValueError(f"supervision_policy must be one of {SUPERVISION_POLICIES}")
        # 历史帧尺寸必须为正，后续 YUV420 转换还要求偶数裁剪。
        if self.history_frame_height <= 0 or self.history_frame_width <= 0:
            # 非正尺寸无法 resize 图像。
            raise ValueError("history frame size must be positive")


@dataclass(slots=True)
class SessionTrainingBatchCycler:
    # samples 是已经从 session 实时数据构造出的训练样本序列。
    samples: tuple[SessionTrainingSample, ...]

    # max_context_tokens 用于最终 batch 打包长度校验。
    max_context_tokens: int = 32_768

    # ignore_index 是 labels 中不参与 loss 的位置标记。
    ignore_index: int = IGNORE_INDEX

    # pad_token_id 是 input_ids 右侧 padding 使用的 token。
    pad_token_id: int = 248_044

    # micro_batch_size 是每次 batch_for_step 取出的样本数。
    micro_batch_size: int = 1

    # root 预留给 GUI/CLI 记录数据根目录，不参与当前 batch 逻辑。
    root: Path | None = None

    # _cursor 记录下一次读取的样本位置。
    _cursor: int = 0

    # _last_sample_indices 保存最近一次 batch 的样本下标，供 metrics 输出。
    _last_sample_indices: tuple[int, ...] = ()

    # _last_batch_segment_id 记录上一批所在稳定前缀段；段变化时不能复用旧 history 起点。
    _last_batch_segment_id: int | None = None

    @property
    def may_use_visual_memory(self) -> bool:
        # 只要任一样本存在历史帧，就说明训练 batch 可能需要视觉 memory bridge。
        return any(bool(sample.history_frame_pairs) for sample in self.samples)

    @classmethod
    def from_samples(
            cls,
            samples: Sequence[SessionTrainingSample],
            *,
            max_context_tokens: int = 32_768,
            micro_batch_size: int = 1,
            pad_token_id: int = 248_044,
    ) -> "SessionTrainingBatchCycler":
        # cycler 必须有至少一个样本，否则无法产生任何 batch。
        if not samples:
            # 空样本通常说明 session 没有 transition 或 keyframe 策略过滤过度。
            raise ValueError("samples cannot be empty")

        # max_context_tokens 必须为正，保证 batch 打包长度校验有意义。
        if max_context_tokens <= 0:
            # 非正上下文长度无法支持任何输入序列。
            raise ValueError("max_context_tokens must be positive")

        # micro_batch_size 必须为正，保证每次 batch 至少取一个样本。
        if micro_batch_size <= 0:
            # 非正 batch size 会让游标无法推进。
            raise ValueError("micro_batch_size must be positive")

        # 返回标准化后的 cycler，内部 samples 固定为 tuple。
        return cls(
            samples=tuple(samples),
            max_context_tokens=max_context_tokens,
            micro_batch_size=micro_batch_size,
            pad_token_id=pad_token_id,
        )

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
        # raw_cursor 是当前持久游标，batch 构造成功后才会提交。
        raw_cursor = int(self._cursor)

        # start 是当前 epoch 内的读取起点。
        start = raw_cursor % len(self.samples)

        # take 限制为当前 epoch 剩余样本数，避免 batch 内跨序列尾部回绕。
        max_take = min(self.micro_batch_size, len(self.samples) - start)

        # first_segment_id 是当前 batch 起点所在稳定前缀段。
        first_segment_id = int(self.samples[start].continuous_segment_id)

        # 继续取样直到达到 micro batch 上限或遇到 compact/session 新段。
        take = 1
        while take < max_take:
            # next_index 是候选样本下标。
            next_index = start + take

            # 不允许一个 batch 混入 compact 前后或不同 session 的样本。
            if int(self.samples[next_index].continuous_segment_id) != first_segment_id:
                break

            # 同段样本可以进入当前 batch。
            take += 1

        # 返回当前 batch 样本下标。
        return raw_cursor, tuple(range(start, start + take))

    def build_batch_for_indices(
            self,
            indices: Sequence[int],
            *,
            loaded_history_start: int | None = None,
            loaded_prefix_token_count: int | None = None,
    ) -> GuiTextPairBatch:
        # indices 是 next_batch_indices 预览出的同段样本下标，空序列没有训练语义。
        indices = tuple(int(index) for index in indices)
        if not indices:
            raise ValueError("indices cannot be empty")

        # selected_samples 是本次要打包的样本，后续共享 prefix 元数据都来自它。
        selected_samples = [self.samples[index] for index in indices]

        # current_segment_id 是本 batch 所属稳定前缀段；next_batch_indices 已保证同 batch 不跨段。
        current_segment_id = int(selected_samples[0].continuous_segment_id)

        # loaded_prefix_token_count 是已提交到 KV cache 的 token 前缀长度；None 表示本轮构造完整输入。
        effective_loaded_prefix_len = None if loaded_prefix_token_count is None else int(loaded_prefix_token_count)

        # loaded_history_start 是当前 batch 统一的 history cache 起点；None 表示从第 0 个 history slot 加载。
        if loaded_history_start is None:
            # 没有传入旧 prefix 的 history 起点时，后续会完整加载当前 batch 的视觉历史。
            effective_loaded_history_start = None
        else:
            # 生产 continuous batch 要求 batch 内所有样本共享同一个已加载 history 起点。
            effective_loaded_history_start = int(loaded_history_start)

        # 如果进入新稳定段，旧 prefix cache 的视觉 history 起点不能沿用。
        if (
                effective_loaded_history_start is not None
                and (
                self._last_batch_segment_id is None
                or int(self._last_batch_segment_id) != current_segment_id
        )
        ):
            # 缺少上一批段记录或段变化时，都必须从当前段真实 prefix 重新加载。
            effective_loaded_history_start = None

            # token prefix 和 visual history prefix 必须来自同一个 committed cache；换段后不能只省略 token。
            effective_loaded_prefix_len = None

        # 生产流已经由 segment 保证共享 prefix，直接使用首样本 safe prefix，避免逐 token 重扫。
        shared_prefix_len, shared_history_count = streaming_shared_continuous_prefix_metadata(selected_samples)

        # 已提交 token prefix 也必须刚好等于当前共享 prefix；过大/过小都说明 reusable cache 状态不匹配。
        if effective_loaded_prefix_len is not None and int(effective_loaded_prefix_len) != int(shared_prefix_len):
            # warning 记录 token 维度的 cache 不一致，便于定位 compact/session/batch 起点变化问题。
            LOG.warning(
                "session_training_loaded_prefix_token_mismatch="
                "loaded_prefix_tokens:%d,shared_prefix_tokens:%d,segment_id:%d,sample_indices:%s",
                int(effective_loaded_prefix_len),
                int(shared_prefix_len),
                int(current_segment_id),
                tuple(int(index) for index in indices),
            )

            # token prefix 不匹配时不能继续省略输入。
            effective_loaded_prefix_len = None

            # token prefix 和 visual history prefix 必须成对来自同一个 committed cache。
            effective_loaded_history_start = None

        # 已加载 history 起点必须刚好等于当前共享 history；过大/过小都说明 reusable cache 状态不匹配。
        if (effective_loaded_history_start is not None
                and int(effective_loaded_history_start) != int(shared_history_count)):
            # warning 记录关键上下文，方便排查 reusable cache 与当前 batch 前缀不一致或重复加载的问题。
            LOG.warning(
                "session_training_loaded_history_start_mismatch="
                "loaded_start:%d,shared_history_count:%d,segment_id:%d,sample_indices:%s",
                int(effective_loaded_history_start),
                int(shared_history_count),
                int(current_segment_id),
                tuple(int(index) for index in indices),
            )

            # 清空 loaded start，后续 continuous cache prepare 会重新 replay 当前 batch 的真实 prefix。
            effective_loaded_history_start = None

            # history 起点不匹配时，token prefix 也不能继续省略。
            effective_loaded_prefix_len = None

        # 当前 batch 有共享视觉 history 时，省略 token prefix 必须同时有有效 history 起点。
        if (effective_loaded_prefix_len is not None
                and effective_loaded_history_start is None
                and shared_history_count > 0):
            # 只省略 token 不省略对应 history，会让 <|gui_frame_memory_pad|> 与 history_clips 错位。
            LOG.warning(
                "session_training_loaded_prefix_without_history_start="
                "loaded_prefix_tokens:%d,shared_history_count:%d,segment_id:%d,sample_indices:%s",
                int(effective_loaded_prefix_len),
                int(shared_history_count),
                int(current_segment_id),
                tuple(int(index) for index in indices),
            )

            # 退回完整 batch，交给 continuous cache prepare 重新 replay。
            effective_loaded_prefix_len = None

        # 根据样本下标构造 GuiTextPairBatch。
        return build_session_training_batch(
            selected_samples,
            max_context_tokens=self.max_context_tokens,
            ignore_index=self.ignore_index,
            pad_token_id=self.pad_token_id,
            shared_prefix_token_count=shared_prefix_len,
            shared_prefix_history_count=shared_history_count,
            loaded_history_start=effective_loaded_history_start,
            loaded_prefix_token_count=effective_loaded_prefix_len,
        )

    def commit_batch_indices(self, raw_cursor: int, indices: Sequence[int]) -> None:
        # indices 是 build_batch_for_indices 已成功构造的样本下标。
        indices = tuple(int(index) for index in indices)
        if not indices:
            raise ValueError("indices cannot be empty")

        # 保存最近 batch 下标，供 metrics_for_last_batch 回看；只有 batch 构造成功才更新。
        self._last_sample_indices = indices

        # 保存最近 batch 的稳定段；下个 batch 若换段，则拒绝沿用旧 loaded history 起点。
        self._last_batch_segment_id = int(self.samples[indices[0]].continuous_segment_id)

        # cursor 只有在 batch 构造成功后才前进，避免异常重试跳过样本。
        if int(self._cursor) != int(raw_cursor):
            raise RuntimeError("session training cycler cursor changed while building batch")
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
            "sample_index": int(self._last_sample_indices[0]),
            "sequence_index": int(turn.sequence_index),
            "session_index": int(turn.session_index),
            "session_id": turn.session_id,
            "source_step": int(turn.source_step),
            "target_step": int(turn.target_step),
            "timestamp_ms": int(turn.timestamp_ms),
            "sequence_position_ms": int(turn.sequence_position_ms),
            "dt_ms": int(turn.dt_ms),
            "loss_enabled": bool(turn.loss_enabled),
            "training_mode": turn.training_mode.mode,
            "supervision_keyframe": bool(turn.supervision_keyframe),
            "supervision_reason": turn.supervision_reason,
            "continuous_prefix_tokens": int(sample.continuous_prefix_token_count),
            "current_context_suffix_tokens": int(sample.current_context_suffix_token_count),
            "continuous_suffix_tokens": int(sample.continuous_suffix_token_count),
        }
        # 多样本 batch 额外输出每个样本的关键字段序列。
        if len(self._last_sample_indices) > 1:
            # update 保留单样本字段，同时补充 batch 级 tuple。
            metrics.update(
                {
                    "sample_indices": tuple(int(index) for index in self._last_sample_indices),
                    "sequence_indices": tuple(
                        int(self.samples[index].turn.sequence_index) for index in self._last_sample_indices),
                    "sequence_position_ms_values": tuple(
                        int(self.samples[index].turn.sequence_position_ms) for index in self._last_sample_indices),
                    "loss_enabled_values": tuple(
                        bool(self.samples[index].turn.loss_enabled) for index in self._last_sample_indices),
                    "supervision_reason_values": tuple(
                        self.samples[index].turn.supervision_reason for index in self._last_sample_indices),
                    "continuous_suffix_tokens_values": tuple(
                        int(self.samples[index].continuous_suffix_token_count) for index in self._last_sample_indices),
                }
            )
        # 返回可 JSON 化的指标 dict。
        return metrics


def load_qwen_tokenizer_for_gui(model_path: str | Path) -> TextTokenizer:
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

    # 向 tokenizer 注册 GUI/action/intention 等新增特殊 token。
    extend_tokenizer_for_gui(tokenizer)

    # 返回满足 TextTokenizer 协议的 tokenizer。
    return tokenizer


class HistoryContextEntryKind(str, Enum):
    """流式历史上下文条目的语义类型。"""

    # TURN 是真实 observation/action 历史；压缩时尽量保留近端和关键 turn，不能折叠成摘要。
    TURN = "turn"

    # TASK 是 user task 边界；压缩时可把已完成 task 折叠进 system 摘要，当前 task 仍作为 user message 保留。
    TASK = "task"


@dataclass(frozen=True, slots=True)
class HistoryContextEntry:
    # ids 是该历史 turn 写入文本上下文的 token 序列。
    ids: tuple[int, ...]

    # frame_pair 只有历史 observation/action 条目才有；system/task 文本消息没有视觉帧对。
    frame_pair: tuple[str, str] | None = None

    # frame_index 是历史 observation/action 条目对应的 source_step；纯文本消息为 None。
    frame_index: int | None = None

    # force_keep=True 表示关键历史条目，历史帧抽样时必须保留并重置非关键计数。
    force_keep: bool = False

    # entry_kind 标记条目语义；枚举值定义了 task/turn 在压缩和抽样中的不同处理方式。
    entry_kind: HistoryContextEntryKind = HistoryContextEntryKind.TURN

    # task_text 记录该条历史属于哪个用户任务；压缩后需要把当前任务条目放回正确位置。
    task_text: str | None = None


def visual_history_from_entries(
        entries: Sequence[HistoryContextEntry],
) -> tuple[tuple[tuple[str, str], ...], tuple[int, ...]]:
    # pairs 保存 retained history 中真正对应 openpilot_like 视觉 memory 的帧对。
    pairs: list[tuple[str, str]] = []

    # indices 保存 pairs 对应的 source_step，用于视觉 memory 位置编码。
    indices: list[int] = []

    # system/task 等纯文本 history entry 没有 frame_pair，不参与视觉 memory。
    for entry in entries:
        if entry.frame_pair is None:
            continue

        if entry.frame_index is None:
            raise ValueError("visual history entry must include frame_index")

        pairs.append(entry.frame_pair)

        indices.append(int(entry.frame_index))

    # 返回不可变视觉历史元数据。
    return tuple(pairs), tuple(indices)


def history_frame_sample_stride(history_frame_sample_ratio: float) -> int | None:
    # 1.0 表示所有非关键历史都保留，不需要计数 stride。
    if history_frame_sample_ratio >= 1.0:
        return 1

    # 0.0 表示非关键历史全部丢弃，只保留 force_keep 关键历史。
    if history_frame_sample_ratio <= 0.0:
        return None

    # ratio=0.1 对应 stride=10，即每 10 个连续非关键历史保留 1 个。
    return max(1, int(round(1.0 / history_frame_sample_ratio)))


def should_append_history_entry(
        entry: HistoryContextEntry,
        *,
        sample_stride: int | None,
        non_key_counter: int,
) -> tuple[bool, int]:
    # 关键历史始终进入历史栈，并重置后续非关键抽样计数。
    if entry.force_keep:
        return True, 0

    # sample_stride=None 表示当前策略不保留任何非关键历史。
    if sample_stride is None:
        return False, non_key_counter

    # stride<=1 表示非关键历史全部保留。
    if sample_stride <= 1:
        return True, non_key_counter

    # 非关键历史按连续计数抽样，达到 stride 时保留当前条目并重新计数。
    non_key_counter += 1
    if non_key_counter >= sample_stride:
        return True, 0

    # 未达到 stride 的非关键历史不进入持久历史栈。
    return False, non_key_counter


def inspect_session_training_sequence(session_dirs: Sequence[str | Path]) -> SessionTrainingSummary:
    # 先校验 session 目录，确保每个目录都有 session.json 和 steps.jsonl。
    dirs = validate_session_dirs(session_dirs)
    # _load_turns 把多个 session 的相邻 step 转换成拼接长序列 turn。
    turns, boundaries = load_turns(dirs)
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
        tokenizer: TextTokenizer,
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
    return SessionTrainingBatchCycler.from_samples(
        samples,
        max_context_tokens=config.max_context_tokens,
        micro_batch_size=micro_batch_size,
    )


def build_session_training_samples(
        session_dirs: Sequence[str | Path],
        *,
        tokenizer: TextTokenizer,
        config: SessionTrainingBuildConfig = SessionTrainingBuildConfig(),
        limit: int | None = None,
) -> tuple[SessionTrainingSample, ...]:
    # ------------------------------- 校验配置与输入目录 -------------------------------
    # 校验构造配置，保证上下文长度、历史比例和监督策略合法。
    config.validate()

    # limit 只允许正数，None 表示不截断。
    if limit is not None and limit <= 0:
        # 非正 limit 会让样本集合语义不明确。
        raise ValueError("limit must be positive when provided")

    # 校验并标准化 session 目录。
    dirs = validate_session_dirs(session_dirs)

    # ------------------------------- 读取 transition turns -------------------------------
    # 从 steps.jsonl/session.json 读取所有 transition turn。
    turns, _boundaries = load_turns(dirs)

    # limit 存在时只保留前 limit 个 transition，常用于测试/profile。
    if limit is not None:
        # 这里按拼接长序列顺序截断。
        turns = turns[:limit]

    # 没有 turn 说明 session 不足两个 step，无法生成 transition。
    if not turns:
        # 直接失败，让 GUI/CLI 给用户明确提示。
        raise ValueError("selected sessions contain no trainable turns")

    # ------------------------------- 初始化 tokenizer 与系统上下文 -------------------------------
    # 生产路径必须显式传入真实 Qwen tokenizer；测试需要的 fake tokenizer 放在测试文件本地。
    if tokenizer is None:
        raise ValueError("tokenizer is required")

    # text_tokenizer 只保存调用方显式提供的 tokenizer，不再隐式创建测试替身。
    text_tokenizer = tokenizer

    # samples 累积最终可训练样本。
    samples: list[SessionTrainingSample] = []

    # history_entries 保存已经发生的历史 observation + assistant 输出。
    history_entries: list[HistoryContextEntry] = []

    # base_context_ids 是当前压缩段的稳定 base；正常增长阶段不随每个样本重建。
    base_context_ids: tuple[int, ...] = ()

    # history_token_count 缓存 history_entries 的 token 总数，避免每个样本重复遍历统计。
    history_token_count = 0

    # history_sample_stride 是持久非关键历史抽样步长，只在写入历史 entry 时使用。
    history_sample_stride = history_frame_sample_stride(config.history_frame_sample_ratio)

    # non_key_history_counter 记录连续非关键历史数量，遇到关键历史或 task 边界后重置。
    non_key_history_counter = 0

    # active_session_index 记录当前流式上下文属于哪个 session；切换 session 时要重置上下文。
    active_session_index: int | None = None

    # active_task_text 记录当前流式上下文最后一次写入的 task 文本。
    active_task_text: str | None = None

    # completed_task_texts 只保存已切换离开的任务，后续会折叠进 system message。
    completed_task_texts: list[str] = []

    # continuous_segment_id 标记稳定前缀段；新 session 或 compact 后必须切 batch。
    continuous_segment_id = -1

    # ------------------------------- 按时间顺序构造训练样本 -------------------------------
    # 逐个 turn 构造样本；即使 turn 不监督，也会追加进历史上下文。
    for turn in turns:
        # ------------------------------- 维护 session/task 流式前缀 -------------------------------
        # 新 session 不能复用上一个 session 的历史，先清空可截断历史和任务摘要状态。
        if active_session_index != int(turn.session_index):
            # 新 session 的历史和 KV prefix 不能与上一 session 共享，开启新的稳定段。
            continuous_segment_id += 1

            # history_entries 只描述当前 session 内已经发生的 observation/action；跨 session 复用会污染上下文。
            history_entries = []

            # base_context_ids 从当前 session 的 system prompt 开始，后续只在压缩事件发生时更新。
            base_context_ids = fixed_session_base_ids(
                text_tokenizer,
                system_prompt=config.system_prompt,
                completed_task_texts=(),
            )

            # history_token_count 跟随 history_entries 清零。
            history_token_count = 0

            # 新 session 是新的历史流，非关键抽样计数也必须重新开始。
            non_key_history_counter = 0

            # active_session_index 切到当前 turn 所属 session，后续同 session turn 会继续累积历史。
            active_session_index = int(turn.session_index)

            # active_task_text 重置为 None，保证当前 session 的第一个 task 会重新写入 user message。
            active_task_text = None

            # completed_task_texts 只总结当前 session 内已完成任务，新 session 必须从空摘要开始。
            completed_task_texts = []

        # task 文本变化表示上一个任务已经完成；完成任务折叠进 system，当前任务保留为 user message。
        if active_task_text != turn.task_text:
            if active_task_text is not None and active_task_text.strip():
                completed_task_texts.append(active_task_text.strip())

            active_task_text = turn.task_text

            # task user message 是关键历史边界，作为流式 entry 追加，而不是每个样本重建 base。
            task_entry = task_history_entry(text_tokenizer, turn.task_text)

            # task entry 必须直接写入流式历史，保证后续样本能看到“当前任务从这里开始”的 user 边界。
            history_entries.append(task_entry)

            # history_token_count 与 history_entries 同步维护，后续判断是否超过 max_context_tokens 时直接使用。
            history_token_count += len(task_entry.ids)

            # task 边界会打断非关键帧抽样周期；后续非关键历史重新从当前任务开始计数。
            non_key_history_counter = 0

        # ------------------------------- 构造当前 turn 的文本与目标 token -------------------------------
        # target_ids 是当前 assistant 输出：可选意图标签 + action token + im_end。
        target_ids = assistant_target_ids(
            text_tokenizer,
            turn.assistant_intent_text,
            turn.action_token_ids
        )

        # 根据监督策略判断当前 turn 是否要产生训练样本。
        if turn_emits_training_sample(turn, config.supervision_policy):
            # ------------------------------- 拼接并截断上下文 -------------------------------
            # current_suffix_ids 是 Qwen 默认 tool_response 图像块和 assistant role start。
            current_suffix_ids = tool_response_message_ids(
                text_tokenizer,
                current_observation_content_ids(turn.current_image_token_count),
            ) + message_start_ids(text_tokenizer, "assistant")

            # context_token_budget 是扣除 target 后，本样本 context 最多可用 token 数。
            context_token_budget = max(1, config.max_context_tokens - len(target_ids))

            # 正常增长阶段不压缩历史；只有候选上下文超过上限时，才触发一次持久压缩。
            if len(base_context_ids) + history_token_count + len(current_suffix_ids) > context_token_budget:
                # compact 会重写 base/history 结构，不能与 compact 前样本放进同一个 continuous batch。
                continuous_segment_id += 1

                # 压缩事件会更新稳定 base：已完成任务折叠进 system，当前 task 仍作为 history entry 保留。
                base_context_ids = fixed_session_base_ids(
                    text_tokenizer,
                    system_prompt=config.system_prompt,
                    completed_task_texts=tuple(completed_task_texts),
                )

                # retained history 成为后续样本继续增长的新历史基线。
                history_entries = list(
                    compress_stream_history_for_context_budget(
                        tokenizer=text_tokenizer,
                        base_context_ids=base_context_ids,
                        history_entries=tuple(history_entries),
                        current_suffix_ids=current_suffix_ids,
                        max_context_tokens=context_token_budget,
                        history_context_ratio=config.history_context_ratio,
                        current_task_text=turn.task_text,
                    )
                )

                # 压缩后同步 history token 计数。
                history_token_count = sum(len(entry.ids) for entry in history_entries)

            # retained_entries 是当前持久历史状态的快照；sample 不常驻展开后的完整 context。
            retained_entries = tuple(history_entries)

            # history_frame_pairs/indices 只在 sample 构造时提取一次，避免 batch 阶段重复扫描 history_entries。
            history_frame_pairs, history_frame_indices = visual_history_from_entries(retained_entries)

            # 关闭历史视觉时，文本历史仍保留，但不向 batch 暴露 openpilot_like history metadata。
            if not config.include_history_visual_memory:
                history_frame_pairs = ()
                history_frame_indices = ()

            # current_context_suffix_token_count 是当前 Qwen native observation + assistant start 长度。
            current_context_suffix_token_count = len(current_suffix_ids)

            # continuous_prefix_token_count 是已经可提交到 base_state 的上下文长度。
            continuous_prefix_token_count = len(base_context_ids) + sum(len(entry.ids) for entry in retained_entries)

            # continuous_suffix_token_count 是本样本需要私有前向的 suffix 长度。
            continuous_suffix_token_count = current_context_suffix_token_count + len(target_ids)

            # ------------------------------- 写入监督样本 -------------------------------
            # 生成一个训练样本；历史视觉可按配置关闭但历史文本仍保留。
            samples.append(
                SessionTrainingSample(
                    turn=turn,
                    base_context_ids=base_context_ids,
                    history_entries=retained_entries,
                    history_frame_pairs=history_frame_pairs,
                    history_frame_indices=history_frame_indices,
                    current_suffix_ids=current_suffix_ids,
                    target_ids=target_ids,
                    continuous_prefix_token_count=continuous_prefix_token_count,
                    current_context_suffix_token_count=current_context_suffix_token_count,
                    continuous_suffix_token_count=continuous_suffix_token_count,
                    current_image_path=turn.current_frame_path,
                    continuous_segment_id=continuous_segment_id,
                    history_frame_height=config.history_frame_height,
                    history_frame_width=config.history_frame_width,
                )
            )

        # ------------------------------- 回写历史上下文 -------------------------------
        # 无论当前 turn 是否监督，都要把它写入历史，保证后续上下文完整。

        # marked_intention=True 表示 assistant 真实输出了非空意图；显式空 intention 和未设置 intention 都不算关键历史。
        marked_intention = (
                isinstance(turn.assistant_intent_text, str)
                and bool(turn.assistant_intent_text.strip())
        )

        if config.include_history_visual_memory:
            # 历史条目包含压缩视觉 tool_response、assistant role start 和 target 输出。
            history_entry = HistoryContextEntry(
                ids=tool_response_message_ids(
                    text_tokenizer,
                    history_observation_content_ids(),
                )  # 包含两条message, 上面是历史帧, role是user; 下面是assistant输出的action
                    + message_start_ids(text_tokenizer, "assistant")
                    + target_ids,
                frame_pair=(turn.previous_frame_path, turn.current_frame_path),
                frame_index=turn.source_step,
                force_keep=marked_intention,  # 标记是否是关键帧
                entry_kind=HistoryContextEntryKind.TURN,
                task_text=turn.task_text,
            )
        # 关闭历史视觉时仍保留 assistant target 文本，保证操作历史进入上下文。
        else:
            # frame_pair 留空，因为后续不会加载 history_clips。
            history_entry = HistoryContextEntry(
                ids=message_start_ids(text_tokenizer, "assistant") + target_ids,
                force_keep=marked_intention,
                entry_kind=HistoryContextEntryKind.TURN,
                task_text=turn.task_text,
            )

        # 非关键历史按持久 stride 抽样；关键历史无条件入栈并重置非关键计数。
        append_history, non_key_history_counter = should_append_history_entry(
            history_entry,
            sample_stride=history_sample_stride,
            non_key_counter=non_key_history_counter,
        )

        if append_history:
            # 只有真正入栈的历史条目才参与后续样本上下文和 token 计数。
            history_entries.append(history_entry)
            history_token_count += len(history_entry.ids)

    # ------------------------------- 校验并返回样本 -------------------------------
    # 过滤后仍没有样本时，说明 keyframe 策略或训练标注让本次选择无监督样本。
    if not samples:
        # 错误信息包含策略名，便于用户在 GUI 调整设置。
        raise ValueError(
            f"selected sessions contain no training samples for supervision_policy={config.supervision_policy}")

    # 返回不可变样本序列。
    return tuple(samples)


def build_session_training_batch(
        samples: Sequence[SessionTrainingSample],
        *,
        max_context_tokens: int,
        shared_prefix_token_count: int,
        shared_prefix_history_count: int,
        ignore_index: int = IGNORE_INDEX,
        pad_token_id: int = 248_044,
        loaded_history_start: int | None = None,
        loaded_prefix_token_count: int | None = None,
) -> GuiTextPairBatch:
    # 至少需要一个样本才能形成 batch。
    if not samples:
        # 空 batch 没有任何可训练 token。
        raise ValueError("samples cannot be empty")

    # prefix_len 由生产流 segment 元数据提供，避免在这里逐 token 推导。
    prefix_len = int(shared_prefix_token_count)

    # prefix_history_count 同样由生产流 segment 元数据提供。
    prefix_history_count = int(shared_prefix_history_count)

    # loaded_prefix_token_count 为 None 时构造完整 replay batch；非 None 时从已提交 prefix 后构造 delta/suffix。
    loaded_prefix_token_count = 0 if loaded_prefix_token_count is None else int(loaded_prefix_token_count)

    # packed_inputs 保存每个样本实际送入模型的 token 序列；delta 路径不包含已提交 prefix。
    packed_inputs: list[list[int]] = []

    # packed_labels 保存每个样本实际送入模型的 loss mask 后标签序列。
    packed_labels: list[list[int]] = []

    # full_context_lengths 保存完整坐标系下的 context 长度，用于 continuous metadata。
    full_context_lengths: list[int] = []

    # local_context_lengths 保存实际 input_ids 中、target 之前的上下文长度。
    local_context_lengths: list[int] = []

    # 逐样本打包 input_ids 和 labels。
    for sample in samples:
        # full_context_len 只通过组件长度求和，不展开完整 context_ids。
        full_context_len = session_sample_context_token_count(sample)

        # 完整样本长度用于校验 max_context_tokens，即使当前实际只构造 delta/suffix。
        full_input_len = full_context_len + len(sample.target_ids)

        # 单样本长度不能超过训练配置的最大上下文长度。
        if full_input_len > max_context_tokens:
            # 超长说明截断逻辑或配置有问题，不能静默裁剪 target。
            raise ValueError(f"packed input length {full_input_len} exceeds max_context_tokens {max_context_tokens}")

        # local_context_ids 从 loaded_prefix_token_count 后开始，避免重复展开已提交到 KV cache 的长前缀。
        local_context_ids = session_sample_context_ids_from_offset(sample, loaded_prefix_token_count)

        # input_ids 是本次实际模型输入：[local_context, target]。
        input_ids = tuple(local_context_ids) + tuple(sample.target_ids)

        # labels 的本地 context 部分全部忽略，不参与 loss。
        labels = [ignore_index] * len(local_context_ids)

        # target 部分只有 loss_enabled=True 时参与 loss；exclude 样本全部忽略。
        labels.extend(sample.target_ids if sample.turn.loss_enabled else [ignore_index] * len(sample.target_ids))

        # 保存当前样本 input_ids。
        packed_inputs.append(list(input_ids))

        # 保存当前样本 labels。
        packed_labels.append(labels)

        # 记录完整 context 长度。
        full_context_lengths.append(full_context_len)

        # 记录实际输入中的 context 长度。
        local_context_lengths.append(len(local_context_ids))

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

    # tensor_input_ids: [B, T] long。
    tensor_input_ids = torch.tensor(batch_input_ids, dtype=torch.long)

    # tensor_labels: [B, T] long，ignore_index 位置不参与 loss。
    tensor_labels = torch.tensor(batch_labels, dtype=torch.long)

    # attention_mask: [B, T] long，padding 位置为 0。
    attention_mask = torch.tensor(batch_attention, dtype=torch.long)

    # loaded_history_starts 标记每个样本从哪个历史 slot 开始实际加载视觉张量。
    loaded_history_starts = normalize_loaded_history_start_count(samples, loaded_history_start)

    # history_clips: [B, M_tail, 12, H/2, W/2] 或 None。
    history_clips, frame_indices, dt_buckets = build_history_batch_tensors(
        samples,
        loaded_history_starts=loaded_history_starts,
    )

    # pixel_values/image_grid_thw/mm_token_type_ids 描述当前 Qwen native 帧。
    pixel_values, image_grid_thw, mm_token_type_ids = (
        build_current_image_batch_tensors(samples, tensor_input_ids))

    # 返回完整 GuiTextPairBatch，训练循环会根据 continuous 字段切分 prefix/suffix。
    return GuiTextPairBatch(
        # ------------------------------- 文本 token 张量 -------------------------------
        # input_ids 是实际送入 Qwen 的本地序列；delta 路径下不包含已提交 prefix。
        input_ids=tensor_input_ids,
        # labels 与 input_ids 对齐，context/pad 位置使用 ignore_index。
        labels=tensor_labels,
        # attention_mask 标记真实 token 和右侧 padding。
        attention_mask=attention_mask,
        # context_lengths 是当前 input_ids 中 target 之前的本地 context 长度。
        context_lengths=tuple(local_context_lengths),
        # target_lengths 是每个样本参与监督的 assistant target 长度。
        target_lengths=tuple(len(sample.target_ids) for sample in samples),
        # target_chunk_starts 当前生产路径不切分 target，统一从 0 开始。
        target_chunk_starts=tuple(0 for _sample in samples),

        # ------------------------------- 历史视觉 memory 输入 -------------------------------
        # history_clips 是 openpilot_like 历史视觉帧对张量；已加载 prefix 对应的槽位会被裁掉。
        history_clips=history_clips,
        # frame_indices 与 history_clips 的 history slot 对齐。
        frame_indices=frame_indices,
        # dt_buckets 与 history_clips 的 history slot 对齐，当前由样本历史元数据派生。
        dt_buckets=dt_buckets,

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
            len(sample.history_frame_pairs) - prefix_history_count for sample in samples),
        # loaded_history_start_lengths 是本轮实际从哪个历史 slot 开始加载 history_clips。
        loaded_history_start_lengths=loaded_history_starts,

        # ------------------------------- safe commit 边界 -------------------------------
        # continuous_safe_commit_lengths 表示本 step 后最多可提交进 reusable prefix 的 token 边界。
        continuous_safe_commit_lengths=tuple(sample.continuous_prefix_token_count for sample in samples),
        # continuous_safe_commit_history_lengths 是 safe commit 边界对应的历史视觉 slot 数。
        continuous_safe_commit_history_lengths=tuple(len(sample.history_frame_pairs) for sample in samples),
    )


def session_sample_context_token_count(sample: SessionTrainingSample) -> int:
    # context 长度按 base/history/current suffix 组件求和，避免构造完整 context_ids tuple。
    return (
            len(sample.base_context_ids)
            + sum(len(entry.ids) for entry in sample.history_entries)
            + len(sample.current_suffix_ids)
    )


def session_sample_context_ids_from_offset(sample: SessionTrainingSample, start_token_count: int) -> tuple[int, ...]:
    # start_token_count 是完整 context 坐标系下已由 committed KV cache 覆盖的 token 数。
    start = int(start_token_count)

    # 起点不能为负。
    if start < 0:
        raise ValueError("start_token_count cannot be negative")

    # parts 保持 context 的真实流式顺序，但每个 part 都是已有 tuple 引用。
    parts = (
            (tuple(sample.base_context_ids),)
            + tuple(tuple(entry.ids) for entry in sample.history_entries)
            + (tuple(sample.current_suffix_ids),)
    )

    # total 是完整 context 长度。
    total = sum(len(part) for part in parts)

    # 起点最多等于 context 末尾。
    if start > total:
        raise ValueError(f"start_token_count {start} exceeds context length {total}")

    # offset 在遍历各组件时逐段扣减，直到找到实际开始位置。
    offset = start

    # output 只收集 start 之后的局部 context，不复制 start 之前的长历史。
    output: list[int] = []

    # 逐组件跳过已提交 prefix。
    for part in parts:
        # 当前组件完全落在已提交 prefix 内，直接跳过。
        if offset >= len(part):
            offset -= len(part)
            continue

        # 当前组件从 offset 处开始进入本次实际输入。
        output.extend(int(token_id) for token_id in part[offset:])

        # 后续组件全部保留。
        offset = 0

    # 返回局部 context token。
    return tuple(output)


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
    prefix_history_count = len(first.history_frame_pairs)

    # 返回无需重扫推导的共享前缀元数据。
    return prefix_len, prefix_history_count


def normalize_loaded_history_start_count(
        samples: Sequence[SessionTrainingSample],
        loaded_history_start: int | None,
) -> tuple[int, ...]:
    # 未指定时，每个样本都从第 0 个历史 slot 开始加载。
    start = 0 if loaded_history_start is None else int(loaded_history_start)

    # 起点不能为负。
    if start < 0:
        # 负起点会造成 Python 反向切片，必须禁止。
        raise ValueError("loaded_history_start cannot be negative")

    # starts 保存标准化后的整数起点；生产 batch 内每个 sample 使用同一个起点。
    starts: list[int] = []
    # 逐样本校验起点范围。
    for sample in samples:
        # 起点最多等于历史 slot 数，表示不再加载任何历史视觉。
        if start > len(sample.history_frame_pairs):
            # 超出 slot 数说明 cache/loaded history 计数和样本不一致。
            raise ValueError(
                "loaded history start exceeds available history slots: "
                f"start={start} slots={len(sample.history_frame_pairs)}"
            )
        # 保存合法起点。
        starts.append(start)
    # 返回不可变起点序列。
    return tuple(starts)


def turn_emits_training_sample(turn: SessionTrainingTurn, supervision_policy: str) -> bool:
    # all 策略下每个 turn 都生成训练样本，即使 loss 被 exclude 也会形成上下文样本。
    if supervision_policy == SUPERVISION_POLICY_ALL:
        # 直接保留当前 turn。
        return True

    # keyframes 策略只对有效且处在 keyframe 边界的 turn 做监督。
    if supervision_policy == SUPERVISION_POLICY_KEYFRAMES:
        # exclude 的 turn 仍会进历史，但不作为当前监督样本输出。
        return bool(turn.loss_enabled and turn.supervision_keyframe)

    # 其他策略没有定义，直接失败。
    raise ValueError(f"unsupported supervision_policy: {supervision_policy}")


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
        # 空任务仍会被 GUI_TASK token 包裹，保持结构稳定。
        return ""

    # user_instruction 是当前模型需要执行的用户任务。
    return str(segment.get("user_instruction", "")).strip()


def resolve_assistant_intent_text(session: Mapping[str, Any], step_index: int) -> str | None:
    # 单帧意图覆盖是唯一 assistant 意图来源。
    override = frame_intent_override_for_step(session, step_index)

    # 存在覆盖时，根据 mode 决定显式置空或使用覆盖文本。
    if override is not None:
        # mode=empty 表示人工明确要求输出空 <intention></intention>。
        return "" if override.get("mode") == "empty" else str(override.get("text", "")).strip()

    # 没有单帧覆盖时返回 None，target 不写 intention 标签。
    return None


def load_turns(
        session_dirs: tuple[Path, ...],
) -> tuple[tuple[SessionTrainingTurn, ...], tuple[SessionBoundary, ...]]:
    # ------------------------------- 初始化拼接状态 -------------------------------
    # turns 累积所有 session 拼接后的 transition。
    turns: list[SessionTrainingTurn] = []

    # boundaries 记录每个 session 在拼接时间轴里的范围。
    boundaries: list[SessionBoundary] = []

    # sequence_position_ms 是拼接长序列中的当前时间位置。
    sequence_position_ms = 0

    # sequence_index 是拼接长序列中的 transition 序号。
    sequence_index = 0

    # ------------------------------- 逐个读取 session -------------------------------
    # 按用户选择顺序读取多个 session。
    for session_index, session_dir in enumerate(session_dirs):
        # session 保存任务段、单帧覆盖、训练有效性和 action space 配置。
        session = load_recording_session(session_dir)

        # steps 是原始录制帧/输入状态序列。
        steps = tuple(iter_recording_steps(session_dir))

        # 少于两个 step 无法形成 current->target transition。
        if len(steps) < 2:
            # 仍然记录 session boundary，方便 GUI 显示空 session。
            boundaries.append(
                SessionBoundary(
                    session_index=session_index,
                    session_dir=session_dir,
                    session_id=session_id(session),
                    start_ms=sequence_position_ms,
                    end_ms=sequence_position_ms,
                    step_count=len(steps),
                    transition_count=0,
                )
            )
            # 当前 session 没有 turn，继续下一个 session。
            continue

        # session_start_ms 记录当前 session 在拼接时间轴的起点。
        session_start_ms = sequence_position_ms

        # resolved_action_space 决定动作 token 使用绝对坐标还是其他空间。
        resolved_action_space = resolve_action_space(session)

        # ------------------------------- 构造 current -> target transition -------------------------------
        # 相邻 step 组成一个训练 turn：current observation -> target action。
        for current, target in zip(steps, steps[1:]):
            # step_index 是 current 的原始 step 下标。
            step_index = int(current["step_index"])

            # target_step_index 是下一状态 step 下标。
            target_step_index = int(target["step_index"])

            # dt_ms 至少为 1，避免时间 bucket 和动作 token 出现 0/负间隔。
            dt_ms = max(1, int(target["timestamp_ms"]) - int(current["timestamp_ms"]))

            # current_frame 是当前 Qwen native 图像帧元数据。
            current_frame = current["frame"]

            # previous_frame 与 current_frame 组成历史视觉帧对；第 0 帧用自身兜底。
            previous_frame = current_frame if step_index <= 0 else steps[step_index - 1]["frame"]

            # assistant_intent_text 是当前 action 前的意图文本。
            assistant_intent_text = resolve_assistant_intent_text(session, step_index)

            # action_ids 描述 current input_state 到 target input_state 的 GUI 操作。
            action_ids = input_state_target_action_token_ids(
                target["input_state"],
                current_input_state=current["input_state"],
                dt_ms=dt_ms,
                action_space=resolved_action_space,
            )

            # ------------------------------- 计算监督边界 -------------------------------
            # semantic_reason 记录当前帧是否任务边界或标注帧。
            semantic_reason = semantic_keyframe_reason(session, step_index)

            # keyframe 标记当前 transition 是否是边缘监督点。
            keyframe, keyframe_reason = supervision_keyframe_for_transition(
                current_input_state=current["input_state"],
                target_input_state=target["input_state"],
                semantic_keyframe_reason=semantic_reason,
            )

            # ------------------------------- 写入训练 turn -------------------------------
            # 创建训练 turn，后续 sample 构造会决定是否监督该 turn。
            turns.append(
                SessionTrainingTurn(
                    sequence_index=sequence_index,
                    session_index=session_index,
                    session_dir=session_dir,
                    session_id=session_id(session),
                    source_step=step_index,
                    target_step=target_step_index,
                    timestamp_ms=int(current["timestamp_ms"]),
                    sequence_position_ms=sequence_position_ms,
                    dt_ms=dt_ms,
                    task_text=resolve_task_text(session, step_index),
                    assistant_intent_text=assistant_intent_text,
                    action_token_ids=action_ids,
                    training_mode=resolve_training_mode(session, step_index),
                    current_frame_path=str(current_frame["path"]),
                    previous_frame_path=str(previous_frame["path"]),
                    current_image_token_count=current_image_token_count(current_frame),
                    supervision_keyframe=keyframe,
                    supervision_reason=keyframe_reason,
                )
            )

            # transition 序号前进一个。
            sequence_index += 1

            # 拼接时间轴按当前 transition 的 dt 前进。
            sequence_position_ms += dt_ms

        # ------------------------------- 记录 session 边界 -------------------------------
        # 当前 session 处理完后记录它在拼接序列中的边界。
        boundaries.append(
            SessionBoundary(
                session_index=session_index,
                session_dir=session_dir,
                session_id=session_id(session),
                start_ms=session_start_ms,
                end_ms=sequence_position_ms,
                step_count=len(steps),
                transition_count=max(0, len(steps) - 1),
            )
        )

    # ------------------------------- 返回不可变结果 -------------------------------
    # 返回不可变 turn 列表和 session boundary 列表。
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


def encode_text(tokenizer: TextTokenizer, text: str) -> tuple[int, ...]:
    # 普通文本先 strip，避免首尾空白意外产生 token。
    text = text.strip()

    # 空文本不产生 token。
    if not text:
        # 返回空 tuple，便于和其他 token tuple 拼接。
        return ()

    # strip 模式进入缓存，避免大量重复任务/意图文本重复编码。
    return cached_tokenizer_encode(tokenizer, text, mode="strip")


def encode_raw_text(tokenizer: TextTokenizer, text: str) -> tuple[int, ...]:
    # raw 文本保留换行等格式，适合 role header 和 message end。
    if not text:
        # 空 raw 文本返回空 tuple。
        return ()
    # raw 模式单独缓存，避免和 strip 模式混淆。
    return cached_tokenizer_encode(tokenizer, text, mode="raw")


def cached_tokenizer_encode(tokenizer: TextTokenizer, text: str, *, mode: str) -> tuple[int, ...]:
    # key 包含 tokenizer 对象 id，防止不同词表共用缓存。
    key = (id(tokenizer), mode, text)

    # cached 是此前编码出的 token tuple。
    cached = _TOKENIZER_ENCODE_CACHE.get(key)

    # 命中缓存时直接返回。
    if cached is not None:
        # tuple 不可变，可以安全复用。
        return cached

    # 调用 tokenizer.encode，并显式禁止 tokenizer 自动加特殊 token。
    encoded = (
        tuple(int(token_id) for token_id in tokenizer.encode(text, add_special_tokens=False)))

    # 写入进程内缓存。
    _TOKENIZER_ENCODE_CACHE[key] = encoded

    # 返回编码结果。
    return encoded


def message_start_ids(tokenizer: TextTokenizer, role: str) -> tuple[int, ...]:
    # Qwen chat message 以 im_start + role + newline 开始。
    return (QWEN_IM_START_TOKEN_ID,) + encode_raw_text(tokenizer, f"{role}\n")


def message_end_ids(tokenizer: TextTokenizer) -> tuple[int, ...]:
    # Qwen chat message 以 im_end + newline 结束。
    return (QWEN_IM_END_TOKEN_ID,) + encode_raw_text(tokenizer, "\n")


def message_ids(tokenizer: TextTokenizer, role: str, content_ids: Sequence[int]) -> tuple[int, ...]:
    # 完整 message = start(role) + content + end。
    return (
            message_start_ids(tokenizer, role) +
            tuple(int(token_id) for token_id in content_ids) +
            message_end_ids(tokenizer)
    )


def fixed_session_prefix_ids(
        tokenizer: TextTokenizer,
        *,
        system_prompt: str,
        completed_task_texts: Sequence[str],
        current_task_text: str,
) -> tuple[int, ...]:
    # 保留兼容调试入口：system/base + 当前 task。
    system_ids = fixed_session_base_ids(
        tokenizer,
        system_prompt=system_prompt,
        completed_task_texts=completed_task_texts,
    )

    # 当前任务必须作为 user message 固定保留，不能被近端历史截断逻辑删除。
    current_task_ids = message_ids(
        tokenizer,
        "user",
        task_content_ids(tokenizer, current_task_text),
    )

    # 返回不可截断前缀。
    return system_ids + current_task_ids


def fixed_session_base_ids(
        tokenizer: TextTokenizer,
        *,
        system_prompt: str,
        completed_task_texts: Sequence[str],
) -> tuple[int, ...]:
    # base 只包含 system 和压缩后的已完成任务摘要；当前 task 作为流式 history entry 保留。
    return message_ids(
        tokenizer,
        "system",
        encode_text(tokenizer, system_prompt_with_completed_tasks(system_prompt, completed_task_texts)),
    )


def task_history_entry(tokenizer: TextTokenizer, task_text: str) -> HistoryContextEntry:
    # user task 是关键历史边界，压缩前作为流式条目存在，压缩后可折叠进 system 摘要。
    return HistoryContextEntry(
        ids=message_ids(
            tokenizer,
            "user",
            task_content_ids(tokenizer, task_text),
        ),
        force_keep=True,
        entry_kind=HistoryContextEntryKind.TASK,
        task_text=task_text,
    )


def system_prompt_with_completed_tasks(system_prompt: str, completed_task_texts: Sequence[str]) -> str:
    # completed 只保留非空任务文本，避免摘要里出现空条目。
    completed = tuple(text.strip() for text in completed_task_texts if text.strip())

    # 没有已完成任务时，保持原始 system prompt。
    if not completed:
        return system_prompt

    # 已完成任务折叠到 system，给模型保留全局流程但不重复保存完整远端交互。
    lines = [system_prompt.strip(), "", "已完成任务:"]
    lines.extend(f"{index}. {task_text}" for index, task_text in enumerate(completed, start=1))
    return "\n".join(lines).strip()


def tool_response_message_ids(tokenizer: TextTokenizer, content_ids: Sequence[int]) -> tuple[int, ...]:
    # Qwen chat_template 的 tool role 会渲染为 user message 内的 <tool_response> 块。
    return (
        # 外层仍使用 Qwen 原生 user role，避免引入模型未预训练过的新 role 名称。
            message_start_ids(tokenizer, "user") +

            # <tool_response> 是 Qwen chat_template 约定的工具返回起始文本。
            encode_raw_text(tokenizer, QWEN_TOOL_RESPONSE_BEGIN_TEXT) +

            # content_ids 放入真实 observation 内容，例如 Qwen 原生图像 token 或 GUI visual memory token。
            tuple(int(token_id) for token_id in content_ids) +

            # </tool_response> 结束工具返回块，防止后续 assistant role start 被当成工具内容。
            encode_raw_text(tokenizer, QWEN_TOOL_RESPONSE_END_TEXT) +

            # message_end 写入 <|im_end|>\n，结束当前 user/tool_response message。
            message_end_ids(tokenizer)
    )


def task_content_ids(tokenizer: TextTokenizer, task_text: str) -> tuple[int, ...]:
    # task 内容只用 GUI_TASK 包裹；Qwen message 本身已经提供外层上下文边界。
    return (GUI_TASK_BEGIN,) + encode_text(tokenizer, task_text) + (GUI_TASK_END,)


def current_observation_content_ids(image_token_count: int) -> tuple[int, ...]:
    # 当前 Qwen native 图像必须至少有一个 image_pad token。
    if image_token_count <= 0:
        # 非正 token 数说明 frame 尺寸或 Qwen grid 计算异常。
        raise ValueError("image_token_count must be positive")

    # 当前 observation 直接使用 Qwen 原生 vision_start/image_pad/vision_end。
    return (
        QWEN_VISION_START_TOKEN_ID,
        *((QWEN_NATIVE_IMAGE_TOKEN_ID,) * int(image_token_count)),
        QWEN_VISION_END_TOKEN_ID,
    )


def history_observation_content_ids() -> tuple[int, ...]:
    # 历史 observation 直接写 openpilot_like 视觉 memory 占位。
    return history_observation_ids()


def assistant_target_ids(tokenizer: TextTokenizer,
                         intent_text: str | None,
                         action_token_ids: Sequence[int]) -> tuple[int, ...]:
    # action_ids 是已经生成好的 GUI action token 序列。
    action_ids = tuple(int(token_id) for token_id in action_token_ids)

    # intent_text=None 表示没有人工意图标注，target 从 action 直接开始。
    if intent_text is None:
        # action 后仍写 message end，结束 assistant 输出。
        return action_ids + message_end_ids(tokenizer)

    # intent_ids 是 action 前的自然语言意图 token；空字符串会得到空 token 序列。
    intent_ids = encode_text(tokenizer, intent_text)

    # intention_ids 用新增 <intention> 标签包裹意图文本；显式空意图保留 begin/end。
    intention_ids = (INTENTION_BEGIN_TOKEN_ID,) + tuple(intent_ids) + (INTENTION_END_TOKEN_ID,)

    # intention 后加换行，再接 action token 和 im_end。
    return intention_ids + encode_raw_text(tokenizer, "\n") + action_ids + message_end_ids(tokenizer)


def history_observation_ids() -> tuple[int, ...]:
    # 历史视觉以 memory begin/end 包裹；每个槽位只保留 memory pad。
    return (
        GUI_VISUAL_MEMORY_BEGIN,
        GUI_FRAME_MEMORY_PAD,
        GUI_VISUAL_MEMORY_END,
    )


def select_retained_history_entries(
        *,
        base_context_ids: tuple[int, ...],
        history_entries: tuple[HistoryContextEntry, ...],
        current_suffix_ids: tuple[int, ...],
        max_context_tokens: int,
        history_context_ratio: float,
) -> tuple[HistoryContextEntry, ...]:
    # fixed_budget 是 system/当前任务/current observation 这些不可删除部分的 token 数。
    fixed_budget = len(base_context_ids) + len(current_suffix_ids)

    # 固定部分已经超预算时，只能返回固定部分并删除全部历史。
    if fixed_budget > max_context_tokens:
        # 这里不裁剪 system、current task 或 current observation，历史全部删除。
        return ()

    # max_history_tokens 是历史最多占总上下文的比例预算；无论完整历史是否放得下都遵守该上限。
    max_history_tokens = max(0, int(max_context_tokens * history_context_ratio))

    # available_history 还要受固定部分剩余空间约束。
    available_history = max(0, min(max_history_tokens, max_context_tokens - fixed_budget))

    # force_keep_entries 是必须进入历史栈的关键历史，例如带真实 intention 的 assistant 输出及其前置 tool observation。
    force_keep_entries = tuple(entry for entry in history_entries if entry.force_keep)

    # force_keep_tokens 先占用历史预算，避免后续近端历史截断把远端关键历史挤掉。
    force_keep_tokens = sum(len(entry.ids) for entry in force_keep_entries)

    # 如果关键历史自身已经超过预算，继续静默丢弃会破坏标注意图语义，直接要求提高上下文或历史比例。
    if force_keep_tokens > available_history:
        raise RuntimeError(
            "Key history entries exceed history token budget: "
            f"required={force_keep_tokens} available={available_history}"
        )

    # retained_indices 记录最终保留的 history_entries 下标，先加入全部关键历史。
    retained_indices = {index for index, entry in enumerate(history_entries) if entry.force_keep}

    # retained_tokens 统计已保留历史 token 数，初始值为关键历史消耗。
    retained_tokens = force_keep_tokens

    # 从最近历史向更早历史补充非关键历史，使用关键历史之外的剩余预算。
    for index in range(len(history_entries) - 1, -1, -1):
        if index in retained_indices:
            # 关键历史已经保留，不重复计入预算。
            continue

        # entry 是当前候选非关键历史条目。
        entry = history_entries[index]

        # entry_len 是当前历史条目的 token 数。
        entry_len = len(entry.ids)

        # 加上该条会超出历史预算时跳过，继续尝试更早但可能更短的历史条目。
        if retained_tokens + entry_len > available_history:
            continue

        # 记录当前非关键历史条目，最终会按时间顺序恢复排列。
        retained_indices.add(index)

        # 累计已保留 token 数。
        retained_tokens += entry_len

    # 按原始时间顺序恢复 retained entries，保证模型看到的上下文顺序仍然正确。
    return tuple(history_entries[index] for index in sorted(retained_indices))


def compress_stream_history_for_context_budget(
        *,
        tokenizer: TextTokenizer,
        base_context_ids: tuple[int, ...],
        history_entries: tuple[HistoryContextEntry, ...],
        current_suffix_ids: tuple[int, ...],
        max_context_tokens: int,
        history_context_ratio: float,
        current_task_text: str,
) -> tuple[HistoryContextEntry, ...]:
    # 压缩时 task 文字由 system 摘要和当前 task entry 承载，历史选择只处理真实 turn 条目。
    turn_entries = tuple(entry for entry in history_entries if entry.entry_kind != HistoryContextEntryKind.TASK)

    # 当前 task 必须作为 user message 保留，保证压缩段之后的当前目标仍然明确。
    current_task_entry = task_history_entry(tokenizer, current_task_text)

    # 选择 turn 历史时，把当前 task entry 计入不可裁剪前缀预算。
    retained_turn_entries = select_retained_history_entries(
        base_context_ids=tuple(base_context_ids) + tuple(current_task_entry.ids),
        history_entries=turn_entries,
        current_suffix_ids=current_suffix_ids,
        max_context_tokens=max_context_tokens,
        history_context_ratio=history_context_ratio,
    )

    # 已完成任务的 retained turn 放在当前 task 之前，当前任务内 retained turn 放在当前 task 之后。
    previous_task_entries = tuple(entry for entry in retained_turn_entries if entry.task_text != current_task_text)
    current_task_entries = tuple(entry for entry in retained_turn_entries if entry.task_text == current_task_text)

    # 返回压缩后的持久历史状态，后续样本会在此基础上继续追加。
    return previous_task_entries + (current_task_entry,) + current_task_entries


def truncate_context_with_history_entries(
        *,
        base_context_ids: tuple[int, ...],
        history_entries: tuple[HistoryContextEntry, ...],
        current_suffix_ids: tuple[int, ...],
        max_context_tokens: int,
        history_context_ratio: float,
) -> tuple[tuple[int, ...], tuple[HistoryContextEntry, ...]]:
    # retained_entries 只选择历史条目，不在 sample 构造路径里复制完整历史 token。
    retained_entries = select_retained_history_entries(
        base_context_ids=base_context_ids,
        history_entries=history_entries,
        current_suffix_ids=current_suffix_ids,
        max_context_tokens=max_context_tokens,
        history_context_ratio=history_context_ratio,
    )

    # retained_context 是最终训练 context。
    retained_context = (
            tuple(base_context_ids)
            + tuple(token_id for entry in retained_entries for token_id in entry.ids)
            + tuple(current_suffix_ids)
    )

    # 返回截断后的 context 和对应历史 entry。
    return retained_context, retained_entries


def build_history_tensors(
        sample: SessionTrainingSample,
) -> tuple[torch.Tensor | None, torch.LongTensor | None, torch.LongTensor | None]:
    # 没有历史帧时，openpilot_like 视觉分支不需要输入张量。
    if not sample.history_frame_pairs:
        # 三个 None 分别对应 clips、frame_indices、dt_buckets。
        return None, None, None
    # clips 暂存每个历史帧对转换后的 12 通道 YUV420 数据，单项形状为 [12, H/2, W/2]。
    clips = []
    # 逐个历史帧对加载 previous/current RGB 帧。
    for previous_path, current_path in sample.history_frame_pairs:
        # previous 是上一帧 RGB，形状 [H, W, 3]。
        previous = load_history_rgb(
            sample.turn.session_dir / previous_path,
            height=sample.history_frame_height,
            width=sample.history_frame_width,
        )
        # current 是当前历史帧 RGB，形状 [H, W, 3]。
        current = load_history_rgb(
            sample.turn.session_dir / current_path,
            height=sample.history_frame_height,
            width=sample.history_frame_width,
        )
        # rgb_pair_to_yuv420_12ch 把两帧打包为 [12, H/2, W/2]，供 openpilot_like encoder 使用。
        clips.append(rgb_pair_to_yuv420_12ch(previous, current))
    # clip_tensor: [1, M, 12, H/2, W/2]。
    clip_tensor = torch.from_numpy(np.stack(clips, axis=0)).unsqueeze(0)

    # frame_index_tensor: [1, M]，dtype=torch.long。
    frame_index_tensor = cast(
        torch.LongTensor,
        torch.tensor([sample.history_frame_indices], dtype=torch.long),
    )

    # dt_buckets 不再用于视觉 memory，保留 None 与 GuiTextPairBatch 字段兼容。
    dt_bucket_tensor: torch.LongTensor | None = None

    # 返回 clips=[1, M, 12, H/2, W/2]、frame_indices=[1, M]。
    return clip_tensor, frame_index_tensor, dt_bucket_tensor


def build_history_batch_tensors(
        samples: Sequence[SessionTrainingSample],
        *,
        loaded_history_starts: tuple[int, ...],
) -> tuple[torch.Tensor | None, torch.LongTensor | None, torch.LongTensor | None]:
    # 所有样本都没有历史帧时，openpilot_like 视觉分支不需要 batch 输入。
    if not any(sample.history_frame_pairs for sample in samples):
        # 三个 None 分别对应 clips、frame_indices、dt_buckets。
        return None, None, None

    # max_slots 是本 batch 中私有历史 suffix 的最大槽位数。
    max_slots = max(
        len(sample.history_frame_pairs) - int(start)
        for sample, start in zip(samples, loaded_history_starts, strict=True)
    )

    # 如果全部历史都已经在共享 prefix 中加载，则当前 suffix 不再需要视觉张量。
    if max_slots <= 0:
        # 返回 None，让训练侧跳过本轮 visual memory suffix 编码。
        return None, None, None

    # sample_shape 是单样本视觉 history suffix 形状 [M, 12, H/2, W/2]。
    sample_shape = (
        max_slots,
        12,
        samples[0].history_frame_height // 2,
        samples[0].history_frame_width // 2,
    )

    # batch_clips 是批量 openpilot_like 输入，形状 [B, M, 12, H/2, W/2]，空槽用 0 padding。
    batch_clips = np.zeros((len(samples), *sample_shape), dtype=np.uint8)

    # frame_indices 是每个 history slot 的源 step 序号，形状 [B, M]。
    frame_indices = np.zeros((len(samples), max_slots), dtype=np.int64)

    # 逐样本填充私有 history suffix。
    for batch_index, sample in enumerate(samples):
        # loaded_start 是该样本已由共享 prefix 覆盖的历史帧数量。
        loaded_start = int(loaded_history_starts[batch_index])

        # loaded_pairs 是本样本需要在 suffix 中实际编码的历史帧对。
        loaded_pairs = sample.history_frame_pairs[loaded_start:]

        # 逐个私有 history slot 加载并转换帧对。
        for slot_index, (previous_path, current_path) in enumerate(loaded_pairs):
            # previous 是当前 history slot 的上一帧 RGB，形状 [H, W, 3]。
            previous = load_history_rgb(
                sample.turn.session_dir / previous_path,
                height=sample.history_frame_height,
                width=sample.history_frame_width,
            )

            # current 是当前 history slot 的后一帧 RGB，形状 [H, W, 3]。
            current = load_history_rgb(
                sample.turn.session_dir / current_path,
                height=sample.history_frame_height,
                width=sample.history_frame_width,
            )

            # 写入 [B, M, 12, H/2, W/2] 的当前样本、当前 slot。
            batch_clips[batch_index, slot_index] = rgb_pair_to_yuv420_12ch(previous, current)

        # loaded_frame_indices 是与 loaded_pairs 对齐的源 step 序号列表。
        loaded_frame_indices = sample.history_frame_indices[loaded_start:]

        # 有实际 history suffix 时才写入 frame_indices。
        if loaded_frame_indices:
            # 写入 [B, M] 的前 len(loaded_frame_indices) 个槽位，尾部保持 padding 0。
            frame_indices[batch_index, : len(loaded_frame_indices)] = np.asarray(loaded_frame_indices, dtype=np.int64)

    # clip_tensor: [B, M, 12, H/2, W/2]。
    clip_tensor = torch.from_numpy(batch_clips)

    # frame_index_tensor: [B, M]，dtype=torch.long。
    frame_index_tensor = cast(
        torch.LongTensor,
        torch.from_numpy(frame_indices).to(dtype=torch.long),
    )

    # dt_buckets 不再用于视觉 memory，保留 None 与 GuiTextPairBatch 字段兼容。
    dt_bucket_tensor: torch.LongTensor | None = None

    # 返回 clips=[B, M, 12, H/2, W/2]、frame_indices=[B, M]。
    return clip_tensor, frame_index_tensor, dt_bucket_tensor


def build_current_image_tensors(
        sample: SessionTrainingSample,
        input_ids: torch.LongTensor,
) -> tuple[torch.Tensor, torch.LongTensor, torch.IntTensor]:
    # 延迟导入避免数据构造模块初始化时加载图像依赖。
    from guipilot.data.gui_action import _load_native_current_image

    # payload 包含 Qwen native vision 输入：pixel_values=[N, D]、image_grid_thw=[3]。
    payload = _load_native_current_image(
        sample.turn.session_dir / sample.current_image_path,
        image_token_id=sample.current_image_token_id,
    )
    # mm_token_type_ids 标记 input_ids 中哪些位置是当前图像 token，形状与 input_ids 相同。
    mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
    # 将等于 current_image_token_id 的位置标记为 1，供模型区分多模态 token。
    mm_token_type_ids[input_ids == sample.current_image_token_id] = 1
    # expected_image_tokens 是 Qwen grid 对应的 image_pad token 数，merge_size=2 时除以 4。
    expected_image_tokens = int(np.prod(payload["image_grid_thw"]) // 4)
    # actual_image_tokens 是最终 token 序列里真正出现的 image_pad token 数。
    actual_image_tokens = int((mm_token_type_ids == 1).sum().item())
    # 两者必须一致，否则文本序列和图像张量无法对齐。
    if expected_image_tokens != actual_image_tokens:
        # 抛错阻止错误样本进入训练。
        raise ValueError(
            f"current image token count mismatch: expected {expected_image_tokens}, got {actual_image_tokens}")
    # 返回 pixel_values=[N, D]、image_grid_thw=[1, 3]、mm_token_type_ids=input_ids.shape。
    return (
        torch.from_numpy(payload["pixel_values"]),
        torch.from_numpy(payload["image_grid_thw"]).to(dtype=torch.long).unsqueeze(0),
        mm_token_type_ids,
    )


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


@lru_cache(maxsize=768)
def load_history_rgb(path: Path, *, height: int = 768, width: int = 1344) -> np.ndarray:
    # 延迟导入 PIL，避免无图像测试路径提前加载图像库。
    from PIL import Image

    # 打开历史帧文件，并统一转换为 RGB。
    with Image.open(path) as image:
        # resized 是固定尺寸 RGB 图像，形状语义为 [height, width, 3]。
        resized = image.convert("RGB").resize((width, height), resample=Image.Resampling.BICUBIC)

        # frame 是 uint8 numpy 数组，形状 [H, W, 3]。
        frame = np.asarray(resized, dtype=np.uint8)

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
