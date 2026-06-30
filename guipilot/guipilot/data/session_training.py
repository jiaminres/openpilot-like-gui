from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from guipilot.capture import iter_recording_steps, load_recording_session
from guipilot.capture.preprocess import (
    QWEN_NATIVE_IMAGE_TOKEN_ID,
    qwen_smart_resize,
    rgb_pair_to_yuv420_12ch,
)
from guipilot.actions.parser import GUI_ACTION_BEGIN, GUI_ACTION_END
from guipilot.data.recording_session import input_state_target_action_token_ids
from guipilot.data.text_pair import GuiTextPairBatch, IGNORE_INDEX
from guipilot.inference.prompt import (
    GUI_CURRENT_IMAGE_BEGIN,
    GUI_CURRENT_IMAGE_END,
    GUI_CONTEXT_BEGIN,
    GUI_CONTEXT_END,
    GUI_FRAME_DT,
    GUI_FRAME_HIDDEN,
    GUI_FRAME_MEMORY_PAD,
    GUI_FRAME_SEP,
    GUI_TASK_BEGIN,
    GUI_TASK_END,
    GUI_VISUAL_MEMORY_BEGIN,
    GUI_VISUAL_MEMORY_END,
    gui_dt_bucket_index_for_ms,
    gui_dt_token_id_for_ms,
)
from guipilot.models.gui_tokens import INTENTION_BEGIN_TOKEN_ID, INTENTION_END_TOKEN_ID

DEFAULT_SYSTEM_PROMPT = "You are a GUI action model."
# 历史上下文超长时，默认最多保留 max_context_tokens 的 30% 给近端历史。
DEFAULT_HISTORY_CONTEXT_RATIO = 0.30
# all 表示每个相邻 step transition 都产生监督样本。
SUPERVISION_POLICY_ALL = "all"
# keyframes 表示只在按键/鼠标边缘和语义边界上产生监督样本。
SUPERVISION_POLICY_KEYFRAMES = "keyframes"
# 训练样本构造只允许这两个监督策略，避免脚本传入未定义策略。
SUPERVISION_POLICIES = (SUPERVISION_POLICY_ALL, SUPERVISION_POLICY_KEYFRAMES)
# Qwen chat 模板的 role 开始 token。
QWEN_IM_START_TOKEN_ID = 248_045
# Qwen chat 模板的 role 结束 token。
QWEN_IM_END_TOKEN_ID = 248_046
# Qwen 原生视觉块开始 token。
QWEN_VISION_START_TOKEN_ID = 248_053
# Qwen 原生视觉块结束 token。
QWEN_VISION_END_TOKEN_ID = 248_054
# 当前帧和历史帧在训练序列里使用 observation role。
QWEN_OBSERVATION_ROLE = "observation"

_SEQUENCE_MARKER_NAMES = {
    QWEN_IM_START_TOKEN_ID: "<|im_start|>",
    QWEN_IM_END_TOKEN_ID: "<|im_end|>",
    QWEN_VISION_START_TOKEN_ID: "<|vision_start|>",
    QWEN_VISION_END_TOKEN_ID: "<|vision_end|>",
    QWEN_NATIVE_IMAGE_TOKEN_ID: "<|image_pad|>",
    GUI_CONTEXT_BEGIN: "<|gui_context_begin|>",
    GUI_CONTEXT_END: "<|gui_context_end|>",
    GUI_TASK_BEGIN: "<|gui_task_begin|>",
    GUI_TASK_END: "<|gui_task_end|>",
    GUI_VISUAL_MEMORY_BEGIN: "<|gui_visual_memory_begin|>",
    GUI_VISUAL_MEMORY_END: "<|gui_visual_memory_end|>",
    GUI_FRAME_HIDDEN: "<|gui_frame_hidden|>",
    GUI_FRAME_DT: "<|gui_frame_dt|>",
    GUI_FRAME_MEMORY_PAD: "<|gui_frame_memory_pad|>",
    GUI_FRAME_SEP: "<|gui_frame_sep|>",
    GUI_CURRENT_IMAGE_BEGIN: "<|gui_current_image_begin|>",
    GUI_CURRENT_IMAGE_END: "<|gui_current_image_end|>",
    INTENTION_BEGIN_TOKEN_ID: "<intention>",
    INTENTION_END_TOKEN_ID: "</intention>",
    GUI_ACTION_BEGIN: "<|gui_action_begin|>",
    GUI_ACTION_END: "<|gui_action_end|>",
}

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
    # assistant_intent_text 是 action 前的意图文本，训练时会被 <intention> 包裹。
    assistant_intent_text: str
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
    # context_ids 是输入模型的上下文 token，包含 system/user/history/current observation/assistant start。
    context_ids: tuple[int, ...]
    # target_ids 是当前 assistant 监督输出，包含意图标签、action token 和 im_end。
    target_ids: tuple[int, ...]
    # continuous_prefix_token_count 是可被 base_state/KV cache 复用的共享前缀长度。
    continuous_prefix_token_count: int
    # current_context_suffix_token_count 是当前 observation + assistant start 的 token 长度。
    current_context_suffix_token_count: int
    # continuous_suffix_token_count 是当前样本私有 suffix 长度，即 current suffix + target。
    continuous_suffix_token_count: int
    # history_frame_pairs 保存历史 openpilot_like 帧对路径，顺序与历史 token 交错一致。
    history_frame_pairs: tuple[tuple[str, str], ...]
    # history_frame_indices 保存历史帧对应的 source_step 序号。
    history_frame_indices: tuple[int, ...]
    # history_dt_bucket_indices 保存历史帧时间间隔 bucket。
    history_dt_bucket_indices: tuple[int, ...]
    # current_image_path 是当前 Qwen native 图像帧路径。
    current_image_path: str
    # history_frame_height 是历史帧 resize 后输入 openpilot_like 的高度。
    history_frame_height: int = 768
    # history_frame_width 是历史帧 resize 后输入 openpilot_like 的宽度。
    history_frame_width: int = 1344
    # current_image_token_id 是 Qwen native 图像占位 token id。
    current_image_token_id: int = QWEN_NATIVE_IMAGE_TOKEN_ID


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

    # include_history_visual_memory 控制历史 observation 是否带 openpilot_like 视觉 memory。
    include_history_visual_memory: bool = True


    # supervision_policy 控制 all 或 keyframes 两种样本生成策略。
    supervision_policy: str = SUPERVISION_POLICY_ALL

    # system_prompt 是每个样本固定保留的 system role 文本。
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    # action_space 可覆盖 session.json 中记录的 action space。
    action_space: str | None = None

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
    # sequential=True 时按 cursor 顺序取样，适合生产 epoch 扫描。
    sequential: bool = False
    # _cursor 记录 sequential 模式下下一次读取的样本位置。
    _cursor: int = 0
    # _last_sample_indices 保存最近一次 batch 的样本下标，供 metrics 输出。
    _last_sample_indices: tuple[int, ...] = ()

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
            sequential: bool = False,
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
            sequential=sequential,
        )

    def batch_for_step(
            self,
            step: int,
            *,
            loaded_history_start_counts: Sequence[int] | None = None,
            loaded_history_start_count: int | None = None,
    ) -> GuiTextPairBatch:
        # step 不能为负，非 sequential 模式会用它计算样本起点。
        if step < 0:
            # 负 step 会产生难以解释的循环取样位置。
            raise ValueError("step cannot be negative")
        # 两个 loaded history 参数是同一含义的批量/标量形式，不能同时传入。
        if loaded_history_start_counts is not None and loaded_history_start_count is not None:
            # 同时传入会让每个样本的 history 起点不明确。
            raise ValueError("Use either loaded_history_start_counts or loaded_history_start_count, not both")
        # sequential 模式按 cursor 向后扫描，不在一个 micro batch 内跨 epoch wrap。
        if self.sequential:
            # start 是当前 epoch 内的读取起点。
            start = self._cursor % len(self.samples)
            # take 限制为当前 epoch 剩余样本数，避免 batch 内跨 session 序列尾部回绕。
            take = min(self.micro_batch_size, len(self.samples) - start)
            # indices 是本次 batch 使用的连续样本下标。
            indices = tuple(range(start, start + take))
        # 非 sequential 模式按 step * micro_batch_size 做可重复取样。
        else:
            # start 使用取模循环，适合测试反复取样。
            start = (step * self.micro_batch_size) % len(self.samples)
            # take 同样不让一个 batch 内跨尾部 wrap。
            take = min(self.micro_batch_size, len(self.samples) - start)
            # indices 是本次 batch 使用的样本下标。
            indices = tuple(range(start, start + take))
        # selected_samples 是本次要打包的样本，后续会据此计算真实共享 prefix。
        selected_samples = [self.samples[index] for index in indices]
        # 默认使用调用方传入的逐样本 history 起点。
        effective_loaded_starts = loaded_history_start_counts
        # 标量 loaded_history_start_count 会扩展成当前 batch 每个样本的起点。
        if loaded_history_start_count is not None:
            # 生成长度等于 batch size 的 history 起点 tuple。
            effective_loaded_starts = tuple(int(loaded_history_start_count) for _index in indices)
        # 计算 batch 内真实共享 prefix/history；上下文截断后不能继续复用更长的旧 base_state。
        shared_prefix_len, shared_history_count = _shared_continuous_prefix_metadata(selected_samples)
        # 如果调用方传入的已加载 history 起点超过当前共享 history，说明旧 reusable cache 已不适配当前 batch。
        if effective_loaded_starts is not None and any(
                int(start) > shared_history_count for start in effective_loaded_starts):
            # 清空 loaded starts，后续 continuous cache prepare 会重新 replay 当前 batch 的真实 prefix。
            effective_loaded_starts = None
        # 根据样本下标构造 GuiTextPairBatch。
        batch = build_session_training_batch(
            selected_samples,
            max_context_tokens=self.max_context_tokens,
            ignore_index=self.ignore_index,
            pad_token_id=self.pad_token_id,
            shared_prefix_token_count=shared_prefix_len,
            shared_prefix_history_count=shared_history_count,
            loaded_history_start_counts=effective_loaded_starts,
        )
        # 保存最近 batch 下标，供 metrics_for_last_batch 回看；只有 batch 构造成功才更新。
        self._last_sample_indices = indices
        # sequential cursor 只有在 batch 构造成功后才前进，避免异常重试跳过样本。
        if self.sequential:
            self._cursor += take
        # 返回构造完成的 batch。
        return batch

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


class DeterministicTextTokenizer:
    """在 Qwen 不可用时给测试使用的确定性 tokenizer。"""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # 测试 tokenizer 不使用外部特殊 token 自动添加。
        del add_special_tokens
        # 空文本编码为空 tuple/list，匹配真实 tokenizer 的常见行为。
        if not text:
            # 没有文本就没有 token。
            return []
        # 每个字符映射到稳定 token id，保证测试可复现且不依赖 Qwen 词表。
        return [1000 + (ord(char) % 60_000) for char in text]


@dataclass(frozen=True, slots=True)
class _HistoryContextEntry:
    # ids 是该历史 turn 写入文本上下文的 token 序列。
    ids: tuple[int, ...]
    # frame_pair 是 openpilot_like 历史视觉编码需要的 previous/current 帧路径。
    frame_pair: tuple[str, str]
    # frame_index 是该历史条目对应的 source_step。
    frame_index: int
    # dt_bucket_index 是该历史条目的时间间隔离散 bucket。
    dt_bucket_index: int


def inspect_session_training_sequence(session_dirs: Sequence[str | Path]) -> SessionTrainingSummary:
    # 先校验 session 目录，确保每个目录都有 session.json 和 steps.jsonl。
    dirs = _validate_session_dirs(session_dirs)
    # _load_turns 把多个 session 的相邻 step 转换成拼接长序列 turn。
    turns, boundaries = _load_turns(dirs)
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
        name = _SEQUENCE_MARKER_NAMES.get(int(token_id))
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
        tokenizer: TextTokenizer | None = None,
        config: SessionTrainingBuildConfig = SessionTrainingBuildConfig(),
        limit: int | None = None,
        sequential: bool = False,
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
        sequential=sequential,
    )


def build_session_training_samples(
        session_dirs: Sequence[str | Path],
        *,
        tokenizer: TextTokenizer | None = None,
        config: SessionTrainingBuildConfig = SessionTrainingBuildConfig(),
        limit: int | None = None,
) -> tuple[SessionTrainingSample, ...]:
    # 校验构造配置，保证上下文长度、历史比例和监督策略合法。
    config.validate()
    # limit 只允许正数，None 表示不截断。
    if limit is not None and limit <= 0:
        # 非正 limit 会让样本集合语义不明确。
        raise ValueError("limit must be positive when provided")
    # 校验并标准化 session 目录。
    dirs = _validate_session_dirs(session_dirs)
    # 从 steps.jsonl/session.json 读取所有 transition turn。
    turns, _boundaries = _load_turns(dirs, action_space=config.action_space)
    # limit 存在时只保留前 limit 个 transition，常用于测试/profile。
    if limit is not None:
        # 这里按拼接长序列顺序截断。
        turns = turns[:limit]
    # 没有 turn 说明 session 不足两个 step，无法生成 transition。
    if not turns:
        # 直接失败，让 GUI/CLI 给用户明确提示。
        raise ValueError("selected sessions contain no trainable turns")
    # tokenizer 为空时使用确定性测试 tokenizer。
    text_tokenizer = tokenizer or DeterministicTextTokenizer()
    # system_message_ids 固定保留在每个样本开头。
    system_message_ids = _message_ids(text_tokenizer, "system", _encode_text(text_tokenizer, config.system_prompt))
    # samples 累积最终可训练样本。
    samples: list[SessionTrainingSample] = []
    # history_entries 保存已经发生的历史 observation + assistant 输出。
    history_entries: list[_HistoryContextEntry] = []
    # 逐个 turn 构造样本；即使 turn 不监督，也会追加进历史上下文。
    for turn in turns:
        # task_message_ids 是当前 user task，上下文截断时固定保留。
        task_message_ids = _message_ids(text_tokenizer, "user", _task_content_ids(text_tokenizer, turn.task_text))
        # target_ids 是当前 assistant 输出：可选意图标签 + action token + im_end。
        target_ids = _assistant_target_ids(text_tokenizer, turn.assistant_intent_text, turn.action_token_ids)
        # 根据监督策略判断当前 turn 是否要产生训练样本。
        if _turn_emits_training_sample(turn, config.supervision_policy):
            # base_context 固定包含 system 和当前 user task。
            base_context = tuple(system_message_ids) + tuple(task_message_ids)
            # current_suffix_ids 是当前 observation 图像块和 assistant role start。
            current_suffix_ids = _message_ids(
                text_tokenizer,
                QWEN_OBSERVATION_ROLE,
                _current_observation_content_ids(turn.current_image_token_count),
            ) + _message_start_ids(text_tokenizer, "assistant")
            # 在 max_context_tokens 内保留固定上下文、近端历史和当前 observation。
            retained_context, retained_entries = _truncate_context_with_history_entries(
                base_context_ids=base_context,
                history_entries=tuple(history_entries),
                current_suffix_ids=current_suffix_ids,
                max_context_tokens=max(1, config.max_context_tokens - len(target_ids)),
                history_context_ratio=config.history_context_ratio,
            )
            # retained_pairs 与保留下来的历史 token 对齐，用于加载历史视觉 memory。
            retained_pairs = tuple(entry.frame_pair for entry in retained_entries)
            # retained_indices 保存保留历史对应的 source_step。
            retained_indices = tuple(entry.frame_index for entry in retained_entries)
            # retained_dt 保存保留历史对应的 dt bucket。
            retained_dt = tuple(entry.dt_bucket_index for entry in retained_entries)
            # current_context_suffix_token_count 是当前 Qwen native observation + assistant start 长度。
            current_context_suffix_token_count = len(current_suffix_ids)
            # continuous_prefix_token_count 是已经可提交到 base_state 的上下文长度。
            continuous_prefix_token_count = max(0, len(retained_context) - current_context_suffix_token_count)
            # continuous_suffix_token_count 是本样本需要私有前向的 suffix 长度。
            continuous_suffix_token_count = current_context_suffix_token_count + len(target_ids)

            # 生成一个训练样本；历史视觉可按配置关闭但历史文本仍保留。
            samples.append(
                SessionTrainingSample(
                    turn=turn,
                    context_ids=retained_context,
                    target_ids=target_ids,
                    continuous_prefix_token_count=continuous_prefix_token_count,
                    current_context_suffix_token_count=current_context_suffix_token_count,
                    continuous_suffix_token_count=continuous_suffix_token_count,
                    history_frame_pairs=retained_pairs if config.include_history_visual_memory else (),
                    history_frame_indices=retained_indices if config.include_history_visual_memory else (),
                    history_dt_bucket_indices=retained_dt if config.include_history_visual_memory else (),
                    current_image_path=turn.current_frame_path,
                    history_frame_height=config.history_frame_height,
                    history_frame_width=config.history_frame_width,
                )
            )

        # 无论当前 turn 是否监督，都要把它写入历史，保证后续上下文完整。
        if config.include_history_visual_memory:
            # 历史条目包含压缩视觉占位 observation、assistant role start 和 target 输出。
            history_entries.append(
                _HistoryContextEntry(
                    ids=_message_ids(
                        text_tokenizer,
                        QWEN_OBSERVATION_ROLE,
                        _history_observation_content_ids(turn.dt_ms),
                    )
                        + _message_start_ids(text_tokenizer, "assistant")
                        + target_ids,
                    frame_pair=(turn.previous_frame_path, turn.current_frame_path),
                    frame_index=turn.source_step,
                    dt_bucket_index=gui_dt_bucket_index_for_ms(max(1, turn.dt_ms)),
                )
            )
        # 关闭历史视觉时仍保留 assistant target 文本，保证操作历史进入上下文。
        else:
            # frame_pair 留空，因为后续不会加载 history_clips。
            history_entries.append(
                _HistoryContextEntry(
                    ids=_message_start_ids(text_tokenizer, "assistant") + target_ids,
                    frame_pair=("", ""),
                    frame_index=turn.source_step,
                    dt_bucket_index=gui_dt_bucket_index_for_ms(max(1, turn.dt_ms)),
                )
            )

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
        ignore_index: int = IGNORE_INDEX,
        pad_token_id: int = 248_044,
        shared_prefix_token_count: int | None = None,
        shared_prefix_history_count: int | None = None,
        loaded_history_start_counts: Sequence[int] | None = None,
) -> GuiTextPairBatch:
    # 至少需要一个样本才能形成 batch。
    if not samples:
        # 空 batch 没有任何可训练 token。
        raise ValueError("samples cannot be empty")
    # 自动模式下取 batch 内真实共同的 token/history 前缀，而不是盲用第一个样本的完整可提交 prefix。
    inferred_prefix_len, inferred_prefix_history_count = _shared_continuous_prefix_metadata(samples)
    # prefix_len 默认取第一个样本的可复用 continuous prefix 长度。
    prefix_len = int(inferred_prefix_len if shared_prefix_token_count is None else shared_prefix_token_count)
    # prefix_history_count 默认取第一个样本全部历史作为共享 history 前缀。
    prefix_history_count = int(
        inferred_prefix_history_count if shared_prefix_history_count is None else shared_prefix_history_count
    )
    # 多样本 continuous batch 必须共享相同文本前缀和历史视觉前缀。
    _validate_shared_continuous_prefix(
        samples,
        shared_prefix_token_count=prefix_len,
        shared_prefix_history_count=prefix_history_count,
    )
    # packed_inputs 保存每个样本的 context+target token 序列。
    packed_inputs: list[list[int]] = []
    # packed_labels 保存每个样本的 loss mask 后标签序列。
    packed_labels: list[list[int]] = []
    # 逐样本打包 input_ids 和 labels。
    for sample in samples:
        # input_ids 是完整模型输入：[context, target]。
        input_ids = tuple(sample.context_ids) + tuple(sample.target_ids)
        # 单样本长度不能超过训练配置的最大上下文长度。
        if len(input_ids) > max_context_tokens:
            # 超长说明截断逻辑或配置有问题，不能静默裁剪 target。
            raise ValueError(f"packed input length {len(input_ids)} exceeds max_context_tokens {max_context_tokens}")
        # labels 的 context 部分全部忽略，不参与 loss。
        labels = [ignore_index] * len(sample.context_ids)
        # target 部分只有 loss_enabled=True 时参与 loss；exclude 样本全部忽略。
        labels.extend(sample.target_ids if sample.turn.loss_enabled else [ignore_index] * len(sample.target_ids))
        # 保存当前样本 input_ids。
        packed_inputs.append(list(input_ids))
        # 保存当前样本 labels。
        packed_labels.append(labels)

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
    loaded_history_starts = _normalize_loaded_history_start_counts(samples, loaded_history_start_counts)
    # history_clips: [B, M_tail, 12, H/2, W/2] 或 None。
    history_clips, frame_indices, dt_buckets = _build_history_batch_tensors(
        samples,
        loaded_history_start_counts=loaded_history_starts,
    )

    # pixel_values/image_grid_thw/mm_token_type_ids 描述当前 Qwen native 帧。
    pixel_values, image_grid_thw, mm_token_type_ids = _build_current_image_batch_tensors(samples, tensor_input_ids)
    # 返回完整 GuiTextPairBatch，训练循环会根据 continuous 字段切分 prefix/suffix。
    return GuiTextPairBatch(
        input_ids=tensor_input_ids,
        labels=tensor_labels,
        attention_mask=attention_mask,
        context_lengths=tuple(len(sample.context_ids) for sample in samples),
        target_lengths=tuple(len(sample.target_ids) for sample in samples),
        target_chunk_starts=tuple(0 for _sample in samples),
        history_clips=history_clips,
        frame_indices=frame_indices,
        dt_buckets=dt_buckets,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        mm_token_type_ids=mm_token_type_ids,
        continuous_prefix_lengths=tuple(prefix_len for _sample in samples),
        continuous_suffix_lengths=tuple(
            len(sample.context_ids) - prefix_len + len(sample.target_ids) for sample in samples),
        current_context_suffix_lengths=tuple(len(sample.context_ids) - prefix_len for sample in samples),
        continuous_prefix_history_lengths=tuple(prefix_history_count for _sample in samples),
        continuous_suffix_history_lengths=tuple(
            len(sample.history_frame_pairs) - prefix_history_count for sample in samples),
        continuous_safe_commit_lengths=tuple(sample.continuous_prefix_token_count for sample in samples),
        continuous_safe_commit_history_lengths=tuple(len(sample.history_frame_pairs) for sample in samples),
        loaded_history_start_lengths=loaded_history_starts,
    )


def _shared_continuous_prefix_metadata(samples: Sequence[SessionTrainingSample]) -> tuple[int, int]:
    # 至少需要一个样本；调用方已经校验，这里保留防御以便单独测试 helper。
    if not samples:
        # 空序列没有共同 prefix。
        raise ValueError("samples cannot be empty")
    # token_prefix_cap 是所有样本都声明为可复用上下文的最短长度。
    token_prefix_cap = min(int(sample.continuous_prefix_token_count) for sample in samples)
    # common_token_prefix 是 context_ids 从开头逐 token 完全一致的长度。
    common_token_prefix = _common_token_prefix_length(tuple(sample.context_ids for sample in samples))
    # prefix_len 不能超过任一样本自己的 safe reusable prefix。
    prefix_len = min(token_prefix_cap, common_token_prefix)
    # 多样本 batch 至少要共享一个 token；否则应拆 batch，而不是构造含义不明的 continuous batch。
    if len(samples) > 1 and prefix_len <= 0:
        # 这通常说明 system/user 起始上下文都不同，不能共享 base_state。
        raise ValueError("continuous batch samples must share at least one prefix token")
    # 当 token prefix 被截断到任一样本 safe prefix 之前时，无法可靠判断其中包含了多少完整历史 entry。
    if prefix_len < token_prefix_cap:
        # 保守置 0，避免 prefix replay 中出现 memory pad token 与 history tensor 数量不一致。
        return prefix_len, 0
    # token prefix 覆盖到最短 safe prefix 时，history 可以按真实历史帧元数据取共同前缀。
    return prefix_len, _common_history_prefix_length(samples)


def _common_token_prefix_length(rows: Sequence[Sequence[int]]) -> int:
    # 没有行时共同长度为 0。
    if not rows:
        # 调用方一般不会传空。
        return 0
    # max_len 先取最短行长度，避免越界。
    max_len = min(len(row) for row in rows)
    # 逐 token 比较所有行。
    for offset in range(max_len):
        # expected 是第 0 行当前 token。
        expected = rows[0][offset]
        # 任一行不同则当前 offset 就是共同前缀长度。
        if any(row[offset] != expected for row in rows[1:]):
            # 返回第一个不一致位置。
            return offset
    # 所有最短长度内 token 都一致。
    return max_len


def _common_history_prefix_length(samples: Sequence[SessionTrainingSample]) -> int:
    # history_cap 是所有样本历史槽位的最短长度。
    history_cap = min(len(sample.history_frame_pairs) for sample in samples)
    # 逐 history slot 比较 frame pair、frame index 和 dt bucket。
    for offset in range(history_cap):
        # 第 0 行作为基准。
        expected_pair = samples[0].history_frame_pairs[offset]
        expected_index = samples[0].history_frame_indices[offset]
        expected_dt = samples[0].history_dt_bucket_indices[offset]
        # 任一元数据不同则停止。
        if any(
                sample.history_frame_pairs[offset] != expected_pair
                or sample.history_frame_indices[offset] != expected_index
                or sample.history_dt_bucket_indices[offset] != expected_dt
                for sample in samples[1:]
        ):
            # 返回第一个不一致历史槽位。
            return offset
    # 全部最短历史都一致。
    return history_cap


def _normalize_loaded_history_start_counts(
        samples: Sequence[SessionTrainingSample],
        loaded_history_start_counts: Sequence[int] | None,
) -> tuple[int, ...]:
    # 未指定时，每个样本都从第 0 个历史 slot 开始加载。
    if loaded_history_start_counts is None:
        # 返回长度等于 batch size 的全 0 tuple。
        return tuple(0 for _sample in samples)
    # 每个样本必须有一个对应的历史加载起点。
    if len(loaded_history_start_counts) != len(samples):
        # 长度不匹配会让 history_clips 和样本行错位。
        raise ValueError("loaded_history_start_counts must have one entry per sample")
    # starts 保存标准化后的整数起点。
    starts: list[int] = []
    # 逐样本校验起点范围。
    for sample, raw_start in zip(samples, loaded_history_start_counts, strict=True):
        # start 是当前样本从哪个 history_frame_pairs 下标开始加载视觉张量。
        start = int(raw_start)
        # 起点不能为负。
        if start < 0:
            # 负起点会造成 Python 反向切片，必须禁止。
            raise ValueError("loaded_history_start_counts cannot contain negative values")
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


def _turn_emits_training_sample(turn: SessionTrainingTurn, supervision_policy: str) -> bool:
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


def _supervision_keyframe_for_transition(
        *,
        current_input_state: Mapping[str, Any],
        target_input_state: Mapping[str, Any],
        semantic_keyframe_reason: str,
) -> tuple[bool, str]:
    # reasons 收集当前 transition 作为 keyframe 的原因。
    reasons: list[str] = []
    # current_keys 是当前 step 按下的键集合。
    current_keys = _input_state_set(current_input_state, "keys_down")
    # target_keys 是下一 step 按下的键集合。
    target_keys = _input_state_set(target_input_state, "keys_down")
    # current_buttons 是当前 step 鼠标按键集合。
    current_buttons = _input_state_set(current_input_state, "mouse_buttons_down")
    # target_buttons 是下一 step 鼠标按键集合。
    target_buttons = _input_state_set(target_input_state, "mouse_buttons_down")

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
        # 追加语义边界原因，例如 intent_boundary/task_boundary。
        reasons.append(semantic_keyframe_reason)
    # 没有任何边界原因时，当前 transition 是 buffer 帧。
    if not reasons:
        # 返回 False，并标记为 buffer，表示可进入历史但默认不监督。
        return False, "buffer"
    # 返回 True 和拼接后的边界原因。
    return True, "+".join(reasons)


def _input_state_set(input_state: Mapping[str, Any], field: str) -> frozenset[str]:
    # raw_values 是 input_state 中的 keys_down 或 mouse_buttons_down。
    raw_values = input_state.get(field, ())
    # 字符串虽然是 Sequence，但这里应视为坏类型并返回空集合。
    if not isinstance(raw_values, Sequence) or isinstance(raw_values, (str, bytes)):
        # 非序列字段不能可靠解析成输入集合。
        return frozenset()
    # 将所有输入值转换为字符串，保证集合比较稳定。
    return frozenset(str(value) for value in raw_values)


def _semantic_keyframe_reason(session: Mapping[str, Any], step_index: int) -> str:
    # reasons 收集人工语义层面的 keyframe 原因。
    reasons: list[str] = []
    # frame_override 检查当前帧是否有单帧意图覆盖。
    frame_override = _frame_intent_override_for_step(session, step_index)
    # 非空单帧意图表示当前帧是人工指定语义边界。
    if frame_override is not None and str(frame_override.get("text", "")).strip():
        # 标记单帧意图边界。
        reasons.append("frame_intent")
    # intent segment 起止边界是可监督语义边界。
    if _step_is_segment_boundary(session.get("intent_segments", ()), step_index):
        # 标记意图段边界。
        reasons.append("intent_boundary")
    # task segment 起止边界也需要保留为 keyframe。
    if _step_is_segment_boundary(session.get("task_segments", ()), step_index):
        # 标记任务段边界。
        reasons.append("task_boundary")
    # 返回 + 拼接结果；空字符串表示没有语义边界。
    return "+".join(reasons)


def _step_is_segment_boundary(segments: Any, step_index: int) -> bool:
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
            mode=_validate_training_mode(str(override.get("mode", "include"))),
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
                mode=_validate_training_mode(str(segment.get("mode", "include"))),
                source="segment",
                reason=str(segment.get("reason", "")),
                notes=str(segment.get("notes", "")),
            )
    # 没有 frame override 或 segment 命中时，默认参与 loss。
    return TrainingMode(mode="include", source="default")


def resolve_task_text(session: Mapping[str, Any], step_index: int) -> str:
    # task_segments 决定当前 step 所属 user task。
    segment = _segment_for_step(session.get("task_segments", ()), step_index)
    # 没有 task segment 时返回空任务文本。
    if segment is None:
        # 空任务仍会被 GUI_CONTEXT/TASK token 包裹，保持结构稳定。
        return ""
    # user_instruction 是当前模型需要执行的用户任务。
    return str(segment.get("user_instruction", "")).strip()


def resolve_assistant_intent_text(session: Mapping[str, Any], step_index: int) -> str:
    # 单帧意图覆盖优先级高于 intent segment。
    override = _frame_intent_override_for_step(session, step_index)
    # 存在覆盖时，根据 mode 决定清空或使用覆盖文本。
    if override is not None:
        # mode=empty 表示人工明确要求该帧没有意图文本。
        return "" if override.get("mode") == "empty" else str(override.get("text", "")).strip()
    # 没有单帧覆盖时，使用当前 step 所属 intent segment。
    segment = _segment_for_step(session.get("intent_segments", ()), step_index)
    # 没有 intent segment 时返回空意图，target 只保留 action token。
    if segment is None:
        # 空意图不会生成 <intention> 标签。
        return ""
    # 返回去空白后的意图文本。
    return str(segment.get("text", "")).strip()


def _load_turns(
        session_dirs: tuple[Path, ...],
        *,
        action_space: str | None = None,
) -> tuple[tuple[SessionTrainingTurn, ...], tuple[SessionBoundary, ...]]:
    # turns 累积所有 session 拼接后的 transition。
    turns: list[SessionTrainingTurn] = []
    # boundaries 记录每个 session 在拼接时间轴里的范围。
    boundaries: list[SessionBoundary] = []
    # sequence_position_ms 是拼接长序列中的当前时间位置。
    sequence_position_ms = 0
    # sequence_index 是拼接长序列中的 transition 序号。
    sequence_index = 0
    # 按用户选择顺序读取多个 session。
    for session_index, session_dir in enumerate(session_dirs):
        # session 保存任务段、意图段、训练有效性和 action space 配置。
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
                    session_id=_session_id(session),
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
        resolved_action_space = _resolve_action_space(session, action_space)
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
            # semantic_keyframe_reason 来自意图/任务边界和单帧意图标注。
            semantic_keyframe_reason = _semantic_keyframe_reason(session, step_index)
            # action_ids 描述 current input_state 到 target input_state 的 GUI 操作。
            action_ids = input_state_target_action_token_ids(
                target["input_state"],
                current_input_state=current["input_state"],
                dt_ms=dt_ms,
                action_space=resolved_action_space,
            )
            # keyframe 标记当前 transition 是否是边缘监督点。
            keyframe, keyframe_reason = _supervision_keyframe_for_transition(
                current_input_state=current["input_state"],
                target_input_state=target["input_state"],
                semantic_keyframe_reason=semantic_keyframe_reason,
            )
            # 创建训练 turn，后续 sample 构造会决定是否监督该 turn。
            turns.append(
                SessionTrainingTurn(
                    sequence_index=sequence_index,
                    session_index=session_index,
                    session_dir=session_dir,
                    session_id=_session_id(session),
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
                    current_image_token_count=_current_image_token_count(current_frame),
                    supervision_keyframe=keyframe,
                    supervision_reason=keyframe_reason,
                )
            )
            # transition 序号前进一个。
            sequence_index += 1
            # 拼接时间轴按当前 transition 的 dt 前进。
            sequence_position_ms += dt_ms
        # 当前 session 处理完后记录它在拼接序列中的边界。
        boundaries.append(
            SessionBoundary(
                session_index=session_index,
                session_dir=session_dir,
                session_id=_session_id(session),
                start_ms=session_start_ms,
                end_ms=sequence_position_ms,
                step_count=len(steps),
                transition_count=max(0, len(steps) - 1),
            )
        )
    # 返回不可变 turn 列表和 session boundary 列表。
    return tuple(turns), tuple(boundaries)


def _validate_session_dirs(session_dirs: Sequence[str | Path]) -> tuple[Path, ...]:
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


def _segment_for_step(segments: Any, step_index: int) -> dict[str, Any] | None:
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


def _frame_intent_override_for_step(session: Mapping[str, Any], step_index: int) -> dict[str, Any] | None:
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
    # mode 控制使用文本还是显式清空意图。
    mode = str(override.get("mode", "text"))
    # empty 表示人工确认当前帧意图为空。
    if mode == "empty":
        # 返回标准化空意图覆盖。
        return {"mode": "empty", "text": ""}
    # 默认按 text 模式返回去空白后的覆盖文本。
    return {"mode": "text", "text": str(override.get("text", "")).strip()}


def _validate_training_mode(value: str) -> str:
    # 只接受 include/exclude，其他值回退 include 保持旧数据容错。
    return value if value in {"include", "exclude"} else "include"


def _resolve_action_space(session: Mapping[str, Any], override: str | None) -> str:
    # CLI/GUI 显式指定 action_space 时优先使用覆盖值。
    if override is not None:
        # 返回用户指定的 action space。
        return override
    # session["training"] 保存录制后标注的训练配置。
    training = session.get("training", {})
    # training 不是 Mapping 时回退默认绝对指针空间。
    if not isinstance(training, Mapping):
        # absolute_pointer 是当前稳定默认 action space。
        return "absolute_pointer"
    # 从 session training 配置读取 action_space。
    return str(training.get("action_space", "absolute_pointer"))


def _session_id(session: Mapping[str, Any]) -> str:
    # session payload 保存基础 session 元数据。
    payload = session.get("session", {})
    # payload 不是 Mapping 时无法读取 session_id。
    if not isinstance(payload, Mapping):
        # 返回空字符串，避免摘要构造失败。
        return ""
    # 返回 session_id 字段的字符串形式。
    return str(payload.get("session_id", ""))


def _current_image_token_count(frame: Mapping[str, Any]) -> int:
    # height 是原始当前帧高度。
    height = int(frame["height"])
    # width 是原始当前帧宽度。
    width = int(frame["width"])
    # grid_h/grid_w 是 Qwen smart resize 后的 patch 网格大小。
    grid_h, grid_w = _qwen_grid_hw(height=height, width=width)
    # Qwen merge_size=2 时 image_pad token 数为 patch 数除以 4。
    return int(grid_h * grid_w // 4)


def _qwen_grid_hw(*, height: int, width: int, patch_size: int = 16, merge_size: int = 2) -> tuple[int, int]:
    # resized_height/resized_width 是满足 Qwen factor 约束后的图像尺寸。
    resized_height, resized_width = qwen_smart_resize(height, width, factor=patch_size * merge_size)
    # 返回 patch 网格 [H/patch, W/patch]。
    return resized_height // patch_size, resized_width // patch_size


def _encode_text(tokenizer: TextTokenizer, text: str) -> tuple[int, ...]:
    # 普通文本先 strip，避免首尾空白意外产生 token。
    text = text.strip()
    # 空文本不产生 token。
    if not text:
        # 返回空 tuple，便于和其他 token tuple 拼接。
        return ()
    # strip 模式进入缓存，避免大量重复任务/意图文本重复编码。
    return _cached_tokenizer_encode(tokenizer, text, mode="strip")


def _encode_raw_text(tokenizer: TextTokenizer, text: str) -> tuple[int, ...]:
    # raw 文本保留换行等格式，适合 role header 和 message end。
    if not text:
        # 空 raw 文本返回空 tuple。
        return ()
    # raw 模式单独缓存，避免和 strip 模式混淆。
    return _cached_tokenizer_encode(tokenizer, text, mode="raw")


def _cached_tokenizer_encode(tokenizer: TextTokenizer, text: str, *, mode: str) -> tuple[int, ...]:
    # key 包含 tokenizer 对象 id，防止不同词表共用缓存。
    key = (id(tokenizer), mode, text)
    # cached 是此前编码出的 token tuple。
    cached = _TOKENIZER_ENCODE_CACHE.get(key)
    # 命中缓存时直接返回。
    if cached is not None:
        # tuple 不可变，可以安全复用。
        return cached
    # 调用 tokenizer.encode，并显式禁止 tokenizer 自动加特殊 token。
    encoded = tuple(int(token_id) for token_id in tokenizer.encode(text, add_special_tokens=False))
    # 写入进程内缓存。
    _TOKENIZER_ENCODE_CACHE[key] = encoded
    # 返回编码结果。
    return encoded


def _message_start_ids(tokenizer: TextTokenizer, role: str) -> tuple[int, ...]:
    # Qwen chat message 以 im_start + role + newline 开始。
    return (QWEN_IM_START_TOKEN_ID,) + _encode_raw_text(tokenizer, f"{role}\n")


def _message_end_ids(tokenizer: TextTokenizer) -> tuple[int, ...]:
    # Qwen chat message 以 im_end + newline 结束。
    return (QWEN_IM_END_TOKEN_ID,) + _encode_raw_text(tokenizer, "\n")


def _message_ids(tokenizer: TextTokenizer, role: str, content_ids: Sequence[int]) -> tuple[int, ...]:
    # 完整 message = start(role) + content + end。
    return _message_start_ids(tokenizer, role) + tuple(int(token_id) for token_id in content_ids) + _message_end_ids(
        tokenizer)


def _task_content_ids(tokenizer: TextTokenizer, task_text: str) -> tuple[int, ...]:
    # task 内容用 GUI_CONTEXT 和 GUI_TASK 包裹，便于模型区分任务说明。
    return (GUI_CONTEXT_BEGIN, GUI_TASK_BEGIN) + _encode_text(tokenizer, task_text) + (GUI_TASK_END, GUI_CONTEXT_END)


def _current_observation_content_ids(image_token_count: int) -> tuple[int, ...]:
    # 当前 Qwen native 图像必须至少有一个 image_pad token。
    if image_token_count <= 0:
        # 非正 token 数说明 frame 尺寸或 Qwen grid 计算异常。
        raise ValueError("image_token_count must be positive")
    # 当前 observation 包含 GUI 当前图像边界和 Qwen vision_start/image_pad/vision_end。
    return (
        GUI_CONTEXT_BEGIN,
        GUI_CURRENT_IMAGE_BEGIN,
        QWEN_VISION_START_TOKEN_ID,
        *((QWEN_NATIVE_IMAGE_TOKEN_ID,) * int(image_token_count)),
        QWEN_VISION_END_TOKEN_ID,
        GUI_CURRENT_IMAGE_END,
        GUI_CONTEXT_END,
    )


def _history_observation_content_ids(dt_ms: int) -> tuple[int, ...]:
    # 历史 observation 用 GUI_CONTEXT 包裹 openpilot_like 视觉 memory 占位。
    return (GUI_CONTEXT_BEGIN,) + _history_observation_ids(dt_ms) + (GUI_CONTEXT_END,)


def _assistant_target_ids(tokenizer: TextTokenizer, intent_text: str, action_token_ids: Sequence[int]) -> tuple[
    int, ...]:
    # intent_ids 是 action 前的自然语言意图 token。
    intent_ids = _encode_text(tokenizer, intent_text)
    # action_ids 是已经生成好的 GUI action token 序列。
    action_ids = tuple(int(token_id) for token_id in action_token_ids)
    # 空意图时不写 <intention> 标签，target 从 action 直接开始。
    if not intent_ids:
        # action 后仍写 message end，结束 assistant 输出。
        return action_ids + _message_end_ids(tokenizer)
    # intention_ids 用新增 <intention> 标签包裹意图文本。
    intention_ids = (INTENTION_BEGIN_TOKEN_ID,) + tuple(intent_ids) + (INTENTION_END_TOKEN_ID,)
    # 非空意图后加换行，再接 action token 和 im_end。
    return intention_ids + _encode_raw_text(tokenizer, "\n") + action_ids + _message_end_ids(tokenizer)


def _history_observation_ids(dt_ms: int) -> tuple[int, ...]:
    # 历史视觉以 memory begin/end 包裹，内部只有压缩视觉占位和 dt token。
    return (
        GUI_VISUAL_MEMORY_BEGIN,
        GUI_FRAME_HIDDEN,
        GUI_FRAME_DT,
        gui_dt_token_id_for_ms(max(1, int(dt_ms))),
        GUI_FRAME_MEMORY_PAD,
        GUI_FRAME_SEP,
        GUI_VISUAL_MEMORY_END,
    )


def _truncate_context_with_history_entries(
        *,
        base_context_ids: tuple[int, ...],
        history_entries: tuple[_HistoryContextEntry, ...],
        current_suffix_ids: tuple[int, ...],
        max_context_tokens: int,
        history_context_ratio: float,
) -> tuple[tuple[int, ...], tuple[_HistoryContextEntry, ...]]:
    # fixed_budget 是 system/user/current observation 这些不可删除部分的 token 数。
    fixed_budget = len(base_context_ids) + len(current_suffix_ids)
    # 固定部分已经超预算时，只能返回固定部分并删除全部历史。
    if fixed_budget > max_context_tokens:
        # 这里不裁剪 current observation 或 task，保持当前样本语义完整。
        return tuple(base_context_ids) + tuple(current_suffix_ids), ()
    # max_full_history_tokens 是除固定部分外可给全部历史的预算。
    max_full_history_tokens = max_context_tokens - fixed_budget
    # full_history_tokens 累计所有历史条目 token 数。
    full_history_tokens = 0
    # full_history_fits 标记完整历史是否能放入预算。
    full_history_fits = True
    # 从近到远统计历史 token，超限即可判定放不下。
    for entry in reversed(history_entries):
        # 累计当前历史条目长度。
        full_history_tokens += len(entry.ids)
        # 超过预算时完整历史不能保留。
        if full_history_tokens > max_full_history_tokens:
            # 标记需要执行近端截断。
            full_history_fits = False
            # 结束统计，进入截断路径。
            break
    # 全部历史能放下时，按原顺序完整拼接。
    if full_history_fits:
        # 返回 base + 全历史 + current suffix，并保留全部历史 entry。
        return (
            tuple(base_context_ids)
            + tuple(token_id for entry in history_entries for token_id in entry.ids)
            + tuple(current_suffix_ids),
            history_entries,
        )
    # max_history_tokens 是截断模式下历史最多占总上下文的比例预算。
    max_history_tokens = max(0, int(max_context_tokens * history_context_ratio))
    # available_history 还要受固定部分剩余空间约束。
    available_history = max(0, min(max_history_tokens, max_context_tokens - fixed_budget))
    # retained_reversed 从近到远收集保留历史。
    retained_reversed: list[_HistoryContextEntry] = []
    # retained_tokens 统计已保留历史 token 数。
    retained_tokens = 0
    # 从最近历史向更早历史尝试保留，保持近端上下文。
    for entry in reversed(history_entries):
        # entry_len 是当前历史条目的 token 数。
        entry_len = len(entry.ids)
        # 加上该条会超出历史预算时停止。
        if retained_tokens + entry_len > available_history:
            # 停止后不会继续保留更早历史。
            break
        # 暂存当前近端历史条目。
        retained_reversed.append(entry)
        # 累计已保留 token 数。
        retained_tokens += entry_len
    # 反转回时间正序，保证上下文仍按历史发生顺序排列。
    retained_entries = tuple(reversed(retained_reversed))
    # retained_context 是最终训练 context。
    retained_context = (
            tuple(base_context_ids)
            + tuple(token_id for entry in retained_entries for token_id in entry.ids)
            + tuple(current_suffix_ids)
    )
    # 返回截断后的 context 和对应历史 entry。
    return retained_context, retained_entries


def _build_history_tensors(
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
        previous = _load_history_rgb(
            sample.turn.session_dir / previous_path,
            height=sample.history_frame_height,
            width=sample.history_frame_width,
        )
        # current 是当前历史帧 RGB，形状 [H, W, 3]。
        current = _load_history_rgb(
            sample.turn.session_dir / current_path,
            height=sample.history_frame_height,
            width=sample.history_frame_width,
        )
        # rgb_pair_to_yuv420_12ch 把两帧打包为 [12, H/2, W/2]，供 openpilot_like encoder 使用。
        clips.append(rgb_pair_to_yuv420_12ch(previous, current))
    # 返回 clips=[1, M, 12, H/2, W/2]、frame_indices=[1, M]、dt_buckets=[1, M]。
    return (
        torch.from_numpy(np.stack(clips, axis=0)).unsqueeze(0),
        torch.tensor([sample.history_frame_indices], dtype=torch.long),
        torch.tensor([sample.history_dt_bucket_indices], dtype=torch.long),
    )


def _validate_shared_continuous_prefix(
        samples: Sequence[SessionTrainingSample],
        *,
        shared_prefix_token_count: int,
        shared_prefix_history_count: int,
) -> None:
    # first 是 continuous batch 中用于对齐共享前缀的基准样本。
    first = samples[0]
    # prefix_len 是所有样本必须完全一致的 token 前缀长度。
    prefix_len = int(shared_prefix_token_count)
    # prefix_history_count 是所有样本必须共享的历史视觉帧数量。
    prefix_history_count = int(shared_prefix_history_count)
    # token 前缀长度不能为负数。
    if prefix_len < 0:
        # 负数说明调用方元数据构造错误。
        raise ValueError("shared_prefix_token_count cannot be negative")
    # 历史视觉共享数量不能为负数。
    if prefix_history_count < 0:
        # 负数说明 loaded history 计数构造错误。
        raise ValueError("shared_prefix_history_count cannot be negative")
    # 基准样本自身必须至少包含共享 token 前缀。
    if len(first.context_ids) < prefix_len:
        # 否则无法截取 prefix_ids。
        raise ValueError("first sample context is shorter than shared prefix")
    # 基准样本自身必须至少包含共享历史视觉前缀。
    if len(first.history_frame_pairs) < prefix_history_count:
        # 否则无法截取 history_pairs。
        raise ValueError("first sample history is shorter than shared history prefix")
    # prefix_ids 是共享文本/特殊 token 前缀，形状语义为 [prefix_len]。
    prefix_ids = tuple(first.context_ids[:prefix_len])
    # history_pairs 是共享历史帧路径前缀，长度为 prefix_history_count。
    history_pairs = tuple(first.history_frame_pairs[:prefix_history_count])
    # history_indices 是共享历史帧位置编号，长度为 prefix_history_count。
    history_indices = tuple(first.history_frame_indices[:prefix_history_count])
    # history_dt 是共享历史帧间隔 bucket，长度为 prefix_history_count。
    history_dt = tuple(first.history_dt_bucket_indices[:prefix_history_count])
    # continuous batch 目前要求来自同一 session 轨迹，避免跨轨迹错误共享 KV prefix。
    session_dir = first.turn.session_dir
    # 逐个样本检查 token 前缀、视觉前缀和 session 轨迹一致性。
    for index, sample in enumerate(samples):
        # 当前样本必须至少包含共享 token 前缀。
        if len(sample.context_ids) < prefix_len:
            # 指明具体 batch 样本，便于定位数据构造错误。
            raise ValueError(f"sample {index} context is shorter than shared prefix")
        # token 前缀必须逐 token 完全相同，保证共享 base_state 语义一致。
        if tuple(sample.context_ids[:prefix_len]) != prefix_ids:
            # 不一致会导致样本错误复用别的轨迹 KV。
            raise ValueError("continuous batch samples must share identical prefix tokens")
        # 当前实现不允许跨 session 共享 continuous batch 前缀。
        if sample.turn.session_dir != session_dir:
            # 不同 session 的图像和任务轨迹不能共用同一个 base_state。
            raise ValueError("continuous batch samples must come from the same session trajectory")
        # 当前样本必须至少包含共享历史视觉前缀。
        if len(sample.history_frame_pairs) < prefix_history_count:
            # 指明具体样本，便于检查 loaded_history_start_counts。
            raise ValueError(f"sample {index} history is shorter than shared history prefix")
        # 历史帧路径前缀必须一致，保证 openpilot_like memory token 对应相同图像。
        if tuple(sample.history_frame_pairs[:prefix_history_count]) != history_pairs:
            # 图像路径不一致时，共享视觉 KV 会污染样本语义。
            raise ValueError("continuous batch samples must share identical prefix history frame references")
        # 历史帧序号必须一致，保证位置编码语义一致。
        if tuple(sample.history_frame_indices[:prefix_history_count]) != history_indices:
            # 序号不同会让相同 memory token 表示不同时间点。
            raise ValueError("continuous batch samples must share identical prefix history frame indices")
        # 历史帧 dt bucket 必须一致，保证时间间隔编码语义一致。
        if tuple(sample.history_dt_bucket_indices[:prefix_history_count]) != history_dt:
            # 时间 bucket 不同会让共享视觉 token 的时序含义错误。
            raise ValueError("continuous batch samples must share identical prefix history dt buckets")


def _build_history_batch_tensors(
        samples: Sequence[SessionTrainingSample],
        *,
        loaded_history_start_counts: Sequence[int] | None = None,
) -> tuple[torch.Tensor | None, torch.LongTensor | None, torch.LongTensor | None]:
    # 所有样本都没有历史帧时，openpilot_like 视觉分支不需要 batch 输入。
    if not any(sample.history_frame_pairs for sample in samples):
        # 三个 None 分别对应 clips、frame_indices、dt_buckets。
        return None, None, None
    # starts 表示每个样本已在共享 prefix 中加载的历史帧数量。
    starts = _normalize_loaded_history_start_counts(samples, loaded_history_start_counts)
    # max_slots 是本 batch 中私有历史 suffix 的最大槽位数。
    max_slots = max(len(sample.history_frame_pairs) - int(start) for sample, start in zip(samples, starts, strict=True))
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
    # dt_buckets 是每个 history slot 的时间间隔 bucket，形状 [B, M]。
    dt_buckets = np.zeros((len(samples), max_slots), dtype=np.int64)
    # 逐样本填充私有 history suffix。
    for batch_index, sample in enumerate(samples):
        # loaded_start 是该样本已由共享 prefix 覆盖的历史帧数量。
        loaded_start = int(starts[batch_index])
        # loaded_pairs 是本样本需要在 suffix 中实际编码的历史帧对。
        loaded_pairs = sample.history_frame_pairs[loaded_start:]
        # 逐个私有 history slot 加载并转换帧对。
        for slot_index, (previous_path, current_path) in enumerate(loaded_pairs):
            # previous 是当前 history slot 的上一帧 RGB，形状 [H, W, 3]。
            previous = _load_history_rgb(
                sample.turn.session_dir / previous_path,
                height=sample.history_frame_height,
                width=sample.history_frame_width,
            )
            # current 是当前 history slot 的后一帧 RGB，形状 [H, W, 3]。
            current = _load_history_rgb(
                sample.turn.session_dir / current_path,
                height=sample.history_frame_height,
                width=sample.history_frame_width,
            )
            # 写入 [B, M, 12, H/2, W/2] 的当前样本、当前 slot。
            batch_clips[batch_index, slot_index] = rgb_pair_to_yuv420_12ch(previous, current)
        # loaded_frame_indices 是与 loaded_pairs 对齐的源 step 序号列表。
        loaded_frame_indices = sample.history_frame_indices[loaded_start:]
        # loaded_dt_buckets 是与 loaded_pairs 对齐的时间间隔 bucket 列表。
        loaded_dt_buckets = sample.history_dt_bucket_indices[loaded_start:]
        # 有实际 history suffix 时才写入 frame_indices。
        if loaded_frame_indices:
            # 写入 [B, M] 的前 len(loaded_frame_indices) 个槽位，尾部保持 padding 0。
            frame_indices[batch_index, : len(loaded_frame_indices)] = np.asarray(loaded_frame_indices, dtype=np.int64)
        # 有实际 history suffix 时才写入 dt_buckets。
        if loaded_dt_buckets:
            # 写入 [B, M] 的前 len(loaded_dt_buckets) 个槽位，尾部保持 padding 0。
            dt_buckets[batch_index, : len(loaded_dt_buckets)] = np.asarray(loaded_dt_buckets, dtype=np.int64)
    # 返回 clips=[B, M, 12, H/2, W/2]、frame_indices=[B, M]、dt_buckets=[B, M]。
    return (
        torch.from_numpy(batch_clips),
        torch.from_numpy(frame_indices).to(dtype=torch.long),
        torch.from_numpy(dt_buckets).to(dtype=torch.long),
    )


def _build_current_image_tensors(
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


def _build_current_image_batch_tensors(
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
def _load_history_rgb(path: Path, *, height: int = 768, width: int = 1344) -> np.ndarray:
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
