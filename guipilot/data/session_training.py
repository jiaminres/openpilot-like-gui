from __future__ import annotations

import logging
import hashlib
import threading
import weakref
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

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
    DT_BUCKETS_MS,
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

# 会话训练告警复用统一训练 logger，确保 CLI 中文格式和级别过滤同时生效。
LOG = logging.getLogger("guipilot.training")

# 历史上下文超长时，默认最多保留 max_context_tokens 的 30% 给近端历史。
DEFAULT_HISTORY_CONTEXT_RATIO = 0.30

# all 表示每个相邻 step transition 都产生监督样本。
SUPERVISION_POLICY_ALL = "all"

# keyframes 表示只在按键/鼠标边缘和语义边界上产生监督样本。
SUPERVISION_POLICY_KEYFRAMES = "keyframes"

# 训练样本构造只允许这两个监督策略，避免脚本传入未定义策略。
SUPERVISION_POLICIES = (SUPERVISION_POLICY_ALL, SUPERVISION_POLICY_KEYFRAMES)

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
    # current_input_state 是 source_step 的完整键鼠状态，历史 turn 聚合时作为累计 transition 起点。
    current_input_state: Mapping[str, Any]
    # target_input_state 是 target_step 的完整键鼠状态，历史 turn 聚合时提供最终状态和当前区间滚轮量。
    target_input_state: Mapping[str, Any]
    # action_space 决定历史聚合 action 使用绝对指针还是累计相对位移。
    action_space: str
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

    # history_state 是不可变历史链尾节点；相邻样本共享旧节点，只为新增历史分配一个节点。
    history_state: "HistoryContextState | None"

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

    # history_turn_sample_ratio 控制常态下非关键 turn 抽样；关键 turn 直接入栈，但 compact 时仍受历史比例限制。
    history_turn_sample_ratio: float = 1.0

    # include_history_visual_memory 控制历史 observation 是否带 openpilot_like 视觉 memory。
    include_history_visual_memory: bool = True

    # supervision_policy 控制 all 或 keyframes 两种样本生成策略。
    supervision_policy: str = SUPERVISION_POLICY_ALL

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
        # history_turn_sample_ratio 是非关键 turn 抽样比例；0 表示常态候选只收关键历史，1 表示全部入栈。
        if not (0.0 <= self.history_turn_sample_ratio <= 1.0):
            # 负数或超过 1 都无法映射为稳定的历史 turn 抽样步长。
            raise ValueError("history_turn_sample_ratio must be in [0, 1]")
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

    # _epoch_batches 是按 compact/session 段预先切好的真实 epoch batch 计划；init=False 禁止调用方伪造派生状态。
    _epoch_batches: tuple[tuple[int, ...], ...] = field(init=False, repr=False)

    # _epoch_batch_by_start 让运行时按样本 cursor O(1) 找到下一批；repr=False 避免日志展开全部下标。
    _epoch_batch_by_start: dict[int, tuple[int, ...]] = field(init=False, repr=False)

    # _max_continuous_suffix_tokens 在初始化时一次计算；该派生上界不接受构造参数，也不进入对象 repr。
    _max_continuous_suffix_tokens: int = field(init=False, repr=False)

    # _max_batch_size 是真实分段计划中的最大 batch 行数；KV working block 预留不能仅观察首批大小。
    _max_batch_size: int = field(init=False, repr=False)

    # _dataset_fingerprint 绑定样本内容、顺序、图像文件版本和 batch 约束；该摘要只允许初始化逻辑生成。
    _dataset_fingerprint: str = field(init=False, repr=False)

    # _segment_stride 把 epoch generation 与 compact segment 合成不重复 cache ID；值来自当前样本段号上界。
    _segment_stride: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # 直接构造与 from_samples 使用同一套生产约束。
        if not self.samples:
            # 空 cycler 无法生成 epoch batch，也无法计算最大 suffix 等派生属性。
            raise ValueError("samples cannot be empty")

        if self.max_context_tokens <= 0:
            # 非正上下文长度无法约束 input_ids、prefix 和 suffix 的总 token 数。
            raise ValueError("max_context_tokens must be positive")

        if self.micro_batch_size <= 0:
            # 非正 batch size 会使 range 步长和 epoch step 计划失效。
            raise ValueError("micro_batch_size must be positive")

        # 每个连续 segment 单独按 micro_batch_size 分批，禁止 compact/session 边界落入同一 batch。
        # batches 中每个 tuple 保存一批连续样本在 self.samples 中的下标。
        batches: list[tuple[int, ...]] = []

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

            # 只在当前稳定段内部按 micro_batch_size 切片，段末允许产生短 batch。
            for batch_start in range(segment_start, segment_end, self.micro_batch_size):
                # batch_end 不越过稳定段末尾，保持左闭右开范围。
                batch_end = min(batch_start + self.micro_batch_size, segment_end)

                # range 转为不可变下标 tuple，后续训练 step 直接按该计划取样。
                batches.append(tuple(range(batch_start, batch_end)))

            # 当前稳定段已经全部分批，下次从 segment_end 继续扫描。
            segment_start = segment_end

        # _epoch_batches 固化完整 epoch 的 batch 顺序，训练时不再重复扫描 segment。
        self._epoch_batches = tuple(batches)

        # 以每批首样本下标建立 O(1) 索引，cursor 必须落在某个预规划 batch 的起点。
        self._epoch_batch_by_start = {indices[0]: indices for indices in self._epoch_batches}

        # 真实最大 batch 可能小于配置值，例如所有 segment 都短于 micro_batch_size。
        self._max_batch_size = max(len(indices) for indices in self._epoch_batches)

        # 单个 epoch 内 segment id 范围为 [0, _segment_stride)，跨 epoch 时用该跨度生成不重复 id。
        self._segment_stride = max(int(sample.continuous_segment_id) for sample in self.samples) + 1

        # 每个 batch 以首样本的 committed prefix 为共享起点，逐行计算需要私有执行的 context+target token 数。
        self._max_continuous_suffix_tokens = max(

            # 完整 context 加 target，再减去本 batch 可复用的共享 prefix，得到该行真实 suffix 长度。
            session_sample_context_token_count(self.samples[index])
            + len(self.samples[index].target_ids)
            - int(self.samples[indices[0]].continuous_prefix_token_count)

            # 遍历真实 epoch batch 计划，而不是假设固定 batch size 或跨 segment 合批。
            for indices in self._epoch_batches
            for index in indices
        )

        # fingerprint 覆盖样本内容和 batch 约束，resume 时据此拒绝数据或分批计划发生变化。
        self._dataset_fingerprint = session_training_dataset_fingerprint(
            # samples 已固定为有序 tuple，指纹必须保留训练消费顺序。
            self.samples,
            # max_context_tokens 会改变 compact 边界和 continuous prefix 坐标。
            max_context_tokens=self.max_context_tokens,
            # micro_batch_size 会改变 epoch batch 切分，因此属于 resume 身份的一部分。
            micro_batch_size=self.micro_batch_size,
        )

    @property
    def may_use_visual_memory(self) -> bool:
        # 只要任一样本存在历史帧，就说明训练 batch 可能需要视觉 memory bridge。
        return any(sample.history_frame_count > 0 for sample in self.samples)

    @property
    def epoch_step_count(self) -> int:
        # epoch step 数来自真实分段 batch 计划，不能用 ceil(sample_count / micro_batch_size) 代替。
        return len(self._epoch_batches)

    @property
    def max_continuous_suffix_tokens(self) -> int:
        # KV pool 直接读取初始化期缓存的真实最大 suffix，避免训练热路径扫描 epoch。
        return self._max_continuous_suffix_tokens

    @property
    def max_batch_size(self) -> int:
        # 返回 compact/session 分段后的最大真实 batch 行数，最后短 batch 不会错误缩小 KV pool。
        return self._max_batch_size

    @property
    def dataset_fingerprint(self) -> str:
        # checkpoint 保存该值；resume 必须与当前 cycler 完全一致后才能恢复 epoch cursor。
        return self._dataset_fingerprint

    def supervised_token_count_for_next_batches(self, batch_count: int) -> int:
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

            # batch_start 把跨 epoch 的单调预览游标映射回当前 samples 下标范围。
            batch_start = local_cursor % len(self.samples)

            # indices 通过预计算索引 O(1) 取得以 batch_start 开始的完整 batch 样本下标。
            indices = self._epoch_batch_by_start.get(batch_start)

            # cursor 必须落在预规划 batch 首样本，落到 batch 中间说明恢复或推进状态已经错位。
            if indices is None:
                # 直接失败，避免按错误样本边界计算梯度窗口归一化分母。
                raise RuntimeError(f"session training cursor {batch_start} is not a planned batch boundary")

            # target_ids 全部是 assistant 监督区；exclude turn 的 labels 会全部置为 ignore_index。

            # 对当前 batch 每个启用 loss 的样本累加完整 target 长度，禁用 loss 的样本贡献 0。
            supervised_tokens += sum(
                # 当前样本 target_ids 的元素数就是其监督 token 数。
                len(self.samples[index].target_ids)

                # indices 保持当前真实 batch 的样本顺序，但求和结果与顺序无关。
                for index in indices

                # loss_enabled=False 的 turn 在打包时全部使用 ignore_index，因此必须从预览中排除。
                if self.samples[index].turn.loss_enabled
            )

            # 按当前真实 batch 的行数推进预览游标，兼容 compact/session 边界产生的短 batch。
            local_cursor += len(indices)

        # 返回未来整个梯度累积窗口的监督 token 总数，供各 micro-batch 使用统一分母缩放 loss。
        return supervised_tokens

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
            self._cursor = len(self.samples)
        else:
            # 普通恢复位置直接取预规划 batch 的首样本下标，兼容 compact 边界产生的短 batch。
            self._cursor = self._epoch_batches[step][0]

        # seek 后旧批次下标不再代表当前游标位置，必须清空以免 metrics 或保存逻辑读取陈旧数据。
        self._last_sample_indices = ()

        # seek 是新的 cache 连续性起点，清空旧 segment 记录以禁止跨恢复边界复用 prefix cache。
        self._last_batch_segment_id = None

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

        # start 是当前 epoch 内的读取起点；到达尾部后从下一 epoch 第一个真实 batch 继续。
        start = raw_cursor % len(self.samples)

        # cursor 必须始终落在预先规划的 batch 起点；否则 resume/并发调用已经破坏流水状态。
        indices = self._epoch_batch_by_start.get(start)

        if indices is None:
            raise RuntimeError(f"session training cursor {start} is not a planned batch boundary")

        # 返回当前 batch 样本下标。
        return raw_cursor, indices

    def build_batch_for_indices(
            self,
            indices: Sequence[int],
            *,
            loaded_history_start: int | None = None,
            loaded_prefix_token_count: int | None = None,
    ) -> GuiTextPairBatch:
        # ------------------------------- 标准化并校验 Batch 样本下标 -------------------------------
        # indices 是 next_batch_indices 预览出的同段样本下标，空序列没有训练语义。
        indices = tuple(int(index) for index in indices)

        if not indices:
            raise ValueError("indices cannot be empty")

        # ------------------------------- 解析运行期连续 Segment 身份 -------------------------------
        # selected_samples 是本次要打包的样本，后续共享 prefix 元数据都来自它。
        selected_samples = [self.samples[index] for index in indices]

        # current_segment_id 是本 batch 所属稳定前缀段；next_batch_indices 已保证同 batch 不跨段。
        sample_segment_id = int(selected_samples[0].continuous_segment_id)

        # epoch_generation 随 cursor 每次完整回绕递增，阻止上一 epoch 末尾 cache 进入新一轮首批。
        epoch_generation = int(self._cursor) // len(self.samples)

        # current_segment_id 在当前进程生命周期内不会跨 epoch 重复。
        current_segment_id = epoch_generation * self._segment_stride + sample_segment_id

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
        )

    def commit_batch_indices(self, raw_cursor: int, indices: Sequence[int]) -> None:
        # indices 是 build_batch_for_indices 已成功构造的样本下标。
        indices = tuple(int(index) for index in indices)

        if not indices:
            raise ValueError("indices cannot be empty")

        # 保存最近 batch 下标，供 metrics_for_last_batch 回看；只有 batch 构造成功才更新。
        self._last_sample_indices = indices

        # 保存最近 batch 的运行期稳定段；epoch 回绕也会得到新 ID，因此旧 cache 必然失效。
        epoch_generation = int(raw_cursor) // len(self.samples)

        self._last_batch_segment_id = (
                epoch_generation * self._segment_stride
                + int(self.samples[indices[0]].continuous_segment_id)
        )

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
            "target_step": int(turn.target_step),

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

            # training_mode 保存录制标注决定的 include/exclude 等训练模式。
            "training_mode": turn.training_mode.mode,

            # supervision_keyframe/reason 描述该 transition 是否为关键监督边界及其原因。
            "supervision_keyframe": bool(turn.supervision_keyframe),
            "supervision_reason": turn.supervision_reason,

            # ------------------------------- Continuous Cache 长度 -------------------------------
            # continuous_prefix_tokens 是当前样本可作为稳定共享前缀提交的 token 数。
            "continuous_prefix_tokens": int(sample.continuous_prefix_token_count),

            # current_context_suffix_tokens 是当前 observation 和 assistant 起始部分的 token 数。
            "current_context_suffix_tokens": int(sample.current_context_suffix_token_count),

            # continuous_suffix_tokens 是共享前缀后需要为当前样本执行的完整 suffix token 数。
            "continuous_suffix_tokens": int(sample.continuous_suffix_token_count),
        }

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
) -> str:
    """计算可恢复训练所绑定的数据、token 和分段计划指纹。"""

    # SHA-256 只在 cycler 初始化时计算一次，不进入逐 step 热路径。
    digest = hashlib.sha256()

    def update_bytes(value: bytes) -> None:
        # 长度前缀消除字段拼接歧义，例如 ("ab", "c") 与 ("a", "bc") 不会碰撞。
        digest.update(len(value).to_bytes(8, byteorder="little", signed=False))

        # 长度写入后追加字段原始 bytes，字段边界因此不依赖分隔符转义。
        digest.update(value)

    def update_text(value: object) -> None:
        # 所有文本统一按 UTF-8 编码；None 使用独立标记，不能与空字符串混淆。
        update_bytes(b"<none>" if value is None else str(value).encode("utf-8"))

    def update_int(value: int) -> None:
        # 有符号 64 位足以覆盖 token id、step、时间戳和文件尺寸。
        digest.update(int(value).to_bytes(8, byteorder="little", signed=True))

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
    update_text("guipilot-session-dataset-v1")

    # max_context_tokens 会改变 compact 位置和每个样本可复用的 prefix。
    update_int(max_context_tokens)

    # micro_batch_size 会改变同段样本分组和真实 epoch step 计划。
    update_int(micro_batch_size)

    # 样本总数先进入摘要，避免尾部样本删除后仅依赖字段拼接差异。
    update_int(len(samples))

    # seen_image_paths 避免相邻 history frame pair 对同一图片重复执行 stat。
    seen_image_paths: set[Path] = set()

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
        update_int(turn.target_step)

        # 时间戳、拼接位置和 dt 共同绑定动作时间语义。
        update_int(turn.timestamp_ms)
        update_int(turn.sequence_position_ms)
        update_int(turn.dt_ms)

        # task、可选 intention 和 action token 是当前监督目标的核心内容。
        update_text(turn.task_text)
        update_text(turn.assistant_intent_text)
        update_token_ids(turn.action_token_ids)

        # training mode 与 loss/keyframe 标记决定该 turn 是否及为何参与监督。
        update_text(turn.training_mode.mode)
        update_int(1 if turn.loss_enabled else 0)
        update_int(1 if turn.supervision_keyframe else 0)
        update_text(turn.supervision_reason)

        # 前后帧路径和 native image token 数共同绑定视觉输入结构。
        update_text(turn.previous_frame_path)
        update_text(turn.current_frame_path)
        update_int(turn.current_image_token_count)

        # 样本自身 token 和连续分段边界决定 batch/KV 坐标，也必须严格一致。
        update_token_ids(sample.base_context_ids)
        update_token_ids(sample.current_suffix_ids)
        update_token_ids(sample.target_ids)

        # 三个长度分别约束 committed prefix、当前 observation suffix 和完整私有 suffix。
        update_int(sample.continuous_prefix_token_count)
        update_int(sample.current_context_suffix_token_count)
        update_int(sample.continuous_suffix_token_count)

        # segment ID 和视觉历史槽位数参与 batch/KV cache 对齐。
        update_int(sample.continuous_segment_id)
        update_int(sample.history_frame_count)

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

    # 十六进制摘要可直接写入 JSON checkpoint manifest 并用于字符串比较。
    return digest.hexdigest()


def load_qwen_tokenizer_for_gui(model_path: str | Path) -> PreTrainedTokenizerBase:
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

    # 返回扩展完成的 Transformers tokenizer。
    return tokenizer


class HistoryContextEntryKind(str, Enum):
    """流式历史上下文条目的语义类型。"""

    # TURN 是真实 observation/action 历史；压缩时优先保留近端关键 turn，但所有条目都受严格比例限制。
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


@dataclass(slots=True)
class HistoryTurnAccumulator:
    """累计一段连续原始 turn，最终编码成一个稀疏历史 turn。"""

    # first_turn 提供累计 transition 的初始输入状态和起始视觉帧。
    first_turn: SessionTrainingTurn

    # last_turn 提供累计 transition 的最终目标状态、末尾视觉帧和 intention。
    last_turn: SessionTrainingTurn

    # total_dt_ms 是窗口内所有相邻原始 transition 时间间隔之和。
    total_dt_ms: int

    # wheel_dx/wheel_dy 是窗口内所有瞬时滚轮增量之和。
    wheel_dx: int
    wheel_dy: int

    @classmethod
    def from_turn(cls, turn: SessionTrainingTurn) -> "HistoryTurnAccumulator":
        # 单 turn 窗口的累计时间就是该 turn 自身的 dt。
        wheel_dx, wheel_dy = input_state_wheel_delta(turn.target_input_state)
        return cls(
            first_turn=turn,
            last_turn=turn,
            total_dt_ms=int(turn.dt_ms),
            wheel_dx=wheel_dx,
            wheel_dy=wheel_dy,
        )

    def append(self, turn: SessionTrainingTurn) -> None:
        # 聚合窗口不能跨 session、task 或 action space，否则一个 action 无法表达唯一语义。
        if int(turn.session_index) != int(self.first_turn.session_index):
            raise ValueError("history turn accumulator cannot cross sessions")
        if turn.task_text != self.first_turn.task_text:
            raise ValueError("history turn accumulator cannot cross tasks")
        if turn.action_space != self.first_turn.action_space:
            raise ValueError("history turn accumulator cannot mix action spaces")

        # 时间间隔按原始 turn 顺序累加，保留被抽掉区间的总持续时间。
        self.total_dt_ms += int(turn.dt_ms)

        # 滚轮是瞬时增量，必须逐 turn 求和，不能只读取最终 input state。
        wheel_dx, wheel_dy = input_state_wheel_delta(turn.target_input_state)
        self.wheel_dx += wheel_dx
        self.wheel_dy += wheel_dy

        # last_turn 始终指向当前累计窗口最晚的 transition。
        self.last_turn = turn


def input_state_wheel_delta(input_state: Mapping[str, Any]) -> tuple[int, int]:
    # wheel_delta 描述当前 input state 对应的上一段瞬时滚轮量。
    wheel_delta = input_state.get("wheel_delta", {})
    if not isinstance(wheel_delta, Mapping):
        raise ValueError("input_state.wheel_delta must be an object")
    return int(wheel_delta.get("dx", 0)), int(wheel_delta.get("dy", 0))


def input_state_without_wheel_delta(input_state: Mapping[str, Any]) -> dict[str, Any]:
    # 浅复制足以替换顶层 wheel_delta；其它 cursor/键鼠字段只读复用。
    copied = dict(input_state)
    copied["wheel_delta"] = {"dx": 0, "dy": 0}
    return copied


def accumulated_history_action_token_ids(accumulator: HistoryTurnAccumulator) -> tuple[int, ...]:
    # initial_state 是累计窗口首帧状态；相对鼠标位移必须以它作为差分起点。
    initial_state = input_state_without_wheel_delta(accumulator.first_turn.current_input_state)

    # final_state 采用窗口末 turn 的目标状态，并覆盖为窗口累计滚轮量。
    final_state = dict(accumulator.last_turn.target_input_state)
    final_state["wheel_delta"] = {
        "dx": int(accumulator.wheel_dx),
        "dy": int(accumulator.wheel_dy),
    }

    # DT token 当前最大表达 3000ms；更长窗口才拆成若干保持初始状态的等待 step。
    max_dt_ms = int(DT_BUCKETS_MS[-1])
    remaining_dt_ms = int(accumulator.total_dt_ms)
    if remaining_dt_ms <= 0:
        raise ValueError("accumulated history dt must be positive")

    token_ids: list[int] = []
    while remaining_dt_ms > max_dt_ms:
        # 等待 step 不改变键鼠状态或滚轮，只消费一个最大 dt bucket。
        token_ids.extend(
            input_state_target_action_token_ids(
                initial_state,
                current_input_state=initial_state,
                dt_ms=max_dt_ms,
                action_space=accumulator.first_turn.action_space,
            )
        )
        remaining_dt_ms -= max_dt_ms

    # 最后一个 step 执行首状态到末状态的累计动作；relative mouse 在此按两个端点重新计算位移。
    token_ids.extend(
        input_state_target_action_token_ids(
            final_state,
            current_input_state=initial_state,
            dt_ms=remaining_dt_ms,
            action_space=accumulator.first_turn.action_space,
        )
    )
    return tuple(token_ids)


def history_entry_from_turn_accumulator(
        tokenizer: PreTrainedTokenizerBase,
        accumulator: HistoryTurnAccumulator,
        *,
        include_visual_memory: bool,
        force_keep: bool,
) -> HistoryContextEntry:
    # action_ids 是被抽样窗口压成一个粗粒度 transition 后的累计动作序列。
    action_ids = accumulated_history_action_token_ids(accumulator)

    # intention 只可能出现在窗口末尾；非空 intention 会强制该 turn 立即结束当前累计窗口。
    target_ids = assistant_target_ids(
        tokenizer,
        accumulator.last_turn.assistant_intent_text,
        action_ids,
    )

    if include_visual_memory:
        # 单 turn 保持原始 previous/current 帧对；多 turn 使用窗口首尾 current frame 表达稀疏时间跨度。
        frame_pair = (
            (
                accumulator.last_turn.previous_frame_path,
                accumulator.last_turn.current_frame_path,
            )
            if accumulator.first_turn is accumulator.last_turn
            else (
                accumulator.first_turn.current_frame_path,
                accumulator.last_turn.current_frame_path,
            )
        )
        observation_ids = tool_response_message_ids(tokenizer, history_observation_content_ids())
        frame_index: int | None = int(accumulator.last_turn.source_step)
    else:
        # 关闭历史视觉时仍写空 tool response，保持 user/tool -> assistant 的合法消息交替。
        frame_pair = None
        observation_ids = tool_response_message_ids(tokenizer, ())
        frame_index = None

    # 一个被保留的累计窗口形成一个完整历史 turn；未抽中的窗口不会创建 action-only 条目。
    return HistoryContextEntry(
        ids=observation_ids + message_start_ids(tokenizer, "assistant") + target_ids,
        frame_pair=frame_pair,
        frame_index=frame_index,
        force_keep=bool(force_keep),
        entry_kind=HistoryContextEntryKind.TURN,
        task_text=accumulator.last_turn.task_text,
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
        # frame_pair[0] 是该视觉 history slot 的上一帧路径。
        update_text(entry.frame_pair[0])

        # frame_pair[1] 是该视觉 history slot 的当前帧路径。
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
            # 视觉槽位必须同时携带 frame_index，bridge 用它编码历史顺序。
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


def history_turn_sample_stride(history_turn_sample_ratio: float) -> int | None:
    # 1.0 表示所有非关键历史都保留，不需要计数 stride。
    if history_turn_sample_ratio >= 1.0:
        return 1

    # 0.0 表示非关键历史 turn 全部丢弃，只保留 force_keep 关键历史。
    if history_turn_sample_ratio <= 0.0:
        return None

    # ratio=0.1 对应 stride=10，即每 10 个连续非关键历史 turn 保留 1 个累计窗口。
    return max(1, int(round(1.0 / history_turn_sample_ratio)))


def should_keep_history_turn(
        *,
        force_keep: bool,
        sample_stride: int | None,
        non_key_counter: int,
) -> tuple[bool, int]:
    # 关键历史在常态抽样阶段完整进入候选历史并重置计数；后续 compact 仍可按严格预算删除它。
    if force_keep:
        return True, 0

    # sample_stride=None 表示不保留任何非关键历史 turn。
    if sample_stride is None:
        return False, non_key_counter

    # stride<=1 表示非关键历史 turn 全部保留。
    if sample_stride <= 1:
        return True, non_key_counter

    # 非关键 turn 按连续计数抽样；鼠标按住期间没有边缘事件时也会按此周期保留轨迹帧。
    non_key_counter += 1
    if non_key_counter >= sample_stride:
        return True, 0

    # 未达到 stride 时不生成历史条目，其 dt、滚轮和首尾状态继续留在累计窗口中。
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
    return SessionTrainingBatchCycler.from_samples(
        samples,
        max_context_tokens=config.max_context_tokens,
        micro_batch_size=micro_batch_size,
    )


def build_session_training_samples(
        session_dirs: Sequence[str | Path],
        *,
        tokenizer: PreTrainedTokenizerBase,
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
    turns, _ = load_turns(dirs)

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

    # history_state 保存已经发生的历史 observation + assistant 输出；相邻样本共享旧链节点。
    history_state: HistoryContextState | None = None

    # base_context_ids 是当前压缩段的稳定 base；正常增长阶段不随每个样本重建。
    base_context_ids: tuple[int, ...] = ()

    # history_sample_stride 是完整非关键 history turn 的持久抽样步长。
    history_sample_stride = history_turn_sample_stride(config.history_turn_sample_ratio)

    # non_key_history_counter 记录连续非关键 turn 数量，遇到关键 turn 或 task 边界后重置。
    non_key_history_counter = 0

    # pending_history_turns 累计尚未达到抽样周期的原始 turn，只保存窗口首尾和累计标量。
    pending_history_turns: HistoryTurnAccumulator | None = None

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

            # history_state 只描述当前 session 内已经发生的 observation/action；跨 session 复用会污染上下文。
            history_state = None

            # base_context_ids 从当前 session 的 system prompt 开始，后续只在压缩事件发生时更新。
            base_context_ids = fixed_session_base_ids(
                text_tokenizer,
                system_prompt=turn.system_prompt,
                completed_task_texts=(),
            )

            # 新 session 是新的历史流，非关键抽样计数也必须重新开始。
            non_key_history_counter = 0

            # 上一个 session 尚未写入的非关键累计窗口不能跨 session 复用。
            pending_history_turns = None

            # active_session_index 切到当前 turn 所属 session，后续同 session turn 会继续累积历史。
            active_session_index = int(turn.session_index)

            # active_task_text 重置为 None，保证当前 session 的第一个 task 会重新写入 user message。
            active_task_text = None

            # completed_task_texts 只总结当前 session 内已完成任务，新 session 必须从空摘要开始。
            completed_task_texts = []

        # ------------------------------- 处理任务切换边界 -------------------------------
        # task 文本变化表示上一个任务已经完成；完成任务折叠进 system，当前任务保留为 user message。
        if active_task_text != turn.task_text:
            # 任务切换前先提交上一任务尚未达到周期的累计窗口，保持历史消息顺序。
            if pending_history_turns is not None:
                history_state = append_history_context_state(
                    history_state,
                    history_entry_from_turn_accumulator(
                        text_tokenizer,
                        pending_history_turns,
                        include_visual_memory=config.include_history_visual_memory,
                        force_keep=False,
                    ),
                )
                pending_history_turns = None

            if active_task_text is not None and active_task_text.strip():
                completed_task_texts.append(active_task_text.strip())

            active_task_text = turn.task_text

            # task user message 是关键历史边界，作为流式 entry 追加，而不是每个样本重建 base。
            task_entry = task_history_entry(text_tokenizer, turn.task_text)

            # task entry 必须直接写入流式历史，保证后续样本能看到“当前任务从这里开始”的 user 边界。
            history_state = append_history_context_state(history_state, task_entry)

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
            history_token_count = 0 if history_state is None else int(history_state.token_count)

            if len(base_context_ids) + history_token_count + len(current_suffix_ids) > context_token_budget:
                # compact 会重写 base/history 结构，不能与 compact 前样本放进同一个 continuous batch。
                continuous_segment_id += 1

                # 压缩事件会更新稳定 base：已完成任务折叠进 system，当前 task 仍作为 history entry 保留。
                base_context_ids = fixed_session_base_ids(
                    text_tokenizer,
                    system_prompt=turn.system_prompt,
                    completed_task_texts=tuple(completed_task_texts),
                )

                # retained history 成为后续样本继续增长的新历史基线。
                retained_entries = compress_stream_history_for_context_budget(
                    tokenizer=text_tokenizer,
                    base_context_ids=base_context_ids,
                    history_entries=history_context_entries(history_state),
                    current_suffix_ids=current_suffix_ids,
                    max_context_tokens=context_token_budget,
                    history_context_ratio=config.history_context_ratio,
                    current_task_text=turn.task_text,
                )

                # compact 后重建一条新的共享链；该操作只发生在越过上下文上限时。
                history_state = history_context_state_from_entries(retained_entries)

                # 尚未进入 history_state 的累计窗口跨越了 compact 边界，必须丢弃并从当前 turn 重新累计。
                pending_history_turns = None

                # compact 是新的历史抽样段，非关键 turn 周期重新计数。
                non_key_history_counter = 0

            # current_context_suffix_token_count 是当前 Qwen native observation + assistant start 长度。
            current_context_suffix_token_count = len(current_suffix_ids)

            # continuous_prefix_token_count 是已经可提交到 base_state 的上下文长度。
            continuous_prefix_token_count = len(base_context_ids) + (
                0 if history_state is None else int(history_state.token_count)
            )

            # continuous_suffix_token_count 是本样本需要私有前向的 suffix 长度。
            continuous_suffix_token_count = current_context_suffix_token_count + len(target_ids)

            # ------------------------------- 写入监督样本 -------------------------------
            # 生成一个训练样本；历史视觉可按配置关闭但历史文本仍保留。
            samples.append(
                SessionTrainingSample(
                    turn=turn,
                    base_context_ids=base_context_ids,
                    history_state=history_state,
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

        # ------------------------------- 抽样并回写历史上下文 -------------------------------
        # 每个原始 turn 都先进入累计窗口；只有周期命中或关键帧才生成完整历史 entry。

        if pending_history_turns is None:
            # 当前 turn 开启新的累计窗口。
            pending_history_turns = HistoryTurnAccumulator.from_turn(turn)
        else:
            # 当前 turn 与此前未抽中的 turn 合并，累计 dt、滚轮和最终状态。
            pending_history_turns.append(turn)

        # marked_intention=True 表示 assistant 真实输出了非空意图；显式空 intention 和未设置 intention 都不算关键历史。
        marked_intention = (
                isinstance(turn.assistant_intent_text, str)
                and bool(turn.assistant_intent_text.strip())
        )

        # keyframe 覆盖键鼠边缘、滚轮、task/intention 等语义边界；常态抽样时优先完整写入候选历史。
        force_keep_history = bool(marked_intention or turn.supervision_keyframe)

        # 非关键完整 turn 按持久比例抽样；鼠标按住期间的 buffer turn 也会按同一周期留下轨迹锚点。
        keep_history_turn, non_key_history_counter = should_keep_history_turn(
            force_keep=force_keep_history,
            sample_stride=history_sample_stride,
            non_key_counter=non_key_history_counter,
        )

        if keep_history_turn:
            # 保留时把累计窗口编码成一条完整 observation/action 历史，未抽中的中间 turn 不单独留下 token。
            history_entry = history_entry_from_turn_accumulator(
                text_tokenizer,
                pending_history_turns,
                include_visual_memory=config.include_history_visual_memory,
                force_keep=force_keep_history,
            )

            # 新 entry 成为后续样本共享历史链的新链尾。
            history_state = append_history_context_state(history_state, history_entry)

            # 累计窗口已经提交，下一 turn 从新的时间起点开始聚合。
            pending_history_turns = None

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
        continuous_segment_id: int,
) -> GuiTextPairBatch:
    # ------------------------------- 校验 batch 输入 -------------------------------
    # 至少需要一个样本才能形成 batch。
    if not samples:
        # 空 batch 没有任何可训练 token。
        raise ValueError("samples cannot be empty")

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
        labels.extend(sample.target_ids
                      if sample.turn.loss_enabled else [ignore_index] * len(sample.target_ids))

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

    # attention_mask: [B, T] long，padding 位置为 0。
    attention_mask = torch.tensor(batch_attention, dtype=torch.long)

    # ------------------------------- 构造历史视觉增量 -------------------------------
    # loaded_history_start 标记整个 batch 从哪个共享历史 slot 开始实际加载视觉张量。
    loaded_history_start = normalize_loaded_history_start_count(samples, loaded_history_start)

    # history_clips: [B, M_tail, 12, H/2, W/2] 或 None。
    history_clips, frame_indices = build_history_batch_tensors(
        samples,
        loaded_history_start=loaded_history_start,
    )

    # ------------------------------- 构造当前 Qwen 原生视觉输入 -------------------------------
    # pixel_values/image_grid_thw/mm_token_type_ids 描述当前 Qwen native 帧。
    pixel_values, image_grid_thw, mm_token_type_ids = (
        build_current_image_batch_tensors(samples, tensor_input_ids))

    # ------------------------------- 汇总统一训练 batch -------------------------------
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
        # 空任务仍会被 GUI_TASK token 包裹，保持结构稳定。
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

    # 训练始终使用去除首尾空白后的会话唯一值。
    return system_prompt.strip()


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

        # system_prompt 是该 session 全部历史和新增 Step 共用的 system role 文本。
        system_prompt = resolve_system_prompt(session)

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
        for transition_position, (current, target) in enumerate(zip(steps, steps[1:])):
            # step_index 是 current 的原始 step 下标。
            step_index = int(current["step_index"])

            # target_step_index 是下一状态 step 下标。
            target_step_index = int(target["step_index"])

            # dt_ms 至少为 1，避免时间 bucket 和动作 token 出现 0/负间隔。
            dt_ms = max(1, int(target["timestamp_ms"]) - int(current["timestamp_ms"]))

            # current_frame 是当前 Qwen native 图像帧元数据。
            current_frame = current["frame"]

            # previous_frame 必须按 steps.jsonl 的真实序列位置读取；原始 step_index 可能不连续，不能当列表下标。
            previous_frame = current_frame if transition_position == 0 else steps[transition_position - 1]["frame"]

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
                    system_prompt=system_prompt,
                    source_step=step_index,
                    target_step=target_step_index,
                    timestamp_ms=int(current["timestamp_ms"]),
                    sequence_position_ms=sequence_position_ms,
                    dt_ms=dt_ms,
                    task_text=resolve_task_text(session, step_index),
                    assistant_intent_text=assistant_intent_text,
                    current_input_state=current["input_state"],
                    target_input_state=target["input_state"],
                    action_space=resolved_action_space,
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
    # Qwen chat message 以 im_start + role + newline 开始。
    return (QWEN_IM_START_TOKEN_ID,) + encode_raw_text(tokenizer, f"{role}\n")


def message_end_ids(tokenizer: PreTrainedTokenizerBase) -> tuple[int, ...]:
    # Qwen chat message 以 im_end + newline 结束。
    return (QWEN_IM_END_TOKEN_ID,) + encode_raw_text(tokenizer, "\n")


def message_ids(tokenizer: PreTrainedTokenizerBase, role: str, content_ids: Sequence[int]) -> tuple[int, ...]:
    # 完整 message = start(role) + content + end。
    return (
            message_start_ids(tokenizer, role) +
            tuple(int(token_id) for token_id in content_ids) +
            message_end_ids(tokenizer)
    )


def fixed_session_base_ids(
        tokenizer: PreTrainedTokenizerBase,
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


def task_history_entry(tokenizer: PreTrainedTokenizerBase, task_text: str) -> HistoryContextEntry:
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


def tool_response_message_ids(tokenizer: PreTrainedTokenizerBase, content_ids: Sequence[int]) -> tuple[int, ...]:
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


def task_content_ids(tokenizer: PreTrainedTokenizerBase, task_text: str) -> tuple[int, ...]:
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


def assistant_target_ids(tokenizer: PreTrainedTokenizerBase,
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

    # 固定部分已经超预算时，即使删除全部历史也无法构造合法样本。
    if fixed_budget > max_context_tokens:
        # system、current task 和 current observation 都不可裁剪，直接报告配置/样本不可能满足。
        raise RuntimeError(
            "Fixed session context exceeds the context token budget: "
            f"required={fixed_budget} available={max_context_tokens}"
        )

    # max_history_tokens 是 compact 后全部历史共同遵守的严格比例上限，关键历史也不能突破该预算。
    max_history_tokens = max(0, int(max_context_tokens * history_context_ratio))

    # hard_history_limit 是扣除固定部分后，历史在总上下文中真正可占用的硬上限。
    hard_history_limit = max(0, max_context_tokens - fixed_budget)

    # available_history 同时受严格比例和固定上下文剩余空间约束，不再因 force_keep 条目增长而扩张。
    available_history = min(hard_history_limit, max_history_tokens)

    # retained_indices 记录最终保留的 history_entries 下标。
    retained_indices: set[int] = set()

    # retained_tokens 统计当前已保留历史 token 数。
    retained_tokens = 0

    # compact 仍优先保留最近关键历史，但关键条目只享有优先级，不享有突破比例预算的永久保留权。
    for retain_force_keep in (True, False):
        # 每一优先级都从最近历史向更早历史扫描，使有限预算优先覆盖近端上下文。
        for index in range(len(history_entries) - 1, -1, -1):
            # 已在更高优先级阶段保留的条目无需重复处理。
            if index in retained_indices:
                continue

            # entry 是当前候选历史条目。
            entry = history_entries[index]

            # 当前阶段只处理对应 force_keep 优先级的条目。
            if bool(entry.force_keep) != retain_force_keep:
                continue

            # entry_len 是当前历史条目的 token 数。
            entry_len = len(entry.ids)

            # 加上该条会超过严格历史比例时直接删除；关键条目同样遵守该上限。
            if retained_tokens + entry_len > available_history:
                continue

            # 记录当前条目，最终会按原始时间顺序恢复排列。
            retained_indices.add(index)

            # 累计已保留 token 数。
            retained_tokens += entry_len

    # 按原始时间顺序恢复 retained entries，保证模型看到的上下文顺序仍然正确。
    return tuple(history_entries[index] for index in sorted(retained_indices))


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


def build_history_batch_tensors(
        samples: Sequence[SessionTrainingSample],
        *,
        loaded_history_start: int,
) -> tuple[torch.Tensor | None, torch.LongTensor | None]:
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

    # clip_slot_by_key 复用同一 batch 内重复 frame pair 已写入的输出槽位，避免重复解码和 YUV 转换。
    clip_slot_by_key: dict[tuple[Path, str, str, int, int], tuple[int, int]] = {}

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

            previous_path, current_path = entry.frame_pair

            # clip_key 同时包含 session、相对路径和目标尺寸，避免跨 session 同名帧错误复用。
            clip_key = (
                sample.turn.session_dir,
                previous_path,
                current_path,
                int(sample.history_frame_height),
                int(sample.history_frame_width),
            )

            # 相邻样本通常共享长历史前缀；直接复制前一行已转换的 12 通道槽位。
            existing_slot = clip_slot_by_key.get(clip_key)

            if existing_slot is not None:
                source_batch_index, source_slot_index = existing_slot
                batch_clips[batch_index, slot_index] = batch_clips[source_batch_index, source_slot_index]
                frame_indices[batch_index, slot_index] = int(entry.frame_index)
                continue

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

            # 记录已转换输出所在槽位；后续重复 frame pair 直接从 batch_clips 内复制。
            clip_slot_by_key[clip_key] = (batch_index, slot_index)

            # frame_indices 与刚写入的视觉 slot 一一对应，尾部 padding 保持 0。
            frame_indices[batch_index, slot_index] = int(entry.frame_index)

    # clip_tensor: [B, M, 12, H/2, W/2]。
    clip_tensor = torch.from_numpy(batch_clips)

    # frame_index_tensor: [B, M]，dtype=torch.long。
    frame_index_tensor = cast(
        torch.LongTensor,
        torch.from_numpy(frame_indices).to(dtype=torch.long),
    )

    # 返回 clips=[B, M, 12, H/2, W/2]、frame_indices=[B, M]。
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
