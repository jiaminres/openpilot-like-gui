from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, cast

import torch

# HuggingFace/torch 训练中 labels 使用 -100 表示该位置不参与交叉熵 loss。
IGNORE_INDEX = -100


@dataclass(frozen=True, slots=True)
class SequencePackingConfig:
    # max_context_tokens 是每条样本保留的最大上下文 token 数。
    max_context_tokens: int = 32_768

    # max_target_loss_tokens 是旧文本对路径中单次监督 target 的最大 token 数。
    max_target_loss_tokens: int = 1_024

    # micro_batch_size 是一次构造的样本行数 B。
    micro_batch_size: int = 1

    # pad_token_id 是右侧 padding 使用的 token。
    pad_token_id: int = 248_044

    # ignore_index 是 labels 中被 loss mask 掉的位置。
    ignore_index: int = IGNORE_INDEX

    def validate(self) -> None:
        # 上下文长度必须为正。
        if self.max_context_tokens <= 0:
            # 0 长度上下文无法构造有效输入。
            raise ValueError("max_context_tokens must be positive")
        # target chunk 长度必须为正。
        if self.max_target_loss_tokens <= 0:
            # 0 长度 target 没有监督信号。
            raise ValueError("max_target_loss_tokens must be positive")
        # micro batch 至少包含一条样本。
        if self.micro_batch_size <= 0:
            # 0 batch 无法训练。
            raise ValueError("micro_batch_size must be positive")


@dataclass(frozen=True, slots=True)
class GuiTextPairSample:
    # context_ids 是历史上下文 token 序列，形状语义为 [context_T]。
    context_ids: tuple[int, ...]
    # target_ids 是需要计算 loss 的 assistant 输出 token 序列，形状语义为 [target_T]。
    target_ids: tuple[int, ...]

    @classmethod
    def from_sequences(cls, context_ids: Sequence[int], target_ids: Sequence[int]) -> "GuiTextPairSample":
        # validated_context 是校验后的上下文 token。
        validated_context = _validate_token_ids(context_ids, field_name="context_ids")
        # validated_target 是校验后的监督 token。
        validated_target = _validate_token_ids(target_ids, field_name="target_ids")
        # 返回不可变样本，后续 batch 构造不会改写它。
        return cls(validated_context, validated_target)


@dataclass(frozen=True, slots=True)
class GuiTextPairBatch:
    # input_ids 是模型输入 token，形状 [B, T]。
    input_ids: torch.LongTensor

    # labels 是监督标签，形状 [B, T]，非监督位置为 IGNORE_INDEX。
    labels: torch.LongTensor

    # attention_mask 是 padding mask，形状 [B, T]，1 表示有效 token。
    attention_mask: torch.LongTensor

    # context_lengths 是每行上下文长度，长度 [B]。
    context_lengths: tuple[int, ...]

    # target_lengths 是每行 target 长度，长度 [B]。
    target_lengths: tuple[int, ...]

    # target_chunk_starts 记录每行 target chunk 在原 target_ids 中的起点。
    target_chunk_starts: tuple[int, ...]

    """
     history_clips 是 openpilot_like 历史视觉压缩片段，常见形状 [B, M, C, H, W] 或兼容后端形状。
    普通 Batch 和 Suffix Batch 的 M 取各行当前加载窗口内历史 slot 数的最大值，较短行在尾部补 0。
    当前加载窗口从 loaded_history_start_lengths 指定的全局历史 slot 开始，不一定包含样本的全部历史。
    Prefix Replay 只保留第 0 行共享历史，此时 M 是共享 Prefix 的精确历史长度，不需要跨行 Padding。
    """
    history_clips: torch.Tensor | None = None

    # frame_indices 是历史视觉 slot 对应的录制源 step 序号，形状 [B, M]。
    # 每个有效值来自该历史累计窗口末尾 SessionTrainingTurn.source_step，等于 steps.jsonl 的原始 step_index。
    # 它不是跨 session 的 sequence_index、turn 列表下标或 M 维 slot 下标；抽帧、合并和 compact 后可以不连续。
    # 尾部 Padding slot 保持 0，是否有效由 continuous history 长度元数据判断，不能仅凭数值判断。
    frame_indices: torch.LongTensor | None = None

    # pixel_values 是当前 Qwen 原生图像的 Packed Patch 矩阵，形状 [sum_i(T_i*H_i*W_i), patch_dim]。
    # patch_dim=C*T_patch*P_h*P_w；batch 内各图像沿第一维拼接，不保留独立 B 维。
    pixel_values: torch.Tensor | None = None

    # pixel_values_videos 使用相同的二维布局 [sum_i(T_i*H_i*W_i), patch_dim]，视频时间网格折叠在第一维。
    pixel_values_videos: torch.Tensor | None = None

    # image_grid_thw 是 Qwen 图像网格，形状通常 [N_image, 3]。
    image_grid_thw: torch.LongTensor | None = None

    # video_grid_thw 是 Qwen 视频网格，形状通常 [N_video, 3]。
    video_grid_thw: torch.LongTensor | None = None

    # mm_token_type_ids 标识多模态 token 类型，形状 [B, T]。
    mm_token_type_ids: torch.IntTensor | None = None

    # continuous_prefix_lengths 是每行共享 prefix token 长度，长度 [B]。
    continuous_prefix_lengths: tuple[int, ...] = ()

    # continuous_suffix_lengths 是每行私有 suffix token 长度，长度 [B]。
    continuous_suffix_lengths: tuple[int, ...] = ()

    # current_context_suffix_lengths 是 suffix 内当前上下文长度，长度 [B]。
    current_context_suffix_lengths: tuple[int, ...] = ()

    # continuous_prefix_history_lengths 是共享 prefix 已包含的历史视觉 slot 数，长度 [B]。
    continuous_prefix_history_lengths: tuple[int, ...] = ()

    # continuous_suffix_history_lengths 是 suffix 内新增的历史视觉 slot 数，长度 [B]。
    continuous_suffix_history_lengths: tuple[int, ...] = ()

    # continuous_safe_commit_lengths 是前向后允许提交进 base cache 的 token 长度，长度 [B]。
    continuous_safe_commit_lengths: tuple[int, ...] = ()

    # continuous_safe_commit_history_lengths 是允许提交进视觉历史 cache 的 slot 数，长度 [B]。
    continuous_safe_commit_history_lengths: tuple[int, ...] = ()

    # loaded_history_start_lengths 是当前 history_clips 第 0 个 slot 在全局历史中的起点，长度 [B]。
    loaded_history_start_lengths: tuple[int, ...] = ()

    # continuous_segment_ids 是每行所属 compact/session 段；cache 只能在相同 segment 内复用。
    continuous_segment_ids: tuple[int, ...] = ()
    # Optional target weights aligned with labels. None is ordinary uniform CE;
    # ignored/context/padding positions must be zero when weights are supplied.
    loss_weights: torch.Tensor | None = None
    # Explicit history-anchor ownership; a literal reserved ID in ordinary
    # prose is not a history image. Native current-image pads are independent.
    history_memory_mask: torch.BoolTensor | None = None
    # One flag per physical row, not per occurrence of a token. The position
    # is always the first new action after context_lengths (also after slicing).
    suppress_think_rows: tuple[bool, ...] = ()
    # Physical suffix row -> unique decision row, for sharing vision features.
    vision_sources: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class TextPairBatchPlanItem:
    # sample_index 指向 cycler.samples 中的样本。
    sample_index: int
    # target_chunk_start 指向该样本 target_ids 中本次监督 chunk 的起点。
    target_chunk_start: int


@dataclass(frozen=True, slots=True)
class TextPairBatchCycler:
    # samples 是可循环采样的文本对样本集合。
    samples: tuple[GuiTextPairSample, ...]
    # config 是打包参数。
    config: SequencePackingConfig
    # plan 是按 target chunk 展开的训练顺序。
    plan: tuple[TextPairBatchPlanItem, ...]

    @classmethod
    def from_samples(cls, samples: Sequence[GuiTextPairSample],
                     config: SequencePackingConfig = SequencePackingConfig()) -> "TextPairBatchCycler":
        # 校验打包参数。
        config.validate()
        # 样本集合不能为空。
        if not samples:
            # 空集合无法循环构造 batch。
            raise ValueError("samples cannot be empty")
        # immutable_samples 固定样本顺序，避免外部列表后续变化。
        immutable_samples = tuple(samples)
        # plan 收集每个 sample 的所有 target chunk。
        plan: list[TextPairBatchPlanItem] = []
        # 遍历所有样本。
        for sample_index, sample in enumerate(immutable_samples):
            # 按 max_target_loss_tokens 把长 target 拆成多个监督 chunk。
            for chunk_start in range(0, len(sample.target_ids), config.max_target_loss_tokens):
                # 记录该 chunk 的样本下标和 target 起点。
                plan.append(TextPairBatchPlanItem(sample_index=sample_index, target_chunk_start=chunk_start))
        # 至少要产生一个监督 chunk。
        if not plan:
            # 所有 target 为空时无法训练。
            raise ValueError("samples produce no target chunks")
        # 返回可循环 batch 计划。
        return cls(samples=immutable_samples, config=config, plan=tuple(plan))

    def batch_for_step(self, step: int) -> GuiTextPairBatch:
        # step 必须非负。
        if step < 0:
            # 负 step 无法映射到循环计划。
            raise ValueError("step cannot be negative")
        # selected 是本 step 选中的 plan 项，长度为 micro_batch_size。
        selected = [
            self.plan[(step * self.config.micro_batch_size + offset) % len(self.plan)]
            for offset in range(self.config.micro_batch_size)
        ]
        # 根据选中的样本和 chunk 起点构造 [B, T] batch。
        return build_text_pair_batch(
            [self.samples[item.sample_index] for item in selected],
            self.config,
            target_chunk_starts=[item.target_chunk_start for item in selected],
        )


def build_text_pair_batch(
        samples: Sequence[GuiTextPairSample],
        config: SequencePackingConfig = SequencePackingConfig(),
        *,
        target_chunk_start: int = 0,
        target_chunk_starts: Sequence[int] | None = None,
) -> GuiTextPairBatch:
    # 校验打包参数。
    config.validate()
    # batch 至少包含一条样本。
    if not samples:
        # 空 batch 无法训练。
        raise ValueError("samples cannot be empty")
    # 实际样本数不能超过配置的 micro_batch_size。
    if len(samples) > config.micro_batch_size:
        # 调用方需要调大 micro_batch_size 或减少输入样本。
        raise ValueError(f"batch size {len(samples)} exceeds micro_batch_size {config.micro_batch_size}")
    # 统一 target_chunk_start 不能为负。
    if target_chunk_start < 0:
        # 负偏移无法切片 target。
        raise ValueError("target_chunk_start cannot be negative")
    # 支持每行样本单独指定 target chunk 起点。
    if target_chunk_starts is not None:
        # 每行样本必须对应一个 chunk 起点。
        if len(target_chunk_starts) != len(samples):
            # 长度不匹配会导致 batch 行错位。
            raise ValueError("target_chunk_starts length must match samples")
        # chunk_start_values 是校验后的每行起点。
        chunk_start_values = tuple(_validate_chunk_start(value) for value in target_chunk_starts)
    else:
        # 未单独提供时，所有样本共享同一个 target_chunk_start。
        chunk_start_values = tuple(target_chunk_start for _ in samples)

    # packed_inputs 暂存未 padding 的输入 token 行，每行长度 Ti。
    packed_inputs: list[list[int]] = []
    # packed_labels 暂存未 padding 的 label 行，每行长度 Ti。
    packed_labels: list[list[int]] = []
    # context_lengths 记录每行上下文长度。
    context_lengths: list[int] = []
    # target_lengths 记录每行监督 target 长度。
    target_lengths: list[int] = []
    # chunk_starts 记录每行 target chunk 起点。
    chunk_starts: list[int] = []

    # 逐行构造 context + target。
    for sample, chunk_start in zip(samples, chunk_start_values, strict=True):
        # target_chunk 是本行参与 loss 的监督 token，形状 [target_T]。
        target_chunk = sample.target_ids[chunk_start: chunk_start + config.max_target_loss_tokens]
        # target_chunk 不能为空。
        if not target_chunk:
            # 起点越过 target 末尾时无法训练。
            raise ValueError("target_chunk_start is past the sample target length")

        # available_context 是 target 之外可保留的最大 context 长度。
        available_context = max(config.max_context_tokens - len(target_chunk), 1)
        # context 从尾部截断，形状 [context_T]。
        context = sample.context_ids[-available_context:]

        # input_ids 拼接成 [context_T + target_T]。
        input_ids = list(context) + list(target_chunk)
        # labels 只在 target 位置给监督；context 位置全部屏蔽 loss。
        labels = [config.ignore_index] * len(context) + list(target_chunk)

        # 记录未 padding 输入行。
        packed_inputs.append(input_ids)
        # 记录未 padding label 行。
        packed_labels.append(labels)
        # 记录上下文长度。
        context_lengths.append(len(context))
        # 记录 target 长度。
        target_lengths.append(len(target_chunk))
        # 记录 target chunk 起点。
        chunk_starts.append(chunk_start)

    # max_len 是本 batch padding 后的序列长度 T。
    max_len = max(len(row) for row in packed_inputs)
    # batch_input_ids 暂存 padding 后输入，最终形状 [B, T]。
    batch_input_ids: list[list[int]] = []
    # batch_labels 暂存 padding 后 label，最终形状 [B, T]。
    batch_labels: list[list[int]] = []
    # batch_attention 暂存 padding mask，最终形状 [B, T]。
    batch_attention: list[list[int]] = []

    # 逐行右侧 padding 到统一长度 T。
    for input_ids, labels in zip(packed_inputs, packed_labels, strict=True):
        # pad_count 是该行需要补的 token 数。
        pad_count = max_len - len(input_ids)
        # 输入 padding 使用 pad_token_id。
        batch_input_ids.append(input_ids + [config.pad_token_id] * pad_count)
        # label padding 使用 ignore_index，避免 padding 参与 loss。
        batch_labels.append(labels + [config.ignore_index] * pad_count)
        # attention_mask 中真实 token 为 1，padding 为 0。
        batch_attention.append([1] * len(input_ids) + [0] * pad_count)

    # 返回 torch batch；input_ids/labels/attention_mask 的形状均为 [B, T]。
    return GuiTextPairBatch(
        input_ids=torch.tensor(batch_input_ids, dtype=torch.long),
        labels=torch.tensor(batch_labels, dtype=torch.long),
        attention_mask=torch.tensor(batch_attention, dtype=torch.long),
        context_lengths=tuple(context_lengths),
        target_lengths=tuple(target_lengths),
        target_chunk_starts=tuple(chunk_starts),
    )


def build_continuous_suffix_batch(batch: GuiTextPairBatch) -> GuiTextPairBatch:
    # ------------------------------- 校验连续 Batch 元数据 -------------------------------
    # 本函数用于尚无 reusable prefix state 的完整 Replay 路径：从完整 Batch 中移除共享 Prefix，
    # 只保留每行需要参与本轮有梯度前向的当前上下文、当前原生图像和监督 Target。

    # continuous_prefix_lengths 必须存在，表示每行共享 prefix 长度。
    if not batch.continuous_prefix_lengths:
        # 没有 prefix 元数据无法切 suffix。
        raise ValueError("batch is missing continuous_prefix_lengths")

    # continuous_suffix_lengths 必须存在，表示每行私有 suffix 长度。
    if not batch.continuous_suffix_lengths:
        # 没有 suffix 元数据无法切 suffix。
        raise ValueError("batch is missing continuous_suffix_lengths")

    # current_context_suffix_lengths 必须存在，表示 suffix 中不参与 loss 的当前上下文长度。
    if not batch.current_context_suffix_lengths:
        # 缺失该字段无法计算 target_len。
        raise ValueError("batch is missing current_context_suffix_lengths")

    # batch_size 是输入行数 B。
    batch_size = int(batch.input_ids.shape[0])

    # continuous 相关长度必须每行都有一个值。
    if not (
            len(batch.continuous_prefix_lengths)
            == len(batch.continuous_suffix_lengths)
            == len(batch.current_context_suffix_lengths)
            == len(batch.target_lengths)
            == batch_size
    ):
        # 长度不一致会导致切片坐标错位。
        raise ValueError("continuous length metadata must have one entry per sample")

    # 校验可提交长度 metadata。
    _validate_continuous_safe_commit_metadata(batch)

    # ------------------------------- 初始化 Suffix Token 容器 -------------------------------
    # suffix_inputs 收集每行 suffix input_ids，切片前形状 [suffix_Ti]。
    suffix_inputs: list[torch.Tensor] = []

    # suffix_labels 收集每行 suffix labels，切片前形状 [suffix_Ti]。
    suffix_labels: list[torch.Tensor] = []
    suffix_weights: list[torch.Tensor] = []
    if batch.loss_weights is not None and batch.loss_weights.shape != batch.labels.shape:
        raise ValueError("loss_weights must align with labels")

    # suffix_attention 收集每行 suffix attention_mask，切片前形状 [suffix_Ti]。
    suffix_attention: list[torch.Tensor] = []

    # suffix_mm 收集每行 suffix mm_token_type_ids，切片前形状 [suffix_Ti]。
    suffix_mm: list[torch.Tensor] = []
    suffix_history_masks: list[torch.Tensor] = []

    # context_lengths 记录 suffix 内上下文长度。
    context_lengths: list[int] = []

    # target_lengths 记录 suffix 内 target 长度。
    target_lengths: list[int] = []

    # max_suffix_len 是 padding 后 suffix 序列长度 T_suffix。
    max_suffix_len = max(int(length) for length in batch.continuous_suffix_lengths)

    # ------------------------------- 逐行切分 Token Suffix -------------------------------
    # 逐行从完整 batch 中切出 suffix。
    for batch_index in range(batch_size):
        # prefix_len 是该行共享 prefix token 数。
        prefix_len = int(batch.continuous_prefix_lengths[batch_index])

        # suffix_len 是该行私有 suffix token 数。
        suffix_len = int(batch.continuous_suffix_lengths[batch_index])

        # current_context_suffix_len 是 suffix 中当前上下文 token 数。
        current_context_suffix_len = int(batch.current_context_suffix_lengths[batch_index])

        # prefix 可以为 0，suffix 和当前上下文必须为正。
        if prefix_len < 0 or suffix_len <= 0 or current_context_suffix_len <= 0:
            # 非法长度无法构造训练 suffix。
            raise ValueError("continuous suffix lengths must be positive, except prefix may be zero")

        # suffix 必须包含当前 target token。
        if current_context_suffix_len >= suffix_len:
            # 否则切出的 suffix 只有上下文，没有监督目标。
            raise ValueError("continuous suffix must include target tokens after the current context suffix")

        # non_pad_len 是该行有效 token 数。
        non_pad_len = int(batch.attention_mask[batch_index].sum().item())

        # prefix + suffix 必须正好覆盖该行有效 token。
        if prefix_len + suffix_len != non_pad_len:
            # 元数据与 attention_mask 不一致说明 batch 构造错误。
            raise ValueError(
                "continuous prefix/suffix lengths do not match non-padding length: "
                f"prefix={prefix_len} suffix={suffix_len} non_pad={non_pad_len}"
            )

        # target_len 是 suffix 末尾参与 loss 的 token 数。
        target_len = suffix_len - current_context_suffix_len

        # target_len 必须与 batch.target_lengths 对齐。
        if target_len != int(batch.target_lengths[batch_index]):
            # 否则 loss mask 与 target 长度不一致。
            raise ValueError(
                "continuous suffix target length mismatch: "
                f"suffix_target={target_len} batch_target={batch.target_lengths[batch_index]}"
            )

        # start/end 是完整 [B, T] 张量中 suffix 的 token 区间。
        start = prefix_len

        end = prefix_len + suffix_len

        # pad_count 让所有 suffix 行右侧 padding 到 max_suffix_len。
        pad_count = max_suffix_len - suffix_len

        # 切 input_ids[batch_index, start:end] 为 [suffix_len]，再 padding 到 [T_suffix]。
        suffix_inputs.append(
            _right_pad_tensor(
                batch.input_ids[batch_index, start:end],
                pad_count,
                batch.input_ids.new_tensor(248_044),
            )
        )

        # labels 同样切成 [suffix_len]，padding 位置使用 IGNORE_INDEX。
        suffix_labels.append(
            _right_pad_tensor(
                batch.labels[batch_index, start:end],
                pad_count,
                batch.labels.new_tensor(IGNORE_INDEX),
            )
        )
        if batch.loss_weights is not None:
            suffix_weights.append(_right_pad_tensor(
                batch.loss_weights[batch_index, start:end], pad_count, batch.loss_weights.new_tensor(0)))

        # attention_mask 同样切成 [suffix_len]，padding 位置使用 0。
        suffix_attention.append(
            _right_pad_tensor(
                batch.attention_mask[batch_index, start:end],
                pad_count,
                batch.attention_mask.new_tensor(0),
            )
        )

        # 如果存在多模态 token 类型，也同步切 suffix。
        if batch.mm_token_type_ids is not None:
            # mm_token_type_ids 从 [B, T] 切为 [T_suffix]。
            suffix_mm.append(
                _right_pad_tensor(
                    batch.mm_token_type_ids[batch_index, start:end],
                    pad_count,
                    batch.mm_token_type_ids.new_tensor(0),
                )
            )
        if batch.history_memory_mask is not None:
            if batch.history_memory_mask.shape!=batch.input_ids.shape or batch.history_memory_mask.dtype!=torch.bool:
                raise ValueError("history_memory_mask must be boolean and align with input IDs")
            suffix_history_masks.append(_right_pad_tensor(batch.history_memory_mask[batch_index,start:end],
                pad_count,batch.history_memory_mask.new_tensor(False)))

        # 记录该行 suffix 内上下文长度。
        context_lengths.append(current_context_suffix_len)

        # 记录该行 suffix 内 target 长度。
        target_lengths.append(target_len)

    # ------------------------------- 堆叠 Suffix Token 张量 -------------------------------
    # cast 只收紧静态类型，不会复制张量；stack 后的三个张量均为 [B, T_suffix]、dtype=torch.long。
    suffix_input_ids = cast(
        torch.LongTensor,
        torch.stack(suffix_inputs, dim=0).contiguous(),
    )
    suffix_label_ids = cast(
        torch.LongTensor,
        torch.stack(suffix_labels, dim=0).contiguous(),
    )
    suffix_attention_mask = cast(
        torch.LongTensor,
        torch.stack(suffix_attention, dim=0).contiguous(),
    )

    # mm_token_type_ids 使用 int32；没有多模态类型输入时保持 None。
    suffix_mm_token_type_ids = (
        cast(
            torch.IntTensor,
            torch.stack(suffix_mm, dim=0).contiguous(),
        )
        if suffix_mm
        else None
    )

    # ------------------------------- 切分 Openpilot 历史视觉 Suffix -------------------------------
    # suffix_history 切出 suffix 对应的历史视觉 memory。
    # 起点是各行共享 Prefix 已包含的历史 slot 数，长度是各行 Prefix 之后的私有历史 slot 数。
    # _slice_history_batch 会按最长私有历史补齐 M 维，较短行尾部使用全 0 slot。
    suffix_history = _slice_history_batch(
        batch,
        start_lengths=batch.continuous_prefix_history_lengths or tuple(0 for _index in range(batch_size)),
        slice_lengths=batch.continuous_suffix_history_lengths or tuple(0 for _index in range(batch_size)),
        first_row_only=False,
    )

    # ------------------------------- 构造训练 Suffix Batch -------------------------------
    # 返回只包含 suffix 的 batch；input_ids/labels/attention_mask 形状为 [B, T_suffix]。
    return GuiTextPairBatch(
        # ------------------------------- Suffix Token 张量 -------------------------------
        # 每行只保留共享 Prefix 之后的当前上下文和监督 Target，并统一右侧 Padding。
        input_ids=suffix_input_ids,

        # labels 与 input_ids 使用相同切片；上下文和 Padding 位置仍为 IGNORE_INDEX。
        labels=suffix_label_ids,
        loss_weights=None if batch.loss_weights is None else torch.stack(suffix_weights, dim=0).contiguous(),
        suppress_think_rows=batch.suppress_think_rows,
        vision_sources=batch.vision_sources,

        # attention_mask 中真实 Suffix Token 为 1，右侧 Padding 为 0。
        attention_mask=suffix_attention_mask,

        # ------------------------------- Suffix 文本长度元数据 -------------------------------
        # context_lengths 是每行 Suffix 内、Target 之前的当前上下文长度。
        context_lengths=tuple(context_lengths),

        # target_lengths 是每行 Suffix 尾部参与监督的 Target 长度。
        target_lengths=tuple(target_lengths),

        # Target 内容没有重新分块，因此沿用原 Batch 的 Target Chunk 起点。
        target_chunk_starts=batch.target_chunk_starts,

        # ------------------------------- Openpilot 历史视觉 Suffix -------------------------------
        # history_clips 只包含共享 Prefix 历史之后的各行私有视觉 slot。
        history_clips=suffix_history[0],

        # frame_indices 与 history_clips 的有效 slot 一一对应，Padding slot 保持 0。
        frame_indices=suffix_history[1],

        # ------------------------------- 当前 Qwen 原生视觉输入 -------------------------------
        # 当前帧属于有梯度 Suffix，原生图像特征和网格信息全部原样保留。
        pixel_values=batch.pixel_values,
        pixel_values_videos=batch.pixel_values_videos,
        image_grid_thw=batch.image_grid_thw,
        video_grid_thw=batch.video_grid_thw,
        mm_token_type_ids=suffix_mm_token_type_ids,
        history_memory_mask=(torch.stack(suffix_history_masks,dim=0).contiguous()
                             if suffix_history_masks else None),

        # ------------------------------- 连续 Cache Token 坐标 -------------------------------
        # 以下长度仍使用完整样本坐标系，供 Continuous Cache 关联已 Replay 的共享 Prefix。
        continuous_prefix_lengths=batch.continuous_prefix_lengths,
        continuous_suffix_lengths=batch.continuous_suffix_lengths,
        current_context_suffix_lengths=batch.current_context_suffix_lengths,

        # ------------------------------- 连续 Cache 历史视觉坐标 -------------------------------
        # 返回张量已经移除共享 Prefix 历史，因此其本地 Prefix History 长度统一为 0。
        continuous_prefix_history_lengths=tuple(0 for _index in range(batch_size)),

        # 每行仍保留原先的私有历史 Suffix 长度，用于忽略尾部 Padding slot。
        continuous_suffix_history_lengths=batch.continuous_suffix_history_lengths,

        # ------------------------------- Safe Commit 元数据 -------------------------------
        # Safe Commit 终点仍采用完整样本坐标，后续会结合已省略 Prefix 换算成本地坐标。
        continuous_safe_commit_lengths=batch.continuous_safe_commit_lengths,
        continuous_safe_commit_history_lengths=batch.continuous_safe_commit_history_lengths,

        # ------------------------------- 已加载窗口与 Segment 身份 -------------------------------
        # suffix history_clips 已从共享 prefix history 之后切出，因此全局起点就是 prefix history 长度。
        loaded_history_start_lengths=batch.continuous_prefix_history_lengths,

        # Segment 身份保持不变，禁止该 Suffix 与其他 Session、Compact 段或 Epoch 的 Cache 混用。
        continuous_segment_ids=batch.continuous_segment_ids,
    )


def build_continuous_prefix_replay_batch(batch: GuiTextPairBatch) -> GuiTextPairBatch:
    if batch.loss_weights is not None and batch.loss_weights.shape != batch.labels.shape:
        raise ValueError("loss_weights must align with labels")
    # ------------------------------- 校验共享 Token Prefix 元数据 -------------------------------
    # continuous_prefix_lengths 必须存在。
    if not batch.continuous_prefix_lengths:
        # 没有 prefix 长度无法构造 replay batch。
        raise ValueError("batch is missing continuous_prefix_lengths")

    # prefix_len 是所有样本共享的 prefix token 数。
    prefix_len = int(batch.continuous_prefix_lengths[0])

    # replay prefix 必须非空。
    if prefix_len <= 0:
        # 0 长度 prefix 没有 replay 意义。
        raise ValueError("continuous prefix replay requires a nonzero prefix")

    # ------------------------------- 校验 Batch 各行 Prefix 完全一致 -------------------------------
    # 校验所有行共享完全相同的 prefix。
    for batch_index, current_prefix_len in enumerate(batch.continuous_prefix_lengths):
        # 每行 prefix 长度必须一致。
        if int(current_prefix_len) != prefix_len:
            # continuous batch 的 prefix cache 只能由共享 prefix 构造。
            raise ValueError("continuous prefix replay requires all samples to share the same prefix length")

        # non_pad_len 是该行有效 token 数。
        non_pad_len = int(batch.attention_mask[batch_index].sum().item())

        # prefix 不能超过该行有效 token。
        if prefix_len > non_pad_len:
            # 超出说明 length metadata 损坏。
            raise ValueError(f"continuous prefix length {prefix_len} exceeds non-padding length {non_pad_len}")

        # 每行 prefix token 必须与第 0 行完全相同，形状比较 [prefix_len]。
        if not torch.equal(batch.input_ids[batch_index, :prefix_len], batch.input_ids[0, :prefix_len]):
            # 不一致说明不能复用同一个 base cache。
            raise ValueError("continuous prefix replay requires identical prefix tokens across samples")

    # ------------------------------- 排除当前 Qwen 原生视觉 Token -------------------------------
    # prefix_mm_token_type_ids 保存 prefix 内的多模态 token 类型。
    prefix_mm_token_type_ids: torch.IntTensor | None = None

    # 如果存在 mm_token_type_ids，同步切出 prefix。
    if batch.mm_token_type_ids is not None:
        # prefix_mm_token_type_ids 形状为 [1, prefix_len]。
        prefix_mm_token_type_ids = cast(
            torch.IntTensor,
            batch.mm_token_type_ids[:1, :prefix_len].clone(memory_format=torch.contiguous_format),
        )

        # prefix replay 不能包含当前 Qwen native image token。
        if int((prefix_mm_token_type_ids == 1).sum().item()) != 0:
            # 当前原生图像只能留在 suffix 训练阶段。
            raise ValueError("continuous prefix replay cannot contain current Qwen native image tokens")

    # ------------------------------- 解析共享历史视觉 Prefix -------------------------------
    # batch_size 是原 batch 行数 B。
    batch_size = int(batch.input_ids.shape[0])

    # 优先使用显式 prefix 历史长度。
    if batch.continuous_prefix_history_lengths:
        # prefix_history_lengths 长度为 [B]。
        prefix_history_lengths = batch.continuous_prefix_history_lengths
    elif batch.history_clips is not None:
        # 没有显式长度时，默认每行全部 history slot 都属于 prefix。
        prefix_history_lengths = tuple(int(batch.history_clips.shape[1]) for _index in range(batch_size))
    else:
        # 没有 history_clips 时，prefix 历史长度为 0。
        prefix_history_lengths = tuple(0 for _index in range(batch_size))

    # ------------------------------- 校验并切出首行共享历史 -------------------------------
    # 校验 safe commit metadata。
    _validate_continuous_safe_commit_metadata(batch)

    # 从历史视觉 batch 中只取第 0 行共享 prefix history。
    prefix_history = _slice_history_batch(
        batch,
        # 完整 Replay 从全局历史 Slot 0 开始读取每一行的 Prefix History。
        start_lengths=tuple(0 for _index in range(batch_size)),

        # slice_lengths 使用每行声明的共享 Prefix History Slot 数。
        slice_lengths=prefix_history_lengths,

        # 共享 Prefix 只需要 Replay 第 0 行，避免复制其余样本的相同历史。
        first_row_only=True,
    )

    # Replay tensors own their exact storage rather than retaining a whole
    # multi-row batch through otherwise-contiguous first-row views.
    replay_input_ids = cast(torch.LongTensor, batch.input_ids[:1, :prefix_len].clone(memory_format=torch.contiguous_format))

    # full_like 保持源 labels 的 long dtype；cast 消除构造 GuiTextPairBatch 时的通用 Tensor 类型警告。
    replay_labels = cast(
        torch.LongTensor,
        torch.full_like(batch.labels[:1, :prefix_len], IGNORE_INDEX),
    )

    # attention_mask 切片保持 long dtype 和连续内存布局，cast 同样不产生运行时转换。
    replay_attention_mask = cast(
        torch.LongTensor,
        batch.attention_mask[:1, :prefix_len].clone(memory_format=torch.contiguous_format),
    )

    # ------------------------------- 构造单行 Prefix Replay Batch -------------------------------
    # 返回单行 replay batch；input_ids/labels/attention_mask 形状为 [1, prefix_len]。
    return GuiTextPairBatch(
        # ------------------------------- Replay Token 张量 -------------------------------
        # input_ids 只保留第 0 行的共享 Prefix，并转为连续内存布局。
        input_ids=replay_input_ids,

        # Detached Replay 不参与 Loss，全部 Label 使用 IGNORE_INDEX。
        labels=replay_labels,
        loss_weights=None if batch.loss_weights is None else torch.zeros_like(batch.loss_weights[:1, :prefix_len]),

        # attention_mask 与共享 Prefix 使用相同的单行切片。
        attention_mask=replay_attention_mask,

        # ------------------------------- Replay 文本长度元数据 -------------------------------
        # Replay Batch 的全部 Token 都属于上下文，没有监督 Target。
        context_lengths=(prefix_len,),
        target_lengths=(0,),
        target_chunk_starts=(0,),

        # ------------------------------- Openpilot 历史视觉输入 -------------------------------
        # prefix_history 已裁成第 0 行共享历史，其 Clip 与帧序号保持同一 Slot 区间。
        # Replay inputs outlive the current B2 batch in the reverse-VJP
        # transition table. contiguous() alone would retain that larger storage.
        history_clips=(None if prefix_history[0] is None else
                       prefix_history[0].clone(memory_format=torch.contiguous_format)),
        frame_indices=(None if prefix_history[1] is None else
                       cast(torch.LongTensor, prefix_history[1].clone(memory_format=torch.contiguous_format))),

        # ------------------------------- 禁用当前 Qwen 原生视觉输入 -------------------------------
        # 当前原生图像属于训练 Suffix，不能进入无梯度的 Prefix Replay。
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,

        # Prefix 内若存在其他多模态类型标记，则保留其单行切片；原生图像类型已在前面拒绝。
        mm_token_type_ids=prefix_mm_token_type_ids,
        history_memory_mask=(None if batch.history_memory_mask is None else
            batch.history_memory_mask[:1,:prefix_len].clone(memory_format=torch.contiguous_format)),

        # ------------------------------- 重建 Replay Continuous 坐标 -------------------------------
        # 新 Batch 从本地 Token 0 开始执行，因此不再有已提交 Prefix。
        continuous_prefix_lengths=(0,),

        # 原 Batch 的共享 Prefix 现在成为 Replay Batch 需要完整执行的 Suffix。
        continuous_suffix_lengths=(prefix_len,),

        # Replay Batch 的全部 Token 都属于当前上下文 Suffix。
        current_context_suffix_lengths=(prefix_len,),

        # 历史视觉坐标同样从 0 开始，全部共享历史归入 Replay Suffix。
        continuous_prefix_history_lengths=(0,),
        continuous_suffix_history_lengths=(prefix_history_lengths[0],),

        # ------------------------------- Replay Safe Commit 边界 -------------------------------
        # Replay 完成后允许把全部 Prefix Token 和对应历史 Slot 提交为 committed state。
        continuous_safe_commit_lengths=(prefix_len,),
        continuous_safe_commit_history_lengths=(prefix_history_lengths[0],),

        # Replay 从历史 Slot 0 加载，没有省略旧视觉 Prefix。
        loaded_history_start_lengths=(0,),

        # ------------------------------- 保留轨迹 Segment 身份 -------------------------------
        # 单行 Replay 继承原 Batch 第 0 行 Segment ID，禁止跨 Session/Compact 段复用。
        continuous_segment_ids=(batch.continuous_segment_ids[0],) if batch.continuous_segment_ids else (),
    )


def continuous_safe_commit_suffix_lengths(batch: GuiTextPairBatch) -> tuple[int, ...]:
    # 先校验 commit metadata 是否自洽。
    _validate_continuous_safe_commit_metadata(batch)

    # 没有 safe commit 信息时返回空 tuple。
    if not batch.continuous_safe_commit_lengths:
        # 调用方会跳过 commit suffix。
        return ()

    # 返回每行 suffix 内可安全提交的 token 数，长度 [B]。
    return tuple(
        max(0, int(commit_len) - int(prefix_len))
        for commit_len, prefix_len in
        zip(batch.continuous_safe_commit_lengths, batch.continuous_prefix_lengths, strict=True)
    )


def _validate_continuous_safe_commit_metadata(batch: GuiTextPairBatch) -> None:
    # 两类 safe commit 元数据都缺失时，不需要校验。
    if not batch.continuous_safe_commit_lengths and not batch.continuous_safe_commit_history_lengths:
        # 普通 batch 或旧 batch 允许没有 commit 元数据。
        return
    # batch_size 是输入行数 B。
    batch_size = int(batch.input_ids.shape[0])
    # 只提供 history commit 没有 token commit 是非法的。
    if not batch.continuous_safe_commit_lengths:
        # history commit 依赖 token commit 的坐标系。
        raise ValueError("continuous_safe_commit_history_lengths requires continuous_safe_commit_lengths")
    # safe commit token 长度必须每行一个。
    if len(batch.continuous_safe_commit_lengths) != batch_size:
        # 长度不一致会导致行坐标错位。
        raise ValueError("continuous_safe_commit_lengths must have one entry per sample")
    # token commit 需要 prefix 长度作为下界。
    if not batch.continuous_prefix_lengths or len(batch.continuous_prefix_lengths) != batch_size:
        # 缺失 prefix 无法判断 commit 是否越界。
        raise ValueError("continuous_safe_commit_lengths requires continuous_prefix_lengths per sample")
    # token commit 需要 suffix 长度作为上界。
    if not batch.continuous_suffix_lengths or len(batch.continuous_suffix_lengths) != batch_size:
        # 缺失 suffix 无法判断 commit 是否越界。
        raise ValueError("continuous_safe_commit_lengths requires continuous_suffix_lengths per sample")
    # 逐行校验 safe commit token 坐标。
    for index, (commit_len, prefix_len, suffix_len) in enumerate(
            zip(
                batch.continuous_safe_commit_lengths,
                batch.continuous_prefix_lengths,
                batch.continuous_suffix_lengths,
                strict=True,
            )
    ):
        # commit_len 是完整 prefix+suffix 坐标系中的可提交 token 终点。
        commit_len = int(commit_len)
        # prefix_len 是该行共享 prefix 长度。
        prefix_len = int(prefix_len)
        # suffix_len 是该行私有 suffix 长度。
        suffix_len = int(suffix_len)
        # non_pad_len 是实际有效 token 数。
        non_pad_len = int(batch.attention_mask[index].sum().item())
        # total_coordinate_non_pad_len 兼容 suffix-only batch 与完整 batch 两种坐标。
        total_coordinate_non_pad_len = non_pad_len if non_pad_len >= prefix_len + suffix_len else prefix_len + non_pad_len
        # commit 不能小于 prefix。
        if commit_len < prefix_len:
            # 小于 prefix 会尝试回退已提交 cache。
            raise ValueError("continuous_safe_commit_lengths cannot be smaller than continuous_prefix_lengths")
        # commit 不能超过当前行可用 token。
        if commit_len > prefix_len + suffix_len or commit_len > total_coordinate_non_pad_len:
            # 超出有效 token 会提交未计算或 padding 位置。
            raise ValueError("continuous_safe_commit_lengths cannot exceed non-padding sample length")
    # 有 history commit 信息时继续校验 history 坐标。
    if batch.continuous_safe_commit_history_lengths:
        # history commit 长度必须每行一个。
        if len(batch.continuous_safe_commit_history_lengths) != batch_size:
            # 长度不一致会导致历史视觉 slot 坐标错位。
            raise ValueError("continuous_safe_commit_history_lengths must have one entry per sample")
        # prefix history 长度若存在，也必须每行一个。
        if batch.continuous_prefix_history_lengths and len(batch.continuous_prefix_history_lengths) != batch_size:
            # 缺失行会导致下界校验错误。
            raise ValueError("continuous_prefix_history_lengths must have one entry per sample")
        # suffix history 长度若存在，也必须每行一个。
        if batch.continuous_suffix_history_lengths and len(batch.continuous_suffix_history_lengths) != batch_size:
            # 缺失行会导致上界校验错误。
            raise ValueError("continuous_suffix_history_lengths must have one entry per sample")
        # 逐行校验可提交历史视觉 slot。
        for index, commit_history_len in enumerate(batch.continuous_safe_commit_history_lengths):
            # commit_history_len 是完整历史坐标系中的可提交 slot 终点。
            commit_history_len = int(commit_history_len)
            # prefix_history_len 是已提交 prefix 历史 slot 下界。
            prefix_history_len = int(
                batch.continuous_prefix_history_lengths[index]) if batch.continuous_prefix_history_lengths else 0
            # suffix_history_len 是本 suffix 新增历史 slot 数。
            suffix_history_len = int(
                batch.continuous_suffix_history_lengths[index]) if batch.continuous_suffix_history_lengths else 0
            # history commit 不能小于 prefix history。
            if commit_history_len < prefix_history_len:
                # 否则会回退已提交历史视觉 cache。
                raise ValueError(
                    "continuous_safe_commit_history_lengths cannot be smaller than continuous_prefix_history_lengths")
            # history commit 不能超过可用历史 slot。
            if commit_history_len > prefix_history_len + suffix_history_len:
                # 否则会提交不存在的视觉 memory slot。
                raise ValueError("continuous_safe_commit_history_lengths cannot exceed available history slots")


def _right_pad_tensor(values: torch.Tensor, pad_count: int, pad_value: torch.Tensor) -> torch.Tensor:
    # 不需要 padding 时只保证连续布局。
    if pad_count <= 0:
        # 输入 values 形状通常为 [T]。
        return values.contiguous()

    # padding 是一维右侧 padding 张量，形状 [pad_count]。
    padding = torch.full((pad_count,), int(pad_value.item()), dtype=values.dtype, device=values.device)

    # 拼接后形状为 [T + pad_count]。
    return torch.cat((values, padding), dim=0)


def _slice_history_batch(
        batch: GuiTextPairBatch,
        *,
        start_lengths: tuple[int, ...],
        slice_lengths: tuple[int, ...],
        first_row_only: bool,
) -> tuple[torch.Tensor | None, torch.LongTensor | None]:
    # ------------------------------- 处理无历史视觉张量路径 -------------------------------
    # 没有 history_clips 时，只允许请求 0 长度历史。
    if batch.history_clips is None:
        # 任意非 0 slice 都说明元数据和张量不一致。
        if any(int(length) > 0 for length in slice_lengths):
            # 缺少实际历史张量，不能切片。
            raise ValueError("history length metadata requires history_clips")
        # 返回空历史张量和空帧序号。
        return None, None

    # ------------------------------- 校验逐行历史坐标元数据 -------------------------------
    # batch_size 是输入行数 B。
    batch_size = int(batch.input_ids.shape[0])

    # start_lengths/slice_lengths 必须每行一个。
    if len(start_lengths) != batch_size or len(slice_lengths) != batch_size:
        # 长度不一致会导致历史 slot 坐标错位。
        raise ValueError("history length metadata must have one entry per sample")

    # ------------------------------- 解析已加载历史窗口起点 -------------------------------
    # loaded_starts 记录 history_clips 第 0 个 slot 对应的全局历史起点。
    loaded_starts = (
        tuple(int(value) for value in batch.loaded_history_start_lengths)
        if batch.loaded_history_start_lengths
        else tuple(0 for _index in range(batch_size))
    )

    # loaded_starts 必须每行一个。
    if len(loaded_starts) != batch_size:
        # 长度不一致无法把全局坐标映射到局部 slot。
        raise ValueError("loaded_history_start_lengths must have one entry per sample")

    # ------------------------------- 选择输出行并计算 Padding 宽度 -------------------------------
    # rows 是需要切出的源行；first_row_only 用于共享 prefix replay。
    rows = (0,) if first_row_only else tuple(range(batch_size))

    # selected_lengths 是每个输出行的历史 slice 长度。
    selected_lengths = tuple(int(slice_lengths[row]) for row in rows)

    # max_len 取所有输出行所需历史 slot 数的最大值；较短行尾部补 0 后统一为 M_out=max_len。
    max_len = max(selected_lengths, default=0)

    # 没有任何历史 slot 时返回空张量对。
    if max_len <= 0:
        # 调用方会跳过视觉 memory。
        return None, None

    # ------------------------------- 校验全局到局部 Slot 切片范围 -------------------------------
    # history_slots 是输入 history_clips 当前可用 slot 数 M_loaded。
    history_slots = int(batch.history_clips.shape[1])

    # 先逐行校验切片范围。
    for row in rows:
        # start 是全局历史 slot 起点。
        start = int(start_lengths[row])

        # length 是要切出的历史 slot 数。
        length = int(slice_lengths[row])

        # loaded_start 是该行已加载历史窗口的全局起点。
        loaded_start = int(loaded_starts[row])

        # start/length 不能为负。
        if start < 0 or length < 0:
            # 负数无法映射到有效历史 slot。
            raise ValueError("history start/length metadata cannot be negative")

        # 请求起点不能早于已加载窗口起点。
        if start < loaded_start:
            # 这说明当前 batch 没有加载足够早的历史视觉 memory。
            raise ValueError(
                "history slice starts before loaded memory slots: "
                f"start={start} loaded_start={loaded_start}"
            )

        # relative_start 是在 history_clips 里的局部起点。
        relative_start = start - loaded_start

        # 局部起点加长度不能超过已加载 slot 数。
        if relative_start + length > history_slots:
            # 这说明切片请求超过 history_clips 可用范围。
            raise ValueError(
                "history slice exceeds available memory slots: "
                f"start={start} loaded_start={loaded_start} length={length} slots={history_slots}"
            )

    # ------------------------------- 首行 Prefix Replay 零复制路径 -------------------------------
    # prefix replay 只使用首行；任意合法连续区间都可以直接返回 view，避免复制整段视觉 history。
    if first_row_only:
        # relative_start 把全局 history slot 转为当前已加载张量的局部下标。
        relative_start = int(start_lengths[0]) - int(loaded_starts[0])

        # length 是首行实际需要 replay 的 history slot 数。
        length = int(slice_lengths[0])

        # 0:1 保留 batch 维，[relative_start:relative_start+length] 只创建共享 storage 的 view。
        clips_view = batch.history_clips[0:1, relative_start: relative_start + length]

        # frame_indices_view 默认不存在；输入提供帧序号时再切出相同 Slot 区间。
        frame_indices_view: torch.LongTensor | None = None

        if batch.frame_indices is not None:
            # Tensor 切片与输入共享 Storage；cast 只收紧静态类型，不产生运行时复制。
            frame_indices_view = cast(
                torch.LongTensor,
                batch.frame_indices[0:1, relative_start: relative_start + length],
            )

        # 两个切片均与输入共享底层 Storage，不产生历史视觉张量复制。
        return clips_view, frame_indices_view

    # ------------------------------- 分配多行 Padding 输出张量 -------------------------------
    # clips 是输出历史视觉张量，形状 [B_out, M_out, *history_shape]。
    clips = torch.zeros(
        (
            len(rows),
            max_len,
            *tuple(batch.history_clips.shape[2:])
        ),
        dtype=batch.history_clips.dtype,
        device=batch.history_clips.device,
    )

    # frame_indices 输出默认为空，并显式保持返回契约要求的 LongTensor 类型。
    frame_indices: torch.LongTensor | None = None

    # 如果输入提供 frame_indices，则构造输出张量 [B_out, M_out]。
    if batch.frame_indices is not None:
        # padding slot 的 frame index 默认 0。
        frame_indices = cast(
            torch.LongTensor,
            torch.zeros(
                (len(rows), max_len),
                dtype=batch.frame_indices.dtype,
                device=batch.frame_indices.device,
            ),
        )

    # ------------------------------- 逐行复制有效历史 Slot -------------------------------
    # 逐行把请求的历史 slice 拷贝到输出张量。
    for output_row, source_row in enumerate(rows):
        # start 是全局历史起点。
        start = int(start_lengths[source_row])

        # length 是本行切片长度。
        length = int(slice_lengths[source_row])

        # 空切片保持 padding。
        if length <= 0:
            # 继续处理下一行。
            continue

        # loaded_start 是该行已加载历史窗口的全局起点。
        loaded_start = int(loaded_starts[source_row])

        # relative_start 是输入 history_clips 的局部起点。
        relative_start = start - loaded_start

        # 从 [source_row, relative_start:relative_start+length] 拷贝到 [output_row, :length]。
        clips[output_row, :length].copy_(batch.history_clips[source_row, relative_start: relative_start + length])

        # 同步拷贝 frame_indices。
        if frame_indices is not None and batch.frame_indices is not None:
            # frame_indices 切片形状 [length]。
            frame_indices[output_row, :length].copy_(
                batch.frame_indices[source_row, relative_start: relative_start + length])

    # ------------------------------- 返回连续多行历史张量 -------------------------------
    # 返回连续内存布局的 history clips 和对应帧序号。
    return clips.contiguous(), frame_indices


def _validate_token_ids(token_ids: Sequence[int], *, field_name: str) -> tuple[int, ...]:
    # token 序列不能为空。
    if not token_ids:
        # 空 context/target 都不能构造样本。
        raise ValueError(f"{field_name} cannot be empty")
    # output 收集 int 化后的 token。
    output: list[int] = []
    # 逐个校验 token id。
    for index, token_id in enumerate(token_ids):
        # bool 是 int 子类，但不应作为 token id。
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            # 非整数 token 会破坏 torch.long 输入。
            raise ValueError(f"{field_name}[{index}] must be an integer token id")
        # token id 必须非负。
        if token_id < 0:
            # 负 token id 不是合法词表索引。
            raise ValueError(f"{field_name}[{index}] cannot be negative")
        # 保存标准 int token。
        output.append(int(token_id))
    # 返回不可变 token 序列。
    return tuple(output)


def _validate_chunk_start(value: int) -> int:
    # bool 是 int 子类，但不应作为偏移。
    if isinstance(value, bool) or not isinstance(value, int):
        # chunk 起点必须是整数。
        raise ValueError("target_chunk_starts must contain integer offsets")
    # chunk 起点不能为负。
    if value < 0:
        # 负偏移不符合 target chunk 语义。
        raise ValueError("target_chunk_starts cannot contain negative offsets")
    # 返回标准 int 偏移。
    return int(value)
