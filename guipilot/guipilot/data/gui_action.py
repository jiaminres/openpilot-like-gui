from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

# GUI action token 解析用于校验监督 target 是否是完整、合法的动作序列。
from guipilot.actions.parser import parse_gui_action_tokens

# text_pair 提供训练器实际消费的 context/target batch 结构。
from guipilot.data.text_pair import (
    GuiTextPairBatch,
    GuiTextPairSample,
    SequencePackingConfig,
    TextPairBatchPlanItem,
    build_text_pair_batch,
)

# prompt 构造负责把任务、历史视觉 memory、历史 action 和当前图像占位组织成上下文 token。
from guipilot.inference.prompt import GuiPrompt, build_gui_prompt

# GUI token 范围用于拒绝非 GUI action token 混入 target。
from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID, GUI_TOKEN_COUNT


@dataclass(frozen=True, slots=True)
class GuiActionSupervisedSample:
    # prompt 是模型输入上下文，包含任务、历史视觉、历史 action 和可选当前图像占位。
    prompt: GuiPrompt

    # target_action_ids 是监督输出的 GUI action token 序列。
    target_action_ids: tuple[int, ...]

    # visual_memory_paths 与 prompt.visual_memory_slots 一一对应，指向已保存的 openpilot_like clip npy。
    visual_memory_paths: tuple[str, ...] = ()

    # native_current_image_path 指向 Qwen 原生视觉当前帧输入，可以是图片或预处理 npz。
    native_current_image_path: str = ""

    # native_image_token_id 是 prompt 中当前图像占位 token id，必须与当前图像特征匹配。
    native_image_token_id: int | None = None

    @classmethod
    def from_sequences(
            cls,
            *,
            task_token_ids: Sequence[int],
            target_action_ids: Sequence[int],
            visual_memory_frame_indices: Sequence[int | None] = (),
            visual_memory_paths: Sequence[str] = (),
            action_history_token_ids: Sequence[int] = (),
            current_image_token_ids: Sequence[int] = (),
            include_current_image_block: bool = False,
            native_current_image_path: str = "",
            native_image_token_id: int | None = None,
    ) -> "GuiActionSupervisedSample":
        # target 必须全部是 GUI token，并且可以被严格解析。
        target = _validate_gui_action_token_ids(target_action_ids, field_name="target_action_ids")

        # strict=True 让错误标注在构造样本时立即失败；step_end 是唯一动作停止边界。
        parse_gui_action_tokens(target, strict=True)

        # visual_memory_paths 为空表示没有历史视觉文件；非空时必须和 prompt slot 数一致。
        if len(visual_memory_paths) not in (0, len(visual_memory_frame_indices)):
            raise ValueError(
                "visual_memory_paths length must match "
                "visual_memory_frame_indices when provided"
            )

        # native_path 规范化为空字符串或路径字符串。
        native_path = str(native_current_image_path or "")

        # 有当前图像文件时必须知道 prompt 中使用哪个 image token。
        if native_path and native_image_token_id is None:
            raise ValueError("native_image_token_id is required when native_current_image_path is provided")

        # 有 image token 但没有图像路径会导致 batch 构造时无法生成 pixel_values。
        if not native_path and native_image_token_id is not None:
            raise ValueError("native_current_image_path is required when native_image_token_id is provided")

        # image token id 必须是非负整数，bool 虽是 int 子类但不允许作为 token id。
        if native_image_token_id is not None:
            if isinstance(native_image_token_id, bool) or not isinstance(native_image_token_id,
                                                                         int) or native_image_token_id < 0:
                raise ValueError("native_image_token_id must be a non-negative integer")

        # 构造完整 GUI prompt token 序列。
        prompt = build_gui_prompt(
            task_token_ids=task_token_ids,
            visual_memory_frame_indices=visual_memory_frame_indices,
            action_history_token_ids=action_history_token_ids,
            current_image_token_ids=current_image_token_ids,
            include_current_image_block=include_current_image_block,
        )

        # 返回不可变训练样本；路径保持相对 root 的字符串形式。
        return cls(
            prompt=prompt,
            target_action_ids=target,
            visual_memory_paths=tuple(str(path) for path in visual_memory_paths),
            native_current_image_path=native_path,
            native_image_token_id=None if native_image_token_id is None else int(native_image_token_id),
        )

    def to_text_pair_sample(self) -> GuiTextPairSample:
        # text_pair 训练路径只需要 context_ids 和 target_ids。
        return GuiTextPairSample.from_sequences(
            context_ids=self.prompt.token_ids,
            target_ids=self.target_action_ids,
        )


@dataclass(frozen=True, slots=True)
class GuiActionBatchCycler:
    # samples 是全部监督样本，训练 step 会按 plan 循环取样。
    samples: tuple[GuiActionSupervisedSample, ...]

    # root 是样本中相对路径的根目录，通常是 jsonl 所在目录或 session 目录。
    root: Path

    # config 控制 micro batch、最大上下文、target chunk 等打包参数。
    config: SequencePackingConfig

    # plan 把 sample index 和 target chunk 起点展开成可循环训练计划。
    plan: tuple[TextPairBatchPlanItem, ...]

    @classmethod
    def from_samples(
            cls,
            samples: Sequence[GuiActionSupervisedSample],
            *,
            root: str | Path,
            config: SequencePackingConfig = SequencePackingConfig(),
    ) -> "GuiActionBatchCycler":
        # 先校验 packing 配置，避免后续按非法 chunk 大小切分。
        config.validate()

        # 至少需要一个样本才能构造训练循环。
        if not samples:
            raise ValueError("samples cannot be empty")

        # 固化样本序列，避免外部 list 在训练中被修改。
        immutable_samples = tuple(samples)

        # plan 会把每个样本按 target chunk 展开，便于长 target 分段监督。
        plan: list[TextPairBatchPlanItem] = []
        for sample_index, sample in enumerate(immutable_samples):
            for chunk_start in range(0, len(sample.target_action_ids), config.max_target_loss_tokens):
                plan.append(TextPairBatchPlanItem(sample_index=sample_index, target_chunk_start=chunk_start))

        # 理论上非空样本会生成 plan；这里保护异常配置或空 target。
        if not plan:
            raise ValueError("samples produce no target chunks")

        # root 转为 Path，batch_for_step 中用它解析视觉文件。
        return cls(samples=immutable_samples, root=Path(root), config=config, plan=tuple(plan))

    def batch_for_step(self, step: int) -> GuiTextPairBatch:
        # step 是训练循环传入的非负整数。
        if step < 0:
            raise ValueError("step cannot be negative")

        # micro batch 内每个样本按 plan 循环选择。
        selected = [
            self.plan[(step * self.config.micro_batch_size + offset) % len(self.plan)]
            for offset in range(self.config.micro_batch_size)
        ]

        # 取出本 step 实际使用的监督样本。
        selected_samples = [self.samples[item.sample_index] for item in selected]

        # 先构造纯 token 的 text_pair batch。
        batch = build_text_pair_batch(
            [sample.to_text_pair_sample() for sample in selected_samples],
            self.config,
            target_chunk_starts=[item.target_chunk_start for item in selected],
        )

        # 根据样本路径加载 openpilot_like 历史视觉 memory。
        history_clips, frame_indices = self._build_visual_memory_tensors(selected_samples)

        # 根据样本路径加载 Qwen native 当前图像输入。
        pixel_values, image_grid_thw, mm_token_type_ids = self._build_native_current_image_tensors(selected_samples,
                                                                                                   batch.input_ids)

        # 返回训练器统一消费的 batch。
        return GuiTextPairBatch(
            input_ids=batch.input_ids,
            labels=batch.labels,
            attention_mask=batch.attention_mask,
            context_lengths=batch.context_lengths,
            target_lengths=batch.target_lengths,
            target_chunk_starts=batch.target_chunk_starts,
            history_clips=history_clips,
            frame_indices=frame_indices,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )

    def _build_visual_memory_tensors(
            self,
            selected_samples: Sequence[GuiActionSupervisedSample],
    ) -> tuple[torch.Tensor | None, torch.LongTensor | None]:
        # memory_counts 是每个样本 prompt 中声明的历史视觉 slot 数。
        memory_counts = tuple(sample.prompt.visual_memory_count for sample in selected_samples)

        # 当前 batch 没有历史视觉 memory 时，clips 和 frame_indices 都返回 None。
        if not memory_counts or max(memory_counts) == 0:
            return None, None

        # 同一个 micro batch 内 memory slot 数必须一致，才能堆叠成 [B, M, C, H, W]。
        if len(set(memory_counts)) != 1:
            raise ValueError("selected GUI action samples must have the same visual memory slot count")

        # clips_by_sample 保存每个样本的 M 个历史 clip。
        clips_by_sample: list[np.ndarray] = []

        # frame_indices 来自 prompt slot metadata，供 bridge 加帧序号 embedding。
        frame_indices: list[tuple[int, ...]] = []
        for sample in selected_samples:
            # 路径数量必须与 prompt 中的 visual memory pad 数一致。
            if len(sample.visual_memory_paths) != sample.prompt.visual_memory_count:
                raise ValueError("sample visual_memory_paths length must match prompt visual memory count")

            # 单个 clip 形状是 [12, H, W]，M 个 clip 堆成 [M, 12, H, W]。
            clips = [_load_recorded_clip(self.root / path) for path in sample.visual_memory_paths]
            clips_by_sample.append(np.stack(clips, axis=0))
            frame_indices.append(sample.prompt.frame_indices)

        # micro batch 内所有历史 clip 形状必须一致。
        shapes = {tuple(clips.shape) for clips in clips_by_sample}
        if len(shapes) != 1:
            raise ValueError(f"selected GUI action samples must have matching visual clip shapes, got {sorted(shapes)}")

        # 输出 history_clips=[B, M, 12, H, W] 和 frame_indices=[B, M]。
        return (
            torch.from_numpy(np.stack(clips_by_sample, axis=0)),
            torch.tensor(frame_indices, dtype=torch.long),
        )

    def _build_native_current_image_tensors(
            self,
            selected_samples: Sequence[GuiActionSupervisedSample],
            input_ids: torch.LongTensor,
    ) -> tuple[torch.Tensor | None, torch.LongTensor | None, torch.IntTensor | None]:
        # 只筛选包含 Qwen native 当前图像的样本。
        samples_with_native = [sample for sample in selected_samples if sample.native_current_image_path]

        # 没有当前图像时，Qwen native visual 输入三件套都返回 None。
        if not samples_with_native:
            return None, None, None

        # 同一个 batch 内必须使用同一个 image token id，便于构造 mm_token_type_ids。
        token_ids = {sample.native_image_token_id for sample in samples_with_native}
        if len(token_ids) != 1:
            raise ValueError("selected GUI action samples must use the same native image token id")
        image_token_id = next(iter(token_ids))

        # 理论上 from_sequences 已保证不为 None，这里防御外部手工构造样本。
        if image_token_id is None:
            raise ValueError("native current image samples must define native_image_token_id")

        # pixel_values_by_image 保存每张图的 Qwen 视觉 patch 输入；image_grid_rows 保存对应 THW。
        pixel_values_by_image: list[np.ndarray] = []
        image_grid_rows: list[np.ndarray] = []
        for sample in samples_with_native:
            # 支持直接图片文件或预处理后的 npz。
            payload = _load_native_current_image(
                self.root / sample.native_current_image_path,
                image_token_id=int(image_token_id),
            )

            # 文件内部记录的 image token 必须与样本 metadata 一致。
            if int(payload["image_token_id"]) != image_token_id:
                raise ValueError("native current image token id does not match sample metadata")
            pixel_values_by_image.append(payload["pixel_values"])
            image_grid_rows.append(payload["image_grid_thw"])

        # mm_token_type_ids 标记 input_ids 中哪些位置是 Qwen native image token。
        mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
        mm_token_type_ids[input_ids == int(image_token_id)] = 1

        # Qwen 视觉 merger 每 2x2 patch 合并成一个语言 token，因此除以 4。
        expected_image_tokens = sum(int(np.prod(row) // 4) for row in image_grid_rows)

        # prompt 中实际 image token 数必须与视觉特征 token 数一致。
        actual_image_tokens = int((mm_token_type_ids == 1).sum().item())
        if expected_image_tokens != actual_image_tokens:
            raise ValueError(
                "native current image token count does not match prompt image tokens: "
                f"expected {expected_image_tokens}, got {actual_image_tokens}"
            )

        # pixel_values 拼成 [N_total_patch, D_patch]，image_grid_thw=[num_images, 3]。
        return (
            torch.from_numpy(np.concatenate(pixel_values_by_image, axis=0)),
            torch.from_numpy(np.stack(image_grid_rows, axis=0)).to(dtype=torch.long),
            mm_token_type_ids,
        )


def _validate_gui_action_token_ids(token_ids: Sequence[int], *, field_name: str) -> tuple[int, ...]:
    # target action 不能为空，否则没有监督信号。
    if not token_ids:
        raise ValueError(f"{field_name} cannot be empty")

    # output 保存规范化后的 int token id。
    output: list[int] = []
    for index, token_id in enumerate(token_ids):
        # bool 是 int 子类，但不能作为 token id。
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError(f"{field_name}[{index}] must be an integer GUI token id")

        # target action 必须全部落在 GUI 扩展词表区间内。
        if not (GUI_BASE_TOKEN_ID <= token_id < GUI_BASE_TOKEN_ID + GUI_TOKEN_COUNT):
            raise ValueError(f"{field_name}[{index}] must be a GUI token id")
        output.append(int(token_id))

    # 返回不可变 tuple，防止样本构造后被修改。
    return tuple(output)


def _load_recorded_clip(path: Path) -> np.ndarray:
    # 历史视觉压缩输入保存为 npy，形状固定为 [12, H, W]。
    clip = np.load(path)

    # clip 必须是 C x H x W。
    if clip.ndim != 3:
        raise ValueError(f"{path}: expected clip shape C x H x W, got {clip.shape}")

    # 12 通道通常表示多个历史帧/差分通道拼接后的 openpilot_like 输入。
    if clip.shape[0] != 12:
        raise ValueError(f"{path}: expected 12 channels, got {clip.shape[0]}")

    # uint8 保持磁盘体积小，模型 forward 中再转换 dtype/归一化。
    if clip.dtype != np.uint8:
        raise ValueError(f"{path}: expected uint8 clip, got {clip.dtype}")
    return clip


@lru_cache(maxsize=8)
def _load_native_current_image(path: Path, *, image_token_id: int) -> dict[str, np.ndarray | int]:
    # 图片文件现场走 Qwen native image 预处理。
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        from PIL import Image
        from guipilot.capture.preprocess import rgb_frame_to_qwen_native_image_features

        # PIL 统一转 RGB，再转 uint8 ndarray。
        with Image.open(path) as image:
            frame = np.asarray(image.convert("RGB"), dtype=np.uint8)

        # 预处理输出 pixel_values、image_grid_thw 和 image_token_id。
        features = rgb_frame_to_qwen_native_image_features(frame, image_token_id=image_token_id)
        return {
            "pixel_values": features.pixel_values,
            "image_grid_thw": features.image_grid_thw,
            "image_token_id": features.image_token_id,
        }

    # 非图片路径按 npz 预处理缓存读取。
    with np.load(path) as payload:
        pixel_values = payload["pixel_values"]
        image_grid_thw = payload["image_grid_thw"]
        image_token_id = int(payload["image_token_id"])

    # pixel_values 是 Qwen 视觉 patch 输入矩阵 [N_patch, D_patch]。
    if pixel_values.ndim != 2:
        raise ValueError(f"{path}: expected native pixel_values shape N x D, got {pixel_values.shape}")

    # 预处理缓存使用 float32，进入模型时再按视觉塔 dtype 转换。
    if pixel_values.dtype != np.float32:
        raise ValueError(f"{path}: expected native pixel_values dtype float32, got {pixel_values.dtype}")

    # image_grid_thw 必须是单张图的 [T, H, W]。
    if image_grid_thw.shape != (3,):
        raise ValueError(f"{path}: expected image_grid_thw shape (3,), got {image_grid_thw.shape}")

    # grid 必须是整数类型。
    if image_grid_thw.dtype.kind not in {"i", "u"}:
        raise ValueError(f"{path}: expected integer image_grid_thw, got {image_grid_thw.dtype}")

    # grid 输出统一为 int64，方便后续转 torch.long。
    return {
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw.astype(np.int64, copy=False),
        "image_token_id": image_token_id,
    }
