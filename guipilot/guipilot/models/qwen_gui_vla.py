from __future__ import annotations

# importlib.util 用于在不真正导入模块的情况下检查 CUDA 扩展是否存在。
import importlib.util
# json 用于读取本地 safetensors index。
import json
# contextmanager 用于临时切换 PyTorch 默认 dtype。
from contextlib import contextmanager
# dataclass 用于定义不可变的模型包装配置。
from dataclasses import dataclass
# Path 用于统一处理本地 Qwen 权重目录。
from pathlib import Path
# SimpleNamespace 用于构造测试模型兼容 HuggingFace 输出的轻量对象。
from types import SimpleNamespace
# Any 用于兼容 HuggingFace 模型透传参数和返回值。
from typing import Any

# torch 提供张量、损失函数和 dtype/device 能力。
import torch
# nn 是 PyTorch 模块基类，GuiVLAModel 需要以 nn.Module 形式接入训练流程。
from torch import nn

# FINAL_VOCAB_SIZE 是加入 GUI 特殊 token 后的最终词表大小。
# GUI_FRAME_MEMORY_PAD_ID 是文本序列中等待替换为历史视觉 memory embedding 的占位 token。
from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE, GUI_FRAME_MEMORY_PAD_ID
# openpilot_like_vision 提供第二视觉编码器和把历史视觉特征映射到 Qwen hidden 维度的 bridge。
from guipilot.models.openpilot_like_vision import (
    OpenpilotLikeVisionConfig,
    OpenpilotLikeVisionEncoder,
    VisualMemoryBridge,
    VisualMemoryBridgeConfig,
)
# 本地 Qwen 构造入口直接读取 config.json 并实例化具体 Qwen3.5/3.6 MoE 模块图。
from guipilot.models.qwen3_5_moe_local import (
    build_local_qwen3_5_moe_from_model_path,
    load_local_qwen3_5_moe_config,
)

# 默认路径指向人工下载的 Qwen3.6-35B-A3B 本地模型目录，避免训练时依赖网络。
DEFAULT_QWEN36_LOCAL_PATH = Path.home() / ".cache" / "huggingface" / "manual_models" / "Qwen3.6-35B-A3B"


@dataclass(frozen=True, slots=True)
class GuiVLAModelConfig:
    # qwen_model_path 记录 Qwen 原生模型目录，供加载权重和恢复配置使用。
    qwen_model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH

    # final_vocab_size 是 Qwen embedding/lm_head 需要扩展到的最终词表行数。
    final_vocab_size: int = FINAL_VOCAB_SIZE

    # gui_frame_memory_pad_id 标识哪些 token embedding 需要被历史视觉 memory 替换。
    gui_frame_memory_pad_id: int = GUI_FRAME_MEMORY_PAD_ID

    # initializer_range 保留 Qwen/HF 初始化约定，供外部初始化新增参数时读取。
    initializer_range: float = 0.02

    # vision 是 openpilot_like 历史视觉编码器配置。
    vision: OpenpilotLikeVisionConfig = OpenpilotLikeVisionConfig()

    # bridge 是历史视觉特征到 Qwen hidden 维度的映射配置。
    bridge: VisualMemoryBridgeConfig = VisualMemoryBridgeConfig()


class GuiVLAModel(nn.Module):
    def __init__(
            self,
            qwen: nn.Module,
            config: GuiVLAModelConfig = GuiVLAModelConfig(),
            memory_encoder: OpenpilotLikeVisionEncoder | None = None,
            memory_bridge: VisualMemoryBridge | None = None,
            resize_qwen_vocab: bool = True,
    ):
        # 初始化 nn.Module 内部状态，使子模块注册和参数遍历可用。
        super().__init__()

        # 保存 GUI VLA 配置，后续注入 memory token 和扩展词表都依赖这里的 token id。
        self.config = config

        # qwen 是 Qwen3.5/3.6 MoE 主模型，负责文本、当前高保真视觉和最终 logits。
        self.qwen = qwen

        # memory_encoder 编码历史帧压缩片段，输入通常是 [B, M, C, H, W]。
        self.memory_encoder = memory_encoder or OpenpilotLikeVisionEncoder(config.vision)

        # memory_bridge 把 openpilot_like 历史视觉特征从自身维度投影到 Qwen hidden 维度。
        self.memory_bridge = memory_bridge or VisualMemoryBridge(config.bridge)

        # 生产路径需要 Qwen 词表包含 GUI action/intention/memory 等额外特殊 token。
        if resize_qwen_vocab:
            self.resize_qwen_token_embeddings(config.final_vocab_size)

    @classmethod
    def from_pretrained(
            cls,
            model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
            *,
            torch_dtype: str | torch.dtype = "auto",
            device_map: str | dict[str, Any] | None = None,
            local_files_only: bool = True,
            attn_implementation: str | None = "flash_attention_2",
            **kwargs: Any,
    ) -> "GuiVLAModel":
        # ------------------------------- 校验本地加载入口参数 -------------------------------
        # from_pretrained 现在是项目本地加载入口，不再透传 HuggingFace AutoModel 的扩展参数。
        if kwargs:
            raise TypeError(f"Unsupported local Qwen from_pretrained kwargs: {sorted(kwargs)}")
        # 该入口只读本地目录；不允许重新打开网络/远程缓存语义。
        if not local_files_only:
            raise ValueError("GuiVLAModel.from_pretrained only supports local_files_only=True")

        # 本地加载不实现 HuggingFace device_map 自动切分；resident 训练由专门 manager 负责显存驻留。
        target_device = _resolve_local_pretrained_device(device_map)
        # flash_attention_2 仍是生产默认要求，避免本地构图后落到慢速注意力。
        _configure_required_attention_impl({}, attn_implementation)
        # dtype 从显式参数或 config.json 推断，尽量在构图时直接分配目标 dtype 参数。
        resolved_dtype = _resolve_local_pretrained_dtype(
            model_path,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
        )

        # ------------------------------- 本地构图并加载 safetensors -------------------------------
        with _default_dtype(resolved_dtype):
            # qwen 使用项目本地 builder 构造，不再通过 AutoModelForImageTextToText 分发表。
            qwen = build_local_qwen3_5_moe_from_model_path(
                model_path,
                local_files_only=local_files_only,
                attn_implementation=attn_implementation,
                experts_implementation="grouped_mm",
            )

        # 逐 shard 读取本地 safetensors，并把 base Qwen 参数拷贝到刚构造出的模块图。
        _load_local_qwen_safetensors_into_module(qwen, model_path)
        # 便利入口允许整体移动到一个明确设备；复杂分片仍交给训练 resident manager。
        if target_device is not None:
            qwen.to(device=target_device)

        # 将 Qwen 主干和 GUI 历史视觉模块组合成统一的 VLA 模型，并在加载 base 权重后扩展 GUI 词表。
        return cls(qwen=qwen, config=GuiVLAModelConfig(qwen_model_path=model_path), resize_qwen_vocab=True)

    @classmethod
    def from_config_on_meta(
            cls,
            model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
            *,
            local_files_only: bool = True,
            materialize_gui_modules: bool = False,
            gui_modules_dtype: torch.dtype = torch.float32,
            attn_implementation: str | None = "flash_attention_2",
    ) -> "GuiVLAModel":
        """在 meta 设备上构造完整模块图，避免初始化阶段直接占满内存。"""

        # ------------------------------- 导入 meta 初始化依赖 -------------------------------
        try:
            # init_empty_weights 让 Qwen 大模型先以 meta 参数形式建立模块结构。
            from accelerate import init_empty_weights
        except ImportError as exc:
            # meta 初始化依赖 accelerate，缺失时不能继续创建生产模型。
            raise RuntimeError("accelerate is required for meta initialization") from exc

        # gui_config 记录 GUI VLA 扩展配置，并保持 qwen_model_path 与本次加载路径一致。
        gui_config = GuiVLAModelConfig(qwen_model_path=model_path)

        # ------------------------------- 构造 Qwen 与 GUI 模块骨架 -------------------------------
        with init_empty_weights():
            # qwen 在 meta device 上创建，得到完整层级但不分配真实参数存储。
            qwen = build_local_qwen3_5_moe_from_model_path(
                model_path,
                local_files_only=local_files_only,
                attn_implementation=attn_implementation,
                experts_implementation="grouped_mm",
            )

            # 未要求立即 materialize 时，GUI 模块也跟随 init_empty_weights 放到 meta 上。
            if not materialize_gui_modules:
                # memory_encoder 在 meta 上注册结构，稍后由权重加载或 resident 初始化填充。
                memory_encoder = OpenpilotLikeVisionEncoder(gui_config.vision)

                # memory_bridge 在 meta 上注册结构，保持与主模型统一的延迟 materialize 策略。
                memory_bridge = VisualMemoryBridge(gui_config.bridge)

        # 需要立即训练或测试 GUI 视觉模块时，在真实设备/默认设备上创建可用参数。
        if materialize_gui_modules:
            # memory_encoder 使用指定 dtype materialize，避免后续首次 forward 才隐式转换。
            memory_encoder = OpenpilotLikeVisionEncoder(gui_config.vision).to(dtype=gui_modules_dtype)

            # memory_bridge 使用指定 dtype materialize，使历史视觉 token 可直接参与训练。
            memory_bridge = VisualMemoryBridge(gui_config.bridge).to(dtype=gui_modules_dtype)

        # 返回统一包装模型，并在构造阶段完成 GUI 词表扩展。
        return cls(
            qwen=qwen,
            config=gui_config,
            memory_encoder=memory_encoder,
            memory_bridge=memory_bridge,
            resize_qwen_vocab=True,
        )

    def resize_qwen_token_embeddings(self, final_vocab_size: int) -> None:
        # current 是当前 Qwen 输入 embedding 的词表行数。
        current = self.qwen.get_input_embeddings().num_embeddings

        # 词表已经满足 GUI token 需求时不做任何重建，避免破坏已加载权重。
        if current == final_vocab_size:
            return

        # 当前词表大于目标词表意味着配置不一致，不能截断已有 Qwen/tokenizer 行。
        if current > final_vocab_size:
            raise ValueError(f"Qwen embedding rows {current} exceed final vocab size {final_vocab_size}")

        # 优先关闭 mean_resizing，避免 HuggingFace 对新增 GUI token 做语义均值初始化。
        try:
            self.qwen.resize_token_embeddings(final_vocab_size, mean_resizing=False)
        except TypeError:
            # 兼容旧版 transformers：旧 API 不接受 mean_resizing 参数。
            self.qwen.resize_token_embeddings(final_vocab_size)

        # qwen_config 是 HuggingFace 模型配置对象，扩展词表后需要同步 vocab_size 元数据。
        qwen_config = getattr(self.qwen, "config", None)

        # 没有 config 的测试模型可以跳过元数据同步，真实 Qwen 通常会进入该分支。
        if qwen_config is not None:
            # text_config.vocab_size 是部分 Qwen 配置读取词表大小的位置。
            if hasattr(qwen_config, "text_config"):
                qwen_config.text_config.vocab_size = final_vocab_size

            # vocab_size 是顶层配置读取词表大小的位置，需要与 text_config 保持一致。
            if hasattr(qwen_config, "vocab_size"):
                qwen_config.vocab_size = final_vocab_size

    def prepare_inputs_embeds(
            self,
            input_ids: torch.LongTensor,
            history_clips: torch.Tensor | None = None,
            frame_indices: torch.LongTensor | None = None,
            dt_buckets: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        # input_ids: [B, T]，先走 Qwen 原生 token embedding 得到 [B, T, D_qwen]。
        inputs_embeds = self.qwen.get_input_embeddings()(input_ids)

        # 没有历史视觉压缩时，直接返回纯文本/特殊 token embedding。
        if history_clips is None:
            return inputs_embeds

        # history_clips 通常为 [B, M, C, H, W]；memory_encoder 输出 [B, M, D_mem] 或 [B, D_mem]。
        visual_memory_raw = self.memory_encoder(history_clips)

        # 单 memory 输出 [B, D_mem] 时补出 M=1 维度，统一后续 bridge 输入形状。
        if visual_memory_raw.ndim == 2:
            visual_memory_raw = visual_memory_raw.unsqueeze(1)

        # bridge 只接受 [B, M, D_mem]，其它形状说明历史视觉编码器输出协议损坏。
        if visual_memory_raw.ndim != 3:
            raise ValueError("memory_encoder must return B x M x D for history_clips")

        # visual_memory_tokens: [B, M, D_qwen]，frame_indices/dt_buckets 给 bridge 提供历史时序信息。
        visual_memory_tokens = self.memory_bridge(visual_memory_raw, frame_indices=frame_indices, dt_buckets=dt_buckets)

        # 把文本序列中的 GUI_FRAME_MEMORY_PAD_ID 位置替换成对应历史视觉 token。
        return self._inject_visual_memory_tokens(input_ids, inputs_embeds, visual_memory_tokens)

    def _inject_visual_memory_tokens(
            self,
            input_ids: torch.LongTensor,
            inputs_embeds: torch.Tensor,
            visual_memory_tokens: torch.Tensor,
    ) -> torch.Tensor:
        # visual_memory_tokens: [B, M, D_qwen]，B 是 batch，M 是历史 memory slot 数，D_qwen 是 hidden 维度。
        batch, memory, hidden = visual_memory_tokens.shape

        # input_ids batch 必须与视觉 memory batch 对齐，否则 token 行会注入到错误样本。
        if input_ids.shape[0] != batch:
            raise ValueError(f"input batch {input_ids.shape[0]} != memory batch {batch}")

        # inputs_embeds 最后一维必须等于 bridge 输出维度，才能原位替换 token embedding。
        if inputs_embeds.shape[-1] != hidden:
            raise ValueError(f"embedding dim {inputs_embeds.shape[-1]} != memory token dim {hidden}")

        # clone 保留原始 token embedding，同时允许只替换 memory pad 对应位置。
        output = inputs_embeds.clone()

        # pad_id 是文本序列中声明“这里放历史视觉 memory”的特殊 token id。
        pad_id = self.config.gui_frame_memory_pad_id

        # 按 batch 行逐一处理，避免不同样本的 memory slot 互相串位。
        for batch_index in range(batch):
            # positions: [K]，K 是当前样本中需要替换的 memory pad token 个数。
            positions = (input_ids[batch_index] == pad_id).nonzero(as_tuple=False).flatten()

            # token 序列请求的 memory slot 数不能超过 memory_encoder 实际提供的 M。
            if positions.numel() > memory:
                raise ValueError(
                    f"Batch {batch_index} has {positions.numel()} GUI memory pad tokens, but visual memory contains only {memory} slots"
                )

            # 当前样本没有 memory pad 时保持原 embedding 不变。
            if positions.numel() == 0:
                continue

            # 将前 K 个视觉 memory token 写入对应 token 位置，形状 [K, D_qwen] -> output[batch, positions, :]。
            output[batch_index, positions, :] = visual_memory_tokens[batch_index, : positions.numel()].to(
                device=output.device,
                dtype=output.dtype,
            )

        # output: [B, T, D_qwen]，其中 memory pad 位置已经变为历史视觉 embedding。
        return output

    def forward(
            self,
            input_ids: torch.LongTensor,
            attention_mask: torch.Tensor | None = None,
            labels: torch.LongTensor | None = None,
            history_clips: torch.Tensor | None = None,
            frame_indices: torch.LongTensor | None = None,
            dt_buckets: torch.LongTensor | None = None,
            pixel_values: torch.Tensor | None = None,
            pixel_values_videos: torch.Tensor | None = None,
            image_grid_thw: torch.LongTensor | None = None,
            video_grid_thw: torch.LongTensor | None = None,
            mm_token_type_ids: torch.IntTensor | None = None,
            logits_to_keep: int | torch.Tensor = 0,
            **kwargs: Any,
    ) -> Any:
        # ------------------------------- 调用项目内 layerwise forward -------------------------------
        # 函数内导入避免 qwen_gui_vla 模块加载时与 training.layerwise_forward 形成循环依赖。
        from guipilot.training.layerwise_forward import gui_vla_layerwise_forward

        # 默认 forward 不再调用 self.qwen(...)，避免绕回 HuggingFace Qwen 原生 forward。
        return gui_vla_layerwise_forward(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            history_clips=history_clips,
            frame_indices=frame_indices,
            dt_buckets=dt_buckets,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )


def _configure_required_attention_impl(kwargs: dict[str, Any], attn_implementation: str | None) -> None:
    # 外部已经显式指定 attn_implementation 时尊重调用方配置。
    if "attn_implementation" in kwargs or attn_implementation is None:
        return

    # flash_attention_2 依赖 flash_attn_2_cuda 扩展，缺失时生产训练不能静默降级。
    if attn_implementation == "flash_attention_2" and importlib.util.find_spec("flash_attn_2_cuda") is None:
        raise RuntimeError(
            "flash_attention_2 requires the flash_attn_2_cuda extension; install/build flash-attn before Qwen training")

    # 将确认可用的注意力实现写入 HuggingFace 加载或构图参数。
    kwargs["attn_implementation"] = attn_implementation


def _resolve_local_pretrained_dtype(
        model_path: str | Path,
        *,
        torch_dtype: str | torch.dtype | None,
        local_files_only: bool,
) -> torch.dtype:
    # 显式传入 torch.dtype 时直接使用。
    if isinstance(torch_dtype, torch.dtype):
        return torch_dtype
    # None 按 PyTorch 默认 fp32 处理。
    if torch_dtype is None:
        return torch.float32
    # "auto" 从本地 config.json 读取 dtype 字段。
    if torch_dtype == "auto":
        local_config = load_local_qwen3_5_moe_config(model_path, local_files_only=local_files_only)
        dtype_name = (
                local_config.payload.get("torch_dtype")
                or local_config.payload.get("dtype")
                or local_config.text_config.payload.get("torch_dtype")
                or local_config.text_config.payload.get("dtype")
        )
        return _torch_dtype_from_name(dtype_name, default=torch.float32)
    # 字符串 dtype 显式映射，避免 eval/getattr 接受任意名字。
    if isinstance(torch_dtype, str):
        return _torch_dtype_from_name(torch_dtype, default=None)
    # 其它类型说明调用方参数错误。
    raise TypeError(f"Unsupported torch_dtype value: {torch_dtype!r}")


def _torch_dtype_from_name(name: object, *, default: torch.dtype | None) -> torch.dtype:
    # 缺省值只有 auto 路径允许。
    if name is None:
        if default is None:
            raise ValueError("torch dtype name is required")
        return default
    # 兼容 config 中可能出现的 torch.bfloat16 / bfloat16 / bf16 等写法。
    normalized = str(name).removeprefix("torch.").lower()
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
    }
    # 未知 dtype 直接报错，避免把大模型意外建成 fp32。
    if normalized not in mapping:
        raise ValueError(f"Unsupported torch dtype name: {name!r}")
    return mapping[normalized]


def _resolve_local_pretrained_device(device_map: str | dict[str, Any] | None) -> torch.device | None:
    # None 表示保持在默认设备，通常是 CPU。
    if device_map is None:
        return None
    # 简单字符串只允许单设备移动，不支持 HF 自动分片。
    if isinstance(device_map, str):
        if device_map == "auto":
            raise NotImplementedError("device_map='auto' is not supported by local GuiVLAModel.from_pretrained")
        return torch.device(device_map)
    # {"": "cuda"} 这类单根映射可退化为整体移动。
    if isinstance(device_map, dict) and len(device_map) == 1:
        key, value = next(iter(device_map.items()))
        if key in ("", "model", "qwen") and isinstance(value, str):
            return torch.device(value)
    # 其它复杂 device_map 必须交给 resident manager 或显式模型并行实现。
    raise NotImplementedError(f"Unsupported local device_map: {device_map!r}")


@contextmanager
def _default_dtype(dtype: torch.dtype):
    # 临时切换默认 dtype，使本地构图阶段直接分配目标浮点 dtype 参数。
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)


def _load_local_qwen_safetensors_into_module(qwen: nn.Module, model_path: str | Path) -> None:
    # safe_open 流式读取 shard，避免一次性把所有权重读入一个大 dict。
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError("safetensors is required to load local Qwen weights") from exc

    # qwen_state 包含参数和持久 buffer；required_parameters 只要求真实参数必须加载。
    qwen_state = qwen.state_dict()
    required_parameters = set(dict(qwen.named_parameters()))
    loaded_names: set[str] = set()
    unexpected_names: list[str] = []
    mismatches: list[str] = []

    # 按 index 或文件名顺序遍历本地权重 shard。
    shard_paths = tuple(_iter_local_qwen_safetensor_paths(model_path))
    if not shard_paths:
        raise FileNotFoundError(f"No Qwen safetensors files found under {Path(model_path)}")

    with torch.no_grad():
        for shard_path in shard_paths:
            with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                for tensor_name in handle.keys():
                    # safetensors 名必须能在本地 Qwen 模块中找到。
                    if tensor_name not in qwen_state:
                        unexpected_names.append(tensor_name)
                        continue
                    target = qwen_state[tensor_name]
                    # meta 参数不能被直接 copy_，说明调用入口选错了。
                    if target.is_meta:
                        raise RuntimeError(f"Cannot load safetensors into meta parameter: {tensor_name}")
                    source = handle.get_tensor(tensor_name)
                    # 形状不一致通常意味着 config/权重版本不匹配。
                    if tuple(source.shape) != tuple(target.shape):
                        mismatches.append(f"{tensor_name}: file={tuple(source.shape)} model={tuple(target.shape)}")
                        continue
                    # 按目标参数 dtype/device 拷贝，保持构图 dtype 决策一致。
                    target.copy_(source.to(device=target.device, dtype=target.dtype))
                    loaded_names.add(tensor_name)

    # 权重文件中多出的名字不允许忽略，否则会掩盖本地结构和 base Qwen 结构不一致。
    if unexpected_names:
        raise RuntimeError(f"Unexpected Qwen safetensors tensors: {unexpected_names[:10]}")
    # 形状不一致必须完整失败。
    if mismatches:
        raise RuntimeError("Qwen safetensors shape mismatch: " + "; ".join(mismatches[:10]))
    # 所有参数都必须加载；buffer 可以由构图时生成。
    missing_parameters = sorted(required_parameters - loaded_names)
    if missing_parameters:
        raise RuntimeError(f"Qwen safetensors missing parameters: {missing_parameters[:10]}")


def _iter_local_qwen_safetensor_paths(model_path: str | Path) -> tuple[Path, ...]:
    # model_path 是本地 Qwen 权重目录。
    model_path = Path(model_path)
    # 优先读取 HF safetensors index，保证只加载 base model shard，不误读其它附属 safetensors。
    index_path = model_path / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as handle:
            index_payload = json.load(handle)
        weight_map = index_payload.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"Invalid safetensors index: {index_path}")
        return tuple(model_path / shard for shard in sorted(set(str(value) for value in weight_map.values())))
    # 单文件模型常见文件名是 model.safetensors；没有 index 时回退到目录内全部 safetensors。
    return tuple(sorted(model_path.glob("*.safetensors")))


class _TinyLanguageModel(nn.Module):
    # 该类只用于轻量测试替身，不代表生产 Qwen3.6 主干结构。
    def __init__(self, hidden_size: int, num_layers: int):
        # 初始化 nn.Module，使层列表和参数能被 PyTorch 正确注册。
        super().__init__()

        # layers 模拟 language_model.layers.N 结构，便于训练窗口测试按层定位。
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size),
            )
            for _ in range(num_layers)
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: [B, T, D]，逐层做残差更新以模拟 transformer block 的形状传播。
        for layer in self.layers:
            # layer(hidden): [B, T, D]，残差相加保持输出形状不变。
            hidden = hidden + layer(hidden)

        # 返回 [B, T, D]，供外层 lm_head 继续映射到 vocab。
        return hidden


class _TinyQwenModelRoot(nn.Module):
    # 该 root 只为测试模型提供 `.model.language_model` 这一类 Qwen 层级入口。
    def __init__(self, hidden_size: int, num_layers: int):
        # 初始化 nn.Module，保证 language_model 被注册为子模块。
        super().__init__()

        # language_model 暴露与 Qwen 主干相似的层列表路径。
        self.language_model = _TinyLanguageModel(hidden_size, num_layers)

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        # inputs_embeds: [B, T, D]，直接送入轻量 language_model。
        return self.language_model(inputs_embeds)


class TinyQwenForSmokeTest(nn.Module):
    # 该类是测试替身，用于在无 35B 权重时验证 GUI VLA 包装逻辑。
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int = 4):
        # 初始化 nn.Module，使 embedding、model、lm_head 参与参数遍历。
        super().__init__()

        # embed_tokens 模拟 Qwen 输入 embedding，形状 [V, D]。
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)

        # model 模拟 Qwen `.model.language_model.layers` 层级。
        self.model = _TinyQwenModelRoot(hidden_size, num_layers)

        # lm_head 模拟 Qwen 输出头，形状 [V, D]，用于计算 token logits。
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # config 提供训练代码读取的最小 HuggingFace 配置字段。
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            text_config=SimpleNamespace(vocab_size=vocab_size, initializer_range=0.02, num_hidden_layers=num_layers),
        )

    def get_input_embeddings(self) -> nn.Embedding:
        # 返回输入 embedding，兼容 HuggingFace 模型 API。
        return self.embed_tokens

    def resize_token_embeddings(self, new_num_tokens: int) -> nn.Embedding:
        # ------------------------------- 保存旧权重元数据 -------------------------------
        # old_embed 保留旧输入 embedding，用于把已有词表行复制到新 embedding。
        old_embed = self.embed_tokens

        # old_head 保留旧输出头，用于把已有词表行复制到新 lm_head。
        old_head = self.lm_head

        # hidden 是 embedding hidden 维度 D，新旧 embedding 必须保持一致。
        hidden = old_embed.embedding_dim

        # device 继承旧参数所在设备，避免 resize 后模型跨设备。
        device = old_embed.weight.device

        # dtype 继承旧参数 dtype，避免测试路径出现隐式类型转换。
        dtype = old_embed.weight.dtype

        # ------------------------------- 创建新词表权重 -------------------------------
        # 新 embedding 形状 [new_num_tokens, D]，用于容纳扩展后的 GUI 词表。
        self.embed_tokens = nn.Embedding(new_num_tokens, hidden, device=device, dtype=dtype)

        # 新 lm_head 形状 [new_num_tokens, D]，保持输出 vocab 与输入 embedding 同步。
        self.lm_head = nn.Linear(hidden, new_num_tokens, bias=False, device=device, dtype=dtype)

        # rows 是新旧词表共同部分的行数，只复制交集避免越界。
        rows = min(old_embed.num_embeddings, new_num_tokens)

        # 权重复制不应进入 autograd 图，resize 属于结构调整。
        with torch.no_grad():
            # 复制旧输入 embedding 的前 rows 行到新 embedding。
            self.embed_tokens.weight[:rows].copy_(old_embed.weight[:rows])

            # 复制旧 lm_head 的前 rows 行到新输出头。
            self.lm_head.weight[:rows].copy_(old_head.weight[:rows])

        # 同步顶层 vocab_size，保持测试模型配置与权重行数一致。
        self.config.vocab_size = new_num_tokens

        # 同步 text_config.vocab_size，兼容读取 Qwen text_config 的训练代码。
        self.config.text_config.vocab_size = new_num_tokens

        # 返回新 embedding，保持 HuggingFace resize_token_embeddings API 语义。
        return self.embed_tokens

    def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            labels: torch.LongTensor | None = None,
            logits_to_keep: int | torch.Tensor = 0,
            **_: Any,
    ) -> SimpleNamespace:
        # ------------------------------- 准备输入 embedding -------------------------------
        # 如果调用方没有传 inputs_embeds，则走 input_ids -> embedding 的普通语言模型路径。
        if inputs_embeds is None:
            # 测试替身至少需要 input_ids 或 inputs_embeds 之一。
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds is required")

            # input_ids: [B, T] -> inputs_embeds: [B, T, D]。
            inputs_embeds = self.embed_tokens(input_ids)

        # hidden: [B, T, D]，由轻量 language_model 模拟 Qwen 主干输出。
        hidden = self.model(inputs_embeds)

        # ------------------------------- 选择需要计算 logits 的尾部 token -------------------------------
        # logits_to_keep > 0 时只保留尾部 token，模拟生产训练减少 lm_head 工作量。
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            # hidden_for_logits: [B, logits_to_keep, D]。
            hidden_for_logits = hidden[:, -logits_to_keep:, :]

            # labels_for_loss 与尾部 logits 对齐，形状 [B, logits_to_keep]。
            labels_for_loss = labels[:, -logits_to_keep:] if labels is not None else None
        else:
            # 未裁剪时使用完整 hidden 序列计算 logits。
            hidden_for_logits = hidden

            # labels_for_loss 保持与完整序列对齐。
            labels_for_loss = labels

        # logits: [B, T_keep, V]，用于测试 loss 和 action token 预测链路。
        logits = self.lm_head(hidden_for_logits)

        # loss 初始为 None，只有提供 labels 时才计算交叉熵。
        loss = None

        # ------------------------------- 计算测试用语言模型 loss -------------------------------
        # labels_for_loss 存在时才计算 CE，ignore_index=-100 与生产训练标签 mask 保持一致。
        if labels_for_loss is not None:
            # 序列长度一致且大于 1 时执行自回归 shift：logits[t] 预测 label[t+1]。
            if logits.shape[1] == labels_for_loss.shape[1] and logits.shape[1] > 1:
                # logits_for_loss: [B, T_keep-1, V]，去掉最后一个没有下一个 token 标签的位置。
                logits_for_loss = logits[:, :-1, :]

                # labels_for_loss: [B, T_keep-1]，去掉第一个没有前序 logits 预测的位置。
                labels_for_loss = labels_for_loss[:, 1:]
            else:
                # 长度无法 shift 时直接使用当前位置 logits，保留测试路径的最小可用性。
                logits_for_loss = logits

            # 交叉熵在 [B*T, V] 与 [B*T] 上计算，并忽略 -100 屏蔽位置。
            loss = torch.nn.functional.cross_entropy(
                logits_for_loss.reshape(-1, logits.shape[-1]),
                labels_for_loss.reshape(-1),
                ignore_index=-100,
            )

        # 返回 HuggingFace 风格对象，供训练/推理测试代码读取 logits、loss 和 hidden_states。
        return SimpleNamespace(logits=logits, loss=loss, hidden_states=hidden, past_key_values=None)
