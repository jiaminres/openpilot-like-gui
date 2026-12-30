from __future__ import annotations

# json 用于读取本地 safetensors index。
import json
# contextmanager 用于临时切换 PyTorch 默认 dtype。
from contextlib import contextmanager
# dataclass 用于定义不可变的模型包装配置。
from dataclasses import dataclass, replace
# Path 用于统一处理本地 Qwen 权重目录。
from pathlib import Path
# SimpleNamespace 用于返回近似 HuggingFace output 的轻量对象。
from types import SimpleNamespace
# Any 用于兼容 HuggingFace 模型透传参数和返回值。
from typing import TYPE_CHECKING, Any, cast

# torch 提供张量、损失函数和 dtype/device 能力。
import torch
# nn 是 PyTorch 模块基类，GuiVLAModel 需要以 nn.Module 形式接入训练流程。
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from guipilot.config_defaults import default_model_path
from guipilot.model_training_mode import (
    ACTION_ONLY, JOINT, history_images_enabled, normalize_training_mode, resolve_saved_training_mode,
)
from guipilot.action_representation import (GUI_TOKENS_V1,NATIVE_TEXT_V1,NATIVE_HISTORY_PAD_ID,
    normalize_action_representation,saved_action_representation)

# FINAL_VOCAB_SIZE 是加入 GUI 特殊 token 后的最终词表大小。
# GUI_FRAME_MEMORY_PAD_ID 是文本序列中等待替换为历史视觉 memory embedding 的占位 token。
from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE, GUI_BASE_TOKEN_ID, GUI_FRAME_MEMORY_PAD_ID
# openpilot_like_vision 提供第二视觉编码器和把历史视觉特征映射到 Qwen hidden 维度的 bridge。
from guipilot.models.openpilot_like_vision import (
    OpenpilotLikeVisionConfig,
    OpenpilotLikeVisionEncoder,
    VisualMemoryBridge,
    VisualMemoryBridgeConfig,
)
# 本地 Qwen 构造入口直接读取 config.json 并实例化具体 Qwen3.5/3.6 MoE 模块图。
from guipilot.models.qwen3_5_moe_local import (
    GuiPilotQwen3_5MoeForConditionalGeneration,
    GuiPilotQwen3_5MoeModel,
    build_local_qwen3_5_moe_from_model_path,
    load_local_qwen3_5_moe_config,
)
from guipilot.models.qwen3_5_moe_runtime import (
    qwen_compute_3d_position_ids,
    qwen_create_causal_mask,
    qwen_final_norm,
    qwen_native_image_embeds,
    qwen_native_video_embeds,
    qwen_placeholder_mask,
    qwen_rotary_position_embeddings,
    qwen_update_linear_attention_mask,
)

if TYPE_CHECKING:
    from guipilot.training.continuous_batch import QwenContinuousCache
    from guipilot.training.qwen_lora_resident_training import (
        QwenReadOnlyTrainingCache,
    )
    from guipilot.training.resident_window import LayerWindowResidentManager

# 默认路径指向人工下载的 Qwen3.6-35B-A3B 本地模型目录，避免训练时依赖网络。
DEFAULT_QWEN36_LOCAL_PATH = default_model_path()


@dataclass(frozen=True, slots=True)
class GuiVLAModelConfig:
    # qwen_model_path 记录 Qwen 原生模型目录，供加载权重和恢复配置使用。
    qwen_model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH
    training_mode: str = ACTION_ONLY
    # Direct low-level constructors retain legacy defaults. Actual raw-base
    # factories explicitly choose native text and original vocabulary shapes.
    action_representation: str = GUI_TOKENS_V1
    gui_base_vocab_size: int = GUI_BASE_TOKEN_ID
    # Fresh models train only the new output rows; old artifacts retain LoRA.
    output_head_kind: str = "partitioned"
    # Fresh GUI key/button rows receive native semantic seeds once. Saved
    # suffix parameters are restored verbatim, never initialized again.
    input_embedding_initialization_kind: str = "semantic_mean_norm_noise_v1"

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
    # Model layout, not a user-facing rank or a training-mode switch.
    native_vision_lora: bool = True

    def __post_init__(self) -> None:
        normalize_training_mode(self.training_mode)
        normalize_action_representation(self.action_representation)
        if self.action_representation==NATIVE_TEXT_V1:
            object.__setattr__(self,'output_head_kind','native_frozen')
            object.__setattr__(self,'input_embedding_initialization_kind','native_frozen')
            if self.gui_frame_memory_pad_id==GUI_FRAME_MEMORY_PAD_ID:
                object.__setattr__(self,'gui_frame_memory_pad_id',NATIVE_HISTORY_PAD_ID)
            if self.final_vocab_size!=self.gui_base_vocab_size:
                raise ValueError('Native text cannot add or remove vocabulary rows')
        if self.output_head_kind not in ("partitioned", "lora", "native_frozen"):
            raise ValueError(f"Unsupported output head kind: {self.output_head_kind}")
        if self.input_embedding_initialization_kind not in ("qwen_normal", "semantic_mean_norm_noise_v1","native_frozen"):
            raise ValueError("Unsupported input embedding initialization kind")

    @classmethod
    def from_model_path(cls, model_path: str | Path, *, action_representation: str | None = None) -> "GuiVLAModelConfig":
        from guipilot.models.backbone import ModelSpec
        from guipilot.training.history_position_migration import prepare_history_position_migration

        spec = ModelSpec.from_model_path(model_path)
        with (Path(model_path)/"config.json").open(encoding="utf-8") as stream:
            payload = json.load(stream)
        # 只有经过来源配置、唯一旧参数及其 safetensors 头部验证的迁移计划
        # 才能移除旧帧号表配置；不改写源文件，也不放宽严格的通用 payload 解析。
        migration = prepare_history_position_migration(model_path, payload=payload)
        if migration is not None:
            payload = migration.canonical_payload
        if "guipilot_history_initialization" in payload and not payload.get("guipilot_training"):
            from guipilot.training.history_initialization import verify_history_initialization_files
            verify_history_initialization_files(model_path, payload=payload)
        return cls.from_backbone_payload(model_path, spec.hidden_size, payload,action_representation=action_representation)

    @classmethod
    def from_backbone_payload(cls, model_path: str | Path, hidden_size: int,
                              payload: dict | None = None, *, action_representation: str | None = None) -> "GuiVLAModelConfig":
        payload = payload or {}
        saved = payload.get("guipilot_training", {})
        if not isinstance(saved, dict):
            raise ValueError("guipilot_training must be a configuration object")
        gui = saved.get("gui_config", {})
        if not isinstance(gui, dict):
            raise ValueError("gui_config must be an object")
        training_mode = resolve_saved_training_mode(payload)
        representation=saved_action_representation(saved) if saved else NATIVE_TEXT_V1
        if action_representation is not None:
            requested=normalize_action_representation(action_representation)
            if saved and requested!=representation:
                raise ValueError('Saved action representation cannot be silently changed')
            representation=requested
        if 'action_representation' in gui and gui['action_representation']!=representation:
            raise ValueError('Saved GUI/model action representation declarations disagree')
        if not saved and representation==NATIVE_TEXT_V1:
            training_mode=JOINT
        if "training_mode" in gui and gui["training_mode"] != training_mode:
            raise ValueError("Saved training mode declarations disagree")
        if "guipilot_history_initialization" in payload:
            from guipilot.training.history_initialization import history_initialization_gui_config
            seed_gui = history_initialization_gui_config(payload)
            # A seed base initializes only encoder/bridge. A later full main
            # artifact restores its own trained configuration and parameters.
            if not saved:
                gui = seed_gui
            elif any(gui.get(name) != seed_gui.get(name) for name in ("vision", "bridge")):
                raise ValueError("Saved history configuration contradicts seed provenance")
        vision = OpenpilotLikeVisionConfig(**gui.get("vision", {}))
        if vision.input_channels != 6:
            raise ValueError("Historical pair C12 models require an explicit new single-frame C6 base; no silent migration")
        bridge_payload = dict(gui.get("bridge", {}))
        if "max_memory_slots" in bridge_payload:
            raise ValueError("Legacy frame-index embedding configuration requires explicit checkpoint migration")
        bridge_payload.setdefault("qwen_hidden_dim", int(hidden_size))
        bridge_payload.setdefault("memory_hidden_dim", vision.output_hidden_dim)
        bridge = VisualMemoryBridgeConfig(**bridge_payload)
        if bridge.qwen_hidden_dim != hidden_size or bridge.memory_hidden_dim != vision.output_hidden_dim:
            raise ValueError("Saved historical bridge does not match encoder/backbone dimensions")
        if representation==NATIVE_TEXT_V1:
            text=payload.get('text_config',payload)
            native_rows=int(saved.get('native_vocab_size',text.get('vocab_size',0)))
            if native_rows<=0 or int(text.get('vocab_size',native_rows))!=native_rows:
                raise ValueError('Native text vocabulary must match the unextended backbone configuration')
            if saved.get('output_head',{}).get('kind','native_frozen')!='native_frozen':
                raise ValueError('Native text requires the unchanged frozen output head')
            if saved and saved.get('input_embedding',{}).get('kind')!='native_frozen':
                raise ValueError('Native text requires the unchanged frozen input embedding')
            if saved and (saved['input_embedding'].get('base_vocab_size')!=native_rows
                    or saved['input_embedding'].get('initialization')!={'kind':'native_frozen','vocab_size':native_rows}
                    or saved['output_head'].get('vocab_size')!=native_rows):
                raise ValueError('Native frozen vocabulary declarations disagree')
            visual_kind = saved.get("native_vision_kind", "full" if saved else "lora")
            if visual_kind not in ("full", "lora"):
                raise ValueError("Unknown native vision adapter layout")
            return cls(qwen_model_path=model_path,training_mode=training_mode,action_representation=representation,
                native_vision_lora=visual_kind == "lora",
                gui_base_vocab_size=native_rows,final_vocab_size=native_rows,vision=vision,bridge=bridge,
                gui_frame_memory_pad_id=int(gui.get('history_memory_pad_id',NATIVE_HISTORY_PAD_ID)))
        partition = saved.get("input_embedding", {})
        if not isinstance(partition, dict):
            raise ValueError("input_embedding must be a configuration object")
        base_rows = int(partition.get("base_vocab_size", GUI_BASE_TOKEN_ID))
        initialization = partition.get("initialization")
        if initialization is not None and not isinstance(initialization, dict):
            raise ValueError("input_embedding initialization must be a descriptor object")
        default_initialization = "qwen_normal" if saved else "semantic_mean_norm_noise_v1"
        initialization_kind = (initialization.get("kind") if initialization is not None else
            partition.get("initialization_kind", gui.get("input_embedding_initialization_kind", default_initialization)))
        declarations = (partition.get("initialization_kind"), gui.get("input_embedding_initialization_kind"))
        if any(value is not None and value != initialization_kind for value in declarations):
            raise ValueError("Saved input embedding initialization declarations disagree")
        output = saved.get("output_head", {})
        if not isinstance(output, dict):
            raise ValueError("output_head must be a configuration object")
        # An older self-describing artifact must not silently become a new
        # parameterization merely because its metadata predates this field.
        default_kind = "lora" if saved else "partitioned"
        output_kind = output.get("kind", gui.get("output_head_kind", default_kind))
        if output_kind not in ("partitioned", "lora"):
            raise ValueError(f"Unsupported saved output head kind: {output_kind}")
        if "output_head_kind" in gui and gui["output_head_kind"] != output_kind:
            raise ValueError("Saved output head kind declarations disagree")
        if output_kind == "partitioned" and int(output.get("base_vocab_size", base_rows)) != base_rows:
            raise ValueError("Input/output saved vocabulary boundaries disagree")
        token_schema = saved.get("token_schema", {})
        final_rows = int(token_schema.get("final_vocab_size", FINAL_VOCAB_SIZE))
        memory_pad = int(token_schema.get("memory_pad_id", GUI_FRAME_MEMORY_PAD_ID))
        return cls(qwen_model_path=model_path, gui_base_vocab_size=base_rows,
                   training_mode=training_mode,
                   action_representation=representation,
                   output_head_kind=output_kind,
                   input_embedding_initialization_kind=initialization_kind,
                   final_vocab_size=final_rows, gui_frame_memory_pad_id=memory_pad,
                   vision=vision, bridge=bridge)


class GuiVLAModel(nn.Module):
    def __init__(
            self,
            qwen: GuiPilotQwen3_5MoeForConditionalGeneration,
            config: GuiVLAModelConfig = GuiVLAModelConfig(),
            memory_encoder: OpenpilotLikeVisionEncoder | None = None,
            memory_bridge: VisualMemoryBridge | None = None,
            resize_qwen_vocab: bool = True,
    ):
        # 初始化 nn.Module 内部状态，使子模块注册和参数遍历可用。
        super().__init__()

        # 保存 GUI VLA 配置，后续注入 memory token 和扩展词表都依赖这里的 token id。
        self.config = config

        # qwen 是项目本地 Qwen3.5/3.6 MoE 条件生成外壳，提供 embedding、lm_head 和 forward 接口。
        self.qwen: GuiPilotQwen3_5MoeForConditionalGeneration = qwen

        # memory_encoder 编码历史帧压缩片段，输入通常是 [B, M, C, H, W]。
        if history_images_enabled(config.training_mode):
            self.memory_encoder = memory_encoder or OpenpilotLikeVisionEncoder(config.vision)
            self.memory_bridge = memory_bridge or VisualMemoryBridge(config.bridge)
        else:
            if memory_encoder is not None or memory_bridge is not None:
                raise ValueError("action_only must not construct or attach historical image modules")
            self.memory_encoder = None
            self.memory_bridge = None

        # 生产路径需要 Qwen 词表包含 GUI action/intention/memory 等额外特殊 token。
        if config.action_representation==NATIVE_TEXT_V1:
            embedding=self.qwen.get_input_embeddings()
            head=self.qwen.lm_head
            if (embedding.weight.shape[0]!=config.final_vocab_size or head.weight.shape!=embedding.weight.shape
                    or callable(getattr(head,'lora_loss_components',None))
                    or callable(getattr(head,'partitioned_loss_components',None))
                    or hasattr(embedding,'trainable_rows')):
                raise ValueError('Native text requires original full embedding/head shapes without GUI adapters')
            embedding.requires_grad_(False)
            head.requires_grad_(False)
            head.native_frozen_vocab=True
        elif resize_qwen_vocab:
            self.resize_qwen_token_embeddings(config.final_vocab_size)

    @classmethod
    def from_pretrained(
            cls,
            model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
            *,
            torch_dtype: str | torch.dtype = "auto",
            device_map: str | dict[str, Any] | None = None,
            local_files_only: bool = True,
            training_mode: str | None = None,
            action_representation: str | None = None,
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
            )

        # 逐 shard 读取本地 safetensors，并把 base Qwen 参数拷贝到刚构造出的模块图。
        load_local_qwen_safetensors_into_module(qwen, model_path)
        # 便利入口允许整体移动到一个明确设备；复杂分片仍交给训练 resident manager。
        if target_device is not None:
            qwen.to(device=target_device)

        # 将 Qwen 主干和 GUI 历史视觉模块组合成统一的 VLA 模型，并在加载 base 权重后扩展 GUI 词表。
        gui_config = GuiVLAModelConfig.from_model_path(model_path,**(
            {'action_representation':action_representation} if action_representation is not None else {}))
        if training_mode is not None:
            gui_config = replace(gui_config, training_mode=normalize_training_mode(training_mode))
        if gui_config.bridge.qwen_hidden_dim != int(qwen.get_input_embeddings().embedding_dim):
            raise ValueError("Historical bridge configuration does not match Qwen embedding width")
        return cls(qwen=qwen, config=gui_config, resize_qwen_vocab=True)

    @classmethod
    def from_config_on_meta(
            cls,
            model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
            *,
            local_files_only: bool = True,
            training_mode: str | None = None,
            action_representation: str | None = None,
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
        # GuiVLAModel
        # ├── qwen
        # │   ├── model
        # │   │   ├── visual
        # │   │   │   ├── patch_embed.proj
        # │   │   │   ├── pos_embed
        # │   │   │   ├── blocks.<层号>
        # │   │   │   │   ├── norm1 / norm2
        # │   │   │   │   ├── attn.qkv / attn.proj
        # │   │   │   │   └── mlp.linear_fc1 / mlp.linear_fc2
        # │   │   │   └── merger.norm / merger.linear_fc1 / merger.linear_fc2
        # │   │   └── language_model
        # │   │       ├── embed_tokens
        # │   │       ├── layers.<层号>
        # │   │       │   ├── input_layernorm / post_attention_layernorm
        # │   │       │   ├── self_attn
        # │   │       │   │   ├── q_proj / k_proj / v_proj / o_proj
        # │   │       │   │   └── q_norm / k_norm
        # │   │       │   ├── linear_attn
        # │   │       │   │   ├── in_proj_qkv / in_proj_z / in_proj_b / in_proj_a
        # │   │       │   │   ├── conv1d / norm / out_proj
        # │   │       │   │   └── dt_bias / A_log
        # │   │       │   └── mlp
        # │   │       │       ├── gate / experts
        # │   │       │       └── shared_expert / shared_expert_gate
        # │   │       └── norm
        # │   └── lm_head
        # ├── memory_encoder
        # │   ├── stem
        # │   ├── stage0.<层号> / down1 / stage1.<层号> / down2
        # │   ├── stage2_pos / stage2.<层号> / down3
        # │   ├── stage3_pos / stage3.<层号>
        # │   └── out_norm / out_mlp
        # └── memory_bridge
        #     ├── norm / proj1 / proj2 / out_norm
        #     └── type_embedding（历史 token 的位置交给 Qwen 主干）
        # LoRA
        # ├── qwen.model.language_model.layers.<层号>.self_attn.<q/k/v_proj>.lora_a / lora_b
        # └── qwen.model.language_model.layers.<层号>.linear_attn.in_proj_qkv.lora_a / lora_b
        with init_empty_weights():
            # qwen 在 meta device 上创建，得到完整层级但不分配真实参数存储。
            qwen = build_local_qwen3_5_moe_from_model_path(
                model_path,
                local_files_only=local_files_only,
            )

            gui_config = GuiVLAModelConfig.from_model_path(model_path,**(
                {'action_representation':action_representation} if action_representation is not None else {}))
            if training_mode is not None:
                gui_config = replace(gui_config, training_mode=normalize_training_mode(training_mode))
            if gui_config.bridge.qwen_hidden_dim != int(qwen.get_input_embeddings().embedding_dim):
                raise ValueError("Historical bridge configuration does not match Qwen embedding width")

            # memory_encoder 在 meta 上注册结构，后续加载/驻留流程会和整体模型一起 materialize。
            memory_encoder = (OpenpilotLikeVisionEncoder(gui_config.vision)
                              if history_images_enabled(gui_config.training_mode) else None)

            # memory_bridge 同样保持 meta 参数，避免构图阶段提前占用真实内存。
            memory_bridge = (VisualMemoryBridge(gui_config.bridge)
                             if history_images_enabled(gui_config.training_mode) else None)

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
        if self.config.action_representation==NATIVE_TEXT_V1 and final_vocab_size!=current:
            raise ValueError('Native text vocabulary is fixed; resizing original word matrices is forbidden')

        # 词表已经满足 GUI token 需求时不做任何重建，避免破坏已加载权重。
        if current == final_vocab_size:
            return

        # 当前词表大于目标词表意味着配置不一致，不能截断已有 Qwen/tokenizer 行。
        if current > final_vocab_size:
            raise ValueError(f"Qwen embedding rows {current} exceed final vocab size {final_vocab_size}")

        # 本地 Qwen resize 会同时扩展 embedding/lm_head，并同步顶层与 text_config 词表大小。
        self.qwen.resize_token_embeddings(final_vocab_size)

    def prepare_inputs_embeds(
            self,
            input_ids: torch.LongTensor,
            history_clips: torch.Tensor | None = None,
            frame_indices: torch.LongTensor | None = None,
            history_memory_mask: torch.Tensor | None = None,
            vision_sources: tuple[int, ...] = (),
    ) -> torch.Tensor:
        # ------------------------------- 构造文本 Token Embedding -------------------------------

        if history_clips is not None and not history_images_enabled(self.config.training_mode):
            raise ValueError("action_only does not accept historical image tensors")
        # input_ids: [B, T]，先走 Qwen 原生 token embedding 得到 [B, T, D_qwen]。
        workspace = getattr(self, "phase_workspace", None)
        inputs_embeds = (workspace.lookup(input_ids) if workspace is not None
                         else self.qwen.get_input_embeddings()(input_ids))

        # ------------------------------- 编码 Openpilot 历史视觉 -------------------------------

        # 没有历史视觉压缩时，直接返回纯文本/特殊 token embedding。
        if history_clips is None:
            if history_memory_mask is not None and bool(history_memory_mask.any()):
                raise ValueError('History slots require their matching image tensors')
            return inputs_embeds
        if self.memory_encoder is None or self.memory_bridge is None:
            raise RuntimeError("Historical image mode requires an encoder and bridge")
        if workspace is not None:
            shared = workspace.shared_images_for_batch(history_clips, frame_indices, history_memory_mask)
            if shared is not None:
                return self._inject_visual_memory_tokens(input_ids, inputs_embeds, shared, history_memory_mask)

        # history_clips 通常为 [B, M, C, H, W]；memory_encoder 输出 [B, M, D_mem] 或 [B, D_mem]。
        if vision_sources:
            primary = [i for i, src in enumerate(vision_sources) if not i or src != vision_sources[i-1]]
            history_clips = history_clips[primary]
            if frame_indices is not None:
                frame_indices = frame_indices[primary]
        if workspace is not None:
            memory = workspace.encode(history_clips, frame_indices)
            if vision_sources:
                memory = memory[list(vision_sources)]
            return self._inject_visual_memory_tokens(input_ids, inputs_embeds, memory, history_memory_mask)
        visual_memory_raw = self.memory_encoder(history_clips)

        # 单 memory 输出 [B, D_mem] 时补出 M=1 维度，统一后续 bridge 输入形状。
        if visual_memory_raw.ndim == 2:
            visual_memory_raw = visual_memory_raw.unsqueeze(1)

        # bridge 只接受 [B, M, D_mem]，其它形状说明历史视觉编码器输出协议损坏。
        if visual_memory_raw.ndim != 3:
            raise ValueError("memory_encoder must return B x M x D for history_clips")

        # ------------------------------- 投影并注入历史视觉 Token -------------------------------

        # visual_memory_tokens: [B, M, D_qwen]；frame_indices 只关联录制来源。
        # 历史 token 的位置仍由它在主干真实输入序列中的位置决定。
        visual_memory_tokens = self.memory_bridge(visual_memory_raw, frame_indices=frame_indices)
        if vision_sources:
            visual_memory_tokens = visual_memory_tokens[list(vision_sources)]

        # 把文本序列中的 GUI_FRAME_MEMORY_PAD_ID 位置替换成对应历史视觉 token。
        return self._inject_visual_memory_tokens(input_ids, inputs_embeds, visual_memory_tokens,history_memory_mask)

    def _inject_visual_memory_tokens(
            self,
            input_ids: torch.LongTensor,
            inputs_embeds: torch.Tensor,
            visual_memory_tokens: torch.Tensor,
            history_memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # ------------------------------- 校验 Token 与视觉 Memory 形状 -------------------------------

        # visual_memory_tokens: [B, M, D_qwen]，B 是 batch，M 是历史 memory slot 数，D_qwen 是 hidden 维度。
        batch, memory, hidden = visual_memory_tokens.shape

        # input_ids batch 必须与视觉 memory batch 对齐，否则 token 行会注入到错误样本。
        if input_ids.shape[0] != batch:
            raise ValueError(f"input batch {input_ids.shape[0]} != memory batch {batch}")

        # inputs_embeds 最后一维必须等于 bridge 输出维度，才能原位替换 token embedding。
        if inputs_embeds.shape[-1] != hidden:
            raise ValueError(f"embedding dim {inputs_embeds.shape[-1]} != memory token dim {hidden}")

        # inputs_embeds 是本次 embedding forward 新生成的张量，可直接写入 memory token，避免复制完整 [B,T,D] 激活。
        output = inputs_embeds

        # pad_id 是文本序列中声明“这里放历史视觉 memory”的特殊 token id。
        pad_id = self.config.gui_frame_memory_pad_id
        if history_memory_mask is not None:
            if history_memory_mask.dtype!=torch.bool or history_memory_mask.shape!=input_ids.shape:
                raise ValueError('history_memory_mask must be an explicit boolean [B,T] slot map')
            history_memory_mask=history_memory_mask.to(device=input_ids.device)
            if bool((input_ids[history_memory_mask]!=pad_id).any()):
                raise ValueError('History slot mask points at a non-history placeholder token')
        elif self.config.action_representation==NATIVE_TEXT_V1:
            raise ValueError('Native text history requires explicit slot positions, not token-ID scanning')

        # ------------------------------- 逐行替换 Memory Pad Embedding -------------------------------

        # 按 batch 行逐一处理，避免不同样本的 memory slot 互相串位。
        for batch_index in range(batch):
            # positions: [K]，K 是当前样本中需要替换的 memory pad token 个数。
            positions = ((input_ids[batch_index] == pad_id) if history_memory_mask is None else
                         history_memory_mask[batch_index]).nonzero(as_tuple=False).flatten()

            # token 序列请求的 memory slot 数不能超过 memory_encoder 实际提供的 M。
            if positions.numel() > memory:
                raise ValueError(
                    f"Batch {batch_index} has {positions.numel()} GUI memory pad tokens, but visual memory contains only {memory} slots"
                )

            # 当前样本没有 memory pad 时保持原 embedding 不变。
            if positions.numel() == 0:
                continue

            # 将前 K 个视觉 memory token 写入对应位置。
            # visual_memory_tokens[batch_index, :K] 与 output[batch_index, positions, :] 形状均为 [K, D_qwen]。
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
            history_memory_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values: (
                DynamicCache
                | QwenContinuousCache
                | QwenReadOnlyTrainingCache
                | None
            ) = None,
            use_cache: bool | None = None,
            pixel_values: torch.Tensor | None = None,
            pixel_values_videos: torch.Tensor | None = None,
            image_grid_thw: torch.LongTensor | None = None,
            video_grid_thw: torch.LongTensor | None = None,
            mm_token_type_ids: torch.IntTensor | None = None,
            logits_to_keep: int | torch.Tensor = 0,
            resident_controller: LayerWindowResidentManager | None = None,
            allow_grad_with_residency: bool = False,
    ) -> SimpleNamespace:
        # ------------------------------- 校验 Resident Forward 模式 -------------------------------

        # resident_controller 在 autograd 开启时默认不安全，因为前向后可能立即 evict 参数。
        if resident_controller is not None and torch.is_grad_enabled() and not allow_grad_with_residency:
            # 要训练需要 checkpoint/recompute 语义显式保证参数生命周期。
            raise RuntimeError(
                "resident GUI VLA forward with autograd is not safe yet; "
                "use torch.inference_mode() or implement checkpointed recompute training"
            )

        # qwen 是本地 Qwen 条件生成模型，后续 embedding、cache 和文本主干都从该对象取得。
        qwen = self.qwen

        # ------------------------------- 初始化请求 Cache 并融合多模态输入 -------------------------------

        # MRoPE 位置在进入 Qwen 文本主干前计算；启用 cache 时必须先创建当前请求的 cache。
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=qwen.model.language_model.config)

        # inputs_embeds 是融合文本 token、openpilot_like 历史视觉和 Qwen native 当前图像后的 embedding。
        # input_ids: [B, T] -> inputs_embeds: [B, T, D_qwen]。
        # position_ids 可以是 None、文本位置 [B, T]、M-RoPE [3, B, T] 或组合位置 [4, B, T]。
        inputs_embeds, position_ids = prepare_gui_vla_inputs_embeds(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            history_clips=history_clips,
            frame_indices=frame_indices,
            history_memory_mask=history_memory_mask,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )

        # ------------------------------- 普通非 Resident Forward -------------------------------

        # 非 resident 路径交给本地 Qwen 模块自己的 forward，避免 GUI VLA 重复接管文本主干执行。
        if resident_controller is None:
            return qwen(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
            )

        # ------------------------------- Resident 路径准备位置与 Mask -------------------------------

        # resident 路径保持原来的显式逐层管理逻辑，确保 resident_controller 能逐层 materialize/evict。
        text_model = qwen.model.language_model

        config = text_model.config

        # 没有 position_ids 时按当前序列长度和已有 cache 长度生成位置。
        if position_ids is None:
            # past_seen_tokens 是 cache 中已有 prefix token 数。
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            # position_ids 初始形状 [T]。
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            # 扩展为组合位置 [4, B, T]：第 0 行供文本 causal mask，后 3 行供 M-RoPE。
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            # 2D 文本位置 [B, T] 同时复用为 text/t/h/w 四行，扩展成 [4, B, T]。
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        # [4, B, T] 是项目支持的组合位置表示：[text, temporal, height, width]。
        # 当前本地原生视觉自动计算通常返回 [3, B, T]，会进入下方 RoPE-only 分支。
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            # text_position_ids 形状 [B, T]，用于 causal mask。
            text_position_ids = position_ids[0]
            # rope_position_ids 形状 [3, B, T]，用于 M-RoPE。
            rope_position_ids = position_ids[1:]
        else:
            # 其他形状按 Qwen rotary_emb 的 rope position 直接传入。
            text_position_ids = None
            rope_position_ids = position_ids

        # causal_mask 是 full attention 层使用的注意力 mask。
        causal_mask = qwen_create_causal_mask(
            config=config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
        )
        # causal_mask 通常是 None 或 [B, 1, T, T_cache+T]，供 full attention 使用。
        # linear_attn_mask 是 linear attention 层使用的 mask，通常为 None 或 [B, T]。
        linear_attn_mask = qwen_update_linear_attention_mask(
            text_model,
            attention_mask,
            past_key_values,
            query_length=int(inputs_embeds.shape[1]),
        )

        # hidden_states 初始为融合后的输入 embedding，形状 [B, T, hidden]。
        hidden_states = inputs_embeds
        # position_embeddings=(cos, sin)，两个张量形状均为 [B, T, D_rope]，供所有 Full Attention 层复用。
        position_embeddings = qwen_rotary_position_embeddings(
            text_model,
            hidden_states,
            rope_position_ids,
        )
        # layer_types 指示每层 full_attention/linear_attention。
        layer_types = tuple(config.layer_types)
        # num_layers 是实际执行的 decoder layer 数量。
        num_layers = int(config.num_hidden_layers)

        # ------------------------------- 逐层 Materialize 并执行 Decoder -------------------------------

        # 按层顺序显式执行 decoder layer，并在每层前通知 resident manager。
        for layer_index, decoder_layer in enumerate(text_model.layers[:num_layers]):
            if resident_controller is not None:
                # resident manager 在这里 materialize 当前 Qwen layer 的参数。
                resident_controller.ensure_layer_resident(layer_index)

            # layer_type 决定使用 full attention mask 还是 linear attention mask。
            layer_type = layer_types[layer_index]
            layer_mask = linear_attn_mask if layer_type == "linear_attention" else causal_mask
            # 直接调用具体 Decoder Layer；其叶子 Module Forward Pre-Hook 会在参数读取前完成 H2D 可见性。
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=layer_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
            )

        # ------------------------------- Final Norm、LM Head 与 Loss -------------------------------

        # 通过最终 RMSNorm/LayerNorm，形状保持 [B, T, hidden]。
        hidden_states = qwen_final_norm(text_model, hidden_states)
        # slice_indices 控制只保留最后 logits_to_keep 个 token 的 logits。
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        # lm_head: [B, T_keep, D_qwen] -> logits [B, T_keep, vocab]。
        logits = qwen.lm_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            # 项目内 loss helper 处理 causal shift、ignore_index 和尾部 logits 对齐。
            loss = _qwen_causal_lm_loss(logits, labels, vocab_size=qwen.config.text_config.vocab_size)

        # 返回近似 HF output 的 SimpleNamespace。
        return SimpleNamespace(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=None,
            router_logits=None,
        )


def prepare_gui_vla_inputs_embeds(
        model: GuiVLAModel,
        *,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: (
            DynamicCache
            | QwenContinuousCache
            | QwenReadOnlyTrainingCache
            | None
        ) = None,
        history_clips: torch.Tensor | None = None,
        frame_indices: torch.LongTensor | None = None,
        history_memory_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        position_offset: int | None = None,
        vision_sources: tuple[int, ...] = (),
) -> tuple[torch.Tensor, torch.LongTensor | None]:
    """融合文本、历史视觉和当前原生视觉输入，并生成 Qwen 主干使用的位置坐标。"""

    # ------------------------------- 构造文本与历史视觉 Embedding -------------------------------

    # input_ids: [B, T]；model.prepare_inputs_embeds 合并 token embedding 与 openpilot_like 历史视觉 memory。
    if vision_sources:
        if (len(vision_sources) != input_ids.shape[0] or vision_sources[0] != 0
                or any(b not in (a, a+1) for a, b in zip(vision_sources, vision_sources[1:]))):
            raise ValueError("invalid shared visual branch map")
    inputs_embeds = model.prepare_inputs_embeds(
        # input_ids 保存文本、协议 token 和历史视觉占位，形状 [B, T]。
        input_ids=input_ids,

        # history_clips 形状 [B, M, C, H, W]；None 表示没有 Openpilot 历史视觉。
        history_clips=history_clips,

        # frame_indices 形状 [B, M]，与历史视觉 slot 一一对应。
        frame_indices=frame_indices,
        **({'history_memory_mask':history_memory_mask} if history_memory_mask is not None else {}),
        **({'vision_sources':vision_sources} if vision_sources else {}),
    )

    # qwen_model 是 Qwen wrapper 内部模型，提供 placeholder mask 和 3D position。
    qwen = model.qwen
    qwen_model = qwen.model

    # ------------------------------- 注入当前 Qwen 原生图像 -------------------------------

    # pixel_values 存在时，需要编码 Qwen native 当前图像。
    if pixel_values is not None:
        # image_embeds: native 视觉塔输出 [N_image_tokens, D_qwen]。
        grid = image_grid_thw
        if vision_sources:
            primary = [i for i, src in enumerate(vision_sources) if not i or src != vision_sources[i-1]]
            grid = image_grid_thw[primary]
        image_embeds = qwen_native_image_embeds(
            qwen,
            pixel_values,
            grid,
            inputs_embeds,
        )
        if vision_sources:
            # Both suffix losses backpropagate to the same visual encoding.
            sizes = (grid.prod(dim=1) // 4).tolist()
            features = image_embeds.split(sizes)
            image_embeds = torch.cat([features[i] for i in vision_sources], dim=0)

        # image_mask 从图像占位 [B, T] 沿 Hidden 维广播而来，形状 [B, T, D_qwen]。
        image_mask, _ = qwen_placeholder_mask(
            qwen_model,
            input_ids,
            inputs_embeds,
            image_features=image_embeds,
        )

        # masked_scatter 按展平顺序把 image_embeds [N_image_tokens, D_qwen] 写入 Mask 为 True 的标量位置。
        # 写入前后 inputs_embeds 形状都保持 [B, T, D_qwen]。
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

    # ------------------------------- 注入当前 Qwen 原生视频 -------------------------------

    # pixel_values_videos 存在时，需要编码 Qwen native 视频输入。
    if pixel_values_videos is not None:
        # video_embeds: native 视频塔输出 [N_video_tokens, D_qwen]。
        video_embeds = qwen_native_video_embeds(
            qwen,
            pixel_values_videos,
            video_grid_thw,
            inputs_embeds,
        )

        # video_mask 从视频占位 [B, T] 沿 Hidden 维广播而来，形状 [B, T, D_qwen]。
        _, video_mask = qwen_placeholder_mask(
            qwen_model,
            input_ids,
            inputs_embeds,
            video_features=video_embeds,
        )

        # masked_scatter 把 video_embeds [N_video_tokens, D_qwen] 写入对应占位，输出仍为 [B, T, D_qwen]。
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

    # ------------------------------- 生成 Qwen M-RoPE 位置 -------------------------------

    # 使用 Qwen native 视觉输入且没有外部 position_ids 时，需要计算 LLM 主干 M-RoPE position。
    if position_ids is None and _has_native_qwen_visual_inputs(
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
    ):
        if position_offset is None:
            # 普通模型 forward 沿用 Qwen 自身的 generation M-RoPE 状态机。
            position_ids = qwen_compute_3d_position_ids(
                qwen_model,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )
        else:
            # 训练 continuous cache 的每个 suffix 都是独立多模态序列，不能复用模型对象上的 rope_deltas。
            position_ids = qwen_local_sequence_position_ids(
                qwen_model,
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
                position_offset=position_offset,
            )

    # 返回融合后的 inputs_embeds=[B, T, hidden] 和 position_ids。
    return inputs_embeds, position_ids


def split_qwen_text_and_rope_position_ids(
        *,
        position_ids: torch.LongTensor | None,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        position_offset: int = 0,
) -> tuple[torch.LongTensor | None, torch.LongTensor]:
    # ------------------------------- 构造纯文本默认位置 -------------------------------

    # 没有 position_ids 时生成普通文本位置。
    if position_ids is None:
        # text_position_ids 形状 [B, T]。
        text_position_ids = (
            torch.arange(
                position_offset,
                position_offset + seq_len,
                device=device,
                dtype=torch.long
            )
            .view(1, -1)
            .expand(batch_size, -1)
        )

        # rope_position_ids 形状 [3, B, T]，三维都复用文本位置。
        rope_position_ids = text_position_ids.unsqueeze(0).expand(3, batch_size, seq_len)

        return text_position_ids, rope_position_ids

    # ------------------------------- 解析调用方提供的位置 -------------------------------

    # 2D position_ids 是 [B, T]。
    if position_ids.ndim == 2:
        # text_position_ids 直接使用输入。
        text_position_ids = position_ids
        # rope_position_ids 扩展为 [3, B, T]。
        rope_position_ids = position_ids.unsqueeze(0).expand(3, position_ids.shape[0], position_ids.shape[1])
        return text_position_ids, rope_position_ids

    # 第一维为 4 时是项目的组合表示，按 [text, temporal, height, width] 拆分。
    if position_ids.ndim == 3 and position_ids.shape[0] == 4:
        return position_ids[0], position_ids[1:]

    # 当前本地原生视觉返回 [3, B, T]，没有独立 text position，直接作为 M-RoPE position。
    return None, position_ids


def qwen_local_sequence_position_ids(
        qwen_model: GuiPilotQwen3_5MoeModel,
        *,
        input_ids: torch.LongTensor,
        image_grid_thw: torch.LongTensor | None,
        video_grid_thw: torch.LongTensor | None,
        attention_mask: torch.Tensor | None,
        mm_token_type_ids: torch.IntTensor | None,
        position_offset: int,
) -> torch.LongTensor:
    """为独立 continuous-cache suffix 计算无状态 M-RoPE 位置。"""

    # ------------------------------- 校验局部序列坐标 -------------------------------

    # 原生图像/视频序列必须提供 token type，才能区分文本和视觉区间。
    if mm_token_type_ids is None:
        raise ValueError("mm_token_type_ids is required for local Qwen multimodal positions")

    # offset 是 committed prefix 的逻辑位置长度；负值没有合法 cache 语义。
    offset = int(position_offset)
    if offset < 0:
        raise ValueError("position_offset cannot be negative")

    # ------------------------------- 计算当前局部序列 M-RoPE -------------------------------

    # get_rope_index 只根据当前局部序列计算 [3, B, T]，不会读取或修改模型的 rope_deltas。
    position_ids, _rope_deltas = qwen_model.get_rope_index(
        input_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        mm_token_type_ids=mm_token_type_ids,
    )

    # get_rope_index 的类型桩返回普通 Tensor；实际位置张量始终是 int64，这里收紧为函数声明的 LongTensor。
    position_ids = cast(torch.LongTensor, position_ids)

    if offset == 0:
        return position_ids

    # ------------------------------- 叠加 Committed Prefix 偏移 -------------------------------

    # 只给有效 token 加 committed prefix 偏移；右侧 padding 的位置继续保持 0。
    if attention_mask is not None:
        valid_tokens = attention_mask.to(device=position_ids.device, dtype=torch.bool).unsqueeze(0)
        return cast(
            torch.LongTensor,
            torch.where(valid_tokens, position_ids + offset, position_ids),
        )

    # 无 padding 时所有局部位置统一平移。
    return cast(torch.LongTensor, position_ids + offset)


def _has_native_qwen_visual_inputs(
        *,
        pixel_values: torch.Tensor | None,
        pixel_values_videos: torch.Tensor | None,
        image_grid_thw: torch.LongTensor | None,
        video_grid_thw: torch.LongTensor | None,
) -> bool:
    # 任一 native 视觉输入或网格存在时，都认为需要 Qwen 视觉位置逻辑。
    return any(
        value is not None
        for value in (
            pixel_values,
            pixel_values_videos,
            image_grid_thw,
            video_grid_thw,
        )
    )


def _qwen_causal_lm_loss(
        logits: torch.Tensor,
        labels: torch.Tensor,
        *,
        vocab_size: int | None = None,
        ignore_index: int = -100,
) -> torch.Tensor:
    # ------------------------------- 校验 Logits 与 Label 坐标 -------------------------------

    # logits 必须是 [B, T_keep, vocab]；T_keep 可以是完整序列，也可以是尾部 logits_to_keep。
    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, seq, vocab]")
    # labels 必须是完整 token 序列 [B, T]，方便尾部 logits 对齐原始上下文位置。
    if labels.ndim != 2:
        raise ValueError("labels must have shape [batch, seq]")
    if logits.shape[0] != labels.shape[0]:
        raise ValueError("logits and labels must share batch dimension")
    if logits.shape[1] > labels.shape[1]:
        raise ValueError("logits sequence length cannot exceed labels sequence length")

    # vocab_size 默认取 logits 最后一维；外部显式传入时用于发现 lm_head/config 不一致。
    resolved_vocab_size = int(logits.shape[-1] if vocab_size is None else vocab_size)
    if logits.shape[-1] != resolved_vocab_size:
        raise ValueError("logits vocab dimension does not match vocab_size")

    # ------------------------------- 执行 Causal Shift -------------------------------

    # HF/Qwen 的 ForCausalLMLoss 语义是 labels 右侧 pad 一个 ignore，然后左移一位作为预测目标。
    shifted_labels = F.pad(
        labels.to(device=logits.device),
        (0, 1),
        value=ignore_index,
    )[..., 1:]

    # 当 logits 只保留尾部时，shifted_labels 也只取对应尾部，避免 target token 错位。
    shifted_labels = shifted_labels[..., -logits.shape[1]:].contiguous()
    if not torch.any(shifted_labels != ignore_index):
        raise ValueError("labels contain no supervised token after causal shift")

    # ------------------------------- 计算监督 Token 平均交叉熵 -------------------------------

    return F.cross_entropy(
        logits.float().reshape(-1, resolved_vocab_size),
        shifted_labels.reshape(-1),
        ignore_index=ignore_index,
    )


def _resolve_local_pretrained_dtype(
        model_path: str | Path,
        *,
        torch_dtype: str | torch.dtype | None,
        local_files_only: bool,
) -> torch.dtype:
    # ------------------------------- 处理显式 Dtype -------------------------------

    # 显式传入 torch.dtype 时直接使用。
    if isinstance(torch_dtype, torch.dtype):
        return torch_dtype
    # None 按 PyTorch 默认 fp32 处理。
    if torch_dtype is None:
        return torch.float32

    # ------------------------------- 从本地模型配置解析 Auto Dtype -------------------------------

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

    # ------------------------------- 解析显式字符串 Dtype -------------------------------

    # 字符串 dtype 显式映射，避免 eval/getattr 接受任意名字。
    if isinstance(torch_dtype, str):
        return _torch_dtype_from_name(torch_dtype, default=None)
    # 其它类型说明调用方参数错误。
    raise TypeError(f"Unsupported torch_dtype value: {torch_dtype!r}")


def _torch_dtype_from_name(name: object, *, default: torch.dtype | None) -> torch.dtype:
    # ------------------------------- 规范化配置名称 -------------------------------

    # 缺省值只有 auto 路径允许。
    if name is None:
        if default is None:
            raise ValueError("torch dtype name is required")
        return default
    # 兼容 config 中可能出现的 torch.bfloat16 / bfloat16 / bf16 等写法。
    normalized = str(name).removeprefix("torch.").lower()

    # mapping 只列出项目允许的训练精度及常见别名，不接受任意 torch 属性名。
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
    # ------------------------------- 解析本地单设备映射 -------------------------------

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
    # ------------------------------- 临时切换构图默认精度 -------------------------------

    # 临时切换默认 dtype，使本地构图阶段直接分配目标浮点 dtype 参数。
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)


def load_local_qwen_safetensors_into_module(
        qwen: GuiPilotQwen3_5MoeForConditionalGeneration,
        model_path: str | Path,
) -> None:
    # ------------------------------- 加载 Safetensors 依赖 -------------------------------

    # safe_open 流式读取 shard，避免一次性把所有权重读入一个大 dict。
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError("safetensors is required to load local Qwen weights") from exc

    # ------------------------------- 建立目标参数校验集合 -------------------------------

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

    # ------------------------------- 逐 Shard 原位加载参数 -------------------------------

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

    # ------------------------------- 校验权重结构完整性 -------------------------------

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
    # ------------------------------- 优先按 Hugging Face Index 解析 Shard -------------------------------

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

        # weight_map 的多个参数会指向同一 shard，先去重再按文件名排序，保证加载顺序稳定。
        shard_names = sorted(set(str(value) for value in weight_map.values()))
        return tuple(model_path / shard_name for shard_name in shard_names)

    # ------------------------------- 无 Index 时扫描单文件模型 -------------------------------

    # 单文件模型常见文件名是 model.safetensors；没有 index 时回退到目录内全部 safetensors。
    return tuple(sorted(model_path.glob("*.safetensors")))
