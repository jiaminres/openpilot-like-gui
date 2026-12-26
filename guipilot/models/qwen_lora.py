from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F
from guipilot.config_defaults import TRAINING_DEFAULTS


# 保留旧常量名供外部调用兼容；生产含义已扩展为注意力主要投影的默认秩。
DEFAULT_QWEN36_QKV_LORA_RANK = TRAINING_DEFAULTS.lora_rank


@dataclass(frozen=True, slots=True)
class LoRARecipe:
    """Versioned per-role ranks; expert_rank is the rank of EACH expert."""

    attention_rank: int = TRAINING_DEFAULTS.lora_rank
    shared_mlp_rank: int = TRAINING_DEFAULTS.shared_mlp_lora_rank
    expert_rank: int = TRAINING_DEFAULTS.expert_lora_rank
    dense_mlp_rank: int = TRAINING_DEFAULTS.dense_mlp_lora_rank
    head_rank: int = TRAINING_DEFAULTS.head_lora_rank
    version: int = 1

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if self.version != 1:
            raise ValueError(f"Unsupported LoRA recipe version: {self.version}")

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "LoRARecipe":
        unknown = set(payload) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown LoRA recipe fields: {sorted(unknown)}")
        return cls(**payload)


@dataclass(frozen=True, slots=True)
class LoRAParameterBinding:
    name: str
    parameter: nn.Parameter
    role: str
    module_name: str


@dataclass(frozen=True, slots=True)
class LoRAAttachSummary:
    recipe: LoRARecipe
    module_names: tuple[str, ...]
    parameter_count: int
    module_ranks: dict[str, int]

    def to_dict(self) -> dict:
        return {"version": 1, "recipe": self.recipe.to_dict(),
                "module_ranks": dict(self.module_ranks),
                "parameter_count": self.parameter_count}


@dataclass(frozen=True, slots=True)
class QwenQkvLoRAAttachSummary:
    # rank 是每个目标 qkv 投影使用的低秩 adapter 宽度。
    rank: int

    # module_names 记录已经挂载 LoRA 的完整模块路径，供日志和训练参数分组检查。
    module_names: tuple[str, ...]

    # parameter_count 是全部可训练 LoRA 参数元素数量，用于显存/内存预算。
    parameter_count: int


class LoRALinear(nn.Module):
    """带常驻可训练 LoRA delta 的 Linear 包装层。

    base weight 和 bias 保持原 nn.Linear 的本地参数名 `weight` / `bias`，
    这样不会破坏已有 safetensors 权重名和 resident manager 参数映射；
    新增的可训练参数只有 `lora_a` 和 `lora_b`。
    """

    def __init__(
            self,
            base_linear: nn.Linear,
            *,
            rank: int,
            alpha: float | None = None,
            lora_dtype: torch.dtype = torch.bfloat16,
            role: str = "attention",
    ) -> None:
        # 先初始化 nn.Module，随后才能注册复用的 base 参数和新增 LoRA 参数。
        super().__init__()

        # rank<=0 会让 adapter 实际消失，生产训练中必须直接报错。
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")

        # 从原始 Linear 读取输入/输出维度，后续 forward 和参数初始化都依赖它们。
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)

        # 复用原始 Parameter 对象，并保持局部名字不变：weight / bias。
        self.weight = base_linear.weight
        self.bias = base_linear.bias
        self.adapter_role = str(role)
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

        # LoRA 缩放遵循 alpha/rank 规则；alpha 默认等于 rank，此时初始缩放为 1。
        self.rank = int(rank)

        # alpha 是 LoRA delta 的缩放分子，未指定时与 rank 相同。
        self.alpha = float(rank if alpha is None else alpha)

        # scaling 在 forward 中乘到 LoRA 分支，避免 rank 改变时无控制地放大输出。
        self.scaling = self.alpha / float(self.rank)

        # LoRA 参数跟随 base weight 的 device；meta 构图时只注册形状，不提前分配真实 storage。
        lora_device = base_linear.weight.device

        # lora_a: [rank, in_features]，把输入 hidden 投影到低秩空间；设备侧默认 bf16。
        self.lora_a = nn.Parameter(torch.empty((self.rank, self.in_features), device=lora_device, dtype=lora_dtype))

        # lora_b: [out_features, rank]，把低秩空间投回原 Linear 输出维度；CPU master 另存 fp32。
        self.lora_b = nn.Parameter(torch.empty((self.out_features, self.rank), device=lora_device, dtype=lora_dtype))

        # 非 meta 路径直接初始化；meta 路径由 resident bucket loader 在 CPU master 创建阶段初始化。
        if not self.lora_a.is_meta:
            # A 随机、B 置零，使初始 LoRA delta 精确为 0，不改变 base 模型初始输出。
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

            nn.init.zeros_(self.lora_b)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        # base_output: [..., in_features] -> [..., out_features]，走冻结 base 权重。
        # FrozenCompute.attach 在训练初始化时设置 frozen_compute。冻结 W 不等于截断输入梯度。
        compute = getattr(self, "frozen_compute", None)
        if compute is not None:
            base_output = compute.project(self, input_tensor)
        elif self.weight is None:
            from guipilot.quant.packed_base import unpack_weight
            base_output = F.linear(input_tensor, unpack_weight(self.weight_packed, self.weight_scale)
                                   .to(input_tensor.dtype), self.bias)
        else:
            base_output = F.linear(input_tensor, self.weight, self.bias)

        # LoRA 分支使用设备侧 LoRA 参数 dtype 计算；CPU master/Adam 状态在 optimizer 内保持 fp32。
        lora_input = input_tensor.to(dtype=self.lora_a.dtype)

        # lora_hidden: [..., in_features] -> [..., rank]。
        lora_hidden = F.linear(lora_input, self.lora_a)

        # lora_output: [..., rank] -> [..., out_features]。
        lora_output = F.linear(lora_hidden, self.lora_b)

        # 两条分支都从 input_tensor 出发。缩放为 1 时，加法将同一份上游梯度
        # 传给两条分支；PyTorch 在 input_tensor 处把两条分支的输入梯度相加。
        if compute is not None and self.scaling == 1.0 and lora_output.dtype == base_output.dtype:
            # 默认训练 alpha == rank。第二次 linear 反向只用其输入和权重，
            # 可复用刚生成的 delta；不要改写冻结投影的自定义 autograd 输出。
            return lora_output.add_(base_output)

        # LoRA delta 转回 base 输出 dtype 后再加回，保证外部模块看到的 dtype 不变。
        return base_output + lora_output.to(dtype=base_output.dtype) * self.scaling

    def lora_loss_components(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Expose factors to a streamed CE implementation, without building W+BA."""
        return self.weight, self.lora_a, self.lora_b, self.scaling


def iter_lora_parameter_bindings(model: nn.Module) -> Iterable[LoRAParameterBinding]:
    """Stable full-name bindings, including raw stacked-expert Parameters."""
    for module_name, module in model.named_modules():
        suffixes = ("lora_a", "lora_b") if isinstance(module, LoRALinear) else (
            "gate_up_lora_a", "gate_up_lora_b", "down_lora_a", "down_lora_b")
        for suffix in suffixes:
            parameter = module._parameters.get(suffix)
            if parameter is not None:
                yield LoRAParameterBinding(
                    name=f"{module_name}.{suffix}" if module_name else suffix,
                    parameter=parameter,
                    role=getattr(module, "adapter_role", "routed_expert"),
                    module_name=module_name,
                )
def iter_lora_module_names(model: nn.Module) -> tuple[str, ...]:
    # 返回所有 LoRA 投影模块的稳定路径，供 checkpoint、日志和参数分组使用。
    return tuple(name for name, module in model.named_modules() if isinstance(module, LoRALinear))


def iter_lora_parameters(model: nn.Module) -> Iterable[nn.Parameter]:
    # 只遍历 LoRA 可训练参数，不返回冻结的 base weight/bias。
    for binding in iter_lora_parameter_bindings(model):
        yield binding.parameter


def qwen_qkv_lora_parameter_count(model: nn.Module) -> int:
    # 统计 resident LoRA 参数元素数，用于 metrics 和显存/内存预算。
    return sum(parameter.numel() for parameter in iter_lora_parameters(model))


def attach_qwen_text_qkv_lora(
        model: nn.Module,
        *,
        rank: int = DEFAULT_QWEN36_QKV_LORA_RANK,
) -> QwenQkvLoRAAttachSummary:
    """给 Qwen 文本主干的非 MoE qkv 投影挂载 LoRA。

    目标模块：
      - full attention: self_attn.q_proj, self_attn.k_proj, self_attn.v_proj
      - linear attention: linear_attn.in_proj_qkv

    MoE、MLP、output projection、embedding、lm_head 和视觉模块不在这里代理。
    非主干模块由 resident trainable-module 路径直接训练。
    """

    # 先校验 rank，避免模型已经部分替换后才失败。
    if rank <= 0:
        raise ValueError("LoRA rank must be positive")

    # GuiVLAModel 中 Qwen 文本层路径固定为 qwen.model.language_model.layers。
    text_model = model.qwen.model.language_model

    # layers 是 Qwen decoder layer 列表。
    layers = text_model.layers

    # attached_module_names 收集成功挂载 LoRA 的完整模块路径。
    attached_module_names: list[str] = []

    # 按 decoder layer 原始顺序挂载 adapter，保持参数名和 resident bucket 排序稳定。
    for layer_index, layer in enumerate(layers):
        # full_attention 层暴露独立 q/k/v projection。
        if layer.layer_type == "full_attention":
            # self_attn 持有 q_proj/k_proj/v_proj 三个独立 Linear。
            self_attn = layer.self_attn

            # 三个输入投影都需要 LoRA，o_proj 保持冻结 base 参数。
            for projection_name in ("q_proj", "k_proj", "v_proj"):
                _replace_linear_with_lora(
                    self_attn,
                    projection_name,
                    full_name=(
                        f"qwen.model.language_model.layers.{layer_index}."
                        f"self_attn.{projection_name}"
                    ),
                    rank=rank,
                    attached_module_names=attached_module_names,
                )

            # full_attention 已处理完成，不再进入 linear_attention 分支。
            continue

        # linear_attention 层使用一个 packed qkv projection：in_proj_qkv。
        if layer.layer_type == "linear_attention":
            # linear_attn 持有打包后的 qkv 输入投影。
            linear_attn = layer.linear_attn

            _replace_linear_with_lora(
                linear_attn,
                "in_proj_qkv",
                full_name=f"qwen.model.language_model.layers.{layer_index}.linear_attn.in_proj_qkv",
                rank=rank,
                attached_module_names=attached_module_names,
            )

            # linear_attention 已处理完成，继续下一层。
            continue

        # 未识别 layer_type 无法确定 qkv 投影位置，禁止静默漏挂 LoRA。
        raise RuntimeError(f"Unsupported Qwen layer_type for LoRA attachment: {layer.layer_type}")

    # 没有任何目标模块说明模型结构不符合当前 LoRA 训练策略。
    if not attached_module_names:
        raise RuntimeError("No Qwen text qkv projections were found for LoRA attachment")

    # 返回挂载摘要，调用方会把它写入 metrics 和训练配置记录。
    return QwenQkvLoRAAttachSummary(
        rank=int(rank),
        module_names=tuple(attached_module_names),
        parameter_count=qwen_qkv_lora_parameter_count(model),
    )


def _replace_linear_with_lora(
        parent: nn.Module,
        attribute_name: str,
        *,
        full_name: str,
        rank: int,
        attached_module_names: list[str],
) -> None:
    # 目标属性必须是 nn.Linear，或者已经挂载过的 LoRALinear。
    projection = getattr(parent, attribute_name)

    # 已经是 LoRALinear 时，允许同 rank 重入，便于 resume 或测试重复调用。
    if isinstance(projection, LoRALinear):
        if projection.rank != rank:
            raise ValueError(f"{full_name} already has LoRA rank {projection.rank}, requested {rank}")
        # 同 rank 重入仍计入挂载摘要，保证摘要完整反映模型中的 LoRA 模块。
        attached_module_names.append(full_name)
        return

    # 目标不是 Linear 说明模型结构和预期 qkv 投影不一致。
    if not isinstance(projection, nn.Linear):
        raise TypeError(f"{full_name} must be nn.Linear before LoRA attachment")

    # 用 LoRALinear 替换原 projection；base weight/bias 参数对象会被原样复用。
    setattr(parent, attribute_name, LoRALinear(projection, rank=rank))

    # 记录成功替换的完整模块名。
    attached_module_names.append(full_name)


def _attach_projection(parent: nn.Module, attr: str, rank: int, role: str) -> LoRALinear:
    projection = getattr(parent, attr)
    if not isinstance(projection, (nn.Linear, LoRALinear)):
        raise TypeError(f"{type(parent).__name__}.{attr} must be a linear projection")
    # Small gates/tiny oracle models cannot benefit from an overcomplete rank.
    effective_rank = min(rank, projection.in_features, projection.out_features)
    if isinstance(projection, LoRALinear):
        if projection.rank != effective_rank or projection.adapter_role != role:
            raise ValueError(f"Existing {attr} adapter does not match requested recipe")
        return projection
    result = LoRALinear(projection, rank=effective_rank, role=role,
                        lora_dtype=projection.weight.dtype)
    setattr(parent, attr, result)
    return result


def _attach_expert_parameters(experts: nn.Module, rank: int) -> int:
    gate_up, down = experts.gate_up_proj, experts.down_proj
    if gate_up.ndim != 3 or down.ndim != 3 or gate_up.shape[0] != down.shape[0]:
        raise ValueError("Expert LoRA requires [experts, out, in] stacked matrices")
    effective_rank = min(rank, gate_up.shape[1], gate_up.shape[2], down.shape[1], down.shape[2])
    if hasattr(experts, "gate_up_lora_a"):
        if experts.expert_lora_rank != effective_rank:
            raise ValueError("Existing expert LoRA rank does not match recipe")
        return effective_rank
    for stem, weight in (("gate_up", gate_up), ("down", down)):
        count, out_dim, in_dim = weight.shape
        a = nn.Parameter(torch.empty(count, effective_rank, in_dim,
                                     device=weight.device, dtype=weight.dtype))
        b = nn.Parameter(torch.zeros(count, out_dim, effective_rank,
                                     device=weight.device, dtype=weight.dtype))
        if not a.is_meta:
            for expert_a in a.unbind(0):
                nn.init.kaiming_uniform_(expert_a, a=math.sqrt(5))
        experts.register_parameter(f"{stem}_lora_a", a)
        experts.register_parameter(f"{stem}_lora_b", b)
        weight.requires_grad_(False)
    experts.expert_lora_rank = effective_rank
    experts.expert_lora_scaling = 1.0  # alpha == rank, matching the initial recipe
    experts.adapter_role = "routed_expert"
    return effective_rank


def attach_qwen_lora(model: nn.Module, recipe: LoRARecipe | None = None,
                     *, include_output_head: bool = True, include_visual: bool = False) -> LoRAAttachSummary:
    """Adapt attention/FFN and optionally the legacy LoRA output head.

    The legacy qkv-only function remains available for old artifacts/tests. New
    training and inference must call this function with the artifact's recipe.
    """
    recipe = recipe or LoRARecipe()
    layers = model.qwen.model.language_model.layers
    ranks: dict[str, int] = {}
    for index, layer in enumerate(layers):
        prefix = f"qwen.model.language_model.layers.{index}"
        if layer.layer_type == "full_attention":
            attention, name = layer.self_attn, "self_attn"
            projections = ("q_proj", "k_proj", "v_proj", "o_proj")
        elif layer.layer_type == "linear_attention":
            attention, name = layer.linear_attn, "linear_attn"
            projections = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
        else:
            raise ValueError(f"Unsupported attention kind: {layer.layer_type}")
        for attr in projections:
            if not hasattr(attention, attr):
                continue
            projection = _attach_projection(attention, attr, recipe.attention_rank, "attention")
            ranks[f"{prefix}.{name}.{attr}"] = projection.rank
        mlp = layer.mlp
        if hasattr(mlp, "experts"):
            ranks[f"{prefix}.mlp.experts"] = _attach_expert_parameters(mlp.experts, recipe.expert_rank)
            dense, dense_name, rank, role = mlp.shared_expert, "mlp.shared_expert", recipe.shared_mlp_rank, "shared_mlp"
        else:
            dense, dense_name, rank, role = mlp, "mlp", recipe.dense_mlp_rank, "dense_mlp"
        for attr in ("gate_proj", "up_proj", "down_proj"):
            if hasattr(dense, attr):
                projection = _attach_projection(dense, attr, rank, role)
                ranks[f"{prefix}.{dense_name}.{attr}"] = projection.rank
    if include_visual:
        visual = model.qwen.model.visual
        # Freeze patch embedding, positions, norms and every base bias as well.
        for name, parameter in visual.named_parameters():
            if not name.endswith((".lora_a", ".lora_b")):
                parameter.requires_grad_(False)
        for index, block in enumerate(visual.blocks):
            for owner, attrs, rank, role in (
                ("attn", ("qkv", "proj"), recipe.attention_rank, "vision_attention"),
                ("mlp", ("linear_fc1", "linear_fc2"), recipe.dense_mlp_rank, "vision_mlp"),
            ):
                for attr in attrs:
                    layer = _attach_projection(getattr(block, owner), attr, rank, role)
                    ranks[f"qwen.model.visual.blocks.{index}.{owner}.{attr}"] = layer.rank
        for attr in ("linear_fc1", "linear_fc2"):
            layer = _attach_projection(visual.merger, attr, recipe.dense_mlp_rank, "vision_merger")
            ranks[f"qwen.model.visual.merger.{attr}"] = layer.rank
        visual.uses_visual_lora = True
    if include_output_head:
        if not hasattr(model.qwen, "lm_head"):
            raise ValueError("The backbone adapter must expose qwen.lm_head")
        head = _attach_projection(model.qwen, "lm_head", recipe.head_rank, "lm_head")
        ranks["qwen.lm_head"] = head.rank
    elif isinstance(getattr(model.qwen, "lm_head", None), LoRALinear):
        raise ValueError("Existing output-head LoRA cannot be silently excluded")
    summary = LoRAAttachSummary(recipe, tuple(ranks), sum(p.numel() for p in iter_lora_parameters(model)), ranks)
    # This manifest is structural metadata, not a second registration of Parameters.
    model.lora_manifest = summary.to_dict()
    return summary


def configure_gui_training_modules(model: nn.Module, recipe: LoRARecipe | None = None,
                                   *, base_vocab_size: int | None = None,
                                   output_head_kind: str | None = None) -> LoRAAttachSummary:
    from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID
    from guipilot.models.trainable_embeddings import PartitionedEmbedding, PartitionedOutputHead
    from guipilot.action_representation import NATIVE_TEXT_V1

    embedding = model.qwen.get_input_embeddings()
    if getattr(model.config,'action_representation',None)==NATIVE_TEXT_V1:
        head=model.qwen.lm_head
        if (isinstance(embedding,PartitionedEmbedding) or isinstance(head,(PartitionedOutputHead,LoRALinear))
                or tuple(embedding.weight.shape)!=tuple(head.weight.shape)
                or embedding.weight.shape[0]!=model.config.final_vocab_size):
            raise ValueError('Native text cannot reuse added GUI vocabulary rows or an adapted output head')
        embedding.requires_grad_(False)
        head.requires_grad_(False)
        head.native_frozen_vocab=True
        visual = model.qwen.model.visual
        return attach_qwen_lora(model, recipe, include_output_head=False,
                                include_visual=getattr(model.config, "native_vision_lora", True)
                                and hasattr(visual, "blocks") and hasattr(visual, "merger"))
    boundary = base_vocab_size if base_vocab_size is not None else getattr(
        model.config, "gui_base_vocab_size", GUI_BASE_TOKEN_ID)
    kind = output_head_kind if output_head_kind is not None else getattr(
        model.config, "output_head_kind", "partitioned")
    if kind not in ("partitioned", "lora"):
        raise ValueError(f"Unsupported output head kind: {kind}")
    head = model.qwen.lm_head
    if ((kind == "partitioned" and isinstance(head, LoRALinear))
            or (kind == "lora" and isinstance(head, PartitionedOutputHead))):
        raise ValueError("Output head kind change requires an explicit model/optimizer migration")
    if not isinstance(embedding, PartitionedEmbedding):
        embedding = PartitionedEmbedding.from_embedding(embedding, base_vocab_size=boundary)
        model.qwen.set_input_embeddings(embedding)
    elif embedding.base_vocab_size != boundary:
        raise ValueError("Input vocabulary boundary does not match saved partition")
    if kind == "partitioned":
        if not isinstance(head, PartitionedOutputHead):
            head = PartitionedOutputHead.from_linear(head, base_vocab_size=boundary)
            if head.trainable_rows.shape != embedding.trainable_rows.shape:
                raise ValueError("Input/output vocabulary partitions do not match")
            if not head.trainable_rows.is_meta and not embedding.trainable_rows.is_meta:
                head.initialize_trainable_rows_from_input(embedding.trainable_rows)
            model.qwen.lm_head = head
        elif head.base_vocab_size != boundary:
            raise ValueError("Output vocabulary boundary does not match saved partition")
        if head.trainable_rows.shape != embedding.trainable_rows.shape:
            raise ValueError("Input/output vocabulary partitions do not match")
    return attach_qwen_lora(model, recipe, include_output_head=kind == "lora")
