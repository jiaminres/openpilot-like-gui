from __future__ import annotations

# dataclass 用于把 Qwen 权重命名规则固定成不可变配置。
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class QwenWeightNameMapping:
    """Qwen 外部权重名与项目本地模型参数名之间的映射规则。"""

    # model_prefix 是 GuiVLAModel 包装后 Qwen 子模块在 model.named_parameters() 中的前缀。
    model_prefix: str = "qwen."

    # qwen_visual_resident_prefix 是 resident state 中 Qwen 原生视觉塔的局部前缀。
    qwen_visual_resident_prefix: str = "qwen_visual."

    # qwen_visual_external_prefix 是外部/base Qwen safetensors 中视觉塔的参数前缀。
    qwen_visual_external_prefix: str = "model.visual."

    def model_parameter_name(self, external_name: str) -> str:
        # external_name 来自 base Qwen safetensors，例如 model.language_model.layers.0.*。
        external_name = str(external_name)

        # 本地 GuiVLAModel 在参数名前额外包一层 qwen.。
        return f"{self.model_prefix}{external_name}" if self.model_prefix else external_name

    def external_name_from_model_parameter(self, model_name: str) -> str:
        # model_name 来自 GuiVLAModel.named_parameters() 或 CPU master store。
        model_name = str(model_name)

        # 如果带 qwen. 前缀，则剥离后恢复为 base Qwen safetensors 名。
        if self.model_prefix and model_name.startswith(self.model_prefix):
            return model_name[len(self.model_prefix):]

        # 没有前缀时视为已经是外部名，便于测试和独立 Qwen 模块复用。
        return model_name

    def resident_qwen_visual_name_to_model_parameter(self, resident_name: str) -> str | None:
        # resident_name 来自 gui_resident_modules.safetensors，例如 qwen_visual.patch_embed.proj.weight。
        resident_name = str(resident_name)

        # 只处理 Qwen 原生视觉塔 resident 参数，memory_encoder/memory_bridge 返回 None。
        if not resident_name.startswith(self.qwen_visual_resident_prefix):
            return None

        # local_suffix 是 qwen_visual. 后的视觉塔内部参数名。
        local_suffix = resident_name[len(self.qwen_visual_resident_prefix):]

        # 外部视觉塔参数位于 model.visual.*。
        external_name = f"{self.qwen_visual_external_prefix}{local_suffix}"

        # 再映射到 GuiVLAModel 参数名 qwen.model.visual.*。
        return self.model_parameter_name(external_name)


# 默认命名映射保持当前项目约定：base Qwen 名 + qwen. 包装前缀。
DEFAULT_QWEN_WEIGHT_NAME_MAPPING = QwenWeightNameMapping()
