# quant 包对外导出 routed expert QAT 相关配置和 fake quant 工具。
from guipilot.quant.qat import (
  QAT_TARGET_NAME_FRAGMENTS,
  QATMaterializationSummary,
  QATParameterSummary,
  W4A16QATConfig,
  fake_quantize_routed_expert_parameters_inplace_,
  fake_quantize_w4a16_inplace_,
  fake_quantize_w4a16_ste,
  is_routed_expert_qat_parameter,
  summarize_qat_parameters,
)

__all__ = [
  "QAT_TARGET_NAME_FRAGMENTS",
  "QATMaterializationSummary",
  "QATParameterSummary",
  "W4A16QATConfig",
  "fake_quantize_routed_expert_parameters_inplace_",
  "fake_quantize_w4a16_inplace_",
  "fake_quantize_w4a16_ste",
  "is_routed_expert_qat_parameter",
  "summarize_qat_parameters",
]
