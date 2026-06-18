from __future__ import annotations

from dataclasses import dataclass
import re

from torch import nn

from guipilot.training.schedule import LayerWindow


LAYER_PARAM_RE = re.compile(r"(?:^|\.)model\.language_model\.layers\.(\d+)\.")


@dataclass(frozen=True, slots=True)
class TrainabilitySummary:
  # total_params 是模型所有参数元素数，用于和可训练参数占比对照。
  total_params: int
  # trainable_params 是本窗口实际 requires_grad=True 的参数元素数。
  trainable_params: int
  # backbone_params 是 Qwen 主干 language_model.layers.* 参数元素数。
  backbone_params: int
  # trainable_backbone_params 是当前窗口内参与训练的主干参数元素数。
  trainable_backbone_params: int
  # non_backbone_params 是 embedding、lm_head、视觉塔等非主干参数元素数。
  non_backbone_params: int
  # trainable_non_backbone_params 是本 step 是否训练非主干参数的统计结果。
  trainable_non_backbone_params: int
  # trainable_layer_indices 保存当前窗口允许训练的主干 layer 下标。
  trainable_layer_indices: tuple[int, ...]


def parameter_layer_index(name: str) -> int | None:
  # 正则只匹配 Qwen 主干 layer 参数名，非主干参数返回 None。
  match = LAYER_PARAM_RE.search(name)
  # 没有匹配说明该参数不属于 model.language_model.layers.N。
  if match is None:
    # None 会被上层逻辑解释为非主干参数。
    return None
  # 第一个捕获组是 layer 下标字符串，转换成 int 便于窗口集合判断。
  return int(match.group(1))


def is_main_backbone_parameter(name: str) -> bool:
  # 主干参数的判定统一依赖 parameter_layer_index，避免正则规则分裂。
  return parameter_layer_index(name) is not None


def set_trainability_for_layer_window(
  model: nn.Module,
  window: LayerWindow,
  *,
  train_non_backbone: bool = True,
) -> TrainabilitySummary:
  # trainable_layers 是当前窗口允许打开梯度的主干 layer 集合。
  trainable_layers = set(window.layer_indices)

  # total_params 累计全模型参数元素数。
  total_params = 0
  # trainable_params 累计本窗口真正参与 optimizer 更新的元素数。
  trainable_params = 0
  # backbone_params 累计 Qwen 主干层参数元素数。
  backbone_params = 0
  # trainable_backbone_params 累计当前窗口内的主干可训练参数元素数。
  trainable_backbone_params = 0
  # non_backbone_params 累计非主干参数元素数。
  non_backbone_params = 0
  # trainable_non_backbone_params 累计非主干可训练参数元素数。
  trainable_non_backbone_params = 0

  # 遍历模型参数并按是否属于主干 layer 进行 requires_grad 设置。
  for name, parameter in model.named_parameters():
    # count 是当前参数张量的元素数量，用于统计而不是显存字节估算。
    count = parameter.numel()
    # 全模型参数总数始终累计，作为窗口统计的分母。
    total_params += count
    # layer_index 为 None 时表示 embedding/visual/lm_head 等非主干参数。
    layer_index = parameter_layer_index(name)
    # 非主干参数由 train_non_backbone 统一控制是否参与训练。
    if layer_index is None:
      # 根据外部策略打开或关闭非主干梯度。
      parameter.requires_grad = train_non_backbone
      # 非主干参数总量始终累计，便于日志拆分主干和非主干。
      non_backbone_params += count
      # 只有 requires_grad=True 时才计入当前窗口可训练非主干参数。
      if parameter.requires_grad:
        # 记录非主干可训练参数量，帮助评估 embedding/visual/lm_head 的训练成本。
        trainable_non_backbone_params += count
        # 总可训练参数也要包含非主干部分。
        trainable_params += count
      # 非主干参数处理完毕，跳过后续主干窗口判断。
      continue

    # 主干参数只有所属 layer 落在当前窗口内才参与梯度更新。
    is_trainable = layer_index in trainable_layers
    # 直接回写 requires_grad，确保 autograd 只为窗口层保留梯度。
    parameter.requires_grad = is_trainable
    # 主干参数总量累计，用于窗口覆盖率和内存预算估算。
    backbone_params += count
    # 当前 layer 属于窗口时，累计主干可训练参数和总可训练参数。
    if is_trainable:
      # 记录窗口内主干参数量，用于显示一次窗口训练覆盖多少参数。
      trainable_backbone_params += count
      # 总可训练参数也要包含当前主干层参数。
      trainable_params += count

  # 返回不可变统计对象，供 optimizer 构造和测试断言使用。
  return TrainabilitySummary(
    total_params=total_params,
    trainable_params=trainable_params,
    backbone_params=backbone_params,
    trainable_backbone_params=trainable_backbone_params,
    non_backbone_params=non_backbone_params,
    trainable_non_backbone_params=trainable_non_backbone_params,
    trainable_layer_indices=window.layer_indices,
  )
