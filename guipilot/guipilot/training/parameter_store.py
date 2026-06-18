from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

import torch
from torch import nn

from guipilot.training.layers import parameter_layer_index


@dataclass(frozen=True, slots=True)
class ParameterSpec:
  # name 是参数在 model.named_parameters() 中的完整路径。
  name: str
  # shape 保存原始参数形状，例如 [hidden, hidden] 或 [vocab, hidden]。
  shape: tuple[int, ...]
  # dtype 是 CPU master 副本保存时使用的数据类型。
  dtype: torch.dtype
  # numel 是参数元素数量，用于内存预算和统计。
  numel: int
  # layer_index 为主干 layer 下标；None 表示 embedding/visual/lm_head 等非主干参数。
  layer_index: int | None
  # pinned 标记该 CPU master 张量是否已经是 pinned memory。
  pinned: bool

  @property
  def is_backbone(self) -> bool:
    # 主干参数一定有 layer_index，非主干参数的 layer_index 为 None。
    return self.layer_index is not None


@dataclass(frozen=True, slots=True)
class ParameterStoreSummary:
  # total_params 是 store 内所有参数元素数。
  total_params: int
  # backbone_params 是 Qwen 主干 layer 参数元素数。
  backbone_params: int
  # non_backbone_params 是非主干参数元素数。
  non_backbone_params: int
  # pinned_params 是已经放入 pinned memory 的参数元素数。
  pinned_params: int
  # tensor_count 是 store 管理的参数张量数量。
  tensor_count: int


@dataclass(frozen=True, slots=True)
class ParameterPinningPlan:
  # names 是计划尝试保持或转换为 pinned 的参数名。
  names: tuple[str, ...]
  # pinned_bytes 是本计划预计新增或占用的 pinned 参数字节数。
  pinned_bytes: int
  # skipped_names 是因为预算不足而保留 pageable 的参数名。
  skipped_names: tuple[str, ...]
  # skipped_bytes 是 skipped_names 对应的参数字节总量。
  skipped_bytes: int


class CpuMasterParameterStore:
  """保存窗口训练所需的 CPU master 参数镜像。"""

  def __init__(self, tensors: dict[str, torch.Tensor], specs: dict[str, ParameterSpec]):
    # _tensors 持有真正的 CPU 参数张量，可能是 pinned 或 pageable。
    self._tensors = tensors
    # _specs 持有每个参数的形状、层号和 pinned 状态。
    self._specs = specs

  @classmethod
  def from_model(
    cls,
    model: nn.Module,
    *,
    dtype: torch.dtype = torch.bfloat16,
    pin_backbone_layers: int = 0,
    names: Iterable[str] | None = None,
  ) -> "CpuMasterParameterStore":
    # tensors 累积从模型参数复制出的 CPU master 张量。
    tensors: dict[str, torch.Tensor] = {}
    # specs 累积每个 CPU master 张量对应的元数据。
    specs: dict[str, ParameterSpec] = {}
    # selected_names 为 None 时加载全部参数；否则只加载指定参数集合。
    selected_names = None if names is None else set(names)

    # 遍历模型当前所有参数，按 names 过滤后复制到 CPU master。
    for name, parameter in model.named_parameters():
      # 指定 names 时，不在集合里的参数不进入本 store。
      if selected_names is not None and name not in selected_names:
        # 跳过未选参数，保持 subset store 只管理调用方要求的张量。
        continue
      # layer_index 用于识别该参数是否属于 Qwen 主干 layer。
      layer_index = parameter_layer_index(name)
      # 早期接口按 layer 下标前缀决定是否 pin 主干参数。
      should_pin = layer_index is not None and layer_index < pin_backbone_layers
      # tensor: parameter.shape -> CPU dtype 副本，clone 确保脱离模型参数存储。
      tensor = parameter.detach().to(device="cpu", dtype=dtype).clone()
      # pinned 先记录为 False，只有 pin_memory 成功后才置 True。
      pinned = False
      # 当前参数被计划 pin 时，尝试转换成 pinned memory。
      if should_pin:
        # pin_memory 可能因系统锁页预算不足失败，旧接口允许保持 pageable。
        try:
          # tensor 变为 pinned CPU tensor，提升后续 non_blocking H2D 吞吐。
          tensor = tensor.pin_memory()
          # 用实际 is_pinned 结果记录，而不是假设 pin_memory 一定成功。
          pinned = tensor.is_pinned()
        # pinned 分配失败时保留 pageable CPU tensor。
        except RuntimeError:
          # 旧测试路径保持容错，不在这里中断训练。
          pinned = False
      # 保存 CPU master 张量。
      tensors[name] = tensor
      # 保存参数规格，供加载、同步和预算估算使用。
      specs[name] = ParameterSpec(
        name=name,
        shape=tuple(parameter.shape),
        dtype=dtype,
        numel=parameter.numel(),
        layer_index=layer_index,
        pinned=pinned,
      )

    # 如果调用方指定了 names，必须确认所有名字都在模型中找到。
    if selected_names is not None:
      # missing 是请求但没有复制出的参数名集合。
      missing = selected_names - set(tensors)
      # 有缺失参数时说明调用方的参数名和模型结构不匹配。
      if missing:
        # 直接失败，避免 store 静默缺少后续训练需要的参数。
        raise KeyError(f"Model is missing selected parameters: {sorted(missing)}")
    # 返回持有 CPU master 张量和元数据的 store。
    return cls(tensors, specs)

  @property
  def names(self) -> tuple[str, ...]:
    # names 按 dict 插入顺序返回，保持与模型参数遍历顺序一致。
    return tuple(self._tensors.keys())

  def subset(self, names: Iterable[str]) -> "CpuMasterParameterStore":
    # selected 固定调用方请求的参数名顺序。
    selected = tuple(names)
    # missing 检查请求参数是否都存在于当前 store。
    missing = [name for name in selected if name not in self._tensors]
    # 任何缺失都说明调用方窗口和 store 覆盖范围不一致。
    if missing:
      # 直接失败，避免返回不完整 subset。
      raise KeyError(f"Parameter store missing tensors: {missing}")
    # 构造只共享指定张量引用和 spec 的子 store。
    return CpuMasterParameterStore(
      {name: self._tensors[name] for name in selected},
      {name: self._specs[name] for name in selected},
    )

  def tensor(self, name: str) -> torch.Tensor:
    # 返回指定参数的 CPU master 张量，调用方可用于 H2D 或 CPU optimizer。
    return self._tensors[name]

  def spec(self, name: str) -> ParameterSpec:
    # 返回指定参数的元数据，供预算、形状校验和调度使用。
    return self._specs[name]

  def names_for_layers(self, layer_indices: Iterable[int]) -> tuple[str, ...]:
    # layers 是调用方要 materialize 或同步的主干 layer 集合。
    layers = set(layer_indices)
    # 只返回 layer_index 落在集合内的参数名，非主干参数不会被选中。
    return tuple(name for name, spec in self._specs.items() if spec.layer_index in layers)

  def summary(self) -> ParameterStoreSummary:
    # total 统计 store 中所有参数元素数。
    total = sum(spec.numel for spec in self._specs.values())
    # backbone 统计所有主干 layer 参数元素数。
    backbone = sum(spec.numel for spec in self._specs.values() if spec.is_backbone)
    # pinned 统计已经位于 pinned memory 的参数元素数。
    pinned = sum(spec.numel for spec in self._specs.values() if spec.pinned)
    # 返回紧凑摘要，用于日志和资源估算。
    return ParameterStoreSummary(
      total_params=total,
      backbone_params=backbone,
      non_backbone_params=total - backbone,
      pinned_params=pinned,
      tensor_count=len(self._specs),
    )

  def plan_pinning_by_budget(
    self,
    budget_bytes: int,
    *,
    preferred_layer_indices: Iterable[int] | None = None,
  ) -> ParameterPinningPlan:
    # budget_bytes 不能为负，否则预算比较没有物理意义。
    if budget_bytes < 0:
      # 负预算是调用方配置错误，不能解释为 0。
      raise ValueError("budget_bytes cannot be negative")
    # selected 记录预算内可以 pin 或已 pinned 的参数名。
    selected: list[str] = []
    # skipped 记录预算不足时被保留为 pageable 的参数名。
    skipped: list[str] = []
    # used 只累计本计划新增选择的 pageable 参数字节。
    used = 0
    # skipped_bytes 累计因为预算不足跳过的参数字节。
    skipped_bytes = 0
    # 按偏好的 layer 顺序遍历参数，优先 pin 当前窗口附近参数。
    for name in _pinning_order(self._specs, preferred_layer_indices=preferred_layer_indices):
      # tensor 是当前参数的 CPU master 张量。
      tensor = self._tensors[name]
      # spec 保存 pinned 状态和层归属。
      spec = self._specs[name]
      # tensor_bytes 是该参数需要的 pinned/pageable CPU 字节数。
      tensor_bytes = tensor.numel() * tensor.element_size()
      # 已经 pinned 的参数直接纳入 selected，不再消耗新增预算。
      if spec.pinned:
        # 保留已 pinned 参数可以让 plan 反映最终 pinned 集合。
        selected.append(name)
        # 继续处理后续参数。
        continue
      # 当前参数放入预算后不超限时，加入 selected。
      if used + tensor_bytes <= budget_bytes:
        # 标记该参数计划 pin。
        selected.append(name)
        # 累计新增 pinned 参数预算。
        used += tensor_bytes
      # 预算不足时，当前参数保留 pageable。
      else:
        # 记录跳过参数，便于日志显示 pinned 覆盖缺口。
        skipped.append(name)
        # 累计跳过字节数。
        skipped_bytes += tensor_bytes
    # 返回 pinning 计划，真正 pin 操作由 pin_by_plan 执行。
    return ParameterPinningPlan(
      names=tuple(selected),
      pinned_bytes=used,
      skipped_names=tuple(skipped),
      skipped_bytes=skipped_bytes,
    )

  def pin_by_plan(self, plan: ParameterPinningPlan) -> ParameterPinningPlan:
    # pinned_bytes 只统计本次实际从 pageable 转为 pinned 的新增字节。
    pinned_bytes = 0
    # 按计划逐个参数执行 pin_memory。
    for name in plan.names:
      # 计划中的参数必须存在于当前 store。
      if name not in self._tensors:
        # 缺失参数说明 plan 和 store 不匹配。
        raise KeyError(f"Parameter store missing tensor {name}")
      # 取出当前 CPU master 张量。
      tensor = self._tensors[name]
      # pin_memory 只能作用在 CPU tensor 上。
      if tensor.device.type != "cpu":
        # 非 CPU 张量进入 host 参数 store 是严重状态错误。
        raise RuntimeError(f"Cannot pin non-CPU tensor {name}")
      # 已经 pinned 的张量不重复 pin。
      if not tensor.is_pinned():
        # 将 pageable CPU tensor 转换为 pinned CPU tensor。
        tensor = tensor.pin_memory()
        # 再次检查实际结果，避免 silent failure。
        if not tensor.is_pinned():
          # 不能得到 pinned tensor 时，生产训练不应继续。
          raise RuntimeError(f"Failed to pin parameter tensor {name}")
        # 用 pinned tensor 替换 store 内原引用。
        self._tensors[name] = tensor
      # spec 仍标记为未 pinned 时，说明本次是新增 pinned 覆盖。
      if not self._specs[name].pinned:
        # 累计新增 pinned 字节，用于实际执行结果汇报。
        pinned_bytes += tensor.numel() * tensor.element_size()
        # 用 replace 更新 frozen spec 的 pinned 状态。
        self._specs[name] = replace(self._specs[name], pinned=True)
    # 返回实际 pinning 结果，保留原计划的 skipped 信息。
    return ParameterPinningPlan(
      names=plan.names,
      pinned_bytes=pinned_bytes,
      skipped_names=plan.skipped_names,
      skipped_bytes=plan.skipped_bytes,
    )

  def load_to_model(
    self,
    model: nn.Module,
    names: Iterable[str],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    non_blocking: bool = True,
    allow_first_dim_padding: bool = False,
  ) -> None:
    # params 快照把模型参数名映射到 Parameter 对象。
    params = dict(model.named_parameters())
    # 逐个加载请求参数名对应的 CPU master 张量。
    for name in names:
      # 模型必须存在目标参数，否则无法 materialize。
      if name not in params:
        # 参数名不匹配直接失败，避免写错模块。
        raise KeyError(f"Model has no parameter named {name}")
      # target 是模型内当前参数，可能是真实 tensor 或 meta tensor。
      target = params[name]
      # source 是 CPU master 中保存的参数张量。
      source = self._tensors[name]
      # target_device 优先使用调用方指定设备，否则沿用模型参数设备。
      target_device = device if device is not None else target.device
      # target_dtype 优先使用调用方指定 dtype；meta 参数没有真实 dtype 存储时用 source dtype。
      target_dtype = dtype if dtype is not None else (source.dtype if target.is_meta else target.dtype)
      # 参数加载不需要 autograd 记录，避免污染训练图。
      with torch.no_grad():
        # meta 参数没有真实存储，必须替换成新 Parameter。
        if target.is_meta:
          # loaded: source.shape -> target.shape，必要时允许第一维 padding。
          loaded = _prepare_loaded_tensor(
            source,
            target=target,
            device=target_device,
            dtype=target_dtype,
            non_blocking=non_blocking,
            allow_first_dim_padding=allow_first_dim_padding,
          )
          # 用真实 tensor 替换 meta Parameter，同时保留 requires_grad。
          _replace_parameter(model, name, loaded, requires_grad=target.requires_grad)
        # 形状、设备和 dtype 都匹配时，可以直接 copy_ 到现有参数存储。
        elif (
          tuple(source.shape) == tuple(target.shape)
          and torch.device(target_device) == target.device
          and target_dtype == target.dtype
        ):
          # copy_: source.shape -> target.shape，同形状原地更新参数值。
          target.copy_(source, non_blocking=non_blocking)
        # 设备、dtype 或形状不匹配时，构造新 tensor 后替换 target.data。
        else:
          # loaded: source.shape -> target.shape，按目标设备和 dtype 准备。
          loaded = _prepare_loaded_tensor(
            source,
            target=target,
            device=target_device,
            dtype=target_dtype,
            non_blocking=non_blocking,
            allow_first_dim_padding=allow_first_dim_padding,
          )
          # 替换 data 保持 Parameter 对象身份，兼容已有模块引用。
          target.data = loaded

  def sync_from_model(
    self,
    model: nn.Module,
    names: Iterable[str],
    *,
    non_blocking: bool = True,
  ) -> None:
    # params 快照把模型参数名映射到当前 Parameter。
    params = dict(model.named_parameters())
    # 逐个参数把模型端最新值同步回 CPU master。
    for name in names:
      # 模型必须存在该参数，才能从设备端同步。
      if name not in params:
        # 参数名缺失说明窗口或模型结构不一致。
        raise KeyError(f"Model has no parameter named {name}")
      # source 是模型端参数的无梯度视图。
      source = params[name].detach()
      # destination 是 CPU master 中对应张量，可能是 pinned 或 pageable。
      destination = self._tensors[name]
      # copied: source.shape -> destination.shape，迁移到 CPU 并转换成 master dtype。
      copied = source.to(device="cpu", dtype=destination.dtype, non_blocking=non_blocking)
      # destination 原地接收最新参数值，保持 pinned/pageable 存储属性不变。
      destination.copy_(copied)

  def evict_from_model(
    self,
    model: nn.Module,
    names: Iterable[str],
    *,
    allow_first_dim_padding: bool = False,
  ) -> None:
    """用 meta 参数替换已 materialize 的模型参数。"""
    # params 快照用于按名称定位模型内 Parameter。
    params = dict(model.named_parameters())
    # 逐个参数执行 evict，释放真实 CPU/GPU 存储。
    for name in names:
      # store 必须知道该参数的原始形状和 dtype。
      if name not in self._specs:
        # store 缺失说明调用方请求了未管理的参数。
        raise KeyError(f"Parameter store has no tensor named {name}")
      # 模型中也必须存在该参数，才能替换为 meta。
      if name not in params:
        # 模型缺失说明结构或参数名已变化。
        raise KeyError(f"Model has no parameter named {name}")

      # target 是当前模型参数，可能已经是 meta 或真实 tensor。
      target = params[name]
      # spec 是 CPU master 中保存的目标参数元数据。
      spec = self._specs[name]
      # target_shape 保存模型当前形状，用于和 store 形状比较。
      target_shape = tuple(target.shape)
      # 形状必须匹配；允许 padding 时只允许第一维从 store 扩大到 model。
      if target_shape != spec.shape and not (allow_first_dim_padding and _can_pad_first_dim(spec.shape, target_shape)):
        # 形状不兼容时不能替换，否则下一次 load 无法恢复正确参数。
        raise ValueError(f"Shape mismatch for {name}: model={tuple(target.shape)} store={spec.shape}")

      # meta tensor dtype 保持当前模型 dtype；若 target 已是 meta，则回退到 spec dtype。
      dtype = target.dtype if not target.is_meta else spec.dtype
      # meta_tensor: target_shape，无真实存储，只保留形状和 dtype。
      meta_tensor = torch.empty(target_shape, device="meta", dtype=dtype)
      # 用 meta Parameter 替换真实 Parameter，同时保留 requires_grad 状态。
      _replace_parameter(model, name, meta_tensor, requires_grad=target.requires_grad)

  def state_dict(self) -> dict[str, torch.Tensor]:
    # 返回 CPU master 张量克隆，防止调用方修改内部存储。
    return {name: tensor.clone() for name, tensor in self._tensors.items()}

  def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
    # missing 是当前 store 需要但 state 中没有的参数名。
    missing = set(self._tensors) - set(state)
    # unexpected 是 state 中多出来但当前 store 不管理的参数名。
    unexpected = set(state) - set(self._tensors)
    # checkpoint 参数集合必须和当前 store 完全一致。
    if missing or unexpected:
      # 集合不一致时不能部分加载，避免 CPU master 状态错位。
      raise ValueError(f"Parameter store state mismatch: missing={sorted(missing)} unexpected={sorted(unexpected)}")
    # 逐个参数把 checkpoint 张量复制到当前 CPU master。
    for name, tensor in state.items():
      # tensor: checkpoint dtype/device -> 当前 master dtype/device，同形状 copy_。
      self._tensors[name].copy_(tensor.to(dtype=self._tensors[name].dtype))


def _replace_parameter(model: nn.Module, name: str, tensor: torch.Tensor, *, requires_grad: bool) -> None:
  # module 从根模型开始，逐段走到直接持有目标参数的子模块。
  module = model
  # 带点号的参数名需要先拆分模块路径和直接参数名。
  if "." in name:
    # module_path 是父模块路径，parameter_name 是最终参数字段名。
    module_path, parameter_name = name.rsplit(".", 1)
    # 逐级 getattr 走到父模块。
    for part in module_path.split("."):
      # 更新 module 指向下一层子模块。
      module = getattr(module, part)
  # 没有点号时，参数直接挂在根模型上。
  else:
    # 根模块直接持有该参数名。
    parameter_name = name
  # 目标字段必须是该模块的直接 parameter，不能误替换普通属性。
  if parameter_name not in module._parameters:
    # 直接失败，避免 setattr 把非参数字段变成 Parameter。
    raise KeyError(f"{name} is not a direct parameter of {module.__class__.__name__}")
  # 用新的 Parameter 替换旧参数，并保留调用方指定的 requires_grad。
  setattr(module, parameter_name, nn.Parameter(tensor, requires_grad=requires_grad))


def _prepare_loaded_tensor(
  source: torch.Tensor,
  *,
  target: torch.Tensor,
  device: torch.device | str,
  dtype: torch.dtype,
  non_blocking: bool,
  allow_first_dim_padding: bool,
) -> torch.Tensor:
  # target_shape 是模型参数期望形状。
  target_shape = tuple(target.shape)
  # source_shape 是 CPU master 当前保存形状。
  source_shape = tuple(source.shape)
  # loaded: source_shape，迁移到目标 device/dtype，可能仍共享 source 存储。
  loaded = source.to(device=device, dtype=dtype, non_blocking=non_blocking)
  # 形状完全一致时不需要 padding。
  if source_shape == target_shape:
    # 如果 to 没发生拷贝，clone 避免模型参数和 CPU master 共享同一存储。
    if loaded.device == source.device and loaded.data_ptr() == source.data_ptr():
      # clone: source_shape -> source_shape，断开存储共享。
      return loaded.clone()
    # 已经发生设备或 dtype 转换时，loaded 是独立目标张量。
    return loaded
  # 形状不一致时，只有显式允许第一维 padding 才能继续。
  if not allow_first_dim_padding or not _can_pad_first_dim(source_shape, target_shape):
    # 不兼容形状不能静默截断或广播。
    raise ValueError(f"Shape mismatch: source={source_shape} target={target_shape}")

  # padded: target_shape，用 0 填充扩大的第一维。
  padded = torch.zeros(target_shape, device=device, dtype=dtype)
  # row_count 是 source 第一维长度，决定写回 padded 的有效行数。
  row_count = source_shape[0]
  # padded[:row_count]: source_shape，复制原始参数到目标前缀区域。
  padded[:row_count].copy_(loaded)
  # 返回带 padding 的目标形状张量。
  return padded


def _can_pad_first_dim(source_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> bool:
  # 只有维度数相同、第一维可扩展且后续维度完全一致时才允许 padding。
  return (
    len(source_shape) == len(target_shape)
    and len(source_shape) > 0
    and source_shape[0] <= target_shape[0]
    and source_shape[1:] == target_shape[1:]
  )


def _pinning_order(
  specs: dict[str, ParameterSpec],
  *,
  preferred_layer_indices: Iterable[int] | None = None,
) -> tuple[str, ...]:
  # preferred_rank 把优先 layer 映射到排序名次。
  preferred_rank = (
    {}
    if preferred_layer_indices is None
    else {int(layer_index): rank for rank, layer_index in enumerate(preferred_layer_indices)}
  )
  # 按 group、rank、name 排序，优先当前窗口层，再其他主干层，最后非主干。
  return tuple(
    sorted(
      specs,
      key=lambda name: (
        _pinning_layer_group(specs[name], preferred_rank),
        _pinning_layer_rank(specs[name], preferred_rank),
        name,
      ),
    )
  )


def _pinning_layer_group(spec: ParameterSpec, preferred_rank: dict[int, int]) -> int:
  # 非主干参数放在最后 pin，避免挤占主干 H2D 热路径预算。
  if spec.layer_index is None:
    # group=2 表示最低优先级。
    return 2
  # 当前窗口或用户偏好的 layer 放在最高优先级。
  if int(spec.layer_index) in preferred_rank:
    # group=0 表示优先 pin。
    return 0
  # 其他主干 layer 居中排序。
  return 1


def _pinning_layer_rank(spec: ParameterSpec, preferred_rank: dict[int, int]) -> int:
  # 非主干没有 layer 顺序，返回 -1 仅作为组内稳定排序的一部分。
  if spec.layer_index is None:
    # 非主干最终还会由 name 排序稳定输出。
    return -1
  # layer_index 是主干层下标。
  layer_index = int(spec.layer_index)
  # 偏好 layer 使用 preferred_rank，否则按自然 layer 下标排序。
  return preferred_rank.get(layer_index, layer_index)
