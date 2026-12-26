from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
import logging
import os

import torch
from torch import nn

from guipilot.training.async_pipeline import (
    CudaReadyEvent,
    LayerParameterTransferPool,
    LayerParameterTransferResult,
    ParameterStagingBackpressure,
    ReadyEvent,
)
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.schedule import LayerWindow, TrainingScheduleConfig


# LOG 统一写入训练日志，Bucket 级实时诊断也复用该 logger。
LOG = logging.getLogger("guipilot.training")

# PostMaterializeHook 描述 Bucket 绑定模型后可选的 QAT 等后处理回调签名。
PostMaterializeHook = Callable[[nn.Module, LayerWindow, tuple[str, ...]], None]

# ModuleForwardPreHook 是不接收 kwargs 的 PyTorch Module 前向预处理回调。
ModuleForwardPreHook = Callable[[nn.Module, tuple[object, ...]], object | None]

# BackwardGradient 与 PyTorch Full Backward Hook 声明一致，兼容单 Tensor 或 Tensor Tuple。
BackwardGradient = tuple[torch.Tensor, ...] | torch.Tensor

# ModuleFullBackwardHook 是 PyTorch register_full_backward_hook 接受的完整回调协议。
ModuleFullBackwardHook = Callable[
    [nn.Module, BackwardGradient, BackwardGradient],
    BackwardGradient | None,
]


def _bucket_live_trace_enabled() -> bool:
    # 该开关只服务人工 Bucket 调度诊断，正常训练保持关闭。
    return os.environ.get("GUIPILOT_TRAIN_BUCKET_LIVE") == "1"


def _bucket_live_trace(message: str) -> None:
    # 正常训练不输出逐 Bucket 日志，避免格式化和文件 IO 干扰流水线。
    if _bucket_live_trace_enabled():
        LOG.debug("Bucket 实时调度 | %s", message)


class ParameterBucketResidentManager:
    """Runtime 级冻结主干参数调度器。

    参数侧只有一个完整 CPU Store、一个固定 GPU/Pinned Transfer Ring 和一套
    Module Hook。Checkpoint segment 只创建轻量执行域，用来描述本次参数访问顺序
    和反向生命周期，不再创建 Store 子视图，也不重复注册 Hook。
    """

    def __init__(
            self,
            model: nn.Module,
            schedule: TrainingScheduleConfig,
            backbone_store: CpuMasterParameterStore,
            *,
            device: torch.device | str,
            parameter_transfer_pool: LayerParameterTransferPool,
            post_materialize: PostMaterializeHook | None = None,
    ) -> None:
        # ------------------------------- 固定 Runtime 依赖 -------------------------------

        # schedule 进入 Manager 前必须保证层数、Slot 数和重算配置合法。
        schedule.validate()

        # model 是永久 Hook 和动态参数绑定共同作用的完整训练模型。
        self.model = model

        # 生产 schedule 的 R 同时决定层驻留数与 checkpoint 段宽。
        self.schedule = schedule

        # backbone_store 是本 Runtime 唯一的冻结主干 CPU 连续 Bucket Store。
        self.backbone_store = backbone_store

        # device 是固定参数 Slot Ring 和主干计算实际所在设备。
        self.device = torch.device(device)

        # parameter_transfer_pool 持有固定 GPU Slot 与一一对应的 Pinned Staging Slot。
        self.parameter_transfer_pool = parameter_transfer_pool

        # post_materialize 在 Bucket H2D 完成后、首次计算前执行可选参数处理。
        self.post_materialize = post_materialize

        # CUDA Manager 不允许在没有 CUDA Runtime 的环境中静默退回 CPU。
        if self.device.type == "cuda" and not torch.cuda.is_available():
            # 直接失败，避免后续创建 CUDA Event 或参数 Slot 时才暴露错误。
            raise RuntimeError("CUDA resident parameter manager requires CUDA-enabled torch")

        # Transfer Pool 必须绑定同一个模型，否则 Slot View 会替换到错误的 Parameter 树。
        if self.parameter_transfer_pool.model is not model:
            # 模型身份不一致属于构造错误，不能尝试兼容。
            raise ValueError("parameter transfer pool belongs to a different model")

        # Manager 与 Transfer Pool 必须使用同一个目标设备。
        if self.parameter_transfer_pool.device != self.device:
            # 设备错位会让参数 View 与实际计算设备不一致。
            raise ValueError(
                "parameter transfer pool device does not match resident manager: "
                f"pool={self.parameter_transfer_pool.device} manager={self.device}"
            )

        # 固定 Slot Ring 容量必须与最终解析后的 Schedule 完全一致。
        if self.parameter_transfer_pool.bucket_slot_count != self.schedule.resident_bucket_slots:
            # Slot 数错位会破坏重算段容量校验和预取背压判断。
            raise ValueError(
                "parameter transfer pool slot count does not match resolved schedule: "
                f"pool={self.parameter_transfer_pool.bucket_slot_count} "
                f"schedule={self.schedule.resident_bucket_slots}"
            )

        # _bucket_indices 是完整冻结主干的唯一全局 Bucket 顺序。
        self._bucket_indices = backbone_store.visible_bucket_indices()

        # 冻结主干必须至少包含一个可见 Bucket。
        if not self._bucket_indices:
            # 空 Store 无法建立 Module 索引或执行任何参数传输。
            raise RuntimeError("global backbone parameter store has no visible buckets")

        # ------------------------------- 建立 Module 到 Bucket 索引 -------------------------------

        # modules_by_name 用完整模块路径直接定位每个冻结参数的所属 Module。
        modules_by_name = dict(model.named_modules())

        # buckets_by_module 暂存每个 Module 直接参数覆盖的全局 Bucket 集合。
        buckets_by_module: dict[nn.Module, set[int]] = {}

        # 逐个冻结参数建立所属 Module 与 Bucket 的反向索引。
        for name in backbone_store.names:
            # module_name 只去掉参数路径末尾字段，例如 layers.0.self_attn.q_proj.weight -> layers.0.self_attn.q_proj。
            module_name = name.rsplit(".", 1)[0] if "." in name else ""

            # module 是该参数实际挂载的模型节点。
            module = modules_by_name.get(module_name)

            # Store 参数必须能够在当前模型树中找到所属 Module。
            if module is None:
                # 模型结构和参数清单不一致时立即失败。
                raise KeyError(f"Model has no module for parameter {name}")

            # bucket_index 是当前参数在完整连续 Store 中所属的全局 Bucket 编号。
            bucket_index = backbone_store.bucket_layout.specs_by_name[name].bucket_index

            # 同一 Module 的多个参数可能落入同一个或多个 Bucket，set 自动去重。
            buckets_by_module.setdefault(module, set()).add(bucket_index)

        # 每个 Module 的 Bucket 仍按完整 Store 顺序排列
        self._bucket_indices_by_module_id = {

            # 使用 id(module) 作为永久 Hook 回调中的稳定 O(1) 查询键。
            id(module): tuple(
                # 按全局执行链过滤出该 Module 真实覆盖的 Bucket。
                bucket_index
                for bucket_index in self._bucket_indices
                if bucket_index in bucket_indices
            )
            for module, bucket_indices in buckets_by_module.items()
        }

        # _modules_by_id 保存实际 Module 强引用，供 Runtime 生命周期内注册和持有永久 Hook。
        self._modules_by_id = {id(module): module for module in buckets_by_module}

        # ------------------------------- 初始化永久 Hook 与执行状态 -------------------------------

        # _forward_pre_hook_handles 保存所有永久 Forward Pre-Hook 的可移除句柄。
        self._forward_pre_hook_handles: list[object] = []

        # _backward_hook_handles 保存所有永久 Full Backward Hook 的可移除句柄。
        self._backward_hook_handles: list[object] = []

        # _active_forward_execution 指向当前唯一正在执行 Forward 的轻量执行域。
        self._active_forward_execution: ParameterBucketExecution | None = None

        # _executions 保存尚有待完成反向参数引用的执行域。
        self._executions: dict[int, ParameterBucketExecution] = {}

        # _backward_uses_by_module_id 按 Module 保存等待 Full Backward Hook 消费的执行记录栈。
        self._backward_uses_by_module_id: dict[int, list[tuple[int, int]]] = {}

        # _next_execution_id 为每个执行域生成 Runtime 内单调递增的唯一编号。
        self._next_execution_id = 0

        # ------------------------------- 初始化全局 Bucket Ring 状态 -------------------------------

        # _submitted_transfers_by_bucket 保存已经取得 Slot 并提交 H2D 的结果；对应传输不保证已经完成。
        self._submitted_transfers_by_bucket: dict[int, LayerParameterTransferResult] = {}

        # _ready_buckets 记录已经向当前计算 Stream 建立完成依赖的 Bucket。
        self._ready_buckets: set[int] = set()

        # _post_materialized_buckets 防止同一次驻留期间重复执行参数后处理。
        self._post_materialized_buckets: set[int] = set()
        self._temporary_full_residency = False

        # _closed 保证 Manager close 幂等，并阻止关闭后创建新执行域。
        self._closed = False

        # Hook 只在 Runtime 构造时执行一次注册。
        self._register_persistent_module_hooks()

    @property
    def free_parameter_transfer_slots(self) -> int:
        # 返回 GPU 参数 Ring 当前可接收新 H2D 的 Slot 数。
        return self.parameter_transfer_pool.free_parameter_slots

    @property
    def submitted_bucket_indices(self) -> tuple[int, ...]:
        # 返回已经占用 Slot 并提交 H2D 的 Bucket 编号快照，不表示传输已经 Ready。
        return tuple(self._submitted_transfers_by_bucket)

    @property
    def persistent_hook_count(self) -> int:
        # 每个直接参数 Module 固定拥有一对 Forward/Backward Hook。
        return len(self._forward_pre_hook_handles) + len(self._backward_hook_handles)

    def has_submitted_bucket_transfer(self, bucket_index: int) -> bool:
        # Pending 和 Ready 传输都已经占用固定 Slot，不能再次提交同一 Bucket。
        return int(bucket_index) in self._submitted_transfers_by_bucket

    @contextmanager
    def temporary_full_backbone(self):
        """Between windows only: materialize frozen decoder weights once, outside the R slots."""
        if (torch.is_grad_enabled() or self._closed or self._temporary_full_residency
                or self._active_forward_execution is not None or self._executions
                or self._submitted_transfers_by_bucket or self._backward_uses_by_module_id
                or self.post_materialize is not None):
            raise RuntimeError("full decoder residency requires an idle no-grad manager without QAT")
        store = self.backbone_store
        names = store.names
        if not all(self.model.get_parameter(name).is_meta for name in names):
            raise RuntimeError("temporary decoder loading would replace an existing device parameter")
        try:
            # No dtype override: packed INT32 words, INT64 geometry and BF16
            # scales must stay bit-identical to the rolling training path.
            store.load_to_model(self.model, names, device=self.device, non_blocking=False)
            self._temporary_full_residency = True
            yield
        finally:
            self._temporary_full_residency = False
            # Also release partially installed buckets on allocation failure.
            store.evict_from_model(self.model, names)

    def parameter_execution(
            self,
            layer_indices: Iterable[int],
            *,
            retain_for_backward: bool,
            prefetch_layer_indices: Iterable[int] = (),
    ) -> ParameterBucketExecution:
        # 执行域不拥有参数 Storage，只描述本次真实计算和下一反向段的预取顺序。
        return ParameterBucketExecution(
            self,
            layer_indices=tuple(int(index) for index in layer_indices),
            retain_for_backward=retain_for_backward,
            prefetch_layer_indices=tuple(int(index) for index in prefetch_layer_indices),
        )

    def current_execution(self) -> ParameterBucketExecution:
        # 永久 Module Hook 通过当前执行域加载并等待当前叶子模块的参数 Bucket。
        execution = self._active_forward_execution

        if execution is None:
            raise RuntimeError("backbone parameter access occurred outside a parameter execution")

        return execution

    def finish_segment_backward(self, execution: ParameterBucketExecution) -> None:
        """Retire graph branches unused by a cache-output-only objective.

        The caller MUST have returned from the entire segment backward. This
        is not an early leaf hook: Q/output/MLP branches may legitimately have
        no adjoint when only newborn cache states are differentiated.
        """
        if self._active_forward_execution is not None or not execution._forward_closed:
            raise RuntimeError("cannot retire parameter uses before segment backward completes")
        if self._executions.get(execution.execution_id) is not execution:
            return
        for module_id, uses in tuple(self._backward_uses_by_module_id.items()):
            remaining = [use for use in uses if use[0] != execution.execution_id]
            if remaining:
                self._backward_uses_by_module_id[module_id] = remaining
            else:
                self._backward_uses_by_module_id.pop(module_id, None)
        execution._pending_uses.clear()
        execution._pending_bucket_use_count.clear()
        for bucket in reversed(execution.primary_bucket_indices):
            self.release_bucket(bucket)
        execution._prefetch_until_full()
        execution._finalize_if_complete()

    def reset_execution_state(self) -> None:
        """归还当前 step 的所有 Bucket Slot，同时保留永久 Hook 和固定 Ring Storage。"""

        # ------------------------------- 取消执行域逻辑引用 -------------------------------

        # 先取消待反向引用，异常路径才可以无条件回收所有 Slot。
        for execution in tuple(self._executions.values()):
            # 每个执行域清空 use 计数并标记完成，避免 force release 仍看到逻辑引用。
            execution._cancel_pending_uses()

        # 清空执行域索引，下一 step 从干净状态重新登记。
        self._executions.clear()

        # 清空 Module Backward Hook 待消费记录，防止旧图引用污染下一 step。
        self._backward_uses_by_module_id.clear()

        # 当前 Forward 执行域失效，后续裸参数访问必须重新进入 execution。
        self._active_forward_execution = None

        # ------------------------------- 强制回收实际 Bucket Slot -------------------------------

        # cleanup_errors 收集全部 Bucket 回收异常，保证单个失败不阻止其他 Slot 释放。
        cleanup_errors: list[BaseException] = []

        # 对当前仍占用 Slot 的全部 Bucket 执行强制回收。
        for bucket_index in tuple(self._submitted_transfers_by_bucket):
            try:
                # force=True 忽略已经取消的反向引用计数并归还实际 Slot。
                self.release_bucket(bucket_index, force=True)
            except BaseException as error:
                # 保存原始清理异常，继续处理剩余 Bucket。
                cleanup_errors.append(error)

        # ------------------------------- 汇总重置结果 -------------------------------

        # 任意 Bucket 未能回收都说明 Runtime 状态不再安全。
        if cleanup_errors:
            # 使用首个清理异常作为 cause，同时报告失败 Bucket 数量。
            raise RuntimeError(
                f"Failed to reset {len(cleanup_errors)} global resident parameter bucket(s)"
            ) from cleanup_errors[0]

    def close(self) -> None:
        # ------------------------------- 校验关闭状态 -------------------------------

        # Runtime close 才移除永久 Hook；正常 step/参数更新只调用 reset_execution_state。
        if self._closed:
            # 已完成关闭时直接返回，避免重复移除 Hook 或重复归还 Slot。
            return

        # cleanup_errors 汇总执行状态回收和 Hook 移除异常。
        cleanup_errors: list[BaseException] = []

        # ------------------------------- 回收活动执行状态 -------------------------------

        try:
            # 先归还全部活动 Bucket，确保模型不再引用固定 Slot Storage。
            self.reset_execution_state()
        except BaseException as error:
            # 即使 Bucket 回收失败，也继续尝试移除所有永久 Hook。
            cleanup_errors.append(error)

        # ------------------------------- 移除 Runtime 永久 Hook -------------------------------

        # Bucket 回收失败也不能阻止其余 Hook 移除。
        for handles in (self._forward_pre_hook_handles, self._backward_hook_handles):
            # remaining_handles 只保留本轮移除失败、可供后续 close 重试的句柄。
            remaining_handles: list[object] = []

            # 逐个移除当前类型的永久 Hook。
            for handle in tuple(handles):
                # remove 是 PyTorch RemovableHandle 提供的解绑方法。
                remove = getattr(handle, "remove", None)

                # 非标准句柄没有 remove 时视为无需额外清理。
                if remove is None:
                    continue

                try:
                    # 从对应 Module 上解除该永久 Hook。
                    remove()
                except BaseException as error:
                    # 移除失败的句柄继续保留，允许调用方稍后重试 close。
                    remaining_handles.append(handle)

                    # 同时记录异常，最终向上层暴露关闭失败。
                    cleanup_errors.append(error)

            # 原地替换列表，避免丢失仍需重试的 Hook 句柄。
            handles[:] = remaining_handles

        # ------------------------------- 提交关闭结果 -------------------------------

        # 任一资源关闭失败时不提交 _closed。
        if cleanup_errors:
            # 首个异常保留为 cause，调用方仍可再次调用 close。
            raise RuntimeError("Failed to close global resident parameter manager") from cleanup_errors[0]

        # 所有 Slot 和 Hook 都成功清理后提交关闭状态。
        self._closed = True

    # ------------------------------- 永久 Module Hook -------------------------------

    def _register_persistent_module_hooks(self) -> None:
        # ------------------------------- 注册 Forward 与 Backward Hook -------------------------------

        try:
            # 每个直接持有冻结参数的 Module 只注册一次 Forward/Backward Hook。
            for module_id, module in self._modules_by_id.items():
                # bucket_indices 是该 Module 执行时必须 Ready 的全局 Bucket 序列。
                bucket_indices = self._bucket_indices_by_module_id[module_id]

                # Forward Pre-Hook 在 Module 读取参数前确保对应 H2D 已完成。
                self._forward_pre_hook_handles.append(
                    module.register_forward_pre_hook(
                        self._make_persistent_forward_pre_hook(module_id, bucket_indices)
                    )
                )

                # Full Backward Hook 在该 Module 反向完成后递减参数生命周期引用。
                self._backward_hook_handles.append(
                    module.register_full_backward_hook(
                        self._make_persistent_backward_hook(module_id)
                    )
                )
        except BaseException:
            # ------------------------------- 回滚部分注册状态 -------------------------------

            # 半注册状态不能交给 Runtime。
            for handle in self._forward_pre_hook_handles + self._backward_hook_handles:
                # PyTorch Hook 句柄通过 remove 解除已经完成的部分注册。
                remove = getattr(handle, "remove", None)

                # 标准 Hook 句柄存在 remove 时立即执行回滚。
                if remove is not None:
                    remove()

            # 清空 Forward 句柄列表，避免 close 再次处理已回滚对象。
            self._forward_pre_hook_handles.clear()

            # 清空 Backward 句柄列表，保持构造失败后的对象状态一致。
            self._backward_hook_handles.clear()

            # 重新抛出原始注册异常。
            raise

    def _make_persistent_forward_pre_hook(
            self,
            module_id: int,
            bucket_indices: tuple[int, ...],
    ) -> ModuleForwardPreHook:
        def hook(module: nn.Module, inputs: tuple[object, ...]) -> None:
            # ------------------------------- 保证当前 Module 参数就绪 -------------------------------

            # 回调只依赖闭包中的 Module ID/Bucket，不需要实际输入对象。
            del module, inputs
            if self._temporary_full_residency:
                if torch.is_grad_enabled():
                    raise RuntimeError("temporary full decoder is inference-only")
                return

            # execution 是当前唯一处于 Forward 阶段的参数执行域。
            execution = self.current_execution()

            # 在 Module 真正读取 Parameter 前加载并等待其全部 Bucket。
            execution.ensure_buckets(bucket_indices)

            # ------------------------------- 登记 Checkpoint 反向引用 -------------------------------

            # Checkpoint 重算才需要把本次 Module 使用登记到永久 Backward Hook。
            if torch.is_grad_enabled() and execution.retain_for_backward:

                # use_id 唯一标识当前 Module 调用-持有的这一组 Bucket 引用。
                use_id = execution._register_backward_use(bucket_indices)

                # 同一 Module 可在一张图中多次执行，列表按调用顺序保存为栈。
                self._backward_uses_by_module_id.setdefault(module_id, []).append(
                    (execution.execution_id, use_id)
                )

        # 返回绑定当前 Module ID 和 Bucket 序列的永久 Hook 函数。
        return hook

    def _make_persistent_backward_hook(self, module_id: int) -> ModuleFullBackwardHook:
        def hook(
                module: nn.Module,
                grad_input: BackwardGradient,
                grad_output: BackwardGradient,
        ) -> None:
            # ------------------------------- 定位对应 Forward 使用记录 -------------------------------

            # 参数生命周期只依赖 Module ID，不读取梯度张量本身。
            del module, grad_input, grad_output

            # uses 是该 Module 尚未完成的 Forward 使用记录栈。
            uses = self._backward_uses_by_module_id.get(module_id)

            # Backward 必须能匹配此前在重算 Forward 中登记的使用记录。
            if not uses:
                # 缺失记录说明 Hook 顺序或执行域生命周期已经损坏。
                raise RuntimeError("persistent parameter backward hook has no matching forward use")

            # Autograd 按调用逆序反向，因此从栈尾消费对应的 execution/use。
            execution_id, use_id = uses.pop()

            # 当前 Module 已没有待反向使用时删除空栈。
            if not uses:
                self._backward_uses_by_module_id.pop(module_id, None)

            # ------------------------------- 完成参数反向生命周期 -------------------------------

            # execution 保存该 use 对每个 Bucket 的引用计数。
            execution = self._executions.get(execution_id)

            # 执行域必须持续存在到所有登记的 Module Backward 完成。
            if execution is None:
                # 提前 finalize 会导致参数可能在反向读取前被覆盖。
                raise RuntimeError(f"parameter execution {execution_id} ended before module backward")

            # 完成当前使用并释放引用计数归零的 Bucket。
            execution._complete_backward_use(use_id)

        # 返回绑定当前 Module ID 的永久 Backward Hook。
        return hook

    # ------------------------------- 执行域生命周期 -------------------------------

    def enter_execution(self, execution: ParameterBucketExecution) -> None:
        # ------------------------------- 校验执行域互斥状态 -------------------------------

        # 已关闭 Manager 不允许再绑定参数或创建执行状态。
        if self._closed:
            raise RuntimeError("resident parameter manager is closed")

        # 同一个模型同一时刻只能有一个 Forward 参数执行域。
        if self._temporary_full_residency or self._active_forward_execution is not None:
            # 重叠执行会让永久 Hook 无法判断应登记到哪个计算图。
            raise RuntimeError("resident parameter executions cannot overlap on the same model")

        # ------------------------------- 注册当前执行域 -------------------------------

        # 为新执行域分配 Runtime 内唯一 ID。
        execution.execution_id = self._next_execution_id

        # 下一执行域 ID 单调前进，不复用已经完成的编号。
        self._next_execution_id += 1

        # 激活当前 Forward 执行域，永久 Pre-Hook 从这里读取上下文。
        self._active_forward_execution = execution

        # 执行域进入全局索引，Forward 关闭后仍可等待对应 Backward。
        self._executions[execution.execution_id] = execution

        # ------------------------------- 启动初始参数预取 -------------------------------

        # 利用当前空闲 Slot 提前提交执行链开头的 H2D。
        execution._prefetch_until_full()

    def exit_execution(self, execution: ParameterBucketExecution) -> None:
        # ------------------------------- 关闭活动 Forward 域 -------------------------------

        # close 必须严格对应当前活动的 Forward 执行域。
        if self._active_forward_execution is not execution:
            # 乱序退出会让永久 Hook 后续访问到错误执行域。
            raise RuntimeError("resident parameter execution exit order is invalid")

        # Forward 已结束，后续 Module Pre-Hook 不应再读取该执行域。
        self._active_forward_execution = None

        # ------------------------------- 按反向需求回收主 Bucket -------------------------------

        # 不需要反向的执行域可在 Forward 结束时归还全部主 Bucket。
        if not execution.retain_for_backward:
            # Detached/Checkpoint 首次 Forward 不保留参数到反向。
            for bucket_index in reversed(execution.primary_bucket_indices):
                # 逆序回收更贴近当前计算位置，但实际安全性由计算 Event 保证。
                self.release_bucket(bucket_index)
        else:
            # 未被真实算子消费的预取 Bucket 可以在重算 Forward 结束时立即归还。
            for bucket_index in reversed(execution.primary_bucket_indices):
                # 只有没有登记任何待反向使用的 Bucket 才能立即释放。
                if execution._pending_bucket_use_count.get(bucket_index, 0) == 0:
                    self.release_bucket(bucket_index)

        # ------------------------------- 提交 Forward 完成状态 -------------------------------

        # 标记执行域 Forward 阶段已经关闭。
        execution._forward_closed = True

        # 若不存在待反向 use，则立即从 Manager 执行索引中移除。
        execution._finalize_if_complete()

    def finish_execution(self, execution: ParameterBucketExecution) -> None:
        # execution_id 必须仍指向当前对象，防止错误对象移除同编号的活动执行域。
        registered_execution = self._executions.get(execution.execution_id)

        if registered_execution is None:
            # reset_execution_state 可能已经统一清空执行域，此时无需重复处理。
            return

        if registered_execution is not execution:
            # 同一 execution_id 指向其他对象表示生命周期索引已经损坏。
            raise RuntimeError(
                f"parameter execution identity mismatch for id {execution.execution_id}"
            )

        # 从等待反向完成的执行域索引中移除当前对象。
        self._executions.pop(execution.execution_id)

    # ------------------------------- 全局 Bucket 状态机 -------------------------------

    def start_bucket_transfer(self, bucket_index: int, *, block: bool) -> LayerParameterTransferResult:
        # ------------------------------- 复用已提交传输 -------------------------------

        # 已提交的 Bucket 直接复用同一传输结果，禁止重复占用 Slot。
        existing = self._submitted_transfers_by_bucket.get(bucket_index)

        # H2D Pending 和 Ready 状态都由同一个 result 表示。
        if existing is not None:
            return existing

        # ------------------------------- 提交新 Bucket H2D -------------------------------

        # 从固定 Ring 获取 Slot，并把 CPU Bucket 整段传到目标设备。
        result = self.parameter_transfer_pool.load_bucket(
            self.backbone_store,
            bucket_index=bucket_index,
            block=block,
        )

        # 在模型参数绑定 Slot View 且 H2D 已提交后登记结果；此时传输事件可能仍未完成。
        self._submitted_transfers_by_bucket[bucket_index] = result

        # ------------------------------- 记录传输诊断信息 -------------------------------

        # 可选实时日志记录 Bucket、Slot、字节数和剩余容量。
        _bucket_live_trace(
            f"全局 Bucket H2D 已提交 | Bucket：{bucket_index} | 槽位：{result.slot_id} | "
            f"字节数：{result.bytes_used} | 空闲槽位：{self.free_parameter_transfer_slots}"
        )

        # 返回调用方可等待的传输结果。
        return result

    def ensure_bucket_ready(self, bucket_index: int) -> None:
        # ------------------------------- 快速返回已就绪 Bucket -------------------------------

        # 已向计算 Stream 建立依赖的 Bucket 无需重复等待。
        if bucket_index in self._ready_buckets:
            return

        # ------------------------------- 解析或启动 Bucket 传输 -------------------------------

        # result 可能来自先前的异步预取。
        result = self._submitted_transfers_by_bucket.get(bucket_index)

        # 没有预取结果时同步取得可用 Slot 并发起传输。
        if result is None:
            result = self.start_bucket_transfer(bucket_index, block=True)

        # ------------------------------- 建立计算可见性并后处理 -------------------------------

        # 等待或向当前计算 Stream 插入 H2D Ready Event 依赖。
        self.parameter_transfer_pool.wait_ready(result)

        # 标记该 Bucket 已满足当前驻留周期的计算可见性。
        self._ready_buckets.add(bucket_index)

        # 参数首次可见后执行一次可选后处理。
        self._run_post_materialize_for_bucket(bucket_index)

    def _run_post_materialize_for_bucket(self, bucket_index: int) -> None:
        # ------------------------------- 检查当前驻留周期处理状态 -------------------------------

        # 同一次驻留期间已经处理过的 Bucket 直接返回。
        if bucket_index in self._post_materialized_buckets:
            return

        # ------------------------------- 执行可选参数后处理 -------------------------------

        # 保存可选回调的稳定局部引用，判空后 IDE 和类型检查器都能确认它可调用。
        post_materialize = self.post_materialize

        # 未配置 QAT 等后处理时跳过回调但仍提交已处理标记。
        if post_materialize is not None:
            # names 是当前 Bucket 中属于冻结主干 Store 的参数名。
            names = self.backbone_store.bucket_names(bucket_index)

            # layer_indices 描述该 Bucket 覆盖的 Qwen Decoder Layer。
            layer_indices = self.backbone_store.bucket_layout.buckets[bucket_index].layer_indices

            # 空 Bucket 或非主干 Bucket 不调用 LayerWindow 形式的后处理。
            if names and layer_indices:
                # start 是当前 Bucket 覆盖层号的闭区间起点。
                start = min(layer_indices)

                # end_exclusive 是覆盖层号半开区间的终点。
                end_exclusive = max(layer_indices) + 1

                # 使用轻量 LayerWindow 元数据调用既有 QAT 后处理接口。
                post_materialize(
                    self.model,
                    LayerWindow(
                        index=bucket_index,
                        start=start,
                        end_exclusive=end_exclusive,
                        layer_types=self.schedule.layer_types[start:end_exclusive],
                    ),
                    names,
                )

        # ------------------------------- 提交后处理完成标记 -------------------------------

        # 记录当前驻留周期已经完成后处理；Bucket 释放时会移除此标记。
        self._post_materialized_buckets.add(bucket_index)

    def _bucket_has_pending_backward_use(self, bucket_index: int) -> bool:
        # 任一尚存执行域仍持有该 Bucket 时都不能覆盖对应 Slot。
        return any(
            execution._pending_bucket_use_count.get(bucket_index, 0) > 0
            for execution in self._executions.values()
        )

    def release_bucket(self, bucket_index: int, *, force: bool = False) -> None:
        # ------------------------------- 校验 Bucket 是否允许释放 -------------------------------

        # result 是该 Bucket 当前绑定的 Slot 与 H2D Event。
        result = self._submitted_transfers_by_bucket.get(bucket_index)

        # Bucket 已释放或从未加载时保持幂等。
        if result is None:
            return

        # 正常路径禁止释放仍被 Checkpoint Backward 引用的参数。
        if not force and self._bucket_has_pending_backward_use(bucket_index):
            return

        # ------------------------------- 停稳未消费的异步预取 -------------------------------

        # 已进入 _ready_buckets 的 Bucket 早已在 Module Pre-Hook 中完成对应 H2D 可见性处理：
        # Pinned 路径为
        #  Pinned CPU Master Bucket -> 异步 H2D -> GPU Parameter Slot，
        #  wait_ready 只向计算 Stream 插入 H2D Ready Event 依赖，不阻塞 CPU。
        # 非 Pinned 路径为
        #  Pageable CPU Master Bucket -> CPU 同步复制到 Pinned Staging Slot -> 异步 H2D -> GPU Parameter Slot；
        #  wait_ready 等待 DMA 完成后归还 Pinned Staging Slot。
        if bucket_index not in self._ready_buckets:
            # 未被 Module 消费的预取结果尚未执行上述处理，释放前必须建立完成边界并回收可能占用的 Staging Slot。
            self.parameter_transfer_pool.wait_ready(result)

        # ------------------------------- 解除模型参数 Slot View -------------------------------

        # names 是需要从模型替换回 Meta Parameter 的当前 Bucket 参数。
        names = self.backbone_store.bucket_names(bucket_index)

        # 非空 Bucket 解除模型对 GPU Slot Storage 的 Parameter 引用。
        if names:
            self.backbone_store.evict_from_model(self.model, names)

        # ------------------------------- 建立 Slot 覆盖安全边界 -------------------------------

        # reuse_ready_event 标记当前计算 Stream 对旧 Parameter View 的最后使用位置。
        reuse_ready_event = self._record_reuse_ready_event()

        # CUDA 无法创建 Event 的兼容路径必须同步当前 Stream 后再复用 Slot。
        if self.device.type == "cuda" and reuse_ready_event is None:
            torch.cuda.current_stream(self.device).synchronize()

        # ------------------------------- 归还固定参数 Slot -------------------------------

        # 逻辑归还 Slot；下一次 H2D 会在专用 Stream 等待 reuse_ready_event。
        self.parameter_transfer_pool.release_loaded_slot(
            result.slot_id,
            reuse_ready_event=reuse_ready_event,
        )

        # ------------------------------- 清理 Bucket 驻留元数据 -------------------------------

        # 从驻留结果表删除该 Bucket。
        self._submitted_transfers_by_bucket.pop(bucket_index, None)

        # 清除 Ready 标记，下一次加载必须重新建立 H2D 依赖。
        self._ready_buckets.discard(bucket_index)

        # 清除后处理标记，下一次加载需要重新执行 QAT 等处理。
        self._post_materialized_buckets.discard(bucket_index)

        # 可选实时日志记录归还后的 Slot 容量。
        _bucket_live_trace(
            f"全局 Bucket 已归还 | Bucket：{bucket_index} | 槽位：{result.slot_id} | "
            f"空闲槽位：{self.free_parameter_transfer_slots}"
        )

    def _record_reuse_ready_event(self) -> ReadyEvent | None:
        # ------------------------------- 处理非 CUDA 快速路径 -------------------------------

        # CPU 参数路径没有异步 GPU Kernel，不需要复用事件。
        if self.device.type != "cuda":
            return None

        # ------------------------------- 记录 CUDA 计算完成事件 -------------------------------

        # event 记录当前计算 Stream 此前所有 Parameter 读取 Kernel 的完成位置。
        event = torch.cuda.Event()

        # 将事件插入当前设备的当前 Stream。
        event.record(torch.cuda.current_stream(self.device))

        # 包装为 Transfer Pool 统一识别的 ReadyEvent。
        return CudaReadyEvent(event)


class ParameterBucketExecution:
    """一次参数访问顺序；只保存调度状态，不拥有 Store、Hook 或 GPU Storage。"""

    def __init__(
            self,
            manager: ParameterBucketResidentManager,
            *,
            layer_indices: tuple[int, ...],
            retain_for_backward: bool,
            prefetch_layer_indices: tuple[int, ...],
    ) -> None:
        # ------------------------------- 校验并保存执行域输入 -------------------------------

        # 每个执行域必须覆盖至少一个真实 Decoder Layer。
        if not layer_indices:
            # 空层集合无法推导主 Bucket 序列。
            raise ValueError("parameter execution requires at least one layer")

        # manager 提供全局 Store、固定 Slot Ring 和永久 Hook。
        self.manager = manager

        # layer_indices 是本执行域真正允许访问参数的主计算层序列。
        self.layer_indices = layer_indices

        # retain_for_backward 表示主 Bucket 是否需要跨重算 Forward 保留到 Module Backward。
        self.retain_for_backward = bool(retain_for_backward)

        # prefetch_layer_indices 只用于提前传输下一反向段，不扩大本段合法参数访问范围。
        self.prefetch_layer_indices = prefetch_layer_indices

        # ------------------------------- 解析主段 Bucket 容量 -------------------------------

        # 当前计算与下一反向段都直接引用完整 Store 的全局 Bucket ID。
        self.primary_bucket_indices = manager.backbone_store.bucket_indices_for_layers(layer_indices)

        # 主计算层必须能够映射到至少一个冻结参数 Bucket。
        if not self.primary_bucket_indices:
            # 缺失 Bucket 通常说明层号或参数布局与模型结构错位。
            raise RuntimeError(f"parameter execution has no buckets for layers {layer_indices}")

        # set 形式用于永久 Hook 热路径快速拒绝越界 Bucket。
        self._primary_bucket_index_set = frozenset(self.primary_bucket_indices)

        # 重算 Forward 的全部参数要保留到对应 Backward，主段必须能放入固定 Slot Ring。
        slot_count = manager.parameter_transfer_pool.bucket_slot_count

        # Checkpoint 重算不能边 Forward 边淘汰尚待 Backward 使用的主 Bucket。
        if self.retain_for_backward and len(self.primary_bucket_indices) > slot_count:
            # 主段超过 Slot 容量时应在 Schedule 派生阶段缩小重算层数。
            raise RuntimeError(
                "checkpoint parameter execution exceeds resident bucket capacity: "
                f"layers={layer_indices} buckets={len(self.primary_bucket_indices)} slots={slot_count}"
            )

        # Layer-sized homes are assigned within the same R-wide checkpoint
        # partition. A recompute segment must not combine layers that share a
        # home: that would wait for parameters retained by its own graph.
        if self.retain_for_backward and manager.parameter_transfer_pool.bucket_home_slots is not None:
            homes = tuple(
                manager.parameter_transfer_pool.home_slot_for_bucket(bucket)
                for bucket in self.primary_bucket_indices
            )
            if len(set(homes)) != len(homes):
                raise RuntimeError(
                    "checkpoint segment conflicts with layer-sized parameter homes: "
                    f"layers={layer_indices} homes={homes}; use the R-wide checkpoint partition"
                )

        # ------------------------------- 构造主段与下一段预取顺序 -------------------------------

        # prefetch_bucket_indices 是当前反向释放 Slot 后可以提前加载的下一段 Bucket。
        prefetch_bucket_indices = manager.backbone_store.bucket_indices_for_layers(prefetch_layer_indices)

        # bucket_order 先放主段，再放下一段，并保持全局顺序去除跨段重复 Bucket。
        self.bucket_order = tuple(dict.fromkeys(self.primary_bucket_indices + prefetch_bucket_indices))

        # _bucket_position 把 Bucket ID 映射到本执行链位置，供回收和游标回退 O(1) 查询。
        self._bucket_position = {
            bucket_index: position
            for position, bucket_index in enumerate(self.bucket_order)
        }

        # _prefetch_cursor_position 指向下一个尚未尝试提交 H2D 的执行链位置。
        self._prefetch_cursor_position = 0

        # ------------------------------- 初始化 Forward 回收游标 -------------------------------

        # 无梯度 Forward 按执行顺序单调回收旧 Bucket；避免每个 Module 都从链首重复扫描。
        self._forward_release_cursor_position = 0

        # ------------------------------- 初始化 Backward 引用计数 -------------------------------

        # use_id 按 Module 调用计数，支持同一个 Module 在一张图中重复执行。
        self._pending_uses: dict[int, tuple[int, ...]] = {}

        # _pending_bucket_use_count 汇总每个主 Bucket 仍被多少个待完成 Module Backward 引用。
        self._pending_bucket_use_count: dict[int, int] = {}

        # _next_use_id 为每次叶子 Module 参数使用生成执行域内唯一 ID。
        self._next_use_id = 0

        # ------------------------------- 初始化执行域生命周期标记 -------------------------------

        # execution_id 在进入 Manager 时分配，-1 表示尚未进入。
        self.execution_id = -1

        # _entered 防止同一个执行域对象被重复用作两个 Forward。
        self._entered = False

        # _forward_closed 标记执行域已退出 Forward，但可能仍等待 Backward use。
        self._forward_closed = False

        # _finalized 标记执行域已从 Manager 全局索引移除或被异常取消。
        self._finalized = False

    def __enter__(self) -> ParameterBucketExecution:
        # ------------------------------- 校验并进入 Manager -------------------------------

        # 执行域对象只能进入一次，避免复用旧游标和引用计数。
        if self._entered:
            # 重复进入属于调用方生命周期错误。
            raise RuntimeError("parameter execution cannot be entered twice")

        # 先提交进入标记，构造失败清理路径会显式恢复。
        self._entered = True

        try:
            # Manager 分配 execution_id、设置当前域并填充初始预取 Slot。
            self.manager.enter_execution(self)
        except BaseException as primary_error:
            # ------------------------------- 回滚进入失败状态 -------------------------------

            # 初始预取可能已经绑定部分 Bucket；进入失败时必须恢复全局 Ring 状态。
            try:
                # 强制归还本次进入期间已经获得的全部 Slot。
                self.manager.reset_execution_state()
            except BaseException as cleanup_error:
                # 清理失败作为附加说明，不替换最初的进入异常。
                primary_error.add_note(
                    f"parameter execution enter cleanup also failed: {cleanup_error}"
                )

            # 进入未成功时允许调用方放弃该对象，同时保持状态描述真实。
            self._entered = False

            # 重新抛出原始进入或预取异常。
            raise

        # with 语句体获得当前活动执行域。
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        # ------------------------------- 解析退出类型 -------------------------------

        # traceback 信息由原异常保留，本清理逻辑只需要异常对象。
        del exc_type, traceback

        # 正常退出只关闭当前 Forward 执行域。
        if exc is None:
            # close 根据 retain_for_backward 决定立即回收还是等待 Backward。
            self.close()

            # 返回 False，保持 Context Manager 的标准异常传播语义。
            return False

        # ------------------------------- 异常路径重置全局状态 -------------------------------

        # 异常退出时当前 Autograd 图不可继续复用，必须重置 Manager 全部执行状态。
        try:
            self.manager.reset_execution_state()
        except BaseException as cleanup_error:
            # 将清理异常追加到原始计算异常。
            exc.add_note(f"global resident parameter cleanup also failed: {cleanup_error}")

            # 同时记录完整清理堆栈，便于定位 Slot 泄漏。
            LOG.error(
                "参数执行失败后的全局 Bucket 清理再次异常 | 层：%s | 错误：%s",
                self.layer_indices,
                cleanup_error,
                exc_info=(type(cleanup_error), cleanup_error, cleanup_error.__traceback__),
            )

        # 不吞掉原始异常。
        return False

    def close(self) -> None:
        # ------------------------------- 关闭正常 Forward 执行域 -------------------------------

        # 已关闭 Forward 的执行域保持幂等。
        if self._forward_closed:
            return

        # 交给 Manager 清除当前活动域并处理主 Bucket 生命周期。
        self.manager.exit_execution(self)

    def ensure_buckets(self, bucket_indices: Iterable[int]) -> None:
        # ------------------------------- 标准化并校验真实 Bucket 请求 -------------------------------

        # requested 标准化并固定当前 Module 真正需要的 Bucket 顺序。
        requested = tuple(int(bucket_index) for bucket_index in bucket_indices)

        # 空请求直接返回，避免进入容量和位置计算。
        if not requested:
            return

        # unexpected 收集不属于当前主计算段、却被真实算子请求的 Bucket。
        unexpected = tuple(
            bucket
            for bucket in requested
            if bucket not in self._primary_bucket_index_set
        )

        # 预取段只能提前 H2D，不能在当前执行域中被当作主参数访问。
        if unexpected:
            # 越界访问说明 Layer Span 或 Module 参数索引有误。
            raise RuntimeError(
                f"parameter execution requested buckets outside its layers: {unexpected}"
            )

        # slot_count 是固定 GPU 参数 Ring 的总槽位数。
        slot_count = self.manager.parameter_transfer_pool.bucket_slot_count

        # requested_set 用于去重后计算当前 Module 的最低同时驻留需求。
        requested_set = frozenset(requested)

        # 单个 Module 的全部参数必须能够同时放入固定 Ring。
        if len(requested_set) > slot_count:
            # 该错误不能通过预取或淘汰解决，必须增加预算或重新分桶。
            raise RuntimeError(
                "module parameter buckets exceed resident slot capacity: "
                f"requested={len(requested_set)} slots={slot_count} buckets={requested}"
            )

        # ------------------------------- 滚动回收无梯度 Forward 历史 -------------------------------

        # Detached/首次 Forward 沿全图向前滚动时，上一 Bucket 可立即异步归还。
        if not self.retain_for_backward:
            # boundary 是当前 Module 最早 Bucket 在执行链中的位置。
            boundary = min(self._bucket_position[bucket] for bucket in requested)

            # 单调推进回收游标，使每个历史 Bucket 最多检查一次。
            while self._forward_release_cursor_position < boundary:
                # candidate 是已经位于当前 Module 之前、可尝试归还的 Bucket。
                candidate = self.bucket_order[self._forward_release_cursor_position]

                # 先推进游标，释放异常不会导致后续重复解释同一位置。
                self._forward_release_cursor_position += 1

                # Manager 会忽略未加载 Bucket，并通过 Event 延迟实际 Slot 覆盖。
                self.manager.release_bucket(candidate)

        # ------------------------------- 校验模型执行顺序不变量 -------------------------------

        # missing_bucket_indices 按当前 Module 的参数执行顺序保存尚未提交 H2D 的 Bucket。
        missing_bucket_indices = tuple(
            bucket_index
            for bucket_index in requested
            if not self.manager.has_submitted_bucket_transfer(bucket_index)
        )

        # free_slots 是固定参数 Ring 当前可立即分配的 Slot 数。
        free_slots = self.manager.free_parameter_transfer_slots

        # Manifest、Bucket Layout 和永久 Module Hook 都按模型真实执行顺序构造；
        # 普通 Forward 单调释放历史 Bucket，Checkpoint 重算也始终先排列当前段，再排列后续预取段。
        # 因此当前 Module 的缺失 Bucket 必须能直接装入空闲 Slot，不能靠撤销已提交预取来掩盖乱序。
        if len(missing_bucket_indices) > free_slots:
            # 触发该错误说明模型实际访问顺序与项目构造的 Bucket 顺序不一致，必须修正顺序建模。
            raise RuntimeError(
                "ordered parameter prefetch invariant violated: "
                f"requested={requested} missing={missing_bucket_indices} "
                f"submitted={self.manager.submitted_bucket_indices} "
                f"free={free_slots} prefetch_cursor={self._prefetch_cursor_position} "
                f"bucket_order={self.bucket_order}"
            )

        # ------------------------------- 提交并等待真实参数 Bucket -------------------------------

        # 前面的 GPU 容量不变量保证 demand 装载不会等待自身持有的 Parameter Slot。
        # 但 pageable 源的 CPU Staging Ring 可能仍被 DMA 占用；真实需求可等待最早
        # H2D 完成，不能把这种独立的有限背压误判成模型参数执行乱序。
        for bucket_index in requested:
            pool = self.manager.parameter_transfer_pool
            if (not self.manager.has_submitted_bucket_transfer(bucket_index)
                    and not pool.is_bucket_home_available(bucket_index)):
                # A demand may wait for staging DMA or a reuse event, but it
                # must never wait for an active parameter lease on this same
                # training thread. Correct ordered groups always free it first.
                raise RuntimeError(
                    "layer parameter home still occupied at demand: "
                    f"bucket={bucket_index} home={pool.home_slot_for_bucket(bucket_index)} "
                    f"submitted={self.manager.submitted_bucket_indices}"
                )
            self.manager.ensure_bucket_ready(bucket_index)

        # 真实请求满足后，用剩余 Slot 继续推进主链或下一反向段预取。
        self._prefetch_until_full()

    def _register_backward_use(self, bucket_indices: tuple[int, ...]) -> int:
        # ------------------------------- 创建 Backward Use 记录 -------------------------------

        # use_id 是当前执行域内新参数使用记录的唯一编号。
        use_id = self._next_use_id

        # 下一次登记使用新的单调编号。
        self._next_use_id += 1

        # 保存 use 到其完整 Bucket 序列，完成时按该序列逐项递减。
        self._pending_uses[use_id] = bucket_indices

        # ------------------------------- 累加逐 Bucket 引用计数 -------------------------------

        # 同一 Bucket 可被多个 Module 使用，必须逐次累加引用计数。
        for bucket_index in bucket_indices:
            # 新引用在现有计数基础上加一。
            self._pending_bucket_use_count[bucket_index] = (
                self._pending_bucket_use_count.get(bucket_index, 0) + 1
            )

        # 返回 use_id 给 Module 栈或 Tensor Hook 保存。
        return use_id

    def _complete_backward_use(self, use_id: int) -> None:
        # ------------------------------- 消费 Backward Use 记录 -------------------------------

        try:
            # pop 保证同一个使用记录最多完成一次。
            bucket_indices = self._pending_uses.pop(use_id)
        except KeyError as exc:
            # 重复完成会造成引用计数下溢和 Slot 提前覆盖，必须失败。
            raise RuntimeError(f"parameter backward use {use_id} was already completed") from exc

        # ------------------------------- 递减引用并滚动复用 Slot -------------------------------

        # 逆序处理更贴近反向执行顺序，并尽早释放链尾 Slot。
        for bucket_index in reversed(bucket_indices):
            # remaining 是移除当前 use 后该 Bucket 的剩余反向引用数。
            remaining = self._pending_bucket_use_count[bucket_index] - 1

            # 仍有其他 Module Backward 依赖时只更新计数。
            if remaining > 0:
                self._pending_bucket_use_count[bucket_index] = remaining
                continue

            # 计数归零后删除该 Bucket 的引用记录。
            self._pending_bucket_use_count.pop(bucket_index, None)

            # 归还模型参数 View 和固定 GPU Slot。
            self.manager.release_bucket(bucket_index)

            # 逻辑归还 Slot 后立即预取下一反向 Segment；H2D Stream 异步等待旧计算 Event。
            self._prefetch_until_full()

        # ------------------------------- 尝试结束执行域 -------------------------------

        # Forward 已关闭且全部 use 完成时销毁轻量执行域状态。
        self._finalize_if_complete()

    def _prefetch_until_full(self) -> None:
        # ------------------------------- 填充当前空闲参数 Slot -------------------------------

        # 在仍有待预取 Bucket 且固定 Ring 存在空闲 Slot 时持续提交异步 H2D。
        while self._prefetch_cursor_position < len(self.bucket_order):
            # bucket_index 是当前预取游标指向的主段或下一反向段 Bucket。
            bucket_index = self.bucket_order[self._prefetch_cursor_position]

            # 已由此前预取或跨段共享而提交传输的 Bucket 无需重复加载。
            if self.manager.has_submitted_bucket_transfer(bucket_index):
                self._prefetch_cursor_position += 1
                continue

            # Advance across already-loaded homes even when the ring is full.
            # Otherwise a completely prefetched recompute group keeps cursor
            # at its first layer and reloads that same layer after backward has
            # released it, blocking the next group with stale parameters.
            if self.manager.free_parameter_transfer_slots == 0:
                break

            # 使用非阻塞 Slot 获取，保持预取循环不会在训练线程中等待自身释放。
            try:
                self.manager.start_bucket_transfer(bucket_index, block=False)
            except ParameterStagingBackpressure:
                # A free region of another size is not interchangeable with
                # this layer's home. Busy home/staging merely delays prefetch;
                # never allocate a temporary extra layer to preserve overlap.
                _bucket_live_trace(f"层空间或 CPU Staging 忙，延后预取 | Bucket：{bucket_index}")
                break
            self._prefetch_cursor_position += 1

    def _cancel_pending_uses(self) -> None:
        # ------------------------------- 取消异常执行域引用状态 -------------------------------

        # 异常重置时丢弃全部 use 到 Bucket 序列映射。
        self._pending_uses.clear()

        # 同步清空按 Bucket 汇总的引用计数。
        self._pending_bucket_use_count.clear()

        # 标记 Forward 已关闭，防止后续正常 close 再处理一次。
        self._forward_closed = True

        # 标记执行域已取消，禁止 finalize 重复修改 Manager 索引。
        self._finalized = True

    def _finalize_if_complete(self) -> None:
        # ------------------------------- 校验并提交执行域完成 -------------------------------

        # 只有 Forward 已关闭且没有待反向 use 的执行域才能 finalize。
        if self._finalized or not self._forward_closed or self._pending_uses:
            return

        # 先提交本地 finalized，保证后续回调不会重复进入。
        self._finalized = True

        # 从 Manager 的待反向执行域索引中移除当前对象。
        self.manager.finish_execution(self)
