from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from collections.abc import Iterable

import torch

from guipilot.training.cpu_adamw_fused import (
    adamw_bf16_grad_fp32_master_,
    adamw_bf16_grad_fp32_master_tensors_,
    fused_cpu_adamw_available,
)
from guipilot.training.parameter_store import CpuMasterParameterStore


@dataclass(frozen=True, slots=True)
class CpuAdamWConfig:
    # learning_rate 是 CPU AdamW 更新 CPU master 参数时使用的基础步长。
    learning_rate: float = 1e-4
    # beta1 是一阶动量 exp_avg 的指数衰减系数。
    beta1: float = 0.9
    # beta2 是二阶动量 exp_avg_sq 的指数衰减系数。
    beta2: float = 0.999
    # eps 加到分母上，避免二阶矩开方后除零。
    eps: float = 1e-8
    # weight_decay 为解耦权重衰减系数，0 表示关闭衰减。
    weight_decay: float = 0.0
    # update_chunk_numel 控制每个 CPU 更新任务处理多少参数元素。
    update_chunk_numel: int = 16_777_216
    # validate_gradients 为 True 时额外检查梯度有限性，主要用于调试。
    validate_gradients: bool = False

    def validate(self) -> None:
        # 学习率必须为正，否则参数不会按有效方向更新。
        if self.learning_rate <= 0:
            # 非正学习率属于训练配置错误。
            raise ValueError("learning_rate must be positive")
        # beta1 必须在 [0, 1)，保证一阶动量指数平均收敛。
        if not 0 <= self.beta1 < 1:
            # beta1 越界会破坏 Adam 偏置修正公式。
            raise ValueError("beta1 must be in [0, 1)")
        # beta2 必须在 [0, 1)，保证二阶动量指数平均收敛。
        if not 0 <= self.beta2 < 1:
            # beta2 越界会让分母估计失效。
            raise ValueError("beta2 must be in [0, 1)")
        # eps 必须为正，保证分母稳定项有效。
        if self.eps <= 0:
            # 非正 eps 可能导致除零或反向放大。
            raise ValueError("eps must be positive")
        # weight_decay 可以为 0，但不能为负。
        if self.weight_decay < 0:
            # 负衰减会把正则化语义反转，不属于当前训练规范。
            raise ValueError("weight_decay cannot be negative")
        # chunk 大小必须为正，保证 range(0, numel, chunk) 能推进。
        if self.update_chunk_numel <= 0:
            # 非正 chunk 会导致更新任务无法划分。
            raise ValueError("update_chunk_numel must be positive")


@dataclass(frozen=True, slots=True)
class CpuAdamWUpdateSummary:
    # updated_tensors 是本次更新涉及的参数张量数量。
    updated_tensors: int
    # updated_params 是本次更新涉及的参数元素总数。
    updated_params: int
    # step 是 CPU AdamW 状态更新后的全局 optimizer 步号。
    step: int
    # task_count 是按 chunk 划分出的 CPU 更新任务数量。
    task_count: int = 0
    # worker_count 是本次并行更新实际使用的 worker 数。
    worker_count: int = 0
    # update_chunk_numel 是本次任务划分使用的 chunk 元素数。
    update_chunk_numel: int = 0


@dataclass(slots=True)
class _CpuAdamWScratch:
    # capacity_numel 是当前线程 scratch buffer 可容纳的最大元素数。
    capacity_numel: int
    # grad_fp32: [capacity_numel]，保存当前 chunk 的 fp32 梯度副本。
    grad_fp32: torch.Tensor
    # param_fp32 只供非 fp32 master 兼容路径使用；生产 fp32 master 保持 None，避免每个 worker 浪费一块大缓冲。
    param_fp32: torch.Tensor | None
    # denom: [capacity_numel]，保存 AdamW 分母 sqrt(v_hat)+eps。
    denom: torch.Tensor


@dataclass(frozen=True, slots=True)
class _CpuAdamWStepScalars:
    # step_size 是完成 beta1 偏置修正后的有效学习率。
    step_size: float
    # bias_correction2_sqrt 是二阶矩偏置修正的平方根。
    bias_correction2_sqrt: float
    # weight_decay_scale 是解耦衰减乘子；None 表示不执行权重衰减。
    weight_decay_scale: float | None


class CpuAdamWStateStore:
    """按参数名维护 CPU AdamW 状态。"""

    def __init__(
            self,
            parameter_store: CpuMasterParameterStore,
            names: Iterable[str],
            config: CpuAdamWConfig = CpuAdamWConfig(),
    ) -> None:
        # 先校验 optimizer 超参数，避免构造出不可更新的状态。
        config.validate()

        # parameter_store 持有 CPU master 参数，AdamW 会原地更新这些张量。
        self.parameter_store = parameter_store

        # names 固定该 CPU optimizer 管理的参数名顺序。
        self.names = tuple(names)

        # CPU optimizer 至少要管理一个参数，否则没有更新对象。
        if not self.names:
            # 空参数集合通常来自窗口选择或参数名过滤错误。
            raise ValueError("CpuAdamWStateStore requires at least one parameter name")

        # _name_set 用于快速验证传入梯度是否属于本 optimizer。
        self._name_set = frozenset(self.names)

        # _parameter_tensors 保存参数名到 CPU master 张量的引用。
        self._parameter_tensors: dict[str, torch.Tensor] = {}

        # _parameter_shapes 保存每个参数的原始形状，用于梯度形状校验。
        self._parameter_shapes: dict[str, tuple[int, ...]] = {}

        # _parameter_numels 保存每个参数的元素数，用于 chunk 划分。
        self._parameter_numels: dict[str, int] = {}

        # 遍历管理参数，把 store 中的张量和形状缓存到本 optimizer。
        for name in self.names:
            # tensor 是 CPU master 参数，形状与模型参数一致。
            tensor = parameter_store.tensor(name)

            # 保存张量引用，后续 chunk 更新会原地写回该张量。
            self._parameter_tensors[name] = tensor

            # 保存形状，例如 [out, in] 或 [vocab, hidden]。
            self._parameter_shapes[name] = tuple(tensor.shape)

            # 保存元素数，避免每次划分 chunk 都重新读取 tensor.numel()。
            self._parameter_numels[name] = int(tensor.numel())

        # 保存已校验的配置对象。
        self.config = config

        # _step 是 AdamW 的 optimizer step 计数。
        self._step = 0
        self._parameter_steps = {name:0 for name in self.names}
        self._parameter_last_global_update = {name:-1 for name in self.names}
        self._named_step_scalars: dict[int, _CpuAdamWStepScalars] = {}

        # _bucket_exp_avg_flat 保存 bucket-aligned 一阶动量连续 storage，生产 fp32 master 路径会启用。
        self._bucket_exp_avg_flat: dict[int, torch.Tensor] = {}

        # _bucket_exp_avg_sq_flat 保存 bucket-aligned 二阶动量连续 storage。
        self._bucket_exp_avg_sq_flat: dict[int, torch.Tensor] = {}

        # _bucket_managed_names 记录每个 bucket 中由当前 optimizer 管理的参数名。
        self._bucket_managed_names: dict[int, tuple[str, ...]] = {}

        # _dense_fp32_bucket_indices 只记录可按完整 flat storage 更新且不存在对齐空洞的 FP32 bucket。
        self._dense_fp32_bucket_indices: set[int] = set()

        # _exp_avg/_exp_avg_sq: 每个参数一个 fp32 动量 view；生产路径中这些 view 指向 bucket storage。
        self._exp_avg, self._exp_avg_sq = self._allocate_moment_tensors()

        # _parallel_executor 延迟创建，只有并行更新时才占用线程池。
        self._parallel_executor: ThreadPoolExecutor | None = None

        # _parallel_executor_workers 记录当前线程池容量，便于复用或重建。
        self._parallel_executor_workers = 0

        # _parallel_executor_lock 保护线程池创建和替换。
        self._parallel_executor_lock = threading.Lock()

        # _thread_local 为每个 worker 保存独立 scratch，避免线程间共享工作区。
        self._thread_local = threading.local()

    @property
    def step(self) -> int:
        # 返回当前 AdamW step，供 checkpoint 和测试读取。
        return self._step

    @property
    def state_tensor_count(self) -> int:
        # 每个参数有 exp_avg 和 exp_avg_sq 两个状态张量。
        return len(self._exp_avg) * 2

    @property
    def state_numel(self) -> int:
        # 状态元素总数等于一阶动量元素数的两倍。
        return sum(tensor.numel() for tensor in self._exp_avg.values()) * 2

    def state_tensor_views(self) -> dict[str, torch.Tensor]:
        # 返回现有 moment view 的轻量映射；checkpoint writer 直接分片读取，不 clone 全量状态。
        tensors: dict[str, torch.Tensor] = {}
        for name in self.names:
            tensors[f"exp_avg.{name}"] = self._exp_avg[name]
            tensors[f"exp_avg_sq.{name}"] = self._exp_avg_sq[name]
        return tensors

    @property
    def parameter_steps(self) -> dict[str, int]:
        return dict(self._parameter_steps)

    def restore_step(self, step: int, parameter_steps: dict[str, int] | None = None) -> None:
        # moment tensor 原位恢复完成后单独恢复 AdamW bias-correction step。
        resolved_step = int(step)
        if resolved_step < 0:
            raise ValueError("optimizer step cannot be negative")
        resolved = ({name:resolved_step for name in self.names} if parameter_steps is None else dict(parameter_steps))
        if (set(resolved) != set(self.names) or any(type(value) is not int or not 0 <= value <= resolved_step
                for value in resolved.values())):
            raise ValueError("per-parameter Adam steps must cover the active names within the global step")
        self._step = resolved_step
        self._parameter_steps = resolved
        self._parameter_last_global_update = {name:resolved_step if value else -1 for name,value in resolved.items()}
        self._named_step_scalars.clear()

    def _advance_parameter_steps(self, names, advance_step):
        if advance_step:
            self._step += 1
            for name in names:
                self._parameter_steps[name] += 1
                self._parameter_last_global_update[name] = self._step
        else:
            # The legacy chunk API may supply different parameter tensors in
            # separate calls belonging to one global optimizer update.
            for name in names:
                if self._parameter_last_global_update[name] != self._step:
                    self._parameter_steps[name] += 1
                    self._parameter_last_global_update[name] = self._step
        self._named_step_scalars.clear()

    def _parameter_scalars(self, name):
        step = self._parameter_steps[name]
        if step not in self._named_step_scalars:
            self._named_step_scalars[step] = self._step_scalars(step=step)
        return self._named_step_scalars[step]

    def apply_gradients(self, gradients: dict[str, torch.Tensor], *,
                        advance_step: bool = True) -> CpuAdamWUpdateSummary:
        # 先确认所有梯度名都由当前 CPU optimizer 管理。
        self._validate_gradient_names(gradients)
        # 空梯度表示当前 step 没有可更新参数，直接返回零更新摘要。
        if not gradients:
            # 不推进 step，保持 AdamW 状态和调用前一致。
            return CpuAdamWUpdateSummary(
                updated_tensors=0,
                updated_params=0,
                step=self._step,
                update_chunk_numel=self.config.update_chunk_numel,
            )
        # 不推进 step 时必须已经有历史 step，否则偏置修正分母无定义。
        if not advance_step and self._step <= 0:
            # 该模式通常用于梯度累积后的重复应用，首步不能关闭推进。
            raise ValueError("advance_step=False requires an existing optimizer step")
        # 调试模式下检查梯度是否全为有限值。
        if self.config.validate_gradients:
            # 非有限梯度会让 CPU master 参数不可恢复，必须在更新前失败。
            _validate_finite_gradients(gradients)

        # 正常 optimizer step 需要先推进 step 计数，再计算偏置修正。
        self._advance_parameter_steps(gradients, advance_step)
        # scalars 保存本 step 共享的学习率和偏置修正标量。
        scalars = self._step_scalars()
        # updated_tensors 统计本次实际应用梯度的参数张量数。
        updated_tensors = 0
        # updated_params 统计本次实际更新的参数元素数。
        updated_params = 0
        # task_count 统计串行路径按 chunk 处理的任务数量。
        task_count = 0
        # 串行遍历每个梯度张量并应用 AdamW。
        for name, gradient in gradients.items():
            # expected_shape 是 CPU master 参数形状。
            expected_shape = self._parameter_shapes[name]
            # 梯度形状必须与参数形状完全一致。
            if tuple(gradient.shape) != expected_shape:
                # 形状不一致时不能广播或截断更新。
                raise ValueError(
                    f"Gradient shape mismatch for {name}: grad={tuple(gradient.shape)} param={expected_shape}")
            # 将该参数梯度按 chunk 应用到 CPU master 参数。
            self._apply_one(name, gradient, scalars)
            # 成功更新一个参数张量后计数。
            updated_tensors += 1
            # 累计该参数元素数。
            updated_params += self._parameter_numels[name]
            # 累计该参数被划分出的 chunk 数。
            task_count += _chunk_count(self._parameter_numels[name], self.config.update_chunk_numel)

        # 返回串行更新摘要，worker_count=1 表示没有并行线程池。
        return CpuAdamWUpdateSummary(
            updated_tensors=updated_tensors,
            updated_params=updated_params,
            step=self._step,
            task_count=task_count,
            worker_count=1,
            update_chunk_numel=self.config.update_chunk_numel,
        )

    def apply_gradients_parallel(
            self,
            gradients: dict[str, torch.Tensor],
            *,
            gradients_prevalidated: bool = False,
            advance_step: bool = True,
            max_workers: int | None = None,
            update_chunk_numel: int | None = None,
    ) -> CpuAdamWUpdateSummary:
        # 并行路径同样先验证梯度名是否属于当前 optimizer。
        self._validate_gradient_names(gradients)
        # 空梯度无需创建线程池，也不推进 step。
        if not gradients:
            # 返回零更新摘要，保持配置里的默认 chunk 大小。
            return CpuAdamWUpdateSummary(
                updated_tensors=0,
                updated_params=0,
                step=self._step,
                update_chunk_numel=self.config.update_chunk_numel,
            )
        # 不推进 step 时必须已有 step，否则 Adam 偏置修正没有合法状态。
        if not advance_step and self._step <= 0:
            # 首次更新不能关闭 step 推进。
            raise ValueError("advance_step=False requires an existing optimizer step")
        # 调试模式下在 CPU 更新前检查梯度有限性。
        # 调用方只有在同一批梯度已经完整通过有限性检查后才能跳过这里的 CPU 扫描。
        if self.config.validate_gradients and not gradients_prevalidated:
            # 非有限梯度直接中断，避免写坏 CPU master。
            _validate_finite_gradients(gradients)

        # prepared 保存已经 detach 且位于 CPU 的梯度张量。
        prepared: dict[str, torch.Tensor] = {}
        # updated_params 统计本次并行更新涉及的参数元素总数。
        updated_params = 0
        # 逐个梯度完成形状校验和 CPU 迁移准备。
        for name, gradient in gradients.items():
            # expected_shape 是对应参数的完整形状。
            expected_shape = self._parameter_shapes[name]
            # 梯度必须与参数形状一致，不能依赖广播更新。
            if tuple(gradient.shape) != expected_shape:
                # 形状错误直接失败，防止 chunk flatten 后悄悄错位。
                raise ValueError(
                    f"Gradient shape mismatch for {name}: grad={tuple(gradient.shape)} param={expected_shape}")
            # detach 切断 autograd 图，CPU optimizer 只消费数值梯度。
            grad = gradient.detach()
            # 如果梯度还在 GPU，则先迁移到 CPU。
            if grad.device.type != "cpu":
                # non_blocking=True 允许 pinned D2H 路径与计算重叠。
                grad = grad.to(device="cpu", non_blocking=True)
            # 保存准备好的 CPU 梯度。
            prepared[name] = grad
            # 累计该参数元素数。
            updated_params += self._parameter_numels[name]

        # 需要推进 step 时，在并行任务创建前统一更新 step。
        self._advance_parameter_steps(prepared, advance_step)
        # scalars 保存本 step 所有 chunk 共享的偏置修正和衰减标量。
        scalars = self._step_scalars()

        # 生产热路径：CPU fp32 master/m/v + CPU bf16 gradient 时，一次 C++ 调用更新整组张量。
        if self._can_apply_fused_cpu_adamw(prepared):
            self._apply_fused_cpu_adamw_tensors(prepared, scalars)
            return CpuAdamWUpdateSummary(
                updated_tensors=len(prepared),
                updated_params=updated_params,
                step=self._step,
                task_count=len(prepared),
                worker_count=torch.get_num_threads(),
                update_chunk_numel=0,
            )

        # chunk 使用调用方覆盖值，否则使用配置默认值。
        chunk = update_chunk_numel if update_chunk_numel is not None else self.config.update_chunk_numel
        # chunk 必须为正，保证任务划分能向前推进。
        if chunk <= 0:
            # 非正 chunk 是调用方配置错误。
            raise ValueError("update_chunk_numel must be positive")
        # tasks 保存每个并行任务的参数名和 flatten 后的 [start, end) 区间。
        tasks: list[tuple[str, int, int]] = []
        # 按参数生成 chunk 任务。
        for name in prepared:
            # parameter_numel 是当前参数 flatten 后的一维长度。
            parameter_numel = self._parameter_numels[name]
            # 每个任务覆盖 [start, end)，最后一个 chunk 可短于 chunk。
            tasks.extend(
                (name, start, min(start + chunk, parameter_numel))
                for start in range(0, parameter_numel, chunk)
            )

        # 根据任务数和 CPU 核心数选择 worker 数。
        worker_count = _choose_cpu_adam_workers(len(tasks), max_workers=max_workers)
        # worker<=1 时直接串行执行，避免线程池开销超过收益。
        if worker_count <= 1:
            # 串行执行每个 chunk 更新。
            for name, start, end in tasks:
                # _apply_chunk 更新 prepared[name] 的 [start, end) 区间。
                self._apply_chunk(name, prepared[name], start, end, scalars)
        # 多 worker 时复用或创建线程池。
        else:
            # 获取满足 worker_count 的线程池。
            executor = self._executor_for_workers(worker_count)
            # 把任务按 worker 数拆成多个任务组，减少 submit 次数。
            task_groups = _partition_tasks(tasks, worker_count)
            # 每个任务组提交给一个 worker 顺序执行组内 chunk。
            futures = [executor.submit(self._apply_task_group, group, prepared, scalars) for group in task_groups if
                       group]
            # 等待所有 worker 完成，异常会在 result() 处重新抛出。
            for future in futures:
                # 阻塞直到当前任务组完成。
                future.result()

        # 返回并行更新摘要，包含实际 worker 数和 chunk 数。
        return CpuAdamWUpdateSummary(
            updated_tensors=len(prepared),
            updated_params=updated_params,
            step=self._step,
            task_count=len(tasks),
            worker_count=worker_count,
            update_chunk_numel=chunk,
        )

    def apply_bucketed_gradients_parallel(
            self,
            gradients: dict[str, torch.Tensor],
            *,
            gradient_bucket_storages: dict[int, torch.Tensor],
            gradients_prevalidated: bool = False,
            advance_step: bool = True,
            max_workers: int | None = None,
            update_chunk_numel: int | None = None,
    ) -> CpuAdamWUpdateSummary:
        # 没有 bucket state 时退回普通路径；普通路径仍保持数值正确。
        if not self._bucket_exp_avg_flat:
            return self.apply_gradients_parallel(
                gradients,
                advance_step=advance_step,
                max_workers=max_workers,
                update_chunk_numel=update_chunk_numel,
                gradients_prevalidated=gradients_prevalidated,
            )
        # 并行路径同样先验证梯度名是否属于当前 optimizer。
        self._validate_gradient_names(gradients)
        if not gradients:
            return CpuAdamWUpdateSummary(
                updated_tensors=0,
                updated_params=0,
                step=self._step,
                update_chunk_numel=self.config.update_chunk_numel,
            )
        if not advance_step and self._step <= 0:
            raise ValueError("advance_step=False requires an existing optimizer step")
        # 生产训练已在 GPU 上聚合检查全部梯度；该显式标记避免 D2H 后再做一次等体积 CPU 扫描。
        if self.config.validate_gradients and not gradients_prevalidated:
            _validate_finite_gradients(gradients)

        prepared: dict[str, torch.Tensor] = {}
        updated_params = 0
        for name, gradient in gradients.items():
            expected_shape = self._parameter_shapes[name]
            if tuple(gradient.shape) != expected_shape:
                raise ValueError(
                    f"Gradient shape mismatch for {name}: grad={tuple(gradient.shape)} param={expected_shape}")
            grad = gradient.detach()
            if grad.device.type != "cpu":
                grad = grad.to(device="cpu", non_blocking=True)
            prepared[name] = grad
            updated_params += self._parameter_numels[name]

        self._advance_parameter_steps(prepared, advance_step)
        scalars = self._step_scalars()

        chunk = update_chunk_numel if update_chunk_numel is not None else self.config.update_chunk_numel
        if chunk <= 0:
            raise ValueError("update_chunk_numel must be positive")

        remaining = set(prepared)
        bucket_tasks: list[tuple[int, int, int]] = []
        for bucket_index, bucket_names in self._bucket_managed_names.items():
            if bucket_index not in gradient_bucket_storages:
                continue
            if not bucket_names or any(name not in remaining for name in bucket_names):
                continue
            if not self._can_update_entire_bucket(bucket_index, bucket_names, gradient_bucket_storages[bucket_index]):
                continue
            bucket_numel = int(self._bucket_exp_avg_flat[bucket_index].numel())
            bucket_tasks.extend(
                (bucket_index, start, min(start + chunk, bucket_numel))
                for start in range(0, bucket_numel, chunk)
            )
            remaining.difference_update(bucket_names)

        parameter_tasks: list[tuple[str, int, int]] = []
        for name in prepared:
            if name not in remaining:
                continue
            parameter_numel = self._parameter_numels[name]
            parameter_tasks.extend(
                (name, start, min(start + chunk, parameter_numel))
                for start in range(0, parameter_numel, chunk)
            )

        task_count = len(bucket_tasks) + len(parameter_tasks)
        worker_count = _choose_cpu_adam_workers(task_count, max_workers=max_workers)
        if worker_count <= 1:
            for bucket_index, start, end in bucket_tasks:
                self._apply_bucket_chunk(bucket_index, gradient_bucket_storages[bucket_index], start, end, scalars)
            for name, start, end in parameter_tasks:
                self._apply_chunk(name, prepared[name], start, end, scalars)
        else:
            executor = self._executor_for_workers(worker_count)
            task_groups = _partition_mixed_tasks(bucket_tasks, parameter_tasks, worker_count)
            futures = [
                executor.submit(self._apply_mixed_task_group, group, prepared, gradient_bucket_storages, scalars)
                for group in task_groups
                if group
            ]
            for future in futures:
                future.result()

        return CpuAdamWUpdateSummary(
            updated_tensors=len(prepared),
            updated_params=updated_params,
            step=self._step,
            task_count=task_count,
            worker_count=worker_count,
            update_chunk_numel=chunk,
        )

    def close(self) -> None:
        # 线程池状态修改需要加锁，避免其他线程同时创建 executor。
        with self._parallel_executor_lock:
            # 取出旧 executor，锁内先从对象状态中摘除。
            executor = self._parallel_executor
            # 清空 executor 引用，后续并行更新会重新创建。
            self._parallel_executor = None
            # 清空 worker 记录，保持状态一致。
            self._parallel_executor_workers = 0
        # 锁外关闭线程池，避免 shutdown 阻塞期间占用状态锁。
        try:
            if executor is not None:
                # 等待已提交任务完成，确保没有线程仍在访问参数状态。
                executor.shutdown(wait=True)
        finally:
            # shutdown 异常也不能让当前线程继续持有大块 fp32 scratch。
            self._thread_local = threading.local()

    def _can_apply_fused_cpu_adamw(self, gradients: dict[str, torch.Tensor]) -> bool:
        if len({self._parameter_steps[name] for name in gradients}) != 1:
            return False
        # 当前 fused C++ prototype 在本机 128M 参数热测慢于 PyTorch 多算子路径，默认不进入生产训练。
        if os.environ.get("GUIPILOT_CPU_ADAMW_FUSED") != "1":
            return False
        # C++ fused op 只覆盖生产路径；扩展不可用时保留现有 Python 实现供测试/开发环境使用。
        if not fused_cpu_adamw_available():
            return False
        # 逐个张量确认 dtype/device/layout 符合 fused kernel 的硬约束。
        for name, gradient in gradients.items():
            parameter = self._parameter_tensors[name]
            exp_avg = self._exp_avg[name]
            exp_avg_sq = self._exp_avg_sq[name]
            if parameter.device.type != "cpu" or gradient.device.type != "cpu":
                return False
            if parameter.dtype != torch.float32 or gradient.dtype != torch.bfloat16:
                return False
            if exp_avg.dtype != torch.float32 or exp_avg_sq.dtype != torch.float32:
                return False
            if not parameter.is_contiguous() or not gradient.is_contiguous():
                return False
            if not exp_avg.is_contiguous() or not exp_avg_sq.is_contiguous():
                return False
        return True

    def _apply_fused_cpu_adamw_tensors(
            self,
            gradients: dict[str, torch.Tensor],
            scalars: _CpuAdamWStepScalars,
    ) -> None:
        # 整组张量展平成 [P] 视图后一次传入 C++，减少 Python chunk 调度和多次算子启动。
        names = tuple(gradients)
        scalars = self._parameter_scalars(names[0])
        parameters = [self._parameter_tensors[name].view(-1) for name in names]
        gradient_tensors = [gradients[name].view(-1) for name in names]
        exp_avgs = [self._exp_avg[name].view(-1) for name in names]
        exp_avg_sqs = [self._exp_avg_sq[name].view(-1) for name in names]
        adamw_bf16_grad_fp32_master_tensors_(
            parameters=parameters,
            gradients=gradient_tensors,
            exp_avgs=exp_avgs,
            exp_avg_sqs=exp_avg_sqs,
            beta1=self.config.beta1,
            beta2=self.config.beta2,
            eps=self.config.eps,
            step_size=scalars.step_size,
            bias_correction2_sqrt=scalars.bias_correction2_sqrt,
            weight_decay_scale=scalars.weight_decay_scale,
        )

    def _executor_for_workers(self, worker_count: int) -> ThreadPoolExecutor:
        # 该 helper 只服务并行路径，因此 worker_count 必须大于 1。
        if worker_count <= 1:
            # 单 worker 路径不应创建线程池。
            raise ValueError("worker_count must be greater than one")
        # 加锁检查是否已有可复用线程池。
        with self._parallel_executor_lock:
            # 现有线程池 worker 数足够时直接复用，避免反复创建线程。
            if self._parallel_executor is not None and self._parallel_executor_workers >= worker_count:
                # 返回已有 executor，保持 worker 线程和 scratch 复用。
                return self._parallel_executor
            # old_executor 延迟到锁外关闭，避免 shutdown 阻塞其他状态操作。
            old_executor = self._parallel_executor
            # 创建新的线程池，线程名便于在调试器中识别 CPU Adam worker。
            new_executor = ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="gui-cpu-adam")
            # 发布新线程池给后续调用复用。
            self._parallel_executor = new_executor
            # 记录新线程池容量。
            self._parallel_executor_workers = worker_count
        # 旧线程池存在时，在锁外等待其任务结束并释放线程。
        if old_executor is not None:
            # wait=True 保证不会有旧 worker 继续访问 optimizer 状态。
            old_executor.shutdown(wait=True)
        # 返回新创建的线程池。
        return new_executor

    def _validate_gradient_names(self, gradients: dict[str, torch.Tensor]) -> None:
        # unexpected 收集当前 optimizer 未管理却出现在 gradients 中的参数名。
        unexpected = [name for name in gradients if name not in self._name_set]
        # 任何未知梯度都可能导致写错 CPU master 参数，必须拒绝。
        if unexpected:
            # 错误信息列出所有未知参数，便于定位梯度收集逻辑。
            raise KeyError(f"Gradient names are not managed by this optimizer: {sorted(unexpected)}")

    def _allocate_moment_tensors(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        # 只有 fp32 CPU master 可以与参数 bucket 使用完全一致的元素布局。
        if self._can_allocate_bucket_moments():
            # 快路径让 exp_avg/exp_avg_sq 与参数 bucket 一样按连续 storage 分配，方便整 bucket AdamW 更新。
            return self._allocate_bucket_moment_tensors()

        # 非 fp32 master：仍按参数单独分配 m/v。
        # exp_avg 是 AdamW 的一阶矩 m，形状逐参数对齐，dtype 固定为 fp32。
        exp_avg = {
            # zeros_like 只复用参数 shape，不复用参数 dtype；优化器状态必须保持 fp32 精度。
            name: torch.zeros_like(self._parameter_tensors[name], dtype=torch.float32, device="cpu")
            for name in self.names
        }

        # exp_avg_sq 是 AdamW 的二阶矩 v，和 exp_avg 一样按参数名暴露。
        exp_avg_sq = {
            # 非 bucket 路径下每个参数各自拥有独立 storage，不参与整 bucket fused 更新。
            name: torch.zeros_like(self._parameter_tensors[name], dtype=torch.float32, device="cpu")
            for name in self.names
        }

        # 返回两个同 key 字典，后续 optimizer 按参数名同时取 m/v/state。
        return exp_avg, exp_avg_sq

    def _can_allocate_bucket_moments(self) -> bool:
        # 没有连续 bucket storage 时无法对齐 m/v。
        if not self.parameter_store.bucket_storages:
            return False

        # bucket moment 需要所有 CPU master 参数都是 fp32。
        return all(tensor.device.type == "cpu" and
                   tensor.dtype == torch.float32
                   for tensor in self._parameter_tensors.values())

    def _allocate_bucket_moment_tensors(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        # exp_avg/exp_avg_sq dict 仍按参数名暴露，但每个值是连续 bucket storage 的 view。
        exp_avg: dict[str, torch.Tensor] = {}

        # exp_avg_sq 与 exp_avg 使用同一套 bucket layout，但拥有独立的二阶矩 storage。
        exp_avg_sq: dict[str, torch.Tensor] = {}

        # name_set 用于过滤当前 optimizer 管理的参数，避免处理同 bucket 中其它不可见参数。
        name_set = set(self.names)

        # 按 CPU master bucket 顺序分配 m/v，保证 optimizer 状态与参数 bucket 一一对应。
        for bucket_index in self.parameter_store.bucket_indices_for_names(self.names):
            # storage 是 CPU master 参数 bucket 的 uint8 底层 storage。
            storage = self.parameter_store.bucket_storage(bucket_index)

            # bucket_specs 包含该 bucket 的完整布局，不能只检查当前 optimizer 管理的参数子集。
            bucket_specs = self.parameter_store.bucket_tensor_specs(bucket_index)

            # fp32 参数 bucket 的字节数必须能整除 4，否则不能按 fp32 flat tensor 建 view。
            if storage.numel() % torch.empty((), dtype=torch.float32).element_size() != 0:
                raise RuntimeError(f"Parameter bucket {bucket_index} is not fp32 aligned")

            # bucket_numel 是当前 bucket 按 fp32 元素解释后的长度。
            bucket_numel = storage.numel() // torch.empty((), dtype=torch.float32).element_size()

            # exp_avg_flat 是当前 bucket 的一阶矩连续 storage。
            exp_avg_flat = torch.zeros(bucket_numel, dtype=torch.float32, device="cpu")

            # exp_avg_sq_flat 是当前 bucket 的二阶矩连续 storage。
            exp_avg_sq_flat = torch.zeros(bucket_numel, dtype=torch.float32, device="cpu")

            # bucket_names 记录本 optimizer 在该 bucket 内实际管理的参数顺序。
            bucket_names: list[str] = []

            # dense_end_bytes 从 0 连续推进；任一 offset 空洞都会禁止后续整 bucket AdamW 快路径。
            dense_end_bytes = 0
            dense_fp32_layout = True

            # 遍历 bucket 内参数 spec，用参数 offset 在 m/v flat storage 上切 view。
            for spec in bucket_specs:
                # 整 bucket 更新要求所有参数都是 FP32 且按字节首尾相接。
                if spec.dtype != torch.float32 or spec.offset_bytes != dense_end_bytes:
                    dense_fp32_layout = False
                dense_end_bytes = spec.offset_bytes + spec.num_bytes

                if spec.name not in name_set:
                    # 同一 bucket 中不属于当前 optimizer 的参数不分配 moment view。
                    continue

                if spec.dtype != torch.float32:
                    # bucket moment 快路径要求参数 bucket 自身也是 fp32。
                    raise RuntimeError(f"Bucket moment layout requires fp32 parameter: {spec.name}")

                # offset_bytes 转成 fp32 元素偏移，和 exp_avg_flat/exp_avg_sq_flat 对齐。
                offset = spec.offset_bytes // torch.empty((), dtype=torch.float32).element_size()

                # 一阶矩 view 与参数 shape 一致，但底层来自 exp_avg_flat。
                exp_avg[spec.name] = exp_avg_flat[offset: offset + spec.numel].view(spec.shape)

                # 二阶矩 view 与参数 shape 一致，但底层来自 exp_avg_sq_flat。
                exp_avg_sq[spec.name] = exp_avg_sq_flat[offset: offset + spec.numel].view(spec.shape)

                # 记录该参数名，后续 bucket update 可按该顺序处理。
                bucket_names.append(spec.name)

            # 保存当前 bucket 的一阶矩 flat storage，防止 view 悬空，也供整 bucket fused 更新使用。
            self._bucket_exp_avg_flat[bucket_index] = exp_avg_flat

            # 保存当前 bucket 的二阶矩 flat storage。
            self._bucket_exp_avg_sq_flat[bucket_index] = exp_avg_sq_flat

            # 保存当前 bucket 中受本 optimizer 管理的参数名。
            self._bucket_managed_names[bucket_index] = tuple(bucket_names)

            # storage 末尾也必须恰好等于最后一个参数末尾；尾部 padding 同样不能当成参数元素更新。
            if dense_fp32_layout and dense_end_bytes == int(storage.numel()):
                self._dense_fp32_bucket_indices.add(bucket_index)

        # 返回按参数名索引的 m/v view 字典，外部逻辑无需关心底层是否 bucket 化。
        return exp_avg, exp_avg_sq

    def _step_scalars(self, *, step: int | None = None) -> _CpuAdamWStepScalars:
        # cfg 是当前 optimizer 超参数的局部引用。
        cfg = self.config
        actual_step = self._step if step is None else step
        # bias_correction1 = 1 - beta1^step，用于一阶动量偏置修正。
        bias_correction1 = 1 - cfg.beta1 ** actual_step
        # bias_correction2 = 1 - beta2^step，用于二阶动量偏置修正。
        bias_correction2 = 1 - cfg.beta2 ** actual_step
        # 返回本 step 共享的标量，避免每个 chunk 重复计算幂运算。
        return _CpuAdamWStepScalars(
            step_size=cfg.learning_rate / bias_correction1,
            bias_correction2_sqrt=bias_correction2 ** 0.5,
            weight_decay_scale=(1 - cfg.learning_rate * cfg.weight_decay) if cfg.weight_decay else None,
        )

    def _apply_one(self, name: str, gradient: torch.Tensor, scalars: _CpuAdamWStepScalars) -> None:
        # detach 切断 autograd 图，CPU AdamW 只处理数值梯度。
        grad = gradient.detach()
        # 如果梯度仍在 GPU，先迁移到 CPU。
        if grad.device.type != "cpu":
            # non_blocking=True 配合 pinned 梯度可减少 D2H 等待。
            grad = grad.to(device="cpu", non_blocking=True)
        # chunk 是当前配置的单任务参数元素数。
        chunk = self.config.update_chunk_numel
        # parameter_numel 是该参数 flatten 后的一维长度。
        parameter_numel = self._parameter_numels[name]
        # 按 [start, end) 连续区间逐块更新参数。
        for start in range(0, parameter_numel, chunk):
            # 每个 chunk 独立执行 AdamW 公式，最后一个 chunk 可短于 chunk。
            self._apply_chunk(name, grad, start, min(start + chunk, parameter_numel), scalars)

    def _apply_task_group(
            self,
            tasks: tuple[tuple[str, int, int], ...],
            gradients: dict[str, torch.Tensor],
            scalars: _CpuAdamWStepScalars,
    ) -> None:
        # 任务组内按顺序执行 chunk，避免同一 worker 内额外同步。
        for name, start, end in tasks:
            # 对指定参数的 [start, end) 区间执行 AdamW 更新。
            self._apply_chunk(name, gradients[name], start, end, scalars)

    def _apply_mixed_task_group(
            self,
            tasks: tuple[tuple[str, int | str, int, int], ...],
            gradients: dict[str, torch.Tensor],
            gradient_bucket_storages: dict[int, torch.Tensor],
            scalars: _CpuAdamWStepScalars,
    ) -> None:
        # mixed task 允许同一线程同时处理整 bucket chunk 和少量 fallback 参数 chunk。
        for kind, key, start, end in tasks:
            if kind == "bucket":
                self._apply_bucket_chunk(int(key), gradient_bucket_storages[int(key)], start, end, scalars)
            else:
                name = str(key)
                self._apply_chunk(name, gradients[name], start, end, scalars)

    def _can_update_entire_bucket(
            self,
            bucket_index: int,
            bucket_names: tuple[str, ...],
            gradient_bucket_storage: torch.Tensor,
    ) -> bool:
        if len({self._parameter_steps[name] for name in bucket_names}) != 1:
            return False
        # 参数、梯度和 moment 只有在完全连续且无 padding 的 FP32 布局下才能按整 bucket 展平更新。
        if bucket_index not in self._dense_fp32_bucket_indices:
            return False
        # 当前 store 可见 bucket 必须完全由当前 optimizer 管理，否则整 bucket 更新会碰到非本 optimizer 参数。
        if tuple(self.parameter_store.bucket_names(bucket_index)) != bucket_names:
            return False
        # 梯度 bucket 必须是 CPU bf16 连续 storage，并与 fp32 master bucket 元素数一致。
        if gradient_bucket_storage.device.type != "cpu" or not gradient_bucket_storage.is_contiguous():
            return False
        if gradient_bucket_storage.dtype != torch.bfloat16:
            return False
        # bucket 更新主要解决大量小张量调度开销；平均参数过大时普通 per-parameter 并行更快。
        max_avg_numel = int(os.environ.get("GUIPILOT_CPU_ADAMW_BUCKET_MAX_AVG_NUMEL", "65536"))
        if max_avg_numel > 0 and gradient_bucket_storage.numel() // max(1, len(bucket_names)) > max_avg_numel:
            return False
        return int(gradient_bucket_storage.numel()) == int(self._bucket_exp_avg_flat[bucket_index].numel())

    def _apply_bucket_chunk(
            self,
            bucket_index: int,
            gradient_bucket_storage: torch.Tensor,
            start: int,
            end: int,
            scalars: _CpuAdamWStepScalars,
    ) -> None:
        scalars = self._parameter_scalars(self._bucket_managed_names[bucket_index][0])
        # parameter_flat 是当前 bucket 的 fp32 CPU master 连续视图。
        parameter_flat = self.parameter_store.bucket_storage(bucket_index).view(torch.float32)
        # 对 bucket 的 [start, end) 连续区域应用 AdamW。
        self._apply_dense_chunk(
            parameter_flat,
            gradient_bucket_storage,
            self._bucket_exp_avg_flat[bucket_index],
            self._bucket_exp_avg_sq_flat[bucket_index],
            start,
            end,
            scalars,
        )

    def _apply_chunk(
            self,
            name: str,
            gradient: torch.Tensor,
            start: int,
            end: int,
            scalars: _CpuAdamWStepScalars,
    ) -> None:
        scalars = self._parameter_scalars(name)
        # parameter_cpu 是 CPU master 参数张量，形状与模型参数一致。
        parameter_cpu = self._parameter_tensors[name]
        # exp_avg 是该参数的一阶动量，形状与参数一致。
        exp_avg = self._exp_avg[name]
        # exp_avg_sq 是该参数的二阶动量，形状与参数一致。
        exp_avg_sq = self._exp_avg_sq[name]

        # param_flat: [P]，把任意形状参数展平成一维方便 chunk 切片。
        param_flat = parameter_cpu.view(-1)
        # grad_flat: [P]，梯度按同样布局展平成一维。
        grad_flat = gradient.view(-1)
        # exp_avg_flat: [P]，一阶动量展平成同布局一维。
        exp_avg_flat = exp_avg.view(-1)
        # exp_avg_sq_flat: [P]，二阶动量展平成同布局一维。
        exp_avg_sq_flat = exp_avg_sq.view(-1)
        # 对参数的 [start, end) 连续区域应用 AdamW。
        self._apply_dense_chunk(param_flat, grad_flat, exp_avg_flat, exp_avg_sq_flat, start, end, scalars)

    def _apply_dense_chunk(
            self,
            param_flat: torch.Tensor,
            grad_flat: torch.Tensor,
            exp_avg_flat: torch.Tensor,
            exp_avg_sq_flat: torch.Tensor,
            start: int,
            end: int,
            scalars: _CpuAdamWStepScalars,
    ) -> None:
        # cfg 是当前 optimizer 超参数的局部引用。
        cfg = self.config
        # chunk_numel 是当前 [start, end) 区间的元素数。
        chunk_numel = int(end - start)
        # master 参数已经是 fp32 时，直接在 CPU master chunk 上原地更新。
        # 当前生产 resident optimizer 是 fp32 master + bf16 grad，只需要把 grad 转 fp32 scratch。
        param_chunk = param_flat[start:end]
        grad_chunk = grad_flat[start:end]
        # exp_avg_chunk: [chunk_numel]，一阶动量当前 chunk 视图。
        exp_avg_chunk = exp_avg_flat[start:end]
        # exp_avg_sq_chunk: [chunk_numel]，二阶动量当前 chunk 视图。
        exp_avg_sq_chunk = exp_avg_sq_flat[start:end]
        # 生产热路径使用 C++ fused op：一次内存扫描内完成 bf16 梯度读取、fp32 AdamW 更新和 m/v 写回。
        if (
                os.environ.get("GUIPILOT_CPU_ADAMW_FUSED") == "1"
                and param_flat.dtype == torch.float32
                and grad_flat.dtype == torch.bfloat16
                and fused_cpu_adamw_available()
        ):
            adamw_bf16_grad_fp32_master_(
                parameter=param_chunk,
                gradient=grad_chunk,
                exp_avg=exp_avg_chunk,
                exp_avg_sq=exp_avg_sq_chunk,
                beta1=cfg.beta1,
                beta2=cfg.beta2,
                eps=cfg.eps,
                step_size=scalars.step_size,
                bias_correction2_sqrt=scalars.bias_correction2_sqrt,
                weight_decay_scale=scalars.weight_decay_scale,
            )
            return
        if param_flat.dtype == torch.float32:
            # denom: [chunk_numel]，当前线程临时工作区；只保留 Adam 分母 scratch。
            grad_fp32, _, denom = self._scratch_views(chunk_numel, include_parameter=False)
            # bf16/fp16 梯度只复制到 fp32 scratch；fp32 梯度直接使用原 chunk。
            if grad_flat.dtype != torch.float32:
                # grad_fp32: [chunk_numel]，保存当前 chunk 的 fp32 梯度工作副本。
                grad_fp32.copy_(grad_chunk)
                # 后续 AdamW 公式使用 fp32 梯度 scratch。
                grad_chunk = grad_fp32
            # 有 weight_decay 时直接对 master 参数 chunk 应用解耦衰减。
            if scalars.weight_decay_scale is not None:
                # param_chunk: [chunk_numel]，乘以 1 - lr * wd。
                param_chunk.mul_(scalars.weight_decay_scale)
        else:
            # 兼容测试或旧路径：非 fp32 master/grad 仍使用 fp32 工作副本，最后再写回目标 dtype。
            grad_fp32, param_fp32, denom = self._scratch_views(chunk_numel, include_parameter=True)
            if param_fp32 is None:
                raise RuntimeError("CPU AdamW parameter scratch was not allocated")
            # grad_fp32 接收当前 chunk 梯度，必要时从 bf16/fp16 转成 fp32。
            grad_fp32.copy_(grad_chunk)
            # param_fp32 接收当前 chunk 参数，CPU AdamW 在 fp32 工作副本上更新。
            param_fp32.copy_(param_chunk)
            # 有 weight_decay 时先对参数工作副本应用解耦衰减。
            if scalars.weight_decay_scale is not None:
                # param_fp32: [chunk_numel]，乘以 1 - lr * wd。
                param_fp32.mul_(scalars.weight_decay_scale)
            # 后续公式统一读取 fp32 梯度和 fp32 参数工作区。
            grad_chunk = grad_fp32
            param_chunk = param_fp32

        # m_t = beta1*m_{t-1} + (1-beta1)*grad。
        exp_avg_chunk.mul_(cfg.beta1).add_(grad_chunk, alpha=1 - cfg.beta1)
        # v_t = beta2*v_{t-1} + (1-beta2)*grad^2。
        exp_avg_sq_chunk.mul_(cfg.beta2).addcmul_(grad_chunk, grad_chunk, value=1 - cfg.beta2)

        # denom: [chunk_numel] = sqrt(v_t)。
        torch.sqrt(exp_avg_sq_chunk, out=denom)
        # denom: [chunk_numel] = sqrt(v_t)/sqrt(1-beta2^t) + eps。
        denom.div_(scalars.bias_correction2_sqrt).add_(cfg.eps)
        # param_chunk: [chunk_numel] -= step_size * m_t / denom。
        param_chunk.addcdiv_(exp_avg_chunk, denom, value=-scalars.step_size)
        # 兼容非 fp32 master：把 fp32 工作副本写回 CPU master 参数 chunk。
        if param_chunk.data_ptr() != param_flat[start:end].data_ptr():
            param_flat[start:end].copy_(param_chunk)

    def _scratch_views(
            self,
            numel: int,
            *,
            include_parameter: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        # scratch 至少需要一个元素，空 chunk 表示调用方区间错误。
        if numel <= 0:
            # 非正 numel 无法形成有效视图。
            raise ValueError("scratch numel must be positive")
        # 从当前线程取已有 scratch，避免多线程共享同一工作区。
        scratch = getattr(self._thread_local, "adam_scratch", None)
        # scratch 不存在或容量不足时，为当前线程重新分配。
        if scratch is None or int(scratch.capacity_numel) < numel:
            # 新 scratch 容量刚好覆盖当前 chunk，后续更小 chunk 会复用。
            scratch = _CpuAdamWScratch(
                capacity_numel=int(numel),
                grad_fp32=torch.empty(int(numel), dtype=torch.float32, device="cpu"),
                param_fp32=(
                    torch.empty(int(numel), dtype=torch.float32, device="cpu")
                    if include_parameter
                    else None
                ),
                denom=torch.empty(int(numel), dtype=torch.float32, device="cpu"),
            )
            # 把 scratch 挂到 thread local，保证每个 worker 独立复用。
            self._thread_local.adam_scratch = scratch
        elif include_parameter and scratch.param_fp32 is None:
            # 同一线程先执行过 fp32 master 热路径时，兼容路径首次使用才补充分配参数工作区。
            scratch.param_fp32 = torch.empty(
                int(scratch.capacity_numel),
                dtype=torch.float32,
                device="cpu",
            )
        # 返回当前 chunk 长度的三个 fp32 工作区视图。
        return (
            scratch.grad_fp32[:numel],
            None if scratch.param_fp32 is None else scratch.param_fp32[:numel],
            scratch.denom[:numel],
        )


def _choose_cpu_adam_workers(task_count: int, *, max_workers: int | None = None) -> int:
    # 单个或零个任务没有并行收益，直接使用 1 个 worker。
    if task_count <= 1:
        # 返回 1 表示调用方应走串行路径。
        return 1
    # max_workers 显式传入时优先尊重调用方限制。
    if max_workers is not None:
        # worker 数必须为正，0 或负数无法执行任务。
        if max_workers <= 0:
            # 直接暴露配置错误。
            raise ValueError("max_workers must be positive")
        # 实际 worker 不超过任务数，避免创建空闲线程。
        return min(max_workers, task_count)
    # 默认 worker 上限根据当前机器 CPU 核心数决定。
    worker_limit = _default_cpu_adam_worker_limit()
    # 至少返回 1，最多不超过任务数和默认上限。
    return max(1, min(task_count, worker_limit))


def _default_cpu_adam_worker_limit() -> int:
    # logical_count 是操作系统报告的逻辑 CPU 数，作为兜底上限来源。
    logical_count = os.cpu_count() or 1
    # 优先使用 psutil 获取物理核心数，减少超线程过度竞争。
    try:
        # physical_count 是物理核心数，可能在部分平台返回 None。
        import psutil

        # logical=False 表示请求物理核心数。
        physical_count = psutil.cpu_count(logical=False)
    # psutil 不可用或查询失败时退回 os.cpu_count。
    except Exception:
        # None 表示后续走逻辑核心兜底。
        physical_count = None
    # 物理核心数有效时，直接作为 CPU Adam worker 上限。
    if physical_count is not None and physical_count > 0:
        # 至少返回 1，避免异常平台返回 0。
        return max(1, int(physical_count))
    # 没有物理核心信息时，用逻辑核心数但封顶 16，避免默认过度开线程。
    return max(1, min(int(logical_count), 16))


def _chunk_count(numel: int, chunk: int) -> int:
    # numel 不能为负，负数说明参数元素统计错误。
    if numel < 0:
        # 直接失败，避免错误统计进入摘要。
        raise ValueError("numel cannot be negative")
    # chunk 必须为正，保证整数向上取整公式合法。
    if chunk <= 0:
        # 非正 chunk 无法划分任务。
        raise ValueError("chunk must be positive")
    # 零元素参数不产生任何更新 chunk。
    if numel == 0:
        # 返回 0 表示没有任务。
        return 0
    # 使用整数向上取整，计算 [0, numel) 需要多少个 chunk。
    return (int(numel) + int(chunk) - 1) // int(chunk)


def _partition_tasks(
        tasks: list[tuple[str, int, int]],
        worker_count: int,
) -> tuple[tuple[tuple[str, int, int], ...], ...]:
    # worker_count 必须为正，才能创建任务组列表。
    if worker_count <= 0:
        # 非正 worker 数是调用方调度错误。
        raise ValueError("worker_count must be positive")
    # groups 最多创建 min(worker_count, len(tasks)) 个非空候选组。
    groups: list[list[tuple[str, int, int]]] = [[] for _index in range(min(worker_count, len(tasks)))]
    # 轮询分配任务，让不同 worker 的 chunk 数尽量均衡。
    for index, task in enumerate(tasks):
        # index % len(groups) 把任务分散到各组。
        groups[index % len(groups)].append(task)
    # 返回不可变 tuple，避免提交线程池后任务组被修改。
    return tuple(tuple(group) for group in groups)


def _partition_mixed_tasks(
        bucket_tasks: list[tuple[int, int, int]],
        parameter_tasks: list[tuple[str, int, int]],
        worker_count: int,
) -> tuple[tuple[tuple[str, int | str, int, int], ...], ...]:
    # bucket task 和 parameter task 统一转换成带 kind 的任务，便于同一线程池执行。
    mixed: list[tuple[str, int | str, int, int]] = [
        ("bucket", bucket_index, start, end)
        for bucket_index, start, end in bucket_tasks
    ]
    mixed.extend(
        ("parameter", name, start, end)
        for name, start, end in parameter_tasks
    )
    # worker_count 必须为正。
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    # 空任务返回空分组。
    if not mixed:
        return ()
    # 按 worker 数轮询分配，保持与普通 task 分组策略一致。
    groups: list[list[tuple[str, int | str, int, int]]] = [
        [] for _index in range(min(worker_count, len(mixed)))
    ]
    for index, task in enumerate(mixed):
        groups[index % len(groups)].append(task)
    return tuple(tuple(group) for group in groups)


def _validate_finite_gradients(gradients: dict[str, torch.Tensor]) -> None:
    # 遍历所有梯度，检查是否包含 nan 或 inf。
    for name, gradient in gradients.items():
        # gradient.detach() 切断图；isfinite(...).all() 得到标量布尔结果。
        if not bool(torch.isfinite(gradient.detach()).all().item()):
            # 非有限梯度会污染 CPU master 和 Adam 状态，必须中断。
            raise RuntimeError(f"Non-finite gradient for {name}")
