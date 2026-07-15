from __future__ import annotations

import torch


def ensure_triton_allocator_for_cuda(device: torch.device | str) -> bool:
    # 统一解析 device，后续分支只判断标准 torch.device 类型。
    resolved_device = torch.device(device)

    # 非 CUDA 训练不需要 Triton allocator，直接返回 False 表示未安装 allocator。
    if resolved_device.type != "cuda":
        # CPU 路径没有 CUDA allocator 语义，调用方可安全忽略。
        return False

    # CUDA 训练必须先确认当前 torch 具备可用 CUDA 后端。
    if not torch.cuda.is_available():
        # 没有 CUDA 时继续配置 Triton allocator 会隐藏真实环境错误。
        raise RuntimeError("CUDA Triton allocator setup requires CUDA-enabled torch")

    # Triton 是 flash/linear 等高效算子依赖的运行时，这里不允许静默 fallback。
    try:
        # 延迟 import 让 CPU 测试环境可以导入本模块而不强制安装 Triton。
        import triton
    # Triton 不可导入时，CUDA 生产训练缺少必要运行时。
    except Exception as exc:
        # 把原始 import 异常挂到 cause，便于定位是包缺失还是 DLL 加载失败。
        raise RuntimeError("CUDA training requires Triton allocator support, but triton could not be imported") from exc

    # Windows 兼容层需要暴露 set_allocator，训练算子才能走统一显存分配入口。
    #
    # set_allocator 是 Triton runtime 的全局临时显存分配钩子。
    # 某些 Triton kernel 运行时需要 workspace buffer；注册 allocator 后，
    # Triton 会调用下面的 alloc_fn(size, alignment, stream) 来申请这类临时空间。
    #
    # 这不是模型参数、KV cache 或梯度桶的分配器，也不会替换 PyTorch 全局 allocator。
    # 它只把 Triton kernel 的临时 workspace 也变成 PyTorch CUDA tensor，
    # 从而让 workspace 进入 PyTorch caching allocator 的统计、缓存和生命周期管理。
    set_allocator = getattr(triton, "set_allocator", None)

    # 没有 set_allocator 说明当前 Triton 版本不满足生产训练约束。
    if not callable(set_allocator):
        # 这里故意失败，不回退到慢速或未受控 allocator。
        raise RuntimeError(
            "CUDA training requires triton.set_allocator, but the current Triton runtime does not expose it")

    def alloc_fn(size: int, alignment: int, stream: int | None):
        # 当前 allocator 只按 size 分配 byte buffer，alignment/stream 由 Triton 调用侧传入但这里不消费。
        del alignment, stream
        # 负数大小不是合法显存分配请求，直接报告上游算子错误。
        if size < 0:
            # 负分配通常意味着算子元数据损坏，不能尝试修正。
            raise ValueError("Triton allocator size cannot be negative")
        # torch.empty 只申请空间，不清零；workspace 内容应由 Triton kernel 自己写入。
        # 使用 int8 是为了让 tensor 长度与字节数一一对应：[size] 就是 size bytes。
        return torch.empty((int(size),), device=resolved_device, dtype=torch.int8)

    # 注册 allocator 后，Triton kernel 的临时显存分配会进入 PyTorch 管理的 CUDA tensor。
    # 这样可以减少 Triton/PyTorch 两套分配器互相不可见导致的统计缺口和碎片化风险。
    set_allocator(alloc_fn)

    # True 表示 CUDA 设备已经完成 Triton allocator 安装。
    return True
