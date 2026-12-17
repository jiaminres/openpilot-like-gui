"""Local backward scheduling for pageable CPU checkpoints on Windows.

CPU checkpoints are allocated by the forward caller. Freeing them on a CUDA
autograd worker can leave substantial allocator-owned host memory committed.
Keep the Windows CUDA backward on that same caller, without changing tensor
precision, gradient formulas, or trainability. PyTorch still manages stream
dependencies; this helper does not manage streams or CPU math thread counts.
"""
from __future__ import annotations

from contextlib import contextmanager
import sys
from typing import Iterator

import torch


def use_calling_thread_backward(device: str | torch.device, *, platform_name: str | None = None) -> bool:
    platform = sys.platform if platform_name is None else platform_name
    return platform == "win32" and torch.device(device).type == "cuda"


@contextmanager
def training_backward_context(device: str | torch.device, *,
                              platform_name: str | None = None) -> Iterator[None]:
    """Restore the caller's previous autograd policy even after an exception.

    This controls backward scheduling only, not CPU math/loader thread counts.
    All other devices/platforms retain the policy selected by their caller.
    """
    if use_calling_thread_backward(device, platform_name=platform_name):
        with torch.autograd.set_multithreading_enabled(False):
            yield
    else:
        yield
