from __future__ import annotations

import torch


def ensure_triton_allocator_for_cuda(device: torch.device | str) -> bool:
  resolved = torch.device(device)
  if resolved.type != "cuda":
    return False
  if not torch.cuda.is_available():
    raise RuntimeError("CUDA Triton allocator setup requires CUDA-enabled torch")
  try:
    import triton
  except Exception as exc:
    raise RuntimeError("CUDA training requires Triton allocator support, but triton could not be imported") from exc
  set_allocator = getattr(triton, "set_allocator", None)
  if not callable(set_allocator):
    raise RuntimeError("CUDA training requires triton.set_allocator, but the current Triton runtime does not expose it")

  def alloc_fn(size: int, alignment: int, stream: int | None):
    del alignment, stream
    if size < 0:
      raise ValueError("Triton allocator size cannot be negative")
    return torch.empty((int(size),), device=resolved, dtype=torch.int8)

  set_allocator(alloc_fn)
  return True
