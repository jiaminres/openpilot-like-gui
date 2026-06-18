# 2026-06-15 Liger Kernel Windows Integration Log

## Scope

Integrate Liger Kernel into the current Windows training environment and verify
that core Triton kernels can compile and run on the local GPU.

## Environment

- OS: Windows 11
- Python: `3.12.13`
- Torch: `2.11.0+cu130`
- Torch CUDA runtime: `13.0`
- CUDA Toolkit installed on host: `13.1`
- GPU: `NVIDIA GeForce RTX 5090`
- GPU capability: `sm_120`

## Packages

Installed runtime packages:

- `triton-windows==3.7.0.post26`
- `liger-kernel==0.8.0`

Windows metadata issue:

- `liger-kernel` depends on the distribution name `triton`.
- On Windows, the usable package is `triton-windows`.
- `triton-windows` provides the import module `triton`, but not the
  distribution metadata name `triton`.

Project compatibility package:

- `third_party/triton-windows-compat`
- Provides only `triton==3.7.0` metadata.
- Depends on `triton-windows==3.7.0.post26`.
- Installs no Python package files, so it does not overwrite the real
  `site-packages/triton` module from `triton-windows`.

`pip check` result after installing the compatibility package:

- `No broken requirements found.`

## Requirements

`requirements-win.txt` now includes:

- `triton-windows==3.7.0.post26`
- `./third_party/triton-windows-compat`
- `liger-kernel==0.8.0`

## Verification Script

Added:

- `scripts/verify_liger_kernel_windows.py`

The script intentionally imports:

- `torch.distributed.tensor`

Reason:

- Liger checks `torch.distributed.tensor.DTensor`.
- In this Torch build, `torch.distributed.tensor` must be imported explicitly
  before that attribute exists on `torch.distributed`.

The script sets:

- `TRITON_CACHE_DIR=outputs/triton_cache`

## JIT Compile Verification

Command:

```powershell
.\.venv\Scripts\python.exe scripts\verify_liger_kernel_windows.py
```

Result:

- `PASS rms_norm_bf16_fwd_bwd`
- `PASS swiglu_bf16_fwd_bwd`
- `PASS rope_bf16_fwd_bwd`
- `PASS fused_linear_ce_bf16_fwd_bwd`

Observed second-run timings after cache:

- RMSNorm bf16 forward/backward: about `0.313s`
- SwiGLU SiLU*Mul bf16 forward/backward: about `0.010s`
- RoPE bf16 forward/backward: about `0.018s`
- Fused Linear Cross Entropy bf16 forward/backward: about `0.094s`

Triton cache result:

- Cache directory: `outputs/triton_cache`
- Files generated: `57`
- Total size: about `1.0 MB`
- Generated artifacts include `.cubin`, `.ptx`, `.llir`, `.ttgir`, `.ttir`, and
  kernel metadata files.

## Integration Notes

The current Windows integration is valid for initial Qwen training operator
work:

- RMSNorm can be evaluated as a Qwen decoder replacement.
- RoPE can be evaluated before FlashAttention.
- SwiGLU fused activation can be evaluated in the MLP block.
- Fused Linear Cross Entropy can be evaluated for lm_head + loss memory
  reduction.

Do not call Liger kernels before importing `torch.distributed.tensor` in this
environment, unless a project-level compatibility import has already done it.
