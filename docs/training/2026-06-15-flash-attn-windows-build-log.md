# 2026-06-15 FlashAttention Windows build log

## 背景

本阶段目标是为训练器后续效率升级准备支持反向传播的高效 attention 算子。先从官方 Dao-AILab `flash-attention` 拉取源码，在当前 Windows 项目环境下完成可编译、可导入、可前反向验证的最小生产目标构建。

官方源码位置：

- `third_party/flash-attention`
- upstream commit: `fc8cbad Fix SM100 FP8 fwd with cutlass-dsl >=4.5.2 (MmaF8F6F4Op) (#2640)`

## 当前环境

- OS: Windows 11
- Python: 3.12.13
- Torch: `2.11.0+cu128`
- Torch CUDA: `12.8`
- GPU: `NVIDIA GeForce RTX 5090`
- Compute capability: `sm_120`
- MSVC: Visual Studio Build Tools 2022, MSVC `14.44`
- 本机 CUDA Toolkit: `13.1`

注意：当前本机只有 CUDA Toolkit 13.1，而 PyTorch wheel 是 cu128。PyTorch 默认会拒绝该组合的 C++/CUDA extension 编译。当前构建为了验证 Windows 工具链和算子可用性，使用本地开关跳过 CUDA toolkit 版本检查。生产 wheel 更理想的方式是安装与 Torch 匹配的 CUDA 12.8 toolkit 后关闭该开关重新构建。

## 已完成改造

1. 修正 Windows 下 `nvcc` 路径解析。
   - upstream 原逻辑使用 `cuda_dir + "/bin/nvcc"`。
   - 本地改为 `Path(cuda_dir) / "bin" / "nvcc.exe"`。

2. 增加显式构建 profile。
   - 默认 `FLASH_ATTN_BUILD_PROFILE=full` 保持官方完整源列表。
   - 新增 `FLASH_ATTN_BUILD_PROFILE=qwen36_bf16_causal_hdim128`。
   - 该 profile 只编译：
     - `flash_api.cpp`
     - `flash_fwd_hdim128_bf16_causal_sm80.cu`
     - `flash_bwd_hdim128_bf16_causal_sm80.cu`

3. 增加 profile 下的运行时分发限制。
   - 只允许 bf16。
   - 只允许 `head_dim=128`。
   - 只允许 causal attention。
   - 不支持 split-KV forward。
   - 其他组合直接 `TORCH_CHECK` 报明确错误，避免链接阶段引用未编译模板实例。

4. 增加 Windows 构建脚本。
   - `tools/windows/build_flash_attention.ps1`
   - 默认使用当前项目 `.venv`、CUDA 13.1、`sm_120`、`qwen36_bf16_causal_hdim128`。
   - 默认设置 `MAX_JOBS=1`、`NVCC_THREADS=1`，避免编译期内存压力过高。
   - fresh submodule 如果尚未包含本地 Windows profile 改造，脚本会先应用 `third_party/patches/flash-attention-windows-qwen36-bf16-causal-hdim128.patch`。

## 构建结果

完整官方构建曾尝试运行，20 分钟后只完成 8/73 个目标文件，预计耗时过长，因此停止。

目标 profile 构建成功：

- 构建耗时：约 315 秒
- wheel: `third_party/flash-attention/dist/flash_attn-2.8.4+qwen36win-cp312-cp312-win_amd64.whl`
- 已安装到当前 `.venv`

## 验证结果

验证脚本使用：

- shape: `(B=2, S=64, H=4, D=128)`
- dtype: `torch.bfloat16`
- causal: `True`
- operation: forward + `loss.backward()`

结果：

- 输出 shape: `(2, 64, 4, 128)`
- 输出 dtype: `torch.bfloat16`
- loss: `0.1271626949`
- `q/k/v` 梯度均成功产生
- 梯度 norm:
  - q: `0.0036508613`
  - k: `0.0037401868`
  - v: `0.0032264681`

## 当前限制

当前 wheel 是项目目标构建，不是通用 flash-attn 完整 wheel。

已支持：

- bf16
- causal self-attention
- head_dim 128
- forward + backward
- RTX 5090 / `sm_120`

未支持：

- fp16
- head_dim 32/64/96/192/256
- non-causal attention
- split-KV / KV-cache decode forward
- dropout/softcap/alibi 的完整组合验证
- 完整官方 73 源文件构建

## 后续规范

训练器接入时，第一阶段只将该 wheel 用在 Qwen decoder 的 bf16 causal attention 路径。进入训练前需要检查模型 attention head_dim 是否为 128；如果不是，必须拒绝使用该 profile wheel 或重新扩展 profile。

后续算子升级顺序：

1. 扩展 flash-attn profile 覆盖训练实际需要的 dtype/head_dim/attention mode。
2. 评估是否需要为 Qwen native visual tower 单独引入 non-causal attention profile。
3. 再进入 linear/GEMM 与 H2D/D2H 优化。

## 2026-06-15 cu130 rebuild update

Current environment was switched from `torch 2.11.0+cu128` to `torch 2.11.0+cu130`.

Installed package state:

- `torch==2.11.0+cu130`
- `torch.version.cuda == 13.0`
- `flash-attn==2.8.4+qwen36win`
- `einops==0.8.2`

FlashAttention was rebuilt with:

- CUDA Toolkit: `13.1`
- Torch CUDA runtime: `13.0`
- `FLASH_ATTN_BUILD_PROFILE=qwen36_bf16_causal_hdim128`
- `AllowCudaMismatch=false`

PyTorch emitted only the expected minor-version warning:

- detected CUDA toolkit: `13.1`
- Torch compile CUDA: `13.0`

The warning did not block compilation. The target wheel was rebuilt successfully:

- wheel: `third_party/flash-attention/dist/flash_attn-2.8.4+qwen36win-cp312-cp312-win_amd64.whl`
- compile time from ninja log: about `270` seconds

Runtime verification passed again with bf16 causal attention:

- shape: `(2, 64, 4, 128)`
- output dtype: `torch.bfloat16`
- loss: `0.1250539869`
- `q/k/v` gradients: present
- grad norms:
  - q: `0.0037622184`
  - k: `0.0038437508`
  - v: `0.0031276455`

## 2026-06-15 full-build policy update

The earlier `qwen36_bf16_causal_hdim128` narrow build profile is now deprecated.

Reason:

- It was useful for a quick Windows proof of concept.
- It is too restrictive for later operator development and model testing.
- Future work may need fp16, more head dimensions, non-causal paths, split-KV, and visual-tower attention paths.

Current policy:

- Build flash-attn with the full upstream CUDA source list.
- Keep only general Windows build compatibility changes in the patch.
- Do not narrow sources by `FLASH_ATTN_BUILD_PROFILE`.
- Do not add runtime restrictions for bf16/head_dim=128/causal in `flash_api.cpp`.

Current project patch:

- `third_party/patches/flash-attention-windows-build.patch`

Current build script behavior:

- `tools/windows/build_flash_attention.ps1`
- defaults to full source compilation
- defaults to `FLASH_ATTN_CUDA_ARCHS=120`
- defaults to `FLASH_ATTN_LOCAL_VERSION=winfull`
- does not set `FLASH_ATTN_BUILD_PROFILE`

Note:

- The currently installed `flash-attn==2.8.4+qwen36win` wheel was built before this policy change and remains the narrow verification wheel.
- A full wheel has not been rebuilt yet in this update because full compilation is expected to be long on Windows.

## 2026-06-15 full-build result

The full Windows flash-attn build has now completed and replaced the earlier narrow verification wheel.

Build command:

- `tools/windows/build_flash_attention.ps1 -Clean -MaxJobs 4 -NvccThreads 1`

Environment:

- Torch: `2.11.0+cu130`
- Torch CUDA runtime: `13.0`
- CUDA Toolkit: `13.1`
- Target arch: `sm_120`
- Local wheel version: `winfull`
- Source policy: full upstream source list, no `FLASH_ATTN_BUILD_PROFILE` narrowing

Build result:

- Started: `2026-06-15T17:14:13`
- Wheel timestamp: `2026-06-15T18:13:46`
- Elapsed wall time: about `59m 33s`
- Ninja targets: `73/73`
- Wheel: `third_party/flash-attention/dist/flash_attn-2.8.4+winfull-cp312-cp312-win_amd64.whl`
- Wheel size: about `151.6 MiB`
- Install result: replaced `flash-attn==2.8.4+qwen36win` with `flash-attn==2.8.4+winfull`

Warnings observed:

- PyTorch reported CUDA minor-version mismatch: toolkit `13.1` vs torch CUDA `13.0`.
- setuptools/wheel deprecation warnings were emitted.
- No CUDA compile or link error was observed.

Runtime verification:

- Import passed for `flash_attn` and `flash_attn_2_cuda`.
- bf16 causal hdim128 forward/backward passed.
- fp16 non-causal hdim64 forward/backward passed.
- fp16 non-causal hdim128 forward/backward passed.
- bf16 non-causal hdim64 forward/backward passed.
- bf16 non-causal hdim128 forward/backward passed.
- `pip check` reported no broken requirements.
