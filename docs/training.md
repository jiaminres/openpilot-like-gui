# 训练与恢复

训练链的目标很直接：让 Qwen3.6-35B-A3B 在有限显存里吃下长 Session，同时保留完整、可验证、能继续跑的参数状态。

项目没有另外维护一套“演示训练”后端。`guipilot-train` 就是唯一入口：冻结 Qwen 主干参数按 bucket 从 CPU 滚动到 GPU，LoRA 和 GUI 模块常驻训练，AdamW 主参数与动量保存在 CPU。

## 开始前准备

需要满足以下条件：

- Windows、Python 3.12 和项目根目录下的 `.venv`。
- 支持当前 PyTorch/CUDA 组合的 NVIDIA GPU。
- 本地 Qwen3.6-35B-A3B HuggingFace 模型目录。
- 至少一个由当前录制器生成、带非空 `session.system_prompt` 的 Session。
- 足够的物理内存、Windows 提交上限和 Checkpoint 磁盘空间。

模型目录至少应包含：

```text
Qwen3.6-35B-A3B/
├── config.json
├── tokenizer.json
├── tokenizer_config.json
├── model.safetensors.index.json
└── model-*.safetensors
```

模型文件不随仓库分发。

## 先跑环境检查

```powershell
& .\.venv\Scripts\guipilot-preflight.exe `
  --model-path C:\Users\13642\.cache\huggingface\manual_models\Qwen3.6-35B-A3B `
  --min-free-vram-gb 20
```

末尾应看到：

```text
overall: ok
```

需要把快速 linear-attention 算子作为硬条件时，增加：

```powershell
--require-fast-linear-attention
```

只验证训练算子本身：

```powershell
& .\.venv\Scripts\guipilot-verify-operators.exe
```

Preflight 不会替代真实短步训练。模型分片、Session 内容、锁页内存和完整 Checkpoint 写盘，只有进入实际训练后才会同时暴露问题。

## 一条可直接改的 PowerShell 命令

下面是一组按当前开发机资源填写的 300 Step 观察模板，不是所有机器的推荐值。它会真实加载模型、训练并保存最终 Artifact；先改路径，再根据自己的内存和显存调整两个预算。

```powershell
$repo = "C:\Users\13642\PycharmProjects\openpilot-like-gui"
$model = "C:\Users\13642\.cache\huggingface\manual_models\Qwen3.6-35B-A3B"
$session = "D:\dnf-session"
$output = "D:\guipilot-training\$(Get-Date -Format 'yyyyMMdd-HHmmss')"

Set-Location $repo
New-Item -ItemType Directory -Path $output -Force | Out-Null

$trainArgs = @(
  "--model-path"
  $model
  "--output-dir"
  $output
  "--session-dir"
  $session

  "--target-epochs"
  "1"
  "--max-steps"
  "300"
  "--max-context-tokens"
  "32768"
  "--max-target-loss-tokens"
  "1024"

  "--micro-batch-size"
  "2"
  "--gradient-accumulation-steps"
  "4"
  "--checkpoint-recompute-layers"
  "4"
  "--lora-rank"
  "8"
  "--learning-rate"
  "0.00001"

  "--supervision-policy"
  "keyframes"
  "--history-turn-sample-ratio"
  "1.0"

  "--max-resident-parameter-gb"
  "4"
  "--pinned-frozen-parameter-gb"
  "32"
  "--continuous-cache-block-size-tokens"
  "128"

  "--full-save-interval-steps"
  "0"
  "--metrics-jsonl"
  "$output\metrics.jsonl"
  "--device"
  "cuda"
)

& "$repo\.venv\Scripts\guipilot-train.exe" @trainArgs
```

PowerShell 最后一行必须是半角 `@trainArgs`，不要在后面加中文顿号或其他字符。

## 参数怎么理解

| 参数 | 实际作用 |
| --- | --- |
| `--model-path` | 原生模型目录表示新训练；具体 Artifact 目录表示恢复 |
| `--session-dir` | 可重复传入；目录顺序属于数据集指纹 |
| `--target-epochs` | 希望累计完成的 Epoch 总数 |
| `--max-steps` | 本进程最多执行多少 Step；`0` 表示跑完剩余 Epoch 计划 |
| `--micro-batch-size` | 一个训练 Step 最多包含多少条同段 Session 样本 |
| `--gradient-accumulation-steps` | 累积多少个 Step 后执行一次 CPU AdamW 更新 |
| `--checkpoint-recompute-layers` | 激活重算段的层数上限；Runtime 还会按可驻留参数容量收紧 |
| `--max-resident-parameter-gb` | 冻结主干 GPU bucket ring 的容量预算；真实训练必须大于 0 |
| `--pinned-frozen-parameter-gb` | 最多锁页多少冻结 CPU 参数；`0` 表示不锁页冻结参数 |
| `--full-save-interval-steps` | 周期完整保存间隔；`0` 只关闭周期保存，训练结束仍会写最终 Artifact |
| `--lora-rank` | QKV/linear attention LoRA 秩；恢复时不能改变 |
| `--debug-profile` | 打开阶段耗时和进程显存采样 |
| `--profile-steps` | 详细 Profile 覆盖开头多少个 Step |

固定保存间隔必须能被梯度累积步数整除，否则 Checkpoint 可能落在尚未完成的累积窗口中，CLI 会直接拒绝。

只看解析后的配置，不加载模型：

```powershell
& .\.venv\Scripts\guipilot-train.exe `
  --model-path C:\path\to\Qwen3.6-35B-A3B `
  --output-dir D:\guipilot-training\dry-run `
  --max-resident-parameter-gb 4 `
  --dry-run
```

## 一条 Session 如何进入训练

相邻两个录制 Step 构成一个监督 turn：

```text
当前截图 + 当前输入保持态
              |
              v
下一 Step 的输入保持态
```

输入序列由以下内容组成：

- Session 唯一系统提示词。
- 当前局部任务段。
- 历史 observation/action。
- 当前帧的 Qwen 原生视觉 token。
- 可选的 assistant intention。

目标是下一个输入状态对应的 GUI action token。训练端没有默认系统提示词；旧 Session 缺失该字段时会报错，而不是用一段通用文本悄悄替代。

当前帧走 Qwen 原生视觉塔。历史帧按相邻 RGB 帧对进入 openpilot-like 编码器，再由 VisualMemoryBridge 映射到 Qwen hidden space。

### 监督策略

`all` 监督所有有效 transition。

`keyframes` 只监督按下/释放、拖拽、滚轮、任务边界和人工意图边界等关键 transition。未监督 turn 仍可进入历史上下文。

`--history-turn-sample-ratio` 控制常态下非关键历史的保留比例。上下文达到预算并触发 compact 后，所有历史，包括关键帧，都必须服从 `history_context_ratio` 的硬上限。被删除区间的时间、滚轮和输入状态变化会累计到下一条保留 turn。

## 内存为什么这样分配

训练期间主要有四类长期内存：

1. **冻结主干 CPU Store**：保存 Qwen base 参数，按执行顺序组成连续 bucket。
2. **GPU 参数 Slot Ring**：只容纳当前计算和预取所需的冻结 bucket。
3. **Resident 训练参数**：LoRA、Qwen 非 decoder 参数、原生视觉塔、历史视觉编码器和 bridge。
4. **Continuous Cache Pool**：Runtime 初始化时一次分配 full-attention KV block pool 和 linear-attention state pool，Step 之间复用。

Resident 参数使用 CPU fp32 master 和 AdamW `m/v`。GPU bf16 梯度按连续 storage 传回 CPU，更新后再经 bf16 staging 回载 GPU 参数。

`--pinned-frozen-parameter-gb` 只统计被锁页的冻结参数，不包含 CPU master、AdamW 动量、resident 梯度 buffer、reload staging 和其他 Python/PyTorch 内存。把 pageable 内存升级成 pinned 也会降低 Windows 可分页空间，因此系统物理内存和 Commit 仍会明显上升。

GPU 指标常见三项：

- `allocated`：当前仍被 PyTorch Tensor 实际占用的显存。
- `reserved`：PyTorch caching allocator 向驱动保留的总显存。
- `peak allocated`：从上次清零峰值统计后出现过的最高实际占用。

`reserved` 高于 `allocated` 不等于泄漏。判断泄漏要看多个更新周期后的基线是否持续抬升，以及 KV/参数 block 的已分配计数能否回到预期值。

## Continuous Cache

同一 Session/compact 段内，相邻样本共享已提交前缀：

- Full attention 使用固定 KV block pool。
- Linear attention 使用两组单行 committed state 和一个最大 micro-batch workspace。
- 没有参数更新的 Step 可以提交新的安全前缀。
- 梯度累积窗口完成并更新参数后，旧参数版本生成的 cache 立即失效；block 归还 Pool，Storage 不销毁。

因此 cache 生命周期不会随着 Step 数不断申请新显存。发生完整 Replay 时，只是在同一批预分配 block 上重写 K/V。

## 指标与长跑观察

未显式指定 `--metrics-jsonl` 时，默认文件是：

```text
<output-dir>\qwen-production-session-metrics.jsonl
```

每个 Step 会写入 loss、总耗时、训练耗时、显存、cache 命中/重放和可选 Profile 阶段。查看最慢阶段：

```powershell
& .\.venv\Scripts\guipilot-training-metrics.exe `
  D:\guipilot-training\run\metrics.jsonl `
  --top 10
```

长跑时重点看：

- Loss 是否持续为有限值，监督 token 是否符合数据计划。
- 参数更新边界后的 `allocated` 基线是否稳定。
- Full KV pool 和参数 bucket slot 是否归还。
- Step 时间是否在 Replay、前向、反向、D2H/CPU AdamW/H2D 之间出现异常漂移。
- Windows 物理内存、Commit 和磁盘剩余空间。

## Checkpoint

完整 Artifact 采用 HuggingFace 风格目录：

```text
step-000000100\
├── config.json
├── tokenizer.json
├── tokenizer_config.json
├── model.safetensors.index.json
├── model-00001-of-*.safetensors
├── optimizer.safetensors.index.json
├── optimizer-00001-of-*.safetensors
└── guipilot_production_manifest.json
```

其中包含：

- 冻结 Qwen 权重和全部 GUI 模型参数。
- LoRA 与其他 resident 参数。
- CPU AdamW 一阶、二阶动量和 optimizer step。
- Epoch cursor、训练配置和数据集指纹。

KV cache 不写入 Artifact。它依赖当前参数版本、Session 前缀和 Runtime 布局，恢复时重新 Replay 更可靠。

保存先进入隐藏 `.incomplete` 目录。权重覆盖、索引和 Manifest 校验都通过后，目录才正式发布。新 Checkpoint 发布成功前，不会清理旧的有效 Checkpoint。

即使 `--full-save-interval-steps 0`，进程正常结束时仍会保存最终可恢复状态。目前没有“训练但完全不写模型”的生产开关。

## 恢复训练

把 `--model-path` 改成具体 Step Artifact，保留相同的 Session 顺序、LoRA 结构和关键训练配置，再提高目标 Epoch：

```powershell
$resumeArgs = @(
  "--model-path"
  "D:\guipilot-training\run\step-000000100"
  "--output-dir"
  "D:\guipilot-training\run"
  "--session-dir"
  "D:\dnf-session"
  "--target-epochs"
  "2"
  "--max-steps"
  "0"
  "--max-context-tokens"
  "32768"
  "--max-target-loss-tokens"
  "1024"
  "--max-resident-parameter-gb"
  "4"
  "--pinned-frozen-parameter-gb"
  "32"
  "--micro-batch-size"
  "2"
  "--gradient-accumulation-steps"
  "4"
  "--checkpoint-recompute-layers"
  "4"
  "--lora-rank"
  "8"
  "--learning-rate"
  "0.00001"
  "--supervision-policy"
  "keyframes"
  "--history-turn-sample-ratio"
  "1.0"
  "--continuous-cache-block-size-tokens"
  "128"
  "--full-save-interval-steps"
  "0"
  "--metrics-jsonl"
  "D:\guipilot-training\run\metrics.jsonl"
  "--device"
  "cuda"
)

& .\.venv\Scripts\guipilot-train.exe @resumeArgs
```

恢复会校验 Session 内容与顺序、数据集指纹、batch 计划、LoRA 结构和进度位置。录制数据被修改后，训练会明确失败，不会把旧 cursor 悄悄套到新数据上。

## 当前边界

- 在线推理服务还没有接通训练 Artifact。
- Full-attention committed KV 在层内仍会按算子需要物化为 dense K/V。
- 真正的长时间稳定性要在目标机器上用数百 Step 测试确认。
- 完整模型和 optimizer Artifact 很大；保存时要同时容纳旧版本、`.incomplete` 临时目录和新版本。
