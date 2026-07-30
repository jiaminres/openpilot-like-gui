# openpilot-like-gui

**openpilot-like-gui** 是一个面向 Windows 桌面自动化的 GUI VLA 工程。项目借鉴 openpilot 的连续感知与策略执行思路，把桌面截图、键盘、鼠标和任务标注组织成可训练的时序数据，再使用 Qwen3.6 与 openpilot-like 历史视觉编码器进行客户端本地训练。

当前主要完成了两部分：

1. 桌面录制、回放检查和训练标注。
2. 基于录制 session 的 Qwen3.6 生产训练、完整 checkpoint 保存和恢复。

生产推理链尚未完成。仓库中已经有 action token 解析、安全限制、Windows 执行器和若干推理测试工具，但还不能把训练后的大模型 checkpoint 作为一个稳定的桌面智能体长期运行。

## 当前状态

| 模块 | 状态 | 说明 |
| --- | --- | --- |
| Windows 屏幕与键鼠录制 | 已实现 | 输入边缘截图、可变时间间隔、滚轮、拖拽、暂停区间和归一化鼠标坐标 |
| Recorder Studio | 已实现 | 录制、session 检查、任务与单帧意图标注、训练页 |
| Session 数据构造 | 已实现 | current-to-target transition、关键帧监督、历史抽样和上下文 compact |
| Qwen3.6 本地训练 | 已实现 | 冻结主干 bucket 流式驻留、LoRA、非主干常驻训练、CPU AdamW |
| Continuous cache | 已实现 | session 前缀复用、full-attention KV block pool 和 linear recurrent state |
| 完整 checkpoint | 已实现 | HF 风格模型分片、GUI 参数、optimizer 状态、manifest 校验和 resume |
| Action parser 与安全限制 | 已实现 | 可用于离线解码、回放和执行器测试 |
| 生产级在线推理 | 未完成 | 大模型加载、持续生成、cache 生命周期和桌面闭环仍需整合 |

## 系统结构

~~~text
Windows desktop
├── screen frames
└── keyboard / mouse state
        |
        v
Recorder Studio
├── session.json
├── steps.jsonl
├── frames/*.png
└── thumbnails/*.png
        |
        v
Session training builder
├── current frame ----------> Qwen native visual tower
├── historical frame pairs -> openpilot-like vision encoder
├── task / intention -------> Qwen chat sequence
└── target input state -----> compact GUI action tokens
        |
        v
GuiVLAModel
├── Qwen3.6-35B-A3B
├── openpilot-like history vision encoder
├── visual memory bridge
└── QKV / linear-attention LoRA
        |
        v
Training artifact
├── full frozen + trainable model weights
├── tokenizer and config
├── CPU AdamW moment state
└── training progress manifest
~~~

模型使用两条视觉路径：

- 当前帧走 Qwen 原生视觉塔，保留高分辨率当前观察能力。
- 历史帧以相邻 RGB 帧对进入 openpilot-like 编码器，转换为 **12 x 384 x 672** 的 YUV420 输入，再通过 VisualMemoryBridge 映射到 Qwen hidden space。

训练时冻结 Qwen decoder layer 的 base 参数，只训练以下常驻参数：

- Qwen input embedding、final norm 和 lm head。
- Qwen 原生视觉塔。
- openpilot-like 历史视觉编码器和 memory bridge。
- Qwen full-attention Q/K/V 投影与 linear-attention in_proj_qkv 的 LoRA 参数。

冻结主干以连续 CPU bucket 保存，并通过预分配 GPU bucket slot 滚动执行。resident 参数使用 CPU fp32 master 与 AdamW m/v 状态；GPU bf16 梯度回传到 CPU bf16 gradient buffer，更新完成后通过 CPU bf16 staging 回灌 GPU。

## 运行环境

当前稳定开发环境是 Windows、Python 3.12、NVIDIA CUDA GPU 和项目根目录下的 **.venv**。不要使用全局 Python 启动大模型训练。

主要版本见：

- [pyproject.toml](pyproject.toml)
- [requirements-win.txt](requirements-win.txt)

Windows 依赖目前固定到 PyTorch 2.11 + CUDA 13.0、Transformers 5.10、Triton Windows、Flash Linear Attention 和相关训练依赖。

### 初始化仓库

~~~powershell
git submodule update --init --recursive

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-win.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
~~~

默认 CPU AdamW 路径不要求编译项目 C++ 扩展。需要测试 fused CPU AdamW 时，再安装 Visual Studio C++ Build Tools 并执行：

~~~powershell
$env:GUIPILOT_BUILD_CPU_ADAMW_EXT = "1"
.\.venv\Scripts\python.exe setup.py build_ext --inplace
~~~

Windows 上的可选算子构建脚本：

~~~powershell
.\tools\windows\build_causal_conv1d.ps1
.\tools\windows\build_flash_attention.ps1
~~~

这些算子不是阅读录制数据或运行普通单元测试的前提。是否把 linear-attention 快速路径作为硬要求，由 preflight 参数决定。

## 准备模型目录

模型文件不随仓库分发。**--model-path** 必须指向一个目录，并至少具有常见的 HuggingFace 模型结构：

~~~text
Qwen3.6-35B-A3B/
├── config.json
├── tokenizer.json
├── tokenizer_config.json
├── model.safetensors.index.json
└── model-*.safetensors
~~~

执行环境检查：

~~~powershell
& .\.venv\Scripts\guipilot-preflight.exe --model-path C:\Users\13642\.cache\huggingface\manual_models\Qwen3.6-35B-A3B --min-free-vram-gb 20
~~~

检查结果末尾应为：

~~~text
overall: ok
~~~

需要强制验证快速 linear-attention 算子时使用：

~~~powershell
& .\.venv\Scripts\guipilot-preflight.exe --model-path C:\Users\13642\.cache\huggingface\manual_models\Qwen3.6-35B-A3B --require-fast-linear-attention
~~~

## Recorder Studio

安装项目后可直接启动桌面客户端：

~~~powershell
& .\.venv\Scripts\guipilot-recorder.exe
~~~

录制目录、已有 session 和训练输出目录都可以在 GUI 内选择，不要求启动时传路径。需要固定初始目录或自动化启动时，仍可使用 **--output-dir**、**--session-dir** 和 **--start-tab**。目录中已有 `session.json` 时默认接着现有 session 录制；`--overwrite` 会清理该目录中的旧 session 元数据、帧和缩略图，只应在确认旧录制不再需要时使用。

要直接打开已有 session 进行检查和标注：

~~~powershell
& .\.venv\Scripts\guipilot-recorder.exe --session-dir D:\dnf-session --start-tab review
~~~

Recorder Studio 当前包含：

- 可调整的录制视口。
- 键盘和鼠标按下/释放、滚轮及拖拽边缘触发截图。
- 长按期间不生成周期冗余帧，相邻事件的真实间隔写入 `timestamp_ms` 和 `dt_ms`。
- 暂停、继续和结束录制。
- 任务边界及完成状态标注。
- 单帧 assistant intention 标注。
- include/exclude 训练有效性标注。
- 时间轴、画廊、关键帧和 session 统计。
- 训练配置与训练进程日志页面。

录制默认持续等待输入事件，不限制 step 数。**--max-steps** 主要用于调试和自动化测试，不是训练样本数。普通鼠标悬停移动不会生成帧；鼠标按钮按住后的移动会保留拖拽中间态。

### Session 目录

~~~text
D:\dnf-session\
├── session.json
├── steps.jsonl
├── frames\
│   └── frame_*.png
└── thumbnails\
    └── frame_*.png
~~~

**session.json** 保存：

- session 标识、录制配置和捕获区域。
- task segments。
- training segments 与逐帧训练覆盖。
- 单帧 intention 标注。
- pause segments。
- 录制坐标系与 action space。

**steps.jsonl** 每行保存一个时间点：

- step_index、timestamp_ms 和 dt_ms。
- 当前截图路径。
- 键盘保持态、鼠标按钮保持态。
- 归一化鼠标坐标。
- 当前 transition 累计滚轮量。
- 可选 observation 与 intention 元数据。

鼠标坐标统一写入 **1500 x 1500** 参考坐标系，训练时再转换为 1024 个绝对坐标桶或相对位移桶。

## 训练样本语义

训练数据只接受一个或多个录制 session 目录。相邻 step 构成一个 turn：

~~~text
current frame + current input state
                  |
                  v
target input state at next step
~~~

模型输入由 system、当前任务、历史 observation/action、当前 Qwen 原生图像和 assistant role 组成。监督目标由可选 intention 与一个或多个 GUI action step 组成。

历史上下文采用流式链结构，相邻样本共享历史节点，不为每个样本复制一份完整 token 序列。达到最大上下文后才触发 compact；新 session 或 compact 边界会开启新的 continuous segment，micro batch 不跨边界。

### 监督策略

**--supervision-policy all**

所有有效 transition 都生成监督样本。

**--supervision-policy keyframes**

只监督关键 transition，包括键盘或鼠标按下/释放、鼠标拖拽轨迹、滚轮动作、任务边界和人工意图边界。未成为监督样本的 turn 仍可按历史抽样策略进入上下文。

### 历史抽样

**--history-turn-sample-ratio** 控制非关键完整 history turn 的保留比例：

- **1.0**：保留全部非关键历史。
- **0.1**：每 10 个连续非关键 turn 保留一个累计 turn。
- **0.0**：只保留关键历史。

关键 turn 在常态抽样时直接进入候选历史并重新开始非关键计数；触发上下文 Compact 后，所有历史（包括关键 turn）仍严格受 `history_context_ratio` 限制。被抽掉区间的时间、滚轮和状态变化会累计到下一个保留 turn，避免只删图像后留下错位 action。

## 生产训练

训练入口只有一条：

~~~text
guipilot-train
~~~

不再需要 **--backend** 或 **--qwen-mode**。

下面是一条长期训练命令。内存与显存预算取自当前开发机器，换机器后应先根据实际资源调整。

~~~powershell
$trainArgs = @(
  "--model-path", "C:\Users\13642\.cache\huggingface\manual_models\Qwen3.6-35B-A3B"
  "--output-dir", "D:\openpilot-like-gui-train\dnf-session12-long"
  "--session-dir", "D:\dnf-session"
  "--session-dir", "D:\dnf-session2"
  "--target-epochs", "1"
  "--max-steps", "0"
  "--max-context-tokens", "32768"
  "--max-target-loss-tokens", "1024"
  "--max-resident-parameter-gb", "4"
  "--pinned-frozen-parameter-gb", "60"
  "--continuous-cache-block-size-tokens", "128"
  "--micro-batch-size", "2"
  "--gradient-accumulation-steps", "4"
  "--checkpoint-recompute-layers", "4"
  "--lora-rank", "2816"
  "--supervision-policy", "keyframes"
  "--history-turn-sample-ratio", "1.0"
  "--full-save-interval-steps", "100"
  "--learning-rate", "0.00001"
  "--metrics-jsonl", "D:\openpilot-like-gui-train\dnf-session12-long\metrics.jsonl"
  "--device", "cuda"
)
& .\.venv\Scripts\guipilot-train.exe @trainArgs
~~~

关键参数：

| 参数 | 含义 |
| --- | --- |
| **--model-path** | 唯一权重来源。原生模型目录开始新训练，项目 artifact 目录恢复训练 |
| **--session-dir** | 可重复传入，顺序属于数据集身份的一部分 |
| **--target-epochs** | 希望累计完成的 epoch 数 |
| **--max-steps** | 当前进程最多执行的 step 数，0 表示跑完剩余 epoch 计划 |
| **--micro-batch-size** | 每个训练 step 的 session 样本数 |
| **--gradient-accumulation-steps** | 多少个 micro batch 执行一次 CPU AdamW 更新 |
| **--max-resident-parameter-gb** | 冻结主干在 GPU 上的最大 bucket 驻留预算，生产训练必须为正 |
| **--pinned-frozen-parameter-gb** | 最多 pin 住多少冻结 CPU 参数，默认 60 GiB |
| **--checkpoint-recompute-layers** | 激活 checkpoint 重算层数上限 |
| **--full-save-interval-steps** | 完整 checkpoint 间隔，必须能被梯度累积步数整除 |
| **--lora-rank** | 文本 LoRA rank，恢复训练时必须与 artifact 一致 |
| **--debug-profile** | 开启 DEBUG 日志和阶段耗时 |
| **--profile-steps** | 记录详细阶段耗时的前 N 个 step |

**--pinned-frozen-parameter-gb 60** 是根据当前机器测试得到的默认值，不是通用推荐值。设置过大时，Windows 可能因为可锁页内存不足而分配失败，此时应降低该值。**--max-resident-parameter-gb** 决定 GPU bucket slot 数量，不等于 PyTorch 最终显示的总显存占用。

仅检查 CLI 参数并打印解析后的配置：

~~~powershell
& .\.venv\Scripts\guipilot-train.exe --model-path C:\Users\13642\.cache\huggingface\manual_models\Qwen3.6-35B-A3B --output-dir D:\openpilot-like-gui-train\dry-run --max-resident-parameter-gb 4 --dry-run
~~~

**--dry-run** 不会加载大模型，也不会验证完整 session 内容。模型文件和 CUDA 环境使用 `guipilot-preflight` 检查。

### 训练日志

生产日志默认使用中文 INFO 输出。需要定位耗时时增加 **--debug-profile --profile-steps 3**。

默认 metrics 文件是：

~~~text
<output-dir>\qwen-production-session-metrics.jsonl
~~~

每个 step 会写入 loss、完整 step 耗时、训练耗时、显存峰值、cache 指标和可选 profile 阶段数据。汇总命令：

~~~powershell
& .\.venv\Scripts\guipilot-training-metrics.exe D:\openpilot-like-gui-train\dnf-session12-long\metrics.jsonl --top 10
~~~

## Checkpoint 与恢复

训练导出目录采用 HuggingFace 风格模型文件夹，并增加项目训练状态文件：

~~~text
step-000000100\
├── config.json
├── generation_config.json
├── tokenizer.json
├── tokenizer_config.json
├── added_tokens.json
├── model.safetensors.index.json
├── model-00001-of-*.safetensors
├── optimizer.safetensors.index.json
├── optimizer-00001-of-*.safetensors
└── guipilot_production_manifest.json
~~~

模型 index 同时包含冻结 Qwen 参数和项目自有 GUI 参数。config.json 的 vocab_size 会同步到扩展后的 tokenizer、embedding 和 lm head。

保存过程先写入隐藏的 **.incomplete** 目录，权重覆盖和 manifest 校验通过后再发布正式目录。新 checkpoint 验证成功后，旧 step checkpoint 才会被清理。

完整 checkpoint 包含：

- 冻结主干权重。
- Qwen 与 GUI resident 训练参数。
- LoRA 参数。
- CPU AdamW 一阶和二阶动量。
- optimizer step、epoch cursor、训练配置和数据集指纹。

KV cache 不写入 checkpoint。恢复时会根据当前模型参数和 session 前缀重新构建，因为 KV cache 属于易失运行时状态，并且与参数版本、batch 和 cache 实现强绑定。

### 恢复训练

恢复时把 **--model-path** 指向具体 artifact 目录，而不是输出根目录或 manifest 文件：

~~~powershell
$resumeArgs = @(
  "--model-path", "D:\openpilot-like-gui-train\dnf-session12-long\step-000000100"
  "--output-dir", "D:\openpilot-like-gui-train\dnf-session12-long"
  "--session-dir", "D:\dnf-session"
  "--session-dir", "D:\dnf-session2"
  "--target-epochs", "2"
  "--max-steps", "0"
  "--max-context-tokens", "32768"
  "--max-target-loss-tokens", "1024"
  "--max-resident-parameter-gb", "4"
  "--pinned-frozen-parameter-gb", "60"
  "--continuous-cache-block-size-tokens", "128"
  "--micro-batch-size", "2"
  "--gradient-accumulation-steps", "4"
  "--checkpoint-recompute-layers", "4"
  "--lora-rank", "2816"
  "--supervision-policy", "keyframes"
  "--history-turn-sample-ratio", "1.0"
  "--full-save-interval-steps", "100"
  "--learning-rate", "0.00001"
  "--metrics-jsonl", "D:\openpilot-like-gui-train\dnf-session12-long\metrics.jsonl"
  "--device", "cuda"
)
& .\.venv\Scripts\guipilot-train.exe @resumeArgs
~~~

恢复会校验 session 内容与顺序、数据集指纹、batch 计划、LoRA 结构和关键训练配置。数据变化时直接失败，不会静默移动 cursor。

完整模型和 optimizer 状态体积很大。运行长训练前应为正式 artifact、临时 .incomplete 目录和发布过程预留足够磁盘空间。即使只运行一个真实 step，进程结束时也会保存最终可恢复 artifact。

## GUI Action Token 协议

GUI token 从 Qwen 原生词表之后追加，定义集中在：

[guipilot/models/gui_tokens.py](guipilot/models/gui_tokens.py)

单个 action step 使用紧凑结构：

~~~text
<|gui_action_step_begin|>
<|gui_dt_xxxms|>
[可选 mode + 坐标或滚轮]
[可选键盘保持态]
[可选鼠标按钮保持态]
<|gui_action_step_end|>
~~~

没有坐标变化时不输出 pointer mode。没有键盘或鼠标按钮保持态时不输出对应 token。较大的滚轮累计量会被拆成多个合法 step。

动作空间支持：

- **absolute_pointer**：归一化绝对坐标。
- **relative_mouse**：1024 网格上的相对位移。
- **wheel**：水平和垂直滚轮增量。

## 推理与执行现状

以下组件已经存在并有单元测试：

- GUI action token parser 与受约束解码器。
- action 到键鼠控制事件的 adapter。
- SafetyLimits 指针、按键和频率限制。
- 默认 dry-run executor。
- Windows SendInput native executor。
- synthetic/tiny model 运行脚手架。

当前缺少的是训练后大模型 checkpoint 的完整生产推理服务，包括稳定的权重加载、在线 token 生成、每个客户端独立 cache、长时间 session 管理和异常恢复。因此 `guipilot-run-agent` 目前只适合组件联调，不代表生产推理已经完成。

离线检查工具：

~~~powershell
& .\.venv\Scripts\guipilot-decode-actions.exe --help
& .\.venv\Scripts\guipilot-replay-actions.exe --help
& .\.venv\Scripts\guipilot-run-agent.exe --help
~~~

所有执行工具默认使用 dry-run。真实 Windows 输入必须显式选择 native executor、允许真实输入并提供 arming phrase。调试 action token 时应先使用 dry-run，停止或异常退出时执行器会释放仍处于按下状态的键和鼠标按钮。

## 目录结构

~~~text
guipilot/
├── capture/       屏幕、输入状态、录制 session 和图像预处理
├── data/          session 读取、训练样本、batch 和数据指纹
├── models/        Qwen 本地实现、GUI VLA、LoRA、视觉编码器和 token 协议
├── training/      resident 调度、continuous cache、CPU AdamW、checkpoint 和 CLI
├── recorder/      Recorder Studio 桌面界面与录制进程
├── actions/       action parser、decoder 与 adapter
├── executor/      dry-run 与 Windows 键鼠执行器
├── inference/     当前推理脚手架
├── controls/      控制与安全限制
└── quant/         routed expert QAT

tools/windows/
└── Windows 可选算子构建脚本

tests/
└── 录制、数据、模型、训练、checkpoint、cache 和执行器测试
~~~

## 验证

运行全部单元测试：

~~~powershell
.\.venv\Scripts\python.exe -m pytest
~~~

检查包目录静态规则：

~~~powershell
.\.venv\Scripts\python.exe -m ruff check guipilot
~~~

检查 Python 文件可编译：

~~~powershell
.\.venv\Scripts\python.exe -m compileall -q guipilot tests
~~~

真实 CUDA 训练会加载数十亿参数、分配 pinned host memory，并在结束时写出完整 artifact。单元测试通过不能替代目标机器上的 preflight 和短步训练验证。

## 设计资料

- [GUI VLA 总体设计](docs/2026-06-07-guivla-qwen36-openpilot-like-blueprint-v0.1.md)
- [GUI policy 与 openpilot-like 视觉设计](docs/2026-06-07-gui-policy-openpilot-like-v0.1.md)
- [GUI action token 设计](docs/2026-06-07-gui-action-token-vocab-qwen36-v0.1.md)
- [Recorder session 设计](docs/recorder/2026-06-09-recorder-session-design-v0.1.md)
- [训练审计交接记录](docs/2026-07-10-training-audit-handoff.md)

设计文档记录了演进过程，部分字段可能早于当前实现。运行行为以代码、CLI --help 和测试为准。

## 已知未完成项

- 训练 checkpoint 的生产在线推理与客户端服务。
- 支持反向传播的 paged full attention，当前 committed KV 仍会在层内物化为 dense K/V。
- linear recurrent state 的持久 workspace 复用。
- 长时间在线运行中的请求隔离、cache 回收和故障恢复。
- 完整部署评估标准与真实桌面安全策略验证。
