# openpilot-like-gui

[简体中文](#简体中文) · [English](#english) · [快速开始 / Quick start](#quick-start) · [文档 / Guides](#guides)

**用自己的桌面操作训练 Windows 智能体。单卡即可录制、标注、训练和执行；另计划在官方安装包中提供 PRL 协同推理。**

**Record demonstrations, annotate them and train a Windows desktop agent on one GPU. Optional PRL mining during inference is planned for the official installer.**

## 简体中文

我的开发和训练环境是 **1 张 RTX 5090（32 GB 显存）+ 160 GB DDR5 内存**，不是最低配置。工作台包括录制、标注、训练和执行四页，支持 Qwen3.8-27B（稠密）和 Qwen3.6-35B-A3B（MoE）。没有模型也可以先[录制和标注一段操作](#quick-start)。

### 单卡 FP8 推理与训练

- **推理**：下方离线测速使用 QDA-Qwen3.8-27B-W4A8，文本权重以 4 位存放，采用 MXFP8 注意力和 FP8 KV 缓存。[执行页](docs/execution-missions.md)使用本地训练产物，离线测速不等于实际操作延迟。
- **训练**：面向 RTX 5090 等 SM120 显卡和支持的稠密基座，固定使用 MXFP8 加速冻结投影与文本全注意力，历史 K/V 用 FP8 加 FP32 行系数保存。视觉注意力核心与 LoRA 保持 BF16。

### Pearl（PRL）协同推理与 2% 开发者费率

**当前开源版不包含 PRL 协同推理的实现或专用算子。** 从本仓库构建的程序不会挖矿，也不收取这项费用。我们计划仅通过官方 Windows 安装包提供可选的 PRL 模块，由用户主动开启。

协同推理的目标是让同一次 GPU 计算既用于预测桌面动作，也参与 Pearl V4 工作量证明。处理新截图时，原型复用视觉塔和文本主干中符合条件的 FP8 矩阵乘法，不另开独立矿工。训练和逐词解码不参与挖矿。

**开发者费率计划为实际协同挖矿时间的 2%。** 每累计挖矿 100 分钟，其中 98 分钟为用户指定的钱包挖矿，2 分钟为开发者钱包挖矿。不会从钱包余额或已获得的奖励中扣款。未开启该功能时不收费。

### 5090 能多快看图、出动作？

**按离线实测速度估算，RTX 5090 每秒能处理约 2 帧画面，并生成约 4 次完整按键所需的短码。** 一次按键包括按下和松开。下表从处理内存中的截图开始计时，列出各词元到达时间的中位数。

| 推理路径 | 首词元 | 第 2 个词元 | 第 9 个词元 |
|---|---:|---:|---:|
| MXFP8 基线（不挖矿） | 220.75 ms | 242.04 ms | 385.91 ms |
| PRL 原型：仅文本主干 | 271.65 ms | 292.95 ms | 436.92 ms |
| PRL 原型：视觉塔和文本主干 | 274.23 ms | 295.47 ms | 440.39 ms |

PRL 两组使用本地合成任务，未连接矿池或提交证明。数据只反映推理耗时，不代表主网收益或安装包的正式性能。

例如，半秒内按下 A、松开 A、按下 B、松开 B，每次变化后保持 125 ms：

```text
·A|5|·a|5|·B|5|·b|5|EOS
```

`|` 标出词元边界，`·` 表示前导空格，两者都不是额外词元。每次变化用 2 个词元，4 次变化加 1 个结束符，共 **9 个词元**。每秒两轮就是 8 次变化，即 4 次完整按键。鼠标位置使用截图内 0–999 的绝对坐标，写作 ` [x,y]`（前导空格、英文逗号、内部无空格），一个位置占 5–9 个词元。拖拽和更复杂的组合会占用更多词元。

这里测的是生成速度，未在游戏中实际发送按键。工作台执行页已支持[每个动作组完整后立即校验入队、到点执行](docs/execution-missions.md#按动作流式执行)，不等整条回复结束。该能力不代表实际游戏帧率或通关效果。

<details>
<summary>测试条件与限制</summary>

- 单张 RTX 5090，功耗上限 600 W，独立矿工关闭。复用同一张截图和 32,759 个历史词元，新增 734 个位置，其中 720 个是视觉词元。三组交替各测 20 次，表中列出中位数。
- 计时涵盖图像预处理、上传、视觉编码、文本推理和词元回读，不含模型加载、首次编译、历史构建、实时抓屏、游戏渲染竞争、输入调度和证明提交。9 个词元是定长测速，不是自由生成长度。
- 视觉和文本联合组的首词元延迟比基线增加 24.2%。20 次均在 320 ms 内得到第 2 个词元，但没有一次在此时间内得到第 9 个。另做 20 轮连续回放，每轮生成 9 个词元，实测 **2.26 轮/秒**。每秒能完成两轮计算不等于动作能无缝衔接。
- 仓库中的[独立推理对照工具](tools/diagnostics/qwen38_mx_ab.py)仅用于普通推理，不包含 PRL 测试路径。

</details>

### 从录制到训练

1. **录制与标注**：默认以 120 FPS 为目标采集画面到有界缓冲，按事件保留关键截图和拖拽轨迹。按 F8 打开任务圆盘，Esc 退出。标注页可以复查操作、补充任务、排除错误片段。录制帧率不等于模型看图频率。
2. **构建样本**：按真实键鼠变化分组。一次观察可以对应多个动作；连续按住方向键 5 秒，也不会每隔半秒生成一份重复样本。
3. **训练**：当前画面走 Qwen 原生视觉塔，历史截图由独立编码器逐张压缩，再由桥接器送入主干。原生输入和输出词表冻结，训练主干与视觉塔的 LoRA、历史编码器和桥接器。可监督全部新动作或仅监督坐标。带推导的子任务可[鼓励或抑制思考](docs/training.md#首标签监督)。
4. **执行**：等训练退出后，选最近检查点并加载模型。选择目标窗口，按需取框，核对场景提示词，发送指令即开始操作。**F10** 暂停；发送新消息才会继续。会话只保存文字和规则，不保存截图或动作流。[执行页说明](docs/execution-missions.md)

### 单卡怎样兼顾动作预测和长历史学习？

相邻样本往往只有当前画面和最近几步操作不同。如果每个样本都把数万个历史词元重新前向、反向一遍，单卡就会反复计算几乎相同的内容。这里有两项互补的优化：**一张图教多个动作，多个样本共用一段历史。**

**一张图教多个动作。** 普通组每轮在 0–320 ms 内按输入边缘取图。以观察时刻为 0 ms，假设刚好选到 320 ms 前缀，按默认合并窗口，上面 A、B 两次按键可以放进同一个样本：

- **0–320 ms（不含 320 ms）**：上一轮已安排、尚未执行的操作。程序把短码预填在回复开头，模型能看到，但不需要再预测，这些位置不计损失。
- **320–820 ms（不含 820 ms）**：在 320、445、570、695 ms 依次按下 A、松开 A、按下 B、松开 B。全动作训练只需用这一张图监督 4 次变化和 1 个结束符，共 9 个词元。

500 ms 限制的是哪些新动作合为一组，不截断最后一个动作的保持时间。例如，若最后一次变化发生在 700 ms，此后保持 2 秒，直到 2700 ms 才有新动作，第一条样本就学习完整的 2 秒。由于最后 320 ms 没有输入边缘，训练时下一条用 2700 ms 动作前的最近图片，已知前缀为零。[样本时序与长按规则](docs/prediction-windows.md)

**多个样本共用一段历史。** 仅靠梯度累积不会省掉重复的历史计算。关键是窗口内权重不变，可以复用历史缓存，把共享历史的反向传播留到窗口末尾。以同一录制段里连续 6 个有监督的微批、每批 4 个样本为例：

1. **窗口开始**：对公共长前缀做一次前向，保存各层缓存和每个重算段的输入激活，无需保留整条历史计算图。
2. **每个微批**：根据当前画面预测新动作，计算动作损失并反传。可训练参数的梯度照常累加；全注意力层对历史 K、V 的梯度按层和词元位置累加到 CPU 内存。后续微批复用已有前缀，只追加可以共享的新历史。
3. **窗口结束**：从最新的历史增量倒推到最初的长前缀。每段从保存的输入重算，把累计的 K、V 梯度与上层传来的梯度一起反传。最初的公共长前缀只需集中回传一次，历史编码器和桥接器也能从后续动作的误差中学习。最后统一更新一次参数。

这样，24 个样本仍各自贡献监督信号，省下的是对同一段长历史的重复计算。参数更新后不能沿用旧缓存；录制段切换或历史压缩也会提前结束窗口。[缓存与反传细节](docs/training.md#continuous-cache) · [分段重算源码](guipilot/training/qwen_streaming_cache.py)

### 训练与内存管理

**训练、显存和主机内存管理的主要流程已完成基础验证，项目仍在持续开发。** CPU 保存参数主副本、优化器状态和历史缓存；GPU 只按需装入有限层的冻结主干，原生视觉塔按阶段整体装卸。全注意力共享历史前缀，参数更新后重建缓存。

一次 [MXFP8 容量短测](docs/mxfp8-training.md#离线训练容量验证)使用微批 4、梯度累积 6 步、常驻 1 层，历史最长 32,768 个词元（含 5,312 个补长词元）。24 个样本完成一次参数更新，训练进程显存采样峰值约 **23.6 GiB**。这不是整卡总用量，也不能代替数周稳定性和模型收敛验证。

### 用自己的数据做一个工具

如果你有相近的硬件，可以先挑一个自己熟悉、能判断成败的小任务。例如，在允许自动化的游戏里测试背包拖拽，或在自营店铺后台核对商品规格、生成待审核草稿。先录制成功示范，训练后在可恢复的场景中监督模型实际操作。让 **Codex、Claude Code** 等编程智能体帮你读懂数据格式，再按自己的工作流改造执行器。

请只在获得授权且平台允许的场景使用，分享前检查截图和键鼠记录中的隐私信息。

## English

I develop and train this project on **one RTX 5090 with 32 GB of VRAM and 160 GB of DDR5 system memory**. That's my test machine, not a minimum requirement. The Windows workbench combines recording, annotation, training and execution. It supports Qwen3.8-27B (dense) and Qwen3.6-35B-A3B (MoE). You can [record and annotate a session](#quick-start) without model weights.

### Single-GPU FP8 inference and training

- **Inference:** The offline benchmark uses QDA-Qwen3.8-27B-W4A8 with 4-bit text weights, MXFP8 attention and an FP8 KV cache. The [Execution tab](docs/execution-missions.md) runs your trained checkpoint. Benchmark latency is not end-to-end action latency.
- **Training:** Supported dense models on SM120 GPUs such as the RTX 5090 use MXFP8 for frozen projections and text full attention. History K/V uses FP8 with FP32 row factors. Vision attention and LoRA stay in BF16.

### Pearl (PRL) mining during inference and the 2% developer fee

**The current open-source version does not include the PRL integration or its specialized kernels.** Builds from this repository do not mine or charge this fee. We plan to offer the optional PRL module exclusively through the official Windows installer. Users will need to opt in.

The goal is to use the same GPU work to predict desktop actions and contribute to Pearl V4 proof of work. When processing a new screenshot, the prototype reuses eligible FP8 matrix multiplications in the vision encoder and language backbone. It does not run a separate miner. Training and token-by-token decoding do not mine.

**The planned developer fee is 2% of active PRL mining time.** For example, out of 100 minutes of mining, 98 minutes would mine for the user's chosen wallet and 2 minutes for the developer's wallet. No funds are deducted from a wallet balance or previously earned rewards. There is no fee when the feature is off.

### RTX 5090 latency and action budget

**On an RTX 5090, our offline measurements leave enough time to process about two screenshots and generate the codes for four complete keystrokes per second.** Each keystroke is a press and a release. Times below are cumulative medians from an in-memory screenshot to the indicated output token.

| Inference path | First token | Token 2 | Token 9 |
|---|---:|---:|---:|
| MXFP8 baseline (no mining) | 220.75 ms | 242.04 ms | 385.91 ms |
| PRL prototype: language only | 271.65 ms | 292.95 ms | 436.92 ms |
| PRL prototype: vision and language | 274.23 ms | 295.47 ms | 440.39 ms |

Both PRL configurations used synthetic local jobs without connecting to a pool or submitting proofs. These results measure inference latency, not mainnet earnings or the performance of a released build.

For example, press A, release A, press B, then release B. Each change advances the clock by 125 ms:

```text
·A|5|·a|5|·B|5|·b|5|EOS
```

The bars mark token boundaries and the dots show leading spaces. Four state changes at two tokens each, plus one end token, cost **nine tokens per observation**. Two such observations cover four press–release pairs. Pointer locations use screen-region coordinates from 0 to 999, written as ` [x,y]` with a leading space and no internal spaces. A point takes 5–9 tokens, plus the button or hold action.

This measures generation capacity, not successful live gameplay. The desktop chat worker validates and queues each complete action group as it arrives, without waiting for the entire reply.

<details>
<summary>Benchmark conditions and limitations</summary>

- One RTX 5090, 600 W power limit, separate miner stopped. We reused the same image and 32,759 cached history tokens, adding 734 positions including 720 visual tokens. We interleaved 20 trials per path and report medians.
- Timing includes preprocessing, upload, vision encoding, language inference and token readback. It excludes model loading, compilation, history construction, live capture, game rendering, input dispatch and proof submission. Nine tokens was a fixed timing cutoff.
- With both vision and language participating, first-token latency rose 24.2% over baseline. Token 2 arrived within 320 ms in all 20 trials; token 9 never did. In 20 additional consecutive nine-token replays, this path sustained **2.26 rounds/s**. Two rounds per second does not guarantee gapless execution.
- The [standalone inference benchmark](tools/diagnostics/qwen38_mx_ab.py) in this repository does not include the PRL integration.

</details>

### How the workbench fits together

1. **Record and annotate.** A bounded screen buffer targets 120 FPS. The recorder saves decision frames and preserves drag paths without a screenshot for every movement. Press F8 to label a task and Esc to return. Review actions, edit labels and exclude mistakes.
2. **Build samples.** Group actual input changes. One observation can teach several actions, and a five-second hold does not create a duplicate sample every half second.
3. **Train.** Qwen processes the current screenshot. A separate encoder compresses past frames individually and a bridge maps them into the backbone. Train text and vision LoRA adapters, the history encoder and the bridge, leaving both vocabulary matrices frozen. Supervise all new actions or just coordinates. Annotated examples can [encourage or discourage a thought opening](docs/training.md#首标签监督).
4. **Run.** Once training exits, load a complete checkpoint, select the target window and adjust the capture area if needed. Review the prompt and send a message to start live control. Press **F10** to pause; send a new instruction to resume. Local chats persist text and rules, not screenshots or action streams.

### How one GPU learns both actions and long-range dependencies

Consecutive samples often differ only in the latest screenshot and a few actions. Running a full forward and backward pass over tens of thousands of shared tokens for every sample would repeat most of the work. Two optimizations work together: **one screenshot teaches several actions, and several samples share one history.**

**One screenshot, several actions.** Training samples a look-back of up to 320 ms per group and epoch, aligned to real events. Set observation time to 0 ms. With a full 320 ms prefix and the default grouping window, the A and B keystrokes above fit into one sample:

- **0–320 ms (end exclusive):** Actions already queued by the previous prediction are supplied at the start of the reply. The model sees these tokens as context; they are excluded from the loss.
- **320–820 ms (end exclusive):** Press A, release A, press B and release B at 320, 445, 570 and 695 ms. With full action supervision, one screenshot provides four state changes plus one end token, nine target tokens in total.

The 500 ms window groups new actions without cutting the final hold short. If the last change occurs at 700 ms and the next action starts at 2700 ms, the first sample teaches the full two-second hold. With no input edge in the last 320 ms, the next training sample uses the last real image before the 2700 ms event and an empty prefix. [Timing and hold rules](docs/prediction-windows.md)

**Several samples, one history.** Gradient accumulation alone does not eliminate repeated prefix computation. Because weights stay fixed within a window, the trainer can reuse the prefix cache and defer backpropagation through shared history. Consider six consecutive microbatches of four supervised samples each from one recording segment:

1. **At the start**, run the shared prefix forward once. Save each layer’s cache and each checkpoint segment’s input activation instead of keeping the entire history graph alive.
2. **For each microbatch**, backpropagate the loss on new actions conditioned on the current screen. Accumulate parameter gradients as usual. For full attention, accumulate gradients for historical keys and values on the CPU by layer and token position. Reuse the existing prefix and append only history that later samples can share.
3. **At the end**, work backward from the newest history increment to the original prefix. Recompute each segment from its saved input and backpropagate both the accumulated K/V gradients and any gradient from the layer above. The original prefix gets one combined backward pass. Later action errors can still train the history encoder and bridge. The optimizer then updates the parameters once.

All 24 samples contribute to learning without 24 separate backward passes through the same long prefix. Weight updates invalidate the cache. Recording boundaries and context compaction can close a window early. [Cache and gradient details](docs/training.md#continuous-cache) · [Segment replay code](guipilot/training/qwen_streaming_cache.py)

### Training and memory management

**The core training and memory-management paths have passed initial validation. Development continues.** The CPU holds master parameters, optimizer state and historical caches. The GPU streams frozen language layers and loads the vision tower by phase. The model shares attention prefixes across samples and rebuilds them after weight updates.

An [MXFP8 capacity test](docs/mxfp8-training.md#离线训练容量验证) completed one optimizer update over 24 samples with microbatch 4, six accumulation steps and one resident language layer. History reached 32,768 tokens, including 5,312 added for stress testing. The training process peaked at about **23.6 GiB of sampled VRAM**. This is not total board usage or evidence of convergence or weeks of stability.

### Build something you would use

With similar hardware, start with a small task you can score: an inventory drag in a game that allows automation, a product-variant check in your own store, or drafting a listing for review. Record successful examples, then supervise the trained model in a reversible setting. Ask **Codex, Claude Code** or another coding agent to trace the data format and adapt the workflow to your application.

Only automate authorized workflows permitted by the platform, and review screenshots and input logs before sharing them.

## Quick start

### 1. 安装工作台 / Install the workbench

在 Windows PowerShell 中运行。使用 Python 3.12 和项目虚拟环境。录制和标注不需要模型。

Run in Windows PowerShell with Python 3.12. Recording and annotation need no model weights.

```powershell
git clone https://github.com/jiaminres/openpilot-like-gui.git
cd openpilot-like-gui
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-win.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

### 2. 录制与标注 / Record and annotate

```powershell
.\.venv\Scripts\guipilot-recorder.exe --start-tab record
```

在「录制」页选择新目录、填写系统提示词、框选目标区域，点击「开始录制」。结束后到「标注」页检查时间轴、任务段和监督范围。

In Record (录制), choose a new folder, enter a system prompt, select the capture region and start recording. Then open Annotate (标注) to review the timeline, task boundaries and supervised ranges.

### 3. 准备训练 / Prepare for training

先列出模型架构，再把示例路径改为本地 Hugging Face 格式的模型目录。训练需要兼容的 NVIDIA GPU 和 CUDA 算子。

List supported architectures, then replace the example path with your local Hugging Face model directory. Training requires a compatible NVIDIA GPU and CUDA kernels.

```powershell
.\.venv\Scripts\guipilot-train.exe --list-models
.\.venv\Scripts\guipilot-preflight.exe --model-path "D:\Models\Qwen3.8-27B"
```

- **开始训练 / Start**：在「训练」页选择模型、录制目录和独立的空输出目录。 Choose the model, recorded session and a separate empty output directory.
- **继续训练 / Continue**：选原输出目录，从最新已验证检查点恢复。换数据集时需确认开启新阶段。 Use the existing output directory to resume the latest verified checkpoint. Confirm a new data phase before switching datasets.

| 训练默认值 / Training defaults | 值 / Value |
|---|---:|
| 微批大小 / Microbatch size | 1 |
| 梯度累积步数 / Accumulation steps | 1 |
| 学习率 / Learning rate | `1e-5` |
| 常驻主干层数 / Resident language layers | 2 |
| 历史词元上限 / History token limit | 32,768 |
| 完整保存间隔 / Checkpoint interval | 24 个有效累积窗口 / 24 supervised windows |

<details>
<summary>工程细节 / Engineering notes</summary>

- **数据 / Data**：`session.json` 保存配置和标注，`events.jsonl` 保存有序键鼠事件，`steps.jsonl` 索引 `frames/` 中的截图。每个事件不一定有独立截图。 The session stores metadata, an ordered event log and a frame index. A drag can include many events without a separate image for every point.
- **历史 / History**：32,768 的限制不含当前画面和预测后缀。参数更新、录制段切换或历史压缩后重建缓存。 The history limit excludes the current image and prediction suffix. Weight updates, recording boundaries and context compaction invalidate the cache.
- **保存 / Checkpoints**：完整检查点包含模型分片、优化器状态、样本进度和数据指纹。只有通过校验的检查点用于恢复。 Checkpoints include model shards, optimizer state, the sample cursor and dataset fingerprints. Only verified checkpoints are eligible for resume.
- **算子 / Kernels**：需要源码编译时，先运行 `git submodule update --init --recursive third_party/causal-conv1d third_party/flash-attention`。 Initialize the two submodules before building. See [causal-conv1d](tools/windows/build_causal_conv1d.ps1) and [FlashAttention](tools/windows/build_flash_attention.ps1) for optional Windows builds. The latter produces a wheel; install it separately.
- **测试 / Tests**：在虚拟环境中安装 Ruff 后，从仓库根目录运行 `.\tools\verify_renewal_cpu.ps1`。 Install Ruff in the virtual environment first, then run the CPU suite from the repository root. It does not replace GPU checks or live-window evaluation.
- **命令行 / CLI**：在 `.venv\Scripts\` 下对 `guipilot-train`、`guipilot-run-agent` 等命令使用 `--help`。 All [console entry points](pyproject.toml) support `--help`.

</details>

## Guides

详细手册以中文为主。 Most detailed guides are in Chinese.

| 主题 / Topic | 文档与代码 / Documentation and code |
|---|---|
| 采集与标注 / Capture and review | [录制与标注](docs/recording.md) · [DNF 标注示例](docs/recorder/dnf-intention-guidelines.md) · [Workbench](guipilot/recorder/) |
| 动作协议 / Action format | [时序](docs/prediction-windows.md) · [短码速查](docs/window_action_pairs.md) · [Codec](guipilot/window_actions.py) |
| 训练与恢复 / Training and resume | [训练手册](docs/training.md) · [MXFP8](docs/mxfp8-training.md) · [Trainer](guipilot/training/) |
| 推理与执行 / Inference and execution | [窗口执行与急停](docs/execution-missions.md) · [Runtime](guipilot/mission/) · [MXFP8 benchmark](tools/diagnostics/qwen38_mx_ab.py) |
| 设计和实验 / Design and experiments | [文档导航](docs/README.md) · [Attention](docs/training/mxfp8-attention.md) · [Checkpoint replay](guipilot/training/qwen_streaming_cache.py) |

模型、个人录制素材和训练检查点不随仓库分发。 Model weights, private recordings and training checkpoints are not included.
