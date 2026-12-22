# openpilot-like-gui

[简体中文](#简体中文) · [English](#english) · [安装与预演 / Quick start](#quick-start) · [文档 / Guides](#guides)

**用自己的桌面操作训练 Windows 智能体，在单卡上探索 MXFP8 推理与 PRL 协同挖矿。**

**Train a Windows agent from your own demonstrations and explore MXFP8 inference with PRL mining on a single GPU.**

## 简体中文

我的开发和训练环境是 **1 张 RTX 5090（32 GB 显存）+ 160 GB DDR5 内存**，不是最低配置。工作台包括录制、标注、训练和执行四页，支持 Qwen3.8-27B（稠密）和 Qwen3.6-35B-A3B（MoE）。没有模型也可以先[录一段操作或运行合成预演](#quick-start)。

### PRL 协同挖矿与 FP8 推理

模型在看图、预测动作的同时，能不能用同一次矩阵乘法参与 **Pearl（PRL）V4** 的工作量证明？我把 PRL 的 FP8 计算接进了推理算子，测试时关闭了独立矿工。

- **推理**：实验使用 QDA-Qwen3.8-27B-W4A8，文本权重以 4 位存放，采用 MXFP8 注意力和 FP8 KV 缓存。处理新画面（Prefill）时，视觉塔和文本主干中符合条件的投影会对输入加噪，执行 FP8 矩阵乘法并检测命中，再校正噪声对推理结果的影响。逐词解码、注意力计算和输出头不参与挖矿。
- **训练**：面向 RTX 5090 等 SM120 显卡和支持的稠密基座，固定使用 MXFP8 加速冻结投影与文本全注意力，历史 K/V 用 FP8 加 FP32 行系数保存。视觉注意力核心与 LoRA 保持 BF16。训练器不挖矿，也不连接矿池。
- **验证**：视觉和文本各有一份 V4 明文证明通过了本地验证。使用合成任务，未向矿池提交，不代表主网收益。联合推理是独立实验，不是工作台默认后端。

### 5090 能多快看图、出动作？

**按离线实测速度估算，RTX 5090 每秒能处理约 2 帧画面，并生成约 4 次完整按键所需的短码。** 一次按键包括按下和松开。下表从处理内存中的截图开始计时，列出各词元到达时间的中位数。

| 推理路径 | 首词元 | 第 2 个词元 | 第 9 个词元 |
|---|---:|---:|---:|
| MXFP8 推理 | 220.75 ms | 242.04 ms | 385.91 ms |
| 仅文本主干参与 PRL | 271.65 ms | 292.95 ms | 436.92 ms |
| 视觉塔和文本主干参与 PRL | 274.23 ms | 295.47 ms | 440.39 ms |

例如，半秒内按下 A、松开 A、按下 B、松开 B，每次变化后保持 125 ms：

```text
·A|5|·a|5|·B|5|·b|5|EOS
```

`|` 标出词元边界，`·` 表示前导空格，两者都不是额外词元。每次变化用 2 个词元，4 次变化加 1 个结束符，共 **9 个词元**。每秒两轮就是 8 次变化，即 4 次完整按键。坐标、拖拽和更复杂的组合会占用更多词元。

视觉塔和文本主干同时参与 PRL 时，连续回放 20 轮，每轮生成 9 个词元，实测 **2.26 轮/秒**，最慢一轮 448.92 ms。这里测的是生成速度，未在游戏中实际发送按键。执行器目前要等完整回复通过校验，后续将改为[每个动作完整后立即校验入队、到点执行](docs/execution-missions.md#后续开发要求按动作流式执行)。

<details>
<summary>测试条件与限制</summary>

- 单张 RTX 5090，功耗上限 600 W，独立矿工关闭。复用同一张截图和 32,759 个历史词元，新增 734 个位置，其中 720 个是视觉词元。三组交替各测 20 次，另测 20 轮连续短回放。
- 图像预处理、上传、视觉编码、主干推理和词元回读都计时。模型加载、首次编译、历史构建、实时抓屏、游戏渲染竞争、输入调度及命中后的证明提交不计入。旧标签样本的完整自由回复用了 28 个词元；9 词元是定长测速。
- 视觉和文本联合组的首词延迟比基线增加 24.2%。20 次测试都在 320 ms 提前量内拿到了第 2 个词元，但没有一次能在这段时间内拿到第 9 个。每秒能完成两轮计算，不代表现有执行器能无缝衔接。
- [测试脚本](tools/diagnostics/qwen38_pearl_prefill.py)使用固定输入校验，需要单独准备兼容的模型、历史素材和旋转矩阵。仓库不分发这些文件。参见 [Pearl 环境与验证](docs/pearl-training.md)。

</details>

### 从录制到训练

1. **录制与标注**：默认以 120 FPS 为目标采集画面到有界缓冲，按事件保留关键截图和拖拽轨迹。按 F8 打开任务圆盘，Esc 退出。标注页可以复查操作、补充任务、排除错误片段。录制帧率不等于模型看图频率。
2. **构建样本**：按真实键鼠变化分组。一次观察可以对应多个动作；连续按住方向键 5 秒，也不会每隔半秒生成一份重复样本。
3. **训练**：当前画面走 Qwen 原生视觉塔，历史截图由独立编码器逐张压缩，再由桥接器送入主干。原生输入和输出词表冻结，训练主干与视觉塔的 LoRA、历史编码器和桥接器。可监督全部新动作或仅监督坐标，参与损失的词元等权。
4. **执行**：默认仅预演，不发送真实输入。控制真实窗口需要兼容的训练产物、匹配的评估报告、指定目标窗口和明确确认。真实执行时可用 F10 急停。

### 单卡怎样兼顾动作预测和长历史学习？

相邻样本往往只有当前画面和最近几步操作不同。如果每个样本都把数万个历史词元重新前向、反向一遍，单卡就会反复计算几乎相同的内容。这里有两项互补的优化：**一张图教多个动作，多个样本共用一段历史。**

**一张图教多个动作。** 以截图为 0 ms，按默认提前量和合并窗口，上面 A、B 两次按键可以放进同一个样本：

- **0–320 ms（不含 320 ms）**：上一轮已安排、尚未执行的操作。程序把短码预填在回复开头，模型能看到，但不需要再预测，这些位置不计损失。
- **320–820 ms（不含 820 ms）**：在 320、445、570、695 ms 依次按下 A、松开 A、按下 B、松开 B。全动作训练只需用这一张图监督 4 次变化和 1 个结束符，共 9 个词元。

500 ms 限制的是哪些新动作合为一组，不截断最后一个动作的保持时间。例如，若最后一次变化发生在 700 ms，此后保持 2 秒，直到 2700 ms 才有新动作，第一条样本就学习完整的 2 秒。下一条样本在 2380 ms 观察，最后 320 ms 作为已知输入。[样本时序与长按规则](docs/prediction-windows.md)

**多个样本共用一段历史。** 仅靠梯度累积不会省掉重复的历史计算。关键是窗口内权重不变，可以复用历史缓存，把共享历史的反向传播留到窗口末尾。以同一录制段里连续 6 个有监督的微批、每批 4 个样本为例：

1. **窗口开始**：对公共长前缀做一次前向，保存各层缓存和每个重算段的输入激活，无需保留整条历史计算图。
2. **每个微批**：根据当前画面预测新动作，计算动作损失并反传。可训练参数的梯度照常累加；全注意力层对历史 K、V 的梯度按层和词元位置累加到 CPU 内存。后续微批复用已有前缀，只追加可以共享的新历史。
3. **窗口结束**：从最新的历史增量倒推到最初的长前缀。每段从保存的输入重算，把累计的 K、V 梯度与上层传来的梯度一起反传。最初的公共长前缀只需集中回传一次，历史编码器和桥接器也能从后续动作的误差中学习。最后统一更新一次参数。

这样，24 个样本仍各自贡献监督信号，省下的是对同一段长历史的重复计算。参数更新后不能沿用旧缓存；录制段切换或历史压缩也会提前结束窗口。[缓存与反传细节](docs/training.md#continuous-cache) · [分段重算源码](guipilot/training/qwen_streaming_cache.py)

### 训练与内存管理

**训练、显存和主机内存管理的主要流程已完成基础验证，项目仍在持续开发。** CPU 保存参数主副本、优化器状态和历史缓存；GPU 只按需装入有限层的冻结主干，原生视觉塔按阶段整体装卸。全注意力共享历史前缀，参数更新后重建缓存。

一次 [MXFP8 容量短测](docs/pearl-training.md#离线训练容量验证)使用微批 4、梯度累积 6 步、常驻 1 层，历史最长 32,768 个词元（含 5,312 个补长词元）。24 个样本完成一次参数更新，训练进程显存采样峰值约 **23.6 GiB**。这不是整卡总用量，也不能代替数周稳定性和模型收敛验证。

### 用自己的数据做一个工具

如果你有相近的硬件，可以先挑一个自己熟悉、能判断成败的小任务。例如，在允许自动化的游戏里测试背包拖拽，或在自营店铺后台核对商品规格、生成待审核草稿。先录一段成功示范，再留一段不参加训练的会话做评估。让 **Codex、Claude Code** 等编程智能体帮你读懂数据格式、写回放测试，再按自己的工作流改造执行器。

如果 PRL 的 FP8 方案在主网落地，并且有兼容的矿池和提交接口，我希望个人开发者能让同一张显卡既运行自己的工具，又参与挖矿。先用自己的数据训练模型，再让推理产生的计算参与证明。即使不计挖矿，减少重复劳动、提供定制自动化服务，本身也可能创造价值。请只在获得授权且平台允许的场景使用，分享前检查截图和键鼠记录中的隐私信息。

## English

I develop and train this project on **one RTX 5090 with 32 GB of VRAM and 160 GB of DDR5 system memory**. That's my test machine, not a minimum requirement. The Windows workbench combines recording, annotation, training and execution. It supports Qwen3.8-27B (dense) and Qwen3.6-35B-A3B (MoE). You can [record a session or try the synthetic demo](#quick-start) without model weights.

### FP8 inference with Pearl (PRL) mining

Can the same GPU work that predicts a desktop action also contribute to proof of work? This experiment integrates **Pearl V4** into eligible matrix multiplications during inference. It does not run a separate miner alongside the model.

- **Inference:** The benchmark uses QDA-Qwen3.8-27B-W4A8 with 4-bit text weights, MXFP8 attention and an FP8 KV cache. During prefill, eligible vision and language projections add noise to their inputs, run FP8 matrix multiplication, check for hits and correct for the noise in the model output. Single-token decoding, attention and the output head do not mine.
- **Training:** Supported dense models on SM120 GPUs such as the RTX 5090 use MXFP8 for frozen projections and text full attention. History K/V uses FP8 with FP32 row factors. Vision attention and LoRA stay in BF16. The trainer does not mine or connect to a pool.
- **Validation:** One vision proof and one language proof passed local V4 plain-proof verification using a synthetic job. This is a standalone experiment, not the default desktop backend. No shares were submitted and no mainnet earnings were measured.

### RTX 5090 latency and action budget

**On an RTX 5090, our offline measurements leave enough time to process about two screenshots and generate the codes for four complete keystrokes per second.** Each keystroke is a press and a release. Times below are cumulative medians from an in-memory screenshot to the indicated output token.

| Inference path | First token | Token 2 | Token 9 |
|---|---:|---:|---:|
| MXFP8 baseline | 220.75 ms | 242.04 ms | 385.91 ms |
| PRL on language projections | 271.65 ms | 292.95 ms | 436.92 ms |
| PRL on vision and language projections | 274.23 ms | 295.47 ms | 440.39 ms |

For example, press A, release A, press B, then release B. Each change advances the clock by 125 ms:

```text
·A|5|·a|5|·B|5|·b|5|EOS
```

The bars mark token boundaries and the dots show leading spaces. Four state changes at two tokens each, plus one end token, cost **nine tokens per observation**. Two such observations cover four press–release pairs. Pointer coordinates and drag paths cost more tokens.

In 20 consecutive nine-token replays, the combined path sustained **2.26 rounds/s**. The slowest round took 448.92 ms. This measures generation capacity, not successful live gameplay. The executor still validates a complete reply before accepting it. The next step is to validate and queue each complete action as it arrives and dispatch it when due.

<details>
<summary>Benchmark conditions and limitations</summary>

- One RTX 5090, 600 W power limit, separate miner stopped. Same image and 32,759 cached history tokens, plus 734 new positions including 720 visual tokens. We interleaved 20 trials per path and ran 20 additional nine-token replays.
- Timing includes preprocessing, upload, vision encoding, language inference and token readback. It excludes model loading, compilation, history construction, live capture, game rendering, input dispatch and proof submission. The original sample's unconstrained response used 28 tokens in the older format. Nine tokens was a fixed timing cutoff.
- Joint prefill added 24.2% to first-token latency. Token 2 arrived within the 320 ms lookahead in all 20 trials. Token 9 arrived after that deadline in every trial. Two rounds per second does not guarantee gapless execution.
- The [benchmark](tools/diagnostics/qwen38_pearl_prefill.py) checks a fixed fixture. It requires a compatible model, history sample and rotation matrix, none of which are distributed here. See [Pearl setup and checks](docs/pearl-training.md) (Chinese).

</details>

### How the workbench fits together

1. **Record and annotate.** A bounded screen buffer targets 120 FPS. The recorder saves decision frames and preserves drag paths without a screenshot for every movement. Press F8 to label a task and Esc to return. Review actions, edit labels and exclude mistakes.
2. **Build samples.** Group actual input changes. One observation can teach several actions, and a five-second hold does not create a duplicate sample every half second.
3. **Train.** Qwen processes the current screenshot. A separate encoder compresses past frames individually and a bridge maps them into the backbone. Train text and vision LoRA adapters, the history encoder and the bridge, leaving both vocabulary matrices frozen. Supervise all new actions or just coordinates with equal weight per supervised token.
4. **Run.** Dry run is the default. Real input requires a compatible checkpoint, a matching evaluation report, a target window and explicit confirmation. F10 is the emergency stop during live execution.

### How one GPU learns both actions and long-range dependencies

Consecutive samples often differ only in the latest screenshot and a few actions. Running a full forward and backward pass over tens of thousands of shared tokens for every sample would repeat most of the work. Two optimizations work together: **one screenshot teaches several actions, and several samples share one history.**

**One screenshot, several actions.** Set the observation time to 0 ms. With the default lookahead and grouping window, the A and B keystrokes above fit into one sample:

- **0–320 ms (end exclusive):** Actions already queued by the previous prediction are supplied at the start of the reply. The model sees these tokens as context; they are excluded from the loss.
- **320–820 ms (end exclusive):** Press A, release A, press B and release B at 320, 445, 570 and 695 ms. With full action supervision, one screenshot provides four state changes plus one end token, nine target tokens in total.

The 500 ms window groups new actions without cutting the final hold short. If the last change occurs at 700 ms and the next action starts at 2700 ms, the first sample teaches the full two-second hold. The next observation is at 2380 ms, with the remaining 320 ms supplied as known input. [Timing and hold rules](docs/prediction-windows.md)

**Several samples, one history.** Gradient accumulation alone does not eliminate repeated prefix computation. Because weights stay fixed within a window, the trainer can reuse the prefix cache and defer backpropagation through shared history. Consider six consecutive microbatches of four supervised samples each from one recording segment:

1. **At the start**, run the shared prefix forward once. Save each layer’s cache and each checkpoint segment’s input activation instead of keeping the entire history graph alive.
2. **For each microbatch**, backpropagate the loss on new actions conditioned on the current screen. Accumulate parameter gradients as usual. For full attention, accumulate gradients for historical keys and values on the CPU by layer and token position. Reuse the existing prefix and append only history that later samples can share.
3. **At the end**, work backward from the newest history increment to the original prefix. Recompute each segment from its saved input and backpropagate both the accumulated K/V gradients and any gradient from the layer above. The original prefix gets one combined backward pass. Later action errors can still train the history encoder and bridge. The optimizer then updates the parameters once.

All 24 samples contribute to learning without 24 separate backward passes through the same long prefix. Weight updates invalidate the cache. Recording boundaries and context compaction can close a window early. [Cache and gradient details](docs/training.md#continuous-cache) · [Segment replay code](guipilot/training/qwen_streaming_cache.py)

### Training and memory management

**The core training and memory-management paths have passed initial validation. Development continues.** The CPU holds master parameters, optimizer state and historical caches. The GPU streams frozen language layers and loads the vision tower by phase. The model shares attention prefixes across samples and rebuilds them after weight updates.

An [MXFP8 capacity test](docs/pearl-training.md#离线训练容量验证) completed one optimizer update over 24 samples with microbatch 4, six accumulation steps and one resident language layer. History reached 32,768 tokens, including 5,312 added for stress testing. The training process peaked at about **23.6 GiB of sampled VRAM**. This is not total board usage or evidence of convergence or weeks of stability.

### Build something you would use

With similar hardware, start with a small task you can score: an inventory drag in a game that allows automation, a product-variant check in your own store, or drafting a listing for review. Record successes and failures. Hold out a session for evaluation. Ask **Codex, Claude Code** or another coding agent to trace the data format, write a replay test and adapt the workflow to your application.

If PRL brings FP8 to mainnet and compatible pool interfaces become available, you could train a model for your own workflows, then use its inference work to contribute proofs instead of dedicating the GPU solely to mining. Saving time or building custom automation for others can have value even without mining rewards. Only automate authorized workflows permitted by the platform, and review screenshots and input logs before sharing them.

## Quick start

### 1. 安装工作台 / Install the workbench

在 Windows PowerShell 中运行。使用 Python 3.12 和项目虚拟环境。录制和合成预演不需要模型、Pearl 或矿池账户。

Run in Windows PowerShell with Python 3.12. Recording and the synthetic demo need no model weights, Pearl installation or pool account.

```powershell
git clone https://github.com/jiaminres/openpilot-like-gui.git
cd openpilot-like-gui
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-win.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

### 2. 先预演，再录制 / Preview, then record

```powershell
.\.venv\Scripts\guipilot-recorder.exe --start-tab execution
```

在「执行」页选择「演示脚本 + 合成测试画面 + 仅预演」，点击「开始预演」。要录制自己的任务，切到「录制」，选择新目录、填写系统提示词、取框并开始录制。结束后到「标注」页检查时间轴。

On the Execution tab (执行), choose the demo script, synthetic screen and dry run, then click Start Preview (开始预演). To capture your own task, switch to Record (录制), choose a new directory, enter a system prompt and select the screen region. Review the timeline under Annotate (标注).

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
- **命令行 / CLI**：在 `.venv\Scripts\` 下对 `guipilot-train`、`guipilot-run-agent` 等命令使用 `--help`。 All [console entry points](pyproject.toml) support `--help`. The [offline evaluator](guipilot/eval_cli.py) is available as `python -m guipilot.eval_cli` in the virtual environment.

</details>

## Guides

详细手册以中文为主。 Most detailed guides are in Chinese.

| 主题 / Topic | 文档与代码 / Documentation and code |
|---|---|
| 采集与标注 / Capture and review | [录制与标注](docs/recording.md) · [DNF 标注示例](docs/recorder/2026-06-12-dnf-annotation-guidelines-v0.1.md) · [Workbench](guipilot/recorder/) |
| 动作协议 / Action format | [时序](docs/prediction-windows.md) · [短码速查](docs/window_action_pairs.md) · [Codec](guipilot/window_actions.py) |
| 训练与恢复 / Training and resume | [训练手册](docs/training.md) · [MXFP8](docs/pearl-training.md) · [Trainer](guipilot/training/) |
| 推理与执行 / Inference and execution | [长任务与预演](docs/execution-missions.md) · [Runtime](guipilot/mission/) · [PRL benchmark](tools/diagnostics/qwen38_pearl_prefill.py) |
| 设计和实验 / Design and experiments | [文档导航](docs/README.md) · [Static W4 weights](docs/2026-12-15-pearl-static-weight.md) · [Checkpoint replay](docs/training/2026-12-15-history-replay-ab.md) |

模型、个人录制素材和训练检查点不随仓库分发。 Model weights, private recordings and training checkpoints are not included.
