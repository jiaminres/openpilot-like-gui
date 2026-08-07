# openpilot-like-gui

**把一次真实的 Windows 操作，录成能回放、能标注、能断点续训的 GUI VLA 轨迹。**

`openpilot-like-gui` 关注的不是“让模型点一下按钮”，而是更难的那一段：长时间桌面操作怎样被准确记录，视觉历史怎样进入模型，35B 级主干怎样在有限显存里持续训练，以及训练中断后怎样从可信状态继续。

项目借鉴 openpilot 的连续感知思路，把当前桌面、历史帧、键鼠状态和局部任务组织成一条 Session，再交给 Qwen3.6-35B-A3B 与 openpilot-like 历史视觉编码器训练。

现在可以完整展示的是 **录制、标注、数据构造、训练和恢复**。在线推理闭环仍在施工，仓库不会把现有脚手架包装成已经可用的桌面智能体。

## 现在能做什么

| 模块 | 状态 | 当前能力 |
| --- | --- | --- |
| Windows 录制 | 可用 | Raw Input 事件驱动截图、拖拽、滚轮、暂停、续录和物理像素选区 |
| 标注工作台 | 可用 | Session 回放、局部任务、意图、include/exclude、关键帧和训练配置 |
| Session 数据 | 可用 | current-to-target transition、历史抽样、严格 compact 和连续前缀分段 |
| Qwen3.6 训练 | 可用 | 冻结主干流式驻留、LoRA、GUI 模块训练、CPU AdamW 和持续 Cache |
| Checkpoint | 可用 | 完整模型、Optimizer、进度、数据指纹、发布校验和恢复 |
| Action 工具链 | 可用 | Token 解析、离线回放、安全限制和 Windows 执行器测试 |
| 在线推理 | 未完成 | 训练 Artifact 尚未接入长期运行的多客户端推理服务 |

## 它和普通录屏脚本的区别

**事件发生时才记录。** 键盘和鼠标按下/释放、滚轮、拖拽会各自留下时间点。普通悬停和长按等待不会周期刷图，快速的错误点击与随后发生的正确点击也不会被挤进同一个固定时间窗。

**Session 不是一堆 PNG。** 系统提示词、局部任务、输入保持态、真实事件间隔、单帧意图和训练有效性都保存在同一条时间轴上。录完可以回看，可以修，也可以继续录。

**训练不是把 35B 模型整块塞进显存。** 冻结 Qwen 主干按执行顺序组成 CPU bucket，在预分配 GPU Slot Ring 中滚动；LoRA、视觉模块和其他可训练参数走 resident 路径。Full-attention KV block 与 linear-attention state 在 Runtime 初始化时一次分配，后续 Step 复用。

**长跑要能恢复。** Artifact 同时保存模型、CPU AdamW 动量、Epoch 位置、训练配置和数据集指纹。Session 被改过、顺序换过或结构对不上时，恢复会明确失败，而不是从一个看似接近的位置继续。

## 数据怎么走

```text
Windows desktop
├── current screenshot
└── keyboard / mouse event
        |
        v
Recorder Studio
├── session.json
├── steps.jsonl
├── frames/*.png
└── annotation metadata
        |
        v
Session training builder
├── current frame ----------> Qwen native vision tower
├── historical frame pairs -> openpilot-like vision encoder
├── system + local task ----> chat context
└── next input state -------> GUI action tokens
        |
        v
GuiVLAModel
├── Qwen3.6-35B-A3B
├── historical vision encoder
├── VisualMemoryBridge
└── QKV / linear-attention LoRA
        |
        v
Verified training artifact
├── full model weights
├── tokenizer and config
├── CPU AdamW state
└── progress + dataset fingerprint
```

当前帧保留 Qwen 原生视觉路径。历史帧以相邻 RGB 帧对进入 openpilot-like 编码器，转换为 `12 x 384 x 672` 的 YUV420 输入，再通过 VisualMemoryBridge 映射到 Qwen hidden space。

## 快速开始

### 1. 准备环境

当前开发环境是 Windows、Python 3.12、NVIDIA CUDA GPU，以及仓库根目录下的 `.venv`。

```powershell
git submodule update --init --recursive

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-win.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

`requirements-win.txt` 当前固定 PyTorch 2.11 + CUDA 13.0、Transformers 5.10、Triton Windows 和训练依赖。不要用全局 Python 启动大模型训练。

可选 Windows 算子：

```powershell
.\tools\windows\build_causal_conv1d.ps1
.\tools\windows\build_flash_attention.ps1
```

它们不是打开录制数据或运行普通单元测试的前提。

### 2. 启动录制器

```powershell
& .\.venv\Scripts\guipilot-recorder.exe
```

目录直接在 GUI 里选择。开始前需要填写这个 Session 唯一的系统提示词，再用“桌面取框”选定真实捕获区域。

续录已有目录时，当前系统提示词会覆盖该 Session 的旧值，并统一作用于全部 Step；标注页里的局部任务段仍然独立。普通应用通常不要求管理员权限，录制管理员程序或受保护游戏时，录制器需要与目标程序保持相同权限。

完整流程见 [录制与标注手册](docs/recording.md)。

### 3. 准备本地模型

模型文件不随仓库分发。`--model-path` 需要指向 HuggingFace 风格目录：

```text
Qwen3.6-35B-A3B/
├── config.json
├── tokenizer.json
├── tokenizer_config.json
├── model.safetensors.index.json
└── model-*.safetensors
```

先执行环境检查：

```powershell
& .\.venv\Scripts\guipilot-preflight.exe `
  --model-path C:\path\to\Qwen3.6-35B-A3B `
  --min-free-vram-gb 20
```

检查末尾应为：

```text
overall: ok
```

### 4. 启动训练

训练既可以从工作台的“训练”页启动，也可以直接使用：

```text
guipilot-train
```

真实训练必须显式给出正数 `--max-resident-parameter-gb`。锁页内存、Micro Batch、梯度累积和 LoRA Rank 都与机器资源强相关，不应照搬一组数字到所有电脑。

[训练与恢复手册](docs/training.md) 提供了当前开发机使用的完整 PowerShell 命令、内存口径、300 Step 观察方法和恢复示例。

## Session 里保存什么

```text
D:\dnf-session\
├── session.json
├── steps.jsonl
├── frames\
│   └── frame_*.png
└── thumbnails\
    └── frame_*.png
```

`session.json` 保存会话级系统提示词、捕获区域、局部任务段、训练区间、意图和坐标协议。`steps.jsonl` 保存每个真实事件的截图、时间、键盘保持态、鼠标按钮保持态、坐标和滚轮量。

相邻 Step 构成一个训练 turn：

```text
当前画面 + 当前输入状态  ->  下一 Step 的输入状态
```

鼠标位置统一映射到 `1500 x 1500` 参考坐标系，训练时再编码成绝对指针、相对位移或滚轮 Action Token。

## 训练实现摘要

训练时冻结 Qwen decoder layer 的 base 参数，主要训练：

- Qwen 文本 Q/K/V 与 linear-attention QKV LoRA。
- Qwen input embedding、final norm 和 lm head。
- Qwen 原生视觉塔。
- openpilot-like 历史视觉编码器和 VisualMemoryBridge。

冻结主干参数保存在连续 CPU Store 中，按 bucket 传入 GPU。Resident 参数使用 CPU fp32 master 和 AdamW `m/v`；GPU bf16 梯度按连续 storage 传回 CPU，更新后再通过 bf16 staging 回载。

Continuous Cache 只在参数版本一致时复用。梯度累积窗口完成并更新参数后，旧 Cache Block 会归还 Runtime Pool；Pool Storage 保持不变，下一次 Replay 直接覆盖原位置。

## Checkpoint 与恢复

完整 Artifact 采用 HuggingFace 风格分片，并增加 `guipilot_production_manifest.json` 与 Optimizer 分片：

```text
step-000000100\
├── config.json
├── tokenizer.json
├── model.safetensors.index.json
├── model-00001-of-*.safetensors
├── optimizer.safetensors.index.json
├── optimizer-00001-of-*.safetensors
└── guipilot_production_manifest.json
```

保存先进入隐藏 `.incomplete` 目录，校验通过后才正式发布。`--full-save-interval-steps 0` 只关闭周期保存，正常结束仍会写最终可恢复 Artifact。

恢复时把 `--model-path` 指向具体 `step-*` 目录，不要传输出根目录或 Manifest 文件。

## 命令入口

| 命令 | 用途 |
| --- | --- |
| `guipilot-recorder` | 统一录制、标注和训练工作台 |
| `guipilot-train` | 唯一生产训练入口 |
| `guipilot-preflight` | 模型、环境、CUDA 与算子检查 |
| `guipilot-training-metrics` | 汇总训练耗时和瓶颈 |
| `guipilot-export-session` | 导出 Session 动作 |
| `guipilot-decode-actions` | 解码 GUI Action Token |
| `guipilot-replay-actions` | 离线回放动作 |
| `guipilot-run-agent` | 推理组件联调；尚不是生产在线 Agent |

执行 `命令 --help` 可以查看当前参数。带日期的旧文档如果与 `--help` 冲突，以当前代码和测试为准。

## 代码目录

```text
guipilot/
├── capture/       屏幕、Raw Input、Session Writer 和图像预处理
├── recorder/      录制、标注、训练工作台
├── data/          Session 读取、样本构造、Batch 和数据指纹
├── models/        Qwen 本地实现、GUI VLA、视觉模块和 Token 协议
├── training/      参数驻留、Continuous Cache、CPU AdamW 和 Checkpoint
├── actions/       Action Parser、Decoder 与 Adapter
├── executor/      Dry-run 与 Windows 键鼠执行器
├── inference/     当前推理脚手架
├── controls/      控制协议和安全限制
└── quant/         Routed Expert QAT
```

## 文档

- [文档导航](docs/README.md)
- [录制与标注](docs/recording.md)
- [训练与恢复](docs/training.md)
- [DNF 标注规范](docs/recorder/2026-06-12-dnf-annotation-guidelines-v0.1.md)
- [训练代码审计交接](docs/2026-07-10-training-audit-handoff.md)

`docs/` 中带日期和版本号的文件保留了设计演进，不会为了匹配今天的接口而改写历史结论。

## 验证

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check guipilot
.\.venv\Scripts\python.exe -m compileall -q guipilot tests
```

单元测试通过不能替代目标机器上的 Preflight 和真实短步训练。实际训练会加载数十亿参数、申请锁页内存，并在结束时写出完整模型 Artifact。

## 还没做完

- 训练 Artifact 到长期在线推理服务的完整接线。
- 多客户端独立 Cache、请求隔离和故障恢复。
- 支持反向传播的 paged full attention；当前 committed KV 仍会按算子需要物化为 dense K/V。
- 面向真实桌面的长期安全评估与部署标准。

录制和训练链已经能跑，推理闭环还没有完成。这是当前项目最准确的边界。
