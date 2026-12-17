# openpilot-like-gui

**把一次真实的 Windows 操作，录成能回放、能标注、能断点续训的 GUI VLA 轨迹。**

这是一个面向 Windows 的桌面操作研究项目，包含录制、标注、训练和执行四个工作页。训练输入来自当前画面、历史截图、键鼠状态和任务描述，支持 Qwen3.6-35B-A3B 和 Qwen3.8-27B。

第一次使用，建议先打开[录制与标注手册](docs/recording.md)，采集一段短操作，再到[执行页](docs/execution-missions.md)用合成画面预演。录制和预演不需要下载 27B 模型。

**当前动作协议**：用 Qwen 原生词表表示键鼠操作，每个短码由动作名和参数两个词元组成。密集动作默认按 500 ms 合并；长按期间没有新变化，就不反复生成样本。详见[样本时序](docs/prediction-windows.md)和[双词元速查表](docs/window_action_pairs.md)。

**验证边界**：工作台默认只预演，不发送真实键鼠输入。真实执行需要兼容的训练产物、通过评估、指定目标窗口并显式确认。当前执行器等待完整回复通过校验；[按动作流式执行](docs/execution-missions.md#后续开发要求按动作流式执行)是后续开发要求，尚未实现。

本仓库不分发模型权重、个人录制素材或训练检查点。请只采集有权使用的画面，并在分享前检查截图和输入事件中是否有隐私信息。

## 现在能做什么

新训练采用冻结的原生输入、输出词表。旧的扩词表、输出头和分阶段训练配置按检查点恢复，不能直接套用到新协议。

| 模块 | 状态 | 当前能力 |
| --- | --- | --- |
| Windows 录制 | 模拟及本机短测 | 默认 120 FPS，选取最近的有效事前画面，显示实测偏差；续录可调整帧率、选区和缓冲大小 |
| 标注工作台 | 可用 | 统一决策帧回看及合并动作摘要、任务/意图/include/exclude；活动训练素材只读，缓存外置 |
| Session 数据 | 代码与模拟验证 | 按录制段构造动作组，保留拖拽轨迹与保持时长，区分已执行和已排队动作 |
| Qwen3.6 / 3.8训练 | 分阶段验证 | 配置驱动MoE/dense、分组LoRA、CPU权威cache反传、单R驻留；旧合同实测不替代新合同验收 |
| Checkpoint | 可用 | 完整模型、Optimizer、进度、数据指纹、发布校验和恢复 |
| Action 工具链 | 可用 | Token 解析、离线回放、安全限制和 Windows 执行器测试 |
| 单会话在线推理 | 代码与模拟验证 | Artifact装载、统一会话/native图像、增量生成、安全调度与目标窗口守卫；真实执行待验 |

## 它和普通录屏脚本的区别

**持续采集、严格事前决策图。** 画面进入有界缓冲，键鼠边缘独立记录；只有采集结束和输入采样都早于事件的真实图才能成为其决策图。选取其中最近的一张，只显示实测偏差；不改写真实时间、不改用事后图。快速down/up仍保存在事件流，结束时尝试采真实终帧，不再靠长间隔补帧制造训练位置。

**Session 不是一堆 PNG。** 系统提示词、局部任务、输入保持态、真实事件间隔、单帧意图和训练有效性都保存在同一条时间轴上。录完可以回看，可以修，也可以继续录。

**轨迹完整不等于截图泛滥。** 高频悬停/拖拽点、滚轮与按下/释放全部按FIFO记录；区间内移动只扩展动作轨迹，不合并成最后端点，也不为每个点增加PNG。未消费事件超过有界积压上限会明确报错，不能以静默丢点维持速度。

**训练不是把35B模型整块塞进显存。** 冻结主干按完整层布局进入固定GPU home槽，最多常驻R层，激活重算段宽同为R；槽空间按真实层参数布局建立，不再用独立GiB池预算。LoRA、视觉模块和其他可训练参数走resident路径。注意力状态由CPU底稿保存，GPU只有按R层分片的数值、梯度两块arena；新后端不再使用全层KV块池或独立Smax后缀工作池。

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
├── events.jsonl             # 有序输入事件或注明来源的状态观察
├── steps.jsonl
├── frames/*.png
└── annotation metadata
        |
        v
Session training builder
├── current frame ----------> Qwen native vision tower
├── historical screenshots -> openpilot-like vision encoder
├── system + local task ----> chat context
└── ordered input events ---> GUI action chunks
        |
        v
GuiVLAModel
├── Qwen3.6 MoE / Qwen3.8 dense
├── historical vision encoder
├── VisualMemoryBridge
└── text / vision LoRA adapters
        |
        v
Verified training artifact
├── full model weights
├── tokenizer and config
├── CPU AdamW state
└── progress + dataset fingerprint
```

当前画面进入 Qwen 原生视觉塔。每张历史观察图单独转换为 `6 × 384 × 672` 的 YUV420 输入，经历史编码器和 VisualMemoryBridge 映射到主干空间。已安排但尚未执行的动作作为已知前缀，不计入本次损失。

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

切换目录时，工作台会加载该会话的提示词和录制参数。续录时可以调整帧率、区域和缓冲大小。目标程序权限较高时，先检查录制器的权限提示。局部任务段与会话系统提示词分别管理。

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

默认微批为 1，梯度累积为 1，学习率为 `1e-5`。每个样本的历史上限为 32,768 个词元，当前图片和预测后缀另计。冻结主干默认最多常驻 2 层，重算段宽与常驻层数一致。

新训练可选择「全样本」或「仅训练坐标」，参与监督的词元使用等权交叉熵。预填的排队动作不重复计入损失。

训练计算模式为 BF16 或 MXFP8，适用范围见 [MXFP8 训练与独立的 Pearl 验证](docs/pearl-training.md)。诊断脚本独立运行，训练器不连接矿池。

**开始训练**需要独立的空输出目录。**继续训练**从原输出目录读取最新已验证检查点，保留样本进度。换数据集时，确认后才能开启新数据阶段。

[训练与恢复手册](docs/training.md) 提供了当前开发机使用的完整 PowerShell 命令、内存口径、300 Step 观察方法和恢复示例。

## Session 里保存什么

```text
D:\dnf-session\
├── session.json
├── events.jsonl             # 不要求每个事件都有独立图像
├── steps.jsonl
├── frames\
│   └── frame_*.png
└── thumbnails\
    └── frame_*.png
```

`session.json`保存系统提示词、捕获区域、标注与采集策略，不再包含录制格式版本号。`events.jsonl`保存有序键鼠事件或注明来源的状态观察，`steps.jsonl`保存真实截图观察。训练从事件和决策边界派生区间，普通定时图不再各自成为等待样本，样本数不按截图数减一估算。两份旧DNF素材已离线迁移，截图未重录或复制；旧轮询观察不会冒充Raw Input，也不能补回当年漏录的事件。

一个闭合决策区间构成监督样本。续录或暂停后恢复会开启独立录制段，历史与批次不跨段。最后一个动作的持续时间由停止时刻确定，结束图仅供回看：

```text
提前观察的画面 + 已完成历史 + 排队动作  ->  新动作 1、保持时间 1、新动作 2、保持时间 2、…
```

鼠标位置统一映射到 `1500 x 1500` 参考坐标系，训练时再编码成绝对指针、相对位移或滚轮 Action Token。

## 训练实现摘要

训练时冻结 Qwen decoder layer 的 base 参数，主要训练：

- 文本主干的注意力、MLP 和适用的路由专家 LoRA。
- 原生视觉塔的 LoRA，基础权重冻结。
- openpilot-like 历史视觉编码器和 VisualMemoryBridge。

冻结的文本主干按层装入 GPU，原生视觉塔按阶段整体装卸。CPU 保存可训练参数的 FP32 主副本和 AdamW 状态。原生输入嵌入和输出词表都不扩充。

Cache只在参数版本一致时复用。Full层在CPU每层各维护一套追加式K/V数值bank和按词元累加的梯度bank，多个时间边界共享前缀，不复制每份完整历史；Linear层的卷积、递推状态及反馈仍按必要边界保存。GPU缓存只申请一个数值arena和另一个梯度arena，再按R个home切片，不是给每层分别分配CUDA存储；也没有全层GPU缓存池、独立Smax或B行持久后缀工作池。各样本当前图、QKV及反传激活仍有正常临时空间，双arena不是总显存上限。

梯度累积按实际参与监督的词元归一化。遇到录制段、历史压缩或轮次边界时提前结束窗口，完成历史反传后再更新参数。整窗无监督时不更新，也不推进周期保存计数。

## Checkpoint 与恢复

完整Artifact采用HuggingFace风格分片，并在config的`guipilot_training`中保存架构/adapter/词表布局，另有生产manifest与Optimizer分片：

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

默认每 24 个有效累积窗口保存一次。先写入临时目录，校验通过后才发布。`--full-save-interval-windows 0` 仅关闭周期保存，正常结束仍会保存。

客户端继续训练时选择已有输出目录；命令行的输入参数示例见[恢复训练](docs/training.md#恢复训练)。

检查点保存样本协议、数据指纹和进度。旧协议的游标不能直接用于新数据，切换数据阶段需要明确确认。

在线执行每段先安装目标键鼠状态，再保持DT，推理耗时不抵扣该DT。生产轨迹用消息EOS结束，`--action-steps`是最大动作段数而不是固定生成数量（默认64，范围1–512）；超上限报错，不静默截断。客户端执行和评估须使用相同输出模式、历史上限、动作段上限及当前样本合同，旧报告不能直接武装真实输入。

## 命令入口

| 命令 | 用途 |
| --- | --- |
| `guipilot-recorder` | 录制、标注、训练与执行工作台 |
| `guipilot-train` | 唯一生产训练入口 |
| `guipilot-preflight` | 模型、环境、CUDA 与算子检查 |
| `guipilot-training-metrics` | 汇总训练耗时和瓶颈 |
| `guipilot-export-session` | 导出 Session 动作 |
| `guipilot-decode-actions` | 解码 GUI Action Token |
| `guipilot-replay-actions` | 离线回放动作 |
| `guipilot-run-agent` | 单会话在线/dry-run；native须评估门禁、显式武装、viewport与目标HWND，真实执行仍待验收 |

执行 `命令 --help` 可以查看当前参数。带日期的旧文档如果与 `--help` 冲突，以当前代码和测试为准。

## 代码目录

```text
guipilot/
├── capture/       屏幕、Raw Input、Session Writer 和图像预处理
├── recorder/      录制、标注、训练与执行工作台
├── data/          Session 读取、样本构造、Batch 和数据指纹
├── models/        Qwen 本地实现、GUI VLA、视觉模块和 Token 协议
├── training/      参数驻留、Continuous Cache、CPU AdamW 和 Checkpoint
├── actions/       Action Parser、Decoder 与 Adapter
├── executor/      Dry-run 与 Windows 键鼠执行器
├── inference/     模型装载、会话构造与在线推理
├── mission/       长任务、执行时间轴与救场顾问
├── controls/      控制协议和安全限制
└── quant/         量化、MXFP8 投影与独立 Pearl 工具
```

## 文档

- [文档导航](docs/README.md)
- [录制与标注](docs/recording.md)
- [训练与恢复](docs/training.md)
- [执行页与长任务](docs/execution-missions.md)
- [录制到训练的动作协议](docs/prediction-windows.md)
- [DNF 标注规范](docs/recorder/2026-06-12-dnf-annotation-guidelines-v0.1.md)
- [训练代码审计交接](docs/2026-07-10-training-audit-handoff.md)

`docs/` 中带日期和版本号的文件保留了设计演进，不会为了匹配今天的接口而改写历史结论。

## 验证

```powershell
.\tools\verify_renewal_cpu.ps1
```

单元测试通过不能替代目标机器上的 Preflight 和真实短步训练。实际训练会加载数十亿参数、申请锁页内存，并在结束时写出完整模型 Artifact。

较早缓存后端的1090项CPU结果和FlashAttention/FLA微型梯度对照保留在阶段审计中，不作为新采样合同的通过数量。当前合同的CPU回归、真实窗口、CUDA算子和整模型续训应分别记录；跳过项不算GPU通过，微型算子分配量不等于整卡峰值。

## 还没做完

- Qwen3.6修整后的整模型训练回归，以及Qwen3.8满上下文、数百微步以上的稳定性与显存/提交余量优化。
- 原生连续采图时延/FPS和武装后的Win32安全执行验收。
- 多客户端独立 Cache、请求隔离和故障恢复。
- 支持反向传播的 paged full attention；当前 committed KV 仍会按算子需要物化为 dense K/V。
- 面向真实桌面的长期安全评估与部署标准。

单会话闭环已有实现和CPU/fake对照，但真实硬件通过与长期服务能力必须分别验证。
