# 七项修整实施与验证

后续已补四页工作台、真正续训、素材锁及周期保存活源保护，并完成Qwen3.8真实5090客户端短测、保存恢复和追加80微步测试。以下保留七项实施阶段的历史说明；最新参数、损失趋势及显存/提交余量告警见[客户端训练生产测试](2026-11-11-client-training-production-test.md)，早期失败追溯见[客户端生产前检查](2026-11-10-client-preproduction-review.md)。

日期为2026年11月10日。本轮将已确认的七项规划接入代码，并进行CPU、微型数值参考和模拟后端验证。真实5090算子反传、35B/27B显存峰值、持续采图性能与武装后的Windows输入仍须单独验收；CPU通过不代表这些硬件项目已经通过。本轮不停止挖矿、不启动长训练、不执行真实录屏或SendInput。

## 七项改动

1. 历史梯度接入生产训练循环：固定参数窗口内复用cache，suffix反传到完整KV/linear conv/recurrent边界，反馈归集到CPU，窗口末按转移反向重算prefix后再执行optimizer。token归一化只做一次；cache miss/hit、compact多链、batch广播与短尾有数值参考测试。
2. Qwen按架构配置接入：`qwen3_5_moe`与`qwen3_5`分别对应MoE与dense，支持Qwen3.6-35B-A3B和Qwen3.8-27B。层数、逐层类型、头几何和桥接宽度由配置派生。已做3.8的64层/48个linear层、hidden5120完整meta构图，并对dense文本微型模型与当前安装的官方实现比较前向和梯度。未知架构及不兼容token映射明确拒绝，不自动追踪latest。
3. 扩大LoRA覆盖：包含主要注意力输出/门控投影、共享或dense MLP、全部路由专家及独立输出头。专家使用每专家独立低秩因子，GPU按路由分组计算，不每步构造全专家dense增量。
4. 常驻训练范围明确：原生视觉、历史编码器与bridge全参训练；输入表原行冻结、新GUI行完整训练；输出head base冻结、head LoRA训练。冻结输入/head base使用低精度只读store，不分配FP32训练master和Adam状态。head loss采用精确词表分块CE，LoRA真正进入loss和hidden梯度路径。原生视觉激活重算默认开启且可关闭，权重仍常驻、全部可训练。
5. 单会话在线闭环接线：训练与推理共用Qwen会话构造；真实task/system、当前native图像与已完成压缩历史分开；按Artifact配置先建adapter结构再装权重；单assistant生成内复用cache；可选有界文字意图与直接动作两种起始格式。整plan校验、DT调度、viewport/DPI变换、保持态释放、目标窗口守卫及评估finite门禁已实现。
6. 连续采集与统一录制：有界帧流缓存与独立`events.jsonl`，事件后短窗取早期真实主帧；没有帧的快速down/up仍完整保留，训练/导出生成有序多动作chunk，不伪造截图。代码只保留此一路径，没有录制版本字段、旧模式开关或版本分派。
7. 长间隔补观察：每个合格长间隔最多补一张next前的尾部观察，不替换早期主帧。帧来源与transition监督分离，Ready补帧到下一真实click仍能成为关键监督；审核页展示输入记录、无独立画面标记与相对时间，动作只读，任务和意图可编辑。

## 统一配置

训练与桌面窗口共享`guipilot/config_defaults.py`，留空可选参数按公共默认回退，用户显式值保留。窗口的“恢复参数默认”不改模型、数据或输出目录。

| 配置 | 默认起点 |
| --- | --- |
| micro batch / 梯度累积 | 1 / 1 |
| 目标总轮数 / 本次最大步数 | 1 / 0，0表示按轮数完成 |
| 学习率 | 1e-5，尚非任务最优值结论 |
| 监督 / 历史留存比例 | all / 1.0 |
| 冻结主干GPU常驻预算 / CPU锁页预算 | 4GiB / 60GiB |
| 3.6 注意力 / 共享MLP / 每专家 | rank32 / 16 / 8 |
| 3.8 注意力 / dense MLP | rank32 / 32 |
| 两个型号的输出head | rank32 |
| 原生视觉激活重算 | 开启；`--no-native-vision-checkpointing`可关闭 |

录制默认起点为60FPS、事件主帧窗30ms、长间隔阈值1000ms、尾部提前量30ms、ring时间2秒、活跃像素预算512MiB。它们不是已在目标屏幕测出的最佳值。ring外仍被early/writer lease持有的像素也计入预算，提交确认前不能复用；持续压力超限明确失败。录制页五项高级参数与启动参数使用同一配置来源。

## 单一录制格式与素材迁移

- `session.json`不再有录制格式版本号。`steps.jsonl`保存截图观察及时间，`events.jsonl`独立保存有序输入。新Raw Input与迁移的轮询状态使用同一读取逻辑，来源标签不同，不维护旧录制器分支。
- 录制行用`dt_from_previous_observation_ms`记录距上一截图的间隔。模型DT从当前观察到首个未来输入，后续为事件间隔；最小桶8ms，量化误差单独记录。旧截图记载时间不是补测的capture end，未知的采集起止不填造。
- 本机`D:/dnf-session`和`D:/dnf-session2`已完成离线迁移。截图不复制、不重录，任务、排除和暂停边界保持；事件标为`legacy_polled_state`，保留轮询时间及来源，不称为Raw Input回调。

| 目录 | 截图观察 | 状态变化记录 | 逐帧意图 | 有监督/排除转移 |
| --- | ---: | ---: | ---: | ---: |
| D:/dnf-session | 26710 | 15413 | 1171 | 26249 / 460 |
| D:/dnf-session2 | 15277 | 8152 | 224 | 15113 / 163 |

第一份修复22条缺少文本类型的意图；两个持续意图区间只在空缺位置展开639条，不覆盖已有逐帧意图。旧数据的漏操作、截图错位和鼠标偏差不能靠格式迁移自动修复；本机素材当前用途是工程训练验证，不是高精度任务基准。

用户要求不保留旧素材副本，并清理`D:/test`及项目`outputs`。永久删除被执行环境保护拦截，实际未删除；迁移备份、旧`.bak`和原始来源归档目前仍在，但不再是运行读取器的依赖。此项不能视为已清理完成。

## 检查点布局
- `config.json.guipilot_training`保存架构、token schema、分组rank/alpha、输入分表、head LoRA和视觉训练选项。恢复先重建同一图，再读权重和optimizer。
- 旧QKV-only或全参head Artifact不能假装无损续训到新结构；缺少新布局声明时明确拒绝。正常保存仍采用`.incomplete`验证后发布，正常CLI结束会保存完整Artifact。
- 自描述Artifact必须从权重文件恢复全部resident参数，不能把缺失LoRA/history/bridge悄悄重新初始化，也不能用词表padding掩盖截短权重；该检查在大规模store分配前进行。关闭推理同时释放可训练及冻结resident权重。
- 项目Artifact含新增模块及adapter，不等于用通用AutoModel忽略这些额外参数后也能得到相同结果。使用项目运行加载器；微型实际safetensors通过生产resident loader恢复后，完整本地Qwen CPU logits已做逐位一致对照。

## 不占用显卡的验证

在仓库PowerShell中运行：

```powershell
.\tools\verify_renewal_cpu.ps1
```

该脚本临时设置`CUDA_VISIBLE_DEVICES=-1`及两个CPU线程，执行编译、Ruff和全套pytest，最后恢复原环境。临时测试和JUnit报告默认写入`%LOCALAPPDATA%/GuiPilot/verification`，不再往项目`outputs`堆放新测试目录。它不会录屏、发送输入或结束其它进程。

验证覆盖prefix/VJP数值及真实loop调用顺序、分块head CE、专家LoRA、旧行冻结/新行更新、实际Artifact装载、事件到fake-clock执行器、窗口失焦释放、帧lease/字节上限及审核。大素材的按下导航和画廊索引已改单遍事件扫描，避免N×E卡顿。环境跳过项不能视为已通过CUDA验收。

统一格式后的整套CPU回归：805 passed、6 skipped、0 failures、0 errors，pytest耗时26.23秒；跳过项均要求CUDA。编译和Ruff通过，16条警告为既有PyTorch JIT弃用提示。报告为`%LOCALAPPDATA%/GuiPilot/verification/renewal-cpu-20261110-212057-658.xml`。两份实际素材的完整审核、训练转移构造、导出均通过；另用3.8真实分词器构造当前原生图像、历史图像及非空监督标签，未加载GPU权重。

## 停矿后的GPU验证

只在用户自己停止挖矿后执行。先做算子检查，再使用至少含两个有效训练样本的统一结构会话进行有界smoke；本机两份已迁移素材可用于工程验证。

```powershell
.\.venv\Scripts\python.exe -m guipilot.training.verify_operators

.\.venv\Scripts\python.exe tools/smoke_renewal_gpu.py `
  --allow-gpu `
  --model-path C:\path\to\Qwen3.6-35B-A3B `
  --session-dir D:\dnf-session `
  --steps 2 --accumulation 1
```

再用独立输出目录运行`--steps 3 --accumulation 2`，验证cache复用与短尾窗口。3.8也需要分别执行。若native图像超过smoke上下文预算，显式调整`--context-tokens`；不要用丢弃当前图像来绕过。

smoke工具要求显式`--allow-gpu`，默认先检查20GiB空闲显存；它不会自动停止挖矿。只运行2至8步，不保存数十GB检查点，不触发桌面输入，输出各参数角色梯度、loss和PyTorch峰值。它不代替正常CLI的完整保存恢复验证。

必须实测的项目包括FlashAttention KV边界反传、FLA/causal初末state梯度、专家grouped LoRA、head分块CE吞吐和总显存峰值。真实窗口DPI、负原点多屏、失焦/移动守卫和短步SendInput另在可重置测试应用验收，不在DNF或当前桌面直接试错。

## 模型下载

权重不进入Git仓库。`tools/download_qwen_model.py`固定一次Hub revision、检查磁盘余量、拒绝覆盖未受管目录，保存下载receipt并检查全部shard尺寸；尺寸检查不是完整内容摘要验证。网络故障有界重试，已完成文件可复用；当前Hub组件不保证复用未完成的单个分片，不能将遗留partial字节抵扣所需空间。下载失败/重试不算完整模型已准备好。

本机3.8已从官方ModelScope直连完整下载到`%USERPROFILE%/.cache/huggingface/manual_models/Qwen3.8-27B-ModelScope`，固定提交`6e218df9c23850fe143662112737b1fcb62ee880`。18个权重分片共55,563,006,776字节，全部32个文件通过大小和SHA-256校验，receipt为`complete`。18个权重SHA与原HF固定版本一致。专用工具`tools/download_qwen_modelscope.py`禁用代理和curl默认配置，32MiB分段核对Content-Range，整文件SHA通过才发布。模型未加载到显卡，3.6目录不被替换。

## 仍后置的工作

内容级数据manifest与持久split、完整RNG续训重现、任务完成状态与compact语义优化、系统化任务评测，以及多客户端长期服务仍独立跟踪。它们没有被本轮CPU通过自动宣布完成。
