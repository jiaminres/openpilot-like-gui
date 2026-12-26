# 单卡 MXFP8 训练与容量验证

## 训练模式

训练页固定使用 MXFP8（CLI 默认值及唯一支持的 `--frozen-compute mxfp8`），适用于 SM120 稠密基座。恢复训练时不从旧指标推断计算模式。

- 冻结主干与视觉投影：前向 Y 和输入梯度 dX 使用 E4M3，MMA 硬件缩放固定为 1。两个操作数各沿归约维度使用 FP32 整行系数，点积 FP32 累加，乘回系数后输出 BF16。没有冻结基座 dW。LoRA、窄门控等保留原精度，视觉 4304 维只在投影内部补至 4352 后裁回。
- 投影激活和上游梯度每次动态量化。首次使用冻结投影时，对当前方向的每行计算一次缩放，后续按缓存预算复用。反向按转置方向单独计算，不能直接转置前向缩放。缓存不写入模型或优化器。
- `GUIPILOT_MX_SCALE_CACHE_MIB` 是可选诊断上限，默认 256 MiB，0 表示不复用。大矩阵不再跳过。预算不足时沿用相同数值算法即时计算；切换模型或结束运行释放。
- `mx_weight_cache` 记录有效字节数、条目数、两个方向的构建和命中、未缓存及失效情况；不包含模型激活和临时量化副本。`projection_counts` 分别记录 MX 前向和 dX 调用。`training_flops` 的 v2 仅保留全模型估算和分项。
- 文本全注意力不再需要勾选或设置 `GUIPILOT_MX_ATTENTION`。视觉塔的双向注意力保留 BF16 FlashAttention。见[分块与精度对照](training/mxfp8-attention.md)。

## 权重和内存

- 实测权重是 **QDA-Qwen3.8-27B-W4A8**，非阿里官方 W4。仅支持已核对的 compressed-tensors 对称 INT4、每 128 个值一个 BF16 scale、每个 int32 低位优先打包八个值、零点 8。原始整数、scale、形状都随检查点保存。输入和输出表不扩词。不要将其他量化布局直接改名套用。
- 文本基座按 R 层滚动。W4 只在当前投影解包，保留 BF16 舍入语义，不生成整张 BF16 中间矩阵。长历史的 MX 矩阵乘对输出块分组调度，缩短操作数复用距离；小增量保持更小分块。
- 文本全注意力的 QK、PV、dP、dQ、dK、dV 使用 MXFP8，在线 Softmax 统计与 delta 保持 FP32，O 保持 BF16。PV 等加权乘法先将右侧行系数吸收至左侧，再按局部行量化。历史 K/V 在 CPU 和 GPU 都使用 E4M3 加每个 token、每个 KV 头一个 FP32 行系数；dK/dV 仍用 BF16。历史编码器、线性注意力递推、桥接器和词表损失不随之变成 FP8。
- 新视觉塔冻结原生 BF16 基座，不再做 W4 量化。QKV / 输出投影继承注意力秩，MLP / 融合层继承稠密 MLP 秩。按整塔加载、前向后卸载、反向再装载。重算边界为各层输入及融合层输入。旧全参数视觉检查点按原标识恢复，切换精度不改变其参数集合。
- 主干锁页、视觉冻结参数和两种重算边界共享一个预算。主干、视觉权重在原 CPU 存储上登记，余量用于复用的边界块，溢出时边界改用普通内存。它不是整个进程的全部锁页量：优化器、常规传输及驱动等另计。反向按原顺序预取下一段。长前缀重算开始时释放空闲显存，段间在资源紧张时再清理，不会释放活跃张量。

## 离线训练容量验证

从项目根目录运行。将模型与素材路径改成本机实际路径。只使用内存里的训练副本，不保存模型。去掉 `--stress-fill-history` 可使用真实历史长度；此开关只给内存中系统文本补长，历史预算不含当前图和预测后缀。

```bat
.venv\Scripts\python -m tools.smoke_renewal_gpu --allow-gpu ^
  --model-path D:\QDA-Qwen3.8-27B-W4A8 --session-dir D:\dnf-session ^
  --steps 6 --accumulation 6 --micro-batch-size 4 --context-tokens 32768 ^
  --max-resident-layers 1 --pinned-frozen-gib 42 --longest-history ^
  --stress-fill-history --frozen-compute mxfp8
```

做单窗口梯度对照时加 `--measure-replay --output-dir 新目录`，要求 MXFP8 且步数等于累积步数。每组使用独立空目录，来源、样本游标和种子须一致。原始梯度包含训练信息，仅保存在本地，不要公开。用 `python -m tools.diagnostics.replay_compare 参照目录 实验目录 --output 新结果.json` 比较。耗时为整步耗时之和，扣除参数哈希及梯度导出开销，不含模型加载和存档。

跨进程做配对测试可在同一 CMD 会话先设 `set TRITON_CACHE_AUTOTUNING=1`，让各进程复用本机调优结果，先跑一遍预热。诊断结果 `conditions` 同时标记 FLA 算子配置和逐批损失是否一致；没有配置记录时写 null。只有标量损失相同，不能证明全部中间值或梯度相同。参数梯度相对差是整组梯度差的二范数除以参照组二范数，不是错误参数的百分比。对照期间不要改变设备、样本或基础模型。

算子级验证：`python -m tools.diagnostics.mx_training_bench --allow-gpu --model 本地QDA目录 --output 新结果.json`，逐矩阵检查两个方向的 E4M3 数据与 FP32 行缩放，按形状测转换和投影。只读权重，无需录制数据。
