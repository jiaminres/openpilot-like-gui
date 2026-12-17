# MXFP8 训练与独立的 Pearl 验证工具

## 训练模式

训练页高级设置与 CLI 只提供 **BF16**（兼容默认）和 **MXFP8**（`--frozen-compute mxfp8`）。MXFP8 适用于 SM120 稠密基座。旧参数 `pearl` 不再接受；恢复检查点时，旧记录中的计算模式仅供追溯，不创建任务、网关或证明线程。

- 冻结主干与视觉投影：前向 Y 和输入梯度 dX 使用 E4M3，每 32 个数一个 E8M0 缩放，点积 FP32 累加，输出 BF16。没有冻结基座 dW。LoRA、窄门控等保留原精度。视觉 4304 维只在投影内部补至 4352 后裁回。没有 FP10、噪声、命中检查或重算时的任务绑定。
- 激活和上游梯度每次动态量化。第一次使用冻结投影时，生成当前方向每组的缩放并用于本次矩阵乘；之后从缓存读取。dX 重新按转置方向分组，不能直接转置前向的缩放。模型参数与优化器文件不保存此缓存。小矩阵未满足 MX 几何时保留 BF16。
- `GUIPILOT_MX_SCALE_CACHE_MIB` 是可选诊断上限，单位 MiB。默认 256，优先缓存视觉及不超过 32 Mi 个权重的 W4 投影。0 关闭缓存，超过 256 时大投影也可按预算缓存；1536 可覆盖本机 QDA 的全部适配投影。预算不足的投影走相同的即时量化路径，不改变计算精度。切换模型或结束运行释放缓存。
- `mx_weight_cache` 记录有效字节数、条目数、两个方向的构建和命中、未缓存及失效情况；不包含模型激活和临时量化副本。`projection_counts` 分别记录 MX 前向和 dX 调用。`training_flops` 的 v2 仅保留全模型估算和分项，不再输出挖矿覆盖率。
- 「MXFP8 文本注意力 · 实验」仍独立选择（`GUIPILOT_MX_ATTENTION=1`，默认 0）。只选择 MXFP8 不会自动更改注意力算法。长期训练前先确认梯度表现。

## 权重和内存

- 实测权重是 **QDA-Qwen3.8-27B-W4A8**，非阿里官方 W4。仅支持已核对的 compressed-tensors 对称 INT4、每 128 个值一个 BF16 scale、每个 int32 低位优先打包八个值、零点 8。原始整数、scale、形状都随检查点保存。输入和输出表不扩词。不要将其他量化布局直接改名套用。
- 文本基座按 R 层滚动。W4 只在当前投影解包，保留 BF16 舍入语义，不生成整张 BF16 中间矩阵。长历史的 MX 矩阵乘对输出块分组调度，缩短操作数复用距离；小增量保持更小分块。
- 实验开关只影响文本全注意力中的乘法（QK、PV、dP、dQ、dK、dV）。Q/K/V/dO 的临时 E4M3 包按 token 和头缩放，历史在一次前向或反向内只打包一次供批内复用。QK、dP 指令的 MX 因子为 1，实际缩放在点积后应用；PV、dQ、dK、dV 将右侧行缩放并入左操作数后每 32 元素重新求 E8M0 缩放。在线最大值、指数、归一化分母、反向 dS 计算及累加保留 FP32。CPU KV 和梯度槽仍为 BF16。仅 SM120、BF16 输入、头宽 32 对齐、共享算子开启时生效。原生视觉、历史编码器、线性注意力递推、桥接器和词表损失不随之变成 FP8。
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

算子级验证：`python -m tools.diagnostics.mx_training_bench --allow-gpu --model 本地QDA目录 --output 新结果.json`，逐矩阵检查两个方向的 E4M3 数据与 E8M0 缩放，按形状测转换和投影。只读权重，无需录制数据或 Pearl 环境。

## 独立的 Pearl 环境与自检

下列为推理、协议与合成数值诊断工具，不由训练器调用。早期[训练与证明实验](training/2026-12-14-pearl-v4-acceptance.md)、[两任务对照](training/2026-12-15-history-replay-ab.md)、[注意力对照](training/2026-12-15-mx-attention.md)仅供追溯。

Windows 上从项目根目录运行。项目虚拟环境应已装 Python 3.12、CUDA 版 PyTorch 及本项目依赖。验证环境：Windows x64、RTX 5090、torch 2.11.0+cu130、triton-windows 3.7.0.post26、CuTe DSL 4.9.0、quack-kernels 0.6.5、apache-tvm-ffi 0.1.16。Pearl 代码固定在 [1406165cb](https://github.com/pearl-research-labs/pearl/tree/1406165cbf74f7d90d9fbfb11ee77ebdb4968942)。CuTe 依赖其内部 API，不应只换其中一项。普通 MXFP8 不加载 Pearl。

```bat
.venv\Scripts\python -m tools.diagnostics.pearl_check --cuda
```

自检只核对本地库和可选的 GPU 架构，不连矿池、不分配模型。现有机器不必再装。如需新建独立环境，先安装 Visual Studio C++ 构建工具、Windows SDK 和稳定版 Rust MSVC 工具链，确认 cargo 在 PATH 中。以下命令必须使用**尚不存在**的专用目录。安装工具只在显式传入 `--install` 时下载依赖、校验官方源码压缩包并用锁定的 Cargo 依赖编译两个扩展，不安装节点，不修改系统设置。

```bat
.venv\Scripts\python -m tools.diagnostics.pearl_setup --install D:\GuiPilot-V4
set "GUIPILOT_PEARL_HOME=D:\GuiPilot-V4"
.venv\Scripts\python -m tools.diagnostics.pearl_check --cuda
```

从设置变量的同一终端运行独立诊断工具。也可用 `GUIPILOT_PEARL_DSL` 指定已有的 CuTe/Quack 目录。自备源码包时安装命令可加 `--archive FILE`，仍校验 SHA-256。

## 节点验收

使用 [Pearl 1.6.2](https://github.com/pearl-research-labs/pearl/releases/tag/v1.6.2) 的全新独立数据目录。不要与生产钱包或主网共用配置。节点只能在本机回环监听未加密 RPC；命令中省略了 RPC 凭据，由工具读取本机节点专用 conf。下列命令中的端口/路径按本机配置替换。Windows 建议限制 `RAYON_NUM_THREADS`，证明阶段要另留 CPU 和 RAM，曾观测到独立进程约 18 GiB 工作集。

1. **本机完整出块**。先开官方 regtest 节点并确认提供 V4 模板和父头。**官方节点每次以 regtest 重启会清空该回归数据库**，只可使用独立的临时数据目录，要复查的证书应在重启前核验。运行 `python -m tools.diagnostics.pearl_gateway_roundtrip --node-config pilot-reg.conf --rpc-port 45170`。只用合成前向投影，明文证明、网关生成证书、节点接受、链高增长都必须成功。脚本拒绝非 regtest。
2. **公开测试网核验**。单独启动 testnet2 节点，同步完成后在两个终端分别执行下面的网关与只读探针。两者只连本机。网关会核验链名和 V4 模板，测试地址为无收益占位地址。不要连接真实训练进程。探针没有提交功能。真实难度可能根本不中；加 `--local-share` 只在本机改变份额比较门槛，再加 `--prove-local` 会生成一份证书并用上游 verify_share 校验，绝非网络接受。关闭时先结束探针，网关按超时自动退出，最后用 prlctl stop 关闭测试节点。

```bat
python -m tools.diagnostics.pearl_node_gateway --node-config pilot-test2.conf --rpc-port 45169 --network testnet2 --port 45339 --timeout 300
python -m tools.diagnostics.pearl_testnet_probe --port 45339 --local-share --prove-local
```

3. **只读验证已发布的证书**。用匹配节点的 prlctl 提取序列化区块：`prlctl ... getblock HASH 0 | python -m tools.diagnostics.pearl_verify_block --expected-hash HASH`。该工具校验头哈希、证明承诺、祖先和证明，不替代完整节点对区块交易和最佳链的验证。
4. **独立交叉核对**。可选：在固定版本的完整 Pearl Go 源码根目录，用 `go build -mod=readonly -o verify-testnet2.exe ABSOLUTE_PATH_TO/pearl_testnet_block.go` 构建工具。项目内文件在 tools/diagnostics。通过 V2 加密只读请求从指定测试网种子读取已知高度，核对激活点、父块及 coinbase 高度。示例：`verify-testnet2.exe -peer 1 -height 163800 -parent | python -m tools.diagnostics.pearl_testnet_probe --replay-blocks --local-share`。它只在当前测试分支、固定种子与限定高度范围内有效，明确拒绝旧的激活区块。

## K 池接入计划 · 仅离线

**单卡正式部署以矿池为目标。保留本机零知识证明和 solo 验收代码；K 池 V4 规范未确认前不实连，不向外发送训练证明。** 不在客户端暴露一个尚未可用的矿池开关。2026-12-15 核对了 [Kryptex 当前协议](https://github.com/kryptex/spec/blob/master/PEARL.md) 和 [此次参考版本](https://github.com/kryptex/spec/blob/b37421dbde6f0fbe01ae7cd66bd31577083f0592/PEARL.md)。下表区分已公开字段和未来待确认部分。

| 阶段 | K 池 V3 已知 | V4 适配边界 |
| --- | --- | --- |
| 登录 | 客户端先发 mining.authorize，参数为对象；含 wallet、agent、password、type、devices | type=v2 不是证明版本。认证方式与协商字段待确认 |
| 任务 | mining.notify 下发 job_id、height、76 字节 header、32 字节 target、cert_version=3 | 保留原始目标字节，不推定字节序。V4 内部任务另需明确的份额目标及父块优先的完整祖先头 |
| 提交 | mining.submit 对象含 job_id 与 plain_proof；证明字节先 gzip 后 Base64 | 可能继续收明文，也可能要求本机生成 ZK 证书；两种都只做内存回放 |
| 回执 | 请求 id 关联 result / error | 同一会话内按请求匹配；重连、任务变更后撤销旧任务和待确认回执。模拟接受不计入训练器或矿池的真实计数 |

不要把 [Pearl 官方矿池客户端](https://github.com/pearl-research-labs/pearl/blob/1406165cbf74f7d90d9fbfb11ee77ebdb4968942/miner/pearl-gateway/src/pearl_gateway/pool_stratum_client.py) 当作 K 池规范。它先 subscribe 再 authorize，单独接收份额难度，使用位置数组、coinbase 和 Merkle 分支，V4 通知增加完整祖先头，提交序列化零知识证书。K 池 V3 则直接发区块头并接收明文。**明文格式携带被抽取的量化数值和 scale 等信息，gzip 与 Base64 不提供保密性**。不能因 ZK 提交失败就自动改发明文。

### 回放命令

在项目根目录执行。默认只测 V3 消息和模拟回执、V4 数据结构；后两项使用本机 Pearl 依赖和合成 CPU 矩阵。均不读取钱包、截图、模型或矿工配置，不连接网关/矿池。最后一项的原生证明生成对物理内存和 CPU 有较大开销。

```bat
.venv\Scripts\python -m tools.diagnostics.pearl_pool_replay
.venv\Scripts\python -m tools.diagnostics.pearl_pool_replay --native
.venv\Scripts\python -m tools.diagnostics.pearl_pool_replay --prove-zk
```

框架位于 [pearl_pool.py](../guipilot/quant/pearl_pool.py)，[回放入口](../tools/diagnostics/pearl_pool_replay.py)只向控制台输出模拟结果和长度。V3 使用占位证明检查消息格式，不验证整数挖矿。V4 显式构造内部任务，使用官方 MiningJob、候选验证和官方份额验证，不解析假想的 K 池 V4 网络包。合成任务使用单独的宽松份额目标，不改变头内的网络目标。1～4 个 108 字节完整头按父块优先排列，并逐个验证哈希关联。对不能无损转换为官方紧凑难度值的目标，暂不自行取整。

2026-12-15 本机回放：同一组合成矩阵的 V4 明文证明为 90,441 字节，按 V3 方式试算压缩及编码后为 105,808 个 ASCII 字符（不含 JSON 封装）。解码、解压后通过官方明文份额验证。另一条路径中，完整 ZK 证书为 61,467 字节，其中证明正文 61,182 字节；反序列化后通过官方 verify_share。这里只比较同一固定用例的长度，未测真实传输量；不同矩阵和格式的长度可能变化。模拟份额不满足此用例更严格的网络目标。未使用训练素材，真实矿池提交次数为 0。

实连的前置条件：先核实 K 池 V4 的端点、安全传输、登录协商、通知结构、目标字节序和舍入、祖先头来源、任务替换/过期规则、证明类型、压缩格式、大小上限和拒绝码。随后先验证公开样例与合成任务，再单独验证真实矿池回执。不得把本机验证、网关入队、模拟回执视为矿池已记账。
