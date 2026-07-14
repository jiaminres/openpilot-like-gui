from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import torch

from guipilot.data import (
    SequencePackingConfig,
    SessionTrainingBuildConfig,
    SUPERVISION_POLICIES,
    SUPERVISION_POLICY_ALL,
    build_session_training_cycler,
    load_qwen_tokenizer_for_gui,
)
from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE
from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.models.qwen_lora import DEFAULT_QWEN36_QKV_LORA_RANK
from guipilot.models.qwen_weight_mapping import DEFAULT_QWEN_WEIGHT_NAME_MAPPING
from guipilot.training.config import DEFAULT_PINNED_FROZEN_PARAMETER_GB, TrainingRuntimeConfig
from guipilot.training.production_checkpoint import (
    # 作为 cli 模块的 checkpoint 类型公共常量重导出，供 GUI 和测试调用。
    FULL_EPOCH_CHECKPOINT,  # noqa: F401
    FULL_STEP_CHECKPOINT,
    ProductionCheckpointMetadata,
    RESIDENT_OPTIMIZER_INDEX_FILENAME,
    RESIDENT_OPTIMIZER_SHARD_PREFIX,
    RESIDENT_OPTIMIZER_STATE_FORMAT,
    RESIDENT_OPTIMIZER_STATE_VERSION,
    is_production_checkpoint_metadata_verified,
    load_production_checkpoint_manifest,
    production_checkpoint_dir,
    prune_previous_verified_step_checkpoints,
    save_named_tensor_state_hf_folder,
    save_parameter_stores_hf_folder,
    save_production_checkpoint_manifest,
)
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.qwen_lora_resident_training import (
    CpuResidentNonBackboneOptimizer,
    train_qwen_lora_resident_schedule,
)
from guipilot.training.safetensors_manifest import build_safetensors_manifest
from guipilot.training.schedule import TrainingScheduleConfig

LOG = logging.getLogger("guipilot.training")
_CLI_LOG_HANDLER_MARKER = "_guipilot_training_cli_handler"


class _CurrentStdoutHandler(logging.StreamHandler):
    """每次 emit 都解析当前 sys.stdout，兼容 GUI/pytest 动态重定向。"""

    def emit(self, record: logging.LogRecord) -> None:
        # pytest capsys 和 GUI 子进程包装器会替换并关闭旧 stdout，不能长期持有首次配置时的对象。
        self.stream = sys.stdout
        super().emit(record)


class _ChineseTrainingLogFormatter(logging.Formatter):
    """把标准日志级别显示为中文，同时保留 LogRecord 的原始级别信息。"""

    # LEVEL_NAMES 覆盖训练 CLI 可能输出的全部标准日志级别。
    LEVEL_NAMES = {
        logging.DEBUG: "调试",
        logging.INFO: "信息",
        logging.WARNING: "警告",
        logging.ERROR: "错误",
        logging.CRITICAL: "严重",
    }

    def format(self, record: logging.LogRecord) -> str:
        # levelname_zh 只用于当前 formatter，不修改 record.levelname，避免影响其他 handler。
        record.levelname_zh = self.LEVEL_NAMES.get(record.levelno, record.levelname)
        return super().format(record)


def _configure_training_logging(*, debug: bool = False) -> None:
    # CLI 每次启动都把 logger 绑定到当前 stdout，保证 GUI 子进程和 pytest capsys 都能捕获输出。
    for handler in tuple(LOG.handlers):
        # 只移除本模块创建的 handler，避免影响外部测试或宿主程序自己的日志处理器。
        if getattr(handler, _CLI_LOG_HANDLER_MARKER, False):
            # 解绑旧 stdout handler，防止多次 main 调用导致重复打印。
            LOG.removeHandler(handler)

            # 关闭 handler 释放对旧 stdout 的引用。
            handler.close()

    # handler 在每次 emit 时读取当前 stdout，避免重定向对象关闭后继续写旧 stream。
    handler = _CurrentStdoutHandler()

    # 标记 handler 来源，下一次重配日志时可以精准清理。
    setattr(handler, _CLI_LOG_HANDLER_MARKER, True)

    # 统一使用中文级别名和简洁分隔格式，兼顾人工阅读和 GUI 行解析。
    handler.setFormatter(
        _ChineseTrainingLogFormatter("%(asctime)s | %(levelname_zh)s | %(message)s", "%H:%M:%S")
    )

    # 把 handler 注册到训练 logger。
    LOG.addHandler(handler)

    # debug profile 模式提升到 DEBUG，否则生产默认 INFO。
    LOG.setLevel(logging.DEBUG if debug else logging.INFO)

    # 禁止向 root logger 传播，避免日志被外层重复打印。
    LOG.propagate = False


def _format_loss_summary(losses: tuple[float, ...]) -> str:
    # 最终日志只输出 loss 摘要，避免长训练结束时把全部 step loss 列表刷到 CLI。
    values = [float(loss) for loss in losses]
    # 没有 loss 时返回空摘要，避免 min/max 在空列表上报错。
    if not values:
        return "步数：0"
    # 返回整个连续训练 loop 的首尾和范围，便于判断整体收敛方向。
    return (
        f"步数：{len(values)}，"
        f"首步：{values[0]:.6f}，"
        f"末步：{values[-1]:.6f}，"
        f"最低：{min(values):.6f}，"
        f"最高：{max(values):.6f}"
    )


def _log_training_start_config(config: TrainingRuntimeConfig) -> None:
    # 启动摘要只打印影响训练行为的关键配置，避免面试演示时刷屏。
    rows = (
        ("模型目录", config.model_path),
        ("输出目录", config.output_dir),
        ("训练设备", config.device),
        ("会话目录", [str(path) for path in config.session_dirs]),
        ("监督策略", config.supervision_policy),
        ("历史轮次采样比例", config.history_turn_sample_ratio),
        ("目标训练轮数", config.target_epochs),
        ("本次最大步数", config.max_steps),
        ("最大上下文 Token 数", config.sequence.max_context_tokens),
        ("微批大小", config.sequence.micro_batch_size),
        ("梯度累积步数", config.schedule.gradient_accumulation_steps),
        ("检查点重算层数", config.schedule.checkpoint_recompute_layers),
        ("冻结参数显存上限（GiB）", config.max_resident_parameter_gb),
        ("冻结参数锁页预算（GiB）", config.pinned_frozen_parameter_gb),
        ("LoRA 秩", config.lora_rank),
        ("学习率", config.learning_rate),
        ("完整保存间隔（步）", config.full_save_interval_steps),
        ("KV 缓存块大小（Token）", config.continuous_cache_block_size_tokens),
        ("训练指标文件", config.metrics_jsonl),
        ("调试计时", "开启" if config.debug_profile else "关闭"),
        ("计时步数", config.profile_steps),
        ("恢复来源", "模型目录"),
    )
    # 标题行标记后续多行配置属于同一次训练启动。
    LOG.info("GUI VLA 训练启动配置")

    # 逐项输出配置，保持键名左对齐方便 CLI 快速检查。
    for key, value in rows:
        LOG.info("  %-24s %s", key + "：", value)

    # 生产训练固定为 LoRA + 非主干常驻参数训练。
    LOG.info("  %-24s %s", "常驻可训练参数：", "QKV LoRA + 非主干参数")
    LOG.info("  %-24s %s", "优化器状态位置：", "CPU 内存")


def build_arg_parser() -> argparse.ArgumentParser:
    # parser 是整个 CLI 的参数声明入口，main() 只从这里获得可解析参数集合。
    parser = argparse.ArgumentParser(description="GUI VLA training entrypoint")

    # model-path 是唯一模型来源；原生 Qwen 目录表示从 0 开始，项目导出目录表示 resume。
    parser.add_argument("--model-path", type=Path, default=DEFAULT_QWEN36_LOCAL_PATH)

    # output-dir 保存 metrics、锁文件和训练导出的完整模型目录。
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "train")

    # max-resident-parameter-gb 控制冻结主干 GPU 参数 bucket 的最大驻留预算。
    parser.add_argument("--max-resident-parameter-gb", type=float, default=0.0)

    # pinned-frozen-parameter-gb 控制冻结主干 CPU 参数尽量 pin 住的预算。
    parser.add_argument("--pinned-frozen-parameter-gb", type=float, default=DEFAULT_PINNED_FROZEN_PARAMETER_GB)

    # max-context-tokens 限制 session batch 构造出的最大上下文长度。
    parser.add_argument("--max-context-tokens", type=int, default=32_768)

    # max-target-loss-tokens 限制每个样本可贡献 loss 的目标 token 上限。
    parser.add_argument("--max-target-loss-tokens", type=int, default=1_024)

    # micro-batch-size 是 continuous batch 每步取多少 session 样本。
    parser.add_argument("--micro-batch-size", type=int, default=1)

    # session-dir 可重复传入，生产训练会把多个 session 合并成顺序 cycler。
    parser.add_argument("--session-dir", dest="session_dirs", type=Path, action="append", default=[])

    # supervision-policy 决定 session 中哪些帧/动作会成为监督样本。
    parser.add_argument("--supervision-policy", choices=SUPERVISION_POLICIES, default=SUPERVISION_POLICY_ALL)

    # history-turn-sample-ratio 控制非关键完整历史 turn 抽样比例；关键 turn 始终保留并重置计数。
    parser.add_argument("--history-turn-sample-ratio", type=float, default=1.0)

    # target-epochs 是完整遍历 session 样本的目标轮数。
    parser.add_argument("--target-epochs", type=int, default=1)

    # max-steps 限制本次进程最多执行多少 step，0 表示按 epoch 计划跑完。
    parser.add_argument("--max-steps", type=int, default=10)

    # learning-rate 是 resident LoRA/非主干 CPU AdamW 的学习率。
    parser.add_argument("--learning-rate", type=float, default=1e-3)

    # lora-rank 控制 Qwen 文本 qkv LoRA adapter 的低秩宽度。
    parser.add_argument("--lora-rank", type=int, default=DEFAULT_QWEN36_QKV_LORA_RANK)

    # gradient-accumulation-steps 控制多少个 micro batch 后执行一次参数更新。
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)

    # checkpoint-recompute-layers 控制反向激活 checkpoint 重算的层数上限，runtime 会再按 resident slot 能力收紧。
    parser.add_argument("--checkpoint-recompute-layers", type=int, default=4)

    # full-save-interval-steps 控制每隔多少 step 保存一次完整可恢复模型。
    parser.add_argument("--full-save-interval-steps", type=int, default=100)

    # qat-routed-experts 只在显式要求时启用 routed expert QAT 后处理。
    parser.add_argument("--qat-routed-experts", action="store_true")

    # continuous-cache-block-size-tokens 是 full attention KV block 粒度。
    parser.add_argument("--continuous-cache-block-size-tokens", type=int, default=128)

    # metrics-jsonl 指定 GUI/CLI 读取的 step 指标输出文件。
    parser.add_argument("--metrics-jsonl", type=Path, default=None)

    # debug-profile 开启详细阶段耗时日志。
    parser.add_argument("--debug-profile", action="store_true")

    # profile-steps 限制 profile 输出覆盖的前 N 个 step。
    parser.add_argument("--profile-steps", type=int, default=3)

    # device 决定训练运行在 CUDA 还是 CPU 测试路径。
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")

    # dry-run 只验证参数和打印配置，不进入训练。
    parser.add_argument("--dry-run", action="store_true")

    # 返回完整 parser 给 main 解析 argv。
    return parser


def config_from_args(args: argparse.Namespace) -> TrainingRuntimeConfig:
    # model_path 只接受模型/artifact 目录；直接传 manifest 文件会让 resume 语义混乱。
    _validate_model_path_directory_arg(args.model_path)

    # schedule 保存训练调度参数，后续 runtime 会基于它派生 resident bucket slot。
    schedule = TrainingScheduleConfig(
        checkpoint_recompute_layers=args.checkpoint_recompute_layers,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )

    # sequence 保存 batch 构造约束，session cycler 会用它控制上下文和 loss token。
    sequence = SequencePackingConfig(
        max_context_tokens=args.max_context_tokens,
        max_target_loss_tokens=args.max_target_loss_tokens,
        micro_batch_size=args.micro_batch_size,
    )

    # config 聚合 CLI 参数，作为生产训练入口的不可变运行配置。
    config = TrainingRuntimeConfig(
        model_path=args.model_path,
        output_dir=args.output_dir,
        device=args.device,
        session_dirs=tuple(args.session_dirs),
        supervision_policy=args.supervision_policy,
        history_turn_sample_ratio=args.history_turn_sample_ratio,
        target_epochs=args.target_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lora_rank=args.lora_rank,
        full_save_interval_steps=args.full_save_interval_steps,
        qat_routed_experts=bool(args.qat_routed_experts),
        continuous_cache_block_size_tokens=args.continuous_cache_block_size_tokens,
        metrics_jsonl=args.metrics_jsonl,
        schedule=schedule,
        sequence=sequence,
        max_resident_parameter_gb=args.max_resident_parameter_gb,
        pinned_frozen_parameter_gb=args.pinned_frozen_parameter_gb,
        dry_run=args.dry_run,
        debug_profile=bool(args.debug_profile),
        profile_steps=int(args.profile_steps),
    )

    # validate 做跨字段校验，保证进入训练前配置已经自洽。
    config.validate()

    # 返回标准化配置给 main 使用。
    return config


def _validate_model_path_directory_arg(path: str | Path) -> None:
    # resolved 是 CLI 传入的原生 Qwen 模型目录或项目导出的生产 artifact 目录。
    resolved = Path(path)

    # 生产训练只接受目录参数，不接受 guipilot_production_manifest.json 文件本身。
    if resolved.name == "guipilot_production_manifest.json" or (resolved.exists() and not resolved.is_dir()):
        raise ValueError("model-path must be a model or production artifact directory")


def main(argv: list[str] | None = None) -> int:
    # build_arg_parser 声明 CLI 支持的全部训练参数。
    parser = build_arg_parser()

    # parse_args 将外部 argv 或真实命令行转换为 Namespace。
    args = parser.parse_args(argv)

    # config_from_args 校验参数并构造训练运行配置。
    config = config_from_args(args)

    # 日志配置必须在输出启动配置前完成，确保 GUI/CLI 都能看到统一格式。
    _configure_training_logging(debug=config.debug_profile)

    # 打印启动摘要，便于人工确认本次训练参数。
    _log_training_start_config(config)

    # dry-run 只验证参数和日志输出，不继续构建模型或数据集。
    if config.dry_run:
        return 0

    # 提前解析设备，尽早暴露非法 device 参数。
    _resolve_device(config.device)

    # 同一个 output_dir 同时只允许一个训练进程写 checkpoint/metrics。
    with _production_training_output_lock(config.output_dir):
        # 持锁后进入唯一生产训练实现，避免初始化期间多个进程同时写输出。
        return _run_qwen_production_session_train_locked(config)


@contextlib.contextmanager
def _production_training_output_lock(output_dir: str | Path) -> Iterator[Path]:
    # root 是训练输出目录，锁文件和 checkpoint 都放在这里。
    root = Path(output_dir)
    # 确保输出目录存在，后续 open("x") 才能创建锁文件。
    root.mkdir(parents=True, exist_ok=True)
    # lock_path 是生产训练互斥锁文件。
    lock_path = root / "training.lock"
    # payload 写入当前进程信息，异常时可判断锁是否属于存活进程。
    payload = {
        "pid": os.getpid(),
        "started_at": time.time(),
        "kind": "gui-vla-production-train",
    }
    # 循环处理残留锁；只有活进程持有锁时才失败。
    while True:
        try:
            # "x" 模式要求文件不存在，天然实现原子抢锁。
            with lock_path.open("x", encoding="utf-8") as handle:
                # 写入 JSON payload，便于下次启动识别持锁进程。
                handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
            # 成功创建锁后退出抢锁循环。
            break
        except FileExistsError:
            # 锁已存在时读取原 payload，判断是否是崩溃遗留。
            existing = _read_training_lock_payload(lock_path)
            # existing_pid 为锁文件记录的进程号，缺失时用 -1 表示无效。
            existing_pid = int(existing.get("pid", -1)) if existing else -1
            # 活进程仍持有锁时禁止同目录并发训练。
            if existing_pid > 0 and _process_exists(existing_pid):
                raise RuntimeError(f"training output directory is already locked by pid {existing_pid}: {lock_path}")
            try:
                # 死进程残留锁可以删除，随后重试创建。
                lock_path.unlink()
            except FileNotFoundError:
                # 另一个进程刚删除锁时继续循环重试即可。
                pass
    try:
        # 把锁文件路径交给调用方，训练在 with 块内执行。
        yield lock_path
    finally:
        # 退出时重新读取锁，避免误删其他进程后来创建的锁。
        existing = _read_training_lock_payload(lock_path)
        # 只有锁仍属于当前进程时才负责删除。
        if existing is not None and int(existing.get("pid", -1)) == os.getpid():
            try:
                # 正常释放训练输出目录锁。
                lock_path.unlink()
            except FileNotFoundError:
                # 锁已经被外部清理时无需额外处理。
                pass


def _read_training_lock_payload(path: Path) -> dict[str, Any] | None:
    try:
        # 读取锁文件 JSON 内容。
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        # 文件不存在、损坏或读取失败都视为无有效锁信息。
        return None
    # 只接受 dict payload，其他 JSON 类型不参与 pid 判断。
    return payload if isinstance(payload, dict) else None


def _process_exists(pid: int) -> bool:
    # 非正 pid 没有进程语义，直接视为不存在。
    if pid <= 0:
        return False
    # Windows 下使用 OpenProcess 检查进程是否仍可打开。
    if os.name == "nt":
        # 0x1000 是 PROCESS_QUERY_LIMITED_INFORMATION，权限需求低。
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        # 打不开句柄通常表示进程不存在或不可访问。
        if not handle:
            return False
        # 成功打开后立即关闭句柄，避免泄露系统资源。
        ctypes.windll.kernel32.CloseHandle(handle)
        # 能打开句柄说明 pid 对应进程仍存在。
        return True
    try:
        # POSIX kill(pid, 0) 只做存在性/权限检查，不发送真实信号。
        os.kill(int(pid), 0)
    except ProcessLookupError:
        # 进程不存在时返回 False。
        return False
    except PermissionError:
        # 无权限但进程存在时返回 True。
        return True
    # 没有异常表示进程存在。
    return True


def _run_qwen_production_session_train_locked(config: TrainingRuntimeConfig) -> int:
    # 生产训练当前固定使用 bf16 作为设备侧模型和 KV cache dtype。
    dtype = torch.bfloat16

    # profile_start 记录启动到训练结束的总耗时起点。
    profile_start = time.perf_counter()
  
    # stage_start 记录当前启动阶段的耗时起点。
    stage_start = profile_start

    # profile_enabled 决定是否输出启动阶段耗时。
    profile_enabled = config.debug_profile

    # resume_artifact 若存在，说明 model_path 目录包含项目训练状态。
    resume_artifact = _resolve_production_resume_artifact(config.model_path)

    # debug profile 开启时直接输出训练状态识别耗时。
    if profile_enabled:
        LOG.debug("训练计时 | 阶段：识别恢复状态 | 耗时：%.3f 秒", time.perf_counter() - stage_start)

    # 重置阶段计时，后续统计 tokenizer 和 dataset 构造。
    stage_start = time.perf_counter()

    # tokenizer 用于 session 文本/action token 构造以及保存 artifact metadata。
    tokenizer = load_qwen_tokenizer_for_gui(config.model_path)

    # build_config 控制 session 样本构造的最大上下文和监督策略。
    build_config = SessionTrainingBuildConfig(
        max_context_tokens=config.sequence.max_context_tokens,
        supervision_policy=config.supervision_policy,
        history_turn_sample_ratio=config.history_turn_sample_ratio,
    )

    # cycler 是 text_pair_cycler 的实际对象，按顺序从 session 样本生成训练 batch。
    cycler = build_session_training_cycler(
        config.session_dirs,
        tokenizer=tokenizer,
        config=build_config,
        limit=None,
        micro_batch_size=config.sequence.micro_batch_size,
    )

    # debug profile 开启时直接输出数据 cycler 构造耗时，便于区分启动慢还是训练慢。
    if profile_enabled:
        LOG.debug("训练计时 | 阶段：构建训练数据 | 耗时：%.3f 秒", time.perf_counter() - stage_start)

    # metrics_path 是 GUI/CLI 读取训练过程指标的 JSONL 文件。
    metrics_path = config.metrics_jsonl or config.output_dir / "qwen-production-session-metrics.jsonl"

    # epoch_steps 来自 compact/session 分段后的真实 batch 计划，短 batch 也各占一个 step。
    epoch_steps = cycler.epoch_step_count

    # resume 只能恢复到完全相同的数据、token、batch 分段和训练结构，避免 cursor 或参数静默错位。
    _validate_production_resume_training_state(
        # resume_artifact 为 None 表示原生模型目录，校验函数会按从 0 训练处理。
        resume_artifact,
        # dataset_fingerprint 精确绑定样本内容、顺序、图像版本和分段 batch 计划。
        dataset_fingerprint=cycler.dataset_fingerprint,
        # epoch_steps 使用当前真实 batch 计划，用于拒绝旧 checkpoint 的轮内坐标。
        epoch_steps=epoch_steps,
        # config 提供会影响样本、参数形状和更新边界的生产训练配置。
        config=config,
    )

    # 汇总训练数据口径和规模，避免三个机器字段分散刷屏。
    LOG.info(
        "训练数据准备完成 | 监督策略：%s | 样本数：%d | 每轮步数：%d",
        config.supervision_policy,
        len(cycler.samples),
        epoch_steps,
    )

    # 从已验证 artifact 读取已完成 epoch 和当前 epoch 内真实 batch step；原生目录返回 (0, 0)。
    completed_epochs, resume_epoch_step = _resume_epoch_position_from_artifact(resume_artifact)

    # resume 位置按真实 batch step 定位，不能用 step * micro_batch_size 推导样本下标。
    cycler.seek_epoch_step(resume_epoch_step)

    # planned_steps 是从当前 resume 位置到目标 epoch 还需要执行的 step 数。
    planned_steps = max(0, (config.target_epochs - completed_epochs) * epoch_steps - resume_epoch_step)

    # target_steps 是 GUI progress 使用的目标总 step 数。
    target_steps = epoch_steps * config.target_epochs

    # total_steps 是本次进程实际执行步数，受 max_steps 和剩余计划共同限制。
    total_steps = min(config.max_steps, planned_steps) if config.max_steps > 0 else planned_steps

    # KV cache 由当前参数版本和 session prefix 重建；checkpoint 不保存易失、版本敏感的运行期 cache。
    initial_reusable_prefix_state = None
    if resume_artifact is not None and resume_epoch_step > 0:
        LOG.info(
            "恢复训练 | KV 前缀将按当前参数重新计算 | 当前轮内步数：%d",
            resume_epoch_step,
        )
    # saved_artifacts 收集本次进程保存出的 checkpoint metadata。
    saved_artifacts: list[ProductionCheckpointMetadata] = []

    def on_fixed_step_complete(
            epoch: int,
            epoch_step: int,
            global_step: int,
            backbone_store: CpuMasterParameterStore,
            frozen_passthrough_store: CpuMasterParameterStore | None,
            resident_store: CpuMasterParameterStore,
            resident_optimizer: CpuResidentNonBackboneOptimizer,
    ) -> None:
        # 保存开始日志让 CLI 能看到 checkpoint 阶段已经启动。
        LOG.info(
            "开始保存完整训练检查点 | 轮次：%d | 轮内步数：%d | 全局步数：%d | 类型：%s | "
            "[qwen_production_fixed_step_artifact=started,epoch:%d,epoch_step:%d,step:%d,type:%s]",
            epoch,
            epoch_step,
            global_step,
            FULL_STEP_CHECKPOINT,
            epoch,
            epoch_step,
            global_step,
            FULL_STEP_CHECKPOINT,
        )
        # 直接从现有主干/resident CPU store 流式写出完整模型和 CPU AdamW moment。
        metadata = _save_production_session_artifact(
            output_dir=config.output_dir,
            artifact_type=FULL_STEP_CHECKPOINT,
            completed_epochs=epoch,
            current_epoch_step=epoch_step,
            global_step=global_step,
            epoch_steps=epoch_steps,
            target_epochs=config.target_epochs,
            model_path=config.model_path,
            backbone_store=backbone_store,
            frozen_passthrough_store=frozen_passthrough_store,
            resident_store=resident_store,
            resident_optimizer=resident_optimizer,
            tokenizer=tokenizer,
            config=config,
            lora_rank=config.lora_rank,
            dataset_fingerprint=cycler.dataset_fingerprint,
        )
        # 保存 metadata 到列表，训练结束日志会汇总本进程生成的 artifact。
        saved_artifacts.append(metadata)
        # 保存完成日志包含路径和校验状态，便于人工确认 checkpoint 可用。
        LOG.info(
            "完整训练检查点保存完成 | 轮次：%d | 轮内步数：%d | 全局步数：%d | "
            "路径：%s | 校验：%s | "
            "[qwen_production_fixed_step_artifact=finished,epoch:%d,epoch_step:%d,step:%d,"
            "type:%s,path:%s,verified:%s]",
            epoch,
            epoch_step,
            global_step,
            metadata.artifact_dir,
            "通过" if metadata.verified else "未通过",
            epoch,
            epoch_step,
            global_step,
            FULL_STEP_CHECKPOINT,
            metadata.artifact_dir,
            metadata.verified,
        )
        # 只在新 checkpoint 通过校验后删除旧 step checkpoint。
        if metadata.verified:
            prune_previous_verified_step_checkpoints(config.output_dir, keep=metadata)

    # total_steps<=0 表示目标 epoch 已完成或 max_steps/planned_steps 没有剩余训练。
    if total_steps <= 0:
        # 汇总当前数据来源和样本规模，说明本次空运行对应的数据集。
        LOG.info(
            "训练数据 | 会话目录：%s | 监督策略：%s | 样本数：%d | 每轮步数：%d",
            [str(path) for path in config.session_dirs],
            config.supervision_policy,
            len(cycler.samples),
            epoch_steps,
        )

        # 汇总恢复位置；行尾机器标签继续兼容 GUI 和既有自动化检查。
        LOG.info(
            "恢复进度 | 检查点：%s | 已完成轮次：%d | 当前轮内步数：%d | "
            "[qwen_production_resume_completed_epochs=%d] "
            "[qwen_production_resume_epoch_step=%d]",
            None if resume_artifact is None else resume_artifact.artifact_dir,
            completed_epochs,
            resume_epoch_step,
            completed_epochs,
            resume_epoch_step,
        )

        # 汇总目标与关键训练配置，便于判断为什么本次没有待执行步骤。
        LOG.info(
            "训练计划 | 目标轮数：%d | 本次步数：0 | 保存间隔：%d 步 | LoRA 秩：%d | "
            "KV 缓存块：%d Token | [qwen_production_target_epochs=%d] "
            "[qwen_production_continuous_cache_block_size_tokens=%d]",
            config.target_epochs,
            config.full_save_interval_steps,
            config.lora_rank,
            config.continuous_cache_block_size_tokens,
            config.target_epochs,
            config.continuous_cache_block_size_tokens,
        )

        # 当目标 epoch 已完成时给出明确提示。
        if completed_epochs >= config.target_epochs:
            LOG.info(
                "目标训练轮数已经完成 | 已完成：%d | 目标：%d | 如需继续请增大 --target-epochs | "
                "[qwen_production_already_complete=True,completed_epochs:%d,target_epochs:%d]",
                completed_epochs,
                config.target_epochs,
                completed_epochs,
                config.target_epochs,
            )
        # 输出 noop 结束状态。
        LOG.info("本次无需执行训练 | [qwen_production_session_train=noop]")
        # debug profile 开启时直接输出启动总耗时。
        if profile_enabled:
            LOG.debug("训练计时 | 阶段：启动总计 | 耗时：%.3f 秒", time.perf_counter() - profile_start)
        # noop 是正常完成，返回 0。
        return 0

    # 训练阶段计时从真正进入 schedule 前开始。
    stage_start = time.perf_counter()

    # train_qwen_lora_resident_schedule 是实际生产训练入口，cycler 在这里作为 text_pair_cycler 传入。
    result = train_qwen_lora_resident_schedule(
        # ------------------------------- 模型与设备配置 -------------------------------
        # model_path 是唯一模型目录；原生 Qwen 目录表示从头训练，项目导出目录表示恢复训练。
        model_path=config.model_path,

        # device 是模型前向、KV cache 和 resident 参数 bucket 所在的训练设备。
        device=config.device,

        # dtype 固定为生产训练使用的 bf16 计算和设备侧参数类型。
        dtype=dtype,

        # lora_rank 决定 Qwen qkv resident LoRA adapter 的秩和可训练参数规模。
        lora_rank=config.lora_rank,

        # qat_routed_experts 控制是否对路由专家启用 QAT materialize hook。
        qat_routed_experts=config.qat_routed_experts,

        # ------------------------------- 训练调度与内存预算 -------------------------------
        # schedule 保存 resident bucket slot、checkpoint 重算和梯度累积配置。
        schedule=config.schedule,

        # total_steps 是本次进程从恢复位置开始实际执行的训练 step 数。
        total_steps=total_steps,

        # learning_rate 是 resident CPU AdamW 优化器使用的学习率。
        learning_rate=config.learning_rate,

        # max_resident_parameter_bytes 是冻结主干参数允许占用的最大 GPU resident 容量。
        max_resident_parameter_bytes=_max_resident_parameter_bytes(config),

        # pinned_frozen_parameter_bytes 是冻结主干 CPU bucket 允许 pinning 的字节预算。
        pinned_frozen_parameter_bytes=_pinned_frozen_parameter_bytes(config),

        # ------------------------------- 训练数据与指标输出 -------------------------------
        # text_pair_cycler 按预先分段的 session batch 计划提供连续训练数据。
        text_pair_cycler=cycler,

        # metrics_jsonl_path 是逐 step 训练指标 JSONL 的输出路径。
        metrics_jsonl_path=metrics_path,

        # metrics_total_target_steps 是跨恢复过程的总目标 step 数，用于计算完整训练进度。
        metrics_total_target_steps=target_steps,

        # ------------------------------- Epoch 与恢复位置 -------------------------------
        # epoch_steps 是 cycler 一个完整 epoch 对应的真实 batch 数。
        epoch_steps=epoch_steps,

        # initial_completed_epochs 是 checkpoint 已完整完成的 epoch 数。
        initial_completed_epochs=completed_epochs,

        # initial_epoch_step 是 checkpoint 在当前 epoch 内已经完成的真实 batch step 数。
        initial_epoch_step=resume_epoch_step,

        # ------------------------------- 检查点保存回调 -------------------------------
        # 当前生产路径不在 epoch 边界使用独立保存回调，统一由固定 step 回调保存完整状态。
        on_epoch_complete=None,

        # fixed_step_save_interval_steps 控制两个完整训练检查点之间的 step 间隔。
        fixed_step_save_interval_steps=config.full_save_interval_steps,

        # 即使固定间隔为 0，也在本次训练结束时保存最终可恢复参数状态。
        on_fixed_step_complete=on_fixed_step_complete,

        # ------------------------------- Continuous KV Cache -------------------------------
        # initial_reusable_prefix_state 是本进程启动时可复用的 committed prefix；恢复训练时当前固定为空。
        initial_reusable_prefix_state=initial_reusable_prefix_state,

        # continuous_cache_block_size_tokens 是 full KV pool 每个 cache block 容纳的 token 数。
        continuous_cache_block_size_tokens=config.continuous_cache_block_size_tokens,

        # ------------------------------- 调试计时配置 -------------------------------
        # profile_enabled 控制是否输出训练阶段和逐层调试计时。
        profile_enabled=config.debug_profile,

        # profile_steps 限制逐 step profile 覆盖的训练步数，避免长期训练产生过量日志。
        profile_steps=config.profile_steps,
    )

    # debug profile 开启时直接输出纯训练 loop 耗时。
    if profile_enabled:
        LOG.debug("训练计时 | 阶段：训练循环 | 耗时：%.3f 秒", time.perf_counter() - stage_start)

    # debug profile 开启时直接输出启动加训练总耗时。
    if profile_enabled:
        LOG.debug("训练计时 | 阶段：启动与训练总计 | 耗时：%.3f 秒", time.perf_counter() - profile_start)

    # 汇总实际训练数据，便于核对本次运行的数据来源和规模。
    LOG.info(
        "训练数据 | 会话目录：%s | 监督策略：%s | 样本数：%d | 每轮步数：%d",
        [str(path) for path in config.session_dirs],
        config.supervision_policy,
        len(cycler.samples),
        epoch_steps,
    )

    # 汇总训练开始前的恢复位置；机器标签用于兼容既有自动化检查。
    LOG.info(
        "恢复进度 | 检查点：%s | 已完成轮次：%d | 当前轮内步数：%d | "
        "[qwen_production_resume_completed_epochs=%d] [qwen_production_resume_epoch_step=%d]",
        None if resume_artifact is None else resume_artifact.artifact_dir,
        completed_epochs,
        resume_epoch_step,
        completed_epochs,
        resume_epoch_step,
    )

    # 汇总本次执行计划和核心训练配置。
    LOG.info(
        "训练计划 | 目标轮数：%d | 本次步数：%d | 保存间隔：%d 步 | LoRA 秩：%d | "
        "KV 缓存块：%d Token | [qwen_production_target_epochs=%d] "
        "[qwen_production_continuous_cache_block_size_tokens=%d]",
        config.target_epochs,
        total_steps,
        config.full_save_interval_steps,
        config.lora_rank,
        config.continuous_cache_block_size_tokens,
        config.target_epochs,
        config.continuous_cache_block_size_tokens,
    )

    # 汇总指标文件和本次生成的 checkpoint，并保留原机器标签供 GUI 解析。
    artifact_paths = [str(item.artifact_dir) for item in saved_artifacts]
    artifact_verified = [item.verified for item in saved_artifacts]
    LOG.info("训练指标文件 | 路径：%s", result.metrics_path)
    LOG.info(
        "训练检查点汇总 | 目录：%s | 校验结果：%s | "
        "[qwen_production_saved_artifacts=%s] [qwen_production_saved_artifacts_verified=%s]",
        artifact_paths,
        artifact_verified,
        artifact_paths,
        artifact_verified,
    )

    # 输出全局 loss 摘要和训练成功标记。
    LOG.info("损失摘要 | %s", _format_loss_summary(result.losses))
    LOG.info("训练完成 | [qwen_production_session_train=ok]")
    # 成功完成生产训练，返回 0。
    return 0


def _save_production_session_artifact(
        *,
        output_dir: Path,
        artifact_type: str,
        completed_epochs: int,
        target_epochs: int,
        model_path: Path,
        backbone_store: CpuMasterParameterStore,
        resident_store: CpuMasterParameterStore,
        resident_optimizer: CpuResidentNonBackboneOptimizer,
        tokenizer: object,
        config: TrainingRuntimeConfig,
        current_epoch_step: int = 0,
        global_step: int = 0,
        epoch_steps: int | None = None,
        lora_rank: int = DEFAULT_QWEN36_QKV_LORA_RANK,
        dataset_fingerprint: str,
        frozen_passthrough_store: CpuMasterParameterStore | None = None,
) -> ProductionCheckpointMetadata:
    # published_artifact_dir 是训练恢复只会识别的正式 checkpoint 目录。
    published_artifact_dir = production_checkpoint_dir(
        output_dir,
        completed_epochs=completed_epochs,
        artifact_type=artifact_type,
        global_step=global_step if artifact_type == FULL_STEP_CHECKPOINT else None,
    )

    # staging/backup 都使用隐藏前缀；写盘中断时不会被当作原生模型或可恢复 checkpoint。
    artifact_dir = published_artifact_dir.with_name(f".{published_artifact_dir.name}.incomplete")
    backup_dir = published_artifact_dir.with_name(f".{published_artifact_dir.name}.previous")
    published_artifact_dir.parent.mkdir(parents=True, exist_ok=True)

    # 上次若在目录交换中途退出，优先恢复旧正式 checkpoint。
    if backup_dir.exists():
        if not published_artifact_dir.exists():
            backup_dir.replace(published_artifact_dir)
        else:
            shutil.rmtree(backup_dir)

    # 同一步骤重试前清理旧 staging；正式 checkpoint 在新目录验证通过前保持不动。
    if artifact_dir.exists():
        shutil.rmtree(artifact_dir)

    # 所有模型、优化器和 manifest 文件先写入 staging 目录。
    artifact_dir.mkdir(parents=True, exist_ok=True)
    # 模型权重直接引用现有 CPU store 分片写盘，不构造 100GB 级合并副本。
    # model_stores 同时导出执行主干、未实例化冻结透传权重和 resident 训练权重。
    # 透传 store 不存在时表示当前模型目录没有 MTP 等本地未实例化权重。
    model_stores = (
        (backbone_store, resident_store)
        if frozen_passthrough_store is None
        else (backbone_store, frozen_passthrough_store, resident_store)
    )
    weight_files: list[Path] = list(
        save_parameter_stores_hf_folder(
            artifact_dir,
            model_stores,
            name_mapping=DEFAULT_QWEN_WEIGHT_NAME_MAPPING,
        )
    )

    # CPU AdamW moment 使用独立 index/shard 原位导出，resume 时恢复到已分配 moment bucket。
    optimizer_files = save_named_tensor_state_hf_folder(
        artifact_dir,
        resident_optimizer.checkpoint_state_tensor_views(),
        index_filename=RESIDENT_OPTIMIZER_INDEX_FILENAME,
        shard_prefix=RESIDENT_OPTIMIZER_SHARD_PREFIX,
        metadata={
            "optimizer_format": RESIDENT_OPTIMIZER_STATE_FORMAT,
            "optimizer_version": RESIDENT_OPTIMIZER_STATE_VERSION,
            "optimizer_step": resident_optimizer.checkpoint_step,
        },
    )
    weight_files.extend(optimizer_files)

    # 先复制 base 配置，再由真实扩展 tokenizer 覆盖 tokenizer 文件并同步最终 vocab_size。
    _copy_model_metadata_files(model_path, artifact_dir)
    tokenizer.save_pretrained(str(artifact_dir))
    _sync_exported_config_vocab_size(artifact_dir, final_vocab_size=FINAL_VOCAB_SIZE)

    base_weight_coverage = _qwen_stores_cover_base_manifest(model_path, model_stores)
    gui_weight_coverage = _stores_have_required_gui_resident_weights(model_stores)
    full_weight_coverage = base_weight_coverage and gui_weight_coverage
    LOG.info(
        "检查点权重覆盖 | 原生模型：%s | GUI 扩展：%s | 完整：%s",
        "完整" if base_weight_coverage else "缺失",
        "完整" if gui_weight_coverage else "缺失",
        "是" if full_weight_coverage else "否",
    )
    manifest_path = save_production_checkpoint_manifest(
        artifact_dir,
        artifact_type=artifact_type,
        completed_epochs=completed_epochs,
        global_step=global_step,
        target_epochs=target_epochs,
        weight_files=weight_files,
        full_weight_coverage=full_weight_coverage,
        training_state={
            "completed_epochs": completed_epochs,
            "current_epoch_step": current_epoch_step,
            "epoch_steps_at_save": epoch_steps,
            "global_step": global_step,
            "lora_rank": int(lora_rank),
            "dataset_fingerprint": str(dataset_fingerprint),
            "micro_batch_size": int(config.sequence.micro_batch_size),
            "max_context_tokens": int(config.sequence.max_context_tokens),
            "supervision_policy": str(config.supervision_policy),
            "history_turn_sample_ratio": float(config.history_turn_sample_ratio),
            "gradient_accumulation_steps": int(config.schedule.gradient_accumulation_steps),
            "resident_bucket_slots": config.schedule.resident_bucket_slots,
            "checkpoint_recompute_layers": config.schedule.checkpoint_recompute_layers,
            "optimizer_state_location": RESIDENT_OPTIMIZER_INDEX_FILENAME,
            "optimizer_step": resident_optimizer.checkpoint_step,
            "qwen_parameter_count": sum(store.summary().total_params for store in model_stores),
            "resident_parameter_count": resident_store.summary().total_params,
        },
        tokenizer=_tokenizer_manifest_info(tokenizer),
        base_model_path=model_path,
        final_vocab_size=FINAL_VOCAB_SIZE,
        embedding_rows=_stores_first_dim(model_stores, "qwen.model.language_model.embed_tokens.weight"),
        lm_head_rows=_stores_first_dim(model_stores, "qwen.lm_head.weight"),
    )
    metadata = load_production_checkpoint_manifest(manifest_path.parent)
    if not metadata.verified:
        # 生产保存不能把不可恢复的部分 checkpoint 当作训练成功；失败 staging 不会占用正式目录名。
        raise RuntimeError(
            "Production checkpoint verification failed: "
            f"path={metadata.artifact_dir} full_weight_coverage={metadata.full_weight_coverage}"
        )

    # 新 checkpoint 已完整验证后才交换正式目录；旧目录先原子改名为 backup，便于交换失败时回滚。
    if published_artifact_dir.exists():
        published_artifact_dir.replace(backup_dir)
    try:
        artifact_dir.replace(published_artifact_dir)
    except BaseException:
        # 发布失败时恢复旧 checkpoint，避免同一步骤原有可恢复状态丢失。
        if backup_dir.exists() and not published_artifact_dir.exists():
            backup_dir.replace(published_artifact_dir)
        raise

    # 新目录发布成功后，旧 checkpoint 才可以删除。
    if backup_dir.exists():
        shutil.rmtree(backup_dir)

    # 重新从正式路径加载，确保返回给日志/清理逻辑的 artifact_dir 不指向 staging。
    return load_production_checkpoint_manifest(published_artifact_dir)


def _resume_epoch_position_from_artifact(
        artifact: ProductionCheckpointMetadata | None,
) -> tuple[int, int]:
    # 原生 Qwen 目录没有训练进度，从第 0 epoch、第 0 step 开始。
    if artifact is None:
        # 两个 0 分别表示没有完整 epoch、当前 epoch 也没有已完成 batch。
        return 0, 0

    # production manifest 必须显式保存当前协议字段，不能猜测旧字段或静默归零。
    # completed_epochs 来自 manifest 顶层，表示已经完整结束并提交的 epoch 数量。
    completed_epochs = int(artifact.completed_epochs)

    # current_epoch_step 来自 training_state，表示当前未完成 epoch 内已经提交的真实 batch 数量。
    current_epoch_step = int(artifact.training_state["current_epoch_step"])

    # epoch 进度是单调非负坐标，负值只能说明 checkpoint 内容损坏或写入协议错误。
    if completed_epochs < 0 or current_epoch_step < 0:
        # 不把损坏坐标截断到 0，否则可能从错误位置重复训练并覆盖参数。
        raise ValueError("production checkpoint epoch progress cannot be negative")

    # 返回值直接供训练计划计算剩余步数，并交给 cycler.seek_epoch_step 定位样本游标。
    return completed_epochs, current_epoch_step


def _validate_production_resume_training_state(
        artifact: ProductionCheckpointMetadata | None,
        *,
        dataset_fingerprint: str,
        epoch_steps: int,
        config: TrainingRuntimeConfig,
) -> None:
    # 原生 Qwen 目录没有项目训练状态，从 0 训练时无需做 resume 对齐。
    if artifact is None:
        # None 是明确的全新训练路径，不是缺失或损坏的项目 checkpoint。
        return

    # state 是项目 checkpoint 保存的生产训练协议；缺字段时拒绝把旧格式猜成当前配置。
    state = artifact.training_state

    # expected 汇总所有会改变样本坐标、模型参数形状或优化器更新边界的恢复身份字段。
    expected = {
        # 数据指纹绑定样本内容、顺序、token、图像文件版本和 compact/batch 分段结果。
        "dataset_fingerprint": str(dataset_fingerprint),
        # 每轮真实 batch 数绑定 current_epoch_step 所在的坐标系。
        "epoch_steps_at_save": int(epoch_steps),
        # micro batch 大小会改变 batch 边界、共享 prefix 和 KV working block 布局。
        "micro_batch_size": int(config.sequence.micro_batch_size),
        # 最大上下文长度会改变 compact 时机、segment 编号和可复用 prefix。
        "max_context_tokens": int(config.sequence.max_context_tokens),
        # LoRA rank 决定训练参数形状，变化后旧权重和优化器状态无法对齐。
        "lora_rank": int(config.lora_rank),
        # 监督策略决定哪些 turn 形成训练样本，变化后样本游标语义不同。
        "supervision_policy": str(config.supervision_policy),
        # 历史抽样比例决定保留的 observation/action 链，变化后 token 与视觉历史都会改变。
        "history_turn_sample_ratio": float(config.history_turn_sample_ratio),
        # 梯度累积步数决定参数更新边界，变化后 global_step 对应的优化器状态不再等价。
        "gradient_accumulation_steps": int(config.schedule.gradient_accumulation_steps),
    }

    # missing 收集 checkpoint 未保存的当前协议字段，避免后续比较触发含义不清的 KeyError。
    missing = tuple(name for name in expected if name not in state)

    if missing:
        # 缺少任一身份字段都无法证明恢复坐标安全，因此拒绝继续训练。
        raise RuntimeError(f"production checkpoint is missing resume identity fields: {missing}")

    # 任一数据或结构字段变化都会改变样本 cursor/cache 坐标，必须从 0 开始新训练目录。
    # mismatches 同时保留保存值和当前值，错误信息可直接指出具体配置差异。
    mismatches = {
        name: {"saved": state[name], "current": value}
        for name, value in expected.items()
        if state[name] != value
    }

    if mismatches:
        # 不尝试自动折算 batch 或参数坐标，防止表面可运行但训练数据已经错位。
        raise RuntimeError(f"production checkpoint does not match current training plan: {mismatches}")

    # current_epoch_step 必须落在当前真实 batch 计划内；epoch 结束时保存值应已归零。
    current_epoch_step = int(state["current_epoch_step"])

    if current_epoch_step < 0 or current_epoch_step >= epoch_steps:
        # 合法未完成 epoch 坐标是 [0, epoch_steps)；完整 epoch 应写入 completed_epochs 并把它归零。
        raise RuntimeError(
            "production checkpoint current_epoch_step is outside the saved epoch plan: "
            f"step={current_epoch_step} epoch_steps={epoch_steps}"
        )

    # 顶层和 training_state 的进度必须一致，避免部分覆盖 manifest 被误用。
    # saved_global_step 是训练状态内部记录的已提交总 batch 数。
    saved_global_step = int(state["global_step"])

    # expected_global_step 按完整 epoch 和当前轮内 step 重建唯一的全局 batch 坐标。
    expected_global_step = int(artifact.completed_epochs) * epoch_steps + current_epoch_step

    # manifest 顶层、training_state 和重建值三者必须完全一致，才能排除非原子或部分写入。
    if artifact.global_step != saved_global_step or saved_global_step != expected_global_step:
        # 任一值不一致都拒绝恢复，避免 checkpoint 参数版本与数据 cursor 发生偏移。
        raise RuntimeError(
            "production checkpoint global step is inconsistent: "
            f"manifest={artifact.global_step} state={saved_global_step} expected={expected_global_step}"
        )


def _qwen_stores_cover_base_manifest(
        model_path: Path,
        stores: tuple[CpuMasterParameterStore, ...],
) -> bool:
    # manifest 只读取 name/shard 路由，用于检查导出权重是否覆盖 base 模型。
    manifest = build_safetensors_manifest(model_path, read_metadata=False)
    # mapping 把原生 Qwen 权重名映射到项目内部 qwen.* 参数名。
    mapping = DEFAULT_QWEN_WEIGHT_NAME_MAPPING
    # store_names 是主干和 resident store 的参数名并集，不需要构造合并参数 store。
    store_names = {name for store in stores for name in store.names}
    # 遍历 base manifest 中每个权重名。
    for name in manifest.names:
        # 原生 Qwen 权重名需要映射成 qwen.*；项目自有参数在导出目录中已经是内部名。
        mapped_name = mapping.model_parameter_name(name)
        # 映射名或原名任一存在，说明该 base 权重已被覆盖。
        if mapped_name in store_names or name in store_names:
            continue
        # 任一 base 权重缺失就判定覆盖不完整。
        return False
    # 全部 base 权重存在时覆盖完整。
    return True


def _stores_have_required_gui_resident_weights(stores: tuple[CpuMasterParameterStore, ...]) -> bool:
    # 完整生产目录必须包含 GUI 历史视觉编码器和 bridge，避免 resume 时重新随机初始化。
    names = {name for store in stores for name in store.names}
    # 只要 memory_encoder 和 memory_bridge 两类参数都存在，就满足 GUI resident 权重要求。
    return (
            any(name.startswith("memory_encoder.") for name in names)
            and any(name.startswith("memory_bridge.") for name in names)
    )


def _copy_model_metadata_files(model_path: Path, target_dir: Path) -> None:
    # artifact 根目录要像 HuggingFace 模型目录一样直接包含 config/tokenizer 文件。
    target_dir.mkdir(parents=True, exist_ok=True)
    # 这些文件覆盖 Qwen/HF 加载模型和 tokenizer 所需的常见元数据。
    for name in (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "added_tokens.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
    ):
        # source 是 base 模型目录中的候选元数据文件。
        source = model_path / name
        # 只有真实存在的普通文件才复制，缺失文件由模型自身兼容。
        if source.exists() and source.is_file():
            # copy2 保留时间戳等元信息，便于比对导出目录。
            shutil.copy2(source, target_dir / name)
    # 项目扩展了 GUI token，导出权重的 embedding/lm_head 行数必须和 config 词表大小同步。
    _sync_exported_config_vocab_size(target_dir, final_vocab_size=FINAL_VOCAB_SIZE)


def _sync_exported_config_vocab_size(target_dir: Path, *, final_vocab_size: int) -> None:
    # config_path 是 HF 风格模型目录中的主配置文件。
    config_path = target_dir / "config.json"

    # 某些测试小目录可能没有 config.json，此时没有可同步对象。
    if not config_path.exists():
        return

    # 读取 JSON 配置；存在但损坏的 config 不能静默导出。
    payload = json.loads(config_path.read_text(encoding="utf-8"))

    # 顶层 vocab_size 对齐扩展后的 embedding/lm_head 行数。
    payload["vocab_size"] = int(final_vocab_size)

    # Qwen MoE 配置把文本主干字段放在 text_config 内，也必须同步。
    text_config = payload.get("text_config")
    if isinstance(text_config, dict):
        text_config["vocab_size"] = int(final_vocab_size)

    # 写回 config.json，保持 HF 标准文件名，只修改与权重 shape 相关的字段。
    config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _tokenizer_manifest_info(tokenizer: object) -> dict[str, Any]:
    # vocab_size 尽量从 tokenizer.__len__ 获取，缺失时记为 None。
    vocab_size = len(tokenizer) if hasattr(tokenizer, "__len__") else None
    # 返回 manifest 中记录的 tokenizer 和 GUI token schema 信息。
    return {
        "final_vocab_size": FINAL_VOCAB_SIZE,
        "tokenizer_vocab_size": vocab_size,
        "tokenizer_vocab_hash": "not_computed",
        "added_tokens_hash": "not_computed",
        "gui_token_schema_version": "2026-06-07-v0.1",
        "openpilot_like_visual_token_schema_version": "2026-06-13-v0.1",
        "qwen_chat_multimodal_token_compatibility": "requires-sequence-inspection-test",
    }


def _stores_first_dim(stores: tuple[CpuMasterParameterStore, ...], name: str) -> int | None:
    # 按 store 顺序查找目标参数；主干/resident 名空间必须互斥。
    matches = tuple(store for store in stores if name in store.names)
    if not matches:
        return None
    if len(matches) != 1:
        raise RuntimeError(f"parameter appears in multiple production stores: {name}")
    shape = tuple(matches[0].tensor(name).shape)
    return int(shape[0]) if shape else None


def _resolve_production_resume_artifact(path: str | Path | None) -> ProductionCheckpointMetadata | None:
    # path 为空表示没有模型目录，也就没有可恢复训练状态。
    if path is None:
        return None

    # resolved 是用户传入的 HF 兼容模型目录；参数类型已在 config_from_args 中校验为目录语义。
    resolved = Path(path)

    # 训练状态只由目录根部的项目 manifest 标识；没有该文件就按从 0 训练处理。
    manifest_path = resolved / "guipilot_production_manifest.json"
    if not manifest_path.exists():
        return None

    # manifest 存在时只加载一次，后续校验直接基于 metadata。
    metadata = load_production_checkpoint_manifest(resolved)

    # 有 manifest 却校验失败表示目录损坏，不能静默退回从 0 训练。
    if not is_production_checkpoint_metadata_verified(metadata):
        raise RuntimeError(f"production training state manifest is not verified: {manifest_path}")

    # manifest 验证通过时，返回训练进度和 cache/权重文件元数据用于 resume。
    return metadata


def _gb_to_bytes(value: float) -> int:
    # GiB 转字节，训练内存预算统一使用二进制单位。
    return int(value * 1024 ** 3)


def _max_resident_parameter_bytes(config: TrainingRuntimeConfig) -> int:
    # 生产训练必须显式设置冻结主干最大常驻参数容量；0/负数不再表示自动推导。
    if config.max_resident_parameter_gb <= 0:
        raise ValueError("max-resident-parameter-gb must be positive for production training")
    # 返回字节数给 resident transfer pool 使用。
    return _gb_to_bytes(config.max_resident_parameter_gb)


def _pinned_frozen_parameter_bytes(config: TrainingRuntimeConfig) -> int:
    # pinned_frozen_parameter_gb 控制冻结主干 CPU 参数最多 pin 多少；0 表示不 pin 冻结主干参数。
    if config.pinned_frozen_parameter_gb < 0:
        raise ValueError("pinned-frozen-parameter-gb cannot be negative")
    # 返回字节数给 CPU master store pinning 计划使用。
    return _gb_to_bytes(config.pinned_frozen_parameter_gb)


def _resolve_device(device: str) -> torch.device:
    # 用户请求 CUDA 但当前 torch 无 CUDA 时提前失败。
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was requested, but this Python environment has CPU-only torch")
    # 返回标准 torch.device 给训练入口使用。
    return torch.device(device)


if __name__ == "__main__":
    # 直接运行模块时进入同一个 CLI main。
    raise SystemExit(main())
