from __future__ import annotations

from guipilot.training import _bootstrap as _training_bootstrap  # noqa: F401 - before any Torch import

import argparse
import contextlib
import hashlib
import json
import logging
import os
import shutil
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any
from collections.abc import Iterator

import torch
from guipilot.action_representation import (
    ACTION_REPRESENTATIONS, GUI_TOKENS_V1, NATIVE_HISTORY_PAD_ID, NATIVE_TEXT_V1,
    normalize_action_representation, saved_action_representation,
)
from guipilot.config_defaults import TRAINING_DEFAULTS, runtime_cache_environment
from guipilot.sample_contract import current_sample_contract, validate_resume_contract, validate_sample_contract
from guipilot.window_policy import DEFAULT_PREDICTION_WINDOW_MS, PREDICTION_WINDOWS_MS
from guipilot.supervision_scope import (
    MOUSE_COORDINATES_ONLY, SUPERVISION_SCOPES, resolve_supervision_scope,
    saved_supervision_scope, train_start_tokens_for_scope,
)
from guipilot.model_training_mode import (
    JOINT, TRAINING_MODES, TRAINING_MODE_LABELS,
    normalize_training_mode, resolve_saved_training_mode, history_images_enabled,
)

from guipilot.data import (
    SequencePackingConfig,
    SessionTrainingBuildConfig,
    build_session_training_cycler,
    load_qwen_tokenizer_for_gui,
)
from guipilot.data.session_training import TRAINING_SUBTASK_OLDER_FRAMES, TRAINING_SUBTASK_RETAIN_TOKENS
from guipilot.data.intent_memory import SUMMARY_LIMIT, SUMMARY_TARGET
from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE
from guipilot.models.qwen_lora import DEFAULT_QWEN36_QKV_LORA_RANK
from guipilot.models.qwen_weight_mapping import DEFAULT_QWEN_WEIGHT_NAME_MAPPING
from guipilot.training.config import DEFAULT_PINNED_FROZEN_PARAMETER_GB, TrainingRuntimeConfig
from guipilot.training.continue_errors import ContinueDatasetMismatch, training_request_fingerprint
from guipilot.training.metrics_recovery import recover_canonical_training_metrics
from guipilot.training.output_guard import TrainingOutputBusy, output_writer_guard
from guipilot.training.token_loss_policy import native_loss_formula, THINK_LOSS_FORMULA
from guipilot.training.context_budget import validate_planned_model_context
from guipilot.training.context_resume import (
    HISTORY_PREFIX, TOTAL_CONTEXT, PreparedContextResume, checkpoint_context_budget_kind, make_plan_resume_receipt,
    make_supervision_prompt_resume_receipt,
)
from guipilot.training.history_position_migration import (
    MIGRATION_FIELD, POSITION_ENCODING, prepare_history_position_migration,
)
from guipilot.training.data_phase import build_data_phase_receipt, validate_data_phase_receipts
from guipilot.training.sample_progress import (
    SampleProgress, is_sample_cursor_state, sample_progress_from_state,
)
from guipilot.training.production_checkpoint import (
    # 作为 cli 模块的 checkpoint 类型公共常量重导出，供 GUI 和测试调用。
    FULL_EPOCH_CHECKPOINT,  # noqa: F401
    FULL_STEP_CHECKPOINT,
    ProductionCheckpointMetadata,
    checkpoint_action_protocol,
    checkpoint_supervision_scope,
    checkpoint_training_mode,
    RESIDENT_OPTIMIZER_INDEX_FILENAME,
    RESIDENT_OPTIMIZER_SHARD_PREFIX,
    RESIDENT_OPTIMIZER_STATE_FORMAT,
    RESIDENT_OPTIMIZER_STATE_VERSION,
    is_production_checkpoint_metadata_verified,
    load_production_checkpoint_manifest,
    find_latest_verified_production_checkpoint,
    production_checkpoint_dir,
    prune_previous_verified_step_checkpoints,
    save_named_tensor_state_hf_folder,
    save_parameter_stores_hf_folder,
    save_production_checkpoint_manifest,
    validate_training_output_run,
    same_checkpoint_trajectory,
)
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.qwen_lora_resident_training import (
    CpuResidentOptimizer,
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
    # 这里只接收原始 loss 序列，没有 loss_skipped 掩码，不能把占位零解释为收敛。
    values = [float(loss) for loss in losses]
    # 没有 loss 时返回空摘要，避免 min/max 在空列表上报错。
    if not values:
        return "步数：0"
    # 明确原始口径；有效监督趋势须使用带 loss_skipped/token 数的指标。
    return (
        "原始微步值（可能含跳过占位；有效损失请看监督指标），"
        f"步数：{len(values)}，"
        f"首步：{values[0]:.6f}，"
        f"末步：{values[-1]:.6f}，"
        f"最低：{min(values):.6f}，"
        f"最高：{max(values):.6f}"
    )


def _checkpoint_interval_label(config: TrainingRuntimeConfig) -> str:
    if config.full_save_interval_windows:
        return f"{config.full_save_interval_windows} 个有效累积窗口"
    if config.full_save_interval_steps:
        return f"{config.full_save_interval_steps} 个微步（旧）"
    return "仅正常结束时"


def _log_training_start_config(config: TrainingRuntimeConfig) -> None:
    # 启动摘要只打印影响训练行为的关键配置，避免面试演示时刷屏。
    rows = (
        ("模型目录", config.model_path),
        ("输出目录", config.output_dir),
        ("训练设备", config.device),
        ("训练计算模式", config.frozen_compute),
        ("会话目录", [str(path) for path in config.session_dirs]),
        ("样本方案", f"绝对坐标 [x,y] + 键鼠短码 / {config.prediction_window_ms} ms"
         if config.prediction_window_ms else "关键决策帧 / 操作后保持"),
        *((("历史压缩", f"开启思考重写摘要，正文目标 ≤{SUMMARY_TARGET} 词元，达到 {SUMMARY_LIMIT} 词元重新生成；"
                       f"当前子任务最近 {TRAINING_SUBTASK_RETAIN_TOKENS} 词元完整组，"
                       f"更早只留最多 {TRAINING_SUBTASK_OLDER_FRAMES} 帧"),)
          if config.prediction_window_ms else ()),
        *(() if config.prediction_window_ms else (("训练起始标签", config.train_start_tokens),)),
        ("监督范围", config.resolved_supervision_scope),
        ("目标词元损失权重", config.loss_weighting),
        *((("反传损失", "动作 CE＋思考首词（鼓励 ×4，抑制双路径＋负项 ×1）"
            if native_loss_formula(config.prediction_window_ms, config.resolved_supervision_scope) == THINK_LOSS_FORMULA
            else "普通交叉熵（有效监督词元等权）"),)
          if config.action_representation == NATIVE_TEXT_V1 else ()),
        ("训练阶段", TRAINING_MODE_LABELS[config.training_mode]),
        ("启动方式", config.training_operation),
        ("继承已有优化器", config.inherit_optimizer),
        ("目标训练轮数", config.target_epochs),
        ("本次最大步数", config.max_steps),
        ("历史前缀 Token 上限（不含当前观察/预测）" if config.context_budget_kind == HISTORY_PREFIX else
         "旧协议总输入 Token 上限", config.sequence.max_context_tokens),
        ("微批大小", config.sequence.micro_batch_size),
        ("梯度累积步数", config.schedule.gradient_accumulation_steps),
        ("最大常驻层数 R（重算段宽同值）", config.max_resident_layers),
        ("冻结参数与激活边界锁页预算（GiB）", config.pinned_frozen_parameter_gb),
        ("LoRA 秩", config.lora_rank),
        ("学习率", config.learning_rate),
        ("完整保存间隔", _checkpoint_interval_label(config)),
        ("训练指标文件", config.metrics_jsonl),
        ("调试计时", "开启" if config.debug_profile else "关闭"),
        ("计时步数", config.profile_steps),
        ("恢复来源", "模型目录"),
        ("新素材阶段（保留模型和Adam）", config.start_new_data_phase),
    )
    # 标题行标记后续多行配置属于同一次训练启动。
    LOG.info("GUI VLA 训练启动配置")

    # 逐项输出配置，保持键名左对齐方便 CLI 快速检查。
    for key, value in rows:
        LOG.info("  %-24s %s", key + "：", value)

    # 生产训练固定为 LoRA + 非主干常驻参数训练。
    if config.action_representation == NATIVE_TEXT_V1:
        LOG.info("  %-24s %s", "动作表示：", "千问原始分词，输入嵌入与输出词表冻结且不扩表")
        LOG.info("  %-24s %s", "可训练参数：", "主干 LoRA＋视觉适配＋历史编码器与桥接器")
    else:
        LOG.info("  %-24s %s", "常驻可训练参数：", "旧扩词表训练策略")
    LOG.info("  %-24s %s", "LoRA配方：", config.lora_recipe.to_dict())
    LOG.info("  %-24s %s", "优化器状态位置：", "CPU 内存")


def build_arg_parser() -> argparse.ArgumentParser:
    # parser 是整个 CLI 的参数声明入口，main() 只从这里获得可解析参数集合。
    parser = argparse.ArgumentParser(description="GUI VLA training entrypoint")

    # model-path 是唯一模型来源；原生 Qwen 目录表示从 0 开始，项目导出目录表示 resume。
    parser.add_argument("--model-path", type=Path, default=TRAINING_DEFAULTS.model_path)
    parser.add_argument("--action-representation", choices=ACTION_REPRESENTATIONS, help=argparse.SUPPRESS)
    parser.add_argument("--prediction-window-ms", type=int, choices=PREDICTION_WINDOWS_MS,
                        help="密集操作合并范围（毫秒），不是采样周期；原生新训练默认 500，续训继承保存值")
    parser.add_argument("--start-new-data-phase", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--training-operation", choices=("start", "continue"), default="start",
                        help="start: weights from input, empty output required; continue: resume latest verified OUTPUT checkpoint only")
    parser.add_argument("--inherit-optimizer", action=argparse.BooleanOptionalAction, default=TRAINING_DEFAULTS.inherit_optimizer,
                        help="Independently inherit compatible named Adam states from the selected weights source; disable for fresh Adam")

    # output-dir 保存 metrics、锁文件和训练导出的完整模型目录。
    parser.add_argument("--output-dir", type=Path, default=TRAINING_DEFAULTS.output_dir)
    parser.add_argument("--restart-data-phase", action="store_true",
        help="One-shot confirmed Continue: restart current selected samples inside the same output, keeping source weights")
    parser.add_argument("--restart-source-checkpoint", type=Path, default=None)
    parser.add_argument("--restart-source-sha256", default=None)

    # 同一个 R 同时约束冻结层常驻数量与激活重算段宽，不再独立按 GiB 配池。
    parser.add_argument("--max-resident-layers", type=int, default=TRAINING_DEFAULTS.max_resident_layers,
                        help="Maximum resident decoder layers R; checkpoint segment width also equals R")

    # pinned-frozen-parameter-gb 控制冻结主干 CPU 参数尽量 pin 住的预算。
    parser.add_argument("--pinned-frozen-parameter-gb", type=float, default=DEFAULT_PINNED_FROZEN_PARAMETER_GB)

    parser.add_argument("--max-history-prefix-tokens", type=int, default=None,
                        help="Per-sample logical history prefix budget; excludes current observation and prediction")
    parser.add_argument("--max-context-tokens", type=int, default=None,
                        help="Deprecated alias for --max-history-prefix-tokens in NEW commands")

    # max-target-loss-tokens 限制每个样本可贡献 loss 的目标 token 上限。
    parser.add_argument("--max-target-loss-tokens", type=int, default=TRAINING_DEFAULTS.max_target_loss_tokens)

    # micro-batch-size 是 continuous batch 每步取多少 session 样本。
    parser.add_argument("--micro-batch-size", type=int, default=TRAINING_DEFAULTS.micro_batch_size)

    # session-dir 可重复传入，生产训练会把多个 session 合并成顺序 cycler。
    parser.add_argument("--session-dir", dest="session_dirs", type=Path, action="append", default=[])

    parser.add_argument("--train-start-tokens", action=argparse.BooleanOptionalAction, default=None,
                        help="Train fixed assistant/action start tokens (default: inherit a verified checkpoint, "
                             "otherwise enabled); disabling masks their loss but preserves input tokens")
    parser.add_argument("--supervision-scope", choices=SUPERVISION_SCOPES, default=None,
                        help="Native text: include the entire target or train mouse coordinate labels only. "
                             "Excluding fixed starts is a legacy option only.")
    parser.add_argument("--loss-weighting", choices=("uniform", "inverse_frequency"), default=None,
                        help="Effective target-token loss weights (default: inherit a verified checkpoint, "
                             "otherwise uniform); inverse_frequency uses exact full-dataset target counts")
    parser.add_argument("--training-mode", choices=TRAINING_MODES, default=None,
                        help="Train action_only, history_only or joint; omitted inherits a checkpoint, otherwise action_only. "
                             "Mode selection does not decide whether Adam is inherited.")


    # target-epochs 是完整遍历 session 样本的目标轮数。
    parser.add_argument("--target-epochs", type=int, default=TRAINING_DEFAULTS.target_epochs)

    # max-steps 限制本次进程最多执行多少 step，0 表示按 epoch 计划跑完。
    parser.add_argument("--max-steps", type=int, default=TRAINING_DEFAULTS.max_steps)

    # learning-rate 是 resident LoRA/非主干 CPU AdamW 的学习率。
    parser.add_argument("--learning-rate", type=float, default=TRAINING_DEFAULTS.learning_rate)

    # lora-rank 控制注意力主要投影；MLP、专家和输出头由各角色参数独立配置。
    parser.add_argument("--lora-rank", type=int, default=DEFAULT_QWEN36_QKV_LORA_RANK)
    parser.add_argument("--shared-mlp-lora-rank", type=int, default=TRAINING_DEFAULTS.shared_mlp_lora_rank)
    parser.add_argument("--expert-lora-rank", type=int, default=TRAINING_DEFAULTS.expert_lora_rank)
    parser.add_argument("--dense-mlp-lora-rank", type=int, default=TRAINING_DEFAULTS.dense_mlp_lora_rank)
    parser.add_argument("--head-lora-rank", type=int, default=TRAINING_DEFAULTS.head_lora_rank,
                        help="仅旧saved LoRA输出头兼容；fresh冻结旧输出行、全参训练新增输出行，不使用此秩")
    parser.add_argument("--native-vision-checkpointing", action=argparse.BooleanOptionalAction,
                        default=TRAINING_DEFAULTS.native_vision_checkpointing,
                        help="Recompute vision activations and offload checkpoint inputs between phases")

    # gradient-accumulation-steps 控制多少个 micro batch 后执行一次参数更新。
    parser.add_argument("--gradient-accumulation-steps", type=int, default=TRAINING_DEFAULTS.gradient_accumulation_steps)

    saves = parser.add_mutually_exclusive_group()
    saves.add_argument("--full-save-interval-windows", type=int, default=None,
                       help="完整保存间隔（有监督损失的累积窗口），默认24；0只关闭周期保存")
    saves.add_argument("--full-save-interval-steps", type=int, default=None,
                       help="旧微步保存间隔，仅用于显式兼容旧命令")

    # qat-routed-experts 只在显式要求时启用 routed expert QAT 后处理。
    parser.add_argument("--qat-routed-experts", action="store_true")

    # metrics-jsonl 指定 GUI/CLI 读取的 step 指标输出文件。
    parser.add_argument("--metrics-jsonl", type=Path, default=None)

    # debug-profile 开启详细阶段耗时日志。
    parser.add_argument("--debug-profile", action="store_true")

    # profile-steps 限制 profile 输出覆盖的前 N 个 step。
    parser.add_argument("--profile-steps", type=int, default=3)

    # device 决定训练运行在 CUDA 还是 CPU 测试路径。
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--frozen-compute", choices=("mxfp8",), default="mxfp8",
                        help="MXFP8 frozen projections and text attention; native BF16 vision attention.")

    # dry-run 只验证参数和打印配置，不进入训练。
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list-models", action="store_true", help="Show supported architecture profiles without loading weights")

    # 返回完整 parser 给 main 解析 argv。
    return parser


def config_from_args(args: argparse.Namespace) -> TrainingRuntimeConfig:
    if getattr(args, "start_new_data_phase", False):
        raise ValueError("新阶段选项已移除；请直接选择开始/继续及是否继承已有优化器")
    operation = getattr(args, "training_operation", "start")
    restart=bool(getattr(args,"restart_data_phase",False))
    if restart and operation!="continue":
        raise ValueError("--restart-data-phase is only valid with --training-operation continue")
    if operation == "continue":
        selected = find_latest_verified_production_checkpoint(args.output_dir)
        if selected is None:
            raise ValueError("输出目录没有完整且通过校验的检查点；继续训练不会回退到输入模型")
        args = argparse.Namespace(**{**vars(args), "model_path": selected.artifact_dir})
    # model_path 只接受模型/artifact 目录；直接传 manifest 文件会让 resume 语义混乱。
    _validate_model_path_directory_arg(args.model_path)
    history_limit, old_alias = args.max_history_prefix_tokens, args.max_context_tokens
    if history_limit is not None and old_alias is not None and history_limit != old_alias:
        raise ValueError("--max-history-prefix-tokens conflicts with --max-context-tokens")
    if old_alias is not None:
        LOG.warning("--max-context-tokens 已弃用 | 本条新命令按历史前缀预算解释；旧检查点仍按原总长度协议严格验证")
    history_limit = (history_limit if history_limit is not None else old_alias if old_alias is not None
                     else TRAINING_DEFAULTS.max_history_prefix_tokens)

    # schedule 保存训练调度参数，后续 runtime 会基于它派生 resident bucket slot。
    schedule = TrainingScheduleConfig(
        max_resident_layers=args.max_resident_layers,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    if (Path(args.model_path) / "config.json").is_file():
        from dataclasses import replace
        from guipilot.models.backbone import ModelSpec
        spec = ModelSpec.from_model_path(args.model_path)
        schedule = replace(schedule, num_layers=spec.num_layers, layer_types=spec.layer_types)

    # sequence 保存 batch 构造约束，session cycler 会用它控制上下文和 loss token。
    sequence = SequencePackingConfig(
        max_context_tokens=history_limit,
        max_target_loss_tokens=args.max_target_loss_tokens,
        micro_batch_size=args.micro_batch_size,
    )

    # config 聚合 CLI 参数，作为生产训练入口的不可变运行配置。
    artifact = resolve_production_resume_artifact(args.model_path)
    representation = _resolve_training_action_representation(
        args.model_path, artifact, getattr(args, "action_representation", None))
    window_ms = getattr(args, "prediction_window_ms", None)
    if representation == NATIVE_TEXT_V1 and window_ms is None:
        if artifact is not None and operation == "continue" and not restart:
            window_ms = (artifact.training_state.get("sample_contract") or {}).get("prediction_window_ms")
        else:
            window_ms = DEFAULT_PREDICTION_WINDOW_MS
    inherited = bool(args.inherit_optimizer)
    origin_global = (0 if artifact is None else
        int(artifact.training_state.get("optimizer_origin_global_step", 0)) if inherited else artifact.global_step)
    origin_adam = (0 if artifact is None or not inherited else int(artifact.training_state.get("optimizer_origin_step", 0)))
    config = TrainingRuntimeConfig(
        model_path=args.model_path,
        output_dir=args.output_dir,
        device=args.device,
        session_dirs=tuple(args.session_dirs),
        action_representation=representation,
        prediction_window_ms=window_ms,
        train_start_tokens=_resolve_train_start_tokens_arg(args),
        supervision_scope=_resolve_supervision_scope_arg(args),
        loss_weighting=_resolve_loss_weighting_arg(args),
        training_mode=(JOINT if representation == NATIVE_TEXT_V1 and getattr(args, "training_mode", None) is None
                       else _resolve_training_mode_arg(args)),
        training_operation=operation,
        inherit_optimizer=inherited,
        optimizer_origin_global_step=origin_global,
        optimizer_origin_step=origin_adam,
        target_epochs=args.target_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lora_rank=args.lora_rank,
        shared_mlp_lora_rank=args.shared_mlp_lora_rank,
        expert_lora_rank=args.expert_lora_rank,
        dense_mlp_lora_rank=args.dense_mlp_lora_rank,
        head_lora_rank=args.head_lora_rank,
        native_vision_checkpointing=args.native_vision_checkpointing,
        frozen_compute=getattr(args, "frozen_compute", "mxfp8"),
        full_save_interval_steps=(0 if args.full_save_interval_steps is None else args.full_save_interval_steps),
        full_save_interval_windows=(0 if args.full_save_interval_steps is not None else
            TRAINING_DEFAULTS.full_save_interval_windows if args.full_save_interval_windows is None else
            args.full_save_interval_windows),
        qat_routed_experts=bool(args.qat_routed_experts),
        metrics_jsonl=args.metrics_jsonl,
        schedule=schedule,
        sequence=sequence,
        pinned_frozen_parameter_gb=args.pinned_frozen_parameter_gb,
        dry_run=args.dry_run,
        debug_profile=bool(args.debug_profile),
        profile_steps=int(args.profile_steps),
        start_new_data_phase=bool(operation == "start" and artifact is not None),
        restart_data_phase=restart,
        restart_source_checkpoint=getattr(args,"restart_source_checkpoint",None),
        restart_source_sha256=getattr(args,"restart_source_sha256",None),
    )
    if restart:
        config=replace(config,start_new_data_phase=True)

    # validate 做跨字段校验，保证进入训练前配置已经自洽。
    config.validate()
    validate_supervision_scope_transition(config, artifact)
    if config.model_path.resolve() == config.output_dir.resolve():
        raise ValueError("训练输出目录不能与输入模型目录相同")
    validate_training_operation(config)

    # 返回标准化配置给 main 使用。
    return config


def _resolve_training_action_representation(model_path: Path, artifact, requested: str | None = None) -> str:
    """Raw supported Qwen uses its original tokenizer; checkpoints keep their own contract."""
    explicit = None if requested is None else normalize_action_representation(requested)
    if artifact is not None:
        saved = saved_action_representation(artifact.training_state)
        if explicit is not None and explicit != saved:
            raise ValueError("不能把扩词表旧检查点直接切换为原生词表；请使用原始千问权重开始训练")
        return saved
    path = Path(model_path) / "config.json"
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("模型配置必须是 JSON 对象")
        metadata = payload.get("guipilot_training")
        if isinstance(metadata, dict):
            saved = saved_action_representation(metadata)
            if explicit is not None and explicit != saved:
                raise ValueError("模型配置保存的动作表示不匹配，请使用原始千问权重")
            return saved
        if explicit is None:
            text_config = payload.get("text_config", payload)
            native = text_config.get("vocab_size") if isinstance(text_config, dict) else None
            if type(native) is int and native > NATIVE_HISTORY_PAD_ID:
                return NATIVE_TEXT_V1
    return explicit or GUI_TOKENS_V1


def _saved_training_mode(artifact: ProductionCheckpointMetadata) -> str:
    return checkpoint_training_mode(artifact.training_state)


def _resolve_training_mode_arg(args: argparse.Namespace) -> str:
    explicit = getattr(args, "training_mode", None)
    artifact = resolve_production_resume_artifact(args.model_path)
    if artifact is not None:
        saved = _saved_training_mode(artifact)
    else:
        path = Path(args.model_path) / "config.json"
        saved = (resolve_saved_training_mode(json.loads(path.read_text(encoding="utf-8")))
                 if path.is_file() else TRAINING_DEFAULTS.training_mode)
    mode = saved if explicit is None else normalize_training_mode(explicit)
    return mode


def validate_training_mode_transition(config: TrainingRuntimeConfig, artifact) -> None:
    normalize_training_mode(config.training_mode)


def validate_training_operation(config: TrainingRuntimeConfig, *, allow_own_lock: bool = False) -> None:
    output = config.output_dir.resolve()
    if config.training_operation == "continue":
        if config.model_path.resolve().parent != output:
            raise RuntimeError("继续训练只能读取输出目录内最新已验证检查点")
        if config.restart_data_phase:
            _validate_confirmed_restart_source(config)
        return
    if output == config.model_path.resolve() or output.is_relative_to(config.model_path.resolve()):
        raise ValueError("开始训练的输出必须独立于输入模型")
    if output.exists():
        if not output.is_dir():
            raise ValueError("开始训练要求空输出目录")
        for child in output.iterdir():
            lock = (_read_training_lock_payload(child) if allow_own_lock and child.name == "training.lock" else None)
            if lock is not None and lock.get("pid") == os.getpid() and lock.get("kind") == "gui-vla-production-train":
                continue
            raise ValueError("开始训练要求空输出目录；已有训练请使用继续训练")


def _validate_confirmed_restart_source(config: TrainingRuntimeConfig) -> ProductionCheckpointMetadata:
    """Recheck under the output lock; confirmation cannot drift to a newer source."""
    latest=find_latest_verified_production_checkpoint(config.output_dir)
    if (latest is None or config.restart_source_checkpoint is None
            or latest.artifact_dir.resolve()!=config.restart_source_checkpoint.resolve()
            or latest.artifact_dir.resolve()!=config.model_path.resolve()
            or hashlib.sha256(latest.manifest_path.read_bytes()).hexdigest()!=config.restart_source_sha256):
        raise RuntimeError("确认的新阶段来源已改变；请重新选择最新完整检查点并确认，不能自动换用其它模型")
    validate_training_output_run(config.output_dir,resume=latest)
    return latest


def _saved_train_start_tokens(artifact: ProductionCheckpointMetadata) -> bool:
    """Old checkpoints trained all target tokens; malformed new metadata is not a default."""
    value = artifact.training_state.get("train_start_tokens", True)
    if type(value) is not bool:
        raise ValueError("checkpoint train_start_tokens must be a bool")
    phase = artifact.training_state.get("training_phase")
    settings = phase.get("phase_config") if isinstance(phase, dict) else None
    if isinstance(settings, dict) and "train_start_tokens" in settings:
        phase_value = settings["train_start_tokens"]
        if type(phase_value) is not bool or phase_value != value:
            raise ValueError("checkpoint start-token policy disagrees with its training phase")
    return value


def _resolve_train_start_tokens_arg(args: argparse.Namespace) -> bool:
    return train_start_tokens_for_scope(_resolve_supervision_scope_arg(args))


def _resolve_supervision_scope_arg(args: argparse.Namespace) -> str:
    scope = getattr(args, "supervision_scope", None)
    explicit = getattr(args, "train_start_tokens", None)
    if scope is not None:
        resolved = resolve_supervision_scope(scope)
        if explicit is not None and (type(explicit) is not bool or explicit != train_start_tokens_for_scope(resolved)):
            raise ValueError("--supervision-scope conflicts with the explicit legacy start-token flag")
        return resolved
    if explicit is not None:
        if type(explicit) is not bool:
            raise ValueError("train_start_tokens must be a bool")
        return resolve_supervision_scope(train_start_tokens=explicit)
    artifact = resolve_production_resume_artifact(args.model_path)
    return TRAINING_DEFAULTS.supervision_scope if artifact is None else checkpoint_supervision_scope(artifact.training_state)


def validate_supervision_scope_transition(config: TrainingRuntimeConfig, artifact) -> None:
    if _scope_prompt_migration(config, artifact):
        state = artifact.training_state
        if (state.get("sample_identity_kind") != "stable_decision_v1"
                or checkpoint_context_budget_kind(state) != HISTORY_PREFIX
                or not is_sample_cursor_state(state) or state.get("gradient_window_complete") is not True):
            raise ValueError("继续切换坐标专项需要完整的稳定决策样本游标与旧计划验证；旧格式请使用开始训练和新的空输出目录")


def _scope_prompt_migration(config: TrainingRuntimeConfig, artifact) -> bool:
    return bool(config.action_representation == GUI_TOKENS_V1 and artifact is not None and config.training_operation == "continue"
        and not config.start_new_data_phase
        and (checkpoint_supervision_scope(artifact.training_state) == MOUSE_COORDINATES_ONLY)
        != (config.resolved_supervision_scope == MOUSE_COORDINATES_ONLY))


def _saved_loss_weighting(artifact: ProductionCheckpointMetadata) -> str:
    from guipilot.training.production_checkpoint import checkpoint_loss_objective
    return checkpoint_loss_objective(artifact.training_state)[0]


def _resolve_loss_weighting_arg(args: argparse.Namespace) -> str:
    explicit = getattr(args, "loss_weighting", None)
    if explicit is not None:
        if explicit not in ("uniform", "inverse_frequency"):
            raise ValueError("unsupported loss_weighting")
        return explicit
    artifact = resolve_production_resume_artifact(args.model_path)
    return TRAINING_DEFAULTS.loss_weighting if artifact is None else _saved_loss_weighting(artifact)


def _action_protocol_payload(value):
    if value is None:
        return None
    from guipilot.action_protocol import ActionProtocol
    return ActionProtocol.from_dict(value if isinstance(value, dict) else value.to_dict()).to_dict()


def _resolve_training_action_protocol(artifact: ProductionCheckpointMetadata | None, *, start_new_data_phase: bool,
                                      supervision_scope: str | None = None,
                                      prediction_window_ms: int | None = None,
                                      action_representation: str = GUI_TOKENS_V1):
    """Only a fresh/new-input phase opts into current text; strict resume replays its saved text."""
    scope = (checkpoint_supervision_scope(artifact.training_state) if supervision_scope is None and artifact is not None
             else resolve_supervision_scope(supervision_scope))
    if artifact is not None and not start_new_data_phase:
        saved = checkpoint_supervision_scope(artifact.training_state)
        saved_window = (artifact.training_state.get("sample_contract") or {}).get("prediction_window_ms")
        if prediction_window_ms == saved_window and (action_representation == NATIVE_TEXT_V1 or
                (scope == MOUSE_COORDINATES_ONLY) == (saved == MOUSE_COORDINATES_ONLY)):
            return checkpoint_action_protocol(artifact.training_state)
    from guipilot.action_protocol import build_action_protocol
    if prediction_window_ms is not None:
        from guipilot.action_protocol import build_window_action_protocol
        return build_window_action_protocol(prediction_window_ms)
    if action_representation == NATIVE_TEXT_V1:
        return build_action_protocol(action_representation=action_representation)
    return (build_action_protocol(supervision_scope=scope) if scope == MOUSE_COORDINATES_ONLY
            else build_action_protocol())


def _validate_data_action_protocol(artifact, *, build_config, cycler, new_data_phase=False,
                                   allow_scope_transition=False):
    configured = _action_protocol_payload(getattr(build_config, "action_protocol", None))
    actual = _action_protocol_payload(getattr(cycler, "action_protocol", configured))
    if actual != configured:
        raise RuntimeError("configured action protocol does not match the actual data cycler")
    if artifact is not None and not new_data_phase:
        saved = checkpoint_action_protocol(artifact.training_state)
        if actual != (None if saved is None else saved.to_dict()):
            scope = resolve_supervision_scope(getattr(build_config, "supervision_scope", None),
                train_start_tokens=build_config.train_start_tokens)
            if (not allow_scope_transition
                    or (checkpoint_supervision_scope(artifact.training_state) == MOUSE_COORDINATES_ONLY)
                    == (scope == MOUSE_COORDINATES_ONLY)):
                raise RuntimeError("继续训练不能任意改变保存的操作协议；请用开始训练或通过坐标专项的完整旧计划迁移验证")
    return actual


def _cycler_loss_objective(cycler: Any, config: TrainingRuntimeConfig) -> dict[str, Any] | None:
    """Only a profile built from this cycler's complete effective labels may be saved."""
    from guipilot.training.production_checkpoint import checkpoint_loss_objective
    if getattr(cycler, "training_mode", config.training_mode) != config.training_mode:
        raise RuntimeError("configured training_mode does not match the actual data cycler")
    if getattr(cycler, "loss_weighting", "uniform") != config.loss_weighting:
        raise RuntimeError("configured loss weighting does not match the actual data cycler")
    if getattr(cycler, "supervision_scope", config.resolved_supervision_scope) != config.resolved_supervision_scope:
        raise RuntimeError("configured supervision_scope does not match the actual data cycler")
    policy = getattr(cycler, "token_loss_policy", None)
    objective = None if policy is None else policy.to_dict()
    kind, objective = checkpoint_loss_objective({
        "loss_weighting": config.loss_weighting, "loss_objective": objective,
        "train_start_tokens": config.train_start_tokens,
        "supervision_scope": config.resolved_supervision_scope,
        **({"ordered_data_fingerprint": cycler.ordered_data_fingerprint}
           if hasattr(cycler, "ordered_data_fingerprint") else {}),
    })
    assert kind == config.loss_weighting
    return objective


def _validate_resume_loss_objective(artifact: ProductionCheckpointMetadata | None, *,
                                    cycler: Any, config: TrainingRuntimeConfig) -> dict[str, Any] | None:
    from guipilot.training.production_checkpoint import checkpoint_loss_objective
    _validate_continue_sample_identity(artifact,cycler=cycler,config=config)
    current = _cycler_loss_objective(cycler, config)
    if artifact is None:
        return current
    saved_kind, saved = checkpoint_loss_objective(artifact.training_state)
    # Changing the explicit kind/mask is a new loss phase, not a dataset reset.
    # Identical kind/mask must never silently replace an existing target table.
    if (saved_kind == config.loss_weighting
            and _saved_train_start_tokens(artifact) == config.train_start_tokens
            and checkpoint_supervision_scope(artifact.training_state) == config.resolved_supervision_scope
            and saved != current):
        raise RuntimeError("checkpoint loss_objective does not match the complete effective-label frequency table")
    return current


def _validate_continue_sample_identity(artifact, *, cycler, config) -> None:
    """Physical identity has priority over changed inverse-frequency counts, never over malformed inputs."""
    if (artifact is None or config.training_operation!="continue" or config.start_new_data_phase
            or artifact.training_state.get("sample_identity_kind")!="stable_decision_v1"
            or getattr(cycler,"sample_identity_kind",None)!="stable_decision_v1"):
        return
    if not getattr(cycler,"has_ordered_data_provenance",False):
        raise RuntimeError("Continue requires complete ordered physical-data provenance")
    state=artifact.training_state
    if (state.get("lora_recipe")!=config.lora_recipe.to_dict() or state.get("lora_rank")!=config.lora_rank):
        raise RuntimeError("Continue cannot change the source model's LoRA structure")
    values=dict(sample_fingerprint=cycler.sample_fingerprint,epoch_sample_count=cycler.epoch_sample_count,
                dataset_fingerprint=cycler.dataset_fingerprint)
    mismatches={key:dict(saved=state.get(key),current=value) for key,value in values.items() if state.get(key)!=value}
    if not mismatches:
        return
    for name,pair in mismatches.items():
        if name=="epoch_sample_count":
            valid=all(type(item) is int and item>0 for item in pair.values())
        else:
            valid=all(isinstance(item,str) and len(item)==64 and all(c in '0123456789abcdef' for c in item)
                      for item in pair.values())
        if not valid:
            raise RuntimeError("Continue dataset identity metadata is malformed or missing")
    raise ContinueDatasetMismatch(source_checkpoint=artifact.artifact_dir,
        source_manifest_sha256=hashlib.sha256(artifact.manifest_path.read_bytes()).hexdigest(),mismatches=mismatches)


def _validate_model_path_directory_arg(path: str | Path) -> None:
    # resolved 是 CLI 传入的原生 Qwen 模型目录或项目导出的生产 artifact 目录。
    resolved = Path(path)

    # 生产训练只接受目录参数，不接受 guipilot_production_manifest.json 文件本身。
    if resolved.name == "guipilot_production_manifest.json" or (resolved.exists() and not resolved.is_dir()):
        raise ValueError("model-path must be a model or production artifact directory")
    receipt = resolved / "guipilot_download_receipt.json"
    if receipt.is_file() and json.loads(receipt.read_text(encoding="utf-8")).get("status") != "complete":
        raise ValueError("模型下载尚未完成，请等待下载校验完成后再训练")


def main(argv: list[str] | None = None) -> int:
    os.environ.update(runtime_cache_environment())
    # build_arg_parser 声明 CLI 支持的全部训练参数。
    parser = build_arg_parser()

    # parse_args 将外部 argv 或真实命令行转换为 Namespace。
    args = parser.parse_args(argv)
    if args.list_models:
        from guipilot.models.backbone import SUPPORTED_MODEL_PROFILES
        print(json.dumps(SUPPORTED_MODEL_PROFILES, ensure_ascii=False, indent=2))
        return 0

    # config_from_args 校验参数并构造训练运行配置。
    config = config_from_args(args)

    # 日志配置必须在输出启动配置前完成，确保 GUI/CLI 都能看到统一格式。
    _configure_training_logging(debug=config.debug_profile)

    # 打印启动摘要，便于人工确认本次训练参数。
    _log_training_start_config(config)

    # dry-run 只验证参数和日志输出，不继续构建模型或数据集。
    if config.dry_run:
        return 0

    source = resolve_production_resume_artifact(config.model_path)
    validate_training_mode_transition(config, source)
    if config.start_new_data_phase:
        # Reject source/output overlap before creating even a lock directory.
        validate_new_data_phase_start(config, source)
    elif source is not None:
        validate_current_training_sample_contract(source)

    # 提前解析设备，尽早暴露非法 device 参数。
    _resolve_device(config.device)

    # 同一个 output_dir 同时只允许一个训练进程写 checkpoint/metrics。
    try:
        with _production_training_output_lock(config.output_dir), _training_source_locks(config.session_dirs):
            return run_qwen_production_session_train_locked(config)
    except TrainingOutputBusy as error:
        LOG.error("%s", error)
        return 1
    except ContinueDatasetMismatch as error:
        request=training_request_fingerprint(list(sys.argv[1:] if argv is None else argv))
        print(error.marker_line(output_dir=config.output_dir,supervision_scope=config.resolved_supervision_scope,
                                request_sha256=request),file=sys.stderr,flush=True)
        LOG.error("%s",error)
        return 2


@contextlib.contextmanager
def _training_source_locks(session_dirs: tuple[Path, ...]) -> Iterator[None]:
    """Keep the source immutable for metadata loading AND later lazy image reads."""
    from guipilot.capture import recording_output_lock
    roots = sorted({Path(path).resolve() for path in session_dirs}, key=str)
    with contextlib.ExitStack() as stack:
        for root in roots:
            if not root.is_dir():
                raise FileNotFoundError(f"录制素材目录不存在：{root}")
            stack.enter_context(recording_output_lock(root, kind="guipilot-training-source"))
        yield


@contextlib.contextmanager
def _production_training_output_lock(output_dir: str | Path) -> Iterator[Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "training.lock"
    # 系统锁覆盖整个“检查旧锁 → 写新锁 → 训练 → 清理”过程。不能让两个
    # 继续训练的进程都读到同一份过期 PID，然后后到者删掉先到者的新锁。
    with output_writer_guard(root):
        if lock_path.is_symlink():
            raise RuntimeError(f"训练锁不能是符号链接：{lock_path}")
        if lock_path.exists():
            existing = _read_training_lock_payload(lock_path)
            pid = existing.get("pid") if existing else None
            if type(pid) is not int or not 0 < pid <= 0xffffffff:
                raise TrainingOutputBusy(f"训练锁记录不完整，无法确认原进程已退出：{lock_path}")
            if _process_exists(pid):
                raise TrainingOutputBusy(
                    f"训练输出目录正在使用 (already locked by pid {pid})，"
                    f"请等待原训练进程退出：{lock_path}"
                )
            LOG.info("原训练进程 PID %d 已退出，接管遗留训练锁：%s", pid, lock_path)
            lock_path.unlink()

        payload = {"pid": os.getpid(), "started_at": time.time(), "kind": "gui-vla-production-train"}
        with lock_path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        try:
            yield lock_path
        finally:
            if _read_training_lock_payload(lock_path) == payload:
                with contextlib.suppress(FileNotFoundError):
                    lock_path.unlink()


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
    if os.name == "nt":
        import _winapi

        # 进程已退出但 GUI 等仍持有句柄时，OpenProcess 仍可能成功。
        # 只请求等待权限，零超时检查进程是否已经终止（退出码 259 也不例外）。
        try:
            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
        except OSError as error:
            # 仅 ERROR_INVALID_PARAMETER 表示 PID 不存在；权限不足时不能抢锁。
            if error.winerror == 87:
                return False
            raise TrainingOutputBusy(f"无法确认训练进程 PID {pid} 已退出，已保留原锁：{error}") from error
        try:
            return _winapi.WaitForSingleObject(handle, 0) != _winapi.WAIT_OBJECT_0
        finally:
            _winapi.CloseHandle(handle)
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


def validate_new_data_phase_start(
        config: TrainingRuntimeConfig, artifact: ProductionCheckpointMetadata | None,
) -> tuple[dict[str, Any], str]:
    """Check an explicit transition before any data/model load; never loosen resume."""
    if not config.start_new_data_phase or config.context_budget_kind != HISTORY_PREFIX:
        raise RuntimeError("new data phase requires an explicit history-prefix start")
    if artifact is None:
        raise RuntimeError("继承训练来源必须是完整已验证模型；原始基座直接开始全新训练")
    validate_training_mode_transition(config, artifact)
    if artifact.artifact_dir.resolve() != config.model_path.resolve():
        raise RuntimeError("new data phase source does not match model-path")
    state = artifact.training_state
    _validate_resume_optimizer_boundary(artifact)
    if (checkpoint_context_budget_kind(state) != HISTORY_PREFIX or not is_sample_cursor_state(state)
            or state.get("gradient_window_complete") is not True or artifact.global_step <= 0):
        raise RuntimeError("new data phase requires current sample progress and a complete gradient window")
    sample_progress_from_state(state, completed_epochs=artifact.completed_epochs, global_step=artifact.global_step)
    if (type(state.get("lora_rank")) is not int or state["lora_rank"] != config.lora_rank
            or state.get("lora_recipe") != config.lora_recipe.to_dict()):
        raise RuntimeError("new data phase cannot change the source model's LoRA ranks/structure")
    model_config = json.loads((artifact.artifact_dir / "config.json").read_text(encoding="utf-8"))
    layout = model_config.get("guipilot_training") if isinstance(model_config, dict) else None
    if (not isinstance(layout, dict) or type(layout.get("version")) is not int or layout["version"] != 1
            or layout.get("lora_recipe") != config.lora_recipe.to_dict()):
        raise RuntimeError("new data phase requires the checkpoint's matching full model-layout declaration")

    output = config.output_dir.resolve()
    source = artifact.artifact_dir.resolve()
    if config.restart_data_phase:
        confirmed=_validate_confirmed_restart_source(config)
        if confirmed.artifact_dir.resolve()!=source:
            raise RuntimeError("confirmed stage source does not match the loaded weights")
    elif output.is_relative_to(source) or source.is_relative_to(output):
        raise RuntimeError("new data phase output must not overlap its source checkpoint or its ancestors")
    for session in config.session_dirs:
        session = Path(session).resolve()
        if output.is_relative_to(session) or session.is_relative_to(output):
            raise RuntimeError("new data phase output must be independent of recording material")
    if output.exists() and not config.restart_data_phase:
        if not output.is_dir():
            raise RuntimeError("new data phase requires a fresh empty output directory")
        for child in output.iterdir():
            lock = _read_training_lock_payload(child) if child.name == "training.lock" and child.is_file() else None
            if (lock is not None and type(lock.get("pid")) is int and lock["pid"] == os.getpid()
                    and lock.get("kind") == "gui-vla-production-train"):
                continue
            raise RuntimeError("new data phase requires a fresh empty output directory; existing files are not reused")
    metrics = (config.metrics_jsonl or output / "qwen-production-session-metrics.jsonl").resolve()
    if config.restart_data_phase:
        if metrics!=(output / "qwen-production-session-metrics.jsonl").resolve():
            raise RuntimeError("同目录新阶段必须沿用默认指标文件，未提交日志将先隔离而非覆盖历史")
    elif not metrics.is_relative_to(output) or metrics == output or metrics.exists():
        raise RuntimeError("new data phase metrics must be a new file inside its independent output directory")

    raw = artifact.manifest_path.read_bytes()
    payload = json.loads(raw)
    if (not isinstance(payload, dict) or payload.get("training_state") != state
            or payload.get("global_step") != artifact.global_step
            or payload.get("completed_epochs") != artifact.completed_epochs
            or payload.get("artifact_type") != artifact.artifact_type
            or payload.get("verified") is not True or payload.get("full_weight_coverage") is not True):
        raise RuntimeError("new data phase source manifest changed after verification")
    return payload, hashlib.sha256(raw).hexdigest()


def prepare_new_data_phase_progress(
        artifact: ProductionCheckpointMetadata, *, config: TrainingRuntimeConfig,
        cycler: Any, build_config: SessionTrainingBuildConfig,
        training_run_id: str, data_phase_id: str,
) -> tuple[PreparedContextResume, tuple[dict[str, Any], ...]]:
    """Bind actual destination data to a new local cursor, retaining the lifetime axis."""
    source, source_hash = validate_new_data_phase_start(config, artifact)
    if (config.context_budget_kind != HISTORY_PREFIX or cycler.context_budget_kind != HISTORY_PREFIX
            or not cycler.has_ordered_data_provenance
            or cycler.max_history_prefix_tokens != config.max_history_prefix_tokens
            or build_config.max_history_prefix_tokens != config.max_history_prefix_tokens
            or build_config.context_budget_kind != HISTORY_PREFIX):
        raise RuntimeError("new data phase requires a validated history-prefix input plan and raw-data provenance")
    if (build_config.train_start_tokens != config.train_start_tokens
            or getattr(cycler, "train_start_tokens", config.train_start_tokens) != config.train_start_tokens):
        raise RuntimeError("configured start-token loss policy does not match the new data cycler")
    if resolve_supervision_scope(getattr(build_config, "supervision_scope", None),
            train_start_tokens=build_config.train_start_tokens) != config.resolved_supervision_scope:
        raise RuntimeError("configured supervision_scope does not match the data build config")
    if getattr(build_config, "loss_weighting", "uniform") != config.loss_weighting:
        raise RuntimeError("configured loss weighting does not match the new data build config")
    _cycler_loss_objective(cycler, config)
    _validate_data_action_protocol(artifact, build_config=build_config, cycler=cycler, new_data_phase=True)
    validate_sample_contract(getattr(cycler, "sample_contract", current_sample_contract(config.training_mode)),
                             training_mode=config.training_mode)
    receipt = build_data_phase_receipt(source, source_manifest_sha256=source_hash,
        target_training_run_id=training_run_id, target_phase_id=data_phase_id,
        target_sample_fingerprint=cycler.sample_fingerprint,
        target_ordered_data_fingerprint=cycler.ordered_data_fingerprint,
        target_input_plan_fingerprint=cycler.input_plan_fingerprint,
        target_epoch_sample_count=cycler.epoch_sample_count,
        target_dataset_fingerprint=cycler.dataset_fingerprint,
        target_training_mode=config.training_mode,
        inherit_optimizer=config.inherit_optimizer,
        **_same_output_restart_receipt_arguments(config,artifact))
    receipts = (*validate_data_phase_receipts(artifact.training_state,
        global_step=artifact.global_step, completed_epochs=artifact.completed_epochs), receipt)
    progress = SampleProgress(cycler.sample_fingerprint, 0, cycler.epoch_sample_count,
                              artifact.global_step, 0, artifact.global_step)
    cycler.seek_sample_cursor(0)
    prepared = PreparedContextResume(progress, (), (), cycler.ordered_data_fingerprint,
                                    cycler.input_plan_fingerprint, config.max_history_prefix_tokens)
    return prepared, receipts


def _same_output_restart_receipt_arguments(config,artifact) -> dict[str, Any]:
    if not config.restart_data_phase:
        return {}
    from guipilot.training.data_phase import normalize_checkpoint_dataset_label
    from guipilot.training.production_checkpoint import build_same_output_data_phase_proof
    label="+".join(Path(path).name for path in config.session_dirs) or "samples"
    return dict(same_output_restart_proof=build_same_output_data_phase_proof(artifact,output_dir=config.output_dir),
        target_checkpoint_dataset_label=normalize_checkpoint_dataset_label(label))


def _same_output_stage_fields(receipts, *, global_step: int, origin: int) -> dict[str, Any]:
    terminal=receipts[-1].get("target",{}) if receipts else {}
    if terminal.get("same_output_data_phase") is not True:
        return {}
    from guipilot.training.data_phase import normalize_checkpoint_dataset_label
    label=terminal.get("checkpoint_dataset_label")
    if normalize_checkpoint_dataset_label(label)!=label or global_step<origin:
        raise ValueError("same-output stage has invalid display/checkpoint coordinates")
    return dict(same_output_data_phase=True,checkpoint_dataset_label=label,phase_step=global_step-origin)


def run_qwen_production_session_train_locked(config: TrainingRuntimeConfig) -> int:
    # BF16 保留为模型激活和梯度类型；文本全注意力的 K/V 单独打包成 FP8。
    dtype = torch.bfloat16

    # profile_start 记录启动到训练结束的总耗时起点。
    profile_start = time.perf_counter()
  
    # stage_start 记录当前启动阶段的耗时起点。
    stage_start = profile_start

    # profile_enabled 决定是否输出启动阶段耗时。
    profile_enabled = config.debug_profile

    # resume_artifact 若存在，说明 model_path 目录包含项目训练状态。
    resume_artifact = resolve_production_resume_artifact(config.model_path)
    validate_training_operation(config, allow_own_lock=True)
    validate_training_mode_transition(config, resume_artifact)
    if config.model_path.resolve() == config.output_dir.resolve():
        raise RuntimeError("训练输出目录不能与输入模型目录相同")
    if config.start_new_data_phase:
        validate_new_data_phase_start(config, resume_artifact)
    else:
        if resume_artifact is not None:
            validate_current_training_sample_contract(resume_artifact)
        validate_training_output_run(config.output_dir, resume=resume_artifact)
    training_run_id = (
        str(resume_artifact.training_state.get("training_run_id") or uuid.uuid4().hex)
        if resume_artifact is not None and not config.start_new_data_phase else uuid.uuid4().hex
    )
    data_phase_id = (uuid.uuid4().hex if config.start_new_data_phase else
                     None if resume_artifact is None else resume_artifact.training_state.get("data_phase_id"))
    data_phase_receipts = (() if resume_artifact is None else validate_data_phase_receipts(
        resume_artifact.training_state, global_step=resume_artifact.global_step,
        completed_epochs=resume_artifact.completed_epochs))

    # debug profile 开启时直接输出训练状态识别耗时。
    if profile_enabled:
        LOG.debug("训练计时 | 阶段：识别恢复状态 | 耗时：%.3f 秒", time.perf_counter() - stage_start)

    # 重置阶段计时，后续统计 tokenizer 和 dataset 构造。
    stage_start = time.perf_counter()

    # tokenizer 用于 session 文本/action token 构造以及保存 artifact metadata。
    native_data_options = ({"action_representation": NATIVE_TEXT_V1}
                           if config.action_representation == NATIVE_TEXT_V1 else {})
    tokenizer = load_qwen_tokenizer_for_gui(config.model_path, **native_data_options)
    action_protocol = _resolve_training_action_protocol(resume_artifact,
        start_new_data_phase=config.start_new_data_phase, supervision_scope=config.resolved_supervision_scope,
        prediction_window_ms=config.prediction_window_ms,
        action_representation=config.action_representation)

    # build_config 控制 session 样本构造的最大上下文和监督策略。
    budget_argument = ({"max_history_prefix_tokens": config.max_history_prefix_tokens}
                       if config.context_budget_kind == HISTORY_PREFIX else
                       {"max_context_tokens": config.sequence.max_context_tokens})
    build_config = SessionTrainingBuildConfig(
        **budget_argument, context_budget_kind=config.context_budget_kind,
        train_start_tokens=config.train_start_tokens, loss_weighting=config.loss_weighting,
        supervision_scope=config.resolved_supervision_scope,
        training_mode=config.training_mode,
        action_protocol=action_protocol, prediction_window_ms=config.prediction_window_ms, **native_data_options)

    # cycler 是 text_pair_cycler 的实际对象，按顺序从 session 样本生成训练 batch。
    cycler = build_session_training_cycler(
        config.session_dirs,
        tokenizer=tokenizer,
        config=build_config,
        limit=None,
        micro_batch_size=config.sequence.micro_batch_size,
    )
    loss_objective = (_cycler_loss_objective(cycler, config) if config.start_new_data_phase else
                      _validate_resume_loss_objective(resume_artifact, cycler=cycler, config=config))
    _validate_data_action_protocol(resume_artifact, build_config=build_config, cycler=cycler,
                                  new_data_phase=config.start_new_data_phase,
                                  allow_scope_transition=_scope_prompt_migration(config, resume_artifact))
    LOG.info("操作协议提示 | 模式：%s | 校验：%s",
             "历史原样" if action_protocol is None else "冻结共享协议",
             None if action_protocol is None else action_protocol.to_dict()["checksum"])
    if loss_objective is not None:
        reference = loss_objective["reference"]
        LOG.info("目标损失 | 严格逆频率 | 有效标签：%d | 不同词元：%d | 参考频数：%d/%d | 权重表校验：%s",
                 reference["numerator"], reference["denominator"],
                 reference["numerator"], reference["denominator"], loss_objective["checksum"])

    # debug profile 开启时直接输出数据 cycler 构造耗时，便于区分启动慢还是训练慢。
    if profile_enabled:
        LOG.debug("训练计时 | 阶段：构建训练数据 | 耗时：%.3f 秒", time.perf_counter() - stage_start)

    # metrics_path 是 GUI/CLI 读取训练过程指标的 JSONL 文件。
    metrics_path = config.metrics_jsonl or config.output_dir / "qwen-production-session-metrics.jsonl"

    # epoch_steps 来自 compact/session 分段后的真实 batch 计划，短 batch 也各占一个 step。
    epoch_steps = cycler.epoch_step_count
    model_context = (validate_planned_model_context(model_path=config.model_path, samples=cycler.samples)
                     if config.context_budget_kind == HISTORY_PREFIX and hasattr(cycler, "max_logical_input_tokens") else {})

    sample_progress = None
    prepared_context = None
    legacy_receipts: tuple[dict[str, Any], ...] = ()
    sample_coordinates = hasattr(cycler, "sample_fingerprint")
    if sample_coordinates:
        if config.start_new_data_phase:
            prepared_context, data_phase_receipts = prepare_new_data_phase_progress(
                resume_artifact, config=config, cycler=cycler, build_config=build_config,
                training_run_id=training_run_id, data_phase_id=data_phase_id)
            sample_progress = prepared_context.progress
            if config.restart_data_phase:
                LOG.info("开始同目录新阶段 | 保留全部模型权重 | Adam：%s | 阶段步数：0 | 样本游标：0 | 新素材样本：%d",
                         "继承兼容状态" if config.inherit_optimizer else "全新Adam（独立选项）",
                         sample_progress.epoch_sample_count)
            else:
                LOG.info("新阶段 | 保留全部模型权重 | Adam：%s | 来源微步：%d | 新素材样本：%d | 新游标：0 | 阶段：%s",
                         "继承兼容状态" if config.inherit_optimizer else "全新Adam（独立选项）",
                         sample_progress.global_step, sample_progress.epoch_sample_count, data_phase_id)
        elif config.context_budget_kind == HISTORY_PREFIX:
            prepared_context = prepare_production_context_progress(
                resume_artifact, config=config, cycler=cycler, tokenizer=tokenizer, build_config=build_config)
            sample_progress, legacy_receipts = prepared_context.progress, prepared_context.legacy_receipts
        else:
            sample_progress, legacy_receipts = prepare_production_resume_progress(
                resume_artifact, config=config, cycler=cycler, tokenizer=tokenizer, build_config=build_config)
    else:
        if config.start_new_data_phase:
            raise RuntimeError("new data phase requires session sample-cursor progress")
        # Generic non-session adapters retain their original coordinate contract.
        validate_production_resume_training_state(
            resume_artifact, dataset_fingerprint=cycler.dataset_fingerprint,
            epoch_steps=epoch_steps, config=replace(config, context_budget_kind=TOTAL_CONTEXT),
        )

    # Restoring a sample cursor can have selected a different epoch plan.
    epoch_steps = cycler.epoch_step_count
    # 汇总训练数据口径和规模，避免三个机器字段分散刷屏。
    LOG.info(
        "训练数据准备完成 | 样本方案：%s | 样本数：%d | 每轮步数：%d",
        "绝对坐标 [x,y] + 键鼠短码 / 子任务记忆" if config.prediction_window_ms else "关键决策帧 / 操作后保持",
        len(cycler.samples),
        epoch_steps,
    )

    # 从已验证 artifact 读取已完成 epoch 和当前 epoch 内真实 batch step；原生目录返回 (0, 0)。
    completed_epochs, resume_epoch_step = (
        (sample_progress.completed_epochs, sample_progress.current_epoch_step) if sample_progress is not None
        else resume_epoch_position_from_artifact(resume_artifact)
    )

    # resume 位置按真实 batch step 定位，不能用 step * micro_batch_size 推导样本下标。
    if sample_progress is None:
        cycler.seek_epoch_step(resume_epoch_step)

    # planned_steps 是从当前 resume 位置到目标 epoch 还需要执行的 step 数。
    planned_steps = (cycler.remaining_batch_count(config.target_epochs) if sample_progress is not None else
                     max(0, (config.target_epochs - completed_epochs) * epoch_steps - resume_epoch_step))

    # target_steps 是 GUI progress 使用的目标总 step 数。
    resume_global_step = 0 if resume_artifact is None else int(resume_artifact.global_step)
    target_steps = (resume_global_step + planned_steps if sample_progress is not None else
                    epoch_steps * config.target_epochs)
    phase = (build_training_phase(None if config.start_new_data_phase else resume_artifact,
                                 config=config, progress=sample_progress, loss_objective=loss_objective,
                                 action_protocol=action_protocol)
             if sample_progress is not None else None)
    if phase is not None:
        phase.update(model_context)
        if sample_progress.dataset_start_global_step:
            phase.update(data_phase_id=data_phase_id, dataset_start_global_step=sample_progress.dataset_start_global_step)
        display=_same_output_stage_fields(data_phase_receipts,global_step=sample_progress.global_step,
                                          origin=sample_progress.dataset_start_global_step)
        if display:
            phase.update({key:display[key] for key in ("same_output_data_phase","checkpoint_dataset_label")})
    if sample_progress is not None:
        LOG.info("恢复样本坐标 | %s：%d | 累计样本：%d | 每轮样本：%d | 阶段：%s | B：%d | G：%d",
                 "阶段步数" if phase.get("checkpoint_dataset_label") else "累计微步",
                 sample_progress.stage_microsteps if phase.get("checkpoint_dataset_label") else sample_progress.global_step,
                 sample_progress.sample_cursor, sample_progress.epoch_sample_count,
                 phase["phase_id"], config.sequence.micro_batch_size, config.schedule.gradient_accumulation_steps)

    # total_steps 是本次进程实际执行步数，受 max_steps 和剩余计划共同限制。
    total_steps = min(config.max_steps, planned_steps) if config.max_steps > 0 else planned_steps
    step_limit = total_steps
    if total_steps and getattr(cycler, "_epoch_source", None) is not None:
        # Compact boundaries move with sampled observations. The loop stops
        # by *real decisions*, never by extrapolating the first epoch's steps.
        cycler.stop_sample_cursor = config.target_epochs * cycler.epoch_sample_count
        step_limit = cycler.stop_sample_cursor - cycler.sample_cursor
        if config.max_steps > 0:
            step_limit = min(config.max_steps, step_limit)

    if resume_artifact is not None and resume_epoch_step > 0:
        LOG.info(
            "恢复训练 | KV 前缀将按当前参数重新计算 | 当前轮内步数：%d",
            resume_epoch_step,
        )
    # saved_artifacts 收集本次进程保存出的 checkpoint metadata。
    saved_artifacts: list[ProductionCheckpointMetadata] = []
    intent_memory = getattr(cycler.samples, "memory", None)
    if intent_memory is not None and resume_artifact is not None and not config.start_new_data_phase:
        saved_memory = resume_artifact.training_state.get("intent_memory")
        if saved_memory is not None:
            resume_epoch, resume_index = divmod(cycler.sample_cursor, len(cycler.samples))
            request = cycler.samples[resume_index].intent_request
            if request is not None and isinstance(saved_memory, dict) and saved_memory.get("epoch") == resume_epoch:
                intent_memory.restore(saved_memory, request=request, logger=LOG)
            elif request is not None:
                LOG.info("当前轮次没有匹配的历史摘要，将按需重新生成")

    def on_fixed_step_complete(
            epoch: int,
            epoch_step: int,
            global_step: int,
            backbone_store: CpuMasterParameterStore,
            frozen_passthrough_store: CpuMasterParameterStore | None,
            resident_store: CpuMasterParameterStore,
            resident_optimizer: CpuResidentOptimizer,
    ) -> None:
        # 保存开始日志让 CLI 能看到 checkpoint 阶段已经启动。
        LOG.info(
            "开始保存完整训练检查点 | 轮次：%d | 轮内步数：%d | %s：%d | 类型：%s | "
            "[qwen_production_fixed_step_artifact=started,epoch:%d,epoch_step:%d,step:%d,type:%s]",
            epoch,
            epoch_step,
            "阶段步数" if phase and phase.get("checkpoint_dataset_label") else "全局步数",
            global_step-sample_progress.dataset_start_global_step if phase and phase.get("checkpoint_dataset_label") else global_step,
            FULL_STEP_CHECKPOINT,
            epoch,
            epoch_step,
            global_step,
            FULL_STEP_CHECKPOINT,
        )
        # 直接从现有主干/resident CPU store 流式写出完整模型和 CPU AdamW moment。
        metadata = save_production_session_artifact(
            output_dir=config.output_dir,
            artifact_type=FULL_STEP_CHECKPOINT,
            completed_epochs=epoch,
            current_epoch_step=epoch_step,
            global_step=global_step,
            epoch_steps=cycler.epoch_step_count,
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
            training_run_id=training_run_id,
            loss_objective=loss_objective,
            action_protocol=action_protocol,
            sample_identity_kind=getattr(cycler, "sample_identity_kind", None),
            **({"intent_memory": intent_memory.checkpoint()} if intent_memory is not None else {}),
            **({"sample_progress": SampleProgress(
                    cycler.sample_fingerprint, cycler.sample_cursor, cycler.epoch_sample_count, global_step, epoch_step,
                    sample_progress.dataset_start_global_step),
                "legacy_resume_receipts": legacy_receipts, "training_phase": phase,
                "data_phase_id": data_phase_id, "data_phase_receipts": data_phase_receipts}
               if sample_progress is not None else {}),
            **({"context_resume": prepared_context} if prepared_context is not None else {}),
        )
        # 保存 metadata 到列表，训练结束日志会汇总本进程生成的 artifact。
        saved_artifacts.append(metadata)
        # 保存完成日志包含路径和校验状态，便于人工确认 checkpoint 可用。
        LOG.info(
            "完整训练检查点保存完成 | 轮次：%d | 轮内步数：%d | %s：%d | "
            "路径：%s | 校验：%s | "
            "[qwen_production_fixed_step_artifact=finished,epoch:%d,epoch_step:%d,step:%d,"
            "type:%s,path:%s,verified:%s]",
            epoch,
            epoch_step,
            "阶段步数" if phase and phase.get("checkpoint_dataset_label") else "全局步数",
            global_step-sample_progress.dataset_start_global_step if phase and phase.get("checkpoint_dataset_label") else global_step,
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
            prune_previous_verified_step_checkpoints(
                config.output_dir, keep=metadata,
                protected_artifact_dirs=(() if resume_artifact is None else (resume_artifact.artifact_dir,)),
            )

    # total_steps<=0 表示目标 epoch 已完成或 max_steps/planned_steps 没有剩余训练。
    if total_steps <= 0:
        # 汇总当前数据来源和样本规模，说明本次空运行对应的数据集。
        LOG.info(
            "训练数据 | 会话目录：%s | 样本方案：关键决策帧 / 操作后保持 | 样本数：%d | 每轮步数：%d",
            [str(path) for path in config.session_dirs],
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
            "训练计划 | 目标轮数：%d | 本次步数：0 | 保存间隔：%s | LoRA 秩：%d | "
            "缓存：CPU底稿/GPU按层双大池 | [qwen_production_target_epochs=%d]",
            config.target_epochs,
            _checkpoint_interval_label(config),
            config.lora_rank,
            config.target_epochs,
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

    # 只有同输出 verified resume 且所有 run/dataset/plan 校验成功后，才裁去
    # 断电后尚未进入检查点的默认指标尾部。GUI 也会显式传默认路径，
    # 因而由 helper 按 resolved canonical 路径判断，不按是否传参判断。
    recovery = recover_canonical_training_metrics(
        output_dir=config.output_dir, metrics_path=metrics_path, resume=resume_artifact,
    )
    if recovery is not None:
        LOG.warning(
            "恢复训练指标 | 检查点步数：%d | 保留记录：%d | 隔离未提交记录：%d | "
            "末端半行：%s | 补换行：%s | 原始尾部诊断：%s",
            recovery.checkpoint_step, recovery.retained_records, recovery.trimmed_records,
            recovery.partial_tail, recovery.newline_added, recovery.diagnostic_path,
        )

    # 训练阶段计时从真正进入 schedule 前开始。
    stage_start = time.perf_counter()

    # train_qwen_lora_resident_schedule 是实际生产训练入口，cycler 在这里作为 text_pair_cycler 传入。
    result = train_qwen_lora_resident_schedule(
        # ------------------------------- 模型与设备配置 -------------------------------
        # model_path 是唯一模型目录；原生 Qwen 目录表示从头训练，项目导出目录表示恢复训练。
        model_path=config.model_path,
        action_representation=config.action_representation,

        # device 是模型前向、KV cache 和 resident 参数 bucket 所在的训练设备。
        device=config.device,

        # 设备侧参数与激活的存储类型，不决定 Tensor Core 的输入类型。
        dtype=dtype,

        # lora_rank 决定 Qwen qkv resident LoRA adapter 的秩和可训练参数规模。
        lora_rank=config.lora_rank,
        lora_recipe=config.lora_recipe,
        native_vision_checkpointing=config.native_vision_checkpointing,
        frozen_compute=config.frozen_compute,
        training_mode=config.training_mode,
        inherit_optimizer=config.inherit_optimizer,

        # qat_routed_experts 控制是否对路由专家启用 QAT materialize hook。
        qat_routed_experts=config.qat_routed_experts,

        # ------------------------------- 训练调度与内存预算 -------------------------------
        # schedule 保存 resident bucket slot、checkpoint 重算和梯度累积配置。
        schedule=config.schedule,

        # 随机提前量可能改变下轮的压缩切分；样本游标决定实际终点。
        total_steps=step_limit,

        # learning_rate 是 resident CPU AdamW 优化器使用的学习率。
        learning_rate=config.learning_rate,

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
        **({"initial_global_step": resume_global_step, "metrics_phase": phase,
            "initial_dataset_start_global_step": sample_progress.dataset_start_global_step}
           if sample_progress is not None else {}),

        # ------------------------------- 检查点保存回调 -------------------------------
        # 周期及结束统一由同一个检查点回调保存完整状态。
        on_epoch_complete=None,

        fixed_step_save_interval_steps=config.full_save_interval_steps,
        fixed_save_interval_windows=config.full_save_interval_windows,

        # 即使固定间隔为 0，也在本次训练结束时保存最终可恢复参数状态。
        on_fixed_step_complete=on_fixed_step_complete,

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
        "训练数据 | 会话目录：%s | 样本方案：%s | 样本数：%d | 每轮步数：%d",
        [str(path) for path in config.session_dirs],
        "绝对坐标 [x,y] + 键鼠短码 / 子任务记忆" if config.prediction_window_ms else "关键决策帧 / 操作后保持",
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
        "训练计划 | 目标轮数：%d | 本次步数：%d | 保存间隔：%s | LoRA 秩：%d | "
        "缓存：CPU底稿/GPU按层双大池 | [qwen_production_target_epochs=%d]",
        config.target_epochs,
        getattr(result, "steps", total_steps),
        _checkpoint_interval_label(config),
        config.lora_rank,
        config.target_epochs,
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

    # The runtime and all scheduled saves have now returned normally. Only
    # here may a same-output older input Artifact lose its live-source pin;
    # the existing verified/identity/progress/path pruning guards still apply.
    # Exceptions or interruption above deliberately leave the input intact.
    expected_final_step = resume_global_step + getattr(result, "steps", total_steps)
    if (resume_artifact is not None
            and resume_artifact.artifact_dir.resolve().parent == config.output_dir.resolve()
            and saved_artifacts and saved_artifacts[-1].verified
            and saved_artifacts[-1].global_step == expected_final_step):
        prune_previous_verified_step_checkpoints(config.output_dir, keep=saved_artifacts[-1])

    # 输出全局 loss 摘要和训练成功标记。
    LOG.info("损失摘要 | %s", _format_loss_summary(result.losses))
    LOG.info("训练完成 | [qwen_production_session_train=ok]")
    # 成功完成生产训练，返回 0。
    return 0


def save_production_session_artifact(
        *,
        output_dir: Path,
        artifact_type: str,
        completed_epochs: int,
        target_epochs: int,
        model_path: Path,
        backbone_store: CpuMasterParameterStore,
        resident_store: CpuMasterParameterStore,
        resident_optimizer: CpuResidentOptimizer,
        tokenizer: object,
        config: TrainingRuntimeConfig,
        current_epoch_step: int = 0,
        global_step: int = 0,
        epoch_steps: int | None = None,
        lora_rank: int = DEFAULT_QWEN36_QKV_LORA_RANK,
        dataset_fingerprint: str,
        frozen_passthrough_store: CpuMasterParameterStore | None = None,
        training_run_id: str | None = None,
        sample_progress: SampleProgress | None = None,
        legacy_resume_receipts: tuple[dict[str, Any], ...] = (),
        training_phase: dict[str, Any] | None = None,
        context_resume: PreparedContextResume | None = None,
        data_phase_id: str | None = None,
        data_phase_receipts: tuple[dict[str, Any], ...] = (),
        loss_objective: dict[str, Any] | None = None,
        action_protocol: Any = None,
        sample_identity_kind: str | None = None,
        intent_memory: dict[str, Any] | None = None,
) -> ProductionCheckpointMetadata:
    from guipilot.action_representation import NATIVE_TEXT_V1,GUI_TOKENS_V1
    representation=getattr(config,'action_representation',GUI_TOKENS_V1)
    native=representation==NATIVE_TEXT_V1
    artifact_fragment=getattr(resident_optimizer,'artifact_config_fragment',None)
    declared=(artifact_fragment or {}).get('guipilot_training',{})
    if native:
        if declared.get('action_representation')!=NATIVE_TEXT_V1 or declared.get('output_head',{}).get('kind')!='native_frozen':
            raise ValueError('Native vocabulary export requires the actual frozen-head model declaration')
        export_vocab_size=declared.get('native_vocab_size')
        if type(export_vocab_size) is not int or export_vocab_size<=0:
            raise ValueError('Native export requires its unchanged vocabulary size')
        if hasattr(tokenizer,'__len__') and len(tokenizer)>export_vocab_size:
            raise ValueError('Native tokenizer cannot introduce tokens outside the original vocabulary')
    else:
        export_vocab_size=FINAL_VOCAB_SIZE
    from guipilot.training.production_checkpoint import checkpoint_loss_objective
    from guipilot.training.token_loss_policy import loss_mask_policy_for_scope
    loss_mask_policy = loss_mask_policy_for_scope(config.resolved_supervision_scope)
    action_protocol_payload = _action_protocol_payload(action_protocol)
    checkpoint_action_protocol({"action_protocol": action_protocol_payload, "training_phase": training_phase})
    _, loss_objective = checkpoint_loss_objective({
        "loss_weighting": config.loss_weighting, "loss_objective": loss_objective,
        "train_start_tokens": config.train_start_tokens, "training_phase": training_phase,
        "supervision_scope": config.resolved_supervision_scope,
        'action_representation':representation,
        "action_protocol": action_protocol_payload,
        "loss_mask_policy": loss_mask_policy,
        **({"ordered_data_fingerprint": context_resume.ordered_data_fingerprint}
           if context_resume is not None else {}),
    })
    if training_phase is not None:
        phase_settings = training_phase.get("phase_config")
        if isinstance(phase_settings, dict) and "sample_contract" in phase_settings:
            validate_sample_contract(phase_settings["sample_contract"])
        phase_policy = phase_settings.get("train_start_tokens", True) if isinstance(phase_settings, dict) else True
        if type(phase_policy) is not bool or phase_policy != config.train_start_tokens:
            raise ValueError("checkpoint start-token policy disagrees with its training phase")
    if sample_progress is not None and (
            sample_progress.global_step != global_step or sample_progress.completed_epochs != completed_epochs
            or sample_progress.current_epoch_step != current_epoch_step):
        raise ValueError("checkpoint arguments disagree with sample progress")
    if sample_progress is not None and config.context_budget_kind == HISTORY_PREFIX and context_resume is None:
        raise ValueError("history-prefix checkpoint requires explicit ordered-data/plan evidence")
    if context_resume is not None and (
            sample_progress is None or config.context_budget_kind != HISTORY_PREFIX
            or context_resume.max_history_prefix_tokens != config.max_history_prefix_tokens
            or context_resume.progress.sample_fingerprint != sample_progress.sample_fingerprint
            or context_resume.progress.epoch_sample_count != sample_progress.epoch_sample_count
            or context_resume.progress.dataset_start_global_step != sample_progress.dataset_start_global_step
            or context_resume.progress.global_step > sample_progress.global_step
            or context_resume.progress.sample_cursor > sample_progress.sample_cursor):
        raise ValueError("checkpoint context-plan evidence disagrees with its actual progress")
    data_phase_fields = {}
    if data_phase_id is not None or data_phase_receipts:
        if sample_progress is None:
            raise ValueError("data phase checkpoint requires explicit sample progress")
        data_phase_fields = dict(data_phase_id=data_phase_id, data_phase_receipts=list(data_phase_receipts),
                                 dataset_start_global_step=sample_progress.dataset_start_global_step)
        data_phase_fields.update(_same_output_stage_fields(data_phase_receipts,global_step=global_step,
            origin=sample_progress.dataset_start_global_step))
    if sample_progress is not None:
        validate_data_phase_receipts({
            **sample_progress.to_state(), **data_phase_fields,
            **(context_resume.checkpoint_fields() if context_resume is not None else {}),
            "training_run_id": training_run_id, "optimizer_step": resident_optimizer.checkpoint_step,
            "dataset_fingerprint": str(dataset_fingerprint),
            "optimizer_origin_global_step": config.optimizer_origin_global_step,
            "optimizer_origin_step": config.optimizer_origin_step,
            "gradient_window_complete": True,
        }, global_step=global_step, completed_epochs=completed_epochs)
    # published_artifact_dir 是训练恢复只会识别的正式 checkpoint 目录。
    published_artifact_dir = production_checkpoint_dir(
        output_dir,
        completed_epochs=completed_epochs,
        artifact_type=artifact_type,
        global_step=global_step if artifact_type == FULL_STEP_CHECKPOINT else None,
        **(dict(checkpoint_dataset_label=data_phase_fields["checkpoint_dataset_label"],data_phase_id=data_phase_id,
                phase_step=data_phase_fields["phase_step"]) if data_phase_fields.get("same_output_data_phase") else {}),
    )

    # staging/backup 都使用隐藏前缀；写盘中断时不会被当作原生模型或可恢复 checkpoint。
    artifact_dir = published_artifact_dir.with_name(f".{published_artifact_dir.name}.incomplete")
    backup_dir = published_artifact_dir.with_name(f".{published_artifact_dir.name}.previous")
    if data_phase_fields.get("same_output_data_phase"):
        # A stage UUID + local step is append-only. A normal resumed save
        # advances the local step; no existing canonical/backup is ours to
        # replace merely because its basename happens to collide.
        if any(path.exists() or path.is_symlink() or path.is_junction()
               for path in (published_artifact_dir,backup_dir)):
            raise RuntimeError("阶段检查点或.previous目标已存在；拒绝覆盖或移动任何已有内容")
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
    frozen_resident_store = getattr(resident_optimizer, "frozen_resident_store", None)
    if frozen_resident_store is not None:
        model_stores = (*model_stores, frozen_resident_store)
    if native:
        if any(name.endswith(('.embed_tokens.trainable_rows','lm_head.trainable_rows','lm_head.lora_a','lm_head.lora_b'))
               for store in model_stores for name in store.names):
            raise ValueError('Native export cannot contain GUI vocabulary rows or output adapters')
        if any(_stores_first_dim(model_stores,name)!=export_vocab_size for name in (
                'qwen.model.language_model.embed_tokens.weight','qwen.lm_head.weight')):
            raise ValueError('Native word matrices must retain their original vocabulary dimensions')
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
        metadata=(resident_optimizer.checkpoint_state_metadata() if callable(getattr(resident_optimizer, "checkpoint_state_metadata", None)) else {
            "optimizer_format": RESIDENT_OPTIMIZER_STATE_FORMAT,
            "optimizer_version": RESIDENT_OPTIMIZER_STATE_VERSION,
            "optimizer_step": resident_optimizer.checkpoint_step,
        }),
    )
    weight_files.extend(optimizer_files)

    # 先复制 base 配置，再由真实扩展 tokenizer 覆盖 tokenizer 文件并同步最终 vocab_size。
    _copy_model_metadata_files(model_path, artifact_dir,final_vocab_size=export_vocab_size)
    tokenizer.save_pretrained(str(artifact_dir))
    _sync_exported_config_vocab_size(artifact_dir, final_vocab_size=export_vocab_size)
    artifact_fragment = getattr(resident_optimizer, "artifact_config_fragment", None)
    config_path = artifact_dir / "config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    history_initialization = payload.pop("guipilot_history_initialization", None)
    history_provenance = payload.get("guipilot_training", {}).get("history_initialization_provenance")
    if history_initialization is not None and history_provenance is not None and history_initialization != history_provenance:
        raise ValueError("History initialization origin conflicts with the saved training provenance")
    history_initialization = history_initialization if history_initialization is not None else history_provenance
    if artifact_fragment is not None:
        payload.update(artifact_fragment)
    training = payload.setdefault("guipilot_training", {})
    for key in ("same_output_data_phase","checkpoint_dataset_label","phase_step"):
        training.pop(key,None)
    if training.get("training_mode", config.training_mode) != config.training_mode:
        raise ValueError("actual model training_mode disagrees with the requested export mode")
    # A history-alignment base seeds a fresh run once. A full checkpoint is
    # authoritative thereafter: retain its origin as provenance, not a live
    # initialization directive or dependency on the original seed file.
    payload.pop("guipilot_history_initialization", None)
    if history_initialization is not None:
        training["history_initialization_provenance"] = history_initialization
    training.update(data_phase_fields)
    training["sample_contract"] = current_sample_contract(config.training_mode, config.prediction_window_ms)
    training["training_mode"] = config.training_mode
    training["last_frozen_compute"] = config.frozen_compute  # descriptive, not a resume setting
    training['action_representation']=representation
    if native:
        training.pop('token_schema',None)
        training['native_vocab_size']=export_vocab_size
        training["loss_formula"] = native_loss_formula(config.prediction_window_ms, config.resolved_supervision_scope)
    training["action_protocol"] = action_protocol_payload
    training["loss_weighting"] = config.loss_weighting
    training["supervision_scope"] = config.resolved_supervision_scope
    training["loss_objective"] = loss_objective
    training["loss_mask_policy"] = loss_mask_policy
    for retired in ("supervision_policy", "history_turn_sample_ratio"):
        training.pop(retired, None)
    options = training.setdefault("training_options", {})
    for key in ("same_output_data_phase","checkpoint_dataset_label","phase_step"):
        options.pop(key,None)
    options.update({key:data_phase_fields[key] for key in ("same_output_data_phase","checkpoint_dataset_label","phase_step")
                    if key in data_phase_fields})
    options["restart_data_phase"] = False
    options.pop("restart_source_checkpoint",None)
    options.pop("restart_source_sha256",None)
    for retired in ("supervision_policy", "history_turn_sample_ratio"):
        options.pop(retired, None)
    options["train_start_tokens"] = config.train_start_tokens
    options["supervision_scope"] = config.resolved_supervision_scope
    options["loss_weighting"] = config.loss_weighting
    options["training_mode"] = config.training_mode
    if config.prediction_window_ms is not None:
        options["prediction_window_ms"] = config.prediction_window_ms
    else:
        options.pop("prediction_window_ms", None)
    options['action_representation']=representation
    options["inherit_optimizer"] = config.inherit_optimizer
    options["full_save_interval_windows"] = config.full_save_interval_windows
    options["full_save_interval_steps"] = config.full_save_interval_steps
    if data_phase_fields:
        options["start_new_data_phase"] = False
    config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

    base_weight_coverage = _qwen_stores_cover_base_manifest(model_path, model_stores)
    gui_weight_coverage = _stores_have_required_gui_resident_weights(
        model_stores, output_head_kind=training.get("output_head", {}).get("kind"),
        training_mode=config.training_mode)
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
            "training_run_id": training_run_id,
            **({"intent_memory": intent_memory} if intent_memory is not None else {}),
            "completed_epochs": completed_epochs,
            "current_epoch_step": current_epoch_step,
            "epoch_steps_at_save": epoch_steps,
            "global_step": global_step,
            "lora_rank": int(lora_rank),
            "lora_recipe": config.lora_recipe.to_dict(),
            **({"output_head_kind": training["output_head"]["kind"]}
               if isinstance(training.get("output_head"), dict) else {}),
            **({"input_embedding_initialization": training["input_embedding"]["initialization"]}
               if isinstance(training.get("input_embedding"), dict)
               and isinstance(training["input_embedding"].get("initialization"), dict) else {}),
            "dataset_fingerprint": str(dataset_fingerprint),
            "micro_batch_size": int(config.sequence.micro_batch_size),
            "max_context_tokens": int(config.sequence.max_context_tokens),
            "sample_contract": current_sample_contract(config.training_mode, config.prediction_window_ms),
            "training_mode": config.training_mode,
            'action_representation':representation,
            **({'native_vocab_size':export_vocab_size} if native else {}),
            **({"sample_identity_kind": sample_identity_kind} if sample_identity_kind is not None else {}),
            "inherit_optimizer": config.inherit_optimizer,
            "optimizer_origin_global_step": config.optimizer_origin_global_step,
            "optimizer_origin_step": config.optimizer_origin_step,
            **({"optimizer_inheritance_summary": resident_optimizer.optimizer_inheritance_summary}
               if getattr(resident_optimizer, "optimizer_inheritance_summary", None) is not None else {}),
            "action_protocol": action_protocol_payload,
            "training_phase": training_phase,
            "train_start_tokens": config.train_start_tokens,
            "supervision_scope": config.resolved_supervision_scope,
            "loss_weighting": config.loss_weighting,
            **({"loss_formula": training["loss_formula"]} if native else {}),
            "loss_objective": loss_objective,
            "loss_mask_policy": loss_mask_policy,
            "gradient_accumulation_steps": int(config.schedule.gradient_accumulation_steps),
            "full_save_interval_windows": config.full_save_interval_windows,
            "full_save_interval_steps": config.full_save_interval_steps,
            "max_resident_layers": config.max_resident_layers,
            "optimizer_state_location": RESIDENT_OPTIMIZER_INDEX_FILENAME,
            "optimizer_step": resident_optimizer.checkpoint_step,
            "qwen_parameter_count": sum(store.summary().total_params for store in model_stores),
            "resident_parameter_count": resident_store.summary().total_params,
            **({MIGRATION_FIELD: list(resident_optimizer.history_position_migration_receipts)}
               if getattr(resident_optimizer, 'history_position_migration_receipts', ()) else {}),
            **({**sample_progress.to_state(), "legacy_resume_receipts": list(legacy_resume_receipts),
                "training_phase": training_phase, "learning_rate": float(config.learning_rate),
                "gradient_window_complete": True}
               if sample_progress is not None else {}),
            **(context_resume.checkpoint_fields() if context_resume is not None else {}),
            **data_phase_fields,
        },
        tokenizer=_tokenizer_manifest_info(tokenizer,final_vocab_size=export_vocab_size,action_representation=representation),
        base_model_path=model_path,
        final_vocab_size=export_vocab_size,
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


def build_training_phase(artifact: ProductionCheckpointMetadata | None, *,
                         config: TrainingRuntimeConfig, progress: SampleProgress,
                         loss_objective: dict[str, Any] | None = None, action_protocol: Any = None) -> dict[str, Any]:
    """Reuse a phase across identical resumes; new schedules keep the global axis."""
    from guipilot.training.production_checkpoint import checkpoint_loss_objective
    from guipilot.training.token_loss_policy import loss_mask_policy_for_scope
    loss_mask_policy = loss_mask_policy_for_scope(config.resolved_supervision_scope)
    _, loss_objective = checkpoint_loss_objective({"loss_weighting": config.loss_weighting,
        "loss_objective": loss_objective, "train_start_tokens": config.train_start_tokens,
        "supervision_scope": config.resolved_supervision_scope})
    settings = dict(micro_batch_size=config.sequence.micro_batch_size,
                    gradient_accumulation_steps=config.schedule.gradient_accumulation_steps,
                    max_resident_layers=config.max_resident_layers,
                    pinned_frozen_parameter_gb=config.pinned_frozen_parameter_gb,
                    learning_rate=config.learning_rate, context_budget_kind=config.context_budget_kind,
                    max_history_prefix_tokens=config.max_history_prefix_tokens,
                    history_position_encoding=POSITION_ENCODING,
                    sample_contract=current_sample_contract(config.training_mode, config.prediction_window_ms),
                    training_mode=config.training_mode,
                    action_protocol=_action_protocol_payload(action_protocol),
                    train_start_tokens=config.train_start_tokens,
                    supervision_scope=config.resolved_supervision_scope,
                    loss_weighting=config.loss_weighting,
                    loss_mask_policy=loss_mask_policy,
                    loss_objective_checksum=None if loss_objective is None else loss_objective["checksum"])
    if config.action_representation == NATIVE_TEXT_V1:
        settings["action_representation"] = NATIVE_TEXT_V1
        settings["loss_formula"] = native_loss_formula(config.prediction_window_ms, config.resolved_supervision_scope)
    previous = None if artifact is None else artifact.training_state.get("training_phase")
    previous_settings = previous.get("phase_config") if isinstance(previous, dict) else None
    if isinstance(previous_settings, dict):
        previous_scope = saved_supervision_scope(previous_settings)
        previous_settings = {"train_start_tokens": True, "loss_weighting": "uniform",
                             "loss_objective_checksum": None, "action_protocol": None,
                             "supervision_scope": previous_scope, **previous_settings}
    if (isinstance(previous, dict) and previous_settings == settings
            and isinstance(previous.get("phase_id"), str) and previous["phase_id"]
            and type(previous.get("phase_start_global_step")) is int
            and 0 <= previous["phase_start_global_step"] <= progress.global_step
            and type(previous.get("phase_start_sample_cursor")) is int
            and 0 <= previous["phase_start_sample_cursor"] <= progress.sample_cursor):
        return {**{key: previous[key] for key in ("phase_id", "phase_start_global_step", "phase_start_sample_cursor")},
                "phase_config": settings}
    return dict(phase_id=uuid.uuid4().hex, phase_start_global_step=progress.global_step,
                phase_start_sample_cursor=progress.sample_cursor, phase_config=settings)


def validate_current_training_sample_contract(artifact: ProductionCheckpointMetadata) -> None:
    """Old weights remain valid sources, but old action timing is not a live plan."""
    checkpoint_action_protocol(artifact.training_state)
    try:
        validate_resume_contract(artifact.training_state.get("sample_contract"))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "checkpoint sample/action contract is legacy or incompatible; "
            "请使用开始训练和独立空输出；旧样本协议不能冒充当前游标"
        ) from exc
    if any(name in artifact.training_state for name in ("supervision_policy", "history_turn_sample_ratio")):
        raise RuntimeError("current decision samples cannot retain retired sampling options")
    if (checkpoint_context_budget_kind(artifact.training_state) != HISTORY_PREFIX
            or not is_sample_cursor_state(artifact.training_state)):
        raise RuntimeError("the live decision-span contract requires history-prefix sample-cursor progress")


def _prepare_production_coordinate_progress(
        artifact: ProductionCheckpointMetadata | None, *, config: TrainingRuntimeConfig,
        cycler: Any, tokenizer: Any, build_config: SessionTrainingBuildConfig,
) -> tuple[SampleProgress, tuple[dict[str, Any], ...]]:
    """Resume only an identical current input contract; never reconstruct retired all plans."""
    if artifact is None:
        progress = SampleProgress(cycler.sample_fingerprint, 0, cycler.epoch_sample_count)
        receipts: tuple[dict[str, Any], ...] = ()
    else:
        validate_current_training_sample_contract(artifact)
        _validate_resume_optimizer_boundary(artifact)
        validate_production_resume_training_state(artifact, dataset_fingerprint=cycler.dataset_fingerprint,
            epoch_steps=cycler.epoch_step_count, config=config,
            sample_fingerprint=cycler.sample_fingerprint, epoch_sample_count=cycler.epoch_sample_count,
            ordered_data_fingerprint=getattr(cycler, "ordered_data_fingerprint", None),
            input_plan_fingerprint=getattr(cycler, "input_plan_fingerprint", None))
        progress = sample_progress_from_state(artifact.training_state,
            completed_epochs=artifact.completed_epochs, global_step=artifact.global_step)
        previous = artifact.training_state.get("legacy_resume_receipts", ())
        if not isinstance(previous, (list, tuple)) or any(not isinstance(item, dict) for item in previous):
            raise RuntimeError("invalid inherited resume provenance")
        receipts = tuple(dict(item) for item in previous)
    cycler.seek_sample_cursor(progress.sample_cursor)
    return progress, receipts


def prepare_production_resume_progress(
        artifact: ProductionCheckpointMetadata | None, *, config: TrainingRuntimeConfig,
        cycler: Any, tokenizer: Any, build_config: SessionTrainingBuildConfig,
) -> tuple[SampleProgress, tuple[dict[str, Any], ...]]:
    """Tuple adapter for the one current decision-span/history-prefix protocol."""
    result = prepare_production_context_progress(
        artifact, config=config, cycler=cycler, tokenizer=tokenizer, build_config=build_config)
    return result.progress, result.legacy_receipts


def prepare_production_context_progress(
        artifact: ProductionCheckpointMetadata | None, *, config: TrainingRuntimeConfig,
        cycler: Any, tokenizer: Any, build_config: SessionTrainingBuildConfig,
) -> PreparedContextResume:
    """Validate the actual current plan; changed sampling starts an explicit data stage."""
    if (config.context_budget_kind != HISTORY_PREFIX or cycler.context_budget_kind != HISTORY_PREFIX
            or not cycler.has_ordered_data_provenance):
        raise RuntimeError("history-prefix resume requires complete ordered raw-data provenance")
    raw_fingerprint = cycler.ordered_data_fingerprint
    plan_fingerprint = cycler.input_plan_fingerprint
    limit = config.max_history_prefix_tokens
    if (cycler.max_history_prefix_tokens != limit or build_config.max_history_prefix_tokens != limit
            or build_config.context_budget_kind != HISTORY_PREFIX):
        raise RuntimeError("configured history budget does not match the actual input plan")
    if (build_config.train_start_tokens != config.train_start_tokens
            or getattr(cycler, "train_start_tokens", config.train_start_tokens) != config.train_start_tokens):
        raise RuntimeError("configured start-token loss policy does not match the actual data cycler")
    if resolve_supervision_scope(getattr(build_config, "supervision_scope", None),
            train_start_tokens=build_config.train_start_tokens) != config.resolved_supervision_scope:
        raise RuntimeError("configured supervision_scope does not match the actual build config")
    if getattr(build_config, "loss_weighting", "uniform") != config.loss_weighting:
        raise RuntimeError("configured loss weighting does not match the actual build config")
    objective = _validate_resume_loss_objective(artifact, cycler=cycler, config=config)
    prompt_migration = _scope_prompt_migration(config, artifact)
    _validate_data_action_protocol(artifact, build_config=build_config, cycler=cycler,
                                  allow_scope_transition=prompt_migration)
    validate_sample_contract(getattr(cycler, "sample_contract", current_sample_contract(config.training_mode)),
                             training_mode=config.training_mode)
    if prompt_migration:
        progress, decision_keys_hash = _validate_supervision_prompt_rebuild(
            artifact, config=config, cycler=cycler, tokenizer=tokenizer, build_config=build_config)
        legacy = tuple(dict(item) for item in artifact.training_state.get("legacy_resume_receipts", ()))
    else:
        progress, legacy = _prepare_production_coordinate_progress(
            artifact, config=config, cycler=cycler, tokenizer=tokenizer, build_config=build_config)
    receipts = () if artifact is None else tuple(dict(r) for r in artifact.training_state.get("plan_resume_receipts", ()))
    if artifact is not None and (prompt_migration or artifact.training_state.get("input_plan_fingerprint") != plan_fingerprint
            or _saved_training_mode(artifact) != config.training_mode
            or artifact.training_state.get("max_history_prefix_tokens") != limit):
        if (getattr(cycler, "sample_identity_kind", None) != "stable_decision_v1"
                or artifact.training_state.get("sample_identity_kind") != "stable_decision_v1"):
            raise RuntimeError("replanning requires stable decision sample identity; legacy plans cannot be silently migrated")
        sources = [artifact]
        # Exact receipts are also needed for earlier same-plan checkpoints
        # still on disk: otherwise a replan would strand those siblings as
        # apparently foreign runs on the next Continue or cleanup.
        if artifact.artifact_dir.resolve().parent == config.output_dir.resolve():
            for manifest in config.output_dir.glob("*/guipilot_production_manifest.json"):
                if manifest.parent.name.startswith(".") or manifest.parent.resolve() == artifact.artifact_dir.resolve():
                    continue
                sibling = load_production_checkpoint_manifest(manifest.parent)
                if (not is_production_checkpoint_metadata_verified(sibling)
                        or not same_checkpoint_trajectory(artifact, sibling)
                        or sibling.global_step > artifact.global_step
                        or sibling.training_state.get("sample_cursor", 0) > progress.sample_cursor):
                    raise RuntimeError("cannot grant a replan receipt to a foreign/newer checkpoint sibling")
                sources.append(sibling)
        if prompt_migration:
            # Older same-plan siblings need an exact-source edge to the verified
            # old root before the prompt edge. Earlier prompt ancestors already
            # have their immutable receipt chain; do not pretend to rebuild them.
            old = artifact.training_state
            additions = tuple(make_plan_resume_receipt(source,
                sample_cursor=source.training_state["sample_cursor"],
                ordered_data_fingerprint=old["ordered_data_fingerprint"],
                input_plan_fingerprint=old["input_plan_fingerprint"],
                max_history_prefix_tokens=old["max_history_prefix_tokens"],
                epoch_sample_count=cycler.epoch_sample_count, training_mode=_saved_training_mode(artifact))
                for source in sources[1:]
                if source.training_state.get("ordered_data_fingerprint") == old["ordered_data_fingerprint"])
            additions += (make_supervision_prompt_resume_receipt(artifact,
                ordered_data_fingerprint=raw_fingerprint, input_plan_fingerprint=plan_fingerprint,
                max_history_prefix_tokens=limit, epoch_sample_count=cycler.epoch_sample_count,
                sample_fingerprint=cycler.sample_fingerprint, dataset_fingerprint=cycler.dataset_fingerprint,
                ordered_decision_keys_sha256=decision_keys_hash, supervision_scope=config.resolved_supervision_scope,
                action_protocol=_action_protocol_payload(build_config.action_protocol), loss_objective=objective,
                training_mode=config.training_mode, target_epochs=config.target_epochs,
                inherit_optimizer=config.inherit_optimizer),)
        else:
            additions = tuple(make_plan_resume_receipt(source,
                sample_cursor=source.training_state["sample_cursor"],
                ordered_data_fingerprint=raw_fingerprint, input_plan_fingerprint=plan_fingerprint,
                max_history_prefix_tokens=limit, epoch_sample_count=cycler.epoch_sample_count,
                training_mode=config.training_mode) for source in sources
                if source.training_state.get("ordered_data_fingerprint") == raw_fingerprint)
        receipts = (*receipts, *additions)
    prepared = PreparedContextResume(progress, legacy, receipts, raw_fingerprint, plan_fingerprint, limit)
    if artifact is not None and progress.dataset_start_global_step:
        # Prove the future checkpoint's combined phase/plan lineage now, before
        # loading weights or running steps that cannot be durably saved.
        state = artifact.training_state
        validate_data_phase_receipts({
            **state, **progress.to_state(), **prepared.checkpoint_fields(),
            "dataset_fingerprint": cycler.dataset_fingerprint,
            "optimizer_step": state["optimizer_step"] if config.inherit_optimizer else 0,
            "optimizer_origin_global_step": config.optimizer_origin_global_step,
            "optimizer_origin_step": config.optimizer_origin_step,
        }, global_step=progress.global_step, completed_epochs=progress.completed_epochs)
    return prepared


def _validate_supervision_prompt_rebuild(artifact, *, config, cycler, tokenizer, build_config):
    """Prove old inputs and unchanged ordered physical decisions, without pixels or weight loads."""
    validate_supervision_scope_transition(config, artifact)
    validate_current_training_sample_contract(artifact)
    _validate_resume_optimizer_boundary(artifact)
    state = artifact.training_state
    old_scope = checkpoint_supervision_scope(state)
    old_kind = _saved_loss_weighting(artifact)
    old_build = replace(build_config, max_history_prefix_tokens=state["max_history_prefix_tokens"],
        context_budget_kind=checkpoint_context_budget_kind(state), training_mode=_saved_training_mode(artifact),
        train_start_tokens=_saved_train_start_tokens(artifact), supervision_scope=old_scope,
        loss_weighting=old_kind, action_protocol=checkpoint_action_protocol(state))
    old_cycler = build_session_training_cycler(config.session_dirs, tokenizer=tokenizer, config=old_build,
        limit=None, micro_batch_size=state["micro_batch_size"])
    old_runtime = replace(config, supervision_scope=old_scope, train_start_tokens=old_build.train_start_tokens,
        loss_weighting=old_kind, training_mode=old_build.training_mode,
        sequence=replace(config.sequence, micro_batch_size=state["micro_batch_size"],
                         max_context_tokens=old_build.max_history_prefix_tokens))
    validate_production_resume_training_state(artifact, config=old_runtime,
        dataset_fingerprint=old_cycler.dataset_fingerprint, epoch_steps=old_cycler.epoch_step_count,
        sample_fingerprint=old_cycler.sample_fingerprint, epoch_sample_count=old_cycler.epoch_sample_count,
        ordered_data_fingerprint=old_cycler.ordered_data_fingerprint,
        input_plan_fingerprint=old_cycler.input_plan_fingerprint)
    _validate_resume_loss_objective(artifact, cycler=old_cycler, config=old_runtime)
    _validate_data_action_protocol(artifact, build_config=old_build, cycler=old_cycler)
    if (old_cycler.input_plan_fingerprint != state["input_plan_fingerprint"]
            or old_cycler.dataset_fingerprint != state.get("dataset_fingerprint")
            or not old_cycler.has_ordered_data_provenance
            or getattr(old_cycler, "sample_identity_kind", None) != "stable_decision_v1"
            or getattr(cycler, "sample_identity_kind", None) != "stable_decision_v1"
            or old_cycler.sample_fingerprint != cycler.sample_fingerprint
            or old_cycler.epoch_sample_count != cycler.epoch_sample_count
            or old_cycler.dataset_fingerprint != cycler.dataset_fingerprint):
        raise RuntimeError("supervision/prompt migration failed exact old-plan or stable physical-data identity proof")
    def keys(candidate):
        decisions = getattr(candidate.samples, "decisions", candidate.samples)
        return tuple((sample.turn.session_index, sample.turn.sequence_index,
                      sample.turn.source_step, sample.turn.target_step) for sample in decisions)
    old_keys, new_keys = keys(old_cycler), keys(cycler)
    if old_keys != new_keys:
        raise RuntimeError("supervision/prompt migration changed the ordered physical decision keys")
    key_hash = hashlib.sha256(json.dumps(old_keys, separators=(",", ":")).encode()).hexdigest()
    progress = sample_progress_from_state(state, completed_epochs=artifact.completed_epochs, global_step=artifact.global_step)
    cycler.seek_sample_cursor(progress.sample_cursor)
    LOG.info("监督范围迁移已验证 | 旧/新计划与提示词分别存证 | 样本游标：%d | Adam：%d | 总目标轮数：%d",
             progress.sample_cursor, state["optimizer_step"], config.target_epochs)
    return progress, key_hash


def _validate_resume_optimizer_boundary(artifact: ProductionCheckpointMetadata) -> None:
    """Neither legacy migration nor new progress may silently restart Adam at zero."""
    state = artifact.training_state
    raw = json.loads(artifact.manifest_path.read_text(encoding="utf-8"))
    if raw.get("training_state") != state or raw.get("global_step") != artifact.global_step:
        raise RuntimeError("saved checkpoint metadata changed after verification")
    _saved_train_start_tokens(artifact)
    _saved_loss_weighting(artifact)
    checkpoint_action_protocol(artifact.training_state)
    if (not is_production_checkpoint_metadata_verified(artifact) or not state.get("training_run_id")
            or state.get("optimizer_state_location") != RESIDENT_OPTIMIZER_INDEX_FILENAME
            or not any(path.name == RESIDENT_OPTIMIZER_INDEX_FILENAME for path in artifact.weight_files)):
        raise RuntimeError("checkpoint lacks a complete verified run/optimizer boundary protocol")
    index = json.loads((artifact.artifact_dir / RESIDENT_OPTIMIZER_INDEX_FILENAME).read_text(encoding="utf-8"))
    meta = index.get("metadata", {})
    if (type(state.get("optimizer_step")) is not int or not 0 <= state["optimizer_step"] <= artifact.global_step
            or type(meta.get("optimizer_step")) is not int or meta["optimizer_step"] != state["optimizer_step"]
            or meta.get("optimizer_format") != RESIDENT_OPTIMIZER_STATE_FORMAT
            or meta.get("optimizer_version") != RESIDENT_OPTIMIZER_STATE_VERSION):
        raise RuntimeError("optimizer format/step does not match its complete checkpoint boundary")


def resume_epoch_position_from_artifact(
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


def validate_production_resume_training_state(
        artifact: ProductionCheckpointMetadata | None,
        *,
        dataset_fingerprint: str,
        epoch_steps: int,
        config: TrainingRuntimeConfig,
        sample_fingerprint: str | None = None,
        epoch_sample_count: int | None = None,
        ordered_data_fingerprint: str | None = None,
        input_plan_fingerprint: str | None = None,
) -> None:
    """Compare current derived samples; old timing is only a new-stage weight source."""
    if artifact is None:
        return
    validate_current_training_sample_contract(artifact)
    _saved_train_start_tokens(artifact)
    _saved_loss_weighting(artifact)
    state = artifact.training_state
    if config.context_budget_kind != HISTORY_PREFIX:
        raise RuntimeError("live training uses the history-prefix decision-span contract only")
    if not sample_fingerprint or epoch_sample_count is None:
        raise RuntimeError("sample cursor resume requires validated sample content identity")
    if not ordered_data_fingerprint or not input_plan_fingerprint:
        raise RuntimeError("history-prefix resume requires validated ordered-data and input-plan identities")
    expected = dict(
        sample_fingerprint=sample_fingerprint, epoch_sample_count=epoch_sample_count,
        lora_rank=config.lora_rank, lora_recipe=config.lora_recipe.to_dict(),
        context_budget_kind=HISTORY_PREFIX,
        ordered_data_fingerprint=ordered_data_fingerprint,
    )
    missing = tuple(name for name in expected if name not in state)
    if missing:
        raise RuntimeError(f"production checkpoint is missing resume identity fields: {missing}")
    mismatches = {name: {"saved": state[name], "current": value}
                  for name, value in expected.items() if state[name] != value}
    if mismatches:
        raise RuntimeError(f"production checkpoint does not match current training plan: {mismatches}")
    if state.get("gradient_window_complete") is not True:
        raise RuntimeError("sample cursor resume requires a completed gradient window")
    sample_progress_from_state(state, completed_epochs=artifact.completed_epochs, global_step=artifact.global_step)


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
    position_migration = prepare_history_position_migration(model_path)
    removed_names = set(() if position_migration is None else position_migration.removed_model_names)
    if removed_names & store_names or {mapping.model_parameter_name(name) for name in removed_names} & store_names:
        raise ValueError('new checkpoint must not export the retired frame-index parameter')
    # 遍历 base manifest 中每个权重名。
    for name in manifest.names:
        if name in removed_names:
            continue
        # 原生 Qwen 权重名需要映射成 qwen.*；项目自有参数在导出目录中已经是内部名。
        mapped_name = mapping.model_parameter_name(name)
        # 映射名或原名任一存在，说明该 base 权重已被覆盖。
        if mapped_name in store_names or name in store_names:
            continue
        # 任一 base 权重缺失就判定覆盖不完整。
        return False
    # 全部 base 权重存在时覆盖完整。
    return True


def _stores_have_required_gui_resident_weights(
        stores: tuple[CpuMasterParameterStore, ...], *, output_head_kind: str | None = None,
        training_mode: str = JOINT,
) -> bool:
    # 完整生产目录必须包含 GUI 历史视觉编码器和 bridge，避免 resume 时重新随机初始化。
    names = {name for store in stores for name in store.names}
    # Partitioned artifacts must persist BOTH independently learned suffixes.
    # Frozen .weight GUI shadows are not substitutes for these parameters.
    if output_head_kind == "partitioned":
        required = {"qwen.model.language_model.embed_tokens.weight",
                    "qwen.model.language_model.embed_tokens.trainable_rows",
                    "qwen.lm_head.weight", "qwen.lm_head.trainable_rows"}
        if not required.issubset(names):
            return False
    if output_head_kind=='native_frozen':
        if not {'qwen.model.language_model.embed_tokens.weight','qwen.lm_head.weight'}.issubset(names):
            return False
        if any(name.endswith(('.embed_tokens.trainable_rows','lm_head.trainable_rows','lm_head.lora_a','lm_head.lora_b'))
               for name in names):
            return False
    return not history_images_enabled(training_mode) or (
            any(name.startswith("memory_encoder.") for name in names)
            and any(name.startswith("memory_bridge.") for name in names)
    )


def _copy_model_metadata_files(model_path: Path, target_dir: Path, *, final_vocab_size: int = FINAL_VOCAB_SIZE) -> None:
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
    _sync_exported_config_vocab_size(target_dir, final_vocab_size=final_vocab_size)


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


def _tokenizer_manifest_info(tokenizer: object, *, final_vocab_size: int = FINAL_VOCAB_SIZE,
                             action_representation: str = 'gui_tokens_v1') -> dict[str, Any]:
    # vocab_size 尽量从 tokenizer.__len__ 获取，缺失时记为 None。
    vocab_size = len(tokenizer) if hasattr(tokenizer, "__len__") else None
    if action_representation=='native_text_v1':
        return dict(final_vocab_size=final_vocab_size,tokenizer_vocab_size=vocab_size,
            action_representation=action_representation,native_tokenizer_unchanged=True)
    # 返回 manifest 中记录的 tokenizer 和 GUI token schema 信息。
    return {
        "final_vocab_size": final_vocab_size,
        'action_representation':action_representation,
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


def resolve_production_resume_artifact(path: str | Path | None) -> ProductionCheckpointMetadata | None:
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
