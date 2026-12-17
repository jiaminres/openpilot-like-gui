"""Read-only launch checks in a short-lived process, never in the GUI process."""
from __future__ import annotations

import json
import sys


def main(argv: list[str] | None = None) -> int:
    try:
        # CLI dependencies may initialize a CUDA context during import. Keep
        # that lifetime confined to this process; no runtime/device is built.
        from guipilot.training import cli

        config = cli.config_from_args(cli.build_arg_parser().parse_args(argv))
        if getattr(config, "frozen_compute", "bf16") != "bf16":
            import torch
            from guipilot.models.backbone import ModelSpec
            from guipilot.training.frozen_compute import validate_backend
            # The desktop deliberately hides all GPUs in the validation child.
            # Do not query device 0 until the actual worker owns the device.
            validate_backend(config.frozen_compute, torch.device(config.device),
                             ModelSpec.from_model_path(config.model_path),
                             probe_gpu=False)
        if config.model_path.resolve() == config.output_dir.resolve():
            raise ValueError("训练输出目录不能与输入模型目录相同")
        artifact = cli.resolve_production_resume_artifact(config.model_path)
        cli.validate_training_mode_transition(config, artifact)
        cli.validate_supervision_scope_transition(config, artifact)
        if artifact is not None:
            cli._saved_train_start_tokens(artifact)
            cli._saved_loss_weighting(artifact)
            cli.checkpoint_action_protocol(artifact.training_state)
        if config.start_new_data_phase:
            cli.validate_new_data_phase_start(config, artifact)
        else:
            if artifact is not None:
                cli.validate_current_training_sample_contract(artifact)
            cli.validate_training_output_run(config.output_dir, resume=artifact)
        print(json.dumps({"ok": True, "start_new_data_phase": config.start_new_data_phase,
                          "training_mode": config.training_mode,
                          **({"prediction_window_ms": config.prediction_window_ms}
                             if getattr(config, "prediction_window_ms", None) is not None else {}),
                          "supervision_scope": config.resolved_supervision_scope,
                          "training_operation": config.training_operation,
                          "inherit_optimizer": config.inherit_optimizer,
                          **({"restart_data_phase":True,
                              "restart_source_checkpoint":str(config.restart_source_checkpoint),
                              "restart_source_sha256":config.restart_source_sha256} if config.restart_data_phase else {}),
                          "model_path": str(config.model_path), "output_dir": str(config.output_dir)},
                         ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"训练启动校验失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
