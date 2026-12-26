"""Run the production tokenizer and lazy input planner without loading weights or GPU data."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


def planned_history(plan):
    previous = None
    for sample in plan:
        key = sample.turn.history_key
        compact = bool(previous and previous[0] == key and previous[1] != sample.continuous_segment_id)
        yield (sample.turn.window_id, sample.continuous_prefix_token_count + getattr(sample, "summary_reserve", 0),
               sample.history_frame_count if compact else None)
        previous = key, sample.continuous_segment_id


def audit_training_history(doc, model, budget, cancel):
    from .processes import terminate_process_tree
    from .window_review import _versions

    if not (model / "tokenizer.json").is_file():
        raise ValueError("请先在训练页选择带原生分词器的模型目录")
    if _versions(doc.root, doc.session) != doc.versions:
        raise RuntimeError("素材已变化，请重新载入")
    args = [sys.executable, "-B", "-m", "guipilot.recorder.history_audit",
            str(doc.root), str(model), str(doc.window_ms), str(budget)]
    with subprocess.Popen(args, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1",
                            "PYTHONUTF8": "1", "HF_HUB_OFFLINE": "1"}, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                          errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        while True:
            if cancel.is_set():
                terminate_process_tree(process)
                process.communicate()
                raise InterruptedError("历史核对已取消")
            try:
                output, errors = process.communicate(timeout=.2)
                break
            except subprocess.TimeoutExpired:
                continue
        if process.returncode:
            raise RuntimeError((errors.strip() or "无法建立训练计划").splitlines()[-1][:230])
    details = json.loads(output.strip().splitlines()[-1])
    if ([item[0] for item in details] != [r.window_id for r in doc.effective if r.loss_enabled]
            or _versions(doc.root, doc.session) != doc.versions):
        raise RuntimeError("训练计划与当前素材不一致，请重新载入")
    return [(doc.positions[key], size, retained) for key, size, retained in details]


def main():
    from guipilot.action_representation import NATIVE_TEXT_V1
    from guipilot.model_training_mode import JOINT
    from guipilot.data.session_training import (
        SessionTrainingBuildConfig, build_session_training_samples, load_qwen_tokenizer_for_gui,
    )

    folder, model, width, budget = sys.argv[1:]
    tokenizer = load_qwen_tokenizer_for_gui(model, action_representation=NATIVE_TEXT_V1)
    config = SessionTrainingBuildConfig(prediction_window_ms=int(width), training_mode=JOINT,
                                        action_representation=NATIVE_TEXT_V1, max_history_prefix_tokens=int(budget))
    plan = build_session_training_samples([Path(folder)], tokenizer=tokenizer, config=config)
    print(json.dumps(list(planned_history(plan)), separators=(",", ":")))


if __name__ == "__main__":
    main()
