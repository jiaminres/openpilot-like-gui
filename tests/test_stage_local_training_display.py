from pathlib import Path

import pytest

from guipilot.recorder.training_page import TrainingPageMixin
from guipilot.recorder.training_ui import (
    build_production_training_command,
    training_display_step,
    training_execution_progress_lines,
)
from tests.test_training_start_tokens_client import Value, command_options


def test_same_output_stage_command_is_explicit_and_uses_the_confirmed_source(tmp_path):
    options = command_options(tmp_path)
    output = Path(options['output_dir'])
    source = output/'step-000000250'
    options.update(model_path=str(source), target_epochs="1")
    opts = dict(training_operation="continue", restart_source_checkpoint=source, restart_source_sha256="a"*64)
    argv, metrics = build_production_training_command(**options, **opts)
    assert argv[argv.index("--training-operation")+1] == "continue"
    assert argv[argv.index("--restart-source-checkpoint")+1] == str(source)
    assert argv[argv.index("--restart-source-sha256")+1] == "a"*64
    assert argv.count("--restart-data-phase") == 1 and "--start-new-data-phase" not in argv
    assert metrics == output/'qwen-production-session-metrics.jsonl'
    assert not output.exists()


@pytest.mark.parametrize("fault", ["start", "missing_sha", "bad_sha", "different_model", "different_output"])
def test_same_output_stage_requires_an_exact_matching_source_pair(tmp_path, fault):
    options = command_options(tmp_path)
    source = Path(options['output_dir'])/'step-000000250'
    options['model_path'] = str(source)
    opts = dict(training_operation='continue', restart_source_checkpoint=source, restart_source_sha256='a'*64)
    if fault == 'start':
        opts['training_operation'] = 'start'
    if fault == 'missing_sha':
        opts['restart_source_sha256'] = None
    if fault == 'bad_sha':
        opts['restart_source_sha256'] = 'bad'
    if fault == 'different_model':
        options['model_path'] = str(source.with_name('step-000000251'))
    if fault == 'different_output':
        options['output_dir'] = tmp_path/'different'
    with pytest.raises(ValueError, match="数据阶段"):
        build_production_training_command(**options, **opts)


def test_stage_steps_reset_for_display_not_for_disk_order_or_preceding_stages():
    old = {"checkpoint_dataset_label": "sample-a", "data_phase_id": "old", "phase_step": 250}
    new = {"checkpoint_dataset_label": "sample-b", "data_phase_id": "new", "phase_step": 1}
    assert training_display_step(250, {}) == 250
    assert training_display_step(251, new) == 1
    assert training_execution_progress_lines(new, step=251)[0].startswith("阶段内微步：1；")
    app = TrainingPageMixin()
    app.training_history_end = None
    app.training_history_step = Value("250")
    app.training_history_status = Value()
    app.training_loss_row_vars = tuple(tuple(Value() for _ in range(7)) for _ in range(6))
    app._training_history_storage = [(250, 2.0, old), (251, 3.0, new)]
    app._update_training_loss_table(app._training_history_storage)
    assert app.training_loss_row_vars[0][0].get() == "250"
    assert app.training_loss_row_vars[1][0].get() == "1"
    app._jump_training_history()
    assert app.training_history_status.get() == "未找到当前阶段的步数 250"
    assert app._training_history_storage[-1][0] == 251
