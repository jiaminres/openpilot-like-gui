from guipilot.recorder.training_ui import (
    training_cache_status_lines, training_memory_rows_from_metrics,
    training_streaming_status_summary_lines, training_streaming_memory_detail_lines,
    training_step_time_lines_from_metrics, training_profile_summary_lines_from_records,
)


def test_streaming_cache_status_displays_host_and_device_capacities_separately():
    metrics = dict(cache_backend="cpu_authoritative_layer_streaming", max_resident_layers=2,
        cache_gpu_value_arena_bytes=4*1024**2, cache_gpu_gradient_arena_bytes=4*1024**2,
        cache_cpu_value_bytes=24*1024**2, cache_cpu_gradient_bytes=12*1024**2,
        cuda_allocated_bytes=2*1024**3)
    assert training_cache_status_lines(metrics) == (
        "缓存后端：CPU主存/按层载入 R=2",
        "完整序列/本步后缀：- / - 词元",
        "GPU层缓存：数值4.0 / 梯度4.0 MiB",
        "CPU缓存：数值24.0 / 反馈12.0 MiB",
    )
    chart = training_memory_rows_from_metrics(metrics)
    assert len(chart) == 1 and chart[0][0] == "PyTorch 步末占用"
    assert chart[0][1] == 2


def test_streaming_cache_missing_telemetry_is_unknown_not_false_zero():
    lines = training_cache_status_lines(dict(
        cache_backend="cpu_authoritative_layer_streaming", cache_gpu_resident_layer_capacity=3,
        cache_cpu_value_bytes=float('nan'), cache_cpu_gradient_bytes=-1))
    assert lines[0].endswith('R=3')
    assert lines[1] == "完整序列/本步后缀：- / - 词元"
    assert lines[2] == "GPU层缓存：数值- / 梯度- MiB"
    assert lines[3] == "CPU缓存：数值- / 反馈- MiB"


def test_streaming_status_distinguishes_logical_context_from_private_suffix():
    lines = training_cache_status_lines(dict(
        cache_backend="cpu_authoritative_layer_streaming", logical_input_tokens_max=5120,
        logical_input_tokens_values=(4870, 5120), cache_train_suffix_tokens=824, seq_len=824,
        full_batch_seq_len=1200, full_batch_nonpad_tokens=2300,
    ))
    assert lines[1] == "完整序列/本步后缀：5120 / 824 词元"


def test_streaming_status_does_not_guess_missing_logical_context_from_seq_len():
    lines = training_cache_status_lines(dict(
        cache_backend="cpu_authoritative_layer_streaming", seq_len=824,
        full_batch_seq_len=824, full_batch_nonpad_tokens=1648,
    ))
    assert lines[1] == "完整序列/本步后缀：- / 824 词元"


def test_streaming_status_invalid_token_lengths_are_unknown_not_ui_errors():
    for invalid in (float('inf'), float('nan'), -1, 'invalid', 1.5):
        lines = training_cache_status_lines(dict(
            cache_backend="cpu_authoritative_layer_streaming", logical_input_tokens_max=invalid,
            cache_train_suffix_tokens=invalid,
        ))
        assert lines[1] == "完整序列/本步后缀：- / - 词元"


def test_streaming_summary_keeps_all_live_essentials_within_ten_short_rows():
    metrics = dict(
        cache_backend="cpu_authoritative_layer_streaming", cache_gpu_resident_layer_capacity=2,
        batch_size=2, gradient_accumulation_position=4, gradient_accumulation_scale=4,
        resident_optimizer_step_applied=True, logical_input_tokens_max=5120, seq_len=824,
        cache_gpu_value_arena_bytes=35*1024**2, cache_gpu_gradient_arena_bytes=35*1024**2,
        cache_cpu_value_bytes=1024**3, cache_cpu_gradient_bytes=512*1024**2,
        step_seconds=80.5, train_step_seconds=79.75, epoch_position=12, epoch_steps=1000,
        session_id=r'C:\very\long\recording\source\Session 2',
        checkpoint_path=r'D:\very\long\training\output\step-000000100',
    )
    lines = training_streaming_status_summary_lines(
        metrics, step=104, latest_full_save='步数=100 轮次=0 轮内步数=100 校验=true',
    )
    assert lines == (
        '微步：104；累积4/4；更新：是',
        'CPU主存/按层载入 R=2；批量=2',
        '完整序列/本步后缀：5120 / 824 词元',
        'GPU数值/梯度：35.0 / 35.0 MiB',
        'CPU数值/反馈：1024.0 / 512.0 MiB',
        '本步流程(不含保存)：80.50s 训练=79.75s',
        '会话：Session 2；轮内12/1000',
        '最近检查点：step-000000100',
        '最近完整保存：第100步 校验=true',
        '↓ 滚动查看策略、计时和完整状态',
    )


def test_streaming_summary_compacts_long_paths_and_warns_without_extra_rows():
    import unicodedata

    lines = training_streaming_status_summary_lines(
        dict(session_id='很长的会话名'*20, checkpoint_path='D:/output/'+('很长的产物名'*20)),
        step=1, warning='指标文件暂时不完整'*20,
    )
    assert len(lines) == 10 and all('\n' not in line for line in lines)
    assert all(sum(2 if unicodedata.east_asian_width(char) in 'WF' else 1 for char in line) <= 40 for line in lines)
    assert lines[-1].startswith('告警：') and lines[-1].endswith('…')


def test_streaming_memory_details_distinguish_checkpoint_allocator_trim_and_host_bank_scopes():
    metrics = dict(
        checkpoint_activation_storage='cpu', cuda_allocated_bytes=2*1024**3,
        cuda_reserved_bytes=3*1024**3,
        cuda_device_allocator={'status': 'ok', 'stats': {'active_bytes.all.current': 2.5*1024**3}},
        cuda_reserved_before_window_release=4*1024**3, cuda_reserved_after_window_release=3*1024**3,
        cache_cpu_value_bytes=0, cache_cpu_gradient_bytes=0,
        cache_cpu_value_bytes_at_vjp=1024**3, cache_cpu_gradient_bytes_at_vjp=512*1024**2,
    )
    assert training_streaming_memory_detail_lines(metrics) == (
        '检查点段输入：CPU普通可分页（仅段输入；重算张量仍用GPU）',
        'GPU allocated / active / reserved：2.000 / 2.500 / 3.000 GiB（PyTorch）',
        '窗末idle trim预留：4.000 → 3.000 GiB（仅闲置块；固定arena保留）',
        'CPU底稿步末数值/反馈：0.0 / 0.0 MiB（张量容量，非RSS）',
        'CPU底稿逆传入口数值/反馈：1024.0 / 512.0 MiB（入口快照，非峰值）',
    )


def test_streaming_memory_details_missing_samples_are_unknown_not_zero_or_inferred():
    lines = training_streaming_memory_detail_lines(dict(cuda_allocated_bytes=2*1024**3))
    assert len(lines) == 5
    assert lines[0].startswith('检查点段输入：-')
    assert lines[1] == 'GPU allocated / active / reserved：2.000 / - / - GiB（PyTorch）'
    assert lines[2] == '窗末idle trim预留：-（仅闲置块；固定arena保留）'
    assert lines[3] == 'CPU底稿步末数值/反馈：- / - MiB（张量容量，非RSS）'
    assert lines[4] == 'CPU底稿逆传入口数值/反馈：- / - MiB（入口快照，非峰值）'


def test_streaming_memory_details_accept_partial_trim_without_claiming_freed_bytes():
    lines = training_streaming_memory_detail_lines(dict(
        checkpoint_activation_storage='gpu', cuda_reserved_before_window_release=0,
    ))
    assert lines[0].startswith('检查点段输入：GPU')
    assert lines[2] == '窗末idle trim预留：0.000 → - GiB（仅闲置块；固定arena保留）'


def test_streaming_memory_details_ignore_invalid_or_unavailable_allocator_samples():
    for allocator in (
            None, [], {'status': 'error', 'stats': {'active_bytes.all.current': 2*1024**3}},
            {'status': 'ok', 'stats': []}, {'status': 'ok', 'stats': {'active_bytes.all.current': float('nan')}},
    ):
        lines = training_streaming_memory_detail_lines(dict(
            cuda_device_allocator=allocator, cuda_allocated_bytes=-1, cuda_reserved_bytes=float('inf'),
            cache_cpu_value_bytes=True, cache_cpu_gradient_bytes='invalid',
        ))
        assert lines[1] == 'GPU allocated / active / reserved：- / - / - GiB（PyTorch）'
        assert lines[3] == 'CPU底稿步末数值/反馈：- / - MiB（张量容量，非RSS）'


def test_timing_labels_preserve_nested_audit_values_without_calling_their_sum_wall_time():
    from copy import deepcopy

    metrics = dict(
        step_seconds=88.739, train_step_seconds=88.374,
        profile=dict(profiled_stage_seconds_total=168.213, stage_seconds={
            'train_step.prefix_vjp': 77.1357, 'streaming_cache.reverse_vjp': 77.1349,
        }),
    )
    original = deepcopy(metrics)
    lines = training_step_time_lines_from_metrics(metrics)
    assert lines[0] == '本步流程(不含保存/指标写入)：88.74s 训练段=88.37s'
    assert '含嵌套，不可相加' in lines[1]
    assert 'train_step.prefix_vjp=77.14s' in lines[1]
    assert 'streaming_cache.reverse_vjp=77.13s' in lines[1]
    summary = training_profile_summary_lines_from_records((dict(step=112, loss=1.0, metrics=metrics),))
    assert summary[0].startswith('计时摘要(阶段含嵌套，不可相加)：')
    assert any('train_step.prefix_vjp' in line for line in summary)
    assert any('streaming_cache.reverse_vjp' in line for line in summary)
    assert metrics == original  # Raw nested durations and their sum remain auditable.


def test_legacy_cache_records_keep_historical_block_diagnostics():
    lines = training_cache_status_lines(dict(continuous_cache_enabled=True,
        continuous_cache_prefix_replayed=False, cache_base_seq_len=10,
        cache_train_suffix_tokens=3, full_batch_nonpad_tokens=13,
        cache_working_kv_blocks=1, continuous_cache_block_size_tokens=128))
    assert lines == (
        "KV 缓存：启用=True 重放=False",
        "缓存 Token：基础=10 后缀=3 完整=13",
        "历史KV块：工作块=1 每块 Token=128",
    )
