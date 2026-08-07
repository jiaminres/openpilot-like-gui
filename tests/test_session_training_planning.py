from pathlib import Path

import pytest

from guipilot.data.session_training import (
    SessionTrainingBatchCycler,
    SessionTrainingSample,
    SessionTrainingTurn,
    TrainingMode,
    session_training_dataset_fingerprint,
)


def test_session_training_cycler_precomputes_segment_bounded_epoch_plan(tmp_path: Path):
    samples = tuple(
        make_sample(
            tmp_path,
            index=index,
            segment_id=segment_id,
        )
        for index, segment_id in enumerate((0, 0, 0, 1, 1, 2))
    )

    cycler = SessionTrainingBatchCycler(
        samples=samples,
        max_context_tokens=128,
        micro_batch_size=2,
    )

    # segment 0 的尾样本不能与 segment 1 首样本合批，因此形成一个短 batch。
    assert cycler._epoch_batches == ((0, 1), (2,), (3, 4), (5,))

    # 首样本下标索引应与真实 epoch 计划一一对应。
    assert cycler._epoch_batch_by_start == {
        0: (0, 1),
        2: (2,),
        3: (3, 4),
        5: (5,),
    }

    # 派生预算来自完整计划，不受最后短 batch 影响。
    assert cycler.epoch_step_count == 4
    assert cycler.max_batch_size == 2
    assert cycler.max_continuous_suffix_tokens == 5
    assert cycler._segment_stride == 3


def test_session_training_cycler_seeks_by_real_segmented_batch_step(tmp_path: Path):
    samples = tuple(
        make_sample(
            tmp_path,
            index=index,
            segment_id=segment_id,
        )
        for index, segment_id in enumerate((0, 0, 0, 1, 1, 2))
    )
    cycler = SessionTrainingBatchCycler(
        samples=samples,
        max_context_tokens=128,
        micro_batch_size=2,
    )

    # 第 2 个 batch 位于 compact 后的样本 3，不能按 2 * micro_batch_size 推导成样本 4。
    cycler._last_sample_indices = (0, 1)
    cycler._last_batch_segment_id = 0
    cycler.seek_epoch_step(2)

    assert cycler._cursor == 3
    assert cycler._last_sample_indices == ()
    assert cycler._last_batch_segment_id is None

    # 右端点表示本轮全部 batch 已消费，cursor 应落在样本序列末端哨兵。
    cycler.seek_epoch_step(cycler.epoch_step_count)
    assert cycler._cursor == len(samples)

    # 负数和超过右端点的坐标都不能被取模或截断。
    with pytest.raises(ValueError, match="epoch_step must be in"):
        cycler.seek_epoch_step(-1)
    with pytest.raises(ValueError, match="epoch_step must be in"):
        cycler.seek_epoch_step(cycler.epoch_step_count + 1)


def test_session_training_dataset_fingerprint_is_stable_and_binds_inputs(tmp_path: Path):
    samples = tuple(make_sample(tmp_path, index=index, segment_id=0) for index in range(2))

    fingerprint = session_training_dataset_fingerprint(
        samples,
        max_context_tokens=128,
        micro_batch_size=2,
    )
    repeated = session_training_dataset_fingerprint(
        samples,
        max_context_tokens=128,
        micro_batch_size=2,
    )

    # 相同样本、顺序、文件版本和 batch 约束必须得到相同 SHA-256。
    assert repeated == fingerprint
    assert len(fingerprint) == 64

    # batch 大小会改变 epoch 计划，必须拒绝复用旧 resume 指纹。
    different_batch_plan = session_training_dataset_fingerprint(
        samples,
        max_context_tokens=128,
        micro_batch_size=1,
    )
    assert different_batch_plan != fingerprint

    # 同路径图片被替换后，即使样本对象没有重建，也必须得到新的数据指纹。
    image_path = samples[0].turn.session_dir / samples[0].current_image_path
    image_path.write_bytes(image_path.read_bytes() + b"new-version")
    changed_image = session_training_dataset_fingerprint(
        samples,
        max_context_tokens=128,
        micro_batch_size=2,
    )
    assert changed_image != fingerprint


def make_sample(
        root: Path,
        *,
        index: int,
        segment_id: int,
) -> SessionTrainingSample:
    # 每个样本使用独立图片，便于验证文件版本是否进入数据指纹。
    session_dir = root / "session"
    session_dir.mkdir(exist_ok=True)
    image_name = f"frame_{index:04d}.bin"
    (session_dir / image_name).write_bytes(bytes((index, index + 1)))

    # turn 只填充 planning/fingerprint 所需的稳定元数据，不构造真实 batch tensor。
    turn = SessionTrainingTurn(
        sequence_index=index,
        session_index=0,
        session_dir=session_dir,
        session_id="session-0",
        system_prompt="测试系统提示词",
        source_step=index,
        target_step=index + 1,
        timestamp_ms=index * 100,
        sequence_position_ms=index * 100,
        dt_ms=100,
        task_text="test task",
        assistant_intent_text=None,
        current_input_state={},
        target_input_state={},
        action_space="absolute_pointer",
        action_token_ids=(30 + index,),
        training_mode=TrainingMode(mode="include", source="test"),
        current_frame_path=image_name,
        previous_frame_path=image_name,
        current_image_token_count=1,
        supervision_keyframe=True,
        supervision_reason="test",
    )

    # context=5、target=2、shared prefix=2，因此每行 continuous suffix 固定为 5 token。
    return SessionTrainingSample(
        turn=turn,
        base_context_ids=(10, 11),
        history_state=None,
        current_suffix_ids=(20, 21, 22),
        target_ids=(30, 31),
        continuous_prefix_token_count=2,
        current_context_suffix_token_count=3,
        continuous_suffix_token_count=5,
        current_image_path=image_name,
        continuous_segment_id=segment_id,
    )
