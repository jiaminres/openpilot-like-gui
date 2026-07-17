import pytest

from guipilot.training.metrics import (
  TrainingMetricsJsonlWriter,
  TrainingMetricsRecord,
  format_training_metrics_bottleneck_summary,
  load_training_metrics_jsonl,
  profile_stage_group_name,
  summarize_training_metrics_bottlenecks,
)


def test_training_metrics_jsonl_writer_roundtrip(tmp_path):
  path = tmp_path / "metrics.jsonl"

  with TrainingMetricsJsonlWriter(path, append=False) as writer:
    writer.write(
      TrainingMetricsRecord(
        run="qwen_lora_resident_training_loop",
        step=1,
        loss=2.5,
        metrics={
          "trainable_parameter_policy": "lora_qkv_plus_resident_non_backbone",
          "resident_chunk_layers": 1,
          "checkpoint_path": tmp_path / "checkpoint.pt",
        },
      )
    )

  records = load_training_metrics_jsonl(path)

  assert len(records) == 1
  assert records[0]["schema"] == "guipilot.training_metrics"
  assert records[0]["version"] == 1
  assert records[0]["run"] == "qwen_lora_resident_training_loop"
  assert records[0]["step"] == 1
  assert records[0]["loss"] == 2.5
  assert records[0]["metrics"]["resident_chunk_layers"] == 1
  assert records[0]["metrics"]["checkpoint_path"].endswith("checkpoint.pt")


def test_training_metrics_jsonl_writer_appends(tmp_path):
  path = tmp_path / "metrics.jsonl"

  with TrainingMetricsJsonlWriter(path, append=False) as writer:
    writer.write(TrainingMetricsRecord(run="run", step=1, loss=1.0, metrics={}))
  with TrainingMetricsJsonlWriter(path, append=True) as writer:
    writer.write(TrainingMetricsRecord(run="run", step=2, loss=0.5, metrics={}))

  assert [record["step"] for record in load_training_metrics_jsonl(path)] == [1, 2]


def test_training_metrics_writer_preserves_training_error_when_close_fails(tmp_path):
  class FailingCloseWriter(TrainingMetricsJsonlWriter):
    def close(self):
      super().close()
      raise RuntimeError("metrics close failed")

  with pytest.raises(ValueError, match="primary training failure") as raised:
    with FailingCloseWriter(tmp_path / "metrics.jsonl", append=False):
      raise ValueError("primary training failure")

  assert any("metrics close failed" in note for note in raised.value.__notes__)


def test_training_metrics_rejects_invalid_records(tmp_path):
  path = tmp_path / "bad.jsonl"
  path.write_text('{"schema":"wrong","version":1,"step":1,"loss":1.0,"metrics":{}}\n', encoding="utf-8")

  with pytest.raises(ValueError, match="unsupported metrics schema"):
    load_training_metrics_jsonl(path)


def test_training_metrics_bottleneck_summary_ranks_profile_stages():
  records = [
    {
      "step": 1,
      "loss": 3.0,
      "time_unix": 100.0,
      "metrics": {
        "step_seconds": 10.0,
        "train_step_seconds": 8.0,
        "profile": {
          "stage_seconds": {
            "train_step.backward": 6.0,
            "train_step.loss": 1.0,
          }
        },
      },
    },
    {
      "step": 2,
      "loss": 2.5,
      "time_unix": 113.0,
      "metrics": {
        "step_seconds": 11.0,
        "train_step_seconds": 9.0,
        "profile": {
          "stage_seconds": {
            "train_step.backward": 7.0,
            "continuous_cache_prepare": 2.0,
          }
        },
      },
    },
  ]

  summary = summarize_training_metrics_bottlenecks(records, top_n=2)
  rendered = format_training_metrics_bottleneck_summary(summary)

  assert summary["step_seconds"]["mean"] == 10.5
  assert summary["wall_record_interval_seconds"]["mean"] == 13.0
  assert summary["wall_minus_reported_step_seconds"]["mean"] == 2.0
  assert summary["profile_record_count"] == 2
  assert summary["stage_top"][0]["name"] == "train_step.backward"
  assert summary["stage_top"][0]["total_seconds"] == 13.0
  assert summary["stage_group_top"][0]["name"] == "train_step.backward"
  assert "train_step.backward: total=13.000s" in rendered


def test_training_metrics_bottleneck_summary_groups_detailed_layer_stages():
  records = [
    {
      "step": 1,
      "loss": 3.0,
      "time_unix": 100.0,
      "metrics": {
        "step_seconds": 10.0,
        "profile": {
          "stage_seconds": {
            "train_step.layers.train.grad.layer_0.linear_attention.token_mixer": 2.0,
            "train_step.layers.train.grad.layer_1.linear_attention.token_mixer": 3.0,
            "train_step.layers.train.grad.layer_1.linear_attention.mlp": 1.0,
          }
        },
      },
    },
  ]

  summary = summarize_training_metrics_bottlenecks(records, top_n=3)
  rendered = format_training_metrics_bottleneck_summary(summary)

  assert profile_stage_group_name("train_step.layers.train.grad.layer_7.full_attention.token_mixer") == (
    "train_step.layers.train.grad.layer.*.full_attention.token_mixer"
  )
  assert summary["stage_group_top"][0]["name"] == "train_step.layers.train.grad.layer.*.linear_attention.token_mixer"
  assert summary["stage_group_top"][0]["total_seconds"] == 5.0
  assert "stage_group_top:" in rendered
  assert "layer.*.linear_attention.token_mixer: total=5.000s" in rendered


def test_training_metrics_bottleneck_summary_marks_missing_profile():
  records = [
    {"step": 1, "loss": 1.0, "time_unix": 10.0, "metrics": {"step_seconds": 4.0}},
    {"step": 2, "loss": 0.9, "time_unix": 25.0, "metrics": {"step_seconds": 5.0}},
  ]

  summary = summarize_training_metrics_bottlenecks(records)
  rendered = format_training_metrics_bottleneck_summary(summary)

  assert summary["profile_record_count"] == 0
  assert "no_profile_stage_seconds" in summary["notes"]
  assert "wall_record_interval_exceeds_reported_step_seconds" in summary["notes"]
  assert "notes=no_profile_stage_seconds,wall_record_interval_exceeds_reported_step_seconds" in rendered
