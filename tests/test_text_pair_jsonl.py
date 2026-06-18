import pytest

from guipilot.data import load_text_pair_jsonl, load_text_pair_samples_jsonl


def test_load_text_pair_jsonl_records(tmp_path):
  path = tmp_path / "samples.jsonl"
  path.write_text(
    '{"context_ids":[1,2],"target_ids":[10,11],"metadata":{"task":"demo"}}\n'
    '\n'
    '{"context_ids":[3],"target_ids":[20]}\n',
    encoding="utf-8",
  )

  records = load_text_pair_jsonl(path)
  samples = load_text_pair_samples_jsonl(path, limit=1)

  assert [record.line_number for record in records] == [1, 3]
  assert records[0].sample.context_ids == (1, 2)
  assert records[0].sample.target_ids == (10, 11)
  assert records[0].metadata == {"task": "demo"}
  assert records[1].metadata == {}
  assert len(samples) == 1
  assert samples[0].target_ids == (10, 11)


def test_load_text_pair_jsonl_rejects_empty_files(tmp_path):
  path = tmp_path / "empty.jsonl"
  path.write_text("\n", encoding="utf-8")

  with pytest.raises(ValueError, match="contains no text-pair records"):
    load_text_pair_jsonl(path)


def test_load_text_pair_jsonl_reports_line_numbers(tmp_path):
  path = tmp_path / "bad.jsonl"
  path.write_text('{"context_ids":[1],"target_ids":[2]}\n{"context_ids":[true],"target_ids":[2]}\n', encoding="utf-8")

  with pytest.raises(ValueError, match="bad.jsonl:2"):
    load_text_pair_jsonl(path)


def test_load_text_pair_jsonl_requires_expected_fields(tmp_path):
  path = tmp_path / "missing.jsonl"
  path.write_text('{"context_ids":[1]}\n', encoding="utf-8")

  with pytest.raises(ValueError, match="missing target_ids"):
    load_text_pair_jsonl(path)
