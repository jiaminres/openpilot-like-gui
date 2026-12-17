import pytest
import torch

from tools.diagnostics.qwen38_pearl_rows import add_rows, summarize


def test_nested_text_growth_never_changes_prefix_image_or_reply():
    ids = torch.arange(12).unsqueeze(0)
    mm = torch.zeros_like(ids)
    mm[:, 4:7] = 1
    for extra in (0, 1, 87, 8192):
        more, kinds = add_rows(ids, mm, 3, 9+extra, [20, 21, 22])
        assert more.size(1) == kinds.size(1) == 12+extra
        assert torch.equal(more[:, :8], ids[:, :8])
        assert torch.equal(more[:, -4:], ids[:, -4:])
        assert more[0, 8:8+extra].tolist() == [20+i%3 for i in range(extra)]
        assert torch.equal(kinds.nonzero(), mm.nonzero())
    with pytest.raises(ValueError):
        add_rows(ids, mm, 3, 8, [22])


def test_pct_denominator_and_pair_order():
    rows = [{"baseline":{"time":x},"vision_text_prl":{"time":y}}
            for x, y in [(99, 125), (100, 124), (100, 125), (101, 126)]]
    r = summarize(rows, "time")
    assert r["percent"] == r["extra"] == 25
    assert r["slower"] == 4 and r["base"] == 100 and r["pearl"] == 125
    assert r == summarize(rows[::-1], "time")
    with pytest.raises(ValueError):
        summarize(rows + [{"baseline":{"time":float("nan")},"vision_text_prl":{"time":5}}], "time")
