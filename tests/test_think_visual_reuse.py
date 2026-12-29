"""Teacher/direct rows share encoders, but each row contributes its own gradient."""
from types import SimpleNamespace

import pytest
import torch
from guipilot.models import qwen_gui_vla as gui
from guipilot.action_representation import NATIVE_TEXT_V1


def test_two_visual_paths_match_explicit_row_duplication_and_gradients(monkeypatch):
    class Model:
        prepare_inputs_embeds = gui.GuiVLAModel.prepare_inputs_embeds
        _inject_visual_memory_tokens = gui.GuiVLAModel._inject_visual_memory_tokens

    torch.manual_seed(304)
    text = torch.nn.Embedding(10, 7)
    current = torch.nn.Linear(5, 7, bias=False)
    history = torch.nn.Linear(3, 4, bias=False)
    bridge = torch.nn.Linear(4, 7, bias=False)
    params = tuple(m.weight for m in (text, current, history, bridge))
    observed = []
    model = Model()
    model.qwen = SimpleNamespace(model=object(), get_input_embeddings=lambda: text)
    model.config = SimpleNamespace(gui_frame_memory_pad_id=1, training_mode="joint",
                                   action_representation=NATIVE_TEXT_V1)

    def encode(images):
        observed.append(("history", images.shape[0]))
        return history(images)

    def native(qwen, pixels, grid, embeds):
        observed.append(("current", grid.shape[0]))
        assert pixels.shape[0] == (grid.prod(-1) // 4).sum()
        return current(pixels)

    model.memory_encoder = encode
    model.memory_bridge = lambda x, frame_indices: bridge(x)
    monkeypatch.setattr(gui, "qwen_native_image_embeds", native)
    monkeypatch.setattr(gui, "qwen_placeholder_mask",
                        lambda model, ids, x, **kw: ((ids == 2).unsqueeze(-1).expand_as(x), None))
    ids = torch.tensor([[1, 1, 2, 2, 7], [1, 1, 2, 2, 8], [1, 1, 2, 3, 9]])
    grid = torch.tensor([[1, 2, 4], [1, 2, 4], [1, 2, 2]])
    clips = torch.randn(2, 2, 3)[[0, 0, 1]]
    pixels = torch.randn(3, 5)
    upstream = torch.randn(3, 5, 7)

    def run(sources, x):
        out, _ = gui.prepare_gui_vla_inputs_embeds(
            model, input_ids=ids, history_clips=clips, history_memory_mask=ids == 1,
            frame_indices=torch.tensor([[0, 1], [0, 1], [1, 2]]),
            pixel_values=x, image_grid_thw=grid, position_ids=torch.arange(5),
            vision_sources=sources)
        return out, torch.autograd.grad((out*upstream).sum(), params)

    shared, gradients = run((0, 0, 1), pixels)
    oracle, expected = run((), pixels[[0, 1, 0, 1, 2]])
    assert observed == [("history", 2), ("current", 2), ("history", 3), ("current", 3)]
    torch.testing.assert_close(shared, oracle)
    for got, ref in zip(gradients, expected, strict=True):
        torch.testing.assert_close(got, ref)
    with pytest.raises(ValueError, match="visual branch map"):
        run((0, 2, 2), pixels)
