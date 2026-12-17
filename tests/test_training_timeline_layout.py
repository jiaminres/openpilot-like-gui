"""Fake Canvas geometry only; no desktop window or GUI automation."""
import ast
import inspect
import math
import textwrap
from types import SimpleNamespace
import unicodedata

import pytest

from guipilot.recorder.training_page import TrainingPageMixin


class Value:
    def set(self, value):
        self.value = value


class RequestedHeight:
    def __init__(self, height):
        self.height, self.writes = height, []

    def cget(self, name):
        assert name == "height"
        return self.height

    def configure(self, **values):
        self.writes.append(values)
        self.height = values["height"]


class Canvas(RequestedHeight):
    def __init__(self, width, *, scale=1.):
        super().__init__(88)
        self.width, self.scale = width, scale
        self.text = {}
        self.lines, self.ovals = [], []

    def winfo_width(self):
        return self.width

    def delete(self, *_args):
        self.text.clear()
        self.lines.clear()
        self.ovals.clear()

    def create_line(self, *args, **kwargs):
        self.lines.append((args, kwargs))

    def create_oval(self, *args, **kwargs):
        self.ovals.append((args, kwargs))

    def create_text(self, x, y, **options):
        key = len(self.text)+1
        self.text[key] = (x, y, options)
        return key

    def bbox(self, key):
        x, y, options = self.text[key]
        wrap = options.get("width")
        text_widths = [sum(2 if unicodedata.east_asian_width(char) in "WF" else 1
                           for char in line)*7*self.scale for line in options["text"].split("\n")]
        lines = sum(max(1, math.ceil(width/wrap)) if wrap else 1 for width in text_widths)
        width = min(max(text_widths), wrap) if wrap else max(text_widths)
        height = lines*(18 if options["font"][1] == 10 else 14)*self.scale
        anchor = options.get("anchor", "center")
        top = y if anchor in {"nw", "ne", "n"} else y-height/2
        left = x if anchor in {"nw", "w"} else x-width if anchor in {"ne", "e"} else x-width/2
        return tuple(map(math.ceil, (left, top, left+width, top+height)))


@pytest.mark.parametrize("width,scale", [(520, 1.), (260, 1.), (260, 1.5), (520, 1.5)])
def test_single_flat_progress_fits_narrow_and_scaled_layout_without_circular_marker(width, scale):
    canvas, shell = Canvas(width, scale=scale), RequestedHeight(144)
    value = Value()
    metrics = dict(progress_format="sample_cursor", sample_cursor=984, epoch_sample_count=15276,
                   target_steps=4058, completed_epochs=0)
    app = SimpleNamespace(
        training_timeline_canvas=canvas, training_timeline_shell=shell,
        training_progress_text=value, _latest_training_metric=lambda: (491, 6.925, metrics),
        training_process=SimpleNamespace(poll=lambda: None),
        _training_target_epochs_int=lambda: 2,
        _training_sequence_summary=lambda: None,
    )
    TrainingPageMixin.render_training_timeline_canvas(app)
    assert len(canvas.text) == 3 and canvas.ovals == []
    assert len(canvas.lines) == 2
    background, filled = canvas.lines
    assert (filled[0][2]-filled[0][0])/(background[0][2]-background[0][0]) == pytest.approx(984/(15276*2))
    for key in canvas.text:
        bounds = canvas.bbox(key)
        assert 0 <= bounds[0] and bounds[2] <= width
        assert bounds[3]+8 <= canvas.height
    primary = next(key for key, (_x, y, opts) in canvas.text.items() if y == 4 and opts["anchor"] == "nw")
    secondary = next(key for key, (_x, y, _opts) in canvas.text.items() if y == 56)
    assert canvas.bbox(primary)[3] < 36  # before the flat bar
    assert canvas.bbox(secondary)[1] > 44
    assert "已处理 984 / 30,552 个样本" in value.value and "已完成 0 / 2 轮" in value.value
    assert all("Adam" not in item[2]["text"] and "当前" != item[2]["text"] for item in canvas.text.values())

    # Configure redraws of unchanged content must not continually grow the card.
    canvas.writes.clear()
    shell.writes.clear()
    TrainingPageMixin.render_training_timeline_canvas(app)
    assert canvas.writes == shell.writes == []


def test_initial_unlaid_canvas_does_not_use_invalid_geometry():
    canvas = Canvas(1)
    app = SimpleNamespace(training_timeline_canvas=canvas, _latest_training_metric=lambda: None,
                          _update_training_status_box=lambda _latest: None)
    TrainingPageMixin.render_training_timeline_canvas(app)
    assert not canvas.text and not canvas.writes


def test_same_output_restart_does_not_show_old_uncommitted_tail_as_new_stage_progress():
    canvas, shell, value = Canvas(520), RequestedHeight(144), Value()
    row = (252, 1., {"sample_cursor": 600, "epoch_sample_count": 500,
        "checkpoint_dataset_label": "old-samples", "data_phase_id": "old"})
    app = SimpleNamespace(training_timeline_canvas=canvas, training_timeline_shell=shell,
        training_progress_text=value, _latest_training_metric=lambda: row,
        training_process=SimpleNamespace(poll=lambda: None), _training_target_epochs_int=lambda: 1,
        _training_sequence_summary=lambda: None,
        _training_source_rebind_snapshot=SimpleNamespace(restart_data_phase=True, global_step=250,
            source_metadata=SimpleNamespace(training_state={"data_phase_id": "old"})))
    TrainingPageMixin.render_training_timeline_canvas(app)
    assert "阶段步数：0" in value.value and "600" not in value.value
    row = (251, 2., {"sample_cursor": 2, "epoch_sample_count": 200,
        "checkpoint_dataset_label": "new-samples", "data_phase_id": "new", "phase_step": 1})
    TrainingPageMixin.render_training_timeline_canvas(app)
    assert "已处理 2 / 200 个样本" in value.value


def test_built_card_has_one_compact_progress_canvas_and_no_status_sidebar():
    tree = ast.parse(textwrap.dedent(inspect.getsource(TrainingPageMixin._build_training_tab)))
    canvas_height = shell_height = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        names = {item.attr for target in node.targets for item in ast.walk(target) if isinstance(item, ast.Attribute)}
        tuple_names = {item.id for target in node.targets for item in ast.walk(target) if isinstance(item, ast.Name)}
        height = next((item.value.value for item in node.value.keywords
                       if item.arg == "height" and isinstance(item.value, ast.Constant)), None)
        if "training_timeline_canvas" in names:
            canvas_height = height
        if "timeline_shell" in tuple_names:
            shell_height = height
    assert canvas_height == 88 and shell_height == 144
    source = inspect.getsource(TrainingPageMixin._build_training_tab)
    assert 'text="状态与产物' not in source and "right_shell" not in source
    assert 'textvariable=self.training_progress_text' not in source
    assert "self.training_status_box = None" in source
    assert "self.training_memory_canvas = tk.Canvas(" in source
