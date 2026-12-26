"""Isolated real-Tk geometry smoke; never attaches to a running user client."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Tk layout smoke")
@pytest.mark.parametrize("scaling", [1.333333, 2.0])
def test_training_page_real_tk_in_temporary_invisible_window_without_backend(tmp_path, scaling):
    code = r'''
import ast, inspect, json, sys, textwrap, tkinter as tk
from pathlib import Path
from types import SimpleNamespace
from guipilot.config_defaults import TRAINING_DEFAULTS
from guipilot.recorder.desktop_widgets import DesktopUiMixin
from guipilot.recorder.training_page import TrainingPageMixin
from guipilot.recorder.training_resources import ResourceUsage
from guipilot.recorder.training_ui import TRAINING_MODE_LABELS, training_loss_weighting_label_for_value

class LayoutOnly(TrainingPageMixin, DesktopUiMixin):
    def _bind_training_display_config_traces(self): pass
    def _training_sequence_summary(self): return SimpleNamespace(decision_sample_count=100)
    def _latest_training_metric(self):
        return (12, 2., dict(progress_format='sample_cursor', sample_cursor=24, epoch_sample_count=100))
    def start_training(self): raise AssertionError('No training may start in a layout smoke')
    def resume_training(self): raise AssertionError('No training may resume in a layout smoke')
    def stop_training(self): raise AssertionError('No process may be stopped in a layout smoke')

base = Path(sys.argv[1])
metrics_path = base/'metrics.jsonl'
metrics_path.write_text(''.join(json.dumps(dict(step=i, loss=10000. if i%5==0 else 2., metrics=dict(
    supervised_token_count=0 if i%5==0 else 50,
    zero_supervision_fast_path='empty_window' if i%5==0 else None,
    private_prediction_suffix_executed=i%5!=0,
    step_seconds=1.36, train_step_seconds=1.21)))+'\n' for i in range(1,481)),
    encoding='utf-8')
root = tk.Tk()
root.withdraw()
root.tk.call('tk','scaling',float(sys.argv[2]))
root.attributes('-alpha', 0.0)
root.overrideredirect(True)
callback_errors=[]
root.report_callback_exception=lambda _type,value,_trace: callback_errors.append(str(value))
try:
    tk.Frame(root, height=66).pack(fill='x')
    tk.Frame(root, height=34).pack(side='bottom', fill='x')
    page = tk.Frame(root)
    page.pack(fill='both', expand=True)
    app = LayoutOnly()
    app.root, app.training_tab = root, page
    app._closing, app.current_page = False, 'training'
    app.training_process, app.training_page_render_after_id = None, None
    app._training_resource_after = 'test-snapshot'  # Real canvas, no periodic driver queries.
    app._training_resource_usage = (ResourceUsage('GPU 利用率', 97, 100, unit='percent'),
        ResourceUsage('GPU 显存', 29*2**30, 32*2**30),
        ResourceUsage('物理内存', 87*2**30, 128*2**30), ResourceUsage('系统提交', 144*2**30, 200*2**30))
    for name in TRAINING_DEFAULTS.__dataclass_fields__:
        value = getattr(TRAINING_DEFAULTS, name)
        variable = tk.BooleanVar(value=value) if type(value) is bool else tk.StringVar(value=str(value) if value is not None else '')
        setattr(app, 'training_'+name, variable)
    tree = ast.parse(textwrap.dedent(inspect.getsource(TrainingPageMixin._build_training_tab)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id=='self':
            if node.attr.startswith('training_') and not hasattr(app, node.attr):
                setattr(app, node.attr, tk.StringVar(value=''))
    for name, value in dict(training_model_path=str(base/'input-model'), training_output_dir=str(base/'output'),
        training_session_dirs=str(base/'recording'), training_max_context_tokens='32768',
        training_target_epochs='2', training_training_mode_label=TRAINING_MODE_LABELS['action_only'],
        training_loss_weighting_label=training_loss_weighting_label_for_value('uniform'),
        training_metrics_path=str(metrics_path), training_progress_text='', training_status_text='').items():
        if not hasattr(app,name):
            setattr(app,name,tk.StringVar(value=value))
        else:
            getattr(app,name).set(value)
    app._build_training_tab()
    assert "MXFP8" in app.training_compute_label["text"]
    assert not hasattr(app, "training_compute_button")
    assert not hasattr(app, "training_mx_attention_button")
    assert not hasattr(app, "training_pearl_note")
    assert tuple(app.training_train_start_tokens_button['values']) == ('全样本', '仅训练坐标')
    assert not hasattr(app, 'training_mode_menu') and not hasattr(app, 'training_loss_weighting_menu')
    scope_control=app.training_train_start_tokens_button
    original_scope=app.training_supervision_scope_label.get()
    scope_control.configure(state='disabled')
    assert scope_control['state']=='disabled'
    another_scope=next(value for value in scope_control['values'] if value!=original_scope)
    scope_control._select(another_scope)
    assert app.training_supervision_scope_label.get()==original_scope
    assert scope_control._show_menu()=='break'
    app._reset_training_control_buttons()
    assert scope_control['state']=='readonly'
    scope_control._select(another_scope)
    assert app.training_supervision_scope_label.get()==another_scope
    root.deiconify()
    sizes = []
    for width, height in ((1422,912),(1420,880),(1180,760)):
        root.geometry(f'{width}x{height}-20000-20000')
        root.update_idletasks()
        root.update()
        app.render_training_timeline_canvas()
        root.update_idletasks()
        assert app.training_status_box is None
        assert app.training_action_protocol_label is None
        app.training_center_canvas.yview_moveto(0)
        root.update_idletasks()
        for widget in (app.training_start_button, app.training_resume_button, app.training_stop_button,
                       app.training_timeline_canvas):
            assert widget.winfo_ismapped() and widget.winfo_width()>20 and widget.winfo_height()>8
            bottom=widget.winfo_rooty()+widget.winfo_height()
            assert bottom <= page.winfo_rooty()+page.winfo_height()+2, (str(widget), bottom, page.winfo_rooty()+page.winfo_height())
        assert app.training_timeline_canvas.winfo_width() > 400
        assert app.training_timeline_title.cget('text') == '最近日志进度'
        assert app.training_progress_text.get().startswith('最近日志')
        assert '非恢复进度' in app.training_progress_text.get()
        assert app.training_timeline_canvas.winfo_height() >= 88
        progress_bounds=app.training_timeline_canvas.bbox('all')
        assert progress_bounds[3]+4 <= app.training_timeline_canvas.winfo_height(), progress_bounds
        assert app.training_timeline_canvas.winfo_rooty()+app.training_timeline_canvas.winfo_height() < app.training_output_box.winfo_rooty()
        assert app.training_output_box.winfo_width() > 250
        assert app.training_loss_canvas.winfo_width() > 400
        assert app.training_history_scope.get() == 'effective'
        assert app.training_loss_row_vars[-1][0].get() == '479'
        assert app.training_loss_row_vars[-1][3].get() == '2.0000'
        chart_labels=[app.training_loss_canvas.itemcget(item,'text') for item in app.training_loss_canvas.find_all()
            if app.training_loss_canvas.type(item)=='text']
        assert '最新 479' in chart_labels and '有效损失记录（等距）' in chart_labels
        assert '10000' not in chart_labels
        table=app.training_loss_table
        viewport=app.training_center_canvas
        chart = app.training_loss_canvas
        assert chart._inspect_points and len(chart._inspect_points[1]) == 384
        chart.event_generate("<Motion>", x=chart.winfo_width()//2, y=chart.winfo_height()//2)
        root.update()
        hover = chart.find_withtag("hover")
        assert len(hover) >= 4, (chart.bind("<Motion>"), callback_errors)
        assert chart.type(hover[-1]) == "text" and "损失" in chart.itemcget(hover[-1], "text")
        assert chart.bbox("hover")[2] <= chart.winfo_width()
        left, top, right, bottom = chart._inspect_points[0]
        for x in range(left, right+1, 3):
            chart.event_generate("<Motion>", x=x, y=top+10)
        chart.event_generate("<Motion>", x=right, y=top+10)
        ready = tk.BooleanVar(value=False)
        root.after(35, lambda: ready.set(True))
        root.wait_variable(ready)
        assert chart.find_withtag("hover") == hover
        assert "步数  479" in chart.itemcget(hover[-1], "text")
        app._training_loss_drawn = None
        app.render_training_loss_canvas()
        assert chart.find_withtag("hover") and chart.type(chart.find_withtag("hover")[-1]) == "text"
        chart.event_generate("<Motion>", x=left, y=top+10)
        chart.event_generate("<Leave>")
        assert chart._hover_after is None
        root.update_idletasks()
        assert not chart.find_withtag("hover")
        if width == 1420 and float(sys.argv[2]) < 1.4:
            assert viewport.yview() == (0.0, 1.0), (viewport.winfo_height(),
                app.training_center_content.winfo_height(), app.training_timeline_shell.winfo_height(),
                app.training_loss_shell.winfo_height(), table.winfo_reqheight(),
                app.training_resources_shell.winfo_height())
        assert table.winfo_height() >= table.winfo_reqheight(), (table.winfo_height(),table.winfo_reqheight())
        assert app.training_loss_canvas.winfo_height() >= 150
        # Reveal the full table if the smallest viewport needs scrolling;
        # mapped alone does NOT prove that its six data rows are visible.
        bottom=table.winfo_rooty()+table.winfo_height()-viewport.winfo_rooty()
        content_height=app.training_center_content.winfo_height()
        if bottom > viewport.winfo_height()-6:
            viewport.yview_moveto(max(0,(bottom-viewport.winfo_height()+8)/content_height))
            root.update_idletasks()
        for row_number in range(2,8):
            labels=table.grid_slaves(row=row_number)
            assert len(labels)==7
            for label in labels:
                assert label.winfo_height() >= label.winfo_reqheight()
                assert label.winfo_rooty() >= viewport.winfo_rooty()
                assert label.winfo_rooty()+label.winfo_height() <= viewport.winfo_rooty()+viewport.winfo_height(), (row_number,label.winfo_rooty(),label.winfo_height(),viewport.winfo_height())
                assert label.winfo_rooty()+label.winfo_height() <= table.winfo_rooty()+table.winfo_height()
                assert label.winfo_rootx()+label.winfo_width() <= viewport.winfo_rootx()+viewport.winfo_width()
        # Resource/log cards remain fully reachable, not squeezed out.
        viewport.yview_moveto(1)
        root.update_idletasks()
        for widget in (app.training_output_box,app.training_memory_canvas):
            assert widget.winfo_ismapped() and widget.winfo_height()>80
            assert widget.winfo_rooty() >= viewport.winfo_rooty()
            assert widget.winfo_rooty()+widget.winfo_height() <= viewport.winfo_rooty()+viewport.winfo_height()+2
        resource_bounds=app.training_memory_canvas.bbox('all')
        assert resource_bounds[0]>=0 and resource_bounds[1]>=0
        assert resource_bounds[2]<=app.training_memory_canvas.winfo_width()
        assert resource_bounds[3]<=app.training_memory_canvas.winfo_height()
        resource_labels=[app.training_memory_canvas.itemcget(item,'text') for item in app.training_memory_canvas.find_all()
            if app.training_memory_canvas.type(item)=='text']
        assert 'GPU 利用率' in resource_labels and '97%' in resource_labels
        sizes.append([width,height,app.training_timeline_canvas.winfo_width(),app.training_output_box.winfo_width()])
    app.training_history_step.set('12')
    app._jump_training_history()
    row = app.training_loss_row_vars[-1]
    assert (row[0].get(), row[4].get(), row[5].get()) == ('12', '1.21 s', '1.36 s')
    app.training_history_step.set('480')
    app._jump_training_history()
    assert app.training_history_scope.get() == 'all'
    assert row[0].get() == '480' and row[3].get() == '—'
    assert '无模型计算' in app.training_history_status.get()
    app.training_chart_range_control._select(1)
    assert app.training_loss_range.get() == '最近 500 个有效步'
    app.render_training_loss_canvas()
    chart_labels=[app.training_loss_canvas.itemcget(item,'text') for item in app.training_loss_canvas.find_all()
        if app.training_loss_canvas.type(item)=='text']
    assert '步数 1' in chart_labels and '最新 479' in chart_labels
    assert app.training_memory_canvas.find_all()
    app.training_settings_tabs._select(1)
    root.update()
    assert app.training_settings_view.get() == "advanced" and not scope_control.winfo_ismapped()
    assert app.training_start_button.winfo_ismapped()
    app.training_settings_tabs._select(0)
    root.update()
    assert scope_control.winfo_ismapped() and app.training_supervision_scope_label.get() == another_scope
    previous_height = chart.winfo_height()
    app.training_table_toggle._command()
    root.update()
    assert not table.winfo_ismapped() and chart.winfo_height() > previous_height
    app.training_table_toggle._command()
    root.update()
    assert table.winfo_ismapped() and table.winfo_height() >= table.winfo_reqheight()
    # Multiple real GPU rows also grow the card instead of clipping the
    # physical-memory/commit figures at high Windows scaling.
    app._training_resource_usage = (ResourceUsage('GPU 0 利用率', 97, 100, unit='percent'),
        ResourceUsage('GPU 0 显存', 29*2**30, 32*2**30),
        ResourceUsage('GPU 1 利用率', unit='percent'), ResourceUsage('GPU 1 显存'),
        ResourceUsage('物理内存', 87*2**30, 128*2**30), ResourceUsage('系统提交', 144*2**30, 200*2**30))
    app.render_training_memory_canvas()
    root.update()
    root.update_idletasks()
    app.training_center_canvas.yview_moveto(1)
    root.update_idletasks()
    bounds=app.training_memory_canvas.bbox('all')
    assert bounds[0]>=0 and bounds[2]<=app.training_memory_canvas.winfo_width()
    assert bounds[3]<=app.training_memory_canvas.winfo_height(), (bounds,app.training_memory_canvas.winfo_height(),app.training_memory_canvas.cget('height'),app.training_resources_shell.cget('height'),app.training_resources_shell.winfo_height(),app.training_center_content.winfo_height(),app.training_center_content.winfo_reqheight(),app.training_resources_panel.winfo_height())
    assert app.training_memory_canvas.winfo_rooty()>=app.training_center_canvas.winfo_rooty()
    assert app.training_memory_canvas.winfo_rooty()+app.training_memory_canvas.winfo_height()<=app.training_center_canvas.winfo_rooty()+app.training_center_canvas.winfo_height()+2
    app.training_metrics_path.set(str(base/'no-data.jsonl'))
    app.render_training_loss_canvas()
    root.update()
    assert not table.winfo_ismapped() and not app.training_table_toggle.winfo_ismapped()
    assert not chart._inspect_points and not chart.find_withtag("hover")
    app.training_metrics_path.set(str(metrics_path))
    app.render_training_loss_canvas()
    root.update()
    assert table.winfo_ismapped() and app.training_table_toggle.winfo_ismapped()
    assert len(chart._inspect_points[1]) == 384
    assert not (base/'output').exists()
    assert callback_errors == [], callback_errors
    assert 'torch' not in sys.modules
    print(json.dumps(dict(status='layout_only_passed', sizes=sizes, training_started=False)))
finally:
    root.destroy()
'''
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path), str(scaling)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"layout_only_passed"' in result.stdout
