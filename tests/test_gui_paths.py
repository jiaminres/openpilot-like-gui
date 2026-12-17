from pathlib import Path

from guipilot.config_defaults import gui_work_dir, resolve_gui_path, default_recording_output_dir, default_training_output_dir
from guipilot.config_defaults import runtime_cache_environment


def test_gui_relative_paths_do_not_depend_on_launcher_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_gui_path('recordings/session') == (gui_work_dir()/'recordings/session').resolve()
    assert resolve_gui_path('recordings/session') != (tmp_path/'recordings/session').resolve()


def test_gui_absolute_paths_preserve_user_selected_folder(tmp_path):
    assert resolve_gui_path(tmp_path/'my-data') == (tmp_path/'my-data').resolve()


def test_gui_home_expansion_is_not_treated_as_relative():
    assert resolve_gui_path('~/GuiPilot/session') == (Path.home()/'GuiPilot/session').resolve()


def test_default_outputs_are_absolute_even_without_data_drive(monkeypatch):
    old_is_dir = Path.is_dir
    monkeypatch.setattr(Path, 'is_dir', lambda path: False if path == Path('D:/') else old_is_dir(path))
    assert default_recording_output_dir() == gui_work_dir()/'recordings/session'
    assert default_training_output_dir() == gui_work_dir()/'training/production-session'
    assert default_recording_output_dir().is_absolute()
    assert default_training_output_dir().is_absolute()


def test_runtime_cache_paths_reuse_preflight_locations_without_mutating_input(tmp_path):
    original = {'LOCALAPPDATA': str(tmp_path), 'CUDA_VISIBLE_DEVICES': '-1'}
    result = runtime_cache_environment(original)
    assert result['TRITON_CACHE_DIR'] == str(tmp_path/'GuiPilot/preflight/triton-cache')
    assert result['TORCH_EXTENSIONS_DIR'] == str(tmp_path/'GuiPilot/preflight/torch-extensions')
    assert result['CUDA_VISIBLE_DEVICES'] == '-1'
    assert 'TRITON_CACHE_DIR' not in original


def test_runtime_cache_paths_preserve_user_overrides():
    original = {'TRITON_CACHE_DIR': 'custom/triton', 'TORCH_EXTENSIONS_DIR': 'custom/torch'}
    assert runtime_cache_environment(original) == original
