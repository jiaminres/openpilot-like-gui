from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from guipilot.capture import recording_output_lock
from guipilot.recorder.review_annotation import ReviewAnnotationMixin
from guipilot.recorder.review_steps import review_source_is_locked


class Value:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def state(root, *, read_only=False, final=False):
    return SimpleNamespace(session_dir=root, read_only=read_only,
        steps=({'step_index': 10}, {'step_index': 20}, {'step_index': 30}),
        session={'frame_intent_overrides': {}, 'frame_training_overrides': {}},
        screenshot_by_source={0:SimpleNamespace(role='final_result' if final else 'decision_source',
            task_text='canonical task', intention_text='canonical intent')},
        decision_by_source={0:SimpleNamespace(annotation_step=1)})


def app_for(state):
    return SimpleNamespace(review_state=state, selected_step=0, gallery_selection=set(),
                           gallery_keyframes=(0,), status=Value())


MUTATORS = (
    ('_commit_task_ranges', ([],), {'status': 'must not save'}),
    ('insert_task_boundary', (), {}), ('delete_task_boundary', (), {}),
    ('save_current_task_text', (), {}), ('apply_gallery_training_exclude', (), {}),
    ('apply_gallery_training_include', (), {}), ('_apply_gallery_training_mode', ('exclude',), {}),
)


@pytest.mark.parametrize('method,args,kwargs', MUTATORS)
@pytest.mark.parametrize('reason', ['read_only', 'final_result'])
def test_every_public_and_low_level_mutator_rejects_before_memory_or_file_changes(tmp_path, method, args, kwargs, reason):
    source = state(tmp_path, read_only=reason=='read_only', final=reason=='final_result')
    app = app_for(source)
    original = deepcopy(source.session)
    # Deliberately omit dialog/text/range/writer fields: rejection must happen
    # before any mutator body can read or change them.
    assert getattr(ReviewAnnotationMixin, method)(app, *args, **kwargs) is False
    assert source.session == original
    assert not list(tmp_path.iterdir())
    assert app.status.get()


def test_source_becoming_training_locked_after_load_is_detected_without_touching_lock(tmp_path):
    app = app_for(state(tmp_path))
    with recording_output_lock(tmp_path, kind='training-test'):
        path = tmp_path/'recording.lock'
        info = path.stat()
        original = deepcopy(app.review_state.session)
        assert ReviewAnnotationMixin.apply_gallery_training_exclude(app) is False
        assert app.review_state.session == original
        assert (path.stat().st_size, path.stat().st_mtime_ns) == (info.st_size, info.st_mtime_ns)
        assert {p.name for p in tmp_path.iterdir()} == {'recording.lock'}


def test_simultaneous_window_rebuilds_never_lock_each_other_out(tmp_path):
    with ThreadPoolExecutor(max_workers=8) as pool:
        with recording_output_lock(tmp_path, kind="training-test"):
            assert all(pool.map(review_source_is_locked, [tmp_path] * 60))
        lock = tmp_path / "recording.lock"
        before = lock.read_bytes(), lock.stat().st_mtime_ns
        assert not any(pool.map(review_source_is_locked, [tmp_path] * 250))
        assert (lock.read_bytes(), lock.stat().st_mtime_ns) == before


def test_canonical_projection_text_is_used_for_display_and_task_text_edit(tmp_path):
    app = app_for(state(tmp_path))
    app.current_task_text = Value()
    app._task_for_step = lambda _index: {'user_instruction':'wrong source task'}
    ReviewAnnotationMixin.update_current_task_field(app)
    assert app.current_task_text.get() == 'canonical task'
    ranges = [{'start_step':10,'end_step':20,'user_instruction':'first'},
              {'start_step':20,'end_step':31,'user_instruction':'second'}]
    app.current_task_text.set('edited canonical task')
    app._task_ranges = lambda: deepcopy(ranges)
    captured = []
    app._commit_task_ranges = lambda value, **_kwargs: captured.append(value)
    ReviewAnnotationMixin.save_current_task_text(app)
    assert captured[0][0]['user_instruction'] == 'first'
    assert captured[0][1]['user_instruction'] == 'edited canonical task'


def test_gallery_selection_containing_final_result_rejects_the_whole_write(tmp_path):
    source = state(tmp_path)
    source.screenshot_by_source[2] = SimpleNamespace(role='final_result')
    app = app_for(source)
    app.gallery_keyframes, app.gallery_selection = (0, 2), {0, 1}
    original = deepcopy(source.session)
    assert ReviewAnnotationMixin.apply_gallery_training_exclude(app) is False
    assert source.session == original and not list(tmp_path.iterdir())


def test_annotation_edit_is_blocked_while_its_decision_projection_is_reloading(tmp_path):
    source = state(tmp_path)
    app = app_for(source)
    app.review_load_pending_dir = tmp_path
    assert ReviewAnnotationMixin.apply_gallery_training_exclude(app) is False
    assert source.session['frame_intent_overrides'] == {}
    assert '更新决策视图' in app.status.get()


def test_external_event_change_rejects_stale_annotation_mapping_even_without_session_edit(tmp_path):
    from guipilot.decision_review import decision_review_source_versions
    for name in ('session.json', 'steps.jsonl', 'events.jsonl'):
        (tmp_path/name).write_text('{}', encoding='utf-8')
    source = state(tmp_path)
    source.source_versions = decision_review_source_versions(tmp_path)
    app = app_for(source)
    original = deepcopy(source.session)
    (tmp_path/'events.jsonl').write_text('{}\n{}\n', encoding='utf-8')
    assert ReviewAnnotationMixin.apply_gallery_training_exclude(app) is False
    assert source.session == original
    assert '外部改变' in app.status.get()
