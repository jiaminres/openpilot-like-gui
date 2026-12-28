"""Cross-observation cache equivalence and generation behavior, with an optional tiny CUDA model."""
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from guipilot.action_representation import NATIVE_TEXT_V1
from guipilot.actions import GuiActionTokenController, GuiActionDecodeConfig
from guipilot.actions.decoder import GuiActionLogitsRequest
from guipilot.executor.keyboard_mouse import DryRunKeyboardMouseExecutor
from tests.mission_stub import StubWindowModel
from guipilot.inference.runtime import GuiAgentRuntimeConfig
from guipilot.mission.advisor import Advisor, RescueSettings
from guipilot.mission.history import History, fork_dynamic_cache
from guipilot.mission.runner import Mission, Progress, Stuck, Telemetry, decode_pairs, InvalidReply
from guipilot.mission.timeline import Cut
from guipilot.window_actions import WindowEvent, WindowState, encode_window_actions, WINDOW_END_ID


class Tokenizer:
    def encode(self, text, **_):
        return [1000 + c for c in text.encode()]

    def decode(self, ids, **_):
        return " ".join(map(str, ids))


def config(device="cpu", limit=32768):
    return GuiAgentRuntimeConfig.from_text(
        tokenizer=Tokenizer(), system_prompt="system", task_text="沿主线前进", device=device,
        action_representation=NATIVE_TEXT_V1, max_history_prefix_tokens=limit,
        decode_config=GuiActionDecodeConfig(max_steps=64, stop_at_message_end=True))


def example():
    return Cut(encode_window_actions(
        [WindowEvent(0, "key_down", "A"), WindowEvent(125, "key_up", "A")],
        window_ms=500, exact_offsets=True).token_ids[:-1],
        encode_window_actions([], window_ms=320, exact_offsets=True).token_ids[:-1], pending_ms=320)


def test_cache_fork_isolates_linear_and_full_updates():
    from transformers.cache_utils import DynamicCache, LinearAttentionLayer, DynamicLayer

    linear, full = LinearAttentionLayer(), DynamicLayer()
    cache = DynamicCache()
    cache.layers = [linear, full]
    linear.update_conv_state(torch.ones(1, 8, 4))
    linear.update_recurrent_state(torch.ones(1, 2, 3, 4))
    kv = torch.ones(1, 2, 4, 4)
    full.update(kv, kv.clone())
    child = fork_dynamic_cache(cache)
    assert child.layers[1].keys.data_ptr() == full.keys.data_ptr()
    child.layers[1].update(kv, kv)
    child.layers[0].conv_states.zero_()
    child.layers[0].recurrent_states.zero_()
    assert full.keys.shape[-2] == 4 and child.layers[1].keys.shape[-2] == 8
    assert linear.conv_states.min() == 1 and linear.recurrent_states.min() == 1


def tiny_execution_model(joint, device="cuda"):
    from guipilot.models.qwen3_5_moe_local import (
        GuiPilotQwen3_5MoeForConditionalGeneration, LocalQwen3_5MoeConfig)
    from guipilot.models.qwen_gui_vla import GuiVLAModel, GuiVLAModelConfig

    torch.manual_seed(612)
    spec = LocalQwen3_5MoeConfig({
        "model_type": "qwen3_5", "image_token_id": 248056, "vision_start_token_id": 248053,
        "vision_end_token_id": 248054, "video_token_id": 248057,
        "text_config": {
            "model_type": "qwen3_5_text", "dtype": "bfloat16", "vocab_size": 248320,
            "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 32, "linear_value_head_dim": 32,
            "linear_num_key_heads": 1, "linear_num_value_heads": 2, "max_position_embeddings": 4096,
            "layer_types": ["linear_attention", "full_attention"], "attention_dropout": 0.,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.,
                                "partial_rotary_factor": 1., "mrope_section": [6, 5, 5]}},
        "vision_config": {"depth": 1, "hidden_size": 64, "intermediate_size": 128,
                          "num_heads": 2, "num_position_embeddings": 64, "out_hidden_size": 64,
                          "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
                          "in_channels": 3, "deepstack_visual_indexes": []}})
    qwen = GuiPilotQwen3_5MoeForConditionalGeneration(spec)
    from guipilot.models.openpilot_like_vision import OpenpilotLikeVisionConfig, VisualMemoryBridgeConfig
    model = GuiVLAModel(qwen, config=GuiVLAModelConfig(
        training_mode="joint" if joint else "action_only", action_representation=NATIVE_TEXT_V1,
        vision=OpenpilotLikeVisionConfig(
            image_width=64, image_height=32, stem_channels=32, stage0_blocks=1,
            stage1_channels=32, stage1_blocks=1, stage2_channels=64, stage2_blocks=1, stage2_heads=2,
            stage3_channels=64, stage3_blocks=1, stage3_heads=2, output_hidden_dim=64, encoder_mlp_dim=128),
        bridge=VisualMemoryBridgeConfig(memory_hidden_dim=64, bridge_hidden_dim=128, qwen_hidden_dim=64),
        final_vocab_size=248320, gui_base_vocab_size=248320), resize_qwen_vocab=False)
    model.to(device).eval()
    if device == "cuda":
        model.bfloat16()
    for param in model.parameters():
        if param.ndim > 1:
            param.normal_(0., .02)
    model.qwen.model.language_model.layers[0].linear_attn.A_log.fill_(-2)
    model.training_mode = model.config.training_mode
    model.action_protocol = None
    return model, spec


@pytest.mark.skipif(not torch.cuda.is_available(), reason="production Flash/FLA requires CUDA")
@pytest.mark.parametrize("joint", [False, True])
@torch.inference_mode()
def test_real_tiny_gpu_cache_matches_full_rebuild(joint, request):
    model, spec = tiny_execution_model(joint)
    qwen = model.qwen
    if joint:
        model = _rolling_model(model, spec, request)
    h = History(config("cuda"), model)
    for step in range(3):
        frame = np.full((64, 128, 3), 80+step, dtype=np.uint8)
        cut = example() if step else Cut()
        h.observe(frame, step, cut)
        full = History(config("cuda"), model)
        full.turns.extend(h.turns)
        full.length = h.length
        expected = full.provider(model, frame, cut)
        actual = h.provider(model, frame, cut, local_qwen=qwen.model)
        assert bool(h.reused) == (step > 0)
        for ids in ((), (357,), (357, 20)):
            req = GuiActionLogitsRequest("test", ids, ())
            a, b = actual(req).float(), expected(req).float()
            assert torch.isfinite(a).all() and a.std() > 1.e-4
            cosine = torch.nn.functional.cosine_similarity(a, b, dim=0)
            print(step, len(ids), float(cosine), float((a-b).abs().max()))
            assert cosine > .999
            assert h.cache.get_seq_length() == h.length


@pytest.mark.parametrize("version", [None, 4, 5, 6, 7])
@pytest.mark.parametrize("intent", [None, "回城交付任务"])
def test_window_history_matches_training_including_explicit_slots_and_current_prefix(intent, version):
    from guipilot.capture.preprocess import rgb_to_yuv420_6ch, rgb_frame_to_qwen_native_image_features
    from guipilot.data.session_training import (
        history_entry_from_completed_turn, task_history_entry, message_start_ids,
        current_observation_content_ids, tool_response_message_ids,
    )
    from guipilot.inference.conversation import system_message_ids

    cfg = config()
    model = SimpleNamespace(training_mode="joint", action_protocol=None, sample_contract={"version": version})
    h = History(cfg, model)
    assert h.fixed[slice(*h.task_range)] == tuple(cfg.tokenizer.encode(cfg.task_text))
    a, b = np.zeros((64, 96, 3), dtype=np.uint8), np.full((64, 96, 3), 33, dtype=np.uint8)
    cut = example()
    h.observe(a, 0, Cut())
    if intent:
        h.previous_intention_ids = tuple(cfg.tokenizer.encode(intent+"\n"))
    h.observe(b, 1, cut)
    assert not h.previous_intention_ids
    provider = h.provider(lambda **kwargs: None, b, cut)
    tok = cfg.tokenizer
    turn = SimpleNamespace(current_frame_path="a", result_frame_path="b", prediction_window_ms=500, task_text=cfg.task_text,
                           sequence_index=0, executed_history_ids=cut.executed_ids, assistant_intent_text=intent)
    options = dict(action_representation=NATIVE_TEXT_V1, legacy_gui_wrappers=version in (4, 5))
    trained = history_entry_from_completed_turn(tok, turn, include_visual_memory=True, **options)
    base = (system_message_ids(tok, cfg.system_prompt)
            + task_history_entry(tok, cfg.task_text, **options).ids)
    observation = current_observation_content_ids(rgb_frame_to_qwen_native_image_features(b).image_token_count)
    target = (base + trained.ids + tool_response_message_ids(tok, observation)
              + message_start_ids(tok, "assistant") + cut.prefix_ids)
    assert provider.prompt_token_ids == target
    assert provider.history_memory_positions == (len(base)+trained.visual_memory_positions[0],)
    assert np.array_equal(provider.history_clips[0, 0].numpy(), rgb_to_yuv420_6ch(a))
    assert provider.frame_indices == (0,)
    assert h.length == len(base) + len(trained.ids)


def test_compact_retains_goal_and_clears_cache_at_whole_turns():
    cfg = config(limit=260)
    model = SimpleNamespace(training_mode="action_only", action_protocol=None)
    h = History(cfg, model)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    h.observe(frame, 0, Cut())
    for i in range(1, 35):
        h.observe(frame, i, example())
        assert h.length <= 260
    assert len(h.turns) < 34 and h.turns[-1].index == 33
    assert len(h.fixed) + sum(len(t.ids) for t in h.turns) == h.length


def test_static_scene_without_repeated_actions_is_not_a_stall():
    p = Progress()
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    for i in range(20):
        p.check(frame, str(i))
    with pytest.raises(Stuck):
        for i in range(12):
            p.check(frame, ("walk", "back")[i % 2])


def test_known_prefix_does_not_count_against_generated_tokens():
    tokens = [357, 20, WINDOW_END_ID]
    observed = []
    def provider(request):
        observed.append(request.prefix_token_ids)
        result = torch.zeros(248320)
        result[tokens[len(observed)-1]] = 1
        return result
    metrics = Telemetry(Mock())
    metrics.begin(1, 0)
    groups, _ = decode_pairs(provider, Tokenizer(), example(), config(), check=Mock(), telemetry=metrics)
    assert observed == [(), (357,), (357,20)]
    assert len(groups) == 1 and groups[0].events[0].value == "A"
    assert metrics.calls == 3


def test_short_stream_does_not_authorize_partial_execution():
    metrics = Telemetry(Mock())
    metrics.begin(1, 0)
    with pytest.raises(InvalidReply):
        decode_pairs(lambda request: torch.tensor([1.]), Tokenizer(), Cut(), config(),
                     check=Mock(), telemetry=metrics)


def test_subtask_text_is_emitted_once_and_cannot_trigger_input():
    class TextTokens(Tokenizer):
        def decode(self, ids, **kwargs):
            return "".join({115: "<think>", 116: "示例：\n", 357: " A", 20: "5",
                            117: "</think>", 118: " 打开菜单\n"}
                           .get(i, "?") for i in ids)

    metrics = Telemetry(Mock())
    metrics.begin(1, 0)
    tokens = [115, 116, 357, 20, 117, 118, 357, 20, WINDOW_END_ID]
    def provider(request):
        logits = torch.zeros(WINDOW_END_ID+1)
        logits[tokens[len(request.prefix_token_ids)]] = 1
        return logits
    dispatched = []
    groups, answer = decode_pairs(provider, TextTokens(), Cut(), config(), check=Mock(), telemetry=metrics,
                                  dispatch=dispatched.append)
    assert dispatched == list(groups)
    assert "示例" not in answer and "<think>" not in answer
    assert metrics.intention_ids == tuple(TextTokens().encode("打开菜单\n"))
    assert [c.kwargs["text"] for c in metrics.emit.call_args_list if c.args[0] == "intent"] == ["打开菜单"]
    assert len(groups) == 1 and groups[0].duration_ms == 125
    assert len(groups[0].events) == 1 and groups[0].events[0].kind == "key_down"


def test_disabled_thinking_skips_only_the_opening_choice_and_never_adds_empty_tags():
    from dataclasses import replace
    from guipilot.subtask_text import THINK_OPEN_ID
    tokens = [357, 20, WINDOW_END_ID]
    def provider(request):
        logits = torch.zeros(THINK_OPEN_ID+2)
        logits[tokens[len(request.prefix_token_ids)]] = 1
        if not request.prefix_token_ids:
            logits[THINK_OPEN_ID] = 2
        return logits
    metrics = Telemetry(Mock())
    metrics.begin(1, 0)
    groups, _ = decode_pairs(provider, Tokenizer(), Cut(), replace(config(), allow_thinking=False),
                             check=Mock(), telemetry=metrics)
    assert metrics.stream_ids == tokens and not metrics.intention_ids
    assert len(groups) == 1


def test_mission_decodes_and_dispatches_each_action_once():
    events = []
    model = StubWindowModel()
    cfg = config()
    cfg.tokenizer.decode = model.decode
    output = DryRunKeyboardMouseExecutor()
    output.assert_safe_target = Mock()
    advisor = Advisor(RescueSettings())
    job = Mission(model=model, executor=output, controller=GuiActionTokenController(), config=cfg,
                  capture=lambda _: np.zeros((32, 32, 3), dtype=np.uint8),
                  emit=lambda event, **fields: events.append(dict(event=event, **fields)),
                  cancel=threading.Event(), window_ms=500, advisor=advisor)
    assert job.run(observations=3) == "observation_limit"
    output.assert_safe_target.assert_called()
    actions = [e["action"] for e in events if e["event"] == "action"]
    assert sum("按下 RIGHT" in s for s in actions) == sum("松开 RIGHT" in s for s in actions) == 1
    assert any("定位" in s and "左键" in s for s in actions)
    assert advisor.used == 0 and not output.keys_down and not output.mouse_buttons_down


@pytest.mark.parametrize("advice, expected", [("suggest","observation_limit"), ("complete","advisor_complete"),
                                              ("blocked","needs_user")])
def test_real_mission_rescue_is_bounded_temporary_and_never_a_keyboard_driver(advice, expected):
    model = StubWindowModel()
    output = DryRunKeyboardMouseExecutor()
    output.assert_safe_target = Mock()
    events, goals, when_requested = [], [], []
    cancel = threading.Event()

    def post(payload, timeout):
        assert not output.keys_down and not output.mouse_buttons_down
        when_requested.append(job.step)
        assert "input_image" not in str(payload)
        return {"status":"completed", "output":[{"role":"assistant", "type":"message", "content":[
            {"type":"output_text","text": json.dumps({"status":advice, "message":"查看小地图"})}]}]}

    def capture(_):
        goals.append(job.config.task_text)
        return np.zeros((32, 32, 3), dtype=np.uint8)

    def log(kind, **fields):
        events.append((kind, fields))

    cfg = config()
    cfg.tokenizer.decode = model.decode
    job = Mission(model=model, executor=output, controller=GuiActionTokenController(), config=cfg,
                  capture=capture, emit=log, cancel=cancel, window_ms=500,
                  advisor=Advisor(RescueSettings("text"), post=post))
    job.progress.check = Mock(side_effect=Stuck("卡住"))
    assert job.run(observations=6) == expected
    assert when_requested == [1]
    assert not any(k=="action" and f["step"] == 1 for k,f in events)
    assert all(cfg.task_text in goal for goal in goals)
    if advice == "suggest":
        assert len(goals) == 6 and all("查看小地图" in g for g in goals[1:5])
        assert goals[-1] == cfg.task_text
        assert any(k=="hint_expired" for k, _ in events)
    else:
        assert len(goals) == 1 and all(k != "action" for k, _ in events)


def _rolling_model(model, spec, request):
    from guipilot.training.layers import parameter_layer_index
    from guipilot.training.resident_window import LayerWindowResidentManager
    from guipilot.training.parameter_store import CpuMasterParameterStore
    from guipilot.training.schedule import TrainingScheduleConfig

    model.requires_grad_(False)
    names = tuple(name for name, _ in model.named_parameters() if parameter_layer_index(name) is not None)
    stores = {i: CpuMasterParameterStore.from_model(model,
        names=tuple(n for n in names if parameter_layer_index(n) == i),
        dtype=torch.bfloat16, bucket_by_layer=True) for i in range(2)}
    schedule = TrainingScheduleConfig(num_layers=2, max_resident_layers=1,
                                      resident_bucket_slots=1, layer_types=spec.text_config.layer_types)
    for store in stores.values():
        store.evict_from_model(model, store.names)
    manager = LayerWindowResidentManager(model, schedule, lambda window: (stores[window.index], None),
                                         device="cuda", dtype=torch.bfloat16)
    request.addfinalizer(manager.close)

    class Rolling:
        action_protocol = None
        training_mode = "joint"
        supports_cpu_history_clips = True
        def __call__(self, **kwargs):
            return model(resident_controller=manager, **kwargs)
    return Rolling()

def test_virtual_one_hour_queue_is_bounded_with_exactly_eight_edges_per_second():
    from guipilot.mission.timeline import Ledger
    cfg = config(limit=32768)
    h = History(cfg, SimpleNamespace(training_mode="joint", action_protocol=None))
    frame = np.zeros((8, 16, 3), dtype=np.uint8)
    ledger, sent, compact, previous = Ledger(), 0, 0, 0
    groups = encode_window_actions(
        (WindowEvent(0, "key_down", "A"), WindowEvent(125, "key_up", "A"),
         WindowEvent(250, "key_down", "B"), WindowEvent(375, "key_up", "B")),
        window_ms=500, exact_offsets=True).groups
    for step in range(7200):
        t = 500 * step
        observe = max(0, t - 320)
        while ledger.pending and ledger.pending[0][0] < observe:
            ledger.commit(ledger.pending[0][0])
            sent += 1
        cut = ledger.observe(observe)
        assert cut.pending_ms == (320 if step else 0)
        assert cut.state == WindowState()
        h.observe(frame, step, cut)
        assert h.length <= 32768
        compact += int(h.length < previous)
        previous = h.length
        ledger.append(t, groups, step)
        assert len(ledger.pending) <= 6
    while ledger.pending:
        ledger.commit(ledger.pending[0][0])
        sent += 1
    assert ledger.end == 3600000 and sent == 28800
    assert compact > 1 and ledger.current == WindowState()
    assert cfg.task_text == h.config.task_text

def test_rolling_loader_leaves_persistent_lora_alone(tmp_path):
    from safetensors.torch import save_file
    from guipilot.training.resident_window import build_qwen_safetensors_resident_manager
    from guipilot.training.schedule import TrainingScheduleConfig
    from guipilot.models.qwen_lora import LoRALinear
    from torch import nn

    model = nn.Module()
    model.qwen = nn.Module()
    model.qwen.model = nn.Module()
    lm = model.qwen.model.language_model = nn.Module()
    lm.layers = nn.ModuleList([nn.Module(), nn.Module()])
    for layer in lm.layers:
        layer.q_proj = LoRALinear(nn.Linear(32, 32, bias=False), rank=4)
    state = {key.removeprefix("qwen."):p.detach().clone() for key, p in model.named_parameters()}
    pointers = [layer.q_proj.lora_a.data_ptr() for layer in lm.layers]
    save_file(state, str(tmp_path/"w.safetensors"))
    (tmp_path/"model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {key:"w.safetensors" for key in state}}))
    for layer in lm.layers:
        layer.q_proj.weight = nn.Parameter(torch.empty((32,32), device="meta"), requires_grad=False)
    manager = build_qwen_safetensors_resident_manager(
        model, model_path=tmp_path, schedule=TrainingScheduleConfig(
            num_layers=2, max_resident_layers=1, resident_bucket_slots=1,
            layer_types=("linear_attention","full_attention")), device="cpu", dtype=torch.float32)
    try:
        for i in (0,1,0):
            manager.ensure_layer_resident(i)
            assert not lm.layers[i].q_proj.weight.is_meta
            assert lm.layers[1-i].q_proj.weight.is_meta
            assert pointers == [layer.q_proj.lora_a.data_ptr() for layer in lm.layers]
    finally:
        manager.close()
    assert pointers == [layer.q_proj.lora_a.data_ptr() for layer in lm.layers]
