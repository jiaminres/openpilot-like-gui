"""Offline, single-stream Qwen3.8 FP8 benchmark. No desktop IO or actuator.

Use the original checkpoint layouts, HF decoder blocks and FLA. The test-only
attention adapter writes into a bounded FlashAttention KV cache. No LoRA is
merged. Embed lookup is on CPU so the 248320-row input table need not occupy
GPU memory. The vision tower, lm_head, attention states and outputs are BF16
or their native floating-point compute type, not misreported as FP8.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import statistics
import sys
import threading
import time
from types import MethodType, SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from guipilot.config_defaults import runtime_cache_environment

os.environ.update(runtime_cache_environment())
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
from PIL import Image
import torch
from torch import nn
from safetensors import safe_open
from transformers import Qwen3_5Config
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from tools.diagnostics.fp8_gui_sample import prepare_current_image
from tools.diagnostics.qwen38_fp8_ops import fp8_linear

BF = torch.bfloat16
F8 = torch.float8_e4m3fn
GB = 1024**3
clock = time.perf_counter


def emit(event, **data):
    print(json.dumps({"stage": event, **data}, ensure_ascii=False), flush=True)


def sync():
    torch.cuda.synchronize()
    return clock()


def mem():
    free, total = torch.cuda.mem_get_info()
    return dict(used=round((total-free)/GB,3), allocated=round(torch.cuda.memory_allocated()/GB,3),
                peak=round(torch.cuda.max_memory_allocated()/GB,3),
                peak_reserved=round(torch.cuda.max_memory_reserved()/GB,3),
                free=round(free/GB,3))


class BlockLinear(nn.Module):
    def __init__(self, w, scale):
        super().__init__()
        assert w.dtype == F8 and scale.shape == (w.shape[0]//128, w.shape[1]//128)
        self.register_buffer("weight", w)
        self.register_buffer("scale", scale)

    def forward(self, hidden):
        return fp8_linear(hidden, self.weight, self.scale)


def load_model(root, *, dry=False, partial=False, pilot=False):
    cfg = Qwen3_5Config.from_pretrained(root, local_files_only=True)
    assert cfg.quantization_config["weight_block_size"] == [128, 128]
    assert cfg.quantization_config["activation_scheme"] == "dynamic"
    if pilot:
        cfg.text_config.num_hidden_layers = 4
        cfg.text_config.layer_types = cfg.text_config.layer_types[:4]
    cfg._attn_implementation = "sdpa"
    # FLA's fused norm allocates on the current CUDA device explicitly.
    fused = qwen.FusedRMSNormGated
    if dry:
        qwen.FusedRMSNormGated = None
    try:
        with torch.device("meta"):
            model = qwen.Qwen3_5ForConditionalGeneration(cfg).eval()
    finally:
        qwen.FusedRMSNormGated = fused
    text = model.model.language_model
    params = dict(model.named_parameters())
    files = [root/f"layers-{i}.safetensors" for i in range(len(text.layers))]
    files.append(root/"outside.safetensors")
    used, names, outside = 0, set(), set()
    for path in files:
        if partial and not path.is_file():
            continue
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for key in sorted(keys):
                if key.endswith(".weight_scale_inv"):
                    continue
                if key not in params:
                    outside.add(key)
                    continue
                tensor = f.get_tensor(key)
                assert tuple(tensor.shape) == tuple(params[key].shape), (key, tensor.shape, params[key].shape)
                names.add(key)
                dev = "cpu" if key.endswith("embed_tokens.weight") or dry else "cuda"
                if tensor.dtype == F8:
                    scale = f.get_tensor(key.removesuffix(".weight")+".weight_scale_inv")
                    layer = BlockLinear(tensor.to(dev), scale.to(dev))
                    model.set_submodule(key.removesuffix(".weight"), layer, strict=True)
                    used += 1
                elif not dry:
                    module_name, attr = key.rsplit(".",1)
                    module = model.get_submodule(module_name)
                    setattr(module, attr, nn.Parameter(tensor.to(device=dev, dtype=BF), requires_grad=False))
        if not dry and path.name in ("layers-15.safetensors", "layers-47.safetensors", "outside.safetensors"):
            emit("weights_loaded", last=path.name, **mem())

    missing = set(params) - names
    emit("checkpoint", parameters=len(names), fp8_matrices=used, missing=len(missing),
         unexpected=sorted(outside)[:8], missing_sample=sorted(missing)[:3])
    if not partial and (missing or outside or used != (25 if pilot else 48*6+16*7)):
        raise RuntimeError("Unexpected checkpoint contents")
    if not dry:
        model.model.visual.rotary_pos_emb = qwen.Qwen3_5VisionRotaryEmbedding(
            cfg.vision_config.hidden_size//cfg.vision_config.num_heads//2).cuda()
        text.rotary_emb = qwen.Qwen3_5TextRotaryEmbedding(cfg.text_config).cuda()
        if any(t.is_meta for t in [*model.parameters(), *model.buffers()]):
            raise RuntimeError("unloaded parameters or buffers")
    return model.eval()


class Cache:
    """Contiguous BF16 K/V plus fixed recurrent snapshots. Rewind by logical length.

    Cache checkpoints preserve only recurrent states: FlashAttention appends
    beyond the retained prefix and cannot change its already written K/V.
    """
    def __init__(self, text, capacity, *, kv_factory=None):
        self.length = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.cursor = 0
        self.capacity = capacity
        self.layers = []
        for block in text.layers:
            state = SimpleNamespace(conv_states=None, recurrent_states=None)
            if hasattr(block, "self_attn"):
                attn = block.self_attn
                shape = (1, capacity, attn.config.num_key_value_heads, attn.head_dim)
                if kv_factory is None:
                    state.k = torch.empty(shape, device="cuda", dtype=BF)
                    state.v = torch.empty_like(state.k)
                else:
                    state.mx_kv = kv_factory(capacity, self.length.device)
                attn.forward = MethodType(attend, attn)
            self.layers.append(state)

    def has_previous_state(self, index):
        return self.cursor > 0

    def update_conv_state(self, v, index):
        state = self.layers[index]
        if state.conv_states is None:
            state.conv_states = v.clone()
        else:
            state.conv_states.copy_(v)
        return state.conv_states

    def update_recurrent_state(self, v, index):
        state = self.layers[index]
        if state.recurrent_states is None:
            state.recurrent_states = v.clone()
        else:
            state.recurrent_states.copy_(v)
        return state.recurrent_states

    def rewind(self, snapshot=None):
        self.cursor = 0 if snapshot is None else snapshot[0]
        self.length.fill_(self.cursor)
        if snapshot is not None:
            for i, c, r in snapshot[1]:
                self.layers[i].conv_states.copy_(c)
                self.layers[i].recurrent_states.copy_(r)

    def snapshot(self):
        return self.cursor, [(i, s.conv_states.clone(), s.recurrent_states.clone())
                             for i, s in enumerate(self.layers) if s.recurrent_states is not None]


def attend(self, hidden_states, position_embeddings, past_key_values, **kwargs):
    # Same Qwen gated attention, no padding for the single stream.
    from flash_attn import flash_attn_with_kvcache
    x = hidden_states
    shape = (1, x.size(1), -1, self.head_dim)
    q, gate = self.q_proj(x).view(*shape[:-1], self.head_dim*2).chunk(2, -1)
    q = self.q_norm(q).transpose(1, 2)
    k = self.k_norm(self.k_proj(x).view(*shape)).transpose(1, 2)
    v = self.v_proj(x).view(*shape)
    q, k = qwen.apply_rotary_pos_emb(q, k, *position_embeddings)
    state = past_key_values.layers[self.layer_idx]
    if hasattr(state, "mx_kv"):
        out = state.mx_kv(q.transpose(1, 2), k.transpose(1, 2), v,
                          past_key_values.length, self.scaling)
    else:
        out = flash_attn_with_kvcache(
            q.transpose(1, 2), state.k, state.v, k=k.transpose(1, 2), v=v,
            cache_seqlens=past_key_values.length, causal=True, softmax_scale=self.scaling)
    return self.o_proj((out * torch.sigmoid(gate)).reshape(1, x.size(1), -1)), None


class VisionOverlay:
    """The BF16 vision tower and vocabulary head never run concurrently.

    Reuse part of the head as a scratch buffer on a single CUDA stream.
    Stage and restore it once per observation, never per generated token.
    """
    def __init__(self, model):
        params = list(model.model.visual.parameters())
        assert all(p.dtype == BF and p.is_contiguous() for p in params)
        sizes = [math.ceil(p.numel()/128)*128 for p in params]
        self.shared = model.lm_head.weight.view(-1).narrow(0,0,sum(sizes))
        self.head = torch.empty(sum(sizes), device="cpu", dtype=BF, pin_memory=True)
        self.visual = torch.empty_like(self.head, pin_memory=True)
        self.head.copy_(self.shared)
        offset = 0
        for p, size in zip(params, sizes):
            view = slice(offset, offset+p.numel())
            self.visual[view].copy_(p.view(-1))
            p.set_(self.shared[view].view_as(p))
            offset += size
        torch.cuda.empty_cache()
        emit("shared_head_vision", size_gib=sum(sizes)*2/GB, **mem())


class LiveHistory:
    """Use the same scratch region before either vision or output is needed."""
    def __init__(self, path, overlay):
        from tools.diagnostics.fp8_history_cost import _load_checked
        from tools.diagnostics.fp8_gui_sample import _history_modules
        _, packed, checkpoint, gui = _load_checked(path, path.with_name("history_clips.pt"))
        self.encoder, self.bridge = _history_modules(checkpoint, gui)
        self.clips, self.indices = packed["history_clips"], packed["frame_indices"]
        pair = nn.ModuleList([self.encoder, self.bridge])
        params = list(pair.named_parameters())
        sizes = [math.ceil(p.numel()/128)*128 for _, p in params]
        self.weights = torch.empty(sum(sizes), device="cpu", dtype=BF, pin_memory=True)
        self.scratch = overlay.shared.narrow(0, 0, sum(sizes))
        offset = 0
        for (key, p), size in zip(params, sizes):
            view = slice(offset, offset+p.numel())
            self.weights[view].copy_(p.reshape(-1))
            parent, name = key.rsplit(".", 1)
            value = self.scratch[view].view_as(p)
            setattr(pair.get_submodule(parent), name, nn.Parameter(value, requires_grad=False))
            offset += size
        for key, b in list(pair.named_buffers()):
            parent, name = key.rsplit(".", 1)
            setattr(pair.get_submodule(parent), name, b.to("cuda", BF if b.is_floating_point() else b.dtype))
        emit("shared_history", size_gib=sum(sizes)*2/GB, frames=self.clips.size(1))

    def encode(self):
        self.scratch.copy_(self.weights, non_blocking=True)
        output = self.bridge(self.encoder(self.clips), frame_indices=self.indices.cuda())
        return output[0].cpu()


class Run:
    def __init__(self, model, sample, chunk, limit, overlay):
        self.overlay = VisionOverlay(model) if overlay else None
        self.live_history = None
        self.model, self.sample = model, sample
        self.text = model.model.language_model
        ids = sample["input_ids"]
        self.prefix = sample["prefix_len"]
        self.total = ids.shape[1]
        self.chunk = chunk
        self.cache = Cache(self.text, math.ceil((self.total + limit + 32) / 256)*256)
        self.pos, delta = model.model.get_rope_index(
            ids, mm_token_type_ids=sample["mm_token_type_ids"], image_grid_thw=sample["image_grid_thw"])
        self.pos = self.pos.contiguous().cuda()
        self.delta = int(delta.item())
        self.img_indices = torch.where(sample["mm_token_type_ids"][0, self.prefix:] == 1)[0].cuda()
        self.rgb = np.asarray(Image.open(sample["metadata"]["current_frame_path"]).convert("RGB"))
        self.cpu_emb = self.text.embed_tokens
        self.targets = sample["target_ids"].view(-1).tolist()[:sample["metadata"]["target_tokens_through_eos"]]
        self.embedding = torch.empty((1, 1, model.config.text_config.hidden_size), dtype=BF, device="cuda")
        self.decode_pos = torch.empty((3,1,1), dtype=torch.long, device="cuda")
        self.graph = None
        emit("cache", size=self.cache.capacity, prefix=self.prefix, prompt=self.total,
             img_n=self.img_indices.numel(), mrope_delta=self.delta, **mem())

    def forward(self, x, pos):
        rot = self.text.rotary_emb(x, pos)
        for layer in self.text.layers:
            x = layer(x, position_embeddings=rot, past_key_values=self.cache, use_cache=True)
        self.cache.length.add_(x.size(1))
        self.cache.cursor += x.size(1)
        return x

    def history(self):
        if self.live_history:
            self.sample["history_embeddings"] = self.live_history.encode()
        self.cache.rewind()
        s = self.sample
        rows = self.cpu_emb(s["input_ids"][:, :self.prefix])
        rows[0].index_copy_(0, s["history_positions"], s["history_embeddings"].to(BF))
        for start in range(0, self.prefix, self.chunk):
            end = min(self.prefix, start + self.chunk)
            self.forward(rows[:, start:end].cuda(), self.pos[..., start:end])

    def output(self, x):
        return self.model.lm_head(self.text.norm(x[:, -1, :])).float()

    def image(self, timings):
        assert self.cache.cursor == self.prefix
        s = self.sample
        t = clock()
        payload = prepare_current_image(self.rgb)
        assert torch.equal(payload["image_grid_thw"], s["image_grid_thw"])
        tokens = self.cpu_emb(s["input_ids"][:, self.prefix:]).cuda()
        t1 = sync()
        if self.overlay:
            self.overlay.shared.copy_(self.overlay.visual, non_blocking=True)
        visual = self.model.model.get_image_features(
            payload["pixel_values"].to("cuda", BF), payload["image_grid_thw"].cuda(), return_dict=True)
        features = torch.cat(visual.pooler_output, dim=0).to(BF)
        tokens[0].index_copy_(0, self.img_indices, features)
        if self.overlay:
            self.overlay.shared.copy_(self.overlay.head, non_blocking=True)
        t2 = sync()
        x = self.forward(tokens, self.pos[..., self.prefix:])
        logits = self.output(x)
        first = int(logits.argmax().item())
        t3 = sync()
        timings.update(preprocess_ms=1000*(t1-t), vision_ms=1000*(t2-t1), current_text_ms=1000*(t3-t2),
                       hot_ms=1000*(t3-t))
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("non-finite logits")
        return first, logits

    def decode_step(self):
        hidden = self.forward(self.embedding, self.decode_pos)
        return self.output(hidden).argmax()

    def decode(self, token):
        self.embedding[0, 0].copy_(self.cpu_emb.weight[token], non_blocking=True)
        self.decode_pos.fill_(self.cache.cursor + self.delta)
        if self.graph is None:
            return int(self.decode_step().item())
        self.graph.replay()
        self.cache.cursor += 1
        return int(self.next_id.item())

    def capture_decode(self, token):
        # Capture just the fixed-shape GPU part; token feedback, CPU lookup
        # and the sampled ID transfer stay inside the wall-clock benchmark.
        self.embedding[0, 0].copy_(self.cpu_emb.weight[token])
        self.decode_pos.fill_(self.cache.cursor+self.delta)
        pos = self.cache.cursor
        sync()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.next_id = self.decode_step()
        self.cache.cursor = pos  # capture did not launch kernels
        self.graph = graph

    def sequence(self, first, n, *, targets=None):
        produced = [first]
        stamp = clock()
        self.stop_elapsed = 0. if first in (248044, 248046) else None
        for i in range(n-1):
            token = targets[i] if targets is not None else produced[-1]
            produced.append(self.decode(token))
            if targets is None and self.stop_elapsed is None and produced[-1] in (248044, 248046):
                # decode already synchronized the sampled ID. Keep decoding
                # after the stop only for the fixed-length throughput test.
                self.stop_elapsed = clock() - stamp
        elapsed = sync() - stamp
        # Cross-check GPU position and host cursor after graph replay.
        assert self.cache.cursor == self.total+n-1 and self.cache.length.item()==self.cache.cursor
        return produced, elapsed


def summarize(values):
    return dict(min=min(values), median=statistics.median(values), mean=statistics.mean(values),
                max=max(values), raw=list(values))


class DeviceMonitor:
    """Read-only, device-wide NVML samples taken during timed trials only."""
    def __init__(self):
        import pynvml as nv
        nv.nvmlInit()
        self.nv = nv
        self.h = nv.nvmlDeviceGetHandleByIndex(0)
        self.rows = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()

    def poll(self):
        n, h = self.nv, self.h
        while not self.stop.is_set():
            self.rows.append(dict(time=clock(), watts=n.nvmlDeviceGetPowerUsage(h)/1000,
                                  gpu_percent=n.nvmlDeviceGetUtilizationRates(h).gpu,
                                  vram_gib=n.nvmlDeviceGetMemoryInfo(h).used/GB,
                                  clock_mhz=n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_GRAPHICS),
                                  temp_c=n.nvmlDeviceGetTemperature(h,n.NVML_TEMPERATURE_GPU)))
            self.stop.wait(0.2)

    def finish(self):
        self.stop.set()
        self.thread.join()
        limit = self.nv.nvmlDeviceGetEnforcedPowerLimit(self.h)/1000
        self.nv.nvmlShutdown()
        return dict(limit_w=limit, count=len(self.rows),
                    **{k:summarize([r[k] for r in self.rows]) for k in self.rows[0]})


def run_bench(model, sample, args, *, runner=None):
    if runner is None:
        runner = Run(model, sample, args.chunk, args.tokens, args.overlay)
    s = sample
    n = args.tokens
    history_ref = s["history_embeddings"]
    if args.live_history and runner.live_history is None:
        runner.live_history = LiveHistory(args.sample, runner.overlay)
    runner.history()
    if args.live_history:
        sim = torch.nn.functional.cosine_similarity(history_ref.float(), s["history_embeddings"].float())
        emit("history_check", cosine=sim.mean().item())
        assert sim.mean().item() > .99
    emit("first_untimed_history_ready", **mem())
    prefix_state = runner.cache.snapshot()
    warm = {}
    first, ref = runner.image(warm)
    ids, _ = runner.sequence(first, 6)
    emit("warm", **warm, **mem())
    if getattr(args, "prefill_graph", False):
        runner.capture_prefill(prefix_state, ref, ids)
    if not args.no_graph:
        runner.capture_decode(ids[-1])
        runner.cache.rewind(prefix_state)
        first2, replay = runner.image({})
        compare, _ = runner.sequence(first2, 6)
        emit("graph_check", n_equal=sum(a == b for a, b in zip(compare,ids)),
             max_logit_delta=float((replay-ref).abs().max().item()), **mem())
        if compare != ids:
            raise RuntimeError("greedy graph output differs from eager")
        del replay
    gc.collect()
    torch.cuda.empty_cache()
    sync()
    torch.cuda.reset_peak_memory_stats()
    cold, hot, greedy, teacher, single = [], [], [], [], []
    if args.smoke:
        return
    from transformers import AutoTokenizer
    from guipilot.native_gui_codec import encode_assistant_target
    from guipilot.data.recording_session import input_state_target_action_token_ids
    from guipilot.inference.native_action import analyze_native_generated_tokens
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    action = input_state_target_action_token_ids(dict(keys_down=["KEY_A"]), current_input_state={},
                                                dt_ms=100, action_space="absolute_pointer")
    a_ids = encode_assistant_target(tok, action_token_ids=action).token_ids
    a_ids = a_ids[:a_ids.index(248046)+1]
    for ref_ids in (runner.targets, a_ids):
        if not analyze_native_generated_tokens(ref_ids, tok)["strict_parse_ok"]:
            raise RuntimeError("target is not an executable command")
    monitor = DeviceMonitor()
    responses = []
    for i in range(args.repeats):
        timings = {}
        t0 = sync()
        runner.history()
        history_end = sync()
        first, logits = runner.image(timings)
        timings["history_ms"] = 1000*(history_end-t0)
        timings["replay_ttft_ms"] = timings["history_ms"] + timings["hot_ms"]
        if args.live_history:
            response = [first]
            while response[-1] not in (248044, 248046) and len(response) < n:
                response.append(runner.decode(response[-1]))
            timings["through_stop_ms"] = 1000*(sync()-t0)
            timings["response_tokens"] = len(response)
            check = analyze_native_generated_tokens(response,tok)
            rec = dict(text=tok.decode(response), valid=check["strict_parse_ok"],
                       reached_stop=response[-1] in (248044, 248046))
            responses.append(rec)
            emit("response", **rec)
        delta = (ref-logits).abs().max().item()
        emit("full_replay", index=i, **timings, max_logit_delta=delta, **mem())
        if not math.isfinite(delta) or delta > 1.:
            raise RuntimeError("unexpected variation across identical full prefills")
        cold.append(timings)
        for mode, targets, bucket in (("greedy", None, greedy), ("teacher", runner.targets, teacher),
                                      ("single_key", a_ids, single)):
            runner.cache.rewind(prefix_state)
            hot_row = {}
            sync()
            first_hot, logits = runner.image(hot_row)
            hot.append(hot_row)
            duration = n if targets is None else len(targets)
            generated, elapsed = runner.sequence(first_hot, duration, targets=targets)
            row = dict(tokens=duration,decode_ms=1000*elapsed,tps=(duration-1)/elapsed,
                       hot_response_ms=hot_row["hot_ms"]+1000*elapsed)
            if mode == "greedy":
                row["reached_stop"] = int(runner.stop_elapsed is not None)
                row["hot_until_stop_or_cap_ms"] = hot_row["hot_ms"] + 1000*(
                    runner.stop_elapsed if runner.stop_elapsed is not None else elapsed)
            emit(mode,index=i,**hot_row,**row,**mem())
            bucket.append(row)
            if mode == "greedy" and not i:
                example = generated
    telemetry = monitor.finish()
    stop = next((i+1 for i,t in enumerate(example) if t in (248044,248046)),None)
    natural = example[:stop]
    inspected = analyze_native_generated_tokens(natural, tok)
    def stats(rows):
        return {key: summarize([r[key] for r in rows]) for key in rows[0]}

    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, model=args.model.name,
                  sample=s["metadata"], chunk=args.chunk, cuda_graph=not args.no_graph, overlay=args.overlay,
                  cold=stats(cold), hot=stats(hot), greedy=stats(greedy), teacher=stats(teacher),
                  single_key=stats(single), single_target=tok.decode(a_ids,skip_special_tokens=False),
                  strict_parse_ok=inspected["strict_parse_ok"],
                  generated_ids=example, generated_text=tok.decode(example,skip_special_tokens=False),
                  target_text=tok.decode(runner.targets,skip_special_tokens=False),
                  eos_index=stop, natural_text=tok.decode(natural), responses=responses,
                  live_history=args.live_history, details=getattr(runner, "details", {}),
                  memory=mem(), nvml=telemetry)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    emit("complete", output=str(args.output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="four-layer operator test only, never report timings")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--overlay", action="store_true", help="share BF16 memory between vision and output")
    parser.add_argument("--live-history", action="store_true", help="encode all cached C6 images on each replay")
    parser.add_argument("--check-cpu", action="store_true")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if args.live_history and not args.overlay:
        parser.error("--live-history requires --overlay")
    if args.pilot:
        args.smoke = True
    if args.partial and not args.check_cpu:
        parser.error("partial allowed only for CPU layout check")
    if not args.check_cpu and not args.smoke:
        if not args.output or args.output.exists():
            parser.error("use a new result path")
    if args.chunk < 2 or args.tokens < 8 or args.repeats < 1:
        parser.error("invalid benchmark options")
    torch.set_num_threads(6)
    data = torch.load(args.sample, weights_only=True, map_location="cpu")
    if args.check_cpu:
        model = load_model(args.model, dry=True, partial=args.partial)
        pos, delta = model.model.get_rope_index(
            data["input_ids"], mm_token_type_ids=data["mm_token_type_ids"],
            image_grid_thw=data["image_grid_thw"])
        assert torch.equal(pos[0, 0, :data["prefix_len"]], torch.arange(data["prefix_len"]))
        emit("positions", dim=list(pos.shape), delta=int(delta.item()))
        return
    receipt = json.loads((args.model/"guipilot_download_receipt.json").read_text(encoding="utf8"))
    if (receipt["status"] != "complete" and not args.pilot) or receipt["model_id"] != "Qwen/Qwen3.8-27B-FP8":
        parser.error("an intact Qwen FP8 download is required")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        emit("loading", gpu=torch.cuda.get_device_name(), **mem())
        model = load_model(args.model, pilot=args.pilot)
        run_bench(model,data,args)


if __name__ == "__main__":
    main()
