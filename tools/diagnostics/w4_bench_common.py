"""Read-only local W4 shard iterator and interleaved CUDA-graph timing."""
import json
import statistics


def layers(stack, root):
    from safetensors import safe_open

    mapping = json.loads((root / "model.safetensors.index.json").read_text("utf8"))["weight_map"]
    paths = {name: (root / name).resolve() for name in set(mapping.values())}
    if any(path.parent != root or path.suffix != ".safetensors" for path in paths.values()):
        raise ValueError("Expected local safetensors shards")
    shards = {
        name: stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
        for name, path in paths.items()
    }

    def fetch(key):
        return shards[mapping[key]].get_tensor(key)

    for key in sorted(mapping):
        if not key.startswith("model.language_model.layers.") or not key.endswith(".weight_packed"):
            continue
        stem = key.removesuffix(".weight_packed")
        weight, scales = fetch(key), fetch(stem + ".weight_scale")
        if fetch(stem + ".weight_shape").tolist() != [weight.shape[0], weight.shape[1] * 8]:
            raise ValueError("Invalid W4 geometry")
        yield stem, weight, scales


def benchmark(ops, *, repeats, copies, captures=4):
    """Preallocate all outputs and alternate order. Use graph replay to avoid
    measuring Python dispatch and JIT; cycle through a bank of independent inputs.
    """
    import torch

    graphs = {}
    for name, fn in ops.items():
        for i in range(copies):
            fn(i)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for i in range(copies):
                fn(i)
        graphs[name] = graph
        graph.replay()
        torch.cuda.synchronize()
    samples = {name: [] for name in ops}
    names = tuple(ops)
    for step in range(repeats):
        order = names[step % len(names) :] + names[: step % len(names)]
        for name in order:
            graph = graphs[name]
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(captures):
                graph.replay()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000 / (copies * captures))
    return {
        name: {
            "median_us": statistics.median(values),
            "min_us": min(values),
            "max_us": max(values),
            "samples_us": values,
        }
        for name, values in samples.items()
    }
