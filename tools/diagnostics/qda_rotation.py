"""Recover the QDA residual basis from BF16 embeddings, on CPU only.

QDA-Qwen3.8-27B-W4A8 folds a residual Hadamard rotation into its weights.
An external vector that bypasses embed_tokens needs the same rotation, i.e.
history_qda = (history_original.float() @ rotation).to(torch.bfloat16).
Neither the QDA token table nor its built-in vision encoder is rotated again.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

from safetensors import safe_open
import torch


_TOKENS = "model.language_model.embed_tokens.weight"
_MERGER = "model.visual.merger.linear_fc2."


def _tensor(root: Path, name: str):
    table = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    path = (root / table[name]).resolve(strict=True)
    if path.parent != root or path.suffix != ".safetensors":
        raise ValueError(f"Unexpected shard path: {path}")
    with safe_open(str(path), framework="pt", device="cpu") as archive:
        return archive.get_tensor(name)


def _fit(x, y):
    # 16 distributed blocks of 1024 rows. Hold out both the start of vocabulary
    # and the special tokens around 248k. Don't include padded vocabulary rows.
    step = x.shape[0] // 17
    if step < 2048:
        raise ValueError("Expected the Qwen3.8-27B token table")

    def select(table):
        return torch.cat([table[i * step:i * step + 1024] for i in range(1, 17)]).double()

    a, b = select(x), select(y)
    gram = a.T @ a
    rhs = a.T @ b
    del a, b
    # For the row-vector convention, Y = X R. R estimates the dense
    # normalized Hadamard, up to small errors from BF16 rounding.
    estimate = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).float()
    magnitude = 1. / math.sqrt(x.shape[1])
    recovered = estimate.sign().mul_(magnitude).contiguous()
    print(f"LS abs entry magnitude min={estimate.abs().min().item():.8f} "
          f"max={estimate.abs().max().item():.8f} Hadamard={magnitude:.8f}", flush=True)
    return recovered


def _compare(name, reference, observed, rotation):
    a, b = reference.float(), observed.float()
    rotated = a @ rotation
    scaled_error = (rotated - b).norm() / b.norm()
    mask = b.norm(dim=-1) > 1.e-7
    if not mask.any():
        raise ValueError(f"No nonzero reference rows for {name}")
    cos = torch.nn.functional.cosine_similarity(rotated[mask], b[mask], dim=-1)
    native = torch.nn.functional.cosine_similarity(a[mask], b[mask], dim=-1)
    print(f"{name}: rows={len(cos)}, original_cos={native.mean().item():.7f}, "
          f"rotated_cos={cos.mean().item():.7f}, min={cos.min().item():.7f}, "
          f"relative_error={scaled_error.item():.7f}", flush=True)
    if not (scaled_error < 0.01 and cos.mean() > 0.9999 and cos.min() > 0.999):
        raise ValueError(f"QDA residual rotation failed independent check: {name}")


@torch.inference_mode()
def recover(original: Path, qda: Path, sample: Path | None = None):
    x, y = _tensor(original, _TOKENS), _tensor(qda, _TOKENS)
    if x.shape != y.shape or x.shape[1] != 5120 or x.dtype != torch.bfloat16 or y.dtype != x.dtype:
        raise ValueError("Need matching 5120-wide BF16 embeddings")
    rotation = _fit(x, y)
    gram = rotation.T @ rotation
    gram.diagonal().sub_(1.)
    residual = gram.abs().max()
    print(f"R.T R - I: max abs={residual.item():.8g}", flush=True)
    if not residual < 1.e-5:
        raise ValueError("The recovered signs do not form an orthogonal matrix")
    del gram
    _compare("holdout vocab", x[:4096], y[:4096], rotation)
    _compare("holdout high IDs", x[-1024:], y[-1024:], rotation)
    del x, y
    for suffix in ("weight", "bias"):
        # The vision merger produces x W^T + b, thus rotate the *output*
        # dimension. It was not included in the least-squares fit.
        source, target = (_tensor(root, _MERGER + suffix) for root in (original, qda))
        reference, observed = ((source.T, target.T) if suffix == "weight" else (source[None], target[None]))
        _compare("vision merger " + suffix, reference, observed, rotation)
    if sample is not None:
        inp = torch.load(sample, map_location="cpu", weights_only=True)
        history = inp["history_embeddings"].float()
        inverse = (history @ rotation) @ rotation.T
        error = (inverse - history).norm() / history.norm()
        print(f"{len(history)} history slots: rotation roundtrip relative_error={error.item():.7g}", flush=True)
        if not error < 1.e-5:
            raise ValueError("External history roundtrip failed")
    return rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--qda", type=Path, required=True)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    original, qda = args.original.resolve(strict=True), args.qda.resolve(strict=True)
    out = args.out.resolve()
    if out.exists() or any(out.is_relative_to(root) for root in (original, qda)):
        parser.error("Output must be a new file outside both model directories")
    start = time.perf_counter()
    rot = recover(original, qda, args.sample)
    with out.open("xb") as stream:
        torch.save(rot, stream)
    print(f"Saved {tuple(rot.shape)} {rot.dtype} row rotation: {out} ({time.perf_counter()-start:.2f} s)")


if __name__ == "__main__":
    main()
