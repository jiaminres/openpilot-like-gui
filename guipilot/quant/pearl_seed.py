"""Device-side B transcript for transient weights. Matches miner_base.protocol."""
from functools import lru_cache
import struct

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda_drv
from pearl_gemm._utils._compile import make_fake_stream, make_fake_tensor
from miner_base import protocol
from pearl_gemm._utils._stream import get_stream
from pearl_gemm.tensor_hash_plus_stats._blake3 import CHUNK_END, CHUNK_START, KEYED_HASH, ROOT
from pearl_gemm.tensor_hash_plus_stats._blake3_ops import SINGLE_BLOCK_KEYED_FLAGS, compress
from pearl_gemm.tensor_hash_plus_stats._finalize_kernel import _const, _words

_SEED_KEY = _words(protocol.subkey(protocol.LABEL_SEED_B))[:8]
_NOISE = _words(protocol.LABEL_NOISE_LINE)


@cute.kernel
def _derive(roots: cute.Tensor, key: cute.Tensor, output: cute.Tensor, tail: tuple):
    lane, _, _ = cute.arch.thread_idx()
    if lane == 0:
        kb = [key[i] for i in range(8)]
        pair = [roots[i] for i in range(16)]
        digest = compress(kb, pair, 64, SINGLE_BLOCK_KEYED_FLAGS)
        cv = compress(_const(_SEED_KEY), list(digest) + kb, 64, CHUNK_START | KEYED_HASH)
        seed = compress(cv, _const(tail), 19, CHUNK_END | KEYED_HASH | ROOT)
        noise = compress(seed, _const(_NOISE), len(protocol.LABEL_NOISE_LINE), SINGLE_BLOCK_KEYED_FLAGS)
        for i in cutlass.range_constexpr(8):
            output[i] = seed[i]
            output[i+8] = noise[i]


@cute.jit
def _launch(roots: cute.Tensor, key: cute.Tensor, output: cute.Tensor, stream: cuda_drv.CUstream,
            tail: cutlass.Constexpr):
    _derive(roots, key, output, tail).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)


@lru_cache(maxsize=128)
def _compile(device, params):
    def words(n):
        return make_fake_tensor(cutlass.Uint32, (n,), leading_dim=0, divisibility=1)
    if len(params) != struct.calcsize("<IHBBIBIH") or len(params) != 19:
        raise ValueError("Unexpected V4 pB encoding")
    return cute.compile(_launch, words(16), words(8), words(16), make_fake_stream(),
                        tail=_words(params), options="--enable-tvm-ffi")


def derive_on_device(roots, key, params):
    import torch
    out = key.new_empty(64)
    stream = get_stream(key.device.index)
    _compile(key.device, params)(roots.view(torch.uint32).flatten(), key.view(torch.uint32),
                                 out.view(torch.uint32), stream)
    return out[:32], out[32:]
