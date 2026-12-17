"""SM120 K=128 extension for the pinned Pearl 1406165cb CuTe kernels.

Packing/hashing sees flat, contiguous planes. Row statistics never use that
reshape. The original GEMM, noise math and proof layout are unchanged.
"""
from functools import lru_cache

import cutlass.cute as cute
from cutlass import Float32
from cutlass.cute.runtime import from_dlpack
import torch
import triton
import triton.language as tl

from pearl_gemm._utils._stream import get_stream
from pearl_gemm.noisy_quant._host import _scale_constants, default_noisy_quant_config
from pearl_gemm.noisy_quant._kernel_sm120 import _NoisyQuantSm120
from pearl_gemm.noisy_quant._quantization_ops import _L_E1, _L_E2, _noise_base_words, _scale_chain
from pearl_gemm.noisy_quant_b._kernel import _GramFactor, _PeelFixup


@triton.jit
def _row_stats(CODES, SCALES, STATS, K: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    g = tl.arange(0, WIDTH)
    groups = K // 8
    x = tl.load(CODES + (row * groups + g[:, None]) * 8 + tl.arange(0, 8)[None, :],
                g[:, None] < groups, 0).to(tl.int32)
    scale = tl.load(SCALES + row * groups + g, g < groups, 0.).to(tl.float32)
    # sum of squares of eight int8 codes fits exactly in int32.
    ss = tl.sum(x * x, axis=1).to(tl.float32) * (scale * scale)
    maximum = tl.max(tl.abs(x), axis=1).to(tl.float32) * tl.abs(scale)
    tl.store(STATS + row * 2, tl.sum(ss, axis=0))
    tl.store(STATS + row * 2 + 1, tl.max(maximum, axis=0))


class _RowNoise(_NoisyQuantSm120):
    @cute.jit
    def _combine_row_stats(self, stats: cute.Tensor, row, row_width):
        return _scale_chain(stats[row * 2], stats[row * 2 + 1], Float32(row_width),
                            self.consts[0], self.consts[1])


@lru_cache(maxsize=128)
def _noise_impl(device, rows, k, side_b):
    cfg = default_noisy_quant_config()
    return _RowNoise(128, cfg.noise_stages, out_stages=cfg.noise_out_stages,
                     msg_base=_noise_base_words(_L_E2 if side_b else _L_E1),
                     consts=_scale_constants((12, 0)), load_mode=cfg.noise_load_mode, rows=16)


_compiled = {}


def _launch(key, op, tensors, stream):
    args = tuple(from_dlpack(t, assumed_align=16) for t in tensors)
    if key not in _compiled:
        _compiled[key] = cute.compile(op, *args, stream)
    _compiled[key](*args, stream)


def prepare_128(codes, scales, key, packed_factor, factor, alpha, beta, lines, primed, peel, *, side_b):
    rows, k = codes.shape
    device = codes.device
    if (torch.cuda.get_device_capability(device) != (12, 0) or k % 128 or rows % 16
            or k not in (1152, 3456, 4352) or scales.shape != (rows, k // 8)):
        raise ValueError("Unsupported Pearl visual noising geometry")
    stats = torch.empty(rows * 2, device=device, dtype=torch.float32)
    _row_stats[(rows,)](codes, scales, stats, k, triton.next_power_of_2(k // 8))
    stream = get_stream(device.index)
    args = codes, scales, alpha, beta, lines.view(-1), packed_factor, factor, primed, peel, key.view(torch.uint32), stats
    _launch(("noise", device, rows, k, side_b), _noise_impl(device, rows, k, side_b), args, stream)
    if side_b:
        gram = torch.empty((32, 32), device=device, dtype=torch.float32)
        _launch(("gram", device, k), _GramFactor(k), (packed_factor, factor, gram), stream)
        _launch(("fixup", device, rows), _PeelFixup(rows), (peel, gram), stream)
