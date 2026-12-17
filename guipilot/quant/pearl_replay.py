"""SM120 checkpoint-only variant: same MMA, peel, and scale math; no lottery.

The loader and consumers still advance the upstream persistent scheduler.
Keep its matching named barriers, but neither fold accumulators nor hash,
publish or snapshot any messages. No upstream module globals are patched.
"""
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cute.runtime import from_dlpack
from pearl_gemm._utils._stream import get_stream
from pearl_gemm.mixed_gemm._kernel_register_acc import _NamedBarrier, WG_THREADS
from pearl_gemm.mixed_gemm._kernel_sm120 import _FusedGemmSm120
from quack.cute_dsl_utils import get_max_active_clusters


class _Replay(_FusedGemmSm120):
    @cute.jit
    def _stage_lottery_messages(self, accumulator, sExt, warp_group_idx, warp_in_wg, lane):
        cute.arch.barrier(barrier_id=int(_NamedBarrier.LOTTERY_BUFFER_FREE_WG0) + warp_group_idx,
                          number_of_threads=WG_THREADS + cute.arch.WARP_SIZE)
        cute.arch.barrier_arrive(barrier_id=int(_NamedBarrier.FOLD_DONE_WG0) + warp_group_idx,
                                 number_of_threads=WG_THREADS + cute.arch.WARP_SIZE)

    @cute.jit
    def _compress_and_publish(self, sExt, chaining_value, threshold, mRecord, mLock, mHashB,
                              mCodesSrc, mScalesSrc, mCodesDst, mScalesDst, layer_id, record_hits,
                              tile_coord_mnkl, group, warp_group_idx, lane):
        cute.arch.barrier(barrier_id=int(_NamedBarrier.FOLD_DONE_WG0) + warp_group_idx,
                          number_of_threads=WG_THREADS + cute.arch.WARP_SIZE)
        cute.arch.barrier_arrive(barrier_id=int(_NamedBarrier.LOTTERY_BUFFER_FREE_WG0) + warp_group_idx,
                                 number_of_threads=WG_THREADS + cute.arch.WARP_SIZE)


_compiled = {}


def replay_gemm(a, b, pa, pb, alpha, inverse, key, threshold, out, signal, seed, config):
    import torch
    from pearl_gemm import validate_mixed_gemm_config
    m, k = a.shape
    n = b.shape[0]
    validate_mixed_gemm_config(m, n, k, config)
    identity = (a.device, m, n, k, config)
    args = tuple(from_dlpack(t, assumed_align=16) for t in (
        a, b, pa, pb, alpha, inverse, key.view(torch.uint32), threshold.view(torch.uint32),
        out, signal.record, signal.lock, seed.view(torch.uint32)))
    args += (None, None, None, None, Int32(0), Int32(0), Int32(get_max_active_clusters(1)),
             get_stream(a.device.index))
    if identity not in _compiled:
        op = _Replay(config.tile_m, config.tile_n, config.tile_k, ltile_cols=config.ltile_cols,
                     ltile_rows=config.ltile_rows, snapshot_payload=False)
        _compiled[identity] = cute.compile(op, *args)
    _compiled[identity](*args)
