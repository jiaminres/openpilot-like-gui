"""Local-only static B integration test. No gateway, network, wallets or live templates."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256


def _with_new_parent(task):
    parent = task.header + bytes(32)
    link = sha256(sha256(parent).digest()).digest()
    return replace(
        task,
        height=task.height + 1,
        header=task.header[:4] + link + task.header[36:],
        ancestors=(parent, *task.ancestors[:3]),
    )


def verify_resident(item, task, mode, lookup, dst, rng):
    """Replay distinct current headers while holding the ancestor constant."""
    import torch
    import pearl_gemm as g
    from miner_base import protocol
    from miner_base.block_submission import OpenedBlockInfo, submit_opened_block
    from guipilot.quant.pearl_ops import (
        Work,
        _commit,
        _job_constants,
        _noise,
        _signal_class,
        admissible_stats,
        pearl_linear,
    )
    from guipilot.quant.training_kernels import unpack
    from tools.diagnostics.pearl_static_weight import launch, outputs, rebuild
    from tools.diagnostics.pearl_pool_replay import PoolRehearsal

    class OfflineSink:
        @staticmethod
        def submit_plain_proof(proof, mining_job):
            if mining_job is not job:
                raise RuntimeError("Wrong offline job")

    n, k, m = item.w.shape[0], item.w.shape[1] * 8, 1024
    cfg = protocol.default_mining_config(k, 32, ltile_cols=64, device=protocol.Device.BLACKWELL)
    d = item.w.device
    fixture = PoolRehearsal()
    task = fixture.use_v4_fixture(task)
    job = task.mining_job()
    if not item.valid_for(job, cfg.p_b(n)):
        raise ValueError("Expired or ineligible B-side cache")
    work = Work(task.header, item.anchor, job.target)
    key_a, _, target, threshold = _job_constants(work, k, d, torch.cuda.current_stream(d).cuda_stream)
    x = torch.randn((m, k), device=d, dtype=torch.bfloat16, generator=rng)
    x[0] = 0.0
    ref, _ = pearl_linear(x, unpack(item.w, item.s), replace(work, target=1), record=True)
    ac, ass, _, stats, keys = _commit(g, x, key_a, seed=item.seed, params=cfg.p_a(m))
    if not admissible_stats(stats, k):
        raise ValueError("Inadmissible synthetic probe")
    a, peel, alpha = _noise(g, ac, ass, keys[32:64], stats, item.f1, item.factors[1], side_b=False)
    b = dst[: n * k].view(n, k)
    rebuild(item.w, item.s, item.factors, b, mode, lookup)
    signal = _signal_class(g)(d)
    out = torch.empty_like(ref)
    g.mixed_gemm(
        a,
        b,
        peel,
        item.peel,
        alpha,
        item.inverse,
        keys[64:96],
        target,
        out,
        signal,
        ac,
        ass,
        item.seed,
        config=replace(g.default_mixed_gemm_config(), ltile_cols=64, tile_k=128),
        record_hits=True,
    )
    out.masked_fill_((x.abs().amax(1) == 0)[:, None], 0.0)
    out.masked_fill_((unpack(item.w, item.s).abs().amax(1) == 0)[None, :], 0.0)
    if not torch.equal(out.view(torch.uint16), ref.view(torch.uint16)):
        raise RuntimeError(f"Mismatch in downstream GEMM: {item.name}")
    signal.record = signal.record.cpu()
    if not signal.record[0].item():
        raise RuntimeError("No hit at synthetic target")
    hit, payload = signal._parse_record_locked()
    if (
        not hit.valid
        or payload
        or hit.commitment_hash_A != bytes(keys[64:96].cpu())
        or hit.commitment_hash_B != bytes(item.seed.cpu())
        or hit.target != threshold
        or (hit.m, hit.n, hit.k, hit.ltile_rows, hit.ltile_cols) != (m, n, k, 4, 64)
    ):
        raise RuntimeError("Mismatched synthetic candidate")
    # Reconstruct the committed weight planes only on the candidate path.
    codes, scales = outputs(item.w)
    launch(item.w, item.s, (codes, scales), mode, lookup)
    # Check the *same* row/column against the official prequantizer. The
    # hardware latch can select different tiles in repeated low-target runs.
    ref_codes, ref_scales = outputs(item.w)
    g.pre_quant(unpack(item.w, item.s), ref_codes, ref_scales)
    if not torch.equal(codes, ref_codes) or not torch.equal(scales, ref_scales):
        raise RuntimeError("On-demand witness planes differ from reference")
    row, col = hit.tile_row * 4, hit.tile_column * 64
    opened = OpenedBlockInfo(
        tuple(range(row, row + 4)),
        tuple(range(col, col + 64)),
        ac.cpu(),
        ass.cpu(),
        codes.cpu(),
        scales.cpu(),
        cfg,
        b_ancestor_header=item.anchor,
    )
    proof = submit_opened_block(opened, job, OfflineSink())
    valid = proof is not None
    if valid:
        fixture.preview(task, proof, kind="plain")
    else:
        reference = replace(opened, b_codes=ref_codes.cpu(), b_scales=ref_scales.cpu())
        if submit_opened_block(reference, job, OfflineSink()) is not None:
            raise RuntimeError("Disagreeing verification for the same opening")
    fixture.disconnect()
    return {
        "shape": [n, k],
        "depth": job.ancestor_headers.index(item.anchor) + 1,
        "mode": mode,
        "output_bit_equal": True,
        "verified": valid,
        "same_tile_rejected_by_reference": not valid,
    }


def verify_jobs(entries, work, tables, slot):
    import torch
    from tools.diagnostics.pearl_pool_replay import fixture
    from tools.diagnostics.pearl_resident_bench import prepare

    rng = torch.Generator(device="cuda").manual_seed(508)
    start = fixture()
    tx = replace(start, header=start.header[:36] + bytes([7]) * 32 + start.header[68:])
    older = _with_new_parent(_with_new_parent(_with_new_parent(tx)))
    expired = _with_new_parent(older)
    results = []
    for name, w, s in entries:
        item, _ = prepare(name, w, s, replace(work, header=start.header, ancestor=start.ancestors[0]))
        if not item.usable:
            raise RuntimeError("Projection cannot be used for the test")
        for task in (start, tx, older):
            initial = rng.get_state()
            for mode, lookup in tables.items():
                rng.set_state(initial)
                results.append(verify_resident(item, task, mode, lookup, slot, rng))
        if item.valid_for(expired.mining_job(), item.params) or item.valid_for(start.mining_job(), b""):
            raise RuntimeError("Cache accepted stale work")
    return results
