"""Synthetic CUDA forward/dX against a real V4 job. No submissions or private inputs.

Reads a locally operated official gateway (getMiningInfo only). Optional
--local-share repeats the identical math at a regression share target and
checks the two openings with the upstream native verifier, entirely offline.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
import time

import torch

from guipilot.quant.pearl_ops import pearl_linear
from guipilot.quant.pearl_proof import verify_candidate, work_from_job
from guipilot.quant.pearl_runtime import require_pearl
from guipilot.quant.pearl_gateway import LocalGateway


def check_projection(x, w, job, *, local_share, prove_local=False):
    from pearl_gateway.blockchain_utils.blockchain_utils import bits_to_target
    work = work_from_job(job)
    first, hit = pearl_linear(x, w, work)
    verified = hit is not None and verify_candidate(hit, job) is not None
    reference = x @ w.T
    error = float((first - reference).float().norm() / reference.float().norm())
    replay, duplicate = pearl_linear(x, w, work, record=False)
    if not error < .12 or duplicate is not None or not torch.equal(first, replay):
        raise RuntimeError("Numerics or replay check failed")
    local_ok = certificate_bytes = None
    if local_share:
        # This only changes the share comparison, not the header's nBits or
        # noise. There is intentionally no API for sending the result.
        private_job = replace(job, target=bits_to_target(0x1E010000))
        trial, local = pearl_linear(x, w, work_from_job(private_job))
        if not torch.equal(first, trial):
            raise RuntimeError("Changing only a share threshold changed the output")
        proof = verify_candidate(local, private_job) if local is not None else None
        local_ok = proof is not None
        if not local_ok:
            raise RuntimeError("No verified local share on the regression target")
        if prove_local:
            from pearl_gateway.proof_worker import prove
            from pearl_mining import Fp8Verifier, IncompleteBlockHeader
            public, certificate = prove(4, work.header, proof.to_base64(), debug=False)
            verifier = Fp8Verifier.generate(public)
            verifier.verify_share(IncompleteBlockHeader.from_bytes(work.header),
                                  proof.ancestor_chain, public, certificate, 0x1E010000)
            certificate_bytes = len(certificate)
    return dict(m=x.shape[0], n=w.shape[0], k=x.shape[1], replay_exact=True,
                network_candidate_verified=verified, local_share_verified=local_ok,
                local_zk_verified_bytes=certificate_bytes, relative_error=error, submitted=False)


def historical_job(raw):
    from pearl_gateway.blockchain_utils.blockchain_utils import bits_to_target
    from pearl_gateway.comm.dataclasses import MiningJob
    from pearl_mining import IncompleteBlockHeader
    from tools.diagnostics.pearl_verify_block import split_v4, verify
    blocks = [bytes.fromhex(line.strip()) for line in raw if line.strip()]
    if len(blocks) != 2:
        raise ValueError("Expected child and parent serialized blocks")
    child, parent = blocks
    first = split_v4(child)
    second = split_v4(parent)
    child_header = child[first:first+76]
    parent_header = parent[second:second+108]
    if child_header[4:36] != parent[4:36]:
        raise ValueError("Public parent hash mismatch")
    print(json.dumps(dict(replay_block=verify(child), parent=verify(parent))), flush=True)
    header = IncompleteBlockHeader.from_bytes(child_header)
    return MiningJob(child_header, bits_to_target(header.nbits), 4, [parent_header])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--port", type=int)
    inputs.add_argument("--replay-blocks", action="store_true",
                        help="Read two consecutive verified testnet2 V4 blocks via stdin")
    parser.add_argument("--local-share", action="store_true")
    parser.add_argument("--prove-local", action="store_true",
                        help="Prove one synthetic local share; CPU and RAM intensive. Does not submit.")
    args = parser.parse_args()
    if args.prove_local and not args.local_share:
        parser.error("--prove-local requires --local-share")
    require_pearl()
    client = None if args.replay_blocks else LocalGateway(args.port)
    job = client.poll() if client else historical_job(sys.stdin)
    start = time.monotonic()
    torch.manual_seed(142)
    for inputs, outputs in ((1152, 3456), (5120, 5120)):
        w = torch.randn(outputs, inputs, device="cuda", dtype=torch.bfloat16) * .02
        for direction, weight in (("forward", w), ("dx", w.T)):
            x = torch.randn(1024, weight.shape[1], device="cuda", dtype=torch.bfloat16)
            report = check_projection(x, weight, job, local_share=args.local_share,
                                      prove_local=args.prove_local and inputs == 1152 and direction == "forward")
            print(json.dumps(dict(direction=direction, **report)), flush=True)
    print(json.dumps(dict(cert_version=int(job.cert_version), target_bits=job.target.bit_length(),
                          mode="live" if client else "historical",
                          job_changed=job != client.poll() if client else None, seconds=time.monotonic()-start,
                          synthetic=True, submitted=False)))


if __name__ == "__main__":
    main()
