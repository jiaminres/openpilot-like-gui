"""Verify real SM120 openings against a local V4 block template provided on stdin.

No network, wallet or miner access. Only --emit-block writes serialized block hex
on stdout, for the caller to submit to its *own* separate regression node.
"""
from __future__ import annotations

import argparse
import json
import sys

import torch

from guipilot.quant.pearl_ops import pearl_linear
from guipilot.quant.pearl_proof import verify_candidate, work_from_job
from guipilot.quant.pearl_runtime import require_pearl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-block", action="store_true")
    parser.add_argument("--widths", type=int, nargs="+", default=[1024, 1152, 3456, 4352])
    args = parser.parse_args()
    require_pearl()
    from bitcoinutils.bech32 import encode
    from pearl_gateway.comm.dataclasses import BlockTemplate, MiningJob
    from pearl_gateway.rpc_types import GetBlockTemplateResponse
    from pearl_gateway.proof_worker import prove
    from pearl_gateway.submission_service import build_block
    data = GetBlockTemplateResponse.model_validate(json.load(sys.stdin))
    if data.height < 1 or data.requiredcertversion != 4 or data.transactions:
        raise ValueError("Expected a transaction-free V4 regression template")
    # Deterministic test-only witness program, no private key and no real payout.
    template = BlockTemplate.from_get_block_template(data, encode("bcrt", 1, bytes(32)))
    job = MiningJob.from_template(template)
    work = work_from_job(job)
    torch.manual_seed(620)
    for k in args.widths:
        weight = torch.randn((256, k), device="cuda", dtype=torch.bfloat16) * .02
        for attempt in range(16):
            x = torch.randn((128, k), device="cuda", dtype=torch.bfloat16)
            y, candidate = pearl_linear(x, weight, work)
            if candidate is None:
                continue
            proof = verify_candidate(candidate, job)
            if proof is None:
                continue
            expected = x @ weight.T
            rel = float((y - expected).float().norm() / expected.float().norm())
            replay, duplicate = pearl_linear(x, weight, work, record=False)
            if duplicate is not None or not torch.equal(y, replay) or not rel < .12:
                raise RuntimeError("Numerics or deterministic replay mismatch")
            print(json.dumps(dict(k=k, relative_error=rel, replay_exact=True, verified=True,
                                 attempts=attempt + 1, proof_bytes=len(proof.to_bytes()))), file=sys.stderr)
            break
        else:
            raise RuntimeError(f"No admissible opening for k={k}")
    if args.emit_block:
        public_data, proof_data = prove(4, work.header, proof.to_base64(), debug=True)
        block = build_block(public_data, proof_data, template)
        print(block.serialize().hex(), flush=True)


if __name__ == "__main__":
    main()
