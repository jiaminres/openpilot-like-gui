"""Offline-only pool rehearsal using synthetic fixtures. No sockets or wallet."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import struct

from guipilot.quant.pearl_pool import PoolRehearsal, PoolTask


def fixture():
    # A synthetic child and its complete 108-byte parent; deliberately
    # distinct network and share targets. Neither is a live template.
    parent = struct.pack("<I32s32sII32s", 1, bytes(32), bytes([1])*32, 1700000000, 0x1A061D88, bytes(32))
    link = sha256(sha256(parent).digest()).digest()
    header = struct.pack("<I32s32sII", 1, link, bytes([2])*32, 1700000100, 0x1A061D88)
    return PoolTask("synthetic-only", 100000, 4, header, ancestors=(parent,), share_target=1 << 240)


def replay_v3():
    session = PoolRehearsal()
    auth = json.loads(session.authorize_fixture())
    def reply(message):
        return session.receive((json.dumps(message)+"\n").encode())

    auth_result = reply({"id": auth["id"], "result": True, "error": None, "type": "v2"})
    notification = reply({"id": None, "method": "mining.notify", "params": {
        "job_id": "fixture-v3", "height": 100000, "cert_version": 3,
        "header": fixture().header.hex(), "target": "00"*4 + "ff"*28}})
    # Only framing is tested for V3, not an integer PoW.
    submit = json.loads(session.submit_v3_fixture(session.current, b"framing-only"))
    ack = reply({"id": submit["id"], "result": True, "error": None})
    session.disconnect()
    return [auth_result, notification, ack]


def synthetic_opening(task: PoolTask):
    """Use the production candidate verifier on small CPU-only matrices."""
    import torch
    from miner_base.prequant import PrequantMatrix
    from guipilot.quant.pearl_ops import Candidate
    from guipilot.quant.pearl_proof import verify_candidate, work_from_job

    job = task.mining_job()
    work = work_from_job(job)
    generator = torch.Generator(device="cpu").manual_seed(404)
    a, b = [PrequantMatrix.encode(torch.randn((256, 1024), device="cpu", dtype=torch.bfloat16,
                                             generator=generator)) for _ in range(2)]
    planes = (a.int_values, a.scales, b.int_values, b.scales)
    for row in range(0, 64, 4):
        proof = verify_candidate(Candidate(work, row, 0, planes), job)
        if proof is not None:
            return proof
    raise RuntimeError("No admissible synthetic V4 opening")


def replay_v4(*, prove_zk=False):
    from guipilot.quant.pearl_runtime import require_pearl
    require_pearl()
    session = PoolRehearsal()
    task = session.use_v4_fixture(fixture())
    proof = synthetic_opening(task)
    kinds = ("plain", "zk") if prove_zk else ("plain",)
    previews = [asdict(session.preview(task, proof, kind=kind)) for kind in kinds]
    session.disconnect()
    return previews


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--native", action="store_true", help="Verify a synthetic V4 opening on CPU")
    options.add_argument("--prove-zk", action="store_true", help="Also prove a local share (CPU and RAM intensive)")
    args = parser.parse_args()
    result = {"offline": True, "network_submissions": 0, "v3_framing": replay_v3(),
              "v4_kryptex_wire": "unconfirmed", "v4_fixture": "structure_only"}
    if args.native or args.prove_zk:
        result["v4_fixture"] = replay_v4(prove_zk=args.prove_zk)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
