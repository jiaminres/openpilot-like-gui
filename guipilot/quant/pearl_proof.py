"""CPU-only proof handoff. Use the official V4 policy and native verifier."""
from __future__ import annotations

from .pearl_ops import Candidate, Work


def work_from_job(job) -> Work:
    if int(job.cert_version) != 4:
        raise ValueError("Not a Pearl V4 job")
    return Work(job.incomplete_header_bytes, job.parent_header, job.target)


def verify_candidate(candidate: Candidate, job):
    from miner_base import protocol
    from miner_base.block_submission import OpenedBlockInfo, submit_opened_block

    if candidate.work != work_from_job(job):
        raise ValueError("Candidate belongs to a different job")
    a, sa, b, sb = candidate.planes
    if any(t.is_cuda or not t.is_contiguous() for t in candidate.planes):
        raise ValueError("Proof validation requires owned CPU planes")
    config = protocol.default_mining_config(a.shape[1], 32, ltile_cols=64, device=protocol.Device.BLACKWELL)
    opened = OpenedBlockInfo(tuple(range(candidate.row, candidate.row + 4)),
                            tuple(range(candidate.col, candidate.col + 64)), a, sa, b, sb, config)

    class LocalOnly:
        @staticmethod
        def submit_plain_proof(proof, mining_job):
            # Submission is a separate, opt-in step after the caller checks staleness.
            if mining_job != job:
                raise ValueError("V4 verifier changed job identity")

    return submit_opened_block(opened, job, LocalOnly())
