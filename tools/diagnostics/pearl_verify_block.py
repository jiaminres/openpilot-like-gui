"""Check an existing V4 block certificate from prlctl getblock HASH 0.

Reads hex from stdin. No wallet, RPC, model, mining or submission. This
checks the block header and V4 certificate, not transactions or chain choice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys


def split_v4(wire: bytes, header_size: int = 108) -> int:
    """Find the header offset; let the official decoder parse the certificate."""
    def length(offset):
        if len(wire) < offset + 4:
            raise ValueError("Truncated V4 prefix")
        n = struct.unpack_from("<I", wire, offset)[0]
        if n > 62000:
            raise ValueError("Oversized V4 section")
        return n

    if wire[:4] != b"\x04\x00\x00\x00":
        raise ValueError("Expected a V4 certificate")
    pos = 40 + length(36)
    pos += 4 + length(pos)
    if pos >= len(wire) or wire[pos] > 3:
        raise ValueError("Missing or invalid ancestor count")
    end = pos + 1 + wire[pos] * header_size
    if len(wire) <= end + header_size:
        raise ValueError("Truncated V4 header")
    return end


def verify(wire: bytes, expected: str | None = None):
    from guipilot.quant.pearl_runtime import require_pearl
    require_pearl()
    from pearl_gateway.blockchain_utils.pearl_header import PearlHeader
    from pearl_gateway.blockchain_utils.zk_certificate import ZKCertificate
    from pearl_mining import BlockHeader, Fp8Verifier

    size = PearlHeader.get_serialized_header_size()
    pos = split_v4(wire, size)
    cert = ZKCertificate.deserialize(wire[:pos])
    raw = wire[pos:pos + size]
    header = PearlHeader.deserialize(raw)
    digest = hashlib.sha256(hashlib.sha256(raw).digest()).digest()
    if digest != cert.header_hash or header.proof_commitment != cert.get_proof_commitment():
        raise ValueError("Header hash or proof commitment mismatch")
    block_id = digest[::-1].hex()
    if expected is not None and block_id != expected.lower():
        raise ValueError("Unexpected block hash")
    ancestors = [BlockHeader.from_bytes(h.serialize()) for h in cert.ancestor_headers]
    public, proof = cert.proof.public_data, cert.proof.proof_data
    verifier = Fp8Verifier.generate(public)
    verifier.verify_block(header.incomplete_header, ancestors, public, proof)
    return dict(block=block_id, cert_version=4, verified=True, ancestors=len(ancestors),
                public_bytes=len(public), proof_bytes=len(proof))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-hash")
    args = parser.parse_args()
    print(json.dumps(verify(bytes.fromhex(sys.stdin.read()), args.expected_hash)))
