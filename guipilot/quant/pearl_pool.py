"""Standalone pool protocol rehearsal. No socket, credentials, miner or auto-discovery.

The K-pool wire decoder accepts documented V3 *only*. V4 enters through
normalized fixture fields, never by changing cert_version in a V3 packet.
This module is intentionally not registered as a production gateway.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field, replace
import gzip
from hashlib import sha256
import json
import re
from typing import Literal


class PoolProtocolError(ValueError):
    """Invalid or unsupported message. Do not include peer payloads in errors."""


def _hex(value, size):
    if not isinstance(value, str) or len(value) != 2 * size or not re.fullmatch("[0-9a-fA-F]+", value):
        raise PoolProtocolError(f"Expected {size} bytes of hex")
    return bytes.fromhex(value)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PoolProtocolError("Repeated field")
        result[key] = value
    return result


def _line(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def _parse(line):
    if not isinstance(line, bytes) or len(line) > 65536 or not line.endswith(b"\n") or b"\n" in line[:-1]:
        raise PoolProtocolError("Expected one bounded JSON line")
    try:
        obj = json.loads(line.decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        raise PoolProtocolError("Malformed pool message") from None
    if not isinstance(obj, dict):
        raise PoolProtocolError("Expected a pool message object")
    return obj


def _compact_target(bits):
    exponent, mantissa = bits >> 24, bits & 0xFFFFFF
    if mantissa & 0x800000:
        raise PoolProtocolError("Negative network target")
    value = mantissa << (8 * (exponent - 3)) if exponent >= 3 else mantissa >> (8 * (3 - exponent))
    if not 0 < value < 2**256:
        raise PoolProtocolError("Invalid network target")
    return value


@dataclass(frozen=True, slots=True)
class PoolTask:
    job_id: str
    height: int
    cert_version: int
    header: bytes = field(repr=False)
    # V3's published example specifies length but not endianness. Preserve
    # bytes only. For V4 use a normalized integer, not an invented wire field.
    target_bytes: bytes | None = field(default=None, repr=False)
    ancestors: tuple[bytes, ...] = field(default=(), repr=False)
    share_target: int | None = None

    @property
    def network_target(self):
        return _compact_target(int.from_bytes(self.header[72:76], "little"))

    def __post_init__(self):
        if (not isinstance(self.job_id, str) or not self.job_id.isprintable()
                or not self.job_id.strip() or len(self.job_id) > 256
                or type(self.height) is not int or not 0 <= self.height < 2**32
                or type(self.cert_version) is not int or self.cert_version not in (3, 4)
                or type(self.header) is not bytes or len(self.header) != 76):
            raise PoolProtocolError("Invalid job identity, header or target")
        if self.cert_version == 3:
            if (self.ancestors != () or self.share_target is not None
                    or type(self.target_bytes) is not bytes or len(self.target_bytes) != 32
                    or not any(self.target_bytes)):
                raise PoolProtocolError("Do not infer V4 fields for a V3 job")
            return
        if (self.target_bytes is not None or type(self.ancestors) is not tuple or not 1 <= len(self.ancestors) <= 4
                or type(self.share_target) is not int or not 0 < self.share_target < 2**256):
            raise PoolProtocolError("V4 requires a share target and 1 to 4 parent-first headers")
        child = self.header
        for parent in self.ancestors:
            if (type(parent) is not bytes or len(parent) != 108
                    or sha256(sha256(parent).digest()).digest() != child[4:36]):
                raise PoolProtocolError("V4 ancestor does not match its child")
            child = parent
        _compact_target(int.from_bytes(self.header[72:76], "little"))

    def mining_job(self):
        """Adapt only V4 fixtures to the very same MiningJob as the trainer."""
        if self.cert_version != 4:
            raise PoolProtocolError("V3 integer tasks cannot enter FP8")
        from pearl_gateway.blockchain_utils.blockchain_utils import bits_to_target, target_to_bits
        from pearl_gateway.comm.dataclasses import MiningJob
        from pearl_gateway.blockchain_utils.zk_certificate import CertificateVersion

        # The native proof verifier takes a compact target. Never silently
        # round an unconfirmed pool target differently from the GPU.
        if bits_to_target(target_to_bits(self.share_target)) != self.share_target:
            raise PoolProtocolError("Pool target needs an explicit compact rounding rule")
        return MiningJob(self.header, self.share_target, CertificateVersion.PLAIN_FP8, list(self.ancestors))


def _kryptex_notify(params):
    if not isinstance(params, dict) or set(params) != {"job_id", "height", "header", "target", "cert_version"}:
        raise PoolProtocolError("Unexpected K pool notification fields")
    if params["cert_version"] != 3:
        raise PoolProtocolError("K pool V4 wire format is not confirmed")
    return PoolTask(params["job_id"], params["height"], params["cert_version"],
                    _hex(params["header"], 76), _hex(params["target"], 32))


def _plain_encoding(proof):
    if type(proof) is not bytes or not 0 < len(proof) <= 16 << 20:
        raise PoolProtocolError("Expected bounded binary proof data")
    return base64.b64encode(gzip.compress(proof, mtime=0)).decode("ascii")


@dataclass(frozen=True, slots=True)
class V4Preview:
    """An internal handoff, deliberately not a wire message or receipt."""
    job_id: str
    kind: Literal["plain", "zk"]
    size_bytes: int
    gzip_base64_chars: int | None
    zk_body_bytes: int | None = None


class PoolRehearsal:
    """One offline conversation; no real address, endpoint or network transport.

    Keep only the latest job and one request in flight. Object identity ties
    a proof to the notification, even when a pool reuses its job ID.
    """
    def __init__(self):
        self._serial = 0
        self.disconnect()

    def disconnect(self):
        self._auth_id = self._share_id = None
        self.authorized = False
        self.current = None
        self._submitted = set()

    def authorize_fixture(self):
        self.disconnect()
        self._serial += 1
        self._auth_id = self._serial
        return _line({"id": self._serial, "method": "mining.authorize", "params": {
            "wallet": "<offline>/fixture", "agent": "GuiPilot-rehearsal/1",
            "password": "d=2097152", "type": "v2", "devices": ["synthetic"]}})

    def _replace(self, job):
        if job == self.current:
            return
        self.current = job
        self._share_id = None
        self._submitted.clear()

    def receive(self, line: bytes) -> str:
        """Consume a documented V3 server message. Unexpected input fails closed."""
        try:
            message = _parse(line)
            if "id" not in message:
                raise PoolProtocolError("Missing request id")
            request = message["id"]
            if request is None:
                if not self.authorized or message.get("method") != "mining.notify":
                    raise PoolProtocolError("Job before authorization or unknown method")
                self._replace(_kryptex_notify(message.get("params")))
                return "v3_job"
            if type(request) is not int or request <= 0 or "method" in message:
                raise PoolProtocolError("Invalid response envelope")
            if request not in (self._auth_id, self._share_id):
                return "ignored_late_reply"
            if not {"result", "error"} <= message.keys() or type(message["result"]) is not bool:
                raise PoolProtocolError("Invalid result or missing error field")
            ok = message["result"] is True and message["error"] is None
            if request == self._auth_id:
                self._auth_id = None
                self.authorized = ok and message.get("type") == "v2"
                return "authorized" if self.authorized else "authorization_failed"
            self._share_id = None
            return "simulated_accept" if ok else "simulated_reject"
        except PoolProtocolError:
            self.disconnect()
            raise

    def submit_v3_fixture(self, task: PoolTask, proof: bytes) -> bytes:
        """Encode an opaque V3 test payload. Never used with a V4 candidate."""
        if task is not self.current or not self.authorized or task.cert_version != 3:
            raise PoolProtocolError("Not the active V3 fixture")
        if self._share_id is not None:
            raise PoolProtocolError("A simulated response is still pending")
        encoded = _plain_encoding(proof)
        digest = sha256(proof).digest()
        if digest in self._submitted or len(self._submitted) >= 256:
            raise PoolProtocolError("Repeated proof or fixture limit reached")
        self._submitted.add(digest)
        self._serial += 1
        self._share_id = self._serial
        return _line({"id": self._share_id, "method": "mining.submit", "params": {
            "job_id": task.job_id, "plain_proof": encoded}})

    def use_v4_fixture(self, task: PoolTask):
        """Explicit transition to a separate simulated dialect, not negotiation."""
        self.disconnect()
        if not isinstance(task, PoolTask) or task.cert_version != 4:
            raise PoolProtocolError("Expected a normalized V4 fixture")
        # A fresh token even when the same immutable fixture is re-used.
        self.current = replace(task)
        return self.current

    def _require_v4(self, task):
        if task is None or task is not self.current or task.cert_version != 4:
            raise PoolProtocolError("Missing or stale V4 fixture")

    def preview(self, task: PoolTask, plain, *, kind: Literal["plain", "zk"]) -> V4Preview:
        """Validate using the pinned Pearl library. Nothing leaves this process.

        Even the plain variant returns only counts. Compression is a size
        estimate under V3 framing, never a guess at a live V4 submission.
        """
        self._require_v4(task)
        if kind not in ("plain", "zk"):
            raise PoolProtocolError("Unknown proof handoff")
        from pearl_gateway.blockchain_utils.blockchain_utils import target_to_bits
        from pearl_mining import IncompleteBlockHeader, PlainProofV4, verify_plain_proof_for_cert_version

        job = task.mining_job()
        header = IncompleteBlockHeader.from_bytes(task.header)
        bits = target_to_bits(job.target)
        if not isinstance(plain, PlainProofV4):
            raise PoolProtocolError("Expected PlainProofV4")
        if kind == "plain":
            raw = bytes(plain.to_bytes())
            payload = _plain_encoding(raw)
            # Reparse our own bounded bytes, not untrusted network input.
            plain = PlainProofV4.from_bytes(gzip.decompress(base64.b64decode(payload, validate=True)))
            if bytes(plain.to_bytes()) != raw:
                raise PoolProtocolError("Plain proof changed during encoding")
        headers = tuple(bytes(h.to_bytes()) for h in (*plain.ancestor_chain, plain.ancestor_header))
        if headers != task.ancestors[:len(headers)]:
            raise PoolProtocolError("Opening does not match this job's parents")
        valid, _ = verify_plain_proof_for_cert_version(4, header, plain, nbits_override=bits)
        if not valid:
            raise PoolProtocolError("Invalid V4 share or target")
        self._require_v4(task)
        if kind == "plain":
            return V4Preview(task.job_id, kind, len(raw), len(payload))

        from pearl_gateway.blockchain_utils.pearl_header import PearlHeader
        from pearl_gateway.blockchain_utils.zk_certificate import CertificateProof, ZKCertificate
        from pearl_gateway.proof_worker import prove
        from pearl_mining import BlockHeader, Fp8Verifier

        public, data = prove(4, task.header, plain.to_base64())
        self._require_v4(task)
        certificate = ZKCertificate.from_pearl_header(
            PearlHeader(header), CertificateProof(public, data), cert_version=job.cert_version,
            ancestor_headers=[PearlHeader.deserialize(h) for h in headers[:-1]],
        )
        wire = certificate.serialize()
        restored = ZKCertificate.deserialize(bytes.fromhex(wire.hex()))
        if (restored.cert_version != job.cert_version
                or restored.header_hash != sha256(sha256(task.header + restored.get_proof_commitment()).digest()).digest()
                or tuple(h.serialize() for h in restored.ancestor_headers) != headers[:-1]):
            raise PoolProtocolError("Certificate does not match the pool job")
        chain = [BlockHeader.from_bytes(h.serialize()) for h in restored.ancestor_headers]
        body = restored.proof
        Fp8Verifier.generate(body.public_data).verify_share(header, chain, body.public_data, body.proof_data, bits)
        self._require_v4(task)
        return V4Preview(task.job_id, kind, len(wire), None, len(body.proof_data))
