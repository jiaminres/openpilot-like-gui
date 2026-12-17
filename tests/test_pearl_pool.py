"""In-memory K pool wire contract; tests must never need GPU or a pool account."""
import base64
from dataclasses import replace
import gzip
import json
import os
import socket
import subprocess
import sys

import pytest

from guipilot.quant.pearl_pool import PoolProtocolError, PoolRehearsal
from tools.diagnostics.pearl_pool_replay import fixture, replay_v3


def line(obj):
    return (json.dumps(obj) + "\n").encode()


def notify(**changes):
    fields = dict(header=fixture().header.hex(), height=100000, job_id="job1",
                  target="01" + "00" * 31, cert_version=3)
    return line(dict(id=None, method="mining.notify", params={**fields, **changes}))


def authorized():
    state = PoolRehearsal()
    auth = json.loads(state.authorize_fixture())
    assert auth["method"] == "mining.authorize" and auth["params"]["type"] == "v2"
    assert state.receive(line(dict(id=auth["id"], type="v2", result=True, error=None))) == "authorized"
    return state


def test_v3_session_framing_and_opaque_target():
    state = authorized()
    assert state.receive(notify()) == "v3_job"
    task = state.current
    assert task.cert_version == 3 and task.target_bytes == bytes.fromhex("01" + "00" * 31)
    assert task.share_target is None
    with pytest.raises(PoolProtocolError, match="integer"):
        task.mining_job()
    raw = bytes(range(256)) * 20
    wire = state.submit_v3_fixture(task, raw)
    assert wire.count(b"\n") == 1 and wire.endswith(b"\n")
    message = json.loads(wire)
    assert message["method"] == "mining.submit" and message["params"]["job_id"] == task.job_id
    assert set(message["params"]) == {"plain_proof", "job_id"}
    assert gzip.decompress(base64.b64decode(message["params"]["plain_proof"], validate=True)) == raw
    with pytest.raises(PoolProtocolError, match="pending"):
        state.submit_v3_fixture(task, b"second")
    assert state.receive(line(dict(id=message["id"], result=True, error=None))) == "simulated_accept"
    with pytest.raises(PoolProtocolError, match="Repeated"):
        state.submit_v3_fixture(task, raw)
    second = json.loads(state.submit_v3_fixture(task, b"second"))
    assert state.receive(line(dict(id=second["id"], result=True, error="error"))) == "simulated_reject"


@pytest.mark.parametrize("bad", [
    notify(cert_version=4), notify(cert_version=4, ancestor_headers=[fixture().ancestors[0].hex()]),
    notify(cert_version=3.0), notify(cert_version=True), notify(cert_version=1),
    notify(target="00"*32), notify(target="01"*33), notify(target="ff"*31+"zz"),
    notify(header="00"*75), notify(height=True), notify(height=-1), notify(job_id=""),
    notify(job_id="not\nallowed"), notify(ancestor_headers=[]), notify()[:-1],
    notify()+notify(), b'{"id":null,"id":2}\n', b'[]\n', b'\xff\n',
    pytest.param(b' '*65536 + b'\n', id="line-too-long"),
    line(dict(id=None, method="mining.notify", params=["unconfirmed"])),
    line(dict(id=True, result=True, error=None)),
])
def test_invalid_or_unconfirmed_wire_revokes_prior_job(bad):
    state = authorized()
    state.receive(notify())
    with pytest.raises(PoolProtocolError):
        state.receive(bad)
    assert state.current is None and not state.authorized


def test_no_support_is_inferred_from_login_or_unknown_messages():
    state = PoolRehearsal()
    with pytest.raises(PoolProtocolError):
        state.receive(notify())
    for kind, ok in [("v4", True), ("v2", False)]:
        request = json.loads(state.authorize_fixture())
        status = state.receive(line(dict(id=request["id"], result=ok, error=None, type=kind)))
        assert status == "authorization_failed" and not state.authorized and state.current is None


def test_reconnect_job_reuse_or_target_change_cannot_accept_a_late_reply():
    state = authorized()
    state.receive(notify())
    original = state.current
    request = json.loads(state.submit_v3_fixture(original, b"one"))
    reply = line(dict(id=request["id"], result=True, error=None))
    state.receive(notify())
    assert state.current is original
    state.receive(notify(target="02"*32))
    assert state.current is not original
    with pytest.raises(PoolProtocolError):
        state.submit_v3_fixture(original, b"one")
    assert state.receive(reply) == "ignored_late_reply"
    state.disconnect()
    auth = json.loads(state.authorize_fixture())
    assert state.receive(reply) == "ignored_late_reply" and not state.authorized
    state.receive(line(dict(id=auth["id"], type="v2", result=True, error=None)))
    state.receive(notify())
    assert state.current == original and state.current is not original
    with pytest.raises(PoolProtocolError):
        state.submit_v3_fixture(original, b"one")


def test_v4_rehearsal_never_inherits_a_v3_wire_session():
    state = authorized()
    state.receive(notify())
    integer = state.current
    live = state.use_v4_fixture(fixture())
    assert not state.authorized and live.network_target == 0x061D88 << 184
    assert live.share_target == 1 << 240
    for task in (integer, live):
        with pytest.raises(PoolProtocolError):
            state.submit_v3_fixture(task, b"not sent")
    state.use_v4_fixture(live)
    with pytest.raises(PoolProtocolError, match="stale"):
        state.preview(live, None, kind="plain")
    with pytest.raises(PoolProtocolError, match="Unknown"):
        state.preview(state.current, None, kind="guess")
    with pytest.raises(PoolProtocolError):
        state.use_v4_fixture(integer)
    assert state.current is None


@pytest.mark.parametrize("fields", [
    dict(ancestors=()), dict(ancestors=(bytes(107),)), dict(ancestors=(bytes(108),)),
    dict(ancestors=fixture().ancestors*2), dict(ancestors=fixture().ancestors*5),
    dict(share_target=None), dict(share_target=True), dict(share_target=0),
    dict(share_target=2**256), dict(target_bytes=b"a"*32),
    dict(header=fixture().header[:72]+bytes(4)), dict(header=fixture().header[:72]+bytes.fromhex("00008020")),
])
def test_v4_rejects_bad_ancestry_or_missing_difficulty(fields):
    with pytest.raises(PoolProtocolError):
        replace(fixture(), **fields)


def test_protocol_replay_is_offline_and_leaves_no_wallet_or_proof_in_output(monkeypatch):
    def forbidden(*_a, **_kw):
        pytest.fail("No connections in a protocol fixture")
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    assert replay_v3() == ["authorized", "v3_job", "simulated_accept"]
    out = subprocess.run([sys.executable, "-m", "tools.diagnostics.pearl_pool_replay"],
                         text=True, capture_output=True, check=True, timeout=15)
    info = json.loads(out.stdout)
    assert info["v4_kryptex_wire"] == "unconfirmed"
    assert info["offline"] and info["network_submissions"] == 0
    assert not any(s in out.stdout + out.stderr for s in ("wallet", "plain_proof", "<offline>", "password"))


@pytest.mark.skipif(os.getenv("GUIPILOT_TEST_PEARL_NATIVE") != "1",
                    reason="optional pinned V4 bindings; CPU only")
def test_native_closure_does_not_leak_or_follow_a_replaced_task(monkeypatch):
    from guipilot.quant.pearl_runtime import require_pearl
    require_pearl()
    from pearl_gateway import proof_worker
    from tools.diagnostics.pearl_pool_replay import synthetic_opening

    def offline(*args, **kwargs):
        pytest.fail("Synthetic proof replay must not use a socket")
    monkeypatch.setattr(socket, "create_connection", offline)
    monkeypatch.setattr(socket.socket, "connect", offline)
    rehearsal = PoolRehearsal()
    task = rehearsal.use_v4_fixture(fixture())
    proof = synthetic_opening(task)
    plain = rehearsal.preview(task, proof, kind="plain")
    assert plain.size_bytes == len(proof.to_bytes()) and plain.gzip_base64_chars > 0
    assert not hasattr(plain, "payload") and not hasattr(plain, "plain_proof")
    # A small target from the actual header is not equivalent to the fixture share target.
    hard = rehearsal.use_v4_fixture(replace(task, share_target=task.network_target))
    with pytest.raises(PoolProtocolError, match="Invalid V4 share"):
        rehearsal.preview(hard, proof, kind="plain")
    with pytest.raises(PoolProtocolError, match="rounding"):
        replace(task, share_target=task.share_target + 1).mining_job()
    changed = rehearsal.use_v4_fixture(replace(task, header=task.header[:68]+b"abcd"+task.header[72:]))
    with pytest.raises(PoolProtocolError, match="Invalid V4 share"):
        rehearsal.preview(changed, proof, kind="plain")
    fresh = rehearsal.use_v4_fixture(task)

    def rotate_during_proving(*args):
        rehearsal.use_v4_fixture(fresh)
        return b"discard", b"discard"

    monkeypatch.setattr(proof_worker, "prove", rotate_during_proving)
    with pytest.raises(PoolProtocolError, match="stale"):
        rehearsal.preview(fresh, proof, kind="zk")
