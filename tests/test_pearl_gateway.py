from types import SimpleNamespace
import asyncio
from threading import Event
from time import monotonic, sleep

import pytest
import torch

from guipilot.quant.pearl_ops import Work, admissible_stats
from guipilot.quant.pearl_gateway import GatewaySource


def eventually(test):
    limit = monotonic() + 4
    while not test():
        if monotonic() > limit:
            pytest.fail("Timed out waiting for gateway condition")
        sleep(.01)


def test_v4_peak_to_rms_guard_accounts_for_a_single_bad_row():
    # A narrow impulse in a down-projection is a real failure case. Merely
    # checking the whole-matrix norm would dilute it among adjacent tokens.
    stats = torch.empty((8, 34, 2))
    stats[:, :, 0] = 512.
    stats[:, :, 1] = 4.
    assert admissible_stats(stats, 17408)
    stats[4] = 0
    assert admissible_stats(stats, 17408)
    stats[4, 1] = torch.tensor([88.**2, 88.])
    assert not admissible_stats(stats, 17408)
    stats[4] = stats[1]
    stats[5, 2, 0] = float("nan")
    assert not admissible_stats(stats, 17408)


@pytest.mark.parametrize("k", [0, 1])
def test_invalid_job_lengths(k):
    with pytest.raises(ValueError):
        Work(bytes(76+k), bytes(107+k), 1)


def test_gateway_handles_change_duplicate_outage_and_recovery():
    def task(b, version=4):
        return SimpleNamespace(incomplete_header_bytes=bytes([b])*76,
                               parent_header=bytes(108), target=100, cert_version=version)
    jobs = [task(1)]
    submissions = []
    class Client:
        def poll(self):
            if not jobs[0]:
                raise ConnectionError()
            return jobs[0]

        def submit(self, proof, job):
            submissions.append(job)
            return True

    src = GatewaySource(Client(), interval=.02, verify=lambda hit, job:
                        SimpleNamespace(to_bytes=lambda: hit.work.header))
    try:
        eventually(lambda: src.current() is not None)
        hit = SimpleNamespace(work=src.current())
        src.offer(hit)
        eventually(lambda: len(submissions) == 1)
        src.offer(hit)
        eventually(lambda: src.metrics()["pearl_counts"].get("duplicate") == 1)
        jobs[0] = None
        eventually(lambda: src.current() is None)
        assert src.metrics()["pearl_gateway"] == "offline"
        jobs[0] = task(2, version=3)
        eventually(lambda: src.metrics()["pearl_counts"]["retry"] >= 2)
        assert src.current() is None
        jobs[0] = task(3)
        eventually(lambda: src.current() is not None)
        src.offer(hit)
        assert src.metrics()["pearl_counts"]["stale"] == 1
        assert len(submissions) == 1
        assert src.metrics()["pearl_counts"]["queued"] == 1
    finally:
        src.close()
    assert src.current() is None


def test_job_changed_during_proof_and_local_failure_not_silenced():
    def task(b):
        return SimpleNamespace(incomplete_header_bytes=bytes([b])*76,
                               parent_header=bytes(108), target=100, cert_version=4)
    jobs = [task(3)]
    started, proceed = Event(), Event()
    def verify(hit, job):
        if started.is_set():
            raise RuntimeError("broken native verifier")
        started.set()
        assert proceed.wait(3)
        return SimpleNamespace(to_bytes=lambda: b"proof")
    source = GatewaySource(SimpleNamespace(poll=lambda: jobs[0]), interval=.01, verify=verify)
    try:
        eventually(lambda: source.current() is not None)
        hit = SimpleNamespace(work=source.current())
        source.offer(hit)
        assert started.wait(2)
        jobs[0] = task(4)
        eventually(lambda: source.current() != hit.work)
        proceed.set()
        eventually(lambda: source.metrics()["pearl_counts"].get("stale") == 1)
        source.offer(SimpleNamespace(work=source.current()))
        eventually(lambda: source._failure is not None)
        with pytest.raises(RuntimeError, match="worker failed"):
            source.current()
    finally:
        proceed.set()
        with pytest.raises(RuntimeError, match="worker failed"):
            source.close()


def test_external_certificate_parser_checks_bounds_before_native_verify():
    from tools.diagnostics.pearl_verify_block import split_v4
    wire = b"\x04" + bytes(35) + (240).to_bytes(4, "little") + bytes(240)
    wire += (500).to_bytes(4, "little") + bytes(500) + b"\x02" + bytes(216)
    assert split_v4(wire + bytes(109)) == len(wire)
    for fragment in (wire[:5], wire[:40], wire[:-1], wire + bytes(108),
                     b"\x03" + wire[1:], wire[:36] + b"\xff"*4 + wire[40:],
                     wire[:-217] + b"\x04" + bytes(5*108+1)):
        with pytest.raises(ValueError):
            split_v4(fragment)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires concurrent CUDA transfer")
def test_deferred_status_is_ordered_bounded_and_drains_the_last_record():
    from guipilot.quant.pearl_ops import HitReader
    hits = []
    reader = HitReader(hits.append, limit=1024)
    for i in (1, 0, 2, 3):
        item = SimpleNamespace(signal=SimpleNamespace(record=torch.tensor([i], device="cuda")),
                               planes=(torch.empty(256, dtype=torch.int8, device="cuda"),))
        item.result = lambda current=item: int(current.signal.record[0]) or None
        assert reader.capture(item) is None
    assert hits == [1, 2]
    reader.drain()
    reader.drain()
    assert hits == [1, 2, 3] and reader.deferred == 4
    item.planes = (torch.empty(1025, dtype=torch.int8, device="cuda"),)
    item.signal.record = torch.tensor([9], device="cuda")
    assert reader.capture(item) == 9 and reader.blocking == 1


@pytest.mark.parametrize("reason", ["busy", "lost", "stale", "rollover"])
def test_gateway_retries_only_confirmed_backpressure_against_same_job(reason):
    from guipilot.quant.pearl_gateway import GatewayRejected
    job = SimpleNamespace(incomplete_header_bytes=bytes(76), parent_header=bytes(108),
                          target=100, cert_version=4)
    attempts = []

    def submit(proof, offered):
        attempts.append(offered.target)
        if len(attempts) == 1:
            if reason == "lost":
                raise TimeoutError
            if reason == "rollover":
                job.target = 123
            raise GatewayRejected("stale" if reason == "stale" else "busy")
        return True

    src = GatewaySource(SimpleNamespace(poll=lambda: job, submit=submit), interval=.01,
                        verify=lambda *args: SimpleNamespace(to_bytes=lambda: b"proof"))
    try:
        eventually(lambda: src.current() is not None)
        src.offer(SimpleNamespace(work=src.current()))
        expected = {"busy": "queued", "lost": "unconfirmed", "stale": "stale", "rollover": "stale"}
        eventually(lambda: src.metrics()["pearl_counts"].get(expected[reason]) == 1)
        assert attempts == ([100, 100] if reason == "busy" else [100])
        assert src.metrics()["pearl_counts"]["verified"] == 1
    finally:
        src.close()


@pytest.mark.parametrize("broken", ["node", "peers", "chain", "height", "version"])
def test_testnet_supervisor_revokes_stale_template_on_upstream_outage(broken):
    from tools.diagnostics.pearl_node_gateway import LiveTemplates

    async def test():
        class Node:
            async def _make_rpc_call(self, method):
                if broken == "node":
                    raise ConnectionError("offline")
                if method == "getconnectioncount":
                    return 0 if broken == "peers" else 1
                return dict(chain="mainnet" if broken == "chain" else "testnet2", blocks=42)

            async def get_block_template(self):
                return SimpleNamespace(height=99 if broken == "height" else 43, ancestor_headers=[1],
                                       required_cert_version=3 if broken == "version" else 4)

        class Cache:
            live = True

            async def clear(self):
                self.live = False

        cache = Cache()
        guarded = LiveTemplates(Node(), cache, "testnet2")
        with pytest.raises((ConnectionError, ValueError)):
            await guarded.get_block_template()
        assert not cache.live

    asyncio.run(test())
