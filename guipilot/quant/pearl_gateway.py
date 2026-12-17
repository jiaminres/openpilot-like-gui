"""Optional V4 gateway. Only loopback, only explicit opt-in; never starts a miner."""
from __future__ import annotations

from collections import Counter, OrderedDict
import hashlib
import json
import os
import queue
import socket
import threading
from time import monotonic

from guipilot.quant.pearl_proof import verify_candidate, work_from_job


class GatewayRejected(ConnectionError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


class LocalGateway:
    """The upstream RPC acknowledges enqueue only; that is NOT a pool acceptance."""
    def __init__(self, port):
        if not 0 < port < 65536:
            raise ValueError("Invalid local Pearl RPC port")
        self.port = port

    def call(self, method, params):
        msg = {"id": 1, "jsonrpc": "2.0", "method": method, "params": params}
        with socket.create_connection(("127.0.0.1", self.port), timeout=2) as sock:
            sock.sendall(json.dumps(msg, separators=(",", ":")).encode() + b"\n")
            with sock.makefile("rb") as reader:
                line = reader.readline(65537)
        if not line.endswith(b"\n") or len(line) > 65536:
            raise ConnectionError("Incomplete or oversized gateway reply")
        response = json.loads(line)
        if isinstance(response, dict) and response.get("id") == 1 and isinstance(response.get("error"), dict):
            message = str(response["error"].get("message", "")).lower()
            raise GatewayRejected("busy" if "queue full" in message else
                                  "stale" if "stale job" in message else "rejected")
        if (not isinstance(response, dict) or response.get("id") != 1
                or response.get("error") is not None or "result" not in response):
            raise ConnectionError("Gateway paused, rejected, or returned invalid RPC")
        return response["result"]

    def poll(self):
        from pearl_gateway.comm.dataclasses import MiningJob
        data = self.call("getMiningInfo", {})
        if not isinstance(data, dict) or data.get("cert_version") != 4:
            raise ConnectionError("Waiting for a compatible V4 job")
        job = MiningJob.from_dict(data)
        work_from_job(job)
        return job

    def submit(self, proof, job):
        result = self.call("submitPlainProof", {
            "plain_proof": proof.to_base64(), "mining_job": job.to_dict()})
        return result == "submitted"


class GatewaySource:
    """Bound the raw CPU opening queue for standalone V4 diagnostics."""
    def __init__(self, client=None, *, verify=verify_candidate, interval=1.0):
        if not 0.0 < interval <= 30.:
            raise ValueError("Invalid V4 job polling interval")
        self.client = client or LocalGateway(int(os.getenv("GUIPILOT_PEARL_PORT", "8337")))
        self._verify, self._interval = verify, interval
        self._lock = threading.Lock()
        self._job = self._failure = None
        self._deadline = 0.
        self._busy_until = 0.
        self._backoff = .5
        self._counts = Counter()
        self._seen = OrderedDict()
        self._stop = threading.Event()
        self._queue = queue.Queue(maxsize=1)
        self._workers = [threading.Thread(target=fn, name=name, daemon=True)
                         for name, fn in (("pearl-job", self._poll), ("pearl-proof", self._submit))]
        for thread in self._workers:
            thread.start()

    def _inc(self, key):
        with self._lock:
            self._counts[key] += 1

    def _poll(self):
        delay = self._interval
        while not self._stop.is_set():
            try:
                job = self.client.poll()
                work = work_from_job(job)
            except (OSError, ValueError, TypeError, KeyError, IndexError, UnicodeError):
                with self._lock:
                    self._job = None
                    self._counts["retry"] += 1
                delay = min(delay * 2, 30.)
            except BaseException as exc:
                self._failure = exc
                return
            else:
                with self._lock:
                    if self._job is None or self._job[0] != work:
                        self._counts["jobs"] += 1
                        self._busy_until, self._backoff = 0., .5
                    self._job = work, job
                    self._deadline = monotonic() + max(5., 3 * self._interval)
                delay = self._interval
            self._stop.wait(delay)

    def current(self):
        if self._failure is not None:
            raise RuntimeError("Pearl worker failed") from self._failure
        with self._lock:
            if self._job is None or monotonic() >= self._deadline or self._stop.is_set():
                return None
            return self._job[0]

    def offer(self, candidate):
        with self._lock:
            if (self._job is None or self._job[0] != candidate.work or self._stop.is_set()
                    or monotonic() >= self._deadline):
                self._counts["stale"] += 1
                return
            try:
                self._queue.put_nowait((candidate, self._job[1]))
            except queue.Full:
                self._counts["busy"] += 1

    def can_publish(self, work):
        # Suppress only publication; quantization/replay stays on the same
        # numerical path while the proof worker catches up.
        return (self.current() == work and monotonic() >= self._busy_until
                and not self._queue.full())

    def _live(self, work):
        with self._lock:
            return self._job is not None and self._job[0] == work and monotonic() < self._deadline

    def _publish(self, proof, job, work):
        # A definite queue-full reply means the proof was NOT enqueued.
        # Keep this one verified proof for a bounded retry. A lost reply is
        # ambiguous: don't retry it, nor resubmit after a job rollover.
        for attempt in range(3):
            if not self._live(work):
                self._inc("stale")
                return
            try:
                accepted = self.client.submit(proof, job)
            except GatewayRejected as exc:
                self._inc(exc.reason)
                if exc.reason != "busy":
                    return
                with self._lock:
                    if not self._job or self._job[0] != work:
                        return
                    delay = self._backoff
                    self._busy_until = monotonic() + delay
                    self._backoff = min(8., delay * 2)
                if attempt == 2 or self._stop.wait(min(1., delay)):
                    return
            except (OSError, ValueError):
                self._inc("unconfirmed")
                return
            else:
                with self._lock:
                    if self._job and self._job[0] == work:
                        self._busy_until, self._backoff = 0., .5
                    self._counts["queued" if accepted else "rejected"] += 1
                return

    def _submit(self):
        while not self._stop.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=.2)
            except queue.Empty:
                continue
            try:
                candidate, job = item
                if not self._live(candidate.work):
                    self._inc("stale")
                    continue
                proof = self._verify(candidate, job)
                if proof is None:
                    self._inc("policy_filtered")
                    continue
                self._inc("verified")
                digest = hashlib.sha256(proof.to_bytes()).digest()
                if digest in self._seen:
                    self._inc("duplicate")
                    continue
                self._seen[digest] = None
                if len(self._seen) > 1024:
                    self._seen.popitem(last=False)
                self._publish(proof, job, candidate.work)
            except BaseException as exc:
                self._failure = exc
                return
            finally:
                del candidate, item
                self._queue.task_done()

    def metrics(self):
        online = self.current() is not None
        with self._lock:
            return {"pearl_gateway": "v4" if online else "offline",
                    "pearl_counts": dict(self._counts)}

    def close(self):
        self._stop.set()
        for thread in self._workers:
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError("Pearl worker did not drain")
        if self._failure is not None:
            raise RuntimeError("Pearl worker failed") from self._failure
