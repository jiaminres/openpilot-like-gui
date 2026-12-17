"""Standalone loopback-only Pearl test gateway with upstream liveness checks."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import time


class LiveTemplates:
    """Protect the upstream solo scheduler from retaining disconnected work."""
    def __init__(self, node, cache, network):
        self.node, self.cache, self.network = node, cache, network

    async def get_block_template(self):
        try:
            async with asyncio.timeout(4):
                info = await self.node._make_rpc_call("getblockchaininfo")
                if info["chain"] != self.network:
                    raise ConnectionError("Unexpected local node chain")
                if self.network != "regtest" and not await self.node._make_rpc_call("getconnectioncount"):
                    raise ConnectionError("No testnet peers")
                tmpl = await self.node.get_block_template()
                if int(tmpl.required_cert_version) != 4 or not tmpl.ancestor_headers:
                    raise ValueError("Test node is not ready for V4")
                if tmpl.height != info["blocks"] + 1:
                    raise ConnectionError("Node tip changed during template refresh")
                return tmpl
        except Exception:
            # The upstream scheduler logs a failed refresh, but does not
            # invalidate its previous template in solo mode.
            await self.cache.clear()
            raise


async def run(args):
    from guipilot.quant.pearl_runtime import require_pearl
    require_pearl()
    from bitcoinutils.bech32 import encode
    from pearl_gateway.pearl_gateway import PearlGateway

    if os.getenv("POOL_STRATUM_URL"):
        raise ValueError("Pool configuration is not allowed in the test gateway")
    settings = dict(line.strip().split("=", 1) for line in args.node_config.read_text().splitlines()
                    if line.startswith(("rpcuser=", "rpcpass=")))
    os.environ.update(PEARLD_RPC_URL=f"http://127.0.0.1:{args.rpc_port}",
                      PEARLD_RPC_USER=settings["rpcuser"], PEARLD_RPC_PASSWORD=settings["rpcpass"],
                      PEARLD_MINING_ADDRESS=encode("bcrt" if args.network == "regtest" else "tprl", 1, bytes(32)),
                      MINER_RPC_TRANSPORT="tcp", MINER_RPC_PORT=str(args.port),
                      MINER_RPC_HOST="127.0.0.1", MINER_RPC_MAX_PENDING="1")
    worker = PearlGateway(debug_mode=True)
    node = worker.pearl_client
    if node is None:
        raise ValueError("A local test node is required")
    templates = LiveTemplates(node, worker.work_cache, args.network)
    worker.scheduler.pearl_client = templates
    await node.start()
    try:
        tmpl = await templates.get_block_template()
    finally:
        await node.stop()
    await worker.start()
    started = time.monotonic()
    try:
        print(json.dumps(dict(network=args.network, port=args.port, height=tmpl.height,
                              cert_version=4, ready=True)), flush=True)
        while True:
            if args.once and worker.submission_service.accepted_blocks:
                break
            if args.timeout and time.monotonic()-started > args.timeout:
                if args.once:
                    raise TimeoutError("No accepted block during the test interval")
                break
            await asyncio.sleep(.5)
        try:
            height = await asyncio.wait_for(node._make_rpc_call("getblockcount"), timeout=4)
        except (OSError, ValueError):
            height = None
        print(json.dumps(dict(network=args.network, accepted=worker.submission_service.accepted_blocks,
                              rejected=worker.submission_service.rejected_blocks, height=height)), flush=True)
    finally:
        await worker.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node-config", type=Path, required=True)
    parser.add_argument("--rpc-port", type=int, required=True)
    parser.add_argument("--network", choices=("regtest", "testnet", "testnet2"), required=True)
    parser.add_argument("--port", type=int, default=8337)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--once", action="store_true")
    asyncio.run(run(parser.parse_args()))
