"""Synthetic forward projection -> local gateway -> isolated regtest. No trainer."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import json
import os
import socket
import time


def _probe(port):
    import torch
    from guipilot.quant.pearl_ops import pearl_linear
    from guipilot.quant.pearl_gateway import GatewaySource, LocalGateway

    torch.manual_seed(551)
    src = GatewaySource(LocalGateway(port), interval=.5)
    try:
        until = time.monotonic() + 12
        while src.current() is None:
            if time.monotonic() >= until:
                raise RuntimeError("Gateway did not supply V4 work")
            time.sleep(.05)
        weight = torch.randn(3456, 1152, device="cuda", dtype=torch.bfloat16) * .02
        for _ in range(4):
            work = src.current()
            if work is None:
                raise RuntimeError("Local template disappeared")
            x = torch.randn(1024, 1152, device="cuda", dtype=torch.bfloat16)
            y, hit = pearl_linear(x, weight, work)
            if not torch.isfinite(y).all():
                raise RuntimeError("Nonfinite synthetic projection")
            if hit is not None:
                src.offer(hit)
            if src.metrics()["pearl_counts"].get("queued"):
                break
            time.sleep(1.)
    finally:
        src.close()
    if not src.metrics()["pearl_counts"].get("queued"):
        raise RuntimeError(f"No V4 proof entered gateway: {src.metrics()}")


async def run(args):
    from guipilot.quant.pearl_runtime import require_pearl
    require_pearl()
    from bitcoinutils.bech32 import encode
    from pearl_gateway.pearl_gateway import PearlGateway

    # Explicit loopback; do not trust a pool URL or payout setting inherited
    # from the user's regular miner. Never transmit data to a remote service.
    if os.getenv("POOL_STRATUM_URL"):
        raise ValueError("Unset POOL_STRATUM_URL to use this isolated probe")
    settings = dict(line.strip().split("=", 1) for line in args.node_config.read_text().splitlines()
                    if line.startswith(("rpcuser=", "rpcpass=")))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    os.environ.update(PEARLD_RPC_URL=f"http://127.0.0.1:{args.rpc_port}",
                      PEARLD_RPC_USER=settings["rpcuser"], PEARLD_RPC_PASSWORD=settings["rpcpass"],
                      PEARLD_MINING_ADDRESS=encode("bcrt", 1, bytes(32)),
                      MINER_RPC_TRANSPORT="tcp", MINER_RPC_PORT=str(port),
                      MINER_RPC_HOST="127.0.0.1", MINER_RPC_MAX_PENDING="2")
    worker = PearlGateway(debug_mode=True)
    node = worker.pearl_client
    if node is None:
        raise ValueError("Only an isolated local regression node is allowed")
    await node.start()
    try:
        info = await node._make_rpc_call("getblockchaininfo")
        if info["chain"] != "regtest":
            raise ValueError("Refusing to use a public network in the acceptance probe")
        height = info["blocks"]
    finally:
        await node.stop()
    await worker.start()
    try:
        await asyncio.to_thread(_probe, port)
        async with asyncio.timeout(240):
            while not worker.submission_service.accepted_blocks:
                if worker.submission_service.rejected_blocks:
                    raise RuntimeError("Regression node rejected the certificate")
                await asyncio.sleep(.5)
        after = await node._make_rpc_call("getblockcount")
        if after <= height:
            raise RuntimeError("Node height did not advance")
        print(json.dumps(dict(chain="regtest", before=height, after=after,
                              block=await node._make_rpc_call("getblockhash", [height+1]))))
    finally:
        await worker.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--node-config", type=Path, required=True)
    parser.add_argument("--rpc-port", type=int, required=True)
    asyncio.run(run(parser.parse_args()))
