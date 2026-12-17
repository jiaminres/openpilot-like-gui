"""Local dependency check. No connections, jobs or mining; no model is opened."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys

from guipilot.mission.pearl import COMMIT
from guipilot.quant.pearl_runtime import require_pearl


def check(*, cuda=False):
    require_pearl()
    import pearl_mining
    import torch
    from guipilot.quant import pearl_replay, pearl_seed, pearl_vision
    from miner_base import protocol
    from pearl_gemm import default_mixed_gemm_config

    cfg = protocol.default_mining_config(1152, 32, ltile_cols=64, device=protocol.Device.BLACKWELL)
    if len(cfg.p_b(3456)) != 19 or not callable(default_mixed_gemm_config):
        raise RuntimeError("Unsupported V4 SM120 job geometry")
    packages = {}
    for name in ("nvidia-cutlass-dsl", "quack-kernels", "apache-tvm-ffi", "triton-windows", "triton"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    info = dict(python=sys.version.split()[0], torch=torch.__version__, packages=packages,
                expected_pearl_source=COMMIT, cert_version=pearl_mining.CERT_VERSION_PLAIN_FP8,
                modules=[m.__name__ for m in (pearl_replay, pearl_seed, pearl_vision)],
                cuda_checked=cuda)
    if cuda:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("These Pearl diagnostics require SM120")
        info["gpu"] = torch.cuda.get_device_name()
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Also initialize CUDA and check SM120")
    print(json.dumps(check(**vars(parser.parse_args())), indent=2))
