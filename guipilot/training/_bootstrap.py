"""Early training entrypoint setup; importing the package does not run this.

Only standard-library/shared-config code is allowed here. This must run before
Torch loads the Windows allocator, not after constructing a training config.
"""
from __future__ import annotations

import os

from guipilot.config_defaults import training_runtime_environment


def configure_training_environment() -> None:
    configured = training_runtime_environment(os.environ)
    for key in ("TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
        # Keep the existing shared-cache policy for omitted/empty paths.
        if not os.environ.get(key):
            os.environ[key] = configured[key]
    for key in ("MIMALLOC_PURGE_DELAY", "MIMALLOC_PURGE_DECOMMITS",
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TRITON_CACHE_AUTOTUNING"):
        if key in configured:
            os.environ.setdefault(key, configured[key])


configure_training_environment()
