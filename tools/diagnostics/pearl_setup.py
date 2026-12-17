"""Check Pearl dependencies, or explicitly install them into a new Windows folder."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request

from guipilot.mission.pearl import COMMIT

ARCHIVE_SHA256 = "57a2d86753934c00876c6079cd7c50a661103b69ddc4d6533be1bff8f0b59a58"
SOURCE_URL = "https://codeload.github.com/pearl-research-labs/pearl/tar.gz/" + COMMIT
SOURCE_NAME = "pearl-" + COMMIT
PACKAGES = (
    "bitcoin-utils==0.8.8", "blake3==1.0.8", "loguru==0.7.3", "fastjsonschema==2.22.3",
    "pydantic==2.14.4", "pydantic-settings==2.16.4", "aiohttp==3.14.5", "sympy==1.14.0",
)
DSL = (
    "quack-kernels==0.6.5", "nvidia-cutlass-dsl==4.9.0", "nvidia-cutlass-dsl-libs-base==4.9.0",
    "nvidia-cutlass-dsl-libs-core==4.9.0", "nvidia-cutlass-dsl-libs-cu13==4.9.0",
    "apache-tvm-ffi==0.1.16", "cuda-bindings==13.5.1", "cuda-pathfinder==1.9.1",
    "torch-c-dlpack-ext==0.1.5", "cloudpickle==3.1.3",
)


def unpack_source(archive, root):
    with archive.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Pearl source archive SHA-256 mismatch; refusing to build")
    keep = {"miner", "plonky2", "pearl-blake3", "py-pearl-mining", "zk-pow"}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            parts = member.name.split("/")
            if (len(parts) > 1 and parts[0] == SOURCE_NAME and parts[1] in keep
                    and (member.isfile() or member.isdir())):
                tar.extract(member, root, filter="data")
    return root / SOURCE_NAME


def install(root: Path, archive: Path | None, cargo: str):
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Installer requires the project's Windows Python 3.12 environment")
    if not shutil.which(cargo):
        raise RuntimeError("Install the stable Rust MSVC toolchain and C++ build tools first")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    if archive is None:
        archive = root / "source.tar.gz"
        with urllib.request.urlopen(SOURCE_URL, timeout=90) as stream, archive.open("xb") as out:
            shutil.copyfileobj(stream, out)
    source = unpack_source(archive, root)
    pip = [sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--target"]
    subprocess.run([*pip, str(root / "py"), *PACKAGES], check=True)
    subprocess.run([*pip, str(root / "dsl"), "--no-deps", *DSL], check=True)
    build = root / "build"
    env = dict(os.environ, PYO3_PYTHON=sys.executable, CARGO_TARGET_DIR=str(build),
               GUIPILOT_PEARL_HOME=str(root), GUIPILOT_PEARL_DSL=str(root / "dsl"))
    for project, library, flags in (
        ("py-pearl-mining", "pearl_mining", []),
        ("pearl-blake3", "pearl_blake3", ["--features", "extension-module"]),
    ):
        # Run outside the package dir: pearl-blake3's editor toolchain file
        # requests rustfmt, which is not needed to build the extension.
        subprocess.run([cargo, "build", "--locked", "--release", "--manifest-path",
                        str(source / project / "Cargo.toml"), *flags], cwd=root, env=env, check=True)
        shutil.copyfile(build / "release" / (library + ".dll"), root / "py" / (library + ".pyd"))
    subprocess.run([sys.executable, "-m", "tools.diagnostics.pearl_check"], env=env, check=True)
    print(f"Set GUIPILOT_PEARL_HOME={root} when launching the client")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", type=Path, metavar="NEW_DIR")
    parser.add_argument("--archive", type=Path, help="Already downloaded pinned source archive")
    parser.add_argument("--cargo", default="cargo")
    args = parser.parse_args()
    if args.install:
        install(args.install, args.archive, args.cargo)
    else:
        from tools.diagnostics.pearl_check import check
        print(json.dumps(check(), indent=2))


if __name__ == "__main__":
    main()
