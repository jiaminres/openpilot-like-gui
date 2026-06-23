from __future__ import annotations

import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension


setup(
  ext_modules=[
    CppExtension(
      name="guipilot._cpu_adamw_ext",
      sources=["guipilot/guipilot/training/csrc/cpu_adamw.cpp"],
      extra_compile_args={
        "cxx": ["/O2", "/std:c++17"] if os.name == "nt" else ["-O3", "-std=c++17"],
      },
    )
  ],
  cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
)
