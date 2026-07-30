from __future__ import annotations

import os

from setuptools import setup


def optional_cpu_adamw_extension():
  # 普通安装不要求编译器；只有显式构建可选融合优化器时才导入 PyTorch 构建工具。
  if os.environ.get("GUIPILOT_BUILD_CPU_ADAMW_EXT") != "1":
    return [], {}

  from torch.utils.cpp_extension import BuildExtension, CppExtension

  extension = CppExtension(
    name="guipilot._cpu_adamw_ext",
    sources=["guipilot/training/csrc/cpu_adamw.cpp"],
    extra_compile_args={
      "cxx": ["/O2", "/std:c++17"] if os.name == "nt" else ["-O3", "-std=c++17"],
    },
  )
  return [extension], {"build_ext": BuildExtension.with_options(use_ninja=False)}


ext_modules, cmdclass = optional_cpu_adamw_extension()
setup(ext_modules=ext_modules, cmdclass=cmdclass)
