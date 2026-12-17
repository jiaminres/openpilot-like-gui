from __future__ import annotations

import os

from setuptools import Extension, setup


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
if os.name == "nt" and os.environ.get("GUIPILOT_BUILD_DXGI") != "0":
  # Wheels can still be installed without MSVC. Explicit builds must fail loudly.
  ext_modules.append(Extension(
    "guipilot._desktop_dxgi",
    sources=["guipilot/capture/csrc/desktop_dxgi.cpp"],
    libraries=["d3d11", "dxgi", "user32"],
    extra_compile_args=["/O2", "/std:c++17", "/EHsc"],
    optional=os.environ.get("GUIPILOT_BUILD_DXGI") != "1",
  ))
setup(ext_modules=ext_modules, cmdclass=cmdclass)
