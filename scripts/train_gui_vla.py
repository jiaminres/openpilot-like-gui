from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
# 将本仓库的 guipilot 包目录插入导入路径，保证直接运行脚本时优先使用当前源码。
sys.path.insert(0, str(ROOT / "guipilot"))

# fla 在 Windows import 时会打印一条固定兼容性 warning；项目已经显式校验算子栈，
# 面试/生产 CLI 日志中不再重复展示这条第三方提示。
logging.getLogger("fla").setLevel(logging.ERROR)

# Triton 旧 API 弃用提示不是训练异常，保留真正的 RuntimeError/Traceback。
warnings.filterwarnings(
  "ignore",
  message=r"tl\.make_block_ptr is deprecated\..*",
  category=UserWarning,
  module=r"triton\.language\.core",
)

# 永久 Full Backward Hook 在输入无需梯度时会由 PyTorch 按输出梯度触发；这是参数生命周期设计的预期路径。
# 只过滤这条固定提示，避免每层、每步重复写日志，其他 Autograd Warning 仍正常显示。
warnings.filterwarnings(
  "ignore",
  message=r"Full backward hook is firing when gradients are computed with respect to module outputs.*",
  category=UserWarning,
)

from guipilot.training.cli import main  # noqa: E402


if __name__ == "__main__":
  # 把 CLI 主函数返回值转换为进程退出码，供 PowerShell/GUI 启动器判断训练是否成功。
  raise SystemExit(main())
