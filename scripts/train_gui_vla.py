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

from guipilot.training.cli import main


if __name__ == "__main__":
  # 把 CLI 主函数返回值转换为进程退出码，供 PowerShell/GUI 启动器判断训练是否成功。
  raise SystemExit(main())
