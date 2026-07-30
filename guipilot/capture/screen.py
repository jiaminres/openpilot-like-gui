from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np


def configure_windows_dpi_awareness() -> bool:
    """在创建窗口或读取屏幕坐标前启用 Windows 物理像素坐标。"""

    # 非 Windows 没有 DPI 虚拟化问题，返回 True 表示无需额外配置。
    if sys.platform != "win32":
        return True

    # ------------------------------- Windows 10 Per-Monitor V2 -------------------------------
    try:
        user32 = ctypes.windll.user32

        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2=-4，使 Tk 选框和多屏截图都使用当前显示器物理坐标。
        if bool(user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))):
            return True

    except (AttributeError, OSError):
        # 旧版 Windows 没有该 API，继续尝试 Windows 8.1 接口。
        pass

    # ------------------------------- Windows 8.1 Per-Monitor -------------------------------
    try:
        result = int(ctypes.windll.shcore.SetProcessDpiAwareness(2))

        # 0 是 S_OK；E_ACCESSDENIED 表示进程更早已经设置过 DPI awareness，同样无需降级。
        if result in (0, -2147024891, 0x80070005):
            return True
    except (AttributeError, OSError):
        pass

    # ------------------------------- Vista 系统 DPI fallback -------------------------------
    try:
        return bool(ctypes.windll.user32.SetProcessDPIAware())
    except (AttributeError, OSError):
        # 调用方仍可启动，但应把 False 视为坐标对齐能力未确认。
        return False


@dataclass(frozen=True, slots=True)
class ScreenCaptureRegion:
    # left/top 是屏幕捕获区域左上角坐标。
    left: int
    top: int

    # width/height 是捕获区域尺寸，必须为正。
    width: int
    height: int

    def __post_init__(self) -> None:
        # 四个坐标字段都必须是真实整数；bool/float 不能在 bbox 计算时被静默接受。
        for field_name, field_value in (
                ("left", self.left),
                ("top", self.top),
                ("width", self.width),
                ("height", self.height),
        ):
            if isinstance(field_value, bool) or not isinstance(field_value, Integral):
                raise ValueError(f"screen capture region {field_name} must be an integer")

        # 捕获区域不能是空区域或反向区域。
        if self.width <= 0 or self.height <= 0:
            raise ValueError("screen capture region width and height must be positive")

        # numpy integer 等 Integral 在边界上统一固化为 Python int，保证 bbox 类型稳定。
        object.__setattr__(self, "left", int(self.left))
        object.__setattr__(self, "top", int(self.top))
        object.__setattr__(self, "width", int(self.width))
        object.__setattr__(self, "height", int(self.height))

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        # Pillow ImageGrab 使用 (left, top, right, bottom) bbox。
        return (self.left, self.top, self.left + self.width, self.top + self.height)


class PillowScreenSource:
    """通过 Pillow ImageGrab 从本机桌面捕获 RGB 帧。"""

    def __init__(
            self,
            *,
            region: ScreenCaptureRegion | None = None,
            target_size: tuple[int, int] | None = None,
            grabber: Callable[[tuple[int, int, int, int] | None], Any] | None = None,
    ):
        # region=None 表示捕获整个屏幕。
        self.region = region

        # target_size 用于把捕获帧缩放到训练/推理期望尺寸。
        self.target_size = _validate_target_size(target_size)

        # grabber 允许测试注入假的 ImageGrab 函数。
        self._grabber = grabber or _pillow_grab

    def frame(self, _step_index: int = 0) -> np.ndarray:
        # _step_index 保持录制循环统一调用签名；真实桌面截图不依赖离线步号。
        # ------------------------------- 抓取并规范化屏幕帧 -------------------------------
        # captured_image 是 ImageGrab 返回的原始 Pillow 对象，必须在本次调用结束前关闭。
        captured_image = self._grabber(self.region.bbox if self.region is not None else None)

        # created_images 记录本函数额外创建的 RGB/resize 对象，finally 会按逆序释放。
        created_images: list[Any] = []

        try:
            # 强制转为 RGB，避免截图源返回 RGBA、P 或其它模式。
            image = captured_image.convert("RGB")

            # convert 通常返回新对象；只有新对象才单独加入关闭列表，避免重复 close。
            if image is not captured_image:
                created_images.append(image)

            # 如果指定 target_size，则使用双线性缩放到模型/录制器要求的固定尺寸。
            if self.target_size is not None:
                resized_image = image.resize(self.target_size, _pillow_bilinear_resample())

                # resize 返回新的 Pillow 对象，替换后续数组转换的数据源。
                created_images.append(resized_image)
                image = resized_image

            # np.array(copy=True) 让返回帧拥有独立存储，Pillow 对象关闭后仍然有效。
            frame = np.array(image, dtype=np.uint8, copy=True)

            # 最后统一校验输出必须是 [H, W, 3] RGB。
            _validate_rgb_frame(frame)
            return frame
        finally:
            # 先关闭 resize/RGB 派生对象，再关闭 ImageGrab 返回的原始对象。
            for image in reversed(created_images):
                image.close()

            # 测试注入也应遵守 Pillow 图像接口；显式关闭避免长时间录制依赖 GC 回收 GDI/像素资源。
            captured_image.close()


class SyntheticRgbScreenSource:
    """用于测试和离线诊断的确定性 RGB 源。"""

    def __init__(self, *, width: int, height: int):
        # 复用 target_size 校验，保证宽高为正且为偶数。
        self.width, self.height = _validate_target_size((width, height))

    def frame(self, step_index: int = 0) -> np.ndarray:
        # x/y 生成稳定渐变背景。
        x = np.linspace(0, 255, self.width, dtype=np.uint8)
        y = np.linspace(0, 255, self.height, dtype=np.uint8)[:, None]

        # red/blue 随 step_index 改变，用于测试连续帧变化。
        red = np.broadcast_to((x.astype(np.uint16) + step_index * 17) % 256, (self.height, self.width)).astype(np.uint8)
        green = np.broadcast_to(y, (self.height, self.width)).astype(np.uint8)
        blue = np.full((self.height, self.width), (32 + step_index * 40) % 256, dtype=np.uint8)

        # 输出 [H, W, 3] RGB 图像。
        return np.stack([red, green, blue], axis=2)


def _pillow_grab(bbox: tuple[int, int, int, int] | None):
    # 延迟导入 Pillow，避免无截图需求的路径强依赖 ImageGrab。
    from PIL import ImageGrab

    if sys.platform == "win32":
        # all_screens=True 允许 bbox 使用主屏左侧/上方显示器产生的负物理坐标。
        return ImageGrab.grab(bbox=bbox, all_screens=True)

    # 非 Windows 保持 Pillow 平台默认行为。
    return ImageGrab.grab(bbox=bbox)


def _pillow_bilinear_resample() -> int:
    # 延迟导入 Pillow Image，返回双线性重采样枚举。
    from PIL import Image

    return Image.Resampling.BILINEAR


def _validate_target_size(target_size: tuple[int, int] | None) -> tuple[int, int] | None:
    # None 表示不缩放。
    if target_size is None:
        return None

    # target_size 必须是恰好两个元素的 tuple/list；错误长度统一报告为配置错误。
    if not isinstance(target_size, (tuple, list)) or len(target_size) != 2:
        raise ValueError("target_size must contain width and height")

    # target_size 的顺序是 (width, height)。
    width, height = target_size

    # bool、float 和数字字符串不能被最终 int(...) 静默转换。
    if (
            isinstance(width, bool)
            or not isinstance(width, Integral)
            or isinstance(height, bool)
            or not isinstance(height, Integral)
    ):
        raise ValueError("target_size width and height must be integers")

    # 尺寸必须为正。
    if width <= 0 or height <= 0:
        raise ValueError("target_size width and height must be positive")

    # openpilot_like YUV420 预处理要求最终高宽为偶数。
    if width % 2 or height % 2:
        raise ValueError("target_size width and height must be even")
    return (int(width), int(height))


def _validate_rgb_frame(frame: np.ndarray) -> None:
    # 截图帧必须是 [H, W, 3] RGB。
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("screen capture frame must have shape H x W x 3")
