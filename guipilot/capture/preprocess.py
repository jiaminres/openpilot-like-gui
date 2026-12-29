from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np

from guipilot.models.gui_tokens import QWEN_NATIVE_IMAGE_TOKEN_ID


@dataclass(frozen=True, slots=True)
class QwenNativeImageFeatures:
    # pixel_values 是 Qwen 原生视觉塔的展平 Patch 矩阵，形状 [S, patch_dim]。
    # S=T_grid*H_grid*W_grid，patch_dim=C*T_patch*P_h*P_w；静态图像的 T_grid 固定为 1。
    pixel_values: np.ndarray

    # image_grid_thw 是 [T, H_grid, W_grid]，用于 Qwen 视觉位置编码和 image token 数量计算。
    image_grid_thw: np.ndarray

    # image_token_id 是文本 token 序列中的 <image_pad> 占位 id。
    image_token_id: int = QWEN_NATIVE_IMAGE_TOKEN_ID

    @property
    def image_token_count(self) -> int:
        # Qwen 视觉 merger 每 2x2 个 patch 合并为 1 个语言侧视觉 token。
        return int(np.prod(self.image_grid_thw) // (2 * 2))


def history_rgb(frame: np.ndarray, *, height: int, width: int) -> np.ndarray:
    """Resize once, directly from capture pixels, independently of Qwen's grid."""
    if height % 2 or width % 2 or min(height, width) <= 0:
        raise ValueError("history RGB requires positive even dimensions")
    return _resize_rgb_frame(_validate_rgb_frame(frame), height, width)


def rgb_to_yuv420_6ch(frame: np.ndarray) -> np.ndarray:
    """将 RGB 帧转换为 openpilot 风格的 6 通道 YUV420 布局。

    输入形状是 H x W x 3，且 H/W 必须为偶数。
    输出形状是 6 x H/2 x W/2：
      Y00, Y01, Y10, Y11, U, V
    """
    # 先统一校验 RGB 形状和数值 dtype。
    rgb = _validate_rgb_frame(frame)

    # YUV420 需要 2x2 下采样，因此高宽必须是偶数。
    height, width, _ = rgb.shape

    if height % 2 or width % 2:
        raise ValueError("RGB frame height and width must be even for YUV420 conversion")

    # RGB 转 float32 计算，copy=False 避免输入已经是 float32 时重复分配。
    rgb_f = rgb.astype(np.float32, copy=False)

    # r/g/b 形状均为 [H, W]。
    r = rgb_f[:, :, 0]
    g = rgb_f[:, :, 1]
    b = rgb_f[:, :, 2]

    # BT.601 近似转换得到全分辨率 Y/U/V。
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    v = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0

    # Y 平面按 2x2 子像素拆成 4 个通道，保留亮度细节。
    y00 = y[0::2, 0::2]
    y01 = y[0::2, 1::2]
    y10 = y[1::2, 0::2]
    y11 = y[1::2, 1::2]

    # U/V 色度平面做 2x2 平均下采样。
    u420 = _downsample_2x2(u)
    v420 = _downsample_2x2(v)

    # 堆叠成 [6, H/2, W/2] 并裁剪回 uint8。
    return _clip_uint8(np.stack([y00, y01, y10, y11, u420, v420], axis=0))


def rgb_pair_to_yuv420_12ch(previous_frame: np.ndarray, current_frame: np.ndarray) -> np.ndarray:
    """Legacy pair diagnostic only. Current history encoders accept single-image C6."""
    # previous/current 各自转为 [6, H/2, W/2]。
    previous = rgb_to_yuv420_6ch(previous_frame)

    current = rgb_to_yuv420_6ch(current_frame)

    # 两帧尺寸必须一致，否则无法拼成同一个 openpilot_like clip。
    if previous.shape != current.shape:
        raise ValueError(f"frame pair converted shapes differ: {previous.shape} != {current.shape}")

    # 拼接后得到 [12, H/2, W/2]，表达前一帧和当前帧的短时变化。
    return np.concatenate([previous, current], axis=0)


def rgb_frames_to_yuv420_history_clips(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Encode each source image independently as [M, 6, H/2, W/2]."""
    if not frames:
        raise ValueError("frames cannot be empty")

    first_yuv = rgb_to_yuv420_6ch(frames[0])

    # 直接预分配最终连续数组，避免先常驻 clip list、再由 np.stack 复制整批数据的双倍峰值内存。
    clips = np.empty(
        (len(frames), *first_yuv.shape),
        dtype=first_yuv.dtype,
    )

    clips[0] = first_yuv

    # No temporal duplication or implicit adjacent-frame mixing.
    for frame_index in range(1, len(frames)):
        current_yuv = rgb_to_yuv420_6ch(frames[frame_index])

        # 所有帧必须保持相同尺寸；否则不能写入同一个历史视觉 batch。
        if current_yuv.shape != first_yuv.shape:
            raise ValueError(
                f"history frame shape {current_yuv.shape} differs from first frame shape {first_yuv.shape}"
            )

        clips[frame_index] = current_yuv

    return clips


def rgb_frame_to_qwen_native_image_features(
        frame: np.ndarray,
        *,
        patch_size: int = 16,
        temporal_patch_size: int = 2,
        merge_size: int = 2,
        min_pixels: int = 32 * 32,
        max_pixels: int = 32 * 32 * 768,
        image_token_id: int = QWEN_NATIVE_IMAGE_TOKEN_ID,
) -> QwenNativeImageFeatures:
    # ------------------------------- 校验 RGB 与视觉 patch 配置 -------------------------------
    # Qwen 原生视觉路径仍从 RGB H x W x 3 输入开始。
    rgb = _validate_rgb_frame(frame)

    # patch、temporal patch 和 merge 都必须为正，否则无法构造 grid。
    if patch_size <= 0:
        # patch_size 决定单个空间 patch 的像素边长。
        raise ValueError("patch_size must be positive")

    if temporal_patch_size <= 0:
        # temporal_patch_size 决定每个视觉 patch 向量包含的时间切片数。
        raise ValueError("temporal_patch_size must be positive")

    if merge_size <= 0:
        # merge_size 决定语言侧一个视觉 token 合并多少行、多少列空间 patch。
        raise ValueError("merge_size must be positive")

    # ------------------------------- 按 Qwen 规则调整输入尺寸 -------------------------------
    # 按 Qwen smart resize 规则把尺寸调整到 patch_size*merge_size 的整数倍。
    # height/width 是原始 RGB 图像尺寸，channel 在 _validate_rgb_frame 中已固定为 3。
    height, width, _ = rgb.shape

    # factor 保证 resize 后的高宽既能切成 patch，也能按 merge_size 组成完整空间块。
    resized_height, resized_width = qwen_smart_resize(
        height,
        width,
        factor=patch_size * merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )

    # resized 使用 Qwen 计算出的目标尺寸，形状为 [H', W', 3]。
    resized = _resize_rgb_frame(rgb, resized_height, resized_width)

    # ------------------------------- 转换 dtype 并归一化 -------------------------------
    # uint8 [0, 255] 先转成 float32 [0, 1]；copy=False 避免输入已是 float32 时额外复制。
    patches = resized.astype(np.float32, copy=False) / 255.0

    # 以 0.5 为均值和尺度归一化到 [-1, 1]，匹配当前 Qwen 原生视觉塔输入约定。
    patches = (patches - 0.5) / 0.5

    # [H', W', C] -> [C, H', W']。
    patches = np.transpose(patches, (2, 0, 1))

    # channel 是颜色通道数；合法 RGB 输入固定得到 C=3。
    channel = patches.shape[0]

    # ------------------------------- 拆分空间 patch 与 merge block -------------------------------
    # grid_h/grid_w 是空间 patch 网格大小。
    # resized_height 已是 patch_size 的整数倍，因此这里不会丢弃底部像素。
    grid_h = resized_height // patch_size

    # resized_width 同样整除 patch_size，因此这里不会丢弃右侧像素。
    grid_w = resized_width // patch_size

    # 先拆出 merge_size 和 patch_size 维度，形状变为 [C, Hg, Mh, Ph, Wg, Mw, Pw]。
    # Hg/Wg 是 merge block 网格，Mh/Mw 是 block 内 patch 坐标，Ph/Pw 是 patch 内像素坐标。
    patches = patches.reshape(
        channel,
        # Hg = grid_h // merge_size。
        grid_h // merge_size,
        # Mh = merge_size。
        merge_size,
        # Ph = patch_size。
        patch_size,
        # Wg = grid_w // merge_size。
        grid_w // merge_size,
        # Mw = merge_size。
        merge_size,
        # Pw = patch_size。
        patch_size,
    )

    # ------------------------------- 对齐 Qwen 空间 token 顺序 -------------------------------
    # 调整成 [Hg, Wg, Mh, Mw, C, Ph, Pw]，使空间合并后的 token 顺序与 Qwen 一致。
    # 这样同一个 merge block 内的 Mh*Mw 个 patch 会在最终第一维中连续排列。
    patches = np.transpose(patches, (1, 4, 2, 5, 0, 3, 6))

    # ------------------------------- 构造静态图像的伪时间 patch -------------------------------
    # 图像输入没有真实时间维，expand 后 repeat temporal_patch_size 模拟 Qwen 视频 patch 布局。
    flatten_patches = (
        # axis=5 在 C 与 Ph 之间插入 Tpatch=1，形状变为 [Hg, Wg, Mh, Mw, C, 1, Ph, Pw]。
        np.expand_dims(patches, axis=5)
        # 静态图像沿 Tpatch 复制相同像素，形状变为 [Hg, Wg, Mh, Mw, C, Tpatch, Ph, Pw]。
        .repeat(temporal_patch_size, axis=5)
        # 前四维合并为空间 patch 行，后四维合并为每行 patch 特征。
        .reshape(grid_h * grid_w, channel * temporal_patch_size * patch_size * patch_size)
    )

    # ------------------------------- 返回 Qwen 原生视觉输入 -------------------------------
    # pixel_values: [grid_h*grid_w, C*Tpatch*Ph*Pw]；image_grid_thw 固定 T=1。
    return QwenNativeImageFeatures(
        # astype(copy=False) 保证接口 dtype 为 float32，同时避免 flatten_patches 已是 float32 时复制。
        pixel_values=flatten_patches.astype(np.float32, copy=False),
        # 静态图像只有一个时间网格；H/W 保存空间 patch 数而不是 resize 后像素数。
        image_grid_thw=np.array([1, grid_h, grid_w], dtype=np.int64),
        # image_token_id 对应文本序列中将被视觉 embedding 替换的 <image_pad> token。
        image_token_id=image_token_id,
    )


def qwen_smart_resize(
        height: int,
        width: int,
        *,
        factor: int = 32,
        min_pixels: int = 32 * 32,
        max_pixels: int = 32 * 32 * 768,
) -> tuple[int, int]:
    # 所有尺寸配置必须是真实整数；bool/float 会破坏倍数约束或造成隐式截断。
    for field_name, field_value in (
        ("height", height),
        ("width", width),
        ("factor", factor),
        ("min_pixels", min_pixels),
        ("max_pixels", max_pixels),
    ):
        if isinstance(field_value, bool) or not isinstance(field_value, Integral):
            raise ValueError(f"{field_name} must be an integer")

    # numpy integer 等 Integral 在计算前统一转为 Python int，保证 math/round 返回类型稳定。
    height = int(height)
    width = int(width)
    factor = int(factor)
    min_pixels = int(min_pixels)
    max_pixels = int(max_pixels)

    # factor 通常是 patch_size * merge_size，输出高宽必须是它的倍数。
    if factor <= 0:
        raise ValueError("factor must be positive")
    # 输入尺寸和像素上下界必须为正数。
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")

    if min_pixels <= 0 or max_pixels <= 0:
        raise ValueError("min_pixels and max_pixels must be positive")

    # min_pixels 不能大于 max_pixels，否则无法找到合法尺寸。
    if min_pixels > max_pixels:
        raise ValueError("min_pixels cannot exceed max_pixels")

    # 过端长宽比会导致 Qwen 视觉 token 分布异常，沿用 Qwen 官方约束。
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")

    # 初始尺寸先四舍五入到 factor 的倍数，且至少为 factor。
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)

    # 若像素数超过上限，按面积比例缩小。
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)

        h_bar = max(factor, math.floor(height / beta / factor) * factor)

        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    # 若像素数低于下限，按面积比例放大。
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))

        h_bar = math.ceil(height * beta / factor) * factor

        w_bar = math.ceil(width * beta / factor) * factor

    # 返回可被 factor 整除的目标高宽。
    return h_bar, w_bar


def _validate_rgb_frame(frame: np.ndarray) -> np.ndarray:
    # np.asarray 不强制 copy；生产截图和图像加载路径都必须提供 uint8 RGB storage。
    array = np.asarray(frame)
    # RGB 图像必须是三维，并且最后一维为 3 个通道。
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("RGB frame must have shape H x W x 3")

    # 空高/宽无法形成视觉 patch 或 YUV420 平面，必须在进入后续计算前拒绝。
    if array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError("RGB frame height and width must be positive")

    # 只接受 uint8 [0, 255]，避免 float [0, 1] 被再次除以 255 或宽整数越界后被静默裁剪。
    if array.dtype != np.uint8:
        raise ValueError("RGB frame dtype must be uint8")
    return array


def _resize_rgb_frame(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    # 尺寸已匹配时直接返回原数组，避免不必要的重采样。
    if frame.shape[0] == height and frame.shape[1] == width:
        return frame

    # 只有需要 resize 时才导入 Pillow，降低普通路径依赖成本。
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to resize Qwen native image inputs") from exc

    # 上游已严格校验 uint8 RGB，直接共享数组创建 Pillow 图像，避免 resize 前再复制一整帧。
    with Image.fromarray(frame, mode="RGB") as image:
        # BICUBIC 与 Qwen 视觉预处理常用重采样方式一致。
        with image.resize((width, height), resample=Image.Resampling.BICUBIC) as resized:
            # np.array(copy=True) 解除返回数组与 Pillow 像素 storage 的生命周期绑定。
            return np.array(resized, dtype=np.uint8, copy=True)


def _downsample_2x2(channel: np.ndarray) -> np.ndarray:
    # 取每个 2x2 block 的四个子像素平均，输出 [H/2, W/2]。
    return (
            channel[0::2, 0::2]
            + channel[0::2, 1::2]
            + channel[1::2, 0::2]
            + channel[1::2, 1::2]
    ) * 0.25


def _clip_uint8(values: np.ndarray) -> np.ndarray:
    # 图像值裁剪到 [0, 255] 后四舍五入为 uint8。
    return np.rint(np.clip(values, 0.0, 255.0)).astype(np.uint8)
