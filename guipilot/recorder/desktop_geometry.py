"""Windows 桌面坐标、显示器枚举和录制区域吸附。"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys
from typing import Any, Iterable, Sequence


def flush_windows_desktop_composition() -> bool:
    """等待 Windows DWM 提交当前已排队的桌面合成帧。"""

    # ------------------------------- 平台快速路径 -------------------------------

    # 非 Windows 不使用 DWM；调用方可以直接继续截图。
    if sys.platform != "win32":
        return True

    # ------------------------------- 等待桌面合成 -------------------------------

    try:
        # dwmapi 提供等待下一次桌面合成提交的 DwmFlush。
        dwmapi = ctypes.windll.dwmapi

        # ctypes 动态解析 DLL 符号，避免 IDE 把导出函数误报为不存在。
        dwm_flush = getattr(dwmapi, "DwmFlush")

        # DwmFlush 不接收参数。
        dwm_flush.argtypes = ()

        # 返回 HRESULT；S_OK 为 0。
        dwm_flush.restype = ctypes.c_long

        # 调用返回时，withdraw 产生的窗口隐藏帧已经交给桌面合成器。
        return int(dwm_flush()) == 0
    except Exception:
        # 旧系统或 DWM API 不可用时由调用方依靠 Tk after 延迟完成降级等待。
        return False


def windows_process_is_admin() -> bool:
    """返回当前进程是否具备读取受保护应用输入所需的管理员权限。"""

    # ------------------------------- 平台快速路径 -------------------------------

    # 非 Windows 没有 UAC 完整性级别限制，调用方无需显示权限提醒。
    if sys.platform != "win32":
        return True

    # ------------------------------- 查询 Windows 管理员状态 -------------------------------

    try:
        # shell32 提供当前进程令牌的管理员成员关系查询。
        shell32 = ctypes.windll.shell32

        # ctypes 在运行时解析 DLL 符号；通过 getattr 取得函数可避免 IDE 误报动态成员不存在。
        is_user_an_admin = getattr(shell32, "IsUserAnAdmin")

        # IsUserAnAdmin 不接收参数。
        is_user_an_admin.argtypes = ()

        # 返回 Win32 BOOL，非零表示当前进程具备管理员权限。
        is_user_an_admin.restype = ctypes.wintypes.BOOL

        # IsUserAnAdmin 只用于录制前提示；Raw Input 初始化本身仍会报告真实 API 错误。
        return bool(is_user_an_admin())
    except Exception:
        # 无法确认权限时按非管理员处理，宁可提示用户也不能误报受保护程序输入可见。
        return False


def windows_exclude_window_from_capture(window: Any) -> bool:
    """尽力把录制控制窗标记为不参与 Windows 屏幕捕获。"""

    # ------------------------------- 平台能力检查 -------------------------------

    # WDA_EXCLUDEFROMCAPTURE 只在 Windows 10 2004 及以上系统有效。
    if sys.platform != "win32":
        return False

    # ------------------------------- 配置 Win32 API 签名 -------------------------------

    try:
        # Tk 必须先创建原生 HWND，SetWindowDisplayAffinity 才能作用于顶层窗口。
        window.update_idletasks()

        # user32 提供窗口祖先查询和捕获排除接口。
        user32 = ctypes.windll.user32

        # 动态解析 GetAncestor，避免 IDE 把 Win32 DLL 导出函数误报为不存在。
        get_ancestor = getattr(user32, "GetAncestor")

        # 动态解析 SetWindowDisplayAffinity，后续用它排除控制窗截图。
        set_window_display_affinity = getattr(user32, "SetWindowDisplayAffinity")

        # HWND 在 64 位 Python 中是指针宽度；缺少 restype 时 ctypes 默认 c_int 会截断顶层窗口句柄。
        get_ancestor.argtypes = (ctypes.wintypes.HWND, ctypes.wintypes.UINT)
        get_ancestor.restype = ctypes.wintypes.HWND

        # SetWindowDisplayAffinity 接收目标 HWND 和显示亲和性标志。
        set_window_display_affinity.argtypes = (
            ctypes.wintypes.HWND,
            ctypes.wintypes.DWORD,
        )

        # 非零返回值表示捕获排除策略已经应用。
        set_window_display_affinity.restype = ctypes.wintypes.BOOL

        # ------------------------------- 获取顶层窗口句柄 -------------------------------

        # winfo_id 在部分 Tk 版本返回子窗口句柄，GetAncestor(GA_ROOT=2) 统一提升到顶层 HWND。
        hwnd = int(window.winfo_id())

        # GetAncestor 失败返回 0，此时回退 Tk 暴露的原始句柄。
        root_hwnd = int(get_ancestor(hwnd, 2)) or hwnd

        # ------------------------------- 应用捕获排除策略 -------------------------------

        # 0x11 是 WDA_EXCLUDEFROMCAPTURE；失败时由调用方把控制窗尽量放到捕获区域外。
        return bool(set_window_display_affinity(root_hwnd, 0x11))
    except Exception:
        return False


def virtual_screen_bounds(root: Any) -> tuple[int, int, int, int]:
    """返回多显示器虚拟桌面的左、上、右、下坐标。"""

    # ------------------------------- Windows 物理像素路径 -------------------------------

    # Windows GetSystemMetrics 能正确表达位于主屏左侧/上方显示器产生的负坐标。
    if sys.platform == "win32":
        try:
            # user32.GetSystemMetrics 返回系统级虚拟屏幕指标。
            user32 = ctypes.windll.user32

            # ctypes 在运行时解析 DLL 符号；通过 getattr 显式取得函数，避免 IDE 把动态成员误报为不存在。
            get_system_metrics = getattr(user32, "GetSystemMetrics")

            # GetSystemMetrics 接收一个 c_int 指标编号。
            get_system_metrics.argtypes = (ctypes.c_int,)

            # 返回值是有符号整数；虚拟桌面左上角在副屏布局中可以为负。
            get_system_metrics.restype = ctypes.c_int

            # SM_XVIRTUALSCREEN 是虚拟桌面最左侧物理像素坐标。
            left = int(get_system_metrics(76))  # SM_XVIRTUALSCREEN

            # SM_YVIRTUALSCREEN 是虚拟桌面最上侧物理像素坐标。
            top = int(get_system_metrics(77))  # SM_YVIRTUALSCREEN

            # SM_CXVIRTUALSCREEN 是所有显示器联合区域宽度。
            width = int(get_system_metrics(78))  # SM_CXVIRTUALSCREEN

            # SM_CYVIRTUALSCREEN 是所有显示器联合区域高度。
            height = int(get_system_metrics(79))  # SM_CYVIRTUALSCREEN

            # 系统返回有效尺寸时直接转换成左闭右开矩形。
            if width > 0 and height > 0:
                return left, top, left + width, top + height
        except Exception:
            # 系统 API 不可用时继续使用 Tk 提供的虚拟根窗口范围。
            pass

    # ------------------------------- Tk 兼容回退路径 -------------------------------

    # 非 Windows 或 Win32 查询失败时回退 Tk；坐标仍保持左闭右开。
    left = int(root.winfo_vrootx())

    # vrooty 是 Tk 视角下虚拟桌面的顶部。
    top = int(root.winfo_vrooty())

    # 使用 Tk 返回的宽高构造左闭右开矩形。
    return (
        left,
        top,
        left + int(root.winfo_vrootwidth()),
        top + int(root.winfo_vrootheight()),
    )


def clamp_desktop_rectangle(
    rectangle: tuple[int, int, int, int],
    desktop_bounds: tuple[int, int, int, int],
    *,
    minimum_width: int = 120,
    minimum_height: int = 80,
) -> tuple[int, int, int, int]:
    """把桌面选区完整限制在虚拟桌面内，同时保留最低可用尺寸。"""

    # ------------------------------- 解析桌面边界 -------------------------------

    # desktop_bounds 四个字段统一转换为普通整数。
    desktop_left, desktop_top, desktop_right, desktop_bottom = (
        int(value) for value in desktop_bounds
    )

    # 无面积桌面无法容纳任何捕获矩形。
    if desktop_right <= desktop_left or desktop_bottom <= desktop_top:
        raise ValueError("desktop bounds must have a positive width and height")

    # ------------------------------- 解析最低尺寸 -------------------------------

    # 最低尺寸不能超过虚拟桌面本身；小型测试桌面仍可得到完整有效矩形。
    resolved_minimum_width = min(
        max(1, int(minimum_width)),
        desktop_right - desktop_left,
    )
    resolved_minimum_height = min(
        max(1, int(minimum_height)),
        desktop_bottom - desktop_top,
    )

    # ------------------------------- 规范化选区方向 -------------------------------

    # rectangle 四个坐标统一转换为普通整数。
    left, top, right, bottom = (int(value) for value in rectangle)

    # 水平坐标按从小到大排序，兼容从右向左拖拽产生的输入。
    left, right = sorted((left, right))

    # 垂直坐标按从小到大排序，兼容从下向上拖拽产生的输入。
    top, bottom = sorted((top, bottom))

    # ------------------------------- 限制尺寸并平移入桌面 -------------------------------

    # 先限制宽高，再平移到桌面范围；这样靠近负坐标显示器边缘时不会改变选区尺寸。
    width = min(
        max(resolved_minimum_width, right - left),
        desktop_right - desktop_left,
    )
    height = min(
        max(resolved_minimum_height, bottom - top),
        desktop_bottom - desktop_top,
    )

    # left 被限制到仍能完整容纳 width 的水平范围。
    left = max(desktop_left, min(left, desktop_right - width))

    # top 被限制到仍能完整容纳 height 的垂直范围。
    top = max(desktop_top, min(top, desktop_bottom - height))

    # 返回保持最终宽高的左闭右开矩形。
    return left, top, left + width, top + height


def snap_desktop_rectangle_edges(
    rectangle: tuple[int, int, int, int],
    moving_edges: str,
    snap_rectangles: Sequence[tuple[int, int, int, int]],
    *,
    threshold: int = 12,
    minimum_width: int = 120,
    minimum_height: int = 80,
) -> tuple[tuple[int, int, int, int], tuple[int, ...], tuple[int, ...]]:
    """把正在缩放的选区边缘吸附到相邻窗口或显示器边缘。"""

    # ------------------------------- 解析当前矩形与阈值 -------------------------------

    # rectangle 四个坐标转换为普通整数。
    left, top, right, bottom = (int(value) for value in rectangle)

    # 负阈值按 0 处理，只允许完全重合时吸附。
    threshold = max(0, int(threshold))

    # ------------------------------- 收集有效吸附候选 -------------------------------

    # 只使用在垂直方向接触当前选区的目标 X 边缘，避免吸附到桌面另一端的无关窗口。
    x_candidates: set[int] = set()

    # y_candidates 保存与选区水平范围接触的目标上下边。
    y_candidates: set[int] = set()

    # 逐个读取显示器、窗口和虚拟桌面候选矩形。
    for target_left, target_top, target_right, target_bottom in snap_rectangles:
        # 外部坐标统一转换为普通整数。
        target_left = int(target_left)
        target_top = int(target_top)
        target_right = int(target_right)
        target_bottom = int(target_bottom)

        # 垂直方向接触时，目标左右边可以参与水平吸附。
        if bottom + threshold >= target_top and top - threshold <= target_bottom:
            x_candidates.update((target_left, target_right))

        # 水平方向接触时，目标上下边可以参与垂直吸附。
        if right + threshold >= target_left and left - threshold <= target_right:
            y_candidates.update((target_top, target_bottom))

    # guide_x 保存本轮命中的垂直辅助线。
    guide_x: list[int] = []

    # guide_y 保存本轮命中的水平辅助线。
    guide_y: list[int] = []

    def nearest(value: int, candidates: Iterable[int]) -> int | None:
        """返回阈值内距离当前坐标最近的稳定候选。"""

        # ------------------------------- 排序阈值内候选 -------------------------------

        # 距离相同时使用较小坐标，保证同一桌面布局下吸附结果稳定。
        ranked = sorted(
            (
                (abs(int(candidate) - value), int(candidate))
                for candidate in candidates
                if abs(int(candidate) - value) <= threshold
            )
        )

        # ------------------------------- 返回最近坐标 -------------------------------

        # 没有候选时返回 None，否则返回最优目标坐标。
        return None if not ranked else ranked[0][1]

    # ------------------------------- 应用水平边缘吸附 -------------------------------

    # moving_edges 含 w 时只允许修改左边缘。
    if "w" in moving_edges:
        # 查找离当前左边缘最近的目标 X。
        snapped = nearest(left, x_candidates)

        # 吸附后仍需保留最低宽度。
        if snapped is not None and snapped <= right - minimum_width:
            left = snapped
            guide_x.append(snapped)

    # moving_edges 含 e 时只允许修改右边缘。
    if "e" in moving_edges:
        # 查找离当前右边缘最近的目标 X。
        snapped = nearest(right, x_candidates)

        # 吸附后仍需保留最低宽度。
        if snapped is not None and snapped >= left + minimum_width:
            right = snapped
            guide_x.append(snapped)

    # ------------------------------- 应用垂直边缘吸附 -------------------------------

    # moving_edges 含 n 时只允许修改上边缘。
    if "n" in moving_edges:
        # 查找离当前上边缘最近的目标 Y。
        snapped = nearest(top, y_candidates)

        # 吸附后仍需保留最低高度。
        if snapped is not None and snapped <= bottom - minimum_height:
            top = snapped
            guide_y.append(snapped)

    # moving_edges 含 s 时只允许修改下边缘。
    if "s" in moving_edges:
        # 查找离当前下边缘最近的目标 Y。
        snapped = nearest(bottom, y_candidates)

        # 吸附后仍需保留最低高度。
        if snapped is not None and snapped >= top + minimum_height:
            bottom = snapped
            guide_y.append(snapped)

    # ------------------------------- 返回吸附结果 -------------------------------

    # 辅助线使用稳定去重顺序，避免同一坐标因多个目标重复绘制。
    return (
        (left, top, right, bottom),
        tuple(dict.fromkeys(guide_x)),
        tuple(dict.fromkeys(guide_y)),
    )


def snap_moved_desktop_rectangle(
    rectangle: tuple[int, int, int, int],
    snap_rectangles: Sequence[tuple[int, int, int, int]],
    desktop_bounds: tuple[int, int, int, int],
    *,
    threshold: int = 12,
) -> tuple[tuple[int, int, int, int], tuple[int, ...], tuple[int, ...]]:
    """整体移动选区时保持尺寸，并把最接近的横纵边吸附到目标边缘。"""

    # ------------------------------- 解析移动输入 -------------------------------

    # rectangle 使用虚拟桌面物理像素的左闭右开坐标。
    left = int(rectangle[0])
    top = int(rectangle[1])
    right = int(rectangle[2])
    bottom = int(rectangle[3])

    # threshold 小于 0 时按 0 处理，表示只允许与目标边缘完全重合。
    threshold = max(0, int(threshold))

    # ------------------------------- 初始化吸附候选 -------------------------------

    # x_options 的每项是 (水平平移量, 目标垂直边坐标)。
    x_options: list[tuple[int, int]] = []

    # y_options 的每项是 (垂直平移量, 目标水平边坐标)。
    y_options: list[tuple[int, int]] = []

    # ------------------------------- 收集横纵吸附候选 -------------------------------

    # 逐个检查窗口、显示器和虚拟桌面矩形的四条边。
    for target_left, target_top, target_right, target_bottom in snap_rectangles:
        # 外部序列可能提供 int 子类，统一成普通整数参与距离计算。
        target_left = int(target_left)
        target_top = int(target_top)
        target_right = int(target_right)
        target_bottom = int(target_bottom)

        # 只有垂直范围相交或相距不超过阈值时，目标左右边才可能形成有效横向吸附。
        if bottom + threshold >= target_top and top - threshold <= target_bottom:
            # 选区左右边都可以对齐目标左右边，共产生四种横向组合。
            for source_edge in (left, right):
                for target_edge in (target_left, target_right):
                    # delta 是保持宽度不变时整个选区需要水平移动的距离。
                    delta = target_edge - source_edge

                    # 只保留阈值范围内的候选，避免选区从远处突然跳到目标边。
                    if abs(delta) <= threshold:
                        # target_edge 同时用于绘制最终命中的垂直辅助线。
                        x_options.append((delta, target_edge))

        # 只有水平范围相交或相距不超过阈值时，目标上下边才可能形成有效纵向吸附。
        if right + threshold >= target_left and left - threshold <= target_right:
            # 选区上下边都可以对齐目标上下边，共产生四种纵向组合。
            for source_edge in (top, bottom):
                for target_edge in (target_top, target_bottom):
                    # delta 是保持高度不变时整个选区需要垂直移动的距离。
                    delta = target_edge - source_edge

                    # 只保留阈值范围内的候选，避免选区从远处突然跳到目标边。
                    if abs(delta) <= threshold:
                        # target_edge 同时用于绘制最终命中的水平辅助线。
                        y_options.append((delta, target_edge))

    # ------------------------------- 初始化辅助线结果 -------------------------------

    # guide_x 为空表示没有横向吸附，绘制层不会显示垂直辅助线。
    guide_x: tuple[int, ...] = ()

    # guide_y 为空表示没有纵向吸附，绘制层不会显示水平辅助线。
    guide_y: tuple[int, ...] = ()

    # ------------------------------- 应用最优横向吸附 -------------------------------

    # 横向候选按绝对移动距离优先，距离相同时使用较小目标坐标保证结果稳定。
    if x_options:
        delta_x, target_x = min(
            # x_options 包含所有通过距离和垂直范围检查的横向候选。
            x_options,
            # key 先比较绝对位移，再用目标坐标消除相同距离下的不确定顺序。
            key=lambda item: (abs(item[0]), item[1]),
        )

        # 左右边同时增加同一个 delta_x，选区宽度保持不变。
        left += delta_x
        right += delta_x

        # 只发布最终命中的目标垂直边。
        guide_x = (target_x,)

    # ------------------------------- 应用最优纵向吸附 -------------------------------

    # 纵向吸附与横向独立选择，因此一次拖动可以同时靠拢目标窗口的一个角。
    if y_options:
        delta_y, target_y = min(
            # y_options 包含所有通过距离和水平范围检查的纵向候选。
            y_options,
            # key 先比较绝对位移，再用目标坐标消除相同距离下的不确定顺序。
            key=lambda item: (abs(item[0]), item[1]),
        )

        # 上下边同时增加同一个 delta_y，选区高度保持不变。
        top += delta_y
        bottom += delta_y

        # 只发布最终命中的目标水平边。
        guide_y = (target_y,)

    # ------------------------------- 收紧到虚拟桌面 -------------------------------

    # 吸附后再次限制到虚拟桌面，防止位于副屏边缘的目标使选区越出可截图范围。
    snapped = clamp_desktop_rectangle(
        # 当前吸附结果使用虚拟桌面物理像素坐标。
        (left, top, right, bottom),
        # desktop_bounds 是允许选区存在的完整联合显示器范围。
        desktop_bounds,
        # 平移不能改变原选区宽度。
        minimum_width=right - left,
        # 平移不能改变原选区高度。
        minimum_height=bottom - top,
    )

    # ------------------------------- 返回吸附结果 -------------------------------

    # 同时返回最终矩形和横纵辅助线，透明取框层可在当前拖动期间直接绘制。
    return snapped, guide_x, guide_y


def desktop_monitor_rectangles(root: Any) -> tuple[tuple[int, int, int, int], ...]:
    """返回所有显示器的物理像素矩形，查询失败时回退整个虚拟桌面。"""

    # ------------------------------- 建立通用回退值 -------------------------------

    # fallback 使用 Tk/Win32 已解析的整个虚拟桌面，保证枚举失败后仍有一个可绘制区域。
    fallback = (virtual_screen_bounds(root),)

    # EnumDisplayMonitors 只存在于 Windows；其它平台直接使用虚拟桌面矩形。
    if sys.platform != "win32":
        return fallback

    # ------------------------------- 枚举 Windows 显示器 -------------------------------

    try:
        # user32 暴露显示器枚举和窗口坐标相关的 Win32 API。
        user32 = ctypes.windll.user32

        # 动态解析 EnumDisplayMonitors，避免 IDE 把 ctypes DLL 导出函数误报为不存在。
        enum_display_monitors = getattr(user32, "EnumDisplayMonitors")

        # MONITORENUMPROC 回调依次接收显示器句柄、设备上下文、RECT 指针和调用方参数。
        callback_type = ctypes.WINFUNCTYPE(
            # 回调返回 BOOL；False 会提前终止枚举。
            ctypes.wintypes.BOOL,
            # HMONITOR 是当前显示器句柄。
            ctypes.wintypes.HMONITOR,
            # HDC 是当前显示器设备上下文。
            ctypes.wintypes.HDC,
            # RECT 指针保存当前显示器的虚拟桌面物理边界。
            ctypes.POINTER(ctypes.wintypes.RECT),
            # LPARAM 是调用 EnumDisplayMonitors 时传入的用户数据。
            ctypes.wintypes.LPARAM,
        )

        # rectangles 按 Windows 枚举顺序收集每台显示器的物理像素边界。
        rectangles: list[tuple[int, int, int, int]] = []

        def collect_monitor(
            _monitor,
            _device_context,
            rectangle_pointer,
            _payload,
        ) -> bool:
            """把一次 Win32 显示器枚举结果复制为 Python 整数矩形。"""

            # ------------------------------- 读取原生 RECT -------------------------------

            # 本函数只需要显示器边界；句柄、裁剪设备上下文和调用方 payload 均无需读取。

            # rectangle_pointer 指向本次枚举显示器的 Win32 RECT，坐标语义为左闭右开。
            rectangle = rectangle_pointer.contents

            # ------------------------------- 保存物理像素边界 -------------------------------

            # ctypes 标量显式转成 Python int，避免将带生命周期的 C 字段对象带出回调。
            rectangles.append(
                (
                    int(rectangle.left),
                    int(rectangle.top),
                    int(rectangle.right),
                    int(rectangle.bottom),
                )
            )

            # ------------------------------- 继续枚举 -------------------------------

            # 返回 True 通知 EnumDisplayMonitors 继续枚举下一台显示器。
            return True

        # callback 保留 Python 回调包装对象的强引用，确保原生枚举期间不会被垃圾回收。
        callback = callback_type(collect_monitor)

        # argtypes 明确 Win32 参数宽度和指针类型，避免 64 位进程按默认 c_int 传递句柄。
        enum_display_monitors.argtypes = (
            ctypes.wintypes.HDC,
            ctypes.POINTER(ctypes.wintypes.RECT),
            callback_type,
            ctypes.wintypes.LPARAM,
        )

        # EnumDisplayMonitors 返回 Win32 BOOL，非零表示枚举调用成功。
        enum_display_monitors.restype = ctypes.wintypes.BOOL

        # 两个 None 表示不限制设备上下文和裁剪区域，最后的 0 是未使用的调用方 payload。
        if enum_display_monitors(None, None, callback, 0) and rectangles:
            # dict.fromkeys 保留首次出现顺序并去除驱动可能返回的重复矩形。
            return tuple(dict.fromkeys(rectangles))
    except (AttributeError, OSError, TypeError, ValueError):
        # API 缺失、签名不兼容或坐标转换失败都降级到完整虚拟桌面。
        pass

    # 调用失败或没有枚举到显示器时，始终返回至少一个有效桌面矩形。
    return fallback


def _accepts_window_input(style: int, extended: int) -> bool:
    # Skip disabled owners, non-activating HUDs and click-through layers,
    # including overlays exactly the same size as the game.
    disabled, no_activate = 0x08000000, 0x08000000
    layered, transparent = 0x00080000, 0x20
    return not (style & disabled or extended & no_activate
                or (extended & layered and extended & transparent))


def visible_capture_windows(
    desktop_bounds: tuple[int, int, int, int],
    *,
    excluded_process_id: int | None = None,
    input_targets_only: bool = True,
) -> tuple[tuple[int, int, tuple[int, int, int, int]], ...]:
    """Return (HWND, PID, physical bounds) in enumeration order; never activate a window."""

    # ------------------------------- 平台快速路径 -------------------------------

    # 非 Windows 没有下方使用的 EnumWindows/DWM 协议。
    if sys.platform != "win32":
        return ()

    # ------------------------------- 初始化桌面与过滤规则 -------------------------------

    # desktop_bounds 用于把窗口矩形裁剪到可截图桌面范围。
    desktop_left, desktop_top, desktop_right, desktop_bottom = desktop_bounds

    # ignored_classes 是桌面外壳和任务栏等不应成为录制目标的系统窗口类。
    ignored_classes = {
        "Progman",
        "WorkerW",
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd",
    }

    # rectangles 收集通过可见性、进程和尺寸检查的窗口边界。
    windows: list[tuple[int, int, tuple[int, int, int, int]]] = []

    # ------------------------------- 配置窗口枚举 API -------------------------------

    try:
        # user32 提供窗口枚举、可见性和基础矩形接口。
        user32 = ctypes.windll.user32

        # dwmapi 提供用户实际看到的扩展窗口边框和 cloak 状态。
        dwmapi = ctypes.windll.dwmapi

        # ctypes DLL 导出函数均在运行时解析；局部函数引用同时消除 IDE 的动态成员误报。
        is_window_visible = getattr(user32, "IsWindowVisible")
        is_iconic = getattr(user32, "IsIconic")
        get_window_style = user32.GetWindowLongW
        get_window_style.argtypes = (ctypes.wintypes.HWND, ctypes.c_int)
        get_window_style.restype = ctypes.wintypes.LONG
        get_window_rect = getattr(user32, "GetWindowRect")
        get_window_thread_process_id = getattr(user32, "GetWindowThreadProcessId")
        get_class_name = getattr(user32, "GetClassNameW")
        get_window_text_length = getattr(user32, "GetWindowTextLengthW")
        enum_windows = getattr(user32, "EnumWindows")
        dwm_get_window_attribute = getattr(dwmapi, "DwmGetWindowAttribute")

        # WNDENUMPROC 回调接收顶层窗口句柄和调用方 payload。
        callback_type = ctypes.WINFUNCTYPE(
            ctypes.wintypes.BOOL,
            ctypes.wintypes.HWND,
            ctypes.wintypes.LPARAM,
        )

        # IsWindowVisible 接收一个窗口句柄并返回 Win32 BOOL。
        is_window_visible.argtypes = (ctypes.wintypes.HWND,)
        is_window_visible.restype = ctypes.wintypes.BOOL

        # IsIconic 判断窗口是否处于最小化状态。
        is_iconic.argtypes = (ctypes.wintypes.HWND,)
        is_iconic.restype = ctypes.wintypes.BOOL

        # GetWindowRect 把窗口边界写入调用方提供的 RECT。
        get_window_rect.argtypes = (
            ctypes.wintypes.HWND,
            ctypes.POINTER(ctypes.wintypes.RECT),
        )
        get_window_rect.restype = ctypes.wintypes.BOOL

        # GetWindowThreadProcessId 把窗口所属进程 ID 写入 DWORD 指针。
        get_window_thread_process_id.argtypes = (
            ctypes.wintypes.HWND,
            ctypes.POINTER(ctypes.wintypes.DWORD),
        )
        get_window_thread_process_id.restype = ctypes.wintypes.DWORD

        # GetClassNameW 把窗口类名写入宽字符缓冲区。
        get_class_name.argtypes = (
            ctypes.wintypes.HWND,
            ctypes.wintypes.LPWSTR,
            ctypes.c_int,
        )
        get_class_name.restype = ctypes.c_int

        # GetWindowTextLengthW 返回窗口标题的 UTF-16 字符数。
        get_window_text_length.argtypes = (ctypes.wintypes.HWND,)
        get_window_text_length.restype = ctypes.c_int

        # DwmGetWindowAttribute 按属性编号把 DWM 数据写入调用方缓冲区。
        dwm_get_window_attribute.argtypes = (
            ctypes.wintypes.HWND,
            ctypes.wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.wintypes.DWORD,
        )
        dwm_get_window_attribute.restype = ctypes.c_long

        def collect_window(window_handle, _payload) -> bool:
            """筛选单个顶层窗口，并把有效物理边框加入结果。"""

            # ------------------------------- 过滤不可见窗口 -------------------------------

            # 隐藏或最小化窗口不应参与点击整窗选择和吸附。
            if not is_window_visible(window_handle) or is_iconic(window_handle):
                return True
            if input_targets_only and not _accepts_window_input(
                    get_window_style(window_handle, -16), get_window_style(window_handle, -20)):
                return True

            # 无标题顶层通常是输入法、浏览器浮层或系统辅助窗口，不应抢占整窗选择和吸附。
            if get_window_text_length(window_handle) <= 0:
                return True

            # ------------------------------- 过滤当前录制器进程 -------------------------------

            # process_id 接收窗口所属进程 ID。
            process_id = ctypes.wintypes.DWORD()

            # 查询窗口所属进程。
            get_window_thread_process_id(window_handle, ctypes.byref(process_id))

            # 主窗口隐藏期间仍可能残留控制窗，明确排除当前进程。
            if excluded_process_id is not None and int(process_id.value) == int(
                excluded_process_id
            ):
                return True

            # ------------------------------- 过滤系统外壳窗口 -------------------------------

            # class_name_buffer 保存最长 255 字符的 Win32 窗口类名。
            class_name_buffer = ctypes.create_unicode_buffer(256)

            # 读取窗口类名。
            get_class_name(window_handle, class_name_buffer, len(class_name_buffer))

            # 桌面和任务栏窗口不应成为录制区域目标。
            if class_name_buffer.value in ignored_classes:
                return True

            # ------------------------------- 读取真实窗口边框 -------------------------------

            # DWM 扩展边框与用户实际看到的窗口边缘一致；不支持时回退 Win32 WindowRect。
            rectangle = ctypes.wintypes.RECT()

            # DWMWA_EXTENDED_FRAME_BOUNDS=9 返回去除不可见阴影后的窗口边界。
            extended_frame_result = dwm_get_window_attribute(
                # window_handle 是当前枚举到的顶层窗口。
                window_handle,
                # 9 表示 DWMWA_EXTENDED_FRAME_BOUNDS。
                9,
                # rectangle 接收用户实际看到的窗口边框。
                ctypes.byref(rectangle),
                # 最后一个参数是目标 RECT 缓冲区字节数。
                ctypes.sizeof(rectangle),
            )
            if extended_frame_result != 0 and not get_window_rect(
                window_handle,
                ctypes.byref(rectangle),
            ):
                return True

            # ------------------------------- 过滤被 Cloak 的占位窗口 -------------------------------

            # 被 DWM cloak 的商店应用占位窗口不可见，不能成为吸附目标。
            cloaked = ctypes.wintypes.DWORD()
            if (
                dwm_get_window_attribute(
                    # window_handle 是当前枚举到的顶层窗口。
                    window_handle,
                    # 14 表示 DWMWA_CLOAKED。
                    14,
                    # cloaked 接收窗口是否被 DWM 隐藏。
                    ctypes.byref(cloaked),
                    # 最后一个参数是目标 DWORD 缓冲区字节数。
                    ctypes.sizeof(cloaked),
                )
                == 0
                and cloaked.value
            ):
                return True

            # ------------------------------- 裁剪并保存窗口矩形 -------------------------------

            # 左边缘不能早于虚拟桌面。
            left = max(desktop_left, int(rectangle.left))

            # 上边缘不能早于虚拟桌面。
            top = max(desktop_top, int(rectangle.top))

            # 右边缘不能超出虚拟桌面。
            right = min(desktop_right, int(rectangle.right))

            # 下边缘不能超出虚拟桌面。
            bottom = min(desktop_bottom, int(rectangle.bottom))

            # 过滤工具提示等过小窗口，保留可实际录制的区域。
            if right - left >= 120 and bottom - top >= 80:
                windows.append((int(window_handle), int(process_id.value), (left, top, right, bottom)))

            # 返回 True 继续枚举下一个顶层窗口。
            return True

        # ------------------------------- 执行顶层窗口枚举 -------------------------------

        # callback 保持 Python 包装对象存活到 EnumWindows 返回。
        callback = callback_type(collect_window)

        # 明确 EnumWindows 的参数和返回值宽度。
        enum_windows.argtypes = (callback_type, ctypes.wintypes.LPARAM)
        enum_windows.restype = ctypes.wintypes.BOOL

        if not enum_windows(callback, 0):
            return ()
    except (AttributeError, OSError, TypeError, ValueError):
        # API 缺失或枚举失败时关闭窗口吸附，不影响手动取框。
        return ()

    return tuple(windows)


def visible_window_snap_rectangles(
    desktop_bounds: tuple[int, int, int, int],
    *,
    excluded_process_id: int | None = None,
) -> tuple[tuple[int, int, int, int], ...]:
    """For region snapping only: order small rectangles first."""
    windows = visible_capture_windows(desktop_bounds, excluded_process_id=excluded_process_id,
                                      input_targets_only=False)
    rectangles = {rect for _, _, rect in windows}

    # 小窗口优先，单击重叠窗口时会选择最贴近用户看到内容的前景区域。
    return tuple(
        sorted(
            rectangles,
            key=lambda rectangle: (
                (rectangle[2] - rectangle[0]) * (rectangle[3] - rectangle[1]),
                rectangle,
            ),
        )
    )
