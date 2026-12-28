"""Read-only operating instructions and editable, offline scene templates."""

from guipilot.window_actions import recording_action_reference


COMMON_OPERATIONS = (
    "【通用操作】\n"
    "你是桌面操作助手。依据用户指令、历史和当前画面，只续写排队动作之后的新操作。"
    "程序预填的是已排队、尚未执行的动作。通常提前 320 毫秒观察，不要重复预填部分；"
    "开录、续录、恢复和新任务首组都没有预填，直接从第一条操作开始，默认合并 820 毫秒内的动作。"
    "切换任务保留历史和按住状态。合并范围不是固定采样周期，最后的保持可以更长。"
    "通常只输出动作短码。子任务首组可先写一行意图正文，换行后直接写动作短码，不给正文加标签。"
    "有推导时使用 <think>画面依据、目标与动作换算</think> 子任务意图，再换行写动作。"
    "推导末尾另起一行写“本组完整操作：”和本组全部新增短码，不含已排队部分。"
    "推导中的短码只作说明；不输出推导时不要写空标签。\n"
    "键盘：按下和松开是两个事件。A 表示按下 A，a 表示松开 A；Right/right 对应右方向键。"
    "未提及的键保持原状态，不重复按下，也不因换帧或回复结束而自动松开。\n"
    "时间：先执行，再保持；同一条时间轴上依次累加。时长码 1–9 各代表其数值乘 25 毫秒。"
    "例如“ A4 Hold2 a1”先按下 A 100 毫秒，继续按住 50 毫秒，再松开并等待 25 毫秒。"
    "同刻组合键仅最后一个给正时长，如“ Ctrl0 A2 a0 ctrl1”同时按下两键，50 毫秒后同时松开，等待 25 毫秒。\n"
    "鼠标：左、右、中、侧键 1、侧键 2 分别为 ML、MR、MM、MX、MY，松开写全小写。"
    "绝对坐标在截图内归一化到 0–1023，左上为原点，向右、向下为正；相对位移每轴为 −512 至 511。"
    "先横后纵，再滚轮，最后按键、按钮或 Hold 指定时间。滚轮按格计，单轴每次 1–32 格。"
    "移动和滚动只发生一次。点击先定位再按下、松开；拖动时按住按钮，沿轨迹移动，到终点再松开。"
    "等待界面反馈时用 Hold，不连续盲点。\n" + recording_action_reference()
)

_DNF_LEVELING = (
    "【DNF 国服正式服｜主线升级】\n"
    "在《地下城与勇士：创新世纪》端游中，带用户指定的角色从当前进度沿主线升级，"
    "从 1 级新手教学到满级（本版参考 115 级）。优先推进剧情，不反复刷已完成的图。\n"
    "选角时核对角色名、职业和等级；未指定时不替用户选角、建角或转职。"
    "城镇中查看任务追踪，找 NPC 接取或交付任务，跟随导航到指定入口，核对地图和难度。"
    "遇到转职、觉醒、等级或装备限制，先看解锁条件。\n"
    "进图后按小地图和任务标记找目标，按实际键位、技能冷却和血量移动、攻击、避险；"
    "门未开时检查漏怪、对话或交互物。通关后核对任务进度，按提示继续、回城或交付。"
    "疲劳不足或已满级时不再开新图。\n"
    "主线任务获取的练级装备按低价值过渡品处理。先核对来源、职业、等级和同部位属性，确定不穿戴且无需保留后，"
    "直接出售给 NPC 商店；即使出现高价值提示，也只确认已核对的这批淘汰品。来源或用途不明的物品不卖。"
    "除此之外，遇到付费、玩家交易、拍卖行交易、分解、丢弃、直升或账号验证时不确认，留给用户。"
    "\n\n【地图索引｜示例，按任务手册定位，不逐图刷】\n"
    "阿拉德：格兰之森（幽暗密林、雷鸣废墟）→天空之城（龙人之塔、城主宫殿）"
    "→天帷巨兽（神殿外围、第一脊椎）→阿法利亚（浅栖之地）、诺伊佩拉（黄金窟）"
    "→万年雪山（山脊）、诺斯玛尔（绿都格罗兹尼）。\n"
    "镜像阿拉德：亚诺法森林、厄运之城、逆流瀑布。\n"
    "天界及后续：根特（根特外围）、海上列车（列车上的海贼）、时空之门（格兰之火）、"
    "能源中心、寂静城（钢铁之臂）。\n"
    "魔界：地轨中心（时间广场、兽人峡谷）、哈林（全蚀市场、亡命杀镇）。"
    "随后留意旧根特皇宫、德洛斯矿山（记忆之地、无底坑道、痛苦地下室、暗黑神殿）。\n"
    "110 版本普通图（4 区各 2 图）：圣域边界—白色大地、圣殿贝里科蒂斯；"
    "西陵诸岛—柯涅恩山、昆法特；毁坏的克洛诺斯岛—王之摇篮、海伯伦的预言所；"
    "纳门洛斯—纳瑟乌森林、永恒之光研究所。\n"
    "神界白海（6 张普通图）：白云灯塔、流雨瀑布、迷雾高原、幻影幽暗岛、战伐双角兽、蛇之树。\n"
    "重力之泉（110 至 115 级）：按剧情解锁红矿村（单角兽的行进）、誓约之都雾岚（前往誓约之都）、"
    "散星庇护所（模仿）。满级普通图有跌宕群岛、萧索的回廊、猛禽号、清海之心、落星森林、引路河。"
    "勿将普通图当成必经剧情图；等级、任务或入口不符时以当前画面为准。"
)

# Only the recorder assembles the visible instruction block and the editable scene.
def split_recording_prompt(value: str) -> tuple[str, str]:
    if value.startswith("【通用操作】\n"):
        common, _, scene = value.partition("\n\n")
        return common, scene
    return "", value


def recording_system_prompt(scene: str) -> str:
    scene = scene.strip()
    while scene.startswith("【通用操作】\n"):
        _, scene = split_recording_prompt(scene)
        scene = scene.strip()
    return COMMON_OPERATIONS + "\n\n" + scene if scene else ""


RECORDING_PROMPT_TEMPLATES = {
    "DNF 正式服 · 主线升级": recording_system_prompt(_DNF_LEVELING),
}

# A task describes a whole phase, not a single key press or one room.
DNF_TASK_PRESETS = (
    "进入主线副本，清怪通关并拾取游戏币",
    "连续挑战任务副本，收集任务物品和游戏币，直到达成主线目标",
    "按主线指引在城镇与 NPC 对话，接取或交付任务",
    "整理背包、修理装备并补给，准备继续主线",
)

# Separate from the system prompt: a choice copies four editable strings,
# never a reference that would change an existing recording on the next launch.
TASK_PRESET_TEMPLATES = {
    "DNF 正式服 · 主线升级搬砖（游戏币）": DNF_TASK_PRESETS,
}
