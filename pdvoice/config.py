"""PD Voice Lab 的全局配置：协议文本、算法参数、参考带与免责声明。

所有"参考带"都是文献近似值或工程经验值，只用于研究原型的界面提示，
不是诊断界值，也没有在本中心数据上验证过。正式研究必须用自己的对照数据
重新估计，并在论文中报告估计方法与样本来源。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

VERSION = "0.3.3"
SOFTWARE_NAME = "PD Voice Lab"

# ---------------------------------------------------------------- 路径
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEMO_DIR = DATA_DIR / "demo"
REPORT_DIR = DATA_DIR / "reports"
RECORD_DB = DATA_DIR / "runtime" / "voice_records.sqlite3"

# ---------------------------------------------------------------- 音频与帧参数
TARGET_SR = 16_000          # 统一重采样到 16 kHz，足够覆盖语音基频与共振峰
FRAME_SEC = 0.040           # 40 ms 分析窗：至少覆盖 60 Hz 的 2.4 个周期
HOP_SEC = 0.010             # 10 ms 步长，F0 与强度共用同一条时间轴
F0_MIN_HZ = 60.0            # 覆盖老年男低音到女高音；低于 60 Hz 多为噪声/次声
F0_MAX_HZ = 400.0
YIN_THRESHOLD = 0.18        # YIN 累积均值归一化差分阈值，越小越严格
VOICED_APERIODICITY = 0.32  # 高于该值视为清音/噪声
MIN_SPEECH_SEC = 0.08       # 短于 80 ms 的能量段视为噪声
MIN_PAUSE_SEC = 0.20        # 20 ms 以下的停顿不单独计数（避免把塞音间隙当停顿）
VAD_REL_HIGH_DB = 10.0      # 高于噪声底 10 dB 进入语音
VAD_REL_LOW_DB = 6.0        # 低于噪声底 6 dB 退出语音（滞回）
MAX_ANALYSIS_SEC = 180.0    # 单段录音上限，防止浏览器/内存被超长文件拖垮

# ---------------------------------------------------------------- 朗读段落
# V0.3.0 起改用日常生活叙事段落（99 字，约 20–25 秒），朗读难度更低，
# 对构音障碍较重的受试者更友好。固定文本的作用：字数已知，
# 朗读速度 = 字数 / 有效时长，不依赖自动音节切分。
READING_PASSAGE = (
    "今天早上，我吃过早饭，走到门口。外面有一点风，路边的树叶轻轻地动。"
    "有人走得快，有人走得慢。太阳出来后，路上的人也多了。"
    "我抬头看看天，心里想：今天会下雨吗？过了一会儿，天上的云慢慢散开，"
    "我就往公园走去。走到半路，我有点累，就坐下来休息。"
)
READING_SYLLABLES = len(re.findall(r"[\u4e00-\u9fff]", READING_PASSAGE))


# ---------------------------------------------------------------- 任务定义
@dataclass(frozen=True)
class TaskSpec:
    key: str
    name: str
    short_name: str
    instruction: str
    min_duration_s: float
    max_duration_s: float
    needs_text: bool = False


@dataclass(frozen=True)
class VowelSpec:
    """一个持续元音任务：同一套声学流水线，不同元音独立保存与汇总。"""
    key: str
    symbol: str       # 显示用音标，如 a / o / i
    spoken: str       # 给受试者的中文发音提示，如“啊”
    name: str         # 任务全名
    short_name: str   # 界面短名


# 三个持续元音使用独立任务键，便于分别记录、汇总和导出；
# "vowel" 保持为 /a/，兼容 V0.1.x 已有的报告与导出文件命名。
# V0.3.0 起每个元音只录 1 次，trial 字段保留用于读取旧版记录。
VOWEL_SPECS: dict[str, VowelSpec] = {
    "vowel": VowelSpec(
        key="vowel", symbol="a", spoken="啊",
        name="持续元音 /a/（声学基线）", short_name="持续元音 /a/",
    ),
    "vowel_o": VowelSpec(
        key="vowel_o", symbol="o", spoken="哦",
        name="持续元音 /o/（圆唇后元音）", short_name="持续元音 /o/",
    ),
    "vowel_i": VowelSpec(
        key="vowel_i", symbol="i", spoken="衣",
        name="持续元音 /i/（展唇前高元音）", short_name="持续元音 /i/",
    ),
}
VOWEL_TASK_KEYS: tuple[str, ...] = tuple(VOWEL_SPECS)


def _vowel_task(spec: VowelSpec) -> TaskSpec:
    return TaskSpec(
        key=spec.key,
        name=spec.name,
        short_name=spec.short_name,
        instruction=(
            f"用平时说话的音量和音调，平稳地发“{spec.spoken}——”约 5 秒，"
            "本次采集只录 1 次。不要刻意提高或压低嗓音。"
            "如果录音里包含多段发声，程序会自动取最长的一段。"
        ),
        min_duration_s=3.0,
        max_duration_s=40.0,
    )


TASKS: dict[str, TaskSpec] = {
    "vowel": _vowel_task(VOWEL_SPECS["vowel"]),
    "vowel_o": _vowel_task(VOWEL_SPECS["vowel_o"]),
    "vowel_i": _vowel_task(VOWEL_SPECS["vowel_i"]),
    "reading": TaskSpec(
        key="reading",
        name="朗读固定段落（语速与停顿）",
        short_name="朗读",
        instruction=(
            "用平时说话的速度和音量，自然朗读下方段落，不要刻意放慢、加快或提高音量。"
            "读错字不必重来，继续读完即可。"
        ),
        min_duration_s=8.0,
        max_duration_s=120.0,
        needs_text=True,
    ),
    "ddk": TaskSpec(
        key="ddk",
        name="轮替运动 /pa-ta-ka/（构音节律）",
        short_name="轮替运动",
        instruction=(
            "深吸一口气，连续、均匀、尽可能地快说“帕-塔-卡”，持续约 10 秒。"
            "不要憋气，也不要只追求快而含糊。"
        ),
        min_duration_s=3.0,
        max_duration_s=30.0,
    ),
    "mpt": TaskSpec(
        key="mpt",
        name="最长发声时间（呼吸支持）",
        short_name="最长发声",
        instruction=(
            "站直或坐直，深吸一口气后发“啊——”直到不能再舒适地持续为止。"
            "只做 1 次，不要过度用力导致头晕；有心肺疾病者不做此项。"
        ),
        min_duration_s=2.0,
        max_duration_s=60.0,
    ),
}

DEFAULT_TASK = "reading"

# 同页采集与汇总的固定任务顺序。V0.3.0 起三个持续元音、朗读、轮替、最长发声
# 都在同一个采集页面完成，每个任务只录 1 次；未完成的项目在汇总中保留占位。
TASK_ORDER: tuple[str, ...] = (
    "vowel", "vowel_o", "vowel_i", "reading", "ddk", "mpt",
)
COLLECTION_TASKS: tuple[str, ...] = TASK_ORDER

# 各任务在界面/汇总中优先展示的核心指标。完整指标仍全部保留在数据表和导出中。
KEY_METRICS: dict[str, list[tuple[str, str]]] = {
    "vowel": [
        ("f0_median_hz", "Hz"), ("jitter_local_pct", "%"),
        ("shimmer_local_pct", "%"), ("hnr_db", "dB"),
    ],
    "vowel_o": [
        ("f0_median_hz", "Hz"), ("jitter_local_pct", "%"),
        ("shimmer_local_pct", "%"), ("hnr_db", "dB"),
    ],
    "vowel_i": [
        ("f0_median_hz", "Hz"), ("jitter_local_pct", "%"),
        ("shimmer_local_pct", "%"), ("hnr_db", "dB"),
    ],
    "reading": [
        ("reading_rate_syl_per_s", "音节/s"), ("pause_ratio", ""),
        ("f0_sd_st", "半音"), ("intensity_sd_db", "dB"),
    ],
    "ddk": [
        ("ddk_rate_syl_per_s", "音节/s"), ("ddk_isi_cv_pct", "%"),
        ("nucleus_count", "个"), ("ddk_amplitude_cv_pct", "%"),
    ],
    "mpt": [
        ("mpt_s", "s"), ("f0_mean_hz", "Hz"),
        ("intensity_slope_db_per_s", "dB/s"), ("intensity_sd_db", "dB"),
    ],
}


# ---------------------------------------------------------------- 参考带
# 按任务组织：task -> metric -> (下限, 上限, 中文名, 低于下限的提示, 高于上限的提示)
# 只对"时间类/节律类"指标给出参考带；绝对声压级因手机增益不可比，不设界值。
# 所有提示都只是"测量提示"，不是诊断，也不是经验证的界值。
def _vowel_reference(symbol: str) -> dict[str, tuple[float, float, str, str, str]]:
    """持续元音的工程提示带。

    这些带值用于界面“偏离提示”，不是诊断界值。jitter/shimmer/HNR 的文献值
    多为 Praat/MDVP 周期级口径，本工具是 10 ms 帧级近似，二者不能直接互换。
    /a/、/o/、/i/ 目前共用同一组数值，正式研究必须按元音、按本中心对照数据
    重新估计。
    """
    return {
        "jitter_local_pct": (
            0.0, 1.5, f"/{symbol}/ 帧级频率扰动",
            "",
            "频率扰动偏高，提示发声稳定性下降（非诊断；本工具为帧级近似）",
        ),
        "shimmer_local_pct": (
            0.0, 4.0, f"/{symbol}/ 帧级幅度扰动",
            "",
            "幅度扰动偏高，提示发声稳定性下降（非诊断；本工具为帧级近似）",
        ),
        "hnr_db": (
            15.0, 45.0, f"/{symbol}/ 谐噪比（自相关法）",
            "谐噪比偏低，提示噪声成分偏多（非诊断）",
            "",
        ),
        "f0_cv_pct": (
            0.0, 3.0, f"/{symbol}/ 基频变异系数",
            "",
            "基频变异偏大，提示发声稳定性下降（非诊断）",
        ),
        "phonation_ratio": (
            0.6, 1.0, f"/{symbol}/ 发声占比",
            "发声占比偏低，注意起止静音过长或发声不连续",
            "",
        ),
        "tremor_index": (
            0.0, 0.55, f"/{symbol}/ 3–8 Hz 音调调制",
            "",
            "3–8 Hz 音调调制偏强（探索性，无公认界值）",
        ),
    }


REFERENCE: dict[str, dict[str, tuple[float, float, str, str, str]]] = {
    "reading": {
        "reading_rate_syl_per_s": (
            3.5, 6.5, "朗读语速",
            "语速偏慢，可结合构音与停顿复核",
            "语速偏快，注意是否存在抢读/急促",
        ),
        "articulation_rate_syl_per_s": (
            4.5, 7.0, "构音速率（不含停顿）",
            "构音速率偏慢，注意构音运动迟缓",
            "",
        ),
        "pause_ratio": (
            0.0, 0.30, "停顿占比",
            "",
            "停顿偏多，可结合语义与呼吸复核",
        ),
        "f0_sd_st": (
            1.5, 4.0, "朗读音调起伏",
            "音调偏平，注意单音调言语",
            "音调起伏较大，结合任务与情绪状态复核",
        ),
        "intensity_sd_db": (
            2.5, 8.0, "朗读响度起伏",
            "响度起伏偏小，注意单音量言语（需排除手机自动增益）",
            "响度起伏较大，结合录音距离与设备复核",
        ),
    },
    "vowel": _vowel_reference("a"),
    "vowel_o": _vowel_reference("o"),
    "vowel_i": _vowel_reference("i"),
    "ddk": {
        "ddk_rate_syl_per_s": (
            4.0, 7.0, "轮替速率",
            "轮替速率偏慢，注意构音运动迟缓",
            "轮替速率偏快，注意是否含糊或节律不稳",
        ),
        "ddk_isi_mean_ms": (
            140.0, 250.0, "轮替间期均值",
            "轮替间期偏短，注意是否抢读或爆发检测错误",
            "轮替间期偏长，提示轮替动作偏慢",
        ),
        "ddk_isi_cv_pct": (
            0.0, 20.0, "轮替间期变异",
            "",
            "轮替节律不规整，注意构音节律控制",
        ),
        "ddk_amplitude_cv_pct": (
            0.0, 30.0, "轮替幅度变异",
            "",
            "轮替幅度变化偏大，注意爆发力度稳定性",
        ),
    },
    "mpt": {
        "mpt_s": (
            10.0, 30.0, "最长发声时间",
            "最长发声时间偏短，注意呼吸支持与声门控制（男性<15 s、女性<10 s 更需关注）",
            "",
        ),
        "intensity_slope_db_per_s": (
            -1.0, 0.5, "发声强度斜率",
            "发声强度衰减偏快，注意呼吸支持（探索性）",
            "发声强度上升，注意是否越说越用力",
        ),
    },
}


# ---------------------------------------------------------------- 指标标签
# 用于界面、报告和导出的中文名/单位。数值本身保持英文键，方便统计建模。
METRIC_LABELS: dict[str, tuple[str, str]] = {
    "duration_s": ("录音时长", "s"),
    "task_span_s": ("有效任务时长", "s"),
    "voiced_duration_s": ("发声时长", "s"),
    "phonation_ratio": ("发声占比", ""),
    "voiced_frame_ratio": ("浊音帧占比", ""),
    "f0_mean_hz": ("基频均值", "Hz"),
    "f0_median_hz": ("基频中位数", "Hz"),
    "f0_sd_hz": ("基频标准差", "Hz"),
    "f0_cv_pct": ("基频变异系数", "%"),
    "f0_p5_hz": ("基频 5% 分位", "Hz"),
    "f0_p95_hz": ("基频 95% 分位", "Hz"),
    "f0_range_st": ("基频跨度", "半音"),
    "f0_sd_st": ("基频标准差（半音）", "半音"),
    "intensity_mean_dbfs": ("平均强度", "dBFS"),
    "intensity_sd_db": ("强度标准差", "dB"),
    "intensity_range_db": ("强度 5–95% 跨度", "dB"),
    "intensity_slope_db_per_s": ("发声强度斜率", "dB/s"),
    "jitter_local_pct": ("帧级频率扰动（jitter 近似）", "%"),
    "shimmer_local_pct": ("帧级幅度扰动（shimmer 近似）", "%"),
    "hnr_db": ("谐噪比（自相关法）", "dB"),
    "tremor_index": ("3–8 Hz 音调调制指数", ""),
    "reading_rate_syl_per_s": ("朗读语速（每秒）", "音节/s"),
    "reading_rate_syl_per_min": ("朗读语速（每分钟）", "音节/min"),
    "articulation_rate_syl_per_s": ("构音速率（不含停顿）", "音节/s"),
    "pause_ratio": ("停顿占比", ""),
    "pause_count": ("停顿次数", "次"),
    "pause_total_s": ("停顿总时长", "s"),
    "pause_mean_s": ("平均停顿", "s"),
    "pause_max_s": ("最长停顿", "s"),
    "speech_duration_s": ("语音段总时长", "s"),
    "speech_segment_count": ("语音段数", "段"),
    "nucleus_count": ("能量峰/音节核估计", "个"),
    "nucleus_rate_syl_per_s": ("能量峰速率估计", "音节/s"),
    "ddk_rate_syl_per_s": ("轮替速率", "音节/s"),
    "ddk_isi_mean_ms": ("轮替间期均值", "ms"),
    "ddk_isi_sd_ms": ("轮替间期标准差", "ms"),
    "ddk_isi_cv_pct": ("轮替间期变异系数", "%"),
    "ddk_amplitude_cv_pct": ("轮替幅度变异系数", "%"),
    "mpt_s": ("最长发声时间", "s"),
    "clipping_pct": ("削波样本比例", "%"),
    "snr_est_db": ("信噪比估计", "dB"),
    "noise_floor_dbfs": ("噪声底", "dBFS"),
    "speech_level_dbfs": ("语音峰值水平", "dBFS"),
    "peak_dbfs": ("录音峰值", "dBFS"),
}


def metric_label(key: str) -> tuple[str, str]:
    return METRIC_LABELS.get(key, (key, ""))


# ---------------------------------------------------------------- 试次/任务汇总
# 旧版（V0.1.1–V0.2.0）持续元音最多 3 次试次，汇总表按这个顺序展示；
# V0.3.0 起每个任务只录 1 次，但旧记录仍可按这里的顺序汇总。
SUMMARY_METRICS = [
    "f0_median_hz",
    "f0_mean_hz",
    "f0_sd_hz",
    "f0_cv_pct",
    "jitter_local_pct",
    "shimmer_local_pct",
    "hnr_db",
    "tremor_index",
    "intensity_mean_dbfs",
    "intensity_sd_db",
    "phonation_ratio",
    "voiced_duration_s",
    "duration_s",
]

# 跨任务汇总矩阵的行顺序：先列跨任务共有的指标，再列任务特有指标。
# 未列出的数值指标会自动追加在后面，导出时不会丢失。
SESSION_SUMMARY_METRICS = [
    "duration_s",
    "task_span_s",
    "f0_mean_hz",
    "f0_median_hz",
    "f0_sd_st",
    "f0_cv_pct",
    "jitter_local_pct",
    "shimmer_local_pct",
    "hnr_db",
    "tremor_index",
    "reading_rate_syl_per_s",
    "articulation_rate_syl_per_s",
    "pause_ratio",
    "pause_count",
    "nucleus_count",
    "ddk_rate_syl_per_s",
    "ddk_isi_cv_pct",
    "ddk_amplitude_cv_pct",
    "mpt_s",
    "intensity_mean_dbfs",
    "intensity_sd_db",
    "intensity_slope_db_per_s",
    "phonation_ratio",
]


# ---------------------------------------------------------------- 免责声明
DISCLAIMER = (
    "本工具是语音信号测量与科研原型，不是医疗器械，不诊断或排除帕金森病，"
    "也不能替代运动障碍专科医师的临床评估。所有“提示”只表示某项测量值偏离了"
    "预设的工程参考带，可能由设备、环境、年龄、情绪、呼吸、构音或录音质量造成，"
    "不能单独作为临床决策依据。"
)

SWALLOWING_NOTE = (
    "语音任务反映的是发声、构音与呼吸控制，不能评估吞咽。吞咽障碍的筛查需要"
    "经过验证的问卷（如 EAT-10）或仪器检查（VFSS/FEES），不能从语音指标推断。"
    "若受试者存在呛咳、进食困难或体重下降，应转诊做正式吞咽评估。"
)

PROTOCOL_NOTE = (
    "同一受试者建议在相近时段、相同设备、相同距离下完成全部任务；"
    "PD 患者需记录开期/关期与末次服药时间。不要在同一天反复多次采集后挑选“最好看”的一次。"
)

COLLECTION_NOTE = (
    "同页采集尽量一次完成全部任务；受试者因疲劳、构音或呼吸原因不能完成的项目，"
    "应在界面标记“无法完成”并记录原因，不要用其他录音替代。缺项按缺失值处理，不做插补。"
)
