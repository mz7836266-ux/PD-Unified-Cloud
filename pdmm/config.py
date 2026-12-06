"""Phase 0 配置：阶段协议、路径、元音指标。

版本：V0.2.0 Voice / V0.2.2 Blink 冻结。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

VERSION = "0.1.0-phase1"
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 数据根目录：默认 D 盘，避免占满 C 盘；测试时可覆盖。
DATA_ROOT = Path(os.environ.get("PDMM_DATA_ROOT", str(PROJECT_ROOT / "data" / "pdmm")))

# 原始 Blink core 的本地只读副本：统一工程自带 vendor/blink_core，
# 便于网页部署时不再依赖 C:\PD_Blink_Lab 的绝对路径。
BLINK_ROOT = Path(
    os.environ.get("PDMM_BLINK_ROOT", str(PROJECT_ROOT / "vendor" / "blink_core"))
)


def _default_voice_root() -> Path:
    return PROJECT_ROOT


VOICE_ROOT = Path(os.environ["PDMM_VOICE_ROOT"]) if os.environ.get("PDMM_VOICE_ROOT") else _default_voice_root()


@dataclass(frozen=True)
class StageSpec:
    key: str
    name: str
    total_sec: float
    analysis_start_sec: float | None
    analysis_end_sec: float | None
    modalities: tuple[str, ...]
    trials: int = 1
    trial_sec: float | None = None
    note: str = ""


STAGES: dict[str, StageSpec] = {
    "rest": StageSpec(
        key="rest",
        name="静息（含适应）",
        total_sec=80.0,
        analysis_start_sec=20.0,
        analysis_end_sec=80.0,
        modalities=("video", "audio"),
        note="前 20 s 适应不纳入分析；分析 60 s。",
    ),
    "conversation": StageSpec(
        key="conversation",
        name="自然交谈",
        total_sec=40.0,
        analysis_start_sec=0.0,
        analysis_end_sec=40.0,
        modalities=("video", "audio"),
        note="访谈者声音会污染语音；语音指标标为探索性。",
    ),
    "monologue": StageSpec(
        key="monologue",
        name="患者独白",
        total_sec=60.0,
        analysis_start_sec=0.0,
        analysis_end_sec=60.0,
        modalities=("video", "audio"),
        note="语音主分析段；访谈者不插话。",
    ),
    "vowel": StageSpec(
        key="vowel",
        name="持续元音 /a/ ×3",
        total_sec=24.0,
        analysis_start_sec=None,
        analysis_end_sec=None,
        modalities=("audio",),
        trials=3,
        trial_sec=5.0,
        note="3 个独立 5 s 片段；分别分析，不拼接。",
    ),
    "facial": StageSpec(
        key="facial",
        name="面部动作",
        total_sec=20.0,
        analysis_start_sec=0.0,
        analysis_end_sec=20.0,
        modalities=("video",),
        note="仅视频；微笑、抬眉、惊讶。",
    ),
}

STAGE_ORDER = ("rest", "conversation", "monologue", "vowel", "facial")
SWITCH_SEC = 15.0
TOTAL_SEC = sum(spec.total_sec for spec in STAGES.values()) + SWITCH_SEC

# 元音试次汇总指标：先逐试次算，再算均值/样本标准差/中位数。
VOWEL_METRICS = (
    "f0_median_hz",
    "f0_mean_hz",
    "f0_sd_hz",
    "jitter_local_pct",
    "shimmer_local_pct",
    "hnr_db",
    "tremor_index",
    "intensity_mean_dbfs",
    "intensity_sd_db",
    "phonation_ratio",
)

VOWEL_TRIM_SEC = 0.5
VOWEL_MIN_STABLE_SEC = 3.0
