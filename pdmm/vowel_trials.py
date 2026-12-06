"""三次持续元音：逐试次独立分析，再汇总均值/样本标准差/中位数。

关键约束：
- 每个试次单独调用 Voice V0.2.0 的 `analyse_audio(task="vowel")`；
- 绝不把三段音频拼成一个信号再算 jitter/shimmer/HNR；
- 某个试次失败时不做插补，按实际可用 n 汇总。
"""
from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path
from typing import Any

from .config import VOWEL_METRICS, VOWEL_TRIM_SEC, VOICE_ROOT


def _voice_api():
    """按需导入原 Voice 包；只读引用，不复制、不修改原项目。"""
    root = str(VOICE_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from pdvoice.audio import AudioData, load_audio_file  # type: ignore
    from pdvoice.tasks import analyse_audio  # type: ignore

    return AudioData, load_audio_file, analyse_audio


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def analyse_vowel_trials(
    paths: list[str | Path],
    subject: dict | None = None,
    session: str = "s1",
    trim_sec: float = VOWEL_TRIM_SEC,
) -> dict:
    """分析 1–3 个独立元音片段，返回逐试次结果和汇总统计。"""
    if not 1 <= len(paths) <= 3:
        raise ValueError("持续元音需要 1–3 个独立片段。")
    AudioData, load_audio_file, analyse_audio = _voice_api()

    trials: list[dict] = []
    for index, path in enumerate(paths, start=1):
        path = Path(path)
        try:
            audio = load_audio_file(path)
            trim = max(0, int(round(trim_sec * audio.sample_rate)))
            samples = audio.samples
            if trim and samples.size > 2 * trim + int(0.5 * audio.sample_rate):
                samples = samples[trim: samples.size - trim]
            trimmed = AudioData(samples, audio.sample_rate, audio.source_name)
            result = analyse_audio(
                trimmed,
                task="vowel",
                trial=index,
                session=session,
                subject=subject or {"subject_id": "PHASE0"},
            )
            trials.append({
                "trial": index,
                "source": str(path),
                "ok": True,
                "metrics": result.metrics,
                "quality": result.quality,
                "flags": result.flags,
                "software_version": result.software_version,
            })
        except Exception as exc:  # 单试次失败不拖垮另外两次
            trials.append({
                "trial": index,
                "source": str(path),
                "ok": False,
                "error": str(exc),
                "metrics": {},
                "quality": {},
                "flags": [],
            })

    summary: dict[str, dict] = {}
    for metric in VOWEL_METRICS:
        values = [
            float(trial["metrics"][metric])
            for trial in trials
            if trial["ok"] and _finite(trial["metrics"].get(metric))
        ]
        if not values:
            summary[metric] = {"values": [], "n": 0, "mean": None, "sd": None, "median": None}
            continue
        summary[metric] = {
            "values": values,
            "n": len(values),
            "mean": statistics.fmean(values),
            "sd": statistics.stdev(values) if len(values) >= 2 else None,
            "median": statistics.median(values),
        }

    return {
        "trials": trials,
        "summary": summary,
        "valid_trials": sum(1 for trial in trials if trial["ok"]),
        "total_trials": len(trials),
        "note": "逐试次独立分析；均值为试次级算术平均，标准差为样本标准差（n−1），不插补缺失试次。",
    }
