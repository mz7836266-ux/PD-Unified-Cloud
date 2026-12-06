"""任务级语音分析：把音频变成可解释的指标、质量结论与研究提示。

核心任务：
- vowel / vowel_o / vowel_i  持续元音 /a/、/o/、/i/：基频稳定性、扰动、
  谐噪比、音调调制（3–8 Hz 颤动）。三者共用同一套声学流水线，但作为独立
  任务分别记录试次、汇总与导出。
- reading 朗读固定段落：语速、构音速率、停顿、语调与响度起伏
- ddk     /pa-ta-ka/ 轮替：音节速率与节律规整性
- mpt     最长发声时间：呼吸支持与声门控制

所有输出都是测量值，不是诊断。提示阈见 config.REFERENCE。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Optional

import numpy as np

from . import dsp
from .audio import AudioData, clipping_fraction
from .config import (
    F0_MAX_HZ,
    F0_MIN_HZ,
    FRAME_SEC,
    HOP_SEC,
    MAX_ANALYSIS_SEC,
    MIN_PAUSE_SEC,
    MIN_SPEECH_SEC,
    READING_SYLLABLES,
    REFERENCE,
    TASKS,
    TARGET_SR,
    VAD_REL_HIGH_DB,
    VAD_REL_LOW_DB,
    VERSION,
    VOICED_APERIODICITY,
    VOWEL_SPECS,
    YIN_THRESHOLD,
)


class VoiceAnalysisError(RuntimeError):
    """音频无法完成分析，信息可直接展示给用户。"""


@dataclass
class AnalysisParams:
    f0_min_hz: float = F0_MIN_HZ
    f0_max_hz: float = F0_MAX_HZ
    yin_threshold: float = YIN_THRESHOLD
    voiced_aperiodicity: float = VOICED_APERIODICITY
    vad_high_db: float = VAD_REL_HIGH_DB
    vad_low_db: float = VAD_REL_LOW_DB
    min_pause_sec: float = MIN_PAUSE_SEC
    min_speech_sec: float = MIN_SPEECH_SEC
    min_peak_distance_sec: float = 0.08
    min_peak_prominence_db: float = 2.0


@dataclass
class AnalysisResult:
    task: str
    task_name: str
    duration_s: float
    metrics: dict
    quality: dict
    flags: list
    tracks: dict
    source_name: str = "audio"
    params: dict = field(default_factory=dict)
    software_version: str = VERSION
    # V0.1.1：重复测量元数据。同一受试者可有多个场次（s1/s2）与试次（1–3），
    # 界面按这些字段分别保存和导出，不互相覆盖。
    session: str = "s1"
    trial: Optional[int] = None
    recorded_at: str = ""
    subject: dict = field(default_factory=dict)


# ---------------------------------------------------------------- 公共流水线
def _prepare(x: np.ndarray, sr: int, params: AnalysisParams) -> tuple:
    if sr <= 0 or x.size == 0:
        raise VoiceAnalysisError("音频没有有效采样。")
    if x.size / max(sr, 1) > MAX_ANALYSIS_SEC:
        raise VoiceAnalysisError(
            f"音频/视频音轨时长超过 {MAX_ANALYSIS_SEC} 秒，请截取后重试。"
        )
    x = dsp.resample_fft(x, sr, TARGET_SR)
    x = x - float(np.mean(x))
    frame_len = int(round(FRAME_SEC * TARGET_SR))
    hop_len = int(round(HOP_SEC * TARGET_SR))
    frames = dsp.frame_signal(x, frame_len, hop_len)
    db = dsp.rms_db(frames)
    times = dsp.frame_times(frames.shape[0], TARGET_SR, frame_len, hop_len)

    track = dsp.f0_yin(
        x, TARGET_SR,
        fmin=params.f0_min_hz, fmax=params.f0_max_hz,
        frame_sec=FRAME_SEC, hop_sec=HOP_SEC,
        threshold=params.yin_threshold,
        voiced_threshold=params.voiced_aperiodicity,
    )
    cleaned = dsp.clean_f0(track)

    noise_floor = dsp.estimate_noise_floor(db)
    finite_db = db[np.isfinite(db)]
    speech_level = float(np.percentile(finite_db, 90)) if finite_db.size else -100.0
    peak_db = float(np.max(finite_db)) if finite_db.size else -140.0
    snr = float(speech_level - noise_floor) if noise_floor is not None else float("nan")
    return x, db, times, track, cleaned, noise_floor, speech_level, peak_db, snr


def _base_quality(
    duration_s: float, clipping_pct: float, peak_db: float,
    voiced_ratio: float, snr: float, extra_notes: list[str],
) -> dict:
    notes = list(extra_notes)
    critical = []
    if duration_s < 0.5:
        critical.append("录音过短，无法分析。")
    if clipping_pct > 5.0:
        critical.append("削波超过 5%，波形严重失真，建议降低录音音量重录。")
    elif clipping_pct > 0.5:
        notes.append("存在少量削波（>0.5%），建议降低录音音量。")
    if peak_db < -45.0:
        critical.append("录音过轻（峰值 < -45 dBFS），请靠近麦克风或检查静音设置。")
    if np.isfinite(snr) and snr < 8.0:
        critical.append("信噪比过低（< 8 dB），环境噪声太大，建议换安静房间重录。")
    elif np.isfinite(snr) and snr < 15.0:
        notes.append("信噪比偏低（< 15 dB），环境噪声可能影响指标，建议在安静环境重录。")
    if voiced_ratio < 0.05:
        critical.append("几乎未检测到浊音发声，请确认录音包含语音。")
    quality = {
        "duration_s": round(duration_s, 3),
        "clipping_pct": round(clipping_pct, 4),
        "peak_dbfs": round(peak_db, 2),
        "voiced_frame_ratio": round(float(voiced_ratio), 4),
        "snr_est_db": round(float(snr), 2) if np.isfinite(snr) else None,
        "critical": critical,
        "notes": notes,
        "recording_ok": not critical,
        "task_ok": True,
        "task_issues": [],
        "ok": not critical,
    }
    return quality


def _apply_task_compliance(result: AnalysisResult) -> None:
    """Separate protocol compliance from recording quality and clinical flags."""
    spec = TASKS[result.task]
    metrics = result.metrics
    span = metrics.get("task_span_s", result.duration_s)
    try:
        span_value = float(span)
    except (TypeError, ValueError):
        span_value = result.duration_s

    issues: list[str] = []
    # Frame-centre timing can lose approximately one 10 ms hop at a boundary.
    tolerance = 0.11
    if span_value < spec.min_duration_s - tolerance:
        issues.append(
            f"任务有效段仅 {span_value:.2f} 秒，低于本任务最低 "
            f"{spec.min_duration_s:g} 秒，请按指导语重录。"
        )
    if span_value > spec.max_duration_s + tolerance:
        issues.append(
            f"任务有效段为 {span_value:.2f} 秒，超过本任务上限 "
            f"{spec.max_duration_s:g} 秒。"
        )

    if result.task == "ddk":
        nucleus_count = metrics.get("nucleus_count")
        if not isinstance(nucleus_count, (int, float)) or nucleus_count < 8:
            issues.append("检测到的轮替音节爆发少于 8 个，速率和节律指标不可靠。")
        if result.quality.get("snr_est_db") is None:
            issues.append("未能估计噪声底，依赖语音切分的轮替指标不可靠。")

    if result.task == "reading" and result.quality.get("snr_est_db") is None:
        issues.append("未能估计噪声底，停顿和构音速率指标不可靠。")

    if result.task in VOWEL_SPECS:
        missing = [
            label for key, label in (
                ("jitter_local_pct", "频率扰动"),
                ("shimmer_local_pct", "幅度扰动"),
                ("hnr_db", "谐噪比"),
            )
            if metrics.get(key) is None
        ]
        if missing:
            issues.append(f"无法计算：{'、'.join(missing)}。")

    result.quality["task_issues"] = issues
    result.quality["task_ok"] = not issues
    result.quality["ok"] = bool(result.quality["recording_ok"] and not issues)


def _reference_flags(metrics: dict, task: str) -> list:
    flags = []
    for key, (low, high, name, low_text, high_text) in REFERENCE.get(task, {}).items():
        value = metrics.get(key)
        if value is None or not np.isfinite(value):
            continue
        if value < low and low_text:
            flags.append({"metric": key, "name": name, "value": round(float(value), 4),
                          "band": [low, high], "direction": "低", "text": low_text})
        elif value > high and high_text:
            flags.append({"metric": key, "name": name, "value": round(float(value), 4),
                          "band": [low, high], "direction": "高", "text": high_text})
    return flags


def _apply_subject_specific_flags(result: AnalysisResult) -> None:
    """按受试者性别细化 MPT 提示：男性 <15 s、女性 <10 s。

    通用参考带是 10–30 s（兼容未填性别）；填了性别后换成性别特异下限，
    避免把女性 10–15 s 的正常表现误标，也避免漏掉男性 10–15 s 的偏低。
    """
    if result.task != "mpt":
        return
    sex = str((result.subject or {}).get("sex", "")).strip()
    threshold = {"男": 15.0, "女": 10.0}.get(sex)
    if threshold is None:
        return
    mpt = result.metrics.get("mpt_s")
    if mpt is None or not np.isfinite(mpt):
        return
    result.flags = [flag for flag in result.flags if flag["metric"] != "mpt_s"]
    if float(mpt) < threshold:
        result.flags.append({
            "metric": "mpt_s",
            "name": "最长发声时间",
            "value": round(float(mpt), 4),
            "band": [threshold, 30.0],
            "direction": "低",
            "text": (
                f"{'男性' if sex == '男' else '女性'} MPT 低于 "
                f"{threshold:g} 秒，注意呼吸支持与声门控制"
                "（非诊断；随年龄、肺功能与发声方法变化）。"
            ),
        })


def _common_metrics(duration_s: float, clipping_pct: float, noise_floor: float | None,
                    speech_level: float, peak_db: float, snr: float) -> dict:
    return {
        "duration_s": round(duration_s, 3),
        "clipping_pct": round(clipping_pct, 4),
        "noise_floor_dbfs": round(noise_floor, 2) if noise_floor is not None else None,
        "speech_level_dbfs": round(speech_level, 2),
        "peak_dbfs": round(peak_db, 2),
        "snr_est_db": round(float(snr), 2) if np.isfinite(snr) else None,
    }


# ---------------------------------------------------------------- 持续元音
def _analyse_vowel(db, times, track, cleaned, noise_floor, speech_level, peak_db, snr,
                   duration_s: float, clipping_pct: float, params: AnalysisParams,
                   expected_syllables: Optional[int] = None,
                   task_key: str = "vowel") -> AnalysisResult:
    spec = VOWEL_SPECS[task_key]
    hop = float(np.median(np.diff(times))) if times.size > 1 else HOP_SEC
    max_gap = max(1, int(round(0.10 / hop)))
    run = dsp.longest_true_run(cleaned.voiced, max_gap_frames=max_gap)
    if run is None:
        raise VoiceAnalysisError(
            f"未检测到持续浊音发声。请确认录音内容为持续“{spec.spoken}——”。"
        )
    s, e = run
    seg_mask = np.zeros(times.size, dtype=bool)
    seg_mask[s:e] = True
    seg_duration = float((e - s) * hop)

    mask_seg = seg_mask & cleaned.voiced
    stats = dsp.f0_stats(cleaned.f0, mask_seg)
    if not stats:
        raise VoiceAnalysisError(
            f"发声段过短，无法估计基频。请发“{spec.spoken}——”至少 3 秒。"
        )

    db_seg = db[s:e]
    db_finite = db_seg[np.isfinite(db_seg)]
    intensity = {
        "intensity_mean_dbfs": round(float(np.mean(db_finite)), 2) if db_finite.size else None,
        "intensity_sd_db": round(float(np.std(db_finite, ddof=1)), 2) if db_finite.size > 1 else None,
        "intensity_range_db": round(float(np.percentile(db_finite, 95) - np.percentile(db_finite, 5)), 2)
        if db_finite.size else None,
    }

    # 帧级扰动近似：用原始 F0（未经异常剔除）反映真实波动
    jitter = dsp.local_perturbation(1.0 / np.maximum(track.f0, 1e-9), mask_seg, max_gap_frames=2)
    amplitude = 10.0 ** (db / 20.0)
    shimmer = dsp.local_perturbation(amplitude, mask_seg, max_gap_frames=2)

    aper = cleaned.aperiodicity[mask_seg]
    aper = aper[np.isfinite(aper)]
    hnr = None
    if aper.size:
        a = float(np.clip(np.median(aper), 1e-4, 0.9))
        hnr = 10.0 * np.log10((1.0 - a) / a)

    tremor = dsp.tremor_index(cleaned.f0, times, mask_seg)

    voiced_duration = float(mask_seg.sum() * hop)
    metrics = _common_metrics(duration_s, clipping_pct, noise_floor, speech_level, peak_db, snr)
    metrics.update({
        "task_span_s": round(seg_duration, 3),
        "voiced_duration_s": round(voiced_duration, 3),
        "phonation_ratio": round(voiced_duration / duration_s, 4) if duration_s > 0 else None,
        **stats,
        **intensity,
        "jitter_local_pct": round(jitter, 3) if np.isfinite(jitter) else None,
        "shimmer_local_pct": round(shimmer, 3) if np.isfinite(shimmer) else None,
        "hnr_db": round(hnr, 2) if hnr is not None and np.isfinite(hnr) else None,
        "tremor_index": round(tremor, 4) if np.isfinite(tremor) else None,
    })

    voiced_ratio = float(cleaned.voiced.sum() / max(cleaned.voiced.size, 1))
    notes = []
    if task_key != "vowel":
        notes.append(
            f"/{spec.symbol}/ 的参考带暂沿用 /a/ 的工程预设，未按元音单独校准；"
            "提示只作测量参考。"
        )
    quality = _base_quality(duration_s, clipping_pct, peak_db, voiced_ratio, snr, notes)

    tracks = {
        "time_sec": times,
        "intensity_dbfs": db,
        "f0_hz": cleaned.f0,
        "voiced": cleaned.voiced.astype(int),
        "in_segment": seg_mask.astype(int),
    }
    return AnalysisResult(task_key, spec.short_name, duration_s, metrics, quality,
                          _reference_flags(metrics, task_key), tracks)


# ---------------------------------------------------------------- 朗读
def _analyse_reading(db, times, track, cleaned, noise_floor, speech_level, peak_db, snr,
                     duration_s: float, clipping_pct: float, params: AnalysisParams,
                     expected_syllables: Optional[int]) -> AnalysisResult:
    segments = dsp.speech_segments(
        db, times, noise_floor_db=noise_floor,
        rel_high_db=params.vad_high_db, rel_low_db=params.vad_low_db,
        min_pause_sec=params.min_pause_sec, min_speech_sec=params.min_speech_sec,
    )
    if not segments:
        raise VoiceAnalysisError("未检测到语音段。请确认录音内容并按任务说明重新录制。")

    span = float(segments[-1][1] - segments[0][0])
    speech_dur = dsp.segments_duration(segments)
    pauses = dsp.pauses_from_segments(segments)
    pause_total = dsp.segments_duration(pauses)
    speech_mask = dsp.segments_to_mask(times, segments)

    expected = expected_syllables if expected_syllables and expected_syllables > 0 else READING_SYLLABLES
    reading_rate = expected / span if span > 0 else None
    articulation_rate = expected / speech_dur if speech_dur > 0 else None
    pause_ratio = pause_total / span if span > 0 else None

    f0_stats = dsp.f0_stats(cleaned.f0, speech_mask & cleaned.voiced)
    # 响度统计只用"活跃"帧：被合并进语音段的音节间微间隙不算语音能量，
    # 否则会把包络起伏误当成响度动态。
    active_mask = speech_mask
    if noise_floor is not None:
        active_mask = speech_mask & np.isfinite(db) & (db > noise_floor + 8.0)
    db_active = db[active_mask]
    intensity = {
        "intensity_mean_dbfs": round(float(np.mean(db_active)), 2) if db_active.size else None,
        "intensity_sd_db": round(float(np.std(db_active, ddof=1)), 2) if db_active.size > 1 else None,
        "intensity_range_db": round(float(np.percentile(db_active, 95) - np.percentile(db_active, 5)), 2)
        if db_active.size else None,
    }

    peak_idx = dsp.detect_energy_peaks(
        db, times,
        min_distance_sec=params.min_peak_distance_sec,
        min_prominence_db=params.min_peak_prominence_db,
        threshold_db=(
            max(noise_floor + 8.0, float(np.percentile(db, 35)))
            if noise_floor is not None
            else float(np.percentile(db, 35))
        ),
    )
    peak_idx = peak_idx[speech_mask[peak_idx]]
    nucleus_rate = None
    if peak_idx.size >= 3:
        nucleus_rate = (peak_idx.size - 1) / max(times[peak_idx[-1]] - times[peak_idx[0]], 1e-9)

    metrics = _common_metrics(duration_s, clipping_pct, noise_floor, speech_level, peak_db, snr)
    metrics.update({
        "task_span_s": round(span, 3),
        "speech_duration_s": round(speech_dur, 3),
        "speech_segment_count": len(segments),
        "pause_count": len(pauses),
        "pause_total_s": round(pause_total, 3),
        "pause_mean_s": round(pause_total / len(pauses), 3) if pauses else 0.0,
        "pause_max_s": round(max((b - a for a, b in pauses), default=0.0), 3),
        "pause_ratio": round(pause_ratio, 4) if pause_ratio is not None else None,
        "reading_rate_syl_per_s": round(reading_rate, 3) if reading_rate else None,
        "reading_rate_syl_per_min": round(reading_rate * 60.0, 1) if reading_rate else None,
        "articulation_rate_syl_per_s": round(articulation_rate, 3) if articulation_rate else None,
        **f0_stats,
        **intensity,
        "nucleus_count": int(peak_idx.size),
        "nucleus_rate_syl_per_s": round(nucleus_rate, 3) if nucleus_rate else None,
    })

    voiced_ratio = float(cleaned.voiced.sum() / max(cleaned.voiced.size, 1))
    notes = []
    if reading_rate and (reading_rate < 1.5 or reading_rate > 8.0):
        notes.append("朗读速度超出合理范围，可能未按指定段落朗读或录音不完整。")
    quality = _base_quality(duration_s, clipping_pct, peak_db, voiced_ratio, snr, notes)

    tracks = {
        "time_sec": times,
        "intensity_dbfs": db,
        "f0_hz": cleaned.f0,
        "voiced": cleaned.voiced.astype(int),
        "in_speech": speech_mask.astype(int),
    }
    return AnalysisResult("reading", "朗读固定段落", duration_s, metrics, quality,
                          _reference_flags(metrics, "reading"), tracks)


# ---------------------------------------------------------------- 轮替运动
def _analyse_ddk(db, times, track, cleaned, noise_floor, speech_level, peak_db, snr,
                 duration_s: float, clipping_pct: float, params: AnalysisParams,
                 expected_syllables: Optional[int] = None) -> AnalysisResult:
    segments = dsp.speech_segments(
        db, times, noise_floor_db=noise_floor,
        rel_high_db=params.vad_high_db, rel_low_db=params.vad_low_db,
        min_pause_sec=params.min_pause_sec, min_speech_sec=params.min_speech_sec,
    )
    if not segments:
        raise VoiceAnalysisError("未检测到语音段。请确认录音内容为“帕-塔-卡”。")
    speech_mask = dsp.segments_to_mask(times, segments)
    span = float(segments[-1][1] - segments[0][0])
    speech_dur = dsp.segments_duration(segments)

    peak_idx = dsp.detect_energy_peaks(
        db, times,
        min_distance_sec=params.min_peak_distance_sec,
        min_prominence_db=params.min_peak_prominence_db,
        threshold_db=(
            max(noise_floor + 8.0, float(np.percentile(db, 35)))
            if noise_floor is not None
            else float(np.percentile(db, 35))
        ),
    )
    peak_idx = peak_idx[speech_mask[peak_idx]]

    metrics = _common_metrics(duration_s, clipping_pct, noise_floor, speech_level, peak_db, snr)
    metrics.update({
        "task_span_s": round(span, 3),
        "speech_duration_s": round(speech_dur, 3),
        "nucleus_count": int(peak_idx.size),
    })
    if peak_idx.size >= 3:
        peak_times = times[peak_idx]
        intervals = np.diff(peak_times)
        rate = (peak_idx.size - 1) / max(peak_times[-1] - peak_times[0], 1e-9)
        amplitudes = 10.0 ** (db[peak_idx] / 20.0)
        metrics.update({
            "ddk_rate_syl_per_s": round(float(rate), 3),
            "ddk_isi_mean_ms": round(float(np.mean(intervals)) * 1000.0, 2),
            "ddk_isi_sd_ms": round(float(np.std(intervals, ddof=1)) * 1000.0, 2),
            "ddk_isi_cv_pct": round(100.0 * float(np.std(intervals, ddof=1)) / float(np.mean(intervals)), 2),
            "ddk_amplitude_cv_pct": round(100.0 * float(np.std(amplitudes, ddof=1)) / float(np.mean(amplitudes)), 2),
        })
    else:
        metrics.update({
            "ddk_rate_syl_per_s": None,
            "ddk_isi_mean_ms": None,
            "ddk_isi_sd_ms": None,
            "ddk_isi_cv_pct": None,
            "ddk_amplitude_cv_pct": None,
        })

    voiced_ratio = float(cleaned.voiced.sum() / max(cleaned.voiced.size, 1))
    notes = []
    quality = _base_quality(duration_s, clipping_pct, peak_db, voiced_ratio, snr, notes)

    tracks = {
        "time_sec": times,
        "intensity_dbfs": db,
        "f0_hz": cleaned.f0,
        "voiced": cleaned.voiced.astype(int),
        "in_speech": speech_mask.astype(int),
        "peak": np.isin(np.arange(times.size), peak_idx).astype(int),
    }
    return AnalysisResult("ddk", "轮替运动 /pa-ta-ka/", duration_s, metrics, quality,
                          _reference_flags(metrics, "ddk"), tracks)


# ---------------------------------------------------------------- 最长发声
def _analyse_mpt(db, times, track, cleaned, noise_floor, speech_level, peak_db, snr,
                 duration_s: float, clipping_pct: float, params: AnalysisParams,
                 expected_syllables: Optional[int] = None) -> AnalysisResult:
    hop = float(np.median(np.diff(times))) if times.size > 1 else HOP_SEC
    max_gap = max(1, int(round(0.05 / hop)))
    run = dsp.longest_true_run(cleaned.voiced, max_gap_frames=max_gap)
    if run is None:
        raise VoiceAnalysisError("未检测到持续发声。请深吸气后发“啊——”。")
    s, e = run
    seg_mask = np.zeros(times.size, dtype=bool)
    seg_mask[s:e] = True
    mpt = float((e - s) * hop)

    stats = dsp.f0_stats(cleaned.f0, seg_mask & cleaned.voiced)
    db_seg = db[s:e]
    db_finite = db_seg[np.isfinite(db_seg)]
    t_seg = times[s:e] - times[s]
    slope = None
    if db_finite.size > 10:
        coeffs = np.polyfit(t_seg[np.isfinite(db_seg)], db_finite, 1)
        slope = float(coeffs[0])

    metrics = _common_metrics(duration_s, clipping_pct, noise_floor, speech_level, peak_db, snr)
    metrics.update({
        "mpt_s": round(mpt, 3),
        "task_span_s": round(mpt, 3),
        **stats,
        "intensity_mean_dbfs": round(float(np.mean(db_finite)), 2) if db_finite.size else None,
        "intensity_sd_db": round(float(np.std(db_finite, ddof=1)), 2) if db_finite.size > 1 else None,
        "intensity_slope_db_per_s": round(slope, 3) if slope is not None else None,
    })

    voiced_ratio = float(cleaned.voiced.sum() / max(cleaned.voiced.size, 1))
    notes = []
    if mpt < 5.0:
        notes.append("最长发声时间不足 5 秒，注意是否未尽全力或存在呼吸限制（有心肺疾病者不做此项）。")
    quality = _base_quality(duration_s, clipping_pct, peak_db, voiced_ratio, snr, notes)

    tracks = {
        "time_sec": times,
        "intensity_dbfs": db,
        "f0_hz": cleaned.f0,
        "voiced": cleaned.voiced.astype(int),
        "in_segment": seg_mask.astype(int),
    }
    return AnalysisResult("mpt", "最长发声时间", duration_s, metrics, quality,
                          _reference_flags(metrics, "mpt"), tracks)


# ---------------------------------------------------------------- 入口
ANALYSERS = {
    # 三个持续元音共用 _analyse_vowel，任务键决定名称、指导语与参考带。
    "vowel": partial(_analyse_vowel, task_key="vowel"),
    "vowel_o": partial(_analyse_vowel, task_key="vowel_o"),
    "vowel_i": partial(_analyse_vowel, task_key="vowel_i"),
    "reading": _analyse_reading,
    "ddk": _analyse_ddk,
    "mpt": _analyse_mpt,
}


def analyse_audio(
    audio: AudioData,
    task: str = "reading",
    expected_syllables: Optional[int] = None,
    params: Optional[AnalysisParams] = None,
    session: str = "s1",
    trial: Optional[int] = None,
    recorded_at: Optional[str] = None,
    subject: Optional[dict] = None,
    reading_text_status: str = 'unknown',
) -> AnalysisResult:
    """单段音频的任务分析入口。

    session/trial/subject 只作为重复测量与导出的元数据，不改变任何声学算法。
    """
    if task not in ANALYSERS:
        raise VoiceAnalysisError(f"未知任务：{task}")
    if trial is not None and not 1 <= int(trial) <= 3:
        raise VoiceAnalysisError("试次编号必须为 1–3。")
    params = params or AnalysisParams()
    x, db, times, track, cleaned, noise_floor, speech_level, peak_db, snr = _prepare(
        audio.samples, audio.sample_rate, params
    )
    duration_s = float(len(x) / TARGET_SR)
    clipping = clipping_fraction(x)
    analyser = ANALYSERS[task]
    result = analyser(db, times, track, cleaned, noise_floor, speech_level, peak_db, snr,
                      duration_s, clipping, params, expected_syllables)
    _apply_task_compliance(result)
    result.quality['computable'] = True
    if task == 'reading':
        if reading_text_status not in {'unknown', 'confirmed', 'deviation'}:
            raise VoiceAnalysisError('无效的朗读文本复核状态。')
        result.quality['reading_text_status'] = reading_text_status
        result.quality['reading_rate_eligible'] = bool(result.quality.get('ok') and reading_text_status == 'confirmed')
        result.metrics['reading_rate_eligible'] = result.quality['reading_rate_eligible']
        result.metrics['reading_text_status'] = reading_text_status
    result.source_name = audio.source_name
    result.session = str(session or "s1")
    result.trial = int(trial) if trial is not None else None
    result.recorded_at = recorded_at or datetime.now().isoformat(timespec="seconds")
    result.subject = dict(subject or {})
    _apply_subject_specific_flags(result)
    result.params = {
        "f0_min_hz": params.f0_min_hz,
        "f0_max_hz": params.f0_max_hz,
        "yin_threshold": params.yin_threshold,
        "vad_high_db": params.vad_high_db,
        "vad_low_db": params.vad_low_db,
        "min_pause_sec": params.min_pause_sec,
        "min_speech_sec": params.min_speech_sec,
        "min_peak_distance_sec": params.min_peak_distance_sec,
        "min_peak_prominence_db": params.min_peak_prominence_db,
        "expected_syllables": expected_syllables,
        "target_sr": TARGET_SR,
        "session": result.session,
        "trial": result.trial,
    }
    return result
