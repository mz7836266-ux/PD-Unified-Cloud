"""分析片段裁剪：去掉引导语、首尾静音或其他无效片段。

裁剪只作用于内存中的音频（视频会先提取音轨），**不修改、不保存原始上传文件**。
所有时间单位均为秒；返回的 ``AudioData`` 仍保留原文件名，裁剪范围由调用方
写入结果元数据，便于复现。
"""
from __future__ import annotations

import numpy as np

from . import dsp
from .audio import AudioData, AudioError
from .config import FRAME_SEC, HOP_SEC, MIN_PAUSE_SEC, MIN_SPEECH_SEC, TARGET_SR

MIN_TRIM_SEC = 0.20


def _mono_16k(audio: AudioData) -> np.ndarray:
    x = np.asarray(audio.samples, dtype=np.float32).reshape(-1)
    if audio.sample_rate != TARGET_SR:
        x = dsp.resample_fft(x, audio.sample_rate, TARGET_SR)
    return x


def trim_audio(audio: AudioData, start_s: float, end_s: float) -> AudioData:
    """按秒裁剪音频，返回新的 ``AudioData``；原对象不变。"""
    duration = float(audio.duration_s)
    if not np.isfinite(start_s) or not np.isfinite(end_s):
        raise AudioError("裁剪起点/终点必须是有效数字。")
    start = max(0.0, min(float(start_s), duration))
    end = max(0.0, min(float(end_s), duration))
    if end <= start:
        raise AudioError("裁剪终点必须大于起点。")
    if end - start < MIN_TRIM_SEC:
        raise AudioError(
            f"裁剪后片段过短（{end - start:.2f} 秒），请扩大保留范围。"
        )
    sr = int(audio.sample_rate)
    first = int(round(start * sr))
    last = int(round(end * sr))
    if last <= first:
        raise AudioError("裁剪后没有有效采样，请检查起点/终点。")
    samples = np.asarray(audio.samples[first:last], dtype=np.float32).copy()
    return AudioData(samples, sr, audio.source_name)


def auto_silence_bounds(
    audio: AudioData,
    pad_start: float = 0.15,
    pad_end: float = 0.25,
) -> tuple[float, float]:
    """自动去掉首尾静音，但**保留所有语音**（包括引导语）。

    使用与主分析相同的滞回 VAD；找不到语音段时返回整段。
    """
    duration = float(audio.duration_s)
    if duration <= 0:
        return 0.0, 0.0
    x = _mono_16k(audio)
    frame_len = int(round(FRAME_SEC * TARGET_SR))
    hop_len = int(round(HOP_SEC * TARGET_SR))
    frames = dsp.frame_signal(x, frame_len, hop_len)
    db = dsp.rms_db(frames)
    times = dsp.frame_times(frames.shape[0], TARGET_SR, frame_len, hop_len)
    noise_floor = dsp.estimate_noise_floor(db)
    segments = dsp.speech_segments(
        db, times, noise_floor_db=noise_floor,
        min_pause_sec=MIN_PAUSE_SEC, min_speech_sec=MIN_SPEECH_SEC,
    )
    if not segments:
        return 0.0, round(duration, 2)
    start = max(0.0, float(segments[0][0]) - pad_start)
    end = min(duration, float(segments[-1][1]) + pad_end)
    return round(start, 2), round(end, 2)


def longest_voiced_bounds(
    audio: AudioData,
    pad: float = 0.10,
    max_gap_sec: float = 0.10,
) -> tuple[float, float]:
    """定位最长持续发声段，适合去掉元音/MPT 前面的引导语。"""
    duration = float(audio.duration_s)
    if duration <= 0:
        return 0.0, 0.0
    x = _mono_16k(audio)
    track = dsp.f0_yin(
        x, TARGET_SR,
        frame_sec=FRAME_SEC, hop_sec=HOP_SEC,
        fmin=60.0, fmax=400.0,
    )
    cleaned = dsp.clean_f0(track)
    if cleaned.times.size < 2:
        return 0.0, round(duration, 2)
    hop = float(np.median(np.diff(cleaned.times)))
    max_gap = max(1, int(round(max_gap_sec / max(hop, 1e-6))))
    run = dsp.longest_true_run(cleaned.voiced, max_gap_frames=max_gap)
    if run is None:
        return 0.0, round(duration, 2)
    start_index, end_index = run
    start = max(0.0, float(cleaned.times[start_index]) - pad)
    end_index = max(start_index, end_index - 1)
    end = min(duration, float(cleaned.times[end_index]) + pad)
    return round(start, 2), round(end, 2)


def waveform_envelope(
    audio: AudioData,
    points: int = 800,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (时间秒, 峰值包络)，用于界面波形预览。"""
    x = np.abs(np.asarray(audio.samples, dtype=np.float32).reshape(-1))
    if x.size == 0:
        return np.array([]), np.array([])
    count = max(1, min(int(points), x.size))
    edges = np.linspace(0, x.size, count + 1, dtype=np.int64)
    envelope = np.array(
        [
            float(x[a:b].max()) if b > a else 0.0
            for a, b in zip(edges[:-1], edges[1:])
        ],
        dtype=np.float64,
    )
    times = ((edges[:-1] + edges[1:]) / 2.0) / float(audio.sample_rate)
    return times, envelope
