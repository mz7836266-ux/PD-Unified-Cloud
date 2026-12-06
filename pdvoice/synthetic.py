"""合成语音：用于自检、界面演示和方法学教学。

合成信号只验证"算法能不能把已知参数测回来"，不代表真实语音，也不含任何
患者数据。界面与导出文件必须明确标注“合成演示”。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import write_wav
from .config import READING_SYLLABLES, TARGET_SR


def _smooth_noise(rng: np.random.Generator, n: int, sr: int, cutoff_hz: float) -> np.ndarray:
    """低通白噪声，保持单位标准差。"""
    width = max(3, int(round(sr / max(cutoff_hz, 0.1))))
    x = rng.normal(size=n)
    kernel = np.ones(width, dtype=np.float64) / width
    y = np.convolve(x, kernel, mode="same")
    if y.size > n:  # 核比信号长时，mode="same" 会返回较长数组，居中裁剪
        offset = (y.size - n) // 2
        y = y[offset:offset + n]
    std = float(np.std(y))
    if std > 1e-9:
        y = y / std
    return y


def _formant_gain(freq: np.ndarray, formants: tuple[tuple[float, float], ...]) -> np.ndarray:
    gain = np.full_like(freq, 0.08, dtype=np.float64)
    for center, bandwidth in formants:
        gain += np.exp(-0.5 * ((freq - center) / max(bandwidth, 1.0)) ** 2)
    return gain


def _scale_rms(x: np.ndarray, target_dbfs: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x * x) + 1e-20))
    target = 10.0 ** (target_dbfs / 20.0)
    if rms <= 1e-12:
        return x
    return x * (target / rms)


def _add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x * x) + 1e-20))
    noise_rms = rms / (10.0 ** (snr_db / 20.0))
    return x + rng.normal(0.0, noise_rms, size=x.size)


def synth_vowel(
    duration_s: float = 5.0,
    f0_hz: float = 120.0,
    sr: int = TARGET_SR,
    target_dbfs: float = -22.0,
    jitter_pct: float = 0.4,
    shimmer_pct: float = 1.5,
    f0_sd_hz: float = 1.0,
    tremor_hz: float = 0.0,
    tremor_depth_pct: float = 0.0,
    snr_db: float = 35.0,
    seed: int = 0,
    formants: tuple[tuple[float, float], ...] = ((700, 110), (1220, 130), (2600, 180)),
) -> np.ndarray:
    """合成持续元音：谐波源 + 共振峰包络 + 抖动/晃动 + 噪声。"""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(duration_s * sr)))
    t = np.arange(n, dtype=np.float64) / sr

    drift = _smooth_noise(rng, n, sr, 2.0) * f0_sd_hz
    jitter = _smooth_noise(rng, n, sr, 45.0) * (jitter_pct / 100.0) * f0_hz
    tremor = np.zeros(n, dtype=np.float64)
    if tremor_hz > 0 and tremor_depth_pct > 0:
        tremor = (tremor_depth_pct / 100.0) * f0_hz * np.sin(2.0 * np.pi * tremor_hz * t)
    f0_track = np.maximum(45.0, f0_hz + drift + jitter + tremor)
    phase = 2.0 * np.pi * np.cumsum(f0_track) / sr

    signal = np.zeros(n, dtype=np.float64)
    max_harmonic = max(1, int((0.45 * sr) // max(f0_hz, 1.0)))
    for k in range(1, max_harmonic + 1):
        freq = k * f0_hz
        if freq >= 0.45 * sr:
            break
        amp = _formant_gain(np.array([freq]), formants)[0] / (k ** 0.9)
        if amp < 0.002:
            continue
        signal += amp * np.sin(k * phase + rng.uniform(0, 2 * np.pi))

    # 幅度抖动（帧级近似）
    shimmer = 1.0 + (shimmer_pct / 100.0) * _smooth_noise(rng, n, sr, 30.0)
    signal *= np.clip(shimmer, 0.2, 2.0)

    # 30 ms 淡入淡出
    fade = max(1, int(0.03 * sr))
    envelope = np.ones(n, dtype=np.float64)
    ramp = np.linspace(0.0, 1.0, fade, endpoint=False)
    envelope[:fade] = ramp
    envelope[-fade:] = ramp[::-1]
    signal *= envelope

    signal = _scale_rms(signal, target_dbfs)
    signal = _add_noise(signal, snr_db, rng)
    peak = float(np.max(np.abs(signal)))
    if peak > 0.99:
        signal *= 0.99 / peak
    return signal.astype(np.float32)


def synth_reading(
    n_syllables: int = READING_SYLLABLES,
    rate_syl_per_s: float = 4.8,
    duration_s: float | None = None,
    sr: int = TARGET_SR,
    target_dbfs: float = -22.0,
    pause_seconds: tuple[float, ...] = (0.45, 0.55),
    pause_positions: tuple[float, ...] = (0.33, 0.68),
    jitter_pct: float = 0.5,
    shimmer_pct: float = 3.0,
    f0_sd_hz: float = 3.0,
    snr_db: float = 30.0,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, float]]:
    """合成"朗读"：按给定速率生成音节爆发，可插入长停顿。

    返回 (音频, 元信息)。元信息里的 span_s 是从第一个音节到最后一个音节结束的
    时间，用于核对朗读速度。
    """
    rng = np.random.default_rng(seed)
    interval = 1.0 / max(rate_syl_per_s, 0.5)
    syllable_dur = min(0.18, interval * 0.65)

    # 计算每个音节的起始时间，遇到指定位置额外插入停顿
    starts = np.zeros(n_syllables, dtype=np.float64)
    extra = 0.0
    for i in range(n_syllables):
        if i > 0:
            extra += interval
            for pos, pause in zip(pause_positions, pause_seconds):
                if abs(i / max(n_syllables - 1, 1) - pos) < 0.5 / max(n_syllables, 1):
                    extra += pause
        starts[i] = extra

    span = float(starts[-1] + syllable_dur)
    duration = duration_s if duration_s is not None else span + 0.4
    n = max(1, int(round(duration * sr)))
    t = np.arange(n, dtype=np.float64) / sr

    carrier = synth_vowel(
        duration_s=duration,
        f0_hz=125.0,
        sr=sr,
        target_dbfs=target_dbfs,
        jitter_pct=jitter_pct,
        shimmer_pct=shimmer_pct,
        f0_sd_hz=f0_sd_hz,
        snr_db=99.0,   # 先在无噪声载波上加包络，再统一加噪
        seed=seed,
    ).astype(np.float64)

    envelope = np.zeros(n, dtype=np.float64)
    attack = max(1, int(0.025 * sr))
    release = max(1, int(0.035 * sr))
    for i, start in enumerate(starts):
        a = int(round(start * sr))
        b = min(n, int(round((start + syllable_dur) * sr)))
        if b - a < 4:
            continue
        local = np.ones(b - a, dtype=np.float64)
        local[:attack] = np.linspace(0.0, 1.0, min(attack, len(local)), endpoint=False)
        local[-release:] = np.linspace(1.0, 0.0, min(release, len(local)), endpoint=False)
        amp = 0.75 + 0.35 * rng.random()
        envelope[a:b] = np.maximum(envelope[a:b], local * amp)

    signal = carrier * envelope
    signal = _scale_rms(signal, target_dbfs)
    signal = _add_noise(signal, snr_db, rng)
    peak = float(np.max(np.abs(signal)))
    if peak > 0.99:
        signal *= 0.99 / peak
    meta = {
        "n_syllables": float(n_syllables),
        "rate_syl_per_s": float(n_syllables / span),
        "span_s": span,
    }
    return signal.astype(np.float32), meta


def synth_ddk(
    n_syllables: int = 45,
    rate_syl_per_s: float = 5.5,
    sr: int = TARGET_SR,
    target_dbfs: float = -20.0,
    snr_db: float = 28.0,
    irregularity_pct: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """合成 /pa-ta-ka/：短促的噪声+谐波爆发，速率已知。

    irregularity_pct 控制音节间期的抖动（%），用于演示节律不规整。
    """
    rng = np.random.default_rng(seed)
    interval = 1.0 / max(rate_syl_per_s, 0.5)
    burst = min(0.12, interval * 0.6)
    lead_in = 0.3
    jitter = rng.normal(0.0, irregularity_pct / 100.0, size=n_syllables)
    intervals = interval * np.clip(1.0 + jitter, 0.4, 1.8)
    starts = lead_in + np.concatenate([[0.0], np.cumsum(intervals[:-1])])
    span = float(starts[-1]) + interval
    n = int(round((span + 0.3) * sr))
    signal = np.zeros(n, dtype=np.float64)

    burst_n = int(burst * sr)
    t_burst = np.arange(burst_n, dtype=np.float64) / sr
    release_n = max(1, int(0.025 * sr))
    vowel_n = burst_n - release_n
    t_vowel = np.arange(vowel_n, dtype=np.float64) / sr
    harmonic = np.zeros(vowel_n, dtype=np.float64)
    for k in range(1, 26):
        freq = k * 140.0
        if freq > 0.45 * sr:
            break
        gain = _formant_gain(np.array([freq]), ((750, 120), (1300, 150), (2500, 200)))[0] / (k ** 0.9)
        harmonic += gain * np.sin(2.0 * np.pi * freq * t_vowel + rng.uniform(0, 2 * np.pi))
    vowel_part = harmonic * np.exp(-t_vowel / 0.06)

    for i in range(n_syllables):
        start = int(round(starts[i] * sr))
        if start + burst_n >= n:
            break
        # 爆破噪声（前 25 ms）+ 元音（余下），包络快速衰减
        plosive_n = max(1, int(0.025 * sr))
        plosive = rng.normal(0.0, 0.5, size=plosive_n) * np.exp(-t_burst[:plosive_n] / 0.012)
        local = np.zeros(burst_n, dtype=np.float64)
        local[:plosive_n] = plosive
        seg = min(vowel_n, burst_n - plosive_n)
        local[plosive_n:plosive_n + seg] = vowel_part[:seg]
        signal[start:start + burst_n] += local * (0.8 + 0.4 * rng.random())
    signal = _scale_rms(signal, target_dbfs)
    signal = _add_noise(signal, snr_db, rng)
    peak = float(np.max(np.abs(signal)))
    if peak > 0.99:
        signal *= 0.99 / peak
    return signal.astype(np.float32)


def make_demo_files(out_dir: str | Path) -> dict[str, Path]:
    """生成一组正常/PD 样合成音频，供 CLI demo 和界面演示使用。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}

    normal_vowel = synth_vowel(duration_s=5.0, f0_hz=125, target_dbfs=-20,
                               jitter_pct=0.4, shimmer_pct=1.5, f0_sd_hz=1.0,
                               snr_db=35, seed=11)
    pd_vowel = synth_vowel(duration_s=5.0, f0_hz=112, target_dbfs=-29,
                           jitter_pct=2.6, shimmer_pct=14.0, f0_sd_hz=4.5,
                           tremor_hz=5.0, tremor_depth_pct=2.5, snr_db=20, seed=12)
    files["normal_vowel"] = write_wav(out / "demo_normal_vowel.wav", normal_vowel, TARGET_SR)
    files["pd_vowel"] = write_wav(out / "demo_pd_vowel.wav", pd_vowel, TARGET_SR)

    normal_reading, _ = synth_reading(n_syllables=READING_SYLLABLES, rate_syl_per_s=4.8,
                                      pause_seconds=(0.45, 0.55), pause_positions=(0.33, 0.68),
                                      jitter_pct=0.5, shimmer_pct=3.0, f0_sd_hz=12.0,
                                      snr_db=30, seed=21)
    pd_reading, _ = synth_reading(n_syllables=READING_SYLLABLES, rate_syl_per_s=3.2,
                                  pause_seconds=(0.9, 1.2, 1.0), pause_positions=(0.25, 0.5, 0.75),
                                  jitter_pct=1.8, shimmer_pct=6.0, f0_sd_hz=2.0,
                                  snr_db=24, seed=22)
    files["normal_reading"] = write_wav(out / "demo_normal_reading.wav", normal_reading, TARGET_SR)
    files["pd_reading"] = write_wav(out / "demo_pd_reading.wav", pd_reading, TARGET_SR)

    normal_ddk = synth_ddk(n_syllables=50, rate_syl_per_s=5.8, snr_db=30, seed=31)
    pd_ddk = synth_ddk(n_syllables=36, rate_syl_per_s=3.8, snr_db=22,
                       irregularity_pct=30.0, seed=32)
    files["normal_ddk"] = write_wav(out / "demo_normal_ddk.wav", normal_ddk, TARGET_SR)
    files["pd_ddk"] = write_wav(out / "demo_pd_ddk.wav", pd_ddk, TARGET_SR)

    normal_mpt = synth_vowel(duration_s=12.0, f0_hz=118, target_dbfs=-22,
                             jitter_pct=0.5, shimmer_pct=2.0, f0_sd_hz=1.2,
                             snr_db=32, seed=41)
    pd_mpt = synth_vowel(duration_s=7.0, f0_hz=108, target_dbfs=-30,
                         jitter_pct=2.2, shimmer_pct=8.0, f0_sd_hz=4.0,
                         snr_db=22, seed=42)
    files["normal_mpt"] = write_wav(out / "demo_normal_mpt.wav", normal_mpt, TARGET_SR)
    files["pd_mpt"] = write_wav(out / "demo_pd_mpt.wav", pd_mpt, TARGET_SR)

    return files
