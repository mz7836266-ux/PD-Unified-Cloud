"""轻量语音信号处理：重采样、分帧、强度、YIN 基频、VAD、能量峰。

只依赖 numpy。算法以"可解释、可复现、离线可跑"为目标，不追求替代 Praat。
文档中会明确标注哪些指标是帧级近似，不能与 Praat 的周期级 jitter/shimmer 直接比较。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    F0_MAX_HZ,
    F0_MIN_HZ,
    FRAME_SEC,
    HOP_SEC,
    MIN_PAUSE_SEC,
    MIN_SPEECH_SEC,
    TARGET_SR,
    VAD_REL_HIGH_DB,
    VAD_REL_LOW_DB,
    VOICED_APERIODICITY,
    YIN_THRESHOLD,
)


# ---------------------------------------------------------------- 基础
def resample_fft(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """FFT 频域重采样。降采样时直接截断高频，天然抗混叠。

    对整段录音一次性处理，适合 5–60 秒的语音；边缘振铃可忽略。
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if sr_in == sr_out or x.size == 0:
        return x.astype(np.float32)
    n_in = x.size
    n_out = max(1, int(round(n_in * float(sr_out) / float(sr_in))))
    if n_in < 16 or n_out < 16:
        t_in = np.arange(n_in) / float(sr_in)
        t_out = np.arange(n_out) / float(sr_out)
        return np.interp(t_out, t_in, x).astype(np.float32)

    spectrum = np.fft.rfft(x)
    n_bins = n_out // 2 + 1
    out_spec = np.zeros(n_bins, dtype=np.complex128)
    k = min(spectrum.size, n_bins)
    out_spec[:k] = spectrum[:k]
    # 实数序列的 Nyquist 分量在截断/扩展时保持实数，避免 irfft 产生虚部残差
    if n_out % 2 == 0 and n_bins > 1:
        out_spec[-1] = out_spec[-1].real
    y = np.fft.irfft(out_spec, n_out) * (n_out / n_in)
    return y.astype(np.float32)


def frame_signal(x: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    """把一维信号切成 (n_frames, frame_len)；不足一帧时在末尾补零。"""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    frame_len = int(frame_len)
    hop_len = int(hop_len)
    if frame_len <= 0 or hop_len <= 0:
        raise ValueError("frame_len 和 hop_len 必须为正数。")
    if x.size < frame_len:
        x = np.pad(x, (0, frame_len - x.size))
    n_frames = 1 + (x.size - frame_len) // hop_len
    idx = np.arange(frame_len, dtype=np.int64)[None, :] + \
        hop_len * np.arange(n_frames, dtype=np.int64)[:, None]
    return x[idx]


def frame_times(n_frames: int, sr: int, frame_len: int, hop_len: int) -> np.ndarray:
    """帧中心对应的时间（秒）。"""
    starts = np.arange(n_frames) * hop_len
    return (starts + frame_len / 2.0) / float(sr)


def rms_db(frames: np.ndarray, floor_db: float = -140.0) -> np.ndarray:
    """逐帧 RMS 转 dBFS（满幅正弦为 0 dBFS 附近）。"""
    frames = np.asarray(frames, dtype=np.float64)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-20)
    db = 20.0 * np.log10(np.maximum(rms, 1e-7))
    return np.maximum(db, floor_db)


# ---------------------------------------------------------------- 基频
@dataclass
class F0Track:
    f0: np.ndarray            # Hz，清音/静音为 NaN
    aperiodicity: np.ndarray  # YIN 累积均值归一化差分，越小越周期
    voiced: np.ndarray        # bool
    times: np.ndarray         # 秒


def f0_yin(
    x: np.ndarray,
    sr: int,
    fmin: float = F0_MIN_HZ,
    fmax: float = F0_MAX_HZ,
    frame_sec: float = FRAME_SEC,
    hop_sec: float = HOP_SEC,
    threshold: float = YIN_THRESHOLD,
    voiced_threshold: float = VOICED_APERIODICITY,
) -> F0Track:
    """YIN 基频估计（De Cheveigné & Kawahara, 2002）。

    使用 FFT 计算自相关，再由能量项得到 YIN 的差分函数，复杂度可控。
    返回逐帧 f0、aperiodicity 与浊音标记；清音帧 f0 为 NaN。
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    frame_len = max(8, int(round(frame_sec * sr)))
    hop_len = max(1, int(round(hop_sec * sr)))
    frames = frame_signal(x, frame_len, hop_len)
    n_frames = frames.shape[0]
    times = frame_times(n_frames, sr, frame_len, hop_len)

    f0 = np.full(n_frames, np.nan, dtype=np.float64)
    aper = np.full(n_frames, np.nan, dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=bool)

    tau_min = max(2, int(np.floor(sr / float(fmax))))
    tau_max = min(frame_len - 2, int(np.ceil(sr / float(fmin))))
    if tau_max <= tau_min + 2:
        return F0Track(f0, aper, voiced, times)

    nfft = 1 << (2 * frame_len - 1).bit_length()
    taus = np.arange(1, tau_max + 1, dtype=np.int64)

    for i in range(n_frames):
        frame = frames[i].astype(np.float64)
        frame = frame - frame.mean()
        energy = float(np.dot(frame, frame))
        if energy < 1e-8:
            continue

        spec = np.fft.rfft(frame, nfft)
        acf = np.fft.irfft(spec * np.conj(spec), nfft)[: tau_max + 2]
        # 累积能量，用于 O(1) 计算 YIN 差分函数
        cum = np.cumsum(frame * frame)
        total = cum[-1]
        e_head = cum[frame_len - taus - 1]
        e_tail = total - cum[taus - 1]
        diff = e_head + e_tail - 2.0 * acf[taus]
        diff = np.maximum(diff, 0.0)

        cumulative = np.cumsum(diff)
        cmndf = diff * taus / np.maximum(cumulative, 1e-12)

        lo = tau_min - 1
        hi = tau_max - 1
        search = cmndf[lo: hi + 1]
        below = np.where(search < threshold)[0]
        if below.size:
            j = int(below[0])
            # 从第一个低于阈值的位置继续走向局部极小
            while j + 1 < search.size and search[j + 1] < search[j]:
                j += 1
            tau_idx = lo + j
        else:
            tau_idx = lo + int(np.argmin(search))

        aperiodicity = float(cmndf[tau_idx])
        if not np.isfinite(aperiodicity) or aperiodicity >= voiced_threshold:
            continue

        # 抛物线插值，减小量化误差
        delta = 0.0
        if 0 < tau_idx < cmndf.size - 1:
            y0, y1, y2 = cmndf[tau_idx - 1], cmndf[tau_idx], cmndf[tau_idx + 1]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                delta = float(np.clip(delta, -0.5, 0.5))
        tau_est = float(tau_idx + 1) + delta
        if tau_est <= 0:
            continue

        f0[i] = sr / tau_est
        aper[i] = aperiodicity
        voiced[i] = True

    return F0Track(f0, aper, voiced, times)


def clean_f0(track: F0Track, max_relative_jump: float = 0.35) -> F0Track:
    """去掉明显的倍频/半频错误与孤立跳变，保留正常抖动。

    只删除偏离局部中位数超过 max_relative_jump 的帧（默认 35%），
    不做平滑，以免把 jitter 抹掉。
    """
    f0 = track.f0.copy()
    voiced = track.voiced.copy()
    n = f0.size
    for i in range(n):
        if not voiced[i]:
            continue
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        neighbours = f0[lo:hi][np.isfinite(f0[lo:hi])]
        if neighbours.size < 2:
            continue
        med = float(np.median(neighbours))
        if med <= 0:
            continue
        if abs(f0[i] - med) / med > max_relative_jump:
            f0[i] = np.nan
            voiced[i] = False
    aper = track.aperiodicity.copy()
    aper[~voiced] = np.nan
    return F0Track(f0, aper, voiced, track.times)


# ---------------------------------------------------------------- 语音段/停顿
def estimate_noise_floor(db: np.ndarray) -> float | None:
    """估计噪声底（dBFS）。

    当录音里存在安静段时（p90 - p10 >= 8 dB），第 10 百分位近似噪声底；
    持续发声没有安静段时无法估计，返回 None，调用方不得据此做信噪比质控。
    """
    values = np.asarray(db, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    p10 = float(np.percentile(values, 10))
    p90 = float(np.percentile(values, 90))
    if p90 - p10 < 8.0:
        return None
    return p10


def speech_segments(
    db: np.ndarray,
    times: np.ndarray,
    noise_floor_db: float | None = None,
    rel_high_db: float = VAD_REL_HIGH_DB,
    rel_low_db: float = VAD_REL_LOW_DB,
    min_pause_sec: float = MIN_PAUSE_SEC,
    min_speech_sec: float = MIN_SPEECH_SEC,
) -> list[tuple[float, float]]:
    """基于强度的滞回 VAD，返回合并后的语音段 [(start, end), ...]（秒）。

    滞回：高于 noise+10 dB 进入语音，低于 noise+6 dB 退出，避免在阈值附近抖动。
    短于 min_pause_sec 的间隙并入语音；短于 min_speech_sec 的段丢弃。
    录音内没有安静段（如持续元音）时返回整段。
    """
    db = np.asarray(db, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if db.size == 0 or times.size != db.size:
        return []
    finite = np.isfinite(db)
    if not finite.any():
        return []
    filled = db.copy()
    if not finite.all():
        filled[~finite] = np.nanmedian(db)

    if noise_floor_db is None:
        noise_floor_db = estimate_noise_floor(filled)
    if noise_floor_db is None:
        # 没有安静段：无法切分，整段视为语音
        return [(float(times[0]), float(times[-1]))]
    high = noise_floor_db + rel_high_db
    low = noise_floor_db + rel_low_db

    raw: list[tuple[float, float]] = []
    active = False
    start_t = 0.0
    for i, level in enumerate(filled):
        if not active and level >= high:
            active = True
            start_t = float(times[i])
        elif active and level < low:
            active = False
            raw.append((start_t, float(times[i])))
    if active:
        raw.append((start_t, float(times[-1])))

    # 合并短间隙
    merged: list[tuple[float, float]] = []
    for seg in raw:
        if merged and seg[0] - merged[-1][1] < min_pause_sec:
            merged[-1] = (merged[-1][0], seg[1])
        else:
            merged.append(seg)

    # 去掉过短段
    return [(a, b) for a, b in merged if b - a >= min_speech_sec]


def segments_to_mask(times: np.ndarray, segments: list[tuple[float, float]]) -> np.ndarray:
    times = np.asarray(times, dtype=np.float64)
    mask = np.zeros(times.size, dtype=bool)
    for start, end in segments:
        mask |= (times >= start) & (times <= end)
    return mask


def segments_duration(segments: list[tuple[float, float]]) -> float:
    return float(sum(max(0.0, b - a) for a, b in segments))


def pauses_from_segments(segments: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """语音段之间的停顿；不含首尾静音。"""
    pauses: list[tuple[float, float]] = []
    for (_, end), (start, _) in zip(segments[:-1], segments[1:]):
        if start > end:
            pauses.append((end, start))
    return pauses


# ---------------------------------------------------------------- 能量峰
def detect_energy_peaks(
    db: np.ndarray,
    times: np.ndarray,
    min_distance_sec: float = 0.08,
    min_prominence_db: float = 2.0,
    threshold_db: float | None = None,
    prominence_window_sec: float = 0.06,
) -> np.ndarray:
    """检测强度包络峰，返回帧索引。

    用于 /pa-ta-ka/ 的音节爆发与自由言语的音节核估计。先平滑，再找局部极大，
    用邻域谷值计算突出度，最后按最小间距贪心去重。
    """
    db = np.asarray(db, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    n = db.size
    if n < 3:
        return np.array([], dtype=int)
    filled = db.copy()
    if not np.isfinite(filled).all():
        filled[~np.isfinite(filled)] = np.nanmedian(filled)

    # 3 点滑动平均，压掉单帧毛刺
    kernel = np.ones(3, dtype=np.float64) / 3.0
    smooth = np.convolve(filled, kernel, mode="same")
    smooth[:1] = filled[:1]
    smooth[-1:] = filled[-1:]

    if threshold_db is None:
        noise = estimate_noise_floor(filled)
        threshold_db = (
            max(noise + 8.0, float(np.percentile(filled, 35)))
            if noise is not None
            else float(np.percentile(filled, 35))
        )

    hop = float(np.median(np.diff(times))) if n > 1 else HOP_SEC
    w = max(2, int(round(prominence_window_sec / max(hop, 1e-6))))
    min_frames = max(1, int(round(min_distance_sec / max(hop, 1e-6))))

    candidates: list[tuple[int, float]] = []
    for i in range(1, n - 1):
        if smooth[i] < threshold_db:
            continue
        if not (smooth[i] > smooth[i - 1] and smooth[i] >= smooth[i + 1]):
            continue
        lo = max(0, i - w)
        hi = min(n, i + w + 1)
        prominence = smooth[i] - float(np.min(smooth[lo:hi]))
        if prominence >= min_prominence_db:
            candidates.append((i, float(smooth[i])))

    # 按能量从高到低贪心保留，确保最小间距
    kept: list[int] = []
    for idx, _ in sorted(candidates, key=lambda item: item[1], reverse=True):
        if all(abs(idx - other) >= min_frames for other in kept):
            kept.append(idx)
    return np.array(sorted(kept), dtype=int)


# ---------------------------------------------------------------- 统计
def f0_stats(f0: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """基频统计（Hz、半音）。mask 为参与统计的帧。"""
    f0 = np.asarray(f0, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(f0) & (f0 > 0)
    values = f0[mask]
    if values.size < 3:
        return {}
    median = float(np.median(values))
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    p5, p95 = np.percentile(values, [5, 95])
    semitone = 12.0 * np.log2(values / median)
    out = {
        "f0_mean_hz": mean,
        "f0_median_hz": median,
        "f0_sd_hz": sd,
        "f0_cv_pct": 100.0 * sd / median if median > 0 else float("nan"),
        "f0_p5_hz": float(p5),
        "f0_p95_hz": float(p95),
        "f0_range_st": 12.0 * np.log2(float(p95) / float(p5)) if p5 > 0 else float("nan"),
        "f0_sd_st": float(np.std(semitone, ddof=1)),
    }
    return out


def tremor_index(
    f0: np.ndarray,
    times: np.ndarray,
    mask: np.ndarray,
    band_low: float = 3.0,
    band_high: float = 8.0,
) -> float:
    """3–8 Hz 音调调制指数：F0 轮廓在该频带的功率 / 0.5–12 Hz 总功率。

    仅对持续元音有意义；结果受帧长和抖动影响，标为探索性指标。
    """
    f0 = np.asarray(f0, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(f0) & (f0>0) & np.isfinite(times)
    if mask.sum() < 20:
        return float("nan")
    idx = np.where(mask)[0]
    # 取最长连续段，避免把多次发声之间的跳变当成调制
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    run = max(runs, key=len)
    if run.size < 20:
        return float("nan")
    values = f0[run]
    t = times[run]
    if t[-1]-t[0]<2.0:
        return float("nan")
    # 半音化并去线性趋势
    values = 12.0 * np.log2(values / np.median(values))
    coeffs = np.polyfit(t - t[0], values, 1)
    values = values - np.polyval(coeffs, t - t[0])
    n = values.size
    dt = float(np.median(np.diff(t))) if n > 1 else HOP_SEC
    if dt <= 0 or not np.allclose(np.diff(t), dt, rtol=.02, atol=1e-6):
        return float("nan")
    window = np.hanning(n)
    spectrum = np.fft.rfft(values * window)
    power = np.abs(spectrum) ** 2
    freqs = np.fft.rfftfreq(n, d=dt)
    total = float(np.sum(power[(freqs >= 0.5) & (freqs <= 12.0)]))
    band = float(np.sum(power[(freqs >= band_low) & (freqs <= band_high)]))
    if total <= 1e-12:
        return float("nan")
    return band / total


def longest_true_run(mask: np.ndarray, max_gap_frames: int = 5) -> tuple[int, int] | None:
    """最长连续 True 段；允许合并不超过 max_gap_frames 的短缺口。

    返回 [start, end) 的索引；没有 True 时返回 None。
    """
    mask = np.asarray(mask, dtype=bool).copy()
    if not mask.any():
        return None
    if max_gap_frames > 0:
        # 填短缺口
        idx = np.where(mask)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= max_gap_frames + 1:
                mask[a:b] = True
    # 找连续段
    padded = np.concatenate([[False], mask, [False]])
    changes = np.diff(padded.astype(np.int8))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    best = max(zip(starts, ends), key=lambda se: se[1] - se[0])
    return int(best[0]), int(best[1])


def local_perturbation(values: np.ndarray, valid: np.ndarray, max_gap_frames: int = 2) -> float:
    """相邻有效帧的相对差均值（%）。用于 jitter/shimmer 的帧级近似。"""
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(values) & (values > 0)
    if valid.sum() < 3:
        return float("nan")
    idx = np.where(valid)[0]
    diffs = []
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a <= max_gap_frames + 1:
            diffs.append(abs(values[b] - values[a]))
    if not diffs:
        return float("nan")
    mean_value = float(np.mean(values[idx]))
    return 100.0 * float(np.mean(diffs)) / mean_value if mean_value > 0 else float("nan")


def semitone_values(f0: np.ndarray, reference: float | None = None) -> np.ndarray:
    f0 = np.asarray(f0, dtype=np.float64)
    if reference is None:
        finite = f0[np.isfinite(f0) & (f0 > 0)]
        reference = float(np.median(finite)) if finite.size else 1.0
    return 12.0 * np.log2(f0 / reference)
