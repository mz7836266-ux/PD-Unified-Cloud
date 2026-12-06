"""PD Blink Lab V0.2.2 core.

Computer-vision measurement prototype for spontaneous eyelid movement.
It is NOT a Parkinson's disease diagnostic model.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "face_landmarker.task"
LEFT_EYE_IDX = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_IDX = (362, 385, 387, 263, 373, 380)

EVENT_COLUMNS = [
    "event_number", "start_sec", "end_sec", "duration_sec", "event_class",
    "peak_closure_mean", "peak_closure_left", "peak_closure_right",
    "peak_bilateral_closure", "peak_prominence", "min_ear_left", "min_ear_right", "frame_count",
    "burst_id", "burst_event_index", "burst_event_count", "burst_start_sec", "burst_end_sec",
    "segmentation_method", "single_frame_candidate", "counted_for_rate", "review_required",
    "review_reasons", "manual_label",
]


class VideoAnalysisError(RuntimeError):
    """Raised when a video cannot be analysed."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_face_model(model_path: Path = MODEL_PATH) -> Path:
    """Download the official MediaPipe Face Landmarker model when needed."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path
    temp_path = model_path.with_suffix(".download")
    try:
        request = urllib.request.Request(
            MODEL_URL, headers={"User-Agent": "PD-Blink-Lab-Research-Prototype/0.2"}
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            with temp_path.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
        if temp_path.stat().st_size < 1_000_000:
            raise VideoAnalysisError("MediaPipe模型下载不完整，请检查网络后重试。")
        temp_path.replace(model_path)
        return model_path
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        if isinstance(exc, VideoAnalysisError):
            raise
        raise VideoAnalysisError(
            "无法下载MediaPipe模型。请检查网络，或将官方face_landmarker.task文件放入"
            f"{MODEL_DIR}。模型地址：{MODEL_URL}"
        ) from exc


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def calculate_ear(landmarks, indices, width: int, height: int) -> float:
    points = [
        np.array([landmarks[i].x * width, landmarks[i].y * height], dtype=np.float64)
        for i in indices
    ]
    vertical_1 = _distance(points[1], points[5])
    vertical_2 = _distance(points[2], points[4])
    horizontal = _distance(points[0], points[3])
    if horizontal <= 1e-8:
        return float("nan")
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def _rolling_baseline(
    values: np.ndarray, fps: float, quantile: float = 0.85, window_sec: float = 5.0
) -> np.ndarray:
    """Estimate local open-eye EAR using a rolling upper quantile.

    The upper quantile is a technical baseline estimate, not a clinical reference.
    Missing face frames stay missing in the signal; only the baseline is filled
    with a robust video-level fallback.
    """
    series = pd.Series(np.asarray(values, dtype=float))
    valid = series[np.isfinite(series)]
    if valid.empty:
        return np.full(len(series), np.nan, dtype=float)
    global_base = float(valid.quantile(quantile))
    window = max(5, int(round(fps * window_sec)))
    min_periods = max(3, int(round(fps * 0.5)))
    rolling = series.rolling(window=window, center=True, min_periods=min_periods).quantile(quantile)
    baseline = rolling.fillna(global_base).to_numpy(dtype=float)
    baseline[~np.isfinite(baseline)] = global_base
    return np.maximum(baseline, 0.05)


def _median_smooth(values: np.ndarray, window: int = 3) -> np.ndarray:
    """Median smooth finite values without interpolating across missing frames."""
    values = np.asarray(values, dtype=float)
    if window <= 1:
        return values.copy()
    out = np.full(values.shape, np.nan, dtype=float)
    radius = window // 2
    for i in range(len(values)):
        # Preserve an invalid centre frame as a visible tracking gap; never use
        # neighbouring values to paint over a missing face-detection frame.
        if not np.isfinite(values[i]):
            continue
        local = values[max(0, i - radius): min(len(values), i + radius + 1)]
        local = local[np.isfinite(local)]
        if local.size:
            out[i] = float(np.median(local))
    return out


def _add_ear_features(
    frame_df: pd.DataFrame,
    fps: float,
    baseline_quantile: float,
    baseline_window_sec: float,
) -> pd.DataFrame:
    out = frame_df.copy()
    left = out["left_ear"].to_numpy(dtype=float)
    right = out["right_ear"].to_numpy(dtype=float)
    base_left = _rolling_baseline(left, fps, baseline_quantile, baseline_window_sec)
    base_right = _rolling_baseline(right, fps, baseline_quantile, baseline_window_sec)
    # Positive values indicate a reduction from the estimated open-eye baseline.
    close_left = np.clip(1.0 - left / base_left, 0.0, 1.0)
    close_right = np.clip(1.0 - right / base_right, 0.0, 1.0)
    close_mean = (close_left + close_right) / 2.0
    smooth_left = _median_smooth(close_left, 3)
    smooth_right = _median_smooth(close_right, 3)
    smooth_mean = (smooth_left + smooth_right) / 2.0

    out["baseline_left_ear"] = base_left
    out["baseline_right_ear"] = base_right
    out["left_closure_fraction"] = close_left
    out["right_closure_fraction"] = close_right
    out["mean_closure_fraction"] = close_mean
    out["smoothed_left_closure"] = smooth_left
    out["smoothed_right_closure"] = smooth_right
    out["smoothed_mean_closure"] = smooth_mean
    out["baseline_quantile"] = float(baseline_quantile)
    return out


def _local_peaks_with_prominence(
    values: np.ndarray,
    min_prominence: float,
    min_distance_frames: int,
    min_peak_height: float,
) -> list[tuple[int, float, float]]:
    """Return (index, peak height, prominence) using a NumPy-only peak finder.

    Flat-topped maxima are represented by their centre frame. Prominence is
    estimated by walking left/right until a higher peak or a missing sample.
    This deliberately avoids a SciPy dependency in the Windows prototype.
    """
    x = np.asarray(values, dtype=float)
    raw_peaks: list[int] = []
    i = 1
    while i < len(x) - 1:
        if not np.isfinite(x[i]):
            i += 1
            continue
        plateau_end = i
        while (
            plateau_end + 1 < len(x)
            and np.isfinite(x[plateau_end + 1])
            and abs(x[plateau_end + 1] - x[i]) <= 1e-9
        ):
            plateau_end += 1
        left_ok = np.isfinite(x[i - 1]) and x[i] > x[i - 1]
        right_ok = (
            plateau_end + 1 < len(x)
            and np.isfinite(x[plateau_end + 1])
            and x[plateau_end] > x[plateau_end + 1]
        )
        if left_ok and right_ok:
            raw_peaks.append((i + plateau_end) // 2)
        i = plateau_end + 1

    candidates: list[tuple[int, float, float]] = []
    for peak_idx in raw_peaks:
        peak_value = float(x[peak_idx])
        if peak_value < min_peak_height:
            continue
        left_min = peak_value
        j = peak_idx - 1
        while j >= 0 and np.isfinite(x[j]):
            if x[j] > peak_value:
                break
            left_min = min(left_min, float(x[j]))
            j -= 1
        right_min = peak_value
        j = peak_idx + 1
        while j < len(x) and np.isfinite(x[j]):
            if x[j] > peak_value:
                break
            right_min = min(right_min, float(x[j]))
            j += 1
        prominence = peak_value - max(left_min, right_min)
        if prominence >= min_prominence:
            candidates.append((peak_idx, peak_value, float(prominence)))

    # Non-maximum suppression: when two local peaks are too close, retain the
    # stronger one. Peaks far enough apart remain separate blink candidates.
    selected: list[tuple[int, float, float]] = []
    for candidate in sorted(candidates, key=lambda item: item[1], reverse=True):
        if all(abs(candidate[0] - kept[0]) >= max(1, min_distance_frames) for kept in selected):
            selected.append(candidate)
    return sorted(selected, key=lambda item: item[0])


def _split_candidate_bursts(
    events: list[dict],
    times: np.ndarray,
    signal: np.ndarray,
    left_signal: np.ndarray,
    right_signal: np.ndarray,
    left_ear: np.ndarray,
    right_ear: np.ndarray,
    face: np.ndarray,
    fps: float,
    partial_enter_threshold: float,
    release_threshold: float,
    complete_mean_threshold: float,
    complete_each_eye_threshold: float,
    min_duration_sec: float,
    max_duration_sec: float,
    release_frames: int,
    face_gap_review_sec: float,
    asymmetry_review_threshold: float,
    burst_merge_gap_sec: float = 0.45,
    burst_peak_prominence: float = 0.18,
    burst_peak_min_distance_sec: float = 0.18,
) -> list[dict]:
    """Split a prolonged, closely spaced candidate cluster into blink peaks.

    A cluster is only re-segmented when existing events are close together and
    at least one member was prolonged/flagged. Two prominent closure peaks must
    be separated by a brief reopening valley. Each split member is retained as
    an event; a member ending at face-tracking loss is flagged and not counted.
    """
    if len(events) < 2:
        return events

    groups: list[list[dict]] = []
    current: list[dict] = [events[0]]
    for event in events[1:]:
        gap = float(event["start_sec"]) - float(current[-1]["end_sec"])
        if gap <= burst_merge_gap_sec:
            current.append(event)
        else:
            groups.append(current)
            current = [event]
    groups.append(current)

    output: list[dict] = []
    burst_number = 0
    for group in groups:
        group_span = float(group[-1]["end_sec"]) - float(group[0]["start_sec"])
        has_prolonged_or_flagged = any(
            float(item["duration_sec"]) > max_duration_sec
            or not bool(item["counted_for_rate"])
            or str(item["event_class"]) == "持续闭合/异常候选"
            for item in group
        )
        if len(group) < 2 or not has_prolonged_or_flagged:
            output.extend(group)
            continue

        # Event timestamps are rounded for CSV/reporting. Expand by a small
        # fraction of a frame so searchsorted does not skip the boundary frame.
        start_idx = int(np.searchsorted(times, float(group[0]["start_sec"]) - 1e-4, side="left"))
        end_idx = int(np.searchsorted(times, float(group[-1]["end_sec"]) + 1e-4, side="right") - 1)
        start_idx = max(0, min(start_idx, len(times) - 1))
        end_idx = max(start_idx, min(end_idx, len(times) - 1))
        local_signal = signal[start_idx:end_idx + 1]
        peaks = _local_peaks_with_prominence(
            local_signal,
            min_prominence=burst_peak_prominence,
            min_distance_frames=max(1, int(round(burst_peak_min_distance_sec * fps))),
            min_peak_height=max(0.30, partial_enter_threshold + 0.10),
        )
        if len(peaks) < 2:
            output.extend(group)
            continue

        # Only split when the signal between adjacent peaks shows a meaningful
        # reopening. A low but brief valley is sufficient; full return to baseline
        # is NOT required, matching the user's confirmed incomplete recovery.
        split_pairs: list[tuple[int, int]] = []
        for first, second in zip(peaks[:-1], peaks[1:]):
            p1, v1, _ = first
            p2, v2, _ = second
            valley = float(np.nanmin(local_signal[p1:p2 + 1]))
            lower_peak = min(v1, v2)
            if valley <= max(release_threshold + 0.03, lower_peak * 0.35):
                split_pairs.append((p1, p2))
        if not split_pairs:
            output.extend(group)
            continue

        # Keep only peaks participating in at least one qualifying split. This
        # prevents a small shoulder on one long closure from becoming a new blink.
        split_peak_indices = sorted({idx for pair in split_pairs for idx in pair})
        burst_number += 1
        burst_start_sec = float(group[0]["start_sec"])
        burst_end_sec = float(group[-1]["end_sec"])
        burst_id = f"B{burst_number:03d}"
        new_members: list[dict] = []

        for member_no, (relative_peak, peak_value, prominence) in enumerate(
            [peak for peak in peaks if peak[0] in split_peak_indices], start=1
        ):
            peak_idx = start_idx + relative_peak
            # Use a fraction-of-prominence onset contour to avoid including slow
            # camera/pose drift that precedes the sharp eyelid closure.
            onset_level = max(partial_enter_threshold, peak_value - 0.75 * prominence)
            member_start = peak_idx
            while member_start > start_idx:
                prev = member_start - 1
                if not face[prev] or not np.isfinite(signal[prev]) or signal[prev] < onset_level:
                    break
                member_start = prev

            member_end = peak_idx
            below_release = 0
            truncated = False
            last_active = peak_idx
            j = peak_idx + 1
            while j <= end_idx:
                if not face[j] or not np.isfinite(signal[j]):
                    truncated = True
                    break
                if signal[j] < release_threshold:
                    below_release += 1
                    if below_release >= max(1, release_frames):
                        break
                else:
                    below_release = 0
                    last_active = j
                j += 1
            if j > end_idx and below_release < max(1, release_frames):
                # The candidate ended at the boundary of the original group;
                # check whether a later face gap is close enough to censor it.
                truncated = True
            member_end = max(peak_idx, last_active)
            sl = slice(member_start, member_end + 1)
            lvals = left_signal[sl]
            rvals = right_signal[sl]
            mvals = signal[sl]
            finite_l = lvals[np.isfinite(lvals)]
            finite_r = rvals[np.isfinite(rvals)]
            finite_m = mvals[np.isfinite(mvals)]
            peak_left = float(np.max(finite_l)) if finite_l.size else float("nan")
            peak_right = float(np.max(finite_r)) if finite_r.size else float("nan")
            peak_mean = float(np.max(finite_m)) if finite_m.size else float("nan")
            bilateral = np.minimum(lvals, rvals)
            bilateral = bilateral[np.isfinite(bilateral)]
            peak_bilateral = float(np.max(bilateral)) if bilateral.size else float("nan")
            min_left = float(np.nanmin(left_ear[sl])) if np.isfinite(left_ear[sl]).any() else float("nan")
            min_right = float(np.nanmin(right_ear[sl])) if np.isfinite(right_ear[sl]).any() else float("nan")
            frame_count = int(member_end - member_start + 1)
            duration = float(times[member_end] - times[member_start])
            reasons = ["连续瞬目簇分割结果，需人工确认事件边界"]
            if truncated:
                reasons.append("末次闭合后未观察到完整恢复，或邻近人脸追踪丢失；事件边界不完整")
            if duration > max_duration_sec:
                reasons.append("分割后持续时间仍超过普通瞬目上限")
            if np.isfinite(peak_left) and np.isfinite(peak_right):
                if abs(peak_left - peak_right) > asymmetry_review_threshold:
                    reasons.append("双眼闭合幅度差异较大")
            left_gap_idx = max(0, member_start - int(round(face_gap_review_sec * fps)))
            right_gap_idx = min(len(face), member_end + 1 + int(round(face_gap_review_sec * fps)))
            if not face[left_gap_idx:right_gap_idx].all():
                if not truncated:
                    reasons.append("事件前后0.5秒内存在人脸/关键点追踪失败")
                truncated = True
            if truncated and not any("末次闭合" in reason for reason in reasons):
                reasons.append("事件前后邻近人脸/关键点追踪失败，需复核")

            if peak_mean >= complete_mean_threshold and peak_bilateral >= complete_each_eye_threshold:
                event_class = "完整瞬目候选"
            else:
                event_class = "部分瞬目候选"
            counted = duration >= min_duration_sec and not truncated and duration <= max_duration_sec
            new_members.append({
                "event_number": 0,
                "start_sec": round(float(times[member_start]), 4),
                "end_sec": round(float(times[member_end]), 4),
                "duration_sec": round(
                    round(float(times[member_end]), 4) - round(float(times[member_start]), 4),
                    4,
                ),
                "event_class": event_class,
                "peak_closure_mean": round(peak_mean, 4) if np.isfinite(peak_mean) else np.nan,
                "peak_closure_left": round(peak_left, 4) if np.isfinite(peak_left) else np.nan,
                "peak_closure_right": round(peak_right, 4) if np.isfinite(peak_right) else np.nan,
                "peak_bilateral_closure": round(peak_bilateral, 4) if np.isfinite(peak_bilateral) else np.nan,
                "peak_prominence": round(float(prominence), 4),
                "min_ear_left": round(min_left, 5) if np.isfinite(min_left) else np.nan,
                "min_ear_right": round(min_right, 5) if np.isfinite(min_right) else np.nan,
                "frame_count": frame_count,
                "burst_id": burst_id,
                "burst_event_index": member_no,
                "burst_event_count": len(split_peak_indices),
                "burst_start_sec": round(burst_start_sec, 4),
                "burst_end_sec": round(burst_end_sec, 4),
                "segmentation_method": "连续瞬目簇-峰值突出度分割",
                "single_frame_candidate": bool(frame_count <= 1),
                "counted_for_rate": bool(counted),
                "review_required": True,
                "review_reasons": "；".join(dict.fromkeys(reasons)),
                "manual_label": "未复核",
            })
        if len(new_members) >= 2:
            output.extend(new_members)
        else:
            output.extend(group)

    output.sort(key=lambda item: (float(item["start_sec"]), float(item["end_sec"])))
    for idx, event in enumerate(output, start=1):
        event["event_number"] = idx
    return output


def _peak_neighbours(x: np.ndarray, k: int, release: float) -> tuple[int, int, float, float]:
    """从峰值 k 向两侧走到最近谷底（或回到 release 以下），返回左右边界与谷值。"""
    n = len(x)
    li, lm = k, float(x[k])
    j = k - 1
    while j >= 0 and np.isfinite(x[j]) and x[j] <= x[k]:
        if x[j] <= lm:
            lm, li = float(x[j]), j
        if x[j] < release or j == 0 or (np.isfinite(x[j - 1]) and x[j - 1] > x[j]):
            break
        j -= 1

    ri, rm = k, float(x[k])
    j = k + 1
    while j < n and np.isfinite(x[j]) and x[j] <= x[k]:
        if x[j] <= rm:
            rm, ri = float(x[j]), j
        if x[j] < release or j == n - 1 or (np.isfinite(x[j + 1]) and x[j + 1] > x[j]):
            break
        j += 1
    return li, ri, lm, rm


def _prominence(x: np.ndarray, k: int, release: float) -> float:
    """标准突出度：向两侧走到更高的峰、或回到释放阈值以下，取沿途最低点。

    不能"遇到第一个局部极小就停"——真实瞬目峰后常有一个几十毫秒的肩部，
    会把突出度算成接近 0，导致整个峰被丢弃。
    """
    n = len(x)
    peak = float(x[k])

    left_min = peak
    j = k - 1
    while j >= 0 and np.isfinite(x[j]):
        if x[j] > peak:
            break
        if x[j] < left_min:
            left_min = float(x[j])
        if x[j] < release:
            break
        j -= 1

    right_min = peak
    j = k + 1
    while j < n and np.isfinite(x[j]):
        if x[j] > peak:
            break
        if x[j] < right_min:
            right_min = float(x[j])
        if x[j] < release:
            break
        j += 1

    if left_min >= peak and right_min < peak:
        return float(peak - right_min)
    if right_min >= peak and left_min < peak:
        return float(peak - left_min)
    return float(peak - max(left_min, right_min))


def _find_closure_peaks(
    x: np.ndarray,
    min_height: float,
    min_prominence: float,
    min_distance: int,
    release_threshold: float,
) -> list[tuple[int, float, float]]:
    """返回 [(峰值帧, 峰值, 突出度)]，已做峰间距非极大值抑制。"""
    n = len(x)
    cand: list[int] = []
    i = 1
    while i < n - 1:
        if not np.isfinite(x[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and np.isfinite(x[j + 1]) and abs(x[j + 1] - x[i]) < 1e-9:
            j += 1
        left_ok = np.isfinite(x[i - 1]) and x[i] > x[i - 1]
        right_ok = j + 1 < n and np.isfinite(x[j + 1]) and x[j] > x[j + 1]
        if left_ok and right_ok:
            cand.append((i + j) // 2)
        i = j + 1

    # A recording can begin or end while the eyelids are already closed. Those
    # events have no complete local maximum, so add boundary plateaus explicitly
    # and keep them censored rather than silently dropping them.
    n = len(x)
    if n:
        start = 0
        while start < n and not np.isfinite(x[start]):
            start += 1
        if start < n - 1:
            plateau_end = start
            while (
                plateau_end + 1 < n
                and np.isfinite(x[plateau_end + 1])
                and abs(x[plateau_end + 1] - x[start]) <= 1e-9
            ):
                plateau_end += 1
            if (
                plateau_end < n - 1
                and np.isfinite(x[plateau_end + 1])
                and x[plateau_end] > x[plateau_end + 1]
            ):
                cand.append((start + plateau_end) // 2)

        end = n - 1
        while end >= 0 and not np.isfinite(x[end]):
            end -= 1
        if end > 0:
            plateau_start = end
            while (
                plateau_start - 1 >= 0
                and np.isfinite(x[plateau_start - 1])
                and abs(x[plateau_start - 1] - x[end]) <= 1e-9
            ):
                plateau_start -= 1
            if (
                plateau_start > 0
                and np.isfinite(x[plateau_start - 1])
                and x[plateau_start - 1] < x[plateau_start]
            ):
                cand.append((plateau_start + end) // 2)

    cand = sorted(set(cand))
    found: list[tuple[int, float, float]] = []
    for k in cand:
        if x[k] < min_height:
            continue
        prominence = _prominence(x, k, release=release_threshold)
        if prominence < min_prominence:
            continue
        found.append((k, float(x[k]), prominence))

    kept: list[tuple[int, float, float]] = []
    for item in sorted(found, key=lambda v: -v[1]):
        if all(abs(item[0] - k[0]) >= max(1, min_distance) for k in kept):
            kept.append(item)
    return sorted(kept, key=lambda v: v[0])


def _annotate_peak_bursts(events: list[dict], merge_gap_sec: float = 0.45) -> list[dict]:
    """Group close peak-detected events without changing their individual counts."""
    if len(events) < 2:
        return events

    output = list(events)
    groups: list[list[dict]] = []
    current: list[dict] = []
    for event in sorted(output, key=lambda item: float(item["start_sec"])):
        if not current:
            current = [event]
            continue
        gap = float(event["start_sec"]) - float(current[-1]["end_sec"])
        if gap <= merge_gap_sec:
            current.append(event)
        else:
            groups.append(current)
            current = [event]
    if current:
        groups.append(current)

    burst_number = 0
    for group in groups:
        if len(group) < 2:
            continue
        burst_number += 1
        burst_id = f"B{burst_number:03d}"
        burst_start = min(float(item["start_sec"]) for item in group)
        burst_end = max(float(item["end_sec"]) for item in group)
        for index, event in enumerate(group, start=1):
            event["burst_id"] = burst_id
            event["burst_event_index"] = index
            event["burst_event_count"] = len(group)
            event["burst_start_sec"] = round(burst_start, 4)
            event["burst_end_sec"] = round(burst_end, 4)
            event["review_required"] = True
            reasons = [item for item in str(event["review_reasons"]).split("；") if item]
            reasons.append("连续瞬目簇成员，需人工确认事件边界和次数")
            event["review_reasons"] = "；".join(dict.fromkeys(reasons))
    return output


def _apply_event_complete_mode(
    events: list[dict],
    complete_mode: str,
    complete_relative_ratio: float,
    complete_each_eye_threshold: float,
) -> list[dict]:
    candidate_classes = {"完整瞬目候选", "部分瞬目候选"}
    if not events or complete_mode == "absolute":
        return events
    max_peak = max(
        (
            float(event["peak_closure_mean"])
            for event in events
            if event["event_class"] in candidate_classes
            and np.isfinite(event["peak_closure_mean"])
        ),
        default=0.0,
    )
    rel_cut = max(0.12, complete_relative_ratio * max_peak)
    for event in events:
        if event["event_class"] not in candidate_classes:
            continue
        reasons = [item for item in str(event["review_reasons"]).split("；") if item]
        if complete_mode == "cycle":
            target = "完整瞬目候选" if event["counted_for_rate"] else "部分瞬目候选"
        else:
            target = (
                "完整瞬目候选"
                if float(event["peak_closure_mean"]) >= rel_cut
                else "部分瞬目候选"
            )
        bilateral = float(event.get("peak_bilateral_closure", np.nan))
        if (
            target == "完整瞬目候选"
            and not (np.isfinite(bilateral) and bilateral >= complete_each_eye_threshold)
        ):
            target = "部分瞬目候选"
            reasons.append("双眼同时闭合幅度未达完整瞬目标准")
        event["event_class"] = target
        event["review_reasons"] = "；".join(dict.fromkeys(reasons))
        event["review_required"] = bool(reasons)
    return events


def detect_blink_events_peak(
    frame_df: pd.DataFrame,
    fps: float,
    peak_min_height: float = 0.12,
    peak_min_prominence: float = 0.06,
    release_threshold: float = 0.10,
    partial_enter_threshold: float = 0.20,
    single_frame_peak_threshold: float = 0.32,
    complete_mode: str = "absolute",
    complete_relative_ratio: float = 0.50,
    complete_mean_threshold: float = 0.50,
    complete_each_eye_threshold: float = 0.35,
    min_duration_sec: float = 0.05,
    max_duration_sec: float = 1.20,
    min_sharpness: float = 0.20,
    min_rise: float = 0.0,
    min_peak_distance_sec: float = 0.12,
    face_gap_review_sec: float = 0.50,
    asymmetry_review_threshold: float = 0.25,
) -> pd.DataFrame:
    """以局部峰值和突出度分割瞬目事件。

    与阈值状态机的差别：
      - 事件边界取两侧谷底，不要求信号回到固定释放阈值，因此"持续浅闭眼"
        背景上的多个小峰可以被拆成多个事件，而不是粘成一个长事件被丢弃；
      - 进入条件是突出度而非绝对幅度，浅瞬目（峰值 0.12–0.19）也能进入；
      - 单帧噪声经中值滤波后突出度不足，会被自然滤除。

    所有阈值仍是工程参数，需人工标注验证。
    """
    t = frame_df["time_sec"].to_numpy(dtype=float)
    s = frame_df["smoothed_mean_closure"].to_numpy(dtype=float).copy()
    left = frame_df["smoothed_left_closure"].to_numpy(dtype=float).copy()
    right = frame_df["smoothed_right_closure"].to_numpy(dtype=float).copy()
    raw_mean = frame_df["mean_closure_fraction"].to_numpy(dtype=float)
    raw_left = frame_df["left_closure_fraction"].to_numpy(dtype=float)
    raw_right = frame_df["right_closure_fraction"].to_numpy(dtype=float)
    single_frame_support = (
        (raw_mean >= single_frame_peak_threshold)
        & (raw_left >= partial_enter_threshold)
        & (raw_right >= partial_enter_threshold)
    )
    # The three-frame median can erase a genuine one-frame blink. Restore those
    # samples as review-only candidates, including their per-eye evidence.
    s[single_frame_support] = np.maximum(s[single_frame_support], raw_mean[single_frame_support])
    left[single_frame_support] = np.maximum(left[single_frame_support], raw_left[single_frame_support])
    right[single_frame_support] = np.maximum(right[single_frame_support], raw_right[single_frame_support])
    face = frame_df["face_detected"].astype(bool).to_numpy()
    n = len(frame_df)

    peaks = _find_closure_peaks(
        s,
        min_height=peak_min_height,
        min_prominence=peak_min_prominence,
        min_distance=max(1, int(round(min_peak_distance_sec * fps))),
        release_threshold=release_threshold,
    )
    max_peak = max((p[1] for p in peaks), default=0.0)

    rows: list[dict] = []
    for k, peak_value, prominence in peaks:
        li, ri, _, _ = _peak_neighbours(s, k, release=release_threshold)
        frame_count = int(ri - li + 1)
        duration = float(t[ri] - t[li])

        truncated = (li == 0) or (ri == n - 1)

        # 锐度 = 突出度 / 半高宽。眼睑漂移是慢的，锐度低；真实瞬目锐度高。
        half_level = peak_value - 0.5 * prominence
        seg = s[li:ri + 1]
        kk = k - li
        lo_i = kk
        while lo_i > 0 and np.isfinite(seg[lo_i]) and seg[lo_i] > half_level:
            lo_i -= 1
        hi_i = kk
        while hi_i < len(seg) - 1 and np.isfinite(seg[hi_i]) and seg[hi_i] > half_level:
            hi_i += 1
        fwhm = float(t[li + hi_i] - t[li + lo_i])
        sharpness = float(prominence / fwhm) if fwhm > 1e-6 else float("inf")

        pre_lo = max(0, li - int(round(0.40 * fps)))
        pre_hi = max(pre_lo + 1, li - int(round(0.08 * fps)))
        pre_win = s[pre_lo:pre_hi]
        pre_win = pre_win[np.isfinite(pre_win)]
        pre_level = float(np.median(pre_win)) if pre_win.size else 0.0
        rise = float(peak_value - pre_level)

        if sharpness < min_sharpness:
            event_class = "疑似眼睑漂移"
            counted = False
        elif rise < min_rise:
            event_class = "疑似基线漂移"
            counted = False
        elif duration > max_duration_sec:
            event_class = "持续闭合/异常候选"
            counted = False
        elif complete_mode == "cycle":
            # 只判"是否完整观察到一次闭合-张开周期"，不看幅度深浅。
            # 幅度作为连续变量保存在 peak_closure_*，不参与二分。
            event_class = "完整瞬目候选" if not truncated else "部分瞬目候选"
            counted = True
        elif complete_mode == "relative":
            rel_cut = max(float(peak_min_height), float(complete_relative_ratio) * float(max_peak))
            event_class = "完整瞬目候选" if peak_value >= rel_cut else "部分瞬目候选"
            counted = True
        else:
            if peak_value >= complete_mean_threshold:
                event_class = "完整瞬目候选"
            else:
                event_class = "部分瞬目候选"
            counted = True

        reasons: list[str] = []
        if event_class == "疑似眼睑漂移":
            reasons.append(f"锐度 {sharpness:.2f} 低于 {min_sharpness:.2f}，形态更接近缓慢漂移而非瞬目")
        if event_class == "疑似基线漂移":
            reasons.append(
                f"较事件前基线只上升 {rise:.2f}（低于 {min_rise:.2f}），"
                "更像基线抬高上的小鼓包，不是从睁眼状态发生的瞬目"
            )
        if event_class == "持续闭合/异常候选":
            reasons.append("峰间宽度超过普通瞬目上限，可能是持续闭眼或缓慢闭眼")

        sl = slice(li, ri + 1)
        lv, rv = left[sl], right[sl]
        fl, fr = lv[np.isfinite(lv)], rv[np.isfinite(rv)]
        peak_left = float(np.max(fl)) if fl.size else float("nan")
        peak_right = float(np.max(fr)) if fr.size else float("nan")
        bil = np.minimum(lv, rv)
        bil = bil[np.isfinite(bil)]
        peak_bilateral = float(np.max(bil)) if bil.size else float("nan")

        if complete_mode in {"absolute", "relative"} and event_class == "完整瞬目候选" and not (
            np.isfinite(peak_bilateral) and peak_bilateral >= complete_each_eye_threshold
        ):
            event_class = "部分瞬目候选"
            reasons.append("双眼同时闭合幅度未达完整瞬目标准")
        if truncated:
            if ri == n - 1:
                reasons.append("视频结束前未观察到眼睑恢复，事件边界不完整")
            if li == 0:
                reasons.append("视频开始时眼睑已处于闭合状态，事件边界不完整")
            counted = False

        if duration < min_duration_sec:
            reasons.append("持续时间短于普通瞬目下限")
            counted = False
        single_frame_candidate = int(np.count_nonzero(single_frame_support[sl])) == 1
        if single_frame_candidate:
            reasons.append("单帧双侧强闭合候选，需人工确认是否为真实瞬目")
            counted = False
        if np.isfinite(peak_left) and np.isfinite(peak_right):
            if abs(peak_left - peak_right) > asymmetry_review_threshold:
                reasons.append("双眼闭合幅度差异较大")

        margin = int(round(face_gap_review_sec * fps))
        lo, hi = max(0, li - margin), min(n, ri + 1 + margin)
        if not face[sl].all():
            reasons.append("事件区间内存在人脸/关键点追踪失败")
            counted = False
        elif not face[lo:hi].all():
            reasons.append("事件前后0.5秒内存在人脸/关键点追踪失败，事件边界不可靠")
            counted = False

        rows.append({
            "event_number": len(rows) + 1,
            "start_sec": round(float(t[li]), 4),
            "end_sec": round(float(t[ri]), 4),
            "duration_sec": round(
                round(float(t[ri]), 4) - round(float(t[li]), 4),
                4,
            ),
            "event_class": event_class,
            "peak_closure_mean": round(float(peak_value), 4),
            "peak_closure_left": round(peak_left, 4) if np.isfinite(peak_left) else np.nan,
            "peak_closure_right": round(peak_right, 4) if np.isfinite(peak_right) else np.nan,
            "peak_bilateral_closure": round(peak_bilateral, 4) if np.isfinite(peak_bilateral) else np.nan,
            "min_ear_left": round(float(np.nanmin(frame_df["left_ear"].to_numpy()[sl])), 5)
            if np.isfinite(frame_df["left_ear"].to_numpy()[sl]).any() else np.nan,
            "min_ear_right": round(float(np.nanmin(frame_df["right_ear"].to_numpy()[sl])), 5)
            if np.isfinite(frame_df["right_ear"].to_numpy()[sl]).any() else np.nan,
            "frame_count": frame_count,
            "burst_id": "",
            "burst_event_index": np.nan,
            "burst_event_count": np.nan,
            "burst_start_sec": np.nan,
            "burst_end_sec": np.nan,
            "segmentation_method": "峰值-突出度分割",
            "peak_prominence": round(float(prominence), 4),
            "single_frame_candidate": single_frame_candidate,
            "counted_for_rate": bool(counted),
            "review_required": bool(reasons),
            "review_reasons": "；".join(dict.fromkeys(reasons)),
            "manual_label": "未复核",
        })

    rows = _annotate_peak_bursts(rows)
    for index, row in enumerate(rows, start=1):
        row["event_number"] = index
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def detect_blink_events(
    frame_df: pd.DataFrame,
    fps: float,
    partial_enter_threshold: float = 0.20,
    release_threshold: float = 0.10,
    complete_mean_threshold: float = 0.50,
    complete_each_eye_threshold: float = 0.35,
    min_duration_sec: float = 0.025,
    max_duration_sec: float = 1.20,
    release_frames: int = 2,
    single_frame_peak_threshold: float = 0.32,
    face_gap_review_sec: float = 0.50,
    asymmetry_review_threshold: float = 0.25,
    burst_merge_gap_sec: float = 0.45,
    burst_peak_prominence: float = 0.18,
    burst_peak_min_distance_sec: float = 0.18,
    complete_mode: str = "absolute",
    complete_relative_ratio: float = 0.50,
) -> pd.DataFrame:
    """Detect partial/complete blink candidates from normalized eyelid closure.

    Classification thresholds are configurable engineering starting values. They
    have not been clinically validated. Events near tracking loss or with
    prolonged closure are retained for review but excluded from blink-rate counts.
    """
    if not 0.05 <= partial_enter_threshold <= 0.70:
        raise ValueError("部分瞬目起始阈值应在0.05到0.70之间。")
    if not 0.01 <= release_threshold < partial_enter_threshold:
        raise ValueError("恢复阈值必须小于部分瞬目起始阈值。")
    if complete_mode == "absolute" and not partial_enter_threshold < complete_mean_threshold <= 0.95:
        raise ValueError("完整瞬目阈值必须高于部分瞬目起始阈值。")
    if complete_mode != "absolute" and not 0 < complete_mean_threshold <= 0.95:
        raise ValueError("完整瞬目平均幅度阈值必须在0到0.95之间。")
    if min_duration_sec <= 0 or max_duration_sec <= min_duration_sec:
        raise ValueError("持续时间范围设置不正确。")

    times = frame_df["time_sec"].to_numpy(dtype=float)
    smooth_signal = frame_df["smoothed_mean_closure"].to_numpy(dtype=float)
    raw_signal = frame_df["mean_closure_fraction"].to_numpy(dtype=float)
    raw_left_signal = frame_df["left_closure_fraction"].to_numpy(dtype=float)
    raw_right_signal = frame_df["right_closure_fraction"].to_numpy(dtype=float)
    # The median filter can suppress a very brief bilateral excursion. Retain a
    # one-frame candidate only when BOTH eyes show a stronger raw closure; such
    # short candidates are explicitly flagged for human review below.
    single_frame_support = (
        (raw_signal >= single_frame_peak_threshold)
        & (raw_left_signal >= partial_enter_threshold)
        & (raw_right_signal >= partial_enter_threshold)
    )
    signal = smooth_signal.copy()
    signal[single_frame_support] = np.maximum(signal[single_frame_support], raw_signal[single_frame_support])
    left_signal = frame_df["smoothed_left_closure"].to_numpy(dtype=float).copy()
    right_signal = frame_df["smoothed_right_closure"].to_numpy(dtype=float).copy()
    left_signal[single_frame_support] = np.maximum(
        left_signal[single_frame_support], raw_left_signal[single_frame_support]
    )
    right_signal[single_frame_support] = np.maximum(
        right_signal[single_frame_support], raw_right_signal[single_frame_support]
    )
    raw_left = frame_df["left_closure_fraction"].to_numpy(dtype=float)
    raw_right = frame_df["right_closure_fraction"].to_numpy(dtype=float)
    left_ear = frame_df["left_ear"].to_numpy(dtype=float)
    right_ear = frame_df["right_ear"].to_numpy(dtype=float)
    face = frame_df["face_detected"].astype(bool).to_numpy()
    n = len(frame_df)
    events: list[dict] = []
    i = 0

    while i < n:
        if not face[i] or not np.isfinite(signal[i]) or signal[i] < partial_enter_threshold:
            i += 1
            continue

        start = i
        j = i
        below_count = 0
        last_active = i
        truncated = False
        while j < n:
            if not face[j] or not np.isfinite(signal[j]):
                truncated = True
                break
            if signal[j] < release_threshold:
                below_count += 1
                if below_count >= max(1, release_frames):
                    break
            else:
                below_count = 0
                last_active = j
            j += 1
        if j >= n and below_count < max(1, release_frames):
            # The recording ended before the eyelids returned to the recovery zone.
            truncated = True

        end = last_active
        if end < start:
            i = max(i + 1, j + 1)
            continue
        sl = slice(start, end + 1)
        lvals = left_signal[sl]
        rvals = right_signal[sl]
        mvals = signal[sl]
        finite_l = lvals[np.isfinite(lvals)]
        finite_r = rvals[np.isfinite(rvals)]
        finite_m = mvals[np.isfinite(mvals)]
        peak_left = float(np.max(finite_l)) if finite_l.size else float("nan")
        peak_right = float(np.max(finite_r)) if finite_r.size else float("nan")
        peak_mean = float(np.max(finite_m)) if finite_m.size else float("nan")
        both = np.minimum(lvals, rvals)
        both = both[np.isfinite(both)]
        peak_bilateral = float(np.max(both)) if both.size else float("nan")
        min_left = float(np.nanmin(left_ear[sl])) if np.isfinite(left_ear[sl]).any() else float("nan")
        min_right = float(np.nanmin(right_ear[sl])) if np.isfinite(right_ear[sl]).any() else float("nan")
        frame_count = int(end - start + 1)
        duration = float(times[end] - times[start])
        single_frame_candidate = int(np.count_nonzero(single_frame_support[sl])) == 1

        reasons: list[str] = []
        if truncated:
            if j < n:
                reasons.append("事件期间发生人脸/关键点丢失，边界不完整")
            else:
                reasons.append("视频结束前未观察到眼睑恢复，事件边界不完整")
        if duration > max_duration_sec:
            reasons.append("持续时间超过上限，可能是长时间闭眼或追踪异常")
        if duration < min_duration_sec:
            reasons.append("持续时间短于当前设置，需检查单帧噪声")
        if frame_count <= 2:
            reasons.append("事件仅持续1–2帧，需人工确认是否为真实短暂瞬目")
        if single_frame_candidate:
            reasons.append("单帧双侧强闭合候选，需人工确认是否为真实瞬目")
        if np.isfinite(peak_left) and np.isfinite(peak_right):
            if abs(peak_left - peak_right) > asymmetry_review_threshold:
                reasons.append("双眼闭合幅度差异较大")
        if np.isfinite(peak_bilateral) and peak_bilateral < complete_each_eye_threshold:
            # This is not a failure: partial events are expected. It is only a note
            # when the event is close to a complete classification.
            pass

        if duration > max_duration_sec:
            event_class = "持续闭合/异常候选"
            counted = False
        elif peak_mean >= complete_mean_threshold and peak_bilateral >= complete_each_eye_threshold:
            event_class = "完整瞬目候选"
            counted = True
        else:
            event_class = "部分瞬目候选"
            counted = duration >= min_duration_sec and not truncated

        if truncated:
            counted = False
        if single_frame_candidate:
            counted = False

        # Mark events close to the first/last face-tracking gaps for manual review.
        left_idx = max(0, start - int(round(face_gap_review_sec * fps)))
        right_idx = min(n, end + 1 + int(round(face_gap_review_sec * fps)))
        if not face[left_idx:right_idx].all():
            reasons.append("事件前后0.5秒内存在人脸/关键点追踪失败")
            counted = False

        events.append({
            "event_number": len(events) + 1,
            "start_sec": round(float(times[start]), 4),
            "end_sec": round(float(times[end]), 4),
            "duration_sec": round(
                round(float(times[end]), 4) - round(float(times[start]), 4),
                4,
            ),
            "event_class": event_class,
            "peak_closure_mean": round(peak_mean, 4) if np.isfinite(peak_mean) else np.nan,
            "peak_closure_left": round(peak_left, 4) if np.isfinite(peak_left) else np.nan,
            "peak_closure_right": round(peak_right, 4) if np.isfinite(peak_right) else np.nan,
            "peak_bilateral_closure": round(peak_bilateral, 4) if np.isfinite(peak_bilateral) else np.nan,
            "min_ear_left": round(min_left, 5) if np.isfinite(min_left) else np.nan,
            "min_ear_right": round(min_right, 5) if np.isfinite(min_right) else np.nan,
            "frame_count": frame_count,
            "burst_id": "",
            "burst_event_index": np.nan,
            "burst_event_count": np.nan,
            "burst_start_sec": np.nan,
            "burst_end_sec": np.nan,
            "segmentation_method": "常规阈值状态机",
            "peak_prominence": np.nan,
            "single_frame_candidate": single_frame_candidate,
            "counted_for_rate": bool(counted),
            "review_required": bool(reasons),
            "review_reasons": "；".join(reasons),
            "manual_label": "未复核",
        })
        i = max(j + 1, end + 1)

    events = _split_candidate_bursts(
        events, times, signal, left_signal, right_signal, left_ear, right_ear, face,
        fps, partial_enter_threshold, release_threshold, complete_mean_threshold,
        complete_each_eye_threshold, min_duration_sec, max_duration_sec,
        release_frames, face_gap_review_sec, asymmetry_review_threshold,
        burst_merge_gap_sec, burst_peak_prominence, burst_peak_min_distance_sec,
    )
    events = _apply_event_complete_mode(
        events, complete_mode, complete_relative_ratio, complete_each_eye_threshold
    )
    return pd.DataFrame(events, columns=EVENT_COLUMNS)


def _validate_analysis_parameters(
    fps: float,
    partial_enter_threshold: float,
    release_threshold: float,
    complete_mean_threshold: float,
    complete_each_eye_threshold: float,
    min_duration_sec: float,
    max_duration_sec: float,
    release_frames: int,
    baseline_quantile: float,
    baseline_window_sec: float,
    segmentation: str,
    peak_min_height: float,
    peak_min_prominence: float,
    min_sharpness: float,
    min_rise: float,
    complete_mode: str,
    complete_relative_ratio: float,
) -> None:
    if not np.isfinite(fps) or not 1 <= fps <= 300:
        raise ValueError("有效帧率必须在1到300 FPS之间。")
    if not 0.05 <= partial_enter_threshold <= 0.70:
        raise ValueError("部分瞬目起始阈值应在0.05到0.70之间。")
    if not 0.01 <= release_threshold < partial_enter_threshold:
        raise ValueError("恢复阈值必须小于部分瞬目起始阈值。")
    if complete_mode == "absolute" and not partial_enter_threshold < complete_mean_threshold <= 0.95:
        raise ValueError("完整瞬目阈值必须高于部分瞬目起始阈值。")
    if complete_mode != "absolute" and not 0 < complete_mean_threshold <= 0.95:
        raise ValueError("完整瞬目平均幅度阈值必须在0到0.95之间。")
    if not 0 <= complete_each_eye_threshold <= 1:
        raise ValueError("双眼闭合最低幅度必须在0到1之间。")
    if min_duration_sec <= 0 or max_duration_sec <= min_duration_sec:
        raise ValueError("持续时间范围设置不正确。")
    if release_frames < 1:
        raise ValueError("结束确认帧数必须至少为1。")
    if not 0 < baseline_quantile < 1 or baseline_window_sec <= 0:
        raise ValueError("基线分位数或窗口设置不正确。")
    if segmentation not in {"peak", "state_machine"}:
        raise ValueError("未知事件分割方法。")
    if peak_min_height <= 0 or peak_min_prominence <= 0:
        raise ValueError("峰值高度和突出度阈值必须大于0。")
    if min_sharpness <= 0 or min_rise < 0:
        raise ValueError("锐度和最小升幅设置不正确。")
    if complete_mode not in {"absolute", "relative", "cycle"}:
        raise ValueError("未知的完整/部分瞬目分类模式。")
    if not 0 < complete_relative_ratio <= 1:
        raise ValueError("相对完整瞬目比例必须在0到1之间。")


def _frame_timing(frame_df: pd.DataFrame, fallback_fps: float) -> tuple[float, float, float, float]:
    """Return effective FPS, median interval, interval CV and observed duration."""
    times = frame_df["time_sec"].to_numpy(dtype=float)
    if len(times) < 2:
        interval = 1.0 / max(float(fallback_fps), 1.0)
        return 1.0 / interval, interval, 0.0, interval
    intervals = np.diff(times)
    if not np.all(np.isfinite(intervals)) or np.any(intervals <= 0):
        raise ValueError("time_sec必须严格递增且不能包含缺失值。")
    median_interval = float(np.median(intervals))
    if median_interval <= 0:
        raise ValueError("无法从时间戳估计帧间隔。")
    effective_fps = 1.0 / median_interval
    interval_cv = float(np.std(intervals) / np.mean(intervals)) if np.mean(intervals) > 0 else 0.0
    duration = float(times[-1] - times[0] + median_interval)
    return effective_fps, median_interval, interval_cv, duration


def summarize_manual_review(
    events_df: pd.DataFrame,
    missed_df: pd.DataFrame,
    duration_sec: float,
    full_review: bool,
) -> dict:
    """Create a separate corrected-rate block without altering automatic counts."""
    explicit_labels = {"真实完整瞬目", "真实部分瞬目", "非瞬目"}
    if events_df.empty:
        labels = pd.Series(dtype=object)
        all_adjudicated = True
    elif "manual_label" not in events_df:
        labels = pd.Series(dtype=object)
        all_adjudicated = False
    else:
        labels = events_df["manual_label"].fillna("未复核").astype(str)
        all_adjudicated = bool(labels.isin(explicit_labels).all())

    true_complete = int((labels == "真实完整瞬目").sum())
    true_partial = int((labels == "真实部分瞬目").sum())
    false_positive = int((labels == "非瞬目").sum())
    known = true_complete + true_partial + false_positive
    ppv = true_complete + true_partial
    ppv_value = ppv / known if known else None

    if missed_df.empty:
        missed_classes = pd.Series(dtype=object)
    elif "manual_class" in missed_df:
        missed_classes = missed_df["manual_class"].fillna("").astype(str)
    else:
        missed_classes = pd.Series(dtype=object)
    missed_complete = int((missed_classes == "真实完整瞬目").sum())
    missed_partial = int((missed_classes == "真实部分瞬目").sum())

    can_correct = bool(full_review and all_adjudicated)
    corrected_complete = true_complete + missed_complete if can_correct else None
    corrected_partial = true_partial + missed_partial if can_correct else None
    corrected_total = (
        corrected_complete + corrected_partial
        if corrected_complete is not None and corrected_partial is not None
        else None
    )
    corrected_complete_share = (
        corrected_complete / corrected_total
        if corrected_complete is not None and corrected_total
        else None
    )

    def rate(count):
        return round(count / duration_sec * 60, 3) if count is not None and duration_sec > 0 else None

    if not full_review:
        status = "not_fully_reviewed"
    elif not all_adjudicated:
        status = "candidate_adjudication_incomplete"
    else:
        status = "corrected"
    return {
        "manual_review_status": status,
        "manual_review_candidates_adjudicated": known,
        "manual_review_confirmed_complete": true_complete,
        "manual_review_confirmed_partial": true_partial,
        "manual_review_false_positive": false_positive,
        "manual_review_missed_complete": missed_complete,
        "manual_review_missed_partial": missed_partial,
        "manual_review_candidate_ppv": round(ppv_value, 4) if ppv_value is not None else None,
        "corrected_complete_blink_count": corrected_complete,
        "corrected_partial_blink_count": corrected_partial,
        "corrected_total_blink_count": corrected_total,
        "corrected_complete_blink_share": round(corrected_complete_share, 4)
        if corrected_complete_share is not None else None,
        "corrected_complete_blink_rate_per_min": rate(corrected_complete),
        "corrected_partial_blink_rate_per_min": rate(corrected_partial),
        "corrected_total_blink_rate_per_min": rate(corrected_total),
    }


def summarize_analysis(
    frame_df: pd.DataFrame,
    events_df: pd.DataFrame,
    fps: float,
    width: int,
    height: int,
    parameters: dict,
) -> dict:
    effective_fps, median_interval, frame_interval_cv, duration_sec = _frame_timing(frame_df, fps)
    face = frame_df["face_detected"].astype(bool)
    valid_count = int(face.sum())
    face_ratio = valid_count / max(len(frame_df), 1)
    valid = frame_df.loc[face]
    counted = events_df[events_df["counted_for_rate"]] if not events_df.empty else events_df
    complete = counted[counted["event_class"] == "完整瞬目候选"] if not counted.empty else counted
    partial = counted[counted["event_class"] == "部分瞬目候选"] if not counted.empty else counted
    total = len(counted)

    def safe_mean(series: pd.Series):
        value = pd.to_numeric(series, errors="coerce").mean()
        return round(float(value), 4) if pd.notna(value) else None

    intervals = np.diff(counted["start_sec"].to_numpy(dtype=float)) if total >= 2 else np.array([])
    interval_cv = (
        float(np.std(intervals, ddof=1) / np.mean(intervals))
        if len(intervals) >= 2 and np.mean(intervals) > 0 else None
    )
    corr = valid[["left_ear", "right_ear"]].corr().iloc[0, 1] if len(valid) > 2 else np.nan
    burst_counts = events_df.loc[events_df["burst_id"].fillna("").astype(str).ne(""), "burst_id"].nunique() if not events_df.empty and "burst_id" in events_df else 0
    times = frame_df["time_sec"].to_numpy(dtype=float)
    max_gap = float(np.max(np.diff(times))) if len(times) > 1 else 0.0
    complete_share = len(complete) / total if total else None
    summary = {
        "software_version": "0.2.2",
        "continuous_burst_count": int(burst_counts),
        "video_duration_sec": round(duration_sec, 3),
        "fps": round(effective_fps, 3),
        "median_frame_interval_sec": round(median_interval, 6),
        "frame_interval_cv": round(frame_interval_cv, 4),
        "max_frame_gap_sec": round(max_gap, 4),
        "frame_width_px": int(width),
        "frame_height_px": int(height),
        "total_frames": int(len(frame_df)),
        "valid_face_frames": valid_count,
        "face_detection_ratio": round(face_ratio, 4),
        "candidate_event_count_including_flagged": int(len(events_df)),
        "counted_blink_count": int(total),
        "complete_blink_count": int(len(complete)),
        "partial_blink_count": int(len(partial)),
        "complete_blink_share_counted": round(complete_share, 4) if complete_share is not None else None,
        "flagged_event_count_excluded_from_rate": int(len(events_df) - total),
        "total_blink_rate_per_min": round(total / duration_sec * 60, 3) if duration_sec else 0.0,
        "complete_blink_rate_per_min": round(len(complete) / duration_sec * 60, 3) if duration_sec else 0.0,
        "partial_blink_rate_per_min": round(len(partial) / duration_sec * 60, 3) if duration_sec else 0.0,
        "mean_peak_closure_counted": safe_mean(counted["peak_closure_mean"]) if not counted.empty else None,
        "median_peak_closure_counted": round(float(counted["peak_closure_mean"].median()), 4)
        if not counted.empty and counted["peak_closure_mean"].notna().any() else None,
        "p25_peak_closure_counted": round(float(counted["peak_closure_mean"].quantile(0.25)), 4)
        if not counted.empty and counted["peak_closure_mean"].notna().any() else None,
        "p75_peak_closure_counted": round(float(counted["peak_closure_mean"].quantile(0.75)), 4)
        if not counted.empty and counted["peak_closure_mean"].notna().any() else None,
        "complete_mode": parameters.get("complete_mode", "absolute"),
        "mean_complete_duration_sec": safe_mean(complete["duration_sec"]) if not complete.empty else None,
        "mean_partial_duration_sec": safe_mean(partial["duration_sec"]) if not partial.empty else None,
        "interblink_interval_cv": round(interval_cv, 4) if interval_cv is not None else None,
        "mean_interblink_interval_sec": round(float(np.mean(intervals)), 4) if len(intervals) else None,
        "median_interblink_interval_sec": round(float(np.median(intervals)), 4) if len(intervals) else None,
        "p25_interblink_interval_sec": round(float(np.quantile(intervals, 0.25)), 4) if len(intervals) else None,
        "p75_interblink_interval_sec": round(float(np.quantile(intervals, 0.75)), 4) if len(intervals) else None,
        "mean_left_ear": round(float(valid["left_ear"].mean()), 5) if not valid.empty else None,
        "mean_right_ear": round(float(valid["right_ear"].mean()), 5) if not valid.empty else None,
        "mean_ear": round(float(valid["mean_ear"].mean()), 5) if not valid.empty else None,
        "median_baseline_left_ear": round(float(valid["baseline_left_ear"].median()), 5) if not valid.empty else None,
        "median_baseline_right_ear": round(float(valid["baseline_right_ear"].median()), 5) if not valid.empty else None,
        "bilateral_ear_correlation": round(float(corr), 4) if np.isfinite(corr) else None,
        **parameters,
        "interpretation_note": "完整/部分瞬目分类阈值为工程初始参数，尚未临床验证；本软件不诊断帕金森病。",
    }
    return summary


def analyze_frame_data(
    frame_df: pd.DataFrame,
    fps: float,
    width: int = 0,
    height: int = 0,
    partial_enter_threshold: float = 0.20,
    release_threshold: float = 0.10,
    complete_mean_threshold: float = 0.50,
    complete_each_eye_threshold: float = 0.35,
    min_duration_sec: float = 0.025,
    max_duration_sec: float = 1.20,
    release_frames: int = 2,
    baseline_quantile: float = 0.85,
    baseline_window_sec: float = 5.0,
    segmentation: str = "peak",
    peak_min_height: float = 0.12,
    peak_min_prominence: float = 0.06,
    min_sharpness: float = 0.20,
    min_rise: float = 0.0,
    complete_mode: str = "absolute",
    complete_relative_ratio: float = 0.50,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Analyse an already-extracted frame table; also used by regression tests.

    segmentation="peak"（默认）使用峰值-突出度分割；"state_machine" 回退到原阈值状态机。
    """
    required_columns = {
        "time_sec", "left_ear", "right_ear", "mean_ear", "face_detected",
    }
    missing = required_columns - set(frame_df.columns)
    if missing:
        raise ValueError(f"帧表缺少必要列：{', '.join(sorted(missing))}")
    if frame_df.empty:
        raise ValueError("帧表为空。")
    _validate_analysis_parameters(
        fps,
        partial_enter_threshold,
        release_threshold,
        complete_mean_threshold,
        complete_each_eye_threshold,
        min_duration_sec,
        max_duration_sec,
        release_frames,
        baseline_quantile,
        baseline_window_sec,
        segmentation,
        peak_min_height,
        peak_min_prominence,
        min_sharpness,
        min_rise,
        complete_mode,
        complete_relative_ratio,
    )
    effective_fps, _, _, _ = _frame_timing(frame_df, fps)
    params = {
        "segmentation": segmentation,
        "partial_enter_threshold": partial_enter_threshold,
        "release_threshold": release_threshold,
        "complete_mean_threshold": complete_mean_threshold,
        "complete_each_eye_threshold": complete_each_eye_threshold,
        "min_duration_sec": min_duration_sec,
        "max_duration_sec": max_duration_sec,
        "release_frames": release_frames,
        "single_frame_peak_threshold": 0.32,
        "peak_min_height": peak_min_height,
        "peak_min_prominence": peak_min_prominence,
        "min_sharpness": min_sharpness,
        "min_rise": min_rise,
        "min_peak_distance_sec": 0.12,
        "face_gap_review_sec": 0.50,
        "asymmetry_review_threshold": 0.25,
        "baseline_quantile": baseline_quantile,
        "baseline_window_sec": baseline_window_sec,
        "complete_mode": complete_mode,
        "complete_relative_ratio": complete_relative_ratio,
        "burst_merge_gap_sec": 0.45,
        "burst_peak_prominence": 0.18,
        "burst_peak_min_distance_sec": 0.18,
    }
    enriched = _add_ear_features(frame_df, effective_fps, baseline_quantile, baseline_window_sec)
    if segmentation == "peak":
        events = detect_blink_events_peak(
            enriched, effective_fps,
            peak_min_height=peak_min_height,
            peak_min_prominence=peak_min_prominence,
            partial_enter_threshold=partial_enter_threshold,
            single_frame_peak_threshold=0.32,
            min_sharpness=min_sharpness,
            min_rise=min_rise,
            release_threshold=release_threshold,
            complete_mean_threshold=complete_mean_threshold,
            complete_each_eye_threshold=complete_each_eye_threshold,
            complete_mode=complete_mode,
            complete_relative_ratio=complete_relative_ratio,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
        )
    else:
        events = detect_blink_events(
            enriched, effective_fps,
            partial_enter_threshold=partial_enter_threshold,
            release_threshold=release_threshold,
            complete_mean_threshold=complete_mean_threshold,
            complete_each_eye_threshold=complete_each_eye_threshold,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            release_frames=release_frames,
            single_frame_peak_threshold=0.32,
            complete_mode=complete_mode,
            complete_relative_ratio=complete_relative_ratio,
        )
    summary = summarize_analysis(enriched, events, effective_fps, width, height, params)
    return enriched, events, summary


def _resolve_capture_times(capture_ms: list[float], fallback_fps: float) -> tuple[np.ndarray, str]:
    count = len(capture_ms)
    values = np.asarray(capture_ms, dtype=float)
    if count >= 2 and np.all(np.isfinite(values)) and np.all(np.diff(values) > 0):
        times = (values - values[0]) / 1000.0
        return times, "container_pts"
    return np.arange(count, dtype=float) / max(float(fallback_fps), 1.0), "frame_count_fallback"


def process_video(
    video_path: str | Path,
    partial_enter_threshold: float = 0.20,
    peak_min_height: float = 0.12,
    peak_min_prominence: float = 0.06,
    release_threshold: float = 0.10,
    complete_mean_threshold: float = 0.50,
    complete_each_eye_threshold: float = 0.35,
    min_duration_sec: float = 0.025,
    max_duration_sec: float = 1.20,
    release_frames: int = 2,
    baseline_quantile: float = 0.85,
    baseline_window_sec: float = 5.0,
    min_rise: float = 0.0,
    min_sharpness: float = 0.20,
    complete_mode: str = "absolute",
    complete_relative_ratio: float = 0.50,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read video, detect face landmarks and extract complete/partial candidates."""
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise VideoAnalysisError("未安装mediapipe，请运行install_windows.bat。") from exc

    model_path = ensure_face_model()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoAnalysisError("OpenCV无法打开视频，请尝试转换为H.264编码的MP4。")

    nominal_fps_value = float(cap.get(cv2.CAP_PROP_FPS))
    nominal_fps_valid = bool(np.isfinite(nominal_fps_value) and 1 <= nominal_fps_value <= 300)
    fallback_fps = nominal_fps_value if nominal_fps_valid else 30.0
    expected = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    rows: list[dict] = []
    frame_index = 0
    last_ms = -1
    width = height = 0
    capture_timestamps: list[float] = []
    resolutions: set[tuple[int, int]] = set()
    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                height, width = bgr.shape[:2]
                resolutions.add((width, height))
                capture_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                capture_timestamps.append(capture_ms)
                if np.isfinite(capture_ms) and capture_ms >= 0:
                    candidate_ms = int(round(capture_ms))
                else:
                    candidate_ms = int(round(frame_index * 1000.0 / fallback_fps))
                timestamp_ms = max(candidate_ms, last_ms + 1)
                last_ms = timestamp_ms
                rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, timestamp_ms)
                left_ear = right_ear = mean_ear = float("nan")
                detected = False
                if result.face_landmarks:
                    landmarks = result.face_landmarks[0]
                    if len(landmarks) > max(max(LEFT_EYE_IDX), max(RIGHT_EYE_IDX)):
                        left_ear = calculate_ear(landmarks, LEFT_EYE_IDX, width, height)
                        right_ear = calculate_ear(landmarks, RIGHT_EYE_IDX, width, height)
                        if np.isfinite(left_ear) and np.isfinite(right_ear):
                            mean_ear = (left_ear + right_ear) / 2.0
                            detected = True
                rows.append({
                    "frame_index": frame_index,
                    "capture_time_ms": capture_ms,
                    "left_ear": left_ear,
                    "right_ear": right_ear,
                    "mean_ear": mean_ear,
                    "face_detected": detected,
                })
                frame_index += 1
                if progress_callback and frame_index % 5 == 0:
                    progress_callback(frame_index, expected)
    finally:
        cap.release()

    if frame_index == 0:
        raise VideoAnalysisError("视频没有读取到有效帧。")
    raw_frame_df = pd.DataFrame(rows)
    times, timestamp_source = _resolve_capture_times(capture_timestamps, fallback_fps)
    raw_frame_df["time_sec"] = times
    effective_fps = (
        1.0 / float(np.median(np.diff(times))) if len(times) > 1
        else fallback_fps
    )
    if not np.isfinite(effective_fps) or not 1 <= effective_fps <= 300:
        raise VideoAnalysisError("视频时间戳对应的有效帧率超出1–300 FPS，无法可靠分析。")
    if int(raw_frame_df["face_detected"].sum()) < max(10, int(round(effective_fps))):
        raise VideoAnalysisError("有效面部关键点太少，请检查正脸角度、光照和双眼可见性。")

    frames, events, summary = analyze_frame_data(
        raw_frame_df, effective_fps, width, height,
        partial_enter_threshold=partial_enter_threshold,
        peak_min_height=peak_min_height,
        peak_min_prominence=peak_min_prominence,
        release_threshold=release_threshold,
        complete_mean_threshold=complete_mean_threshold,
        complete_each_eye_threshold=complete_each_eye_threshold,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        release_frames=release_frames,
        baseline_quantile=baseline_quantile,
        baseline_window_sec=baseline_window_sec,
        min_rise=min_rise,
        min_sharpness=min_sharpness,
        complete_mode=complete_mode,
        complete_relative_ratio=complete_relative_ratio,
    )
    coverage_ratio = frame_index / expected if expected else None
    decode_warning = None
    if expected and frame_index < max(1, expected - max(2, int(round(expected * 0.02)))):
        decode_warning = (
            f"仅解码 {frame_index}/{expected} 帧，视频可能提前结束或解码不完整；"
            "事件时间和频率需要复核。"
        )
    summary.update({
        "fps_nominal": round(nominal_fps_value, 3) if np.isfinite(nominal_fps_value) else None,
        "fps_nominal_valid": nominal_fps_valid,
        "fps_source": "container_fps" if nominal_fps_valid else "fallback_30",
        "timestamp_source": timestamp_source,
        "expected_container_frames": expected,
        "decoded_frames": frame_index,
        "container_frame_coverage_ratio": round(coverage_ratio, 4) if coverage_ratio is not None else None,
        "decode_warning": decode_warning or "",
        "resolution_change_detected": len(resolutions) > 1,
        "model_url": MODEL_URL,
        "model_sha256": _sha256_file(model_path),
        "source_video_sha256": _sha256_file(Path(video_path)),
        "canonical_segmentation": "peak",
    })
    return frames, events, summary
