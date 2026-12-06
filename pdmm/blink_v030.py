"""PD Blink Lab V0.3.0 — conservative post-processing over the untouched V0.2.2 core.

设计目标（基于 6 段真实视频 + 人工核对）：
- 不修改 V0.2.2 `blink_core.py`；
- 保留 V0.2.2 的峰值候选，作为高召回基底；
- 用 EAR 实际下降幅度和峰值突出度做“确认”门槛，降低低幅度误检；
- 对重叠且峰值接近的重复候选做抑制；
- 把低幅度、可能漏检的浅瞬目放入 review_only 复核层，不自动计入频率；
- 输出字段明确区分 confirmed / review_only / duplicate_suppressed。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .blink_adapter import load_blink_core

VERSION = "0.3.0"
CONFIRM_EAR_DROP = 0.03
CONFIRM_PROMINENCE = 0.06
REVIEW_MAX_PEAK = 0.25
REVIEW_MIN_EAR_DROP = 0.015
REVIEW_MIN_PROMINENCE = 0.04
REVIEW_MAX_PRE_NOISE = 0.008

DEFAULT_PARAMS = {
    # V0.2.2 peak detector / baseline / complete-partial definition
    "peak_min_height": 0.12,
    "peak_min_prominence": 0.06,
    "release_threshold": 0.10,
    "partial_enter_threshold": 0.20,
    "single_frame_peak_threshold": 0.32,
    "complete_mean_threshold": 0.50,
    "complete_each_eye_threshold": 0.35,
    "complete_mode": "absolute",
    "complete_relative_ratio": 0.50,
    "min_duration_sec": 0.05,
    "max_duration_sec": 1.20,
    "min_sharpness": 0.20,
    "min_rise": 0.0,
    "min_peak_distance_sec": 0.12,
    "release_frames": 2,
    "baseline_quantile": 0.85,
    "baseline_window_sec": 5.0,
    # V0.3.0 quality gates
    "confirm_ear_drop": CONFIRM_EAR_DROP,
    "confirm_prominence": CONFIRM_PROMINENCE,
    "review_max_peak": REVIEW_MAX_PEAK,
    "review_min_ear_drop": REVIEW_MIN_EAR_DROP,
    "review_min_prominence": REVIEW_MIN_PROMINENCE,
    "review_max_pre_noise": REVIEW_MAX_PRE_NOISE,
}


def _core_params(params: dict | None = None) -> dict:
    """把统一参数映射到 V0.2.2 `analyze_frame_data()` 的入参。

    baseline_quantile / baseline_window_sec 必须在帧特征阶段生效；只在
    `detect_blink_events_peak()` 里传是无效的。complete_mode 及相对阈值
    同时在这里和下游峰值检测中传入，保证分类口径一致。
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    return {
        "partial_enter_threshold": float(p["partial_enter_threshold"]),
        "release_threshold": float(p["release_threshold"]),
        "complete_mean_threshold": float(p["complete_mean_threshold"]),
        "complete_each_eye_threshold": float(p["complete_each_eye_threshold"]),
        "min_duration_sec": float(p["min_duration_sec"]),
        "max_duration_sec": float(p["max_duration_sec"]),
        "release_frames": int(p["release_frames"]),
        "baseline_quantile": float(p["baseline_quantile"]),
        "baseline_window_sec": float(p["baseline_window_sec"]),
        "segmentation": "peak",
        "peak_min_height": float(p["peak_min_height"]),
        "peak_min_prominence": float(p["peak_min_prominence"]),
        "min_sharpness": float(p["min_sharpness"]),
        "min_rise": float(p["min_rise"]),
        "complete_mode": str(p["complete_mode"]),
        "complete_relative_ratio": float(p["complete_relative_ratio"]),
    }


def _event_features(frame_df: pd.DataFrame, event: pd.Series) -> dict:
    t = frame_df["time_sec"].to_numpy(dtype=float)
    ear = frame_df["mean_ear"].to_numpy(dtype=float)
    start, end = float(event["start_sec"]), float(event["end_sec"])
    pre = (t >= max(0.0, start - 0.7)) & (t < start - 0.05)
    ev = (t >= start) & (t <= end)
    if not ev.any():
        return {"ear_drop": np.nan, "pre_noise": np.nan}
    base = float(np.nanmedian(ear[pre])) if pre.any() else float("nan")
    noise = float(np.nanstd(ear[pre])) if pre.any() else float("nan")
    return {
        "ear_drop": base - float(np.nanmin(ear[ev])),
        "pre_noise": noise,
    }


def _apply_features(frame_df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events.assign(ear_drop=[], pre_noise=[])
    extra = pd.DataFrame([_event_features(frame_df, row) for _, row in events.iterrows()],
                         index=events.index)
    return pd.concat([events, extra], axis=1)


def _suppress_duplicates(events: pd.DataFrame) -> pd.DataFrame:
    """重叠且峰值接近的候选视为同一事件，保留持续时间较长者。"""
    if len(events) < 2:
        return events.assign(v030_status="candidate")
    events = events.sort_values("start_sec").reset_index(drop=True).copy()
    keep: list[int] = []
    status = ["candidate"] * len(events)
    for i, event in events.iterrows():
        duplicate_of = None
        for j in keep:
            other = events.loc[j]
            overlap = min(float(other["end_sec"]), float(event["end_sec"])) - max(
                float(other["start_sec"]), float(event["start_sec"])
            )
            ratio = abs(float(event["peak_closure_mean"]) - float(other["peak_closure_mean"])) / max(
                float(event["peak_closure_mean"]), float(other["peak_closure_mean"]), 1e-6
            )
            if overlap > 0.02 and ratio <= 0.15:
                duplicate_of = j
                break
        if duplicate_of is None:
            keep.append(i)
            continue
        # 保留较长者；若新事件更长，则替换旧事件。
        j = duplicate_of
        if (event["end_sec"] - event["start_sec"]) > (events.loc[j, "end_sec"] - events.loc[j, "start_sec"]):
            status[j] = "duplicate_suppressed"
            keep.remove(j)
            keep.append(i)
        else:
            status[i] = "duplicate_suppressed"
    out = events.copy()
    out["v030_status"] = status
    return out.sort_values("start_sec").reset_index(drop=True)


def _review_candidates(frame_df: pd.DataFrame, base: pd.DataFrame, fps: float,
                       params: dict | None = None) -> pd.DataFrame:
    p = {**DEFAULT_PARAMS, **(params or {})}
    core = load_blink_core()
    relaxed = core.detect_blink_events_peak(
        frame_df, fps,
        peak_min_height=0.04,
        peak_min_prominence=0.015,
        release_threshold=0.02,
        min_sharpness=0.02,
        min_duration_sec=0.10,
        min_peak_distance_sec=0.06,
    )
    if relaxed.empty:
        return relaxed
    relaxed = _apply_features(frame_df, relaxed)
    keep = []
    for _, event in relaxed.iterrows():
        overlap = False
        for _, existing in base.iterrows():
            ov = min(float(existing["end_sec"]), float(event["end_sec"])) - max(
                float(existing["start_sec"]), float(event["start_sec"])
            )
            if ov > 0.02:
                overlap = True
                break
        if overlap:
            continue
        if (
            float(event["peak_closure_mean"]) <= float(p["review_max_peak"])
            and float(event["ear_drop"]) >= float(p["review_min_ear_drop"])
            and float(event["peak_prominence"]) >= float(p["review_min_prominence"])
            and 0.15 <= float(event["duration_sec"]) <= 0.9
            and float(event["pre_noise"]) <= float(p["review_max_pre_noise"])
        ):
            keep.append(event)
    if not keep:
        return relaxed.iloc[0:0]
    out = pd.DataFrame(keep).reset_index(drop=True)
    out["v030_status"] = "review_only"
    out["event_class"] = "浅瞬目复核候选"
    out["counted_for_rate"] = False
    out["review_required"] = True
    out["review_reasons"] = "低幅度浅瞬目候选，需人工复核；不计入自动频率"
    return out


def detect_blink_events_v030(frame_df: pd.DataFrame, fps: float,
                             params: dict | None = None) -> tuple[pd.DataFrame, dict]:
    p = {**DEFAULT_PARAMS, **(params or {})}
    core = load_blink_core()
    base = core.detect_blink_events_peak(
        frame_df, fps,
        peak_min_height=float(p["peak_min_height"]),
        peak_min_prominence=float(p["peak_min_prominence"]),
        release_threshold=float(p["release_threshold"]),
        partial_enter_threshold=float(p["partial_enter_threshold"]),
        single_frame_peak_threshold=float(p["single_frame_peak_threshold"]),
        complete_mode=str(p["complete_mode"]),
        complete_relative_ratio=float(p["complete_relative_ratio"]),
        complete_mean_threshold=float(p["complete_mean_threshold"]),
        complete_each_eye_threshold=float(p["complete_each_eye_threshold"]),
        min_duration_sec=float(p["min_duration_sec"]),
        max_duration_sec=float(p["max_duration_sec"]),
        min_sharpness=float(p["min_sharpness"]),
        min_rise=float(p["min_rise"]),
        min_peak_distance_sec=float(p["min_peak_distance_sec"]),
    )
    if base.empty:
        for column in ("v030_status", "v030_reason", "detector_version"):
            base[column] = pd.Series(dtype="object")
        for column in ("ear_drop",):
            base[column] = pd.Series(dtype="float64")
        return base, {"confirmed_total": 0, "review_only": 0, "duplicate_suppressed": 0}
    base = _apply_features(frame_df, base)
    base = _suppress_duplicates(base)
    base["v030_reason"] = ""
    base.loc[base["v030_status"] == "duplicate_suppressed", "v030_reason"] = "重叠且峰值接近，按重复候选抑制"
    confirmed_mask = (
        (base["v030_status"] != "duplicate_suppressed")
        & (base["ear_drop"] >= float(p["confirm_ear_drop"]))
        & (base["peak_prominence"] >= float(p["confirm_prominence"]))
    )
    base["v030_status"] = np.where(confirmed_mask, "confirmed", base["v030_status"])
    base.loc[(base["v030_status"] != "confirmed") & (base["v030_status"] != "duplicate_suppressed"),
             "v030_status"] = "review_only"
    base.loc[(base["v030_status"] != "confirmed") & (base["v030_status"] != "duplicate_suppressed"),
             "v030_reason"] = "EAR 下降幅度或峰值突出度不足，保留为复核候选"
    # 被质量门槛确认、但旧分类是漂移/持续闭合的事件，按候选类型归为部分瞬目，
    # 否则 confirmed_total 与 complete+partial 不一致。
    odd_class = confirmed_mask & ~base["event_class"].isin(["完整瞬目候选", "部分瞬目候选"])
    base.loc[odd_class, "event_class"] = "部分瞬目候选"
    base["counted_for_rate"] = base["v030_status"].eq("confirmed")
    base["review_required"] = base["v030_status"].ne("confirmed")
    base["review_reasons"] = np.where(
        base["v030_status"].eq("confirmed"), base.get("review_reasons", ""),
        base["v030_reason"],
    )

    review = _review_candidates(frame_df, base[base["v030_status"] != "duplicate_suppressed"], fps, p)
    if not review.empty:
        for column in ("v030_reason",):
            if column not in review:
                review[column] = "浅瞬目复核候选"
        review["v030_reason"] = "低幅度浅瞬目候选，需人工复核；不计入自动频率"
    all_events = pd.concat([base, review], ignore_index=True, sort=False)
    # 只保留可解释的状态
    all_events["detector_version"] = VERSION
    all_events = all_events.sort_values(["start_sec", "v030_status"]).reset_index(drop=True)
    all_events["event_number"] = np.arange(1, len(all_events) + 1)
    confirmed = all_events[all_events["v030_status"] == "confirmed"]
    complete = int((confirmed["event_class"] == "完整瞬目候选").sum())
    partial = int((confirmed["event_class"] == "部分瞬目候选").sum())
    duration = float(frame_df["time_sec"].max() - frame_df["time_sec"].min()) if len(frame_df) else 0.0
    summary = {
        "detector_version": VERSION,
        "confirmed_total": int(len(confirmed)),
        "confirmed_complete": complete,
        "confirmed_partial": partial,
        "confirmed_rate_per_min": round(len(confirmed) / duration * 60, 3) if duration > 0 else None,
        "review_only": int((all_events["v030_status"] == "review_only").sum()),
        "duplicate_suppressed": int((all_events["v030_status"] == "duplicate_suppressed").sum()),
        "all_candidates": int(len(all_events)),
        "duration_sec": round(duration, 3),
        "quality_rule": {
            "confirm_ear_drop": float(p["confirm_ear_drop"]),
            "confirm_prominence": float(p["confirm_prominence"]),
            "peak_min_height": float(p["peak_min_height"]),
            "peak_min_prominence": float(p["peak_min_prominence"]),
            "release_threshold": float(p["release_threshold"]),
            "complete_mean_threshold": float(p["complete_mean_threshold"]),
            "min_sharpness": float(p["min_sharpness"]),
            "min_peak_distance_sec": float(p["min_peak_distance_sec"]),
        },
        "all_params": {key: p[key] for key in DEFAULT_PARAMS},
        "interpretation_note": "V0.3.0 是保守后处理层；confirmed 才计入自动频率，review_only 不计入。",
    }
    return all_events, summary


def analyze_frame_csv_v030(path: str | Path, fps: float = 30.0,
                           params: dict | None = None) -> tuple[pd.DataFrame, dict]:
    frame_df = pd.read_csv(path)
    if "time_sec" not in frame_df:
        raise ValueError("frame CSV 缺少 time_sec。")
    return detect_blink_events_v030(frame_df, fps, params=params)


def analyze_face_frames_v030(face, params: dict | None = None):
    """从 Face Pass 原始帧表重算 EAR 基线特征 + V0.3.0 事件。

    baseline_quantile / baseline_window_sec / complete_mode 等参数必须在这一层
    重新计算，否则改参数后只是“重复检测旧特征”，参数不会真正生效。
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    core = load_blink_core()
    frames, _, _ = core.analyze_frame_data(
        face.frames, face.fps, face.width, face.height, **_core_params(p)
    )
    events, summary = detect_blink_events_v030(frames, face.fps, params=p)
    return frames, events, summary


def analyze_video_v030(video_path: str | Path, params: dict | None = None):
    from .face_pass import extract_face_pass

    video = Path(video_path)
    face = extract_face_pass(video)
    frames, events, summary = analyze_face_frames_v030(face, params=params)
    summary.update({
        "source_video": str(video),
        "face_detection_ratio": face.face_detection_ratio,
        "width": face.width,
        "height": face.height,
        "fps": face.fps,
        "timestamp_source": face.timestamp_source,
    })
    return face, frames, events, summary
