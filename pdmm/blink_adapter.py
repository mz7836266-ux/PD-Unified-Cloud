"""Blink V0.2.2 适配层：只读加载原 blink_core.py，把 EAR 帧表送入 analyze_frame_data()。

不复制、不修改原项目；不改变任何检测阈值。Face Pass 尚未实现，Phase 1 的输入
契约就是 Blink V0.2.2 导出的 frame_level_EAR_and_closure.csv 同结构帧表。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import BLINK_ROOT, VERSION
from .storage import ClipRecord, DataStore

_BLINK_CORE = None
REQUIRED_COLUMNS = ("time_sec", "left_ear", "right_ear", "mean_ear", "face_detected")
ALLOWED_PARAMS = {
    "partial_enter_threshold", "peak_min_height", "peak_min_prominence",
    "release_threshold", "complete_mean_threshold", "complete_each_eye_threshold",
    "min_duration_sec", "max_duration_sec", "release_frames", "baseline_quantile",
    "baseline_window_sec", "segmentation", "min_rise", "min_sharpness",
    "complete_mode", "complete_relative_ratio",
}


def load_blink_core():
    """按文件路径加载原 Blink core；不改 sys.path，不复制代码。"""
    global _BLINK_CORE
    if _BLINK_CORE is not None:
        return _BLINK_CORE
    path = BLINK_ROOT / "blink_core.py"
    if not path.exists():
        raise RuntimeError(f"找不到 Blink core：{path}")
    spec = importlib.util.spec_from_file_location("pdmm_blink_core_v022", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 Blink core：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _BLINK_CORE = module
    return module


def prepare_frame_table(frame_df: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame_df.columns]
    if missing:
        raise ValueError(f"EAR 帧表缺少列：{', '.join(missing)}")
    out = frame_df.copy()
    for column in ("time_sec", "left_ear", "right_ear", "mean_ear"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    if out["face_detected"].dtype == object:
        out["face_detected"] = out["face_detected"].astype(str).str.lower().isin(
            ["true", "1", "yes", "是"]
        )
    else:
        out["face_detected"] = out["face_detected"].astype(bool)
    out = out.sort_values("time_sec", kind="stable").reset_index(drop=True)
    return out


def analyze_ear_frames(frame_df: pd.DataFrame, fps: float, width: int, height: int,
                       params: dict | None = None, enrich: bool = True):
    """复用 blink_core.analyze_frame_data()，返回 frames/events/summary。

    enrich=True 时追加 start_frame/end_frame/duration_frames/duration_sec_span/
    duration_sec_inclusive；不修改原 core 的 duration_sec。
    """
    cleaned = prepare_frame_table(frame_df)
    params = dict(params or {})
    unknown = set(params) - ALLOWED_PARAMS
    if unknown:
        raise ValueError(f"不支持的瞬目参数：{', '.join(sorted(unknown))}")
    core = load_blink_core()
    frames, events, summary = core.analyze_frame_data(
        cleaned, float(fps), int(width), int(height), **params
    )
    if enrich:
        events = enrich_event_timing(events, frames, fps)
    return frames, events, summary


def enrich_event_timing(events: pd.DataFrame, frames: pd.DataFrame, fps: float) -> pd.DataFrame:
    """在不改原 core 的前提下，同时保存两种时长口径。

    - duration_sec_span = end_sec - start_sec（时间戳跨度）
    - duration_sec_inclusive = duration_frames / fps（含首尾帧，和旧导出一致）
    """
    if events.empty:
        out = events.copy()
        for column, default in (
            ("start_frame", pd.Series(dtype="Int64")),
            ("end_frame", pd.Series(dtype="Int64")),
            ("duration_frames", pd.Series(dtype="Int64")),
            ("duration_sec_span", pd.Series(dtype=float)),
            ("duration_sec_inclusive", pd.Series(dtype=float)),
        ):
            out[column] = default
        return out
    times = frames["time_sec"].to_numpy(dtype=float)
    if "frame_index" in frames.columns:
        frame_indices = frames["frame_index"].to_numpy(dtype=int)
    else:
        frame_indices = np.arange(len(frames), dtype=int)
    out = events.copy()
    start_frames: list[int] = []
    end_frames: list[int] = []
    duration_frames: list[int] = []
    spans: list[float] = []
    inclusives: list[float] = []
    for _, row in out.iterrows():
        start_sec = float(row["start_sec"])
        end_sec = float(row["end_sec"])
        start_index = int(np.argmin(np.abs(times - start_sec)))
        end_index = int(np.argmin(np.abs(times - end_sec)))
        if end_index < start_index:
            start_index, end_index = end_index, start_index
        start_frames.append(int(frame_indices[start_index]))
        end_frames.append(int(frame_indices[end_index]))
        count = end_index - start_index + 1
        duration_frames.append(count)
        spans.append(round(end_sec - start_sec, 4))
        inclusives.append(round(count / float(fps), 4))
    out["start_frame"] = start_frames
    out["end_frame"] = end_frames
    out["duration_frames"] = duration_frames
    out["duration_sec_span"] = spans
    out["duration_sec_inclusive"] = inclusives
    return out


def params_from_summary(summary_row, segmentation: str | None = None) -> dict:
    """从原程序 summary.csv 读取参数，避免擅自改阈值。"""
    params: dict[str, Any] = {}
    numeric = {
        "partial_enter_threshold": float,
        "release_threshold": float,
        "complete_mean_threshold": float,
        "complete_each_eye_threshold": float,
        "min_duration_sec": float,
        "max_duration_sec": float,
        "release_frames": int,
        "baseline_quantile": float,
        "baseline_window_sec": float,
        "peak_min_height": float,
        "peak_min_prominence": float,
        "min_rise": float,
        "min_sharpness": float,
        "complete_relative_ratio": float,
    }
    for key, cast in numeric.items():
        if key in summary_row and pd.notna(summary_row[key]):
            params[key] = cast(summary_row[key])
    if "complete_mode" in summary_row and pd.notna(summary_row["complete_mode"]):
        params["complete_mode"] = str(summary_row["complete_mode"])
    if segmentation:
        params["segmentation"] = segmentation
    return params


def save_blink_analysis(store: DataStore, clip_id: str, frame_df: pd.DataFrame,
                        fps: float, width: int, height: int,
                        params: dict | None = None) -> dict:
    """运行瞬目分析并把事件/帧表/汇总写入 DataStore，保留完整字段。"""
    params = dict(params or {})
    software = f"pdmm {VERSION} / blink_core 0.2.2"
    run = store.start_analysis(clip_id, "blink", software, params)
    try:
        frames, events, summary = analyze_ear_frames(frame_df, fps, width, height, params)
        artifacts = {
            "blink_events.csv": events.to_csv(index=False).encode("utf-8-sig"),
            "blink_frames.csv": frames.to_csv(index=False).encode("utf-8-sig"),
            "blink_summary.json": json.dumps(summary, ensure_ascii=False, indent=2,
                                             default=str).encode("utf-8"),
        }
        store.finish_analysis(
            run.analysis_id,
            artifacts,
            metadata={
                "blink_software_version": summary.get("software_version"),
                "event_columns": list(events.columns),
            },
        )
        return {
            "analysis_id": run.analysis_id,
            "frames": frames,
            "events": events,
            "summary": summary,
        }
    except Exception as exc:
        store.fail_analysis(run.analysis_id, str(exc))
        raise


def save_blink_manual_review(store: DataStore, analysis_id: str, events: pd.DataFrame,
                             missed: pd.DataFrame, duration_sec: float,
                             full_review: bool, metadata: dict | None = None) -> dict:
    """保存人工复核：事件标签、漏检补录、校正频率；自动结果不被覆盖。"""
    reviewed = events.copy()
    if "manual_label" not in reviewed.columns:
        reviewed["manual_label"] = "未复核"
    review = manual_review_summary(reviewed, missed, duration_sec, full_review)
    artifacts = {
        "blink_events_reviewed.csv": reviewed.to_csv(index=False).encode("utf-8-sig"),
        "blink_manual_review.json": json.dumps(review, ensure_ascii=False, indent=2,
                                               default=str).encode("utf-8"),
    }
    store.add_artifacts(analysis_id, artifacts, metadata={
        "manual_review_status": review.get("manual_review_status"),
        **(metadata or {}),
    })
    return review


def manual_review_summary(events: pd.DataFrame, missed: pd.DataFrame,
                          duration_sec: float, full_review: bool) -> dict:
    """保留原人工复核逻辑，供新界面调用。"""
    core = load_blink_core()
    return core.summarize_manual_review(events, missed, duration_sec, full_review)
