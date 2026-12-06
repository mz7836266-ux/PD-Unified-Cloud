"""Blink V0.2.2 事件级回归：原导出 vs 新适配层。

比较字段：start_sec、end_sec、duration_sec、event_class。
不修改任何阈值；不一致时只记录原因。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .blink_adapter import analyze_ear_frames, load_blink_core, params_from_summary

EVENT_FIELDS = ["start_sec", "end_sec", "duration_sec", "event_class"]


def load_case(case_dir: str | Path) -> dict:
    root = Path(case_dir)
    frame = pd.read_csv(root / "frame_level_EAR_and_closure.csv")
    events = pd.read_csv(root / "blink_events_with_manual_review.csv")
    summary = pd.read_csv(root / "summary.csv")
    return {"root": root, "frame": frame, "events": events, "summary": summary.iloc[0]}


def _match_events(original: pd.DataFrame, new: pd.DataFrame, window: float = 0.06):
    """按起始时间最近匹配；返回 (pairs, unmatched_original, unmatched_new)。"""
    original = original.sort_values("start_sec", kind="stable").reset_index(drop=True)
    new = new.sort_values("start_sec", kind="stable").reset_index(drop=True)
    used: set[int] = set()
    pairs: list[tuple[int, int]] = []
    unmatched_original: list[int] = []
    for i, row in original.iterrows():
        candidates = [
            j for j in range(len(new))
            if j not in used and abs(float(new.loc[j, "start_sec"]) - float(row["start_sec"])) <= window
        ]
        if not candidates:
            unmatched_original.append(int(i))
            continue
        j = min(candidates, key=lambda k: abs(float(new.loc[k, "start_sec"]) - float(row["start_sec"])))
        used.add(j)
        pairs.append((int(i), int(j)))
    unmatched_new = [j for j in range(len(new)) if j not in used]
    return original, new, pairs, unmatched_original, unmatched_new


def compare_events(original: pd.DataFrame, new: pd.DataFrame, tolerance: float = 1e-3) -> dict:
    original, new, pairs, unmatched_original, unmatched_new = _match_events(original, new)
    details: list[dict] = []
    start_ok = end_ok = class_ok = incl_ok = span_ok = 0
    max_start = max_end = max_incl = max_span = 0.0
    for i, j in pairs:
        a = original.loc[i]
        b = new.loc[j]
        ds = float(b["start_sec"]) - float(a["start_sec"])
        de = float(b["end_sec"]) - float(a["end_sec"])
        # 旧导出 duration_sec = 含首尾帧；新结果同时给 span 和 inclusive。
        old_duration = float(a["duration_sec"])
        new_inclusive = float(b.get("duration_sec_inclusive", b["duration_sec"]))
        new_span = float(b.get("duration_sec_span", b["duration_sec"]))
        di = new_inclusive - old_duration
        dsp = new_span - old_duration
        same_start = abs(ds) <= tolerance
        same_end = abs(de) <= tolerance
        same_class = str(a["event_class"]) == str(b["event_class"])
        same_incl = abs(di) <= tolerance
        same_span = abs(dsp) <= tolerance
        start_ok += int(same_start)
        end_ok += int(same_end)
        class_ok += int(same_class)
        incl_ok += int(same_incl)
        span_ok += int(same_span)
        max_start = max(max_start, abs(ds))
        max_end = max(max_end, abs(de))
        max_incl = max(max_incl, abs(di))
        max_span = max(max_span, abs(dsp))
        details.append({
            "original_event": int(a.get("event_number", i + 1)),
            "new_event": int(b.get("event_number", j + 1)),
            "original_start": float(a["start_sec"]),
            "new_start": float(b["start_sec"]),
            "start_delta": round(ds, 6),
            "original_end": float(a["end_sec"]),
            "new_end": float(b["end_sec"]),
            "end_delta": round(de, 6),
            "original_duration_inclusive": old_duration,
            "new_duration_inclusive": new_inclusive,
            "duration_inclusive_delta": round(di, 6),
            "new_duration_span": new_span,
            "duration_span_delta": round(dsp, 6),
            "start_frame": b.get("start_frame"),
            "end_frame": b.get("end_frame"),
            "duration_frames": b.get("duration_frames"),
            "original_class": str(a["event_class"]),
            "new_class": str(b["event_class"]),
            "start_match": same_start,
            "end_match": same_end,
            "class_match": same_class,
            "duration_inclusive_match": same_incl,
            "duration_span_match": same_span,
        })
    for i in unmatched_original:
        a = original.loc[i]
        details.append({
            "original_event": int(a.get("event_number", i + 1)), "new_event": None,
            "original_start": float(a["start_sec"]), "new_start": None,
            "start_delta": None, "original_end": float(a["end_sec"]), "new_end": None,
            "end_delta": None,
            "original_duration_inclusive": float(a["duration_sec"]),
            "new_duration_inclusive": None, "duration_inclusive_delta": None,
            "new_duration_span": None, "duration_span_delta": None,
            "start_frame": None, "end_frame": None, "duration_frames": None,
            "original_class": str(a["event_class"]), "new_class": None,
            "start_match": False, "end_match": False, "class_match": False,
            "duration_inclusive_match": False, "duration_span_match": False,
        })
    for j in unmatched_new:
        b = new.loc[j]
        details.append({
            "original_event": None, "new_event": int(b.get("event_number", j + 1)),
            "original_start": None, "new_start": float(b["start_sec"]),
            "start_delta": None, "original_end": None, "new_end": float(b["end_sec"]),
            "end_delta": None,
            "original_duration_inclusive": None,
            "new_duration_inclusive": float(b.get("duration_sec_inclusive", b["duration_sec"])),
            "duration_inclusive_delta": None,
            "new_duration_span": float(b.get("duration_sec_span", b["duration_sec"])),
            "duration_span_delta": None,
            "start_frame": b.get("start_frame"), "end_frame": b.get("end_frame"),
            "duration_frames": b.get("duration_frames"),
            "original_class": None, "new_class": str(b["event_class"]),
            "start_match": False, "end_match": False, "class_match": False,
            "duration_inclusive_match": False, "duration_span_match": False,
        })
    return {
        "original_count": int(len(original)),
        "new_count": int(len(new)),
        "matched_count": len(pairs),
        "unmatched_original": len(unmatched_original),
        "unmatched_new": len(unmatched_new),
        "start_match": start_ok,
        "end_match": end_ok,
        "class_match": class_ok,
        "duration_inclusive_match": incl_ok,
        "duration_span_match": span_ok,
        "duration_match": incl_ok,  # 兼容旧字段名：现在指含首尾帧口径
        "max_start_delta": round(max_start, 6),
        "max_end_delta": round(max_end, 6),
        "max_duration_inclusive_delta": round(max_incl, 6),
        "max_duration_span_delta": round(max_span, 6),
        "tolerance": tolerance,
        "details": details,
    }


def evaluate_case(case_dir: str | Path, segmentation: str, params: dict | None = None,
                  tolerance: float = 1e-3) -> dict:
    case = load_case(case_dir)
    chosen = dict(params) if params is not None else params_from_summary(
        case["summary"], segmentation=segmentation
    )
    if "segmentation" not in chosen:
        chosen["segmentation"] = segmentation
    fps = float(case["summary"]["fps"])
    width = int(case["summary"]["frame_width_px"])
    height = int(case["summary"]["frame_height_px"])
    frames, events, summary = analyze_ear_frames(
        case["frame"], fps, width, height, chosen
    )
    report = compare_events(case["events"], events, tolerance=tolerance)
    report.update({
        "case": Path(case_dir).name,
        "reference_software_version": str(case["summary"].get("software_version", "")),
        "new_software_version": str(summary.get("software_version", "")),
        "fps": fps,
        "frame_count": int(len(case["frame"])),
        "params": chosen,
    })
    return {"report": report, "events": events, "summary": summary, "case": case}


def direct_core_events(case_dir: str | Path, params: dict) -> pd.DataFrame:
    """用原 core 直接跑同一帧表，作为“适配层是否忠实”的对照。"""
    case = load_case(case_dir)
    core = load_blink_core()
    fps = float(case["summary"]["fps"])
    width = int(case["summary"]["frame_width_px"])
    height = int(case["summary"]["frame_height_px"])
    frame = case["frame"].copy()
    frame["face_detected"] = frame["face_detected"].astype(bool)
    _, events, _ = core.analyze_frame_data(frame, fps, width, height, **params)
    return events


def report_to_markdown(reports: list[dict]) -> str:
    lines = ["# Blink V0.2.2 事件级回归报告", ""]
    lines.append("| 用例 | 参考版本 | 原事件 | 新事件 | 匹配 | 开始 | 结束 | 类型 | 时长(含首尾) | 时长(跨度) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for report in reports:
        lines.append(
            f"| {report['case']} | {report['reference_software_version']} | "
            f"{report['original_count']} | {report['new_count']} | {report['matched_count']} | "
            f"{report['start_match']} | {report['end_match']} | {report['class_match']} | "
            f"{report['duration_inclusive_match']} | {report['duration_span_match']} |"
        )
    lines.append("")
    lines.append("> 原导出的 `duration_sec` 是“含首尾帧”口径；新结果同时保存 "
                 "`duration_sec_inclusive` 与 `duration_sec_span`，前者与旧导出一致，"
                 "后者是 end−start。未修改 Blink 核心算法。")
    return "\n".join(lines) + "\n"


def save_json(reports: list[dict], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(reports, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return target
