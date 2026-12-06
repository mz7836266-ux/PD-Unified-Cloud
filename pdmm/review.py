"""Blink 人工复核：独立标注文件、进度恢复、检测/分类分开评价。

自动事件表和原始视频只读；人工结果写入 data/real/review/。
"""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

UNREVIEWED = "未复核"
CONFIRMED_COMPLETE = "确认完整瞬目"
CONFIRMED_PARTIAL = "确认部分瞬目"
NON_BLINK = "非瞬目"
UNCERTAIN = "不确定"
MANUAL_OPTIONS = [UNREVIEWED, CONFIRMED_COMPLETE, CONFIRMED_PARTIAL, NON_BLINK, UNCERTAIN]
DEFINITIVE = {CONFIRMED_COMPLETE, CONFIRMED_PARTIAL, NON_BLINK}

AUTO_COMPLETE = "完整瞬目候选"
AUTO_PARTIAL = "部分瞬目候选"


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def recording_id_from_video(video_path: str | Path) -> str:
    return Path(video_path).stem


def _short_label(auto_label: str) -> str:
    if auto_label == AUTO_COMPLETE:
        return "完整候选"
    if auto_label == AUTO_PARTIAL:
        return "部分候选"
    return auto_label or "未检出"


def load_auto_events(events_csv: str | Path) -> list[dict]:
    path = Path(events_csv)
    df = pd.read_csv(path)
    events: list[dict] = []
    for _, row in df.iterrows():
        number = int(row["event_number"])
        events.append({
            "event_id": f"E{number:02d}",
            "auto_label": str(row["event_class"]),
            "auto_status": str(row.get("v030_status", "unknown")),
            "auto_start_sec": float(row["start_sec"]),
            "auto_end_sec": float(row["end_sec"]),
            "auto_duration_sec": float(row["duration_sec"]),
            "manual_label": UNREVIEWED,
            "manual_start_sec": float(row["start_sec"]),
            "manual_end_sec": float(row["end_sec"]),
            "reviewer_id": "",
            "review_time": "",
            "notes": "",
        })
    return events


def default_review(video_path: str | Path, auto_events_csv: str | Path,
                   face_frames_csv: str | Path | None = None) -> dict:
    events = load_auto_events(auto_events_csv)
    return {
        "recording_id": recording_id_from_video(video_path),
        "video_path": str(video_path),
        "auto_events_csv": str(auto_events_csv),
        "face_frames_csv": str(face_frames_csv) if face_frames_csv else "",
        "reviewer_id": "",
        "full_review": False,
        "events": events,
        "missed_events": [],
        "created_at": now_iso(),
        "updated_at": now_iso(),
    }


def load_review(review_path: str | Path, video_path: str | Path,
                auto_events_csv: str | Path,
                face_frames_csv: str | Path | None = None) -> dict:
    path = Path(review_path)
    base = default_review(video_path, auto_events_csv, face_frames_csv)
    if not path.exists():
        return base
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return base
    carry_forward_review(data, base)
    return base


def carry_forward_review(old, base):
    def key(e):
        return (e.get('auto_start_sec'), e.get('auto_end_sec'), e.get('auto_label'), e.get('auto_status'))
    old_groups = {}
    new_groups = {}
    for e in old.get('events', []): old_groups.setdefault(key(e), []).append(e)
    for e in base.get('events', []): new_groups.setdefault(key(e), []).append(e)
    same = set(old_groups)==set(new_groups) and all(len(old_groups[k])==len(new_groups[k])==1 for k in new_groups)
    for k, es in new_groups.items():
        if len(es)==1 and len(old_groups.get(k, []))==1:
            for field in ('manual_label','manual_start_sec','manual_end_sec','reviewer_id','review_time','notes'):
                if field in old_groups[k][0]: es[0][field]=old_groups[k][0][field]
    # Missed events may become candidates after redetection. Preserve only when not overlapping any candidate.
    base['missed_events'] = [e for e in old.get('missed_events',[]) if not any(min(e['manual_end_sec'],a['auto_end_sec'])>max(e['manual_start_sec'],a['auto_start_sec']) for a in base['events'])] if not same else list(old.get('missed_events', []))
    base['reviewer_id']=old.get('reviewer_id','')
    base['full_review']=bool(old.get('full_review',False)) and same
    base['created_at']=old.get('created_at',base['created_at'])
    base['updated_at']=old.get('updated_at',base['updated_at'])


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def review_rows(review: dict) -> list[dict]:
    rows = []
    for event in review["events"]:
        rows.append({
            "recording_id": review["recording_id"],
            "event_id": event["event_id"],
            "auto_label": event["auto_label"],
            "manual_label": event["manual_label"],
            "manual_start_sec": event["manual_start_sec"],
            "manual_end_sec": event["manual_end_sec"],
            "reviewer_id": event["reviewer_id"],
            "review_time": event["review_time"],
            "notes": event["notes"],
            "auto_start_sec": event["auto_start_sec"],
            "auto_end_sec": event["auto_end_sec"],
            "is_missed": False,
        })
    for event in review["missed_events"]:
        rows.append({
            "recording_id": review["recording_id"],
            "event_id": event["event_id"],
            "auto_label": event.get("auto_label", "未检出"),
            "manual_label": event["manual_label"],
            "manual_start_sec": event["manual_start_sec"],
            "manual_end_sec": event["manual_end_sec"],
            "reviewer_id": event["reviewer_id"],
            "review_time": event["review_time"],
            "notes": event["notes"],
            "auto_start_sec": "",
            "auto_end_sec": "",
            "is_missed": True,
        })
    return rows


def save_review(review: dict, review_path: str | Path,
                csv_path: str | Path | None = None) -> Path:
    review["updated_at"] = now_iso()
    path = Path(review_path)
    _atomic_write(path, json.dumps(review, ensure_ascii=False, indent=2).encode("utf-8"))
    if csv_path:
        rows = review_rows(review)
        columns = list(rows[0].keys()) if rows else [
            "recording_id", "event_id", "auto_label", "manual_label",
            "manual_start_sec", "manual_end_sec", "reviewer_id", "review_time",
            "notes", "auto_start_sec", "auto_end_sec", "is_missed",
        ]
        buffer = []
        import io
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        _atomic_write(Path(csv_path), text.getvalue().encode("utf-8-sig"))
    return path


def validate_interval(start: float, end: float, duration_s: float) -> None:
    if not (0 <= start < end <= duration_s + 0.00011):
        raise ValueError(f"时间范围无效：{start}–{end} s（视频 {duration_s:.2f} s）")


def update_event(review: dict, event_id: str, manual_label: str,
                 manual_start_sec: float, manual_end_sec: float,
                 notes: str, reviewer_id: str) -> None:
    if manual_label not in MANUAL_OPTIONS:
        raise ValueError("未知人工标签。")
    validate_interval(float(manual_start_sec), float(manual_end_sec), _duration(review))
    target = next((event for event in review["events"] if event["event_id"] == event_id), None)
    if target is None:
        target = next((event for event in review["missed_events"] if event["event_id"] == event_id), None)
    if target is None:
        raise ValueError(f"事件不存在：{event_id}")
    target.update({
        "manual_label": manual_label,
        "manual_start_sec": round(float(manual_start_sec), 4),
        "manual_end_sec": round(float(manual_end_sec), 4),
        "notes": notes,
        "reviewer_id": reviewer_id,
        "review_time": now_iso(),
    })
    review["reviewer_id"] = reviewer_id


def add_missed_event(review: dict, manual_label: str, start: float, end: float,
                     notes: str, reviewer_id: str) -> str:
    if manual_label not in {CONFIRMED_COMPLETE, CONFIRMED_PARTIAL}:
        raise ValueError("补录事件只能是完整或部分瞬目。")
    validate_interval(float(start), float(end), _duration(review))
    for e in review.get('events',[]) + review.get('missed_events',[]):
        if e['manual_label'] in {CONFIRMED_COMPLETE,CONFIRMED_PARTIAL} and min(end,e['manual_end_sec'])>max(start,e['manual_start_sec'])+.00011:
            raise ValueError('与已确认事件重叠，请先检查是否重复补录。')
    numbers = []
    for event in review["missed_events"]:
        try:
            numbers.append(int(event["event_id"].lstrip("M")))
        except ValueError:
            continue
    event_id = f"M{max(numbers, default=0) + 1:03d}"
    review["missed_events"].append({
        "event_id": event_id,
        "auto_label": "未检出（人工补录）",
        "manual_label": manual_label,
        "manual_start_sec": round(float(start), 4),
        "manual_end_sec": round(float(end), 4),
        "reviewer_id": reviewer_id,
        "review_time": now_iso(),
        "notes": notes,
    })
    review["reviewer_id"] = reviewer_id
    review["full_review"] = False
    return event_id


def delete_missed_event(review: dict, event_id: str) -> None:
    review["missed_events"] = [
        event for event in review["missed_events"] if event["event_id"] != event_id
    ]


def _duration(review: dict) -> float:
    # 优先从 face_frames 读取；没有时用自动事件最大结束时间 + 1 秒。
    face_path = review.get("face_frames_csv")
    if face_path and Path(face_path).exists():
        try:
            frame = pd.read_csv(face_path, usecols=["time_sec"])
            return float(frame["time_sec"].max())
        except Exception:
            pass
    ends = [float(event["auto_end_sec"]) for event in review.get("events", [])]
    return max(ends, default=0.0) + 1.0


def metrics(review: dict) -> dict:
    auto_events = review.get("events", [])
    missed = review.get("missed_events", [])
    labels = [event["manual_label"] for event in auto_events]
    unreviewed = sum(1 for label in labels if label == UNREVIEWED)
    uncertain = sum(1 for label in labels if label == UNCERTAIN)
    reviewed = sum(1 for label in labels if label in DEFINITIVE)
    tp = sum(1 for label in labels if label in {CONFIRMED_COMPLETE, CONFIRMED_PARTIAL})
    fp = sum(1 for label in labels if label == NON_BLINK)
    fn = len(missed)
    detection_complete = bool(review.get("full_review")) and unreviewed == 0 and uncertain == 0

    # 分类准确率只在 TP 中计算：自动类型 vs 人工类型。
    confusion = {
        AUTO_COMPLETE: {CONFIRMED_COMPLETE: 0, CONFIRMED_PARTIAL: 0},
        AUTO_PARTIAL: {CONFIRMED_COMPLETE: 0, CONFIRMED_PARTIAL: 0},
    }
    type_correct = 0
    type_total = 0
    for event in auto_events:
        manual = event["manual_label"]
        auto = event["auto_label"]
        if manual not in {CONFIRMED_COMPLETE, CONFIRMED_PARTIAL}:
            continue
        if auto not in confusion:
            continue
        confusion[auto][manual] += 1
        type_total += 1
        expected = CONFIRMED_COMPLETE if auto == AUTO_COMPLETE else CONFIRMED_PARTIAL
        if manual == expected:
            type_correct += 1

    result = {
        "detection_complete": detection_complete,
        "reason": "",
        "auto_total": len(auto_events),
        "reviewed_auto": reviewed,
        "unreviewed": unreviewed,
        "uncertain": uncertain,
        "missed_events": len(missed),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "ppv": None,
        "recall": None,
        "f1": None,
        "type_total": type_total,
        "type_correct": type_correct,
        "type_errors": type_total - type_correct,
        "type_accuracy": None,
        "confusion": confusion,
    }
    if not review.get("full_review"):
        result["reason"] = "尚未声明完成整段视频复核；不能计算 Recall/PPV/F1。"
        return result
    if unreviewed or uncertain:
        result["reason"] = (
            f"仍有 {unreviewed} 个候选未复核、{uncertain} 个不确定；"
            "必须逐条给出明确标签后才能计算。"
        )
        return result
    if tp + fp > 0:
        result["ppv"] = tp / (tp + fp)
    if tp + fn > 0:
        result["recall"] = tp / (tp + fn)
    if result["ppv"] is not None and result["recall"] is not None and (result["ppv"] + result["recall"]) > 0:
        result["f1"] = 2 * result["ppv"] * result["recall"] / (result["ppv"] + result["recall"])
    if type_total:
        result["type_accuracy"] = type_correct / type_total
    return result
