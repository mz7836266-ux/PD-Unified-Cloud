"""Face Pass → Blink Adapter 端到端流水线。"""
from __future__ import annotations

import json
from pathlib import Path

from .blink_adapter import analyze_ear_frames
from .config import VERSION
from .face_pass import FacePassResult, extract_face_pass
from .storage import DataStore


def analyze_video(video_path: str | Path, params: dict | None = None,
                  max_frames: int | None = None, progress_callback=None) -> dict:
    face = extract_face_pass(
        video_path, max_frames=max_frames, progress_callback=progress_callback
    )
    frames, events, summary = analyze_ear_frames(
        face.frames, face.fps, face.width, face.height, params=params, enrich=True
    )
    summary.update({
        "face_detection_ratio": face.face_detection_ratio,
        "face_timestamp_source": face.timestamp_source,
        "face_fps_nominal": face.fps_nominal,
        "face_fps_effective": face.fps,
        "face_model_sha256": face.model_sha256,
        "face_pass_software_version": VERSION,
        "blendshape_count": len(face.blendshape_names),
    })
    return {"face": face, "frames": frames, "events": events, "summary": summary}


def save_video_analysis(store: DataStore, clip_id: str, params: dict | None = None,
                        max_frames: int | None = None) -> dict:
    """完整端到端：原始视频 → Face Pass → analyze_frame_data → DataStore。"""
    clip = store.get_clip(clip_id)
    run = store.start_analysis(
        clip_id,
        "blink_video",
        f"pdmm {VERSION} / blink_core 0.2.2",
        params or {},
    )
    try:
        result = analyze_video(store.raw_path(clip), params, max_frames=max_frames)
        face: FacePassResult = result["face"]
        artifacts = face.artifacts()
        artifacts.update({
            "blink_events.csv": result["events"].to_csv(index=False).encode("utf-8-sig"),
            "blink_frames.csv": result["frames"].to_csv(index=False).encode("utf-8-sig"),
            "blink_summary.json": json.dumps(
                result["summary"], ensure_ascii=False, indent=2, default=str
            ).encode("utf-8"),
        })
        store.finish_analysis(
            run.analysis_id,
            artifacts,
            metadata={
                "face_detection_ratio": face.face_detection_ratio,
                "timestamp_source": face.timestamp_source,
                "blendshape_count": len(face.blendshape_names),
            },
        )
        return {
            "analysis_id": run.analysis_id,
            **result,
        }
    except Exception as exc:
        store.fail_analysis(run.analysis_id, str(exc))
        raise
