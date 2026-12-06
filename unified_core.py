"""统一采集核心：瞬目视频分析 + 语音任务分析 + 合并导出。

设计原则：
- 不改两套原始算法；只调用其公开函数；
- 统一工程自带 pdmm / pdvoice / blink_core / 模型文件，网页部署不依赖 C 盘绝对路径；
- 所有中间结果写到 unified_lab/data，最终 ZIP 同时包含 blink/ 与 voice/ 两个子目录。
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd

from pdmm.blink_v031 import DEFAULT_PARAMS, VERSION as BLINK_VERSION, analyze_video_v031, reviewed_summary, PROTOCOL
from pdmm.review import (
    default_review,
    load_review,
    metrics as review_metrics,
    save_review,
)
from pdvoice.audio import is_video_filename, load_audio_bytes
from pdvoice.config import (
    READING_SYLLABLES,
    RECORD_DB,
    TASK_ORDER,
    TASKS,
)
from pdvoice.report import build_zip_bytes
from pdvoice.store import RecordStore
from pdvoice.summary import session_feature_row
from pdvoice.tasks import AnalysisParams, analyse_audio
from pdvoice.trim import trim_audio

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
BLINK_DATA = DATA_ROOT / "blink_v031"
BLINK_UPLOAD = BLINK_DATA / "uploads"
BLINK_REVIEW = BLINK_DATA / "reviews"
SESSIONS_DIR = DATA_ROOT / "sessions"


def _safe_stem(name: str) -> str:
    stem = Path(name).stem
    stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in stem).strip("._")
    return (stem or "media")[:80]


def _sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def _candidate_csv(events: pd.DataFrame, out: Path) -> Path:
    candidates = events[events["v030_status"] != "duplicate_suppressed"].copy()
    candidates = candidates.sort_values("start_sec").reset_index(drop=True)
    candidates["event_number"] = range(1, len(candidates) + 1)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "review_candidates.csv"
    candidates.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def run_blink(
    video_bytes: bytes,
    filename: str,
    subject: dict,
    session: str,
    params: dict | None = None,
    protocol_self_report: bool = False,
    blink_context: dict | None = None,
    data_root: Path | None = None,
) -> dict:
    """保存视频、跑 Face Pass + V0.3.1、生成人工复核初始文件。"""
    if not video_bytes:
        raise ValueError("瞬目视频为空。")
    digest = hashlib.sha256(video_bytes).hexdigest()[:10]
    suffix = Path(filename).suffix.lower() or ".mp4"
    subject_id = str(subject.get("subject_id", "")).strip() or "anonymous"
    recording_id = _safe_stem(f"{subject_id}_{session}_{_safe_stem(filename)}")[:65] + "_" + digest
    blink_data = Path(data_root) / "blink_v031" if data_root is not None else BLINK_DATA
    blink_upload = blink_data / "uploads" if data_root is not None else BLINK_UPLOAD
    blink_review = blink_data / "reviews" if data_root is not None else BLINK_REVIEW
    blink_upload.mkdir(parents=True, exist_ok=True)
    video_path = blink_upload / f"{recording_id}{suffix}"
    if not video_path.exists():
        video_path.write_bytes(video_bytes)

    out = blink_data / recording_id
    out.mkdir(parents=True, exist_ok=True)
    p = {**DEFAULT_PARAMS, **dict(params or {})}
    face, frames, events, summary = analyze_video_v031(video_path, params=p)
    summary.update(protocol_id=PROTOCOL, protocol_self_report=bool(protocol_self_report), blink_context=dict(blink_context or {}))
    frames.to_csv(out / "frame_features.csv", index=False, encoding="utf-8-sig")
    events.to_csv(out / "blink_v031_events.csv", index=False, encoding="utf-8-sig")
    (out / "blink_v031_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    candidates_csv = _candidate_csv(events, out)

    blink_review.mkdir(parents=True, exist_ok=True)
    review_path = blink_review / f"{recording_id}_review.json"
    review_csv = blink_review / f"{recording_id}_review_events.csv"
    review = load_review(review_path, video_path, candidates_csv, out / "frame_features.csv")
    save_review(review, review_path, review_csv)

    return {
        "video_path": video_path,
        "digest": digest,
        "recording_id": recording_id,
        "face": face,
        "frames": frames,
        "events": events,
        "summary": summary,
        "review": review,
        "review_path": review_path,
        "review_csv": review_csv,
        "out": out,
        "size_mb": len(video_bytes) / 1024 / 1024,
        "params": dict(p),
        "subject": dict(subject),
        "session": session,
    }


def run_voice(
    files: dict[str, tuple[bytes, str]],
    subject: dict,
    session: str,
    trims: dict[str, tuple[float, float]] | None = None,
    params: AnalysisParams | None = None,
    data_root: Path | None = None,
    reading_text_status: str = 'unknown',
) -> tuple[list, dict[str, str]]:
    """逐任务分析语音；返回 (results, errors)。"""
    if not subject.get("subject_id"):
        raise ValueError("分析语音前必须填写受试者编号。")
    store = RecordStore(Path(data_root) / "runtime" / "voice_records.sqlite3" if data_root is not None else RECORD_DB)
    trims = trims or {}
    results = []
    errors: dict[str, str] = {}
    for task in TASK_ORDER:
        item = files.get(task)
        if not item:
            continue
        data, filename = item
        try:
            audio = load_audio_bytes(data, filename)
            full_duration = float(audio.duration_s)
            trim = trims.get(task)
            if trim:
                audio = trim_audio(audio, float(trim[0]), float(trim[1]))
            result = analyse_audio(
                audio,
                task,
                expected_syllables=READING_SYLLABLES if task == "reading" else None,
                reading_text_status=reading_text_status,
                params=params,
                session=session,
                trial=None,
                subject=subject,
            )
            result.params["source_media"] = "video" if is_video_filename(filename) else "audio"
            result.params["source_file_sha1"] = _sha1(data)
            result.params["upload_name"] = filename
            if trim:
                result.params["trim_applied"] = True
                result.params["trim_start_s"] = round(float(trim[0]), 3)
                result.params["trim_end_s"] = round(float(trim[1]), 3)
                result.params["source_duration_s"] = round(full_duration, 3)
            store.save(result)
            results.append(result)
        except Exception as exc:  # noqa: BLE001 - 单项失败不阻断其他任务
            errors[task] = str(exc)
    return results, errors


_KEY_VOICE_FIELDS = [
    "vowel_f0_median_hz", "vowel_jitter_local_pct", "vowel_shimmer_local_pct", "vowel_hnr_db",
    "vowel_o_f0_median_hz", "vowel_o_jitter_local_pct", "vowel_o_shimmer_local_pct", "vowel_o_hnr_db",
    "vowel_i_f0_median_hz", "vowel_i_jitter_local_pct", "vowel_i_shimmer_local_pct", "vowel_i_hnr_db",
    "reading_reading_text_status", "reading_reading_rate_eligible", "reading_reading_rate_syl_per_s", "reading_articulation_rate_syl_per_s", "reading_pause_ratio",
    "reading_f0_sd_st", "reading_intensity_sd_db",
    "ddk_ddk_rate_syl_per_s", "ddk_ddk_isi_cv_pct", "ddk_ddk_amplitude_cv_pct",
    "mpt_mpt_s", "mpt_intensity_slope_db_per_s",
]


def combined_summary_row(analysis: dict | None, voice_records: list, subject: dict, session: str) -> dict:
    row = {
        "subject_id": subject.get("subject_id", ""),
        "group": subject.get("group", ""),
        "age": subject.get("age", ""),
        "sex": subject.get("sex", ""),
        "med_state": subject.get("med_state", ""),
        "session": session,
        "blink_recording_id": "",
        "blink_confirmed_total": "",
        "blink_confirmed_complete": "",
        "blink_confirmed_partial": "",
        "blink_review_only": "",
        "blink_confirmed_rate_per_min": "",
        "blink_face_detection_ratio": "",
        "blink_reviewed_tp": "",
        "blink_reviewed_fp": "",
        "blink_reviewed_fn": "",
        "blink_reviewed_ppv": "",
        "blink_reviewed_recall": "",
        "blink_reviewed_f1": "",
    }
    # Stable columns even if no blink was collected.
    for key in ('detector_version','effective_observation_sec','duration_sec','valid_observation_ratio','effective_fps','timestamp_source','auto_rate_usable','confirmed_partial_fraction','mean_event_duration_sec','median_event_duration_sec','event_duration_cv_pct','mean_peak_closure_fraction','median_peak_closure_fraction','valid_ibi_count','mean_ibi_sec','median_ibi_sec','ibi_cv_pct','quality_flags','blink_context','protocol_id','protocol_self_report','timing_protocol_candidate','review_complete','reviewed_total','reviewed_complete','reviewed_partial','reviewed_rate_per_min_full_video','reviewed_rate_per_min_effective','reviewed_comparable_count','reviewed_effective_observation_sec','reviewed_same_segment_ibi_n','reviewed_same_segment_ibi_cv_pct','reviewed_auto_eligible','computable','reviewed_partial_fraction','reviewed_mean_duration_sec','reviewed_ibi_cv_pct','reviewed_valid_ibi_count','review_issue'):
        row['blink_'+key] = None
    if analysis:
        summary = analysis.get("summary", {})
        review = analysis.get("review", {})
        review_result = review_metrics(review) if review else {}
        row.update({
            "blink_recording_id": analysis.get("recording_id", ""),
            "blink_confirmed_total": summary.get("confirmed_total", ""),
            "blink_confirmed_complete": summary.get("confirmed_complete", ""),
            "blink_confirmed_partial": summary.get("confirmed_partial", ""),
            "blink_review_only": summary.get("review_only", ""),
            "blink_confirmed_rate_per_min": summary.get("confirmed_rate_per_min", ""),
            "blink_face_detection_ratio": summary.get("face_detection_ratio", ""),
            "blink_reviewed_tp": review_result.get("tp", ""),
            "blink_reviewed_fp": review_result.get("fp", ""),
            "blink_reviewed_fn": review_result.get("fn", ""),
            "blink_reviewed_ppv": review_result.get("ppv", ""),
            "blink_reviewed_recall": review_result.get("recall", ""),
            "blink_reviewed_f1": review_result.get("f1", ""),
        })
        for key in summary:
            if 'blink_'+key in row:
                row['blink_'+key] = summary[key]
        if review:
            row.update({'blink_'+key: value for key,value in reviewed_summary(review,analysis['frames'],summary).items()})
    if voice_records:
        voice_row = session_feature_row(voice_records, session=session, subject=subject)
        for key in _KEY_VOICE_FIELDS:
            row[f"voice_{key}"] = voice_row.get(key, "")
        row["voice_tasks_completed"] = voice_row.get("tasks_completed", "")
    return row


def build_combined_zip(
    analysis: dict | None,
    voice_records: list,
    subject: dict,
    session: str,
) -> bytes:
    """合并导出：voice/* 来自原语音 ZIP，blink/* 来自瞬目分析目录。"""
    if not analysis and not voice_records:
        raise ValueError("没有可导出的结果。")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as outer:
        if voice_records:
            voice_zip = build_zip_bytes(voice_records, subject)
            with zipfile.ZipFile(io.BytesIO(voice_zip)) as inner:
                for name in inner.namelist():
                    outer.writestr(f"voice/{name}", inner.read(name))

        if analysis:
            out = Path(analysis["out"])
            files = [
                (out / "blink_v031_events.csv", "blink_events.csv"),
                (out / "blink_v031_summary.json", "blink_summary.json"),
                (out / "frame_features.csv", "blink_frames.csv"),
                (out / "review_candidates.csv", "review_candidates.csv"),
                (Path(analysis["review_path"]), "blink_review.json"),
                (Path(analysis["review_csv"]), "blink_review_events.csv"),
            ]
            reviewed = reviewed_summary(analysis['review'], analysis['frames'], analysis['summary'])
            outer.writestr('blink/blink_reviewed_summary.json', json.dumps(reviewed,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8'))
            for source, target in files:
                if source.exists():
                    outer.writestr(f"blink/{target}", source.read_bytes())

        summary_row = combined_summary_row(analysis, voice_records, subject, session)
        outer.writestr(
            "combined_summary.json",
            json.dumps(summary_row, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
        )
        outer.writestr(
            "combined_summary.csv",
            pd.DataFrame([summary_row]).to_csv(index=False).encode("utf-8-sig"),
        )
        outer.writestr(
            "README.txt",
            (
                "PD Unified Lab 合并导出\n"
                f"受试者：{subject.get('subject_id', '')}\n"
                f"场次：{session}\n"
                f"瞬目版本：{BLINK_VERSION}\n"
                "语音版本：V0.3.2\n\n"
                "voice/  语音逐条指标、逐帧轨迹、报告、同场次汇总\n"
                "blink/  瞬目事件表、汇总、帧特征、人工复核 JSON/CSV\n"
                "combined_summary.csv  一行式合并摘要\n\n"
                "研究原型，不诊断帕金森病。\n"
            ).encode("utf-8"),
        )
    return buffer.getvalue()
