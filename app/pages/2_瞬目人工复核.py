"""PD Blink Lab V0.3.1 — 上传视频 + 自动分析 + 同一界面人工复核。

启动后为空，不预置视频、不自动分析。上传本地视频后手动点击分析，
再对 confirmed / review_only 候选逐条复核，标注独立保存。
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from pdmm.blink_v031 import (
    GUIDE, PROTOCOL, reviewed_summary,
    DEFAULT_PARAMS,
    VERSION,
    analyze_face_frames_v031,
    analyze_video_v031,
)
from pdmm.media_probe import find_tool
from pdmm.blink_ui import show_metrics, capture_context
from pdmm.review import (
    CONFIRMED_COMPLETE,
    CONFIRMED_PARTIAL,
    MANUAL_OPTIONS,
    NON_BLINK,
    UNCERTAIN,
    UNREVIEWED,
    add_missed_event,
    default_review,
    delete_missed_event,
    load_review,
    metrics,
    save_review,
    update_event,
)

from cloud_session import cloud_gate

# Assigned from the current session after page configuration.
DATA_ROOT = None



def _safe_stem(name: str) -> str:
    stem = Path(name).stem
    stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in stem).strip("._")
    return (stem or "video")[:80]


def _save_upload(upload) -> tuple[Path, str, int]:
    data = upload.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:10]
    suffix = Path(upload.name).suffix.lower() or ".mp4"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{_safe_stem(upload.name)[:65]}_{digest}{suffix}"
    if not path.exists():
        path.write_bytes(data)
    return path, digest, len(data)


def _recording_id(path: Path) -> str:
    # path 已经带 10 位内容哈希，直接作为稳定 recording_id。
    return _safe_stem(path.name)


def _candidate_csv(events: pd.DataFrame, out: Path) -> Path:
    # duplicate_suppressed 不是候选，不进入人工复核。
    candidates = events[events["v030_status"] != "duplicate_suppressed"].copy()
    candidates = candidates.sort_values("start_sec").reset_index(drop=True)
    candidates["event_number"] = range(1, len(candidates) + 1)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "review_candidates.csv"
    candidates.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _persist() -> None:
    analysis = st.session_state.get("analysis")
    if analysis:
        save_review(analysis["review"], analysis["review_path"], analysis["review_csv"])
        _write_feedback(analysis)


def _write_feedback(analysis: dict) -> None:
    """把本次复核落成错误案例表，后续批量优化直接使用，不需要手工整理。"""
    try:
        candidate_csv = analysis["out"] / "review_candidates.csv"
        if not candidate_csv.exists():
            return
        candidates = pd.read_csv(candidate_csv)
        candidates["event_id"] = candidates["event_number"].map(lambda n: f"E{int(n):02d}")
        candidates = candidates.drop(
            columns=["manual_label", "reviewer_id", "review_time", "notes"],
            errors="ignore",
        )
        manual = pd.DataFrame(analysis["review"]["events"])
        if manual.empty:
            return
        manual = manual[[
            "event_id", "manual_label", "manual_start_sec", "manual_end_sec",
            "reviewer_id", "review_time", "notes",
        ]]
        merged = candidates.merge(manual, on="event_id", how="left")
        merged["recording_id"] = analysis["recording_id"]
        merged["model_version"] = VERSION

        def error_type(row):
            manual_label = row.get("manual_label", UNREVIEWED)
            if manual_label in {CONFIRMED_COMPLETE, CONFIRMED_PARTIAL}:
                auto = str(row.get("event_class", ""))
                if auto.startswith("完整") and manual_label == CONFIRMED_PARTIAL:
                    return "TYPE_MISMATCH"
                if auto.startswith("部分") and manual_label == CONFIRMED_COMPLETE:
                    return "TYPE_MISMATCH"
                return "TP"
            if manual_label == NON_BLINK:
                return "FP"
            if manual_label == UNCERTAIN:
                return "UNCERTAIN"
            return "UNREVIEWED"

        merged["error_type"] = merged.apply(error_type, axis=1)
        missed = pd.DataFrame(analysis["review"].get("missed_events", []))
        if not missed.empty:
            missed["recording_id"] = analysis["recording_id"]
            missed["model_version"] = VERSION
            missed["error_type"] = "FN"
        feedback_dir = DATA_ROOT / "feedback"
        feedback_dir.mkdir(parents=True, exist_ok=True)
        merged.to_csv(
            feedback_dir / f"{analysis['recording_id']}_cases.csv",
            index=False, encoding="utf-8-sig",
        )
        if not missed.empty:
            missed.to_csv(
                feedback_dir / f"{analysis['recording_id']}_missed.csv",
                index=False, encoding="utf-8-sig",
            )
    except Exception:
        # 反馈表失败不能阻断人工标注保存。
        pass


def _overlap(a: dict, b: dict) -> float:
    a0, a1 = float(a["manual_start_sec"]), float(a["manual_end_sec"])
    b0, b1 = float(b["manual_start_sec"]), float(b["manual_end_sec"])
    return max(0.0, min(a1, b1) - max(a0, b0))


def _remap_manual(old_review: dict, new_review: dict) -> None:
    # Exact unique match only; ambiguous changes require fresh review.
    from pdmm.review import carry_forward_review
    carry_forward_review(old_review,new_review)
    new_review['full_review']=False


def _reanalyse(analysis: dict, params: dict) -> None:
    """用当前参数从 Face Pass 原始帧重算特征和事件。

    不能只对旧 frames 调 detect_blink_events_v030：baseline_quantile、
    baseline_window_sec、complete_mode 等参数是在帧特征/分类阶段生效的。
    """
    p = {**DEFAULT_PARAMS, **dict(params)}
    frames, events, summary = analyze_face_frames_v031(
        analysis["face"], params=p
    )
    summary.update(protocol_id=PROTOCOL, protocol_self_report=analysis["summary"].get("protocol_self_report",False), blink_context=analysis["summary"].get("blink_context",{}))
    summary["source_video"] = str(analysis["video_path"])
    out = analysis["out"]
    frames.to_csv(out / "frame_features.csv", index=False, encoding="utf-8-sig")
    events.to_csv(out / "blink_v031_events.csv", index=False, encoding="utf-8-sig")
    (out / "blink_v031_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    candidates_csv = _candidate_csv(events, out)
    new_review = default_review(
        analysis["video_path"], candidates_csv, out / "frame_features.csv"
    )
    _remap_manual(analysis["review"], new_review)
    save_review(new_review, analysis["review_path"], analysis["review_csv"])
    analysis["frames"] = frames
    analysis["events"] = events
    analysis["summary"] = summary
    analysis["review"] = new_review
    analysis["params"] = dict(p)
    st.session_state["current_event"] = (
        new_review["events"][0]["event_id"] if new_review["events"] else None
    )


def _clip(video: Path, event: dict, duration: float) -> Path | None:
    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        return None
    start = max(0.0, float(event["manual_start_sec"]) - 1.0)
    end = min(duration, float(event["manual_end_sec"]) + 1.0)
    if end <= start:
        end = min(duration, start + 2.0)
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    path = CLIP_DIR / f"{hashlib.sha256(str(video).encode()).hexdigest()[:12]}_{event['event_id']}_{start:.3f}_{end:.3f}.mp4"
    if not path.exists():
        subprocess.run(
            [str(ffmpeg), "-y", "-ss", f"{start:.3f}", "-i", str(video),
             "-t", f"{end - start:.3f}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-movflags", "+faststart", str(path)],
            capture_output=True, text=True,
        )
    return path if path.exists() else None


def _timeline(frames: pd.DataFrame, review: dict, current_id: str | None) -> bytes:
    fig, ax = plt.subplots(figsize=(16, 4.2), dpi=120)
    ax.plot(frames["time_sec"], frames["mean_ear"], color="#2ca02c", linewidth=0.8,
            label="Mean EAR")
    for event in review["events"]:
        is_current = event["event_id"] == current_id
        color = "#d62728" if is_current else "#ff7f0e"
        ax.axvspan(event["auto_start_sec"], event["auto_end_sec"], color=color,
                   alpha=0.30 if is_current else 0.14)
        ax.annotate(event["event_id"], (event["auto_start_sec"], 0.30),
                    fontsize=7, color=color, rotation=90, va="top")
    for event in review["missed_events"]:
        ax.axvspan(event["manual_start_sec"], event["manual_end_sec"],
                   color="#1f77b4", alpha=0.30)
        ax.annotate(event["event_id"], (event["manual_start_sec"], 0.30),
                    fontsize=7, color="#1f77b4", rotation=90, va="top")
    ax.set_xlim(0, float(frames["time_sec"].max()) + 0.1)
    ax.set_ylim(0, max(0.35, float(frames["mean_ear"].max()) + 0.05))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("EAR")
    ax.set_title("EAR and automatic candidates")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _start_analysis(upload, params: dict | None = None, protocol_self_report=False, blink_context=None) -> None:
    path, digest, size = _save_upload(upload)
    recording_id = _recording_id(path)
    out = DATA_ROOT / recording_id
    out.mkdir(parents=True, exist_ok=True)
    p = {**DEFAULT_PARAMS, **dict(params or {})}
    with st.spinner("Face Pass + V0.3.1 分析中…"):
        face, frames, events, summary = analyze_video_v031(path, params=p)
    summary.update(protocol_id=PROTOCOL, protocol_self_report=bool(protocol_self_report), blink_context=dict(blink_context or {}))
    frames.to_csv(out / "frame_features.csv", index=False, encoding="utf-8-sig")
    events.to_csv(out / "blink_v031_events.csv", index=False, encoding="utf-8-sig")
    (out / "blink_v031_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    candidates_csv = _candidate_csv(events, out)
    review_path = REVIEW_DIR / f"{recording_id}_review.json"
    review_csv = REVIEW_DIR / f"{recording_id}_review_events.csv"
    review = load_review(review_path, path, candidates_csv, out / "frame_features.csv")
    save_review(review, review_path, review_csv)
    st.session_state["analysis"] = {
        "video_path": path, "digest": digest, "recording_id": recording_id,
        "face": face, "frames": frames, "events": events, "summary": summary,
        "review": review, "review_path": review_path, "review_csv": review_csv,
        "out": out, "size_mb": size / 1024 / 1024, "params": dict(p),
    }
    st.session_state["current_event"] = review["events"][0]["event_id"] if review["events"] else None


def _render_detection_params() -> dict:
    """侧边栏参数面板：V0.2.2 全部检测参数 + V0.3.1 确认/复核层。

    控件 key 固定为 ``param_<key>``，首次打开用 DEFAULT_PARAMS 初始化；
    修改后由“开始分析”或“应用参数重新检测”统一取当前值。
    """
    for key, value in DEFAULT_PARAMS.items():
        st.session_state.setdefault(f"param_{key}", value)

    mode_labels = {
        "absolute": "按绝对闭合幅度（原 V0.2 定义）",
        "relative": "按本视频相对幅度",
        "cycle": "按是否完成闭合周期（幅度另计）",
    }

    with st.sidebar:
        st.header("分析参数")
        st.caption(
            "V0.2.2 峰值/基线/完整-部分参数 + V0.3.1 确认/复核层。"
            "控件范围沿用 V0.2.2，默认值保持 V0.3.1 当前口径；"
            "参数是工程阈值，不是临床标准，修改后需重新检测。"
        )
        with st.expander("V0.2.2 检测参数（峰值 / 基线 / 完整-部分）", expanded=False):
            st.slider(
                "部分幅度参考阈值（单帧支持/状态机）", 0.10, 0.50,
                step=0.01, key="param_partial_enter_threshold",
                help="单帧双眼支持与备用状态机使用；峰值检测还要求满足下面的峰值高度/突出度。",
            )
            st.slider(
                "峰值最低闭合幅度", 0.05, 0.40, step=0.01,
                key="param_peak_min_height",
            )
            st.slider(
                "峰值最低突出度", 0.03, 0.25, step=0.01,
                key="param_peak_min_prominence",
            )
            st.slider(
                "事件结束恢复阈值", 0.03, 0.20, step=0.01,
                key="param_release_threshold",
                help="相对闭合幅度下降到该值以下，才认为眼睛已恢复。",
            )
            mode = st.selectbox(
                "完整/部分判定方式",
                ["absolute", "relative", "cycle"],
                format_func=lambda value: mode_labels[value],
                key="param_complete_mode",
            )
            st.slider(
                "相对阈值（占本视频最大峰值）", 0.30, 0.90, step=0.05,
                key="param_complete_relative_ratio",
                disabled=(mode != "relative"),
            )
            st.slider(
                "完整瞬目：双眼平均闭合幅度", 0.05, 0.85, step=0.01,
                key="param_complete_mean_threshold",
                disabled=(mode != "absolute"),
            )
            st.slider(
                "完整瞬目：双眼同时闭合最低幅度", 0.05, 0.70, step=0.01,
                key="param_complete_each_eye_threshold",
                disabled=(mode == "cycle"),
            )
            st.slider(
                "睁眼基线分位数", 0.70, 0.97, step=0.01,
                key="param_baseline_quantile",
                help="对每只眼睛单独计算滚动高分位数，近似估计睁眼基线。",
            )
            st.slider(
                "基线滚动窗口（秒）", 2.0, 10.0, step=0.5,
                key="param_baseline_window_sec",
            )
            st.slider(
                "最小升幅（相对事件前基线）", 0.00, 0.25, step=0.01,
                key="param_min_rise",
                help="0 表示关闭。基线不稳的视频可调到 0.10–0.15，代价是浅瞬目也会被排除。",
            )
            st.slider(
                "最小瞬目锐度（突出度/秒）", 0.05, 1.00, step=0.05,
                key="param_min_sharpness",
            )
            st.slider(
                "最短候选持续时间（秒）", 0.02, 0.20, step=0.005,
                key="param_min_duration_sec", format="%.3f",
            )
            st.slider(
                "最长普通瞬目持续时间（秒）", 0.30, 2.00, step=0.05,
                key="param_max_duration_sec", format="%.2f",
            )
            st.slider(
                "结束确认帧数", 1, 4, step=1,
                key="param_release_frames",
                help="V0.3.1 使用峰值分割，该参数主要保留给 V0.2.2 状态机；峰值模式下不改变事件。",
            )

        with st.expander("V0.3.1 确认 / 复核层", expanded=False):
            st.slider(
                "确认 EAR 降幅", 0.00, 0.30, step=0.005,
                key="param_confirm_ear_drop", format="%.3f",
                help="低于该 EAR 降幅的候选不自动确认，只进入复核层。",
            )
            st.slider(
                "确认突出度", 0.00, 0.40, step=0.005,
                key="param_confirm_prominence", format="%.3f",
            )
            st.slider(
                "复核层峰值上限", 0.05, 0.50, step=0.01,
                key="param_review_max_peak", format="%.2f",
            )
            st.slider(
                "复核层 EAR 降幅下限", 0.00, 0.10, step=0.005,
                key="param_review_min_ear_drop", format="%.3f",
            )
            st.slider(
                "复核层突出度下限", 0.00, 0.20, step=0.005,
                key="param_review_min_prominence", format="%.3f",
            )
            st.slider(
                "复核层事件前噪声上限", 0.000, 0.050, step=0.001,
                key="param_review_max_pre_noise", format="%.3f",
            )

        with st.expander("高级：单帧支持 / 峰间距", expanded=False):
            st.slider(
                "单帧峰值阈值", 0.10, 0.50, step=0.01,
                key="param_single_frame_peak_threshold",
                help="原始单帧闭合幅度达到该值、且双眼都超过部分阈值时，保留为单帧复核候选。",
            )
            st.slider(
                "峰间最小间隔（秒）", 0.05, 0.50, step=0.01,
                key="param_min_peak_distance_sec",
            )

    return {
        key: st.session_state[f"param_{key}"] for key in DEFAULT_PARAMS
    }


st.set_page_config(page_title="PD Blink Lab — 视频 + 人工复核", page_icon="👁️", layout="wide")
DATA_ROOT = cloud_gate(st) / "blink_v031"
UPLOAD_DIR = DATA_ROOT / "uploads"
REVIEW_DIR = DATA_ROOT / "reviews"
CLIP_DIR = REVIEW_DIR / "clips"
st.title("👁️ PD Blink Lab — 上传视频 + 人工复核")
st.caption("瞬目 V0.3.1 · V0.2.2 全部检测参数可调｜上传视频 → Face Pass → 候选 → 人工逐条复核｜研究原型，不诊断 PD")
st.warning(
    "自动候选不是临床结论。请完整观看整段视频，补录漏检，逐条给出明确标签后，"
    "才计算 Recall/PPV/F1；未复核事件不会自动算作正确。"
)

# ---------------------------------------------------------------- upload
params = _render_detection_params()
analysis = st.session_state.get("analysis")
if not analysis:
    st.info(GUIDE)
    protocol_self_report = st.checkbox("确认按上述规范采集正式视频",key="page_blink_protocol")
    blink_context=capture_context(st,"page_blink")
    upload = st.file_uploader(
        "上传本地人脸视频（mp4 / mov / avi / mkv，建议 ≤200 MB）",
        type=["mp4", "mov", "avi", "mkv", "m4v"],
        key="new_video",
    )
    if upload is None:
        st.info("请选择一个本地视频。页面打开时不会自动加载任何视频，也不会自动分析。")
        st.caption("左侧栏“分析参数”含 V0.2.2 全部检测参数，可先调参，再点“开始分析这个视频”。")
        st.stop()
    st.video(upload.getvalue())
    st.caption(f"{upload.name}｜{len(upload.getvalue()) / 1024 / 1024:.1f} MB｜云端服务器处理")
    if st.button("开始分析这个视频", type="primary", use_container_width=True):
        try:
            _start_analysis(upload, params, protocol_self_report, blink_context)
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.exception(exc)
    st.stop()

review = analysis["review"]
face = analysis["face"]
frames = analysis["frames"]
events = analysis["events"]
summary = analysis["summary"]
out = analysis["out"]
duration = float(frames["time_sec"].max())
all_events = review["events"] + review["missed_events"]
current_id = st.session_state.get("current_event")
current = next((e for e in all_events if e["event_id"] == current_id), None)
if current is None and all_events:
    current = all_events[0]
    st.session_state["current_event"] = current["event_id"]

# ---------------------------------------------------------------- header + counts
head_l, head_r = st.columns([3, 1])
with head_l:
    st.subheader(f"当前视频：{analysis['recording_id']}")
    st.caption(f"人脸检出率 {face.face_detection_ratio * 100:.1f}%｜{duration:.1f} s｜"
               f"{analysis['size_mb']:.1f} MB｜{analysis['digest']}")
with head_r:
    if st.button("更换视频", use_container_width=True):
        st.session_state.pop("analysis", None)
        st.session_state.pop("current_event", None)
        st.rerun()

confirmed_now = events[events["v030_status"] == "confirmed"]
review_now = events[events["v030_status"] == "review_only"]
suppressed_now = events[events["v030_status"] == "duplicate_suppressed"]
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("自动确认瞬目", len(confirmed_now))
m2.metric("完整", int((confirmed_now["event_class"] == "完整瞬目候选").sum()))
m3.metric("部分", int((confirmed_now["event_class"] == "部分瞬目候选").sum()))
m4.metric("待复核候选", len(review_now))
m5.metric("全部候选", len(events) - len(suppressed_now))
st.markdown(
    f"**本次自动识别到 {len(confirmed_now)} 次瞬目**"
    f"（完整 {int((confirmed_now['event_class'] == '完整瞬目候选').sum())}、"
    f"部分 {int((confirmed_now['event_class'] == '部分瞬目候选').sum())}）；"
    f"另有 {len(review_now)} 个浅瞬目复核候选。"
)
_unreviewed = sum(1 for e in review["events"] if e.get("manual_label", UNREVIEWED) == UNREVIEWED)
st.caption(
    f"人工复核还剩 **{_unreviewed}** 个未复核。"
    "可用 1/2/3/4 快速标注并自动跳到下一个未复核，←/→ 只切换不保存。"
)

# ---------------------------------------------------------------- auto table before review
st.subheader("自动识别时间节点表（人工复核前）")
st.caption("这是程序在人工标注前给出的全部候选；先看时间节点，再逐条复核。"
           "duplicate_suppressed 是被重复抑制的内部候选，不列入。")
display_events = events[events["v030_status"] != "duplicate_suppressed"].copy()
display_events["事件"] = display_events["candidate_number"].map(lambda n: f"E{int(n):02d}")
display_events["状态"] = display_events["v030_status"].map({
    "confirmed": "确认",
    "review_only": "待复核",
    "duplicate_suppressed": "重复抑制",
}).fillna(display_events["v030_status"])
display_events["自动类型"] = display_events["event_class"]
display_events["manual_label"] = display_events["事件"].map({e["event_id"]:e["manual_label"] for e in review["events"]}).fillna(UNREVIEWED)
display_events["开始(s)"] = display_events["start_sec"].round(4)
display_events["结束(s)"] = display_events["end_sec"].round(4)
display_events["持续时间(s)"] = display_events["duration_sec"].round(4)
display_events["相对闭合幅度(%)"] = (display_events["peak_closure_mean"]*100).round(2)
display_events["EAR降幅"] = display_events["ear_drop"].round(4)
display_events["突出度"] = display_events["peak_prominence"].round(4)
auto_table = display_events[[
    "事件", "状态", "自动类型", "开始(s)", "结束(s)", "持续时间(s)",
    "相对闭合幅度(%)", "EAR降幅", "突出度", "frame_count", "v031_quality_flags", "manual_label",
]].rename(columns={"frame_count": "帧数", "manual_label": "人工标签"})
st.dataframe(
    auto_table,
    use_container_width=True,
    hide_index=True,
    height=min(420, 38 + 35 * len(auto_table)),
)
st.download_button(
    "下载自动识别时间节点表 CSV",
    display_events.to_csv(index=False).encode("utf-8-sig"),
    "blink_v031_auto_events.csv",
    "text/csv",
)

# ---------------------------------------------------------------- quick navigation
ids = [e["event_id"] for e in all_events]
if current_id not in ids and ids:
    current_id = ids[0]
    st.session_state["current_event"] = current_id
idx = ids.index(current_id) if current_id in ids else 0
id_to_event = {e["event_id"]: e for e in all_events}


def _event_label(eid: str) -> str:
    e = id_to_event[eid]
    return (f"{eid} | {float(e['manual_start_sec']):.2f}–"
            f"{float(e['manual_end_sec']):.2f}s | "
            f"{e.get('auto_label', '未检出')} | {e.get('manual_label', UNREVIEWED)}")


def _next_target(current_event_id: str) -> str | None:
    """优先跳到下一个未复核；全部复核完则顺序下一个。"""
    if not ids:
        return None
    start = ids.index(current_event_id)
    for offset in range(1, len(ids) + 1):
        eid = ids[(start + offset) % len(ids)]
        event = id_to_event[eid]
        if event.get("manual_label", UNREVIEWED) == UNREVIEWED:
            return eid
    return ids[(start + 1) % len(ids)]


st.markdown("**快捷跳转**")
nav1, nav2, nav3 = st.columns([1, 3, 1])
with nav1:
    if st.button("← 上一个", shortcut="ArrowLeft", disabled=idx <= 0,
                 use_container_width=True):
        st.session_state["current_event"] = ids[idx - 1]
        st.rerun()
with nav2:
    chosen = st.selectbox(
        "跳转到事件", ids, index=idx, format_func=_event_label,
        label_visibility="collapsed",
    )
    if chosen != current_id:
        st.session_state["current_event"] = chosen
        st.rerun()
with nav3:
    if st.button("下一个 →", shortcut="ArrowRight", disabled=idx >= len(ids) - 1,
                 use_container_width=True):
        st.session_state["current_event"] = ids[idx + 1]
        st.rerun()
st.caption("快捷键：← / → 切换事件；下方“保存并下一个”可用 S。")

with st.expander("完整原视频（默认收起）", expanded=False):
    st.video(analysis["video_path"].read_bytes(), format="video/mp4", width=520)

# ---------------------------------------------------------------- current event
if current is not None:
    st.divider()
    st.subheader(f"事件 {current['event_id']}")
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("自动类型", current.get("auto_label", "未检出"))
    a2.metric("自动开始", f"{float(current.get('auto_start_sec') or 0):.3f}s"
              if current.get("auto_start_sec") is not None else "—")
    a3.metric("自动结束", f"{float(current.get('auto_end_sec') or 0):.3f}s"
              if current.get("auto_end_sec") is not None else "—")
    a4.metric("持续时间", f"{float(current.get('auto_duration_sec') or 0):.3f}s"
              if current.get("auto_duration_sec") is not None else "—")
    status = "人工补录" if current["event_id"].startswith("M") else (
        "V0.3.1 confirmed" if current.get("auto_label", "").startswith(("完整", "部分"))
        else "V0.3.1 review_only"
    )
    a5.metric("来源", status)

    clip_col, form_col = st.columns([0.8, 1.2])
    with clip_col:
        clip = _clip(analysis["video_path"], current, duration)
        if clip:
            st.video(
                clip.read_bytes(), format="video/mp4",
                autoplay=True, loop=True, muted=True, width=330,
            )
            st.caption("事件前后约 1 秒｜自动循环播放（静音）；切换事件会重新开始。")
        else:
            st.info("片段未生成；可直接看上方完整视频。")

    with form_col:
        st.markdown("**人工标注**")
        start_value = float(current["manual_start_sec"])
        end_value = float(current["manual_end_sec"])
        manual_start = st.number_input(
            "人工开始（秒）", min_value=0.0, max_value=duration, value=start_value,
            step=0.01, format="%.3f", key=f"start_{current['event_id']}",
        )
        manual_end = st.number_input(
            "人工结束（秒）", min_value=0.0, max_value=duration, value=end_value,
            step=0.01, format="%.3f", key=f"end_{current['event_id']}",
        )
        label_value = current.get("manual_label", UNREVIEWED)
        if label_value not in MANUAL_OPTIONS:
            label_value = UNREVIEWED
        manual_label = st.selectbox(
            "人工标签", MANUAL_OPTIONS, index=MANUAL_OPTIONS.index(label_value),
            key=f"label_{current['event_id']}",
        )
        notes = st.text_area(
            "备注", value=current.get("notes", ""), height=70,
            key=f"notes_{current['event_id']}",
        )
        reviewer = st.session_state.get("reviewer", "")

        def _apply_current() -> None:
            update_event(review, current["event_id"], manual_label,
                         float(manual_start), float(manual_end), notes, reviewer)
            _persist()

        if st.button("保存该事件", type="primary", use_container_width=True):
            try:
                _apply_current()
                st.success("已保存到独立人工标注文件；自动结果未改动。")
            except ValueError as exc:
                st.error(str(exc))
        if st.button("保存并下一个 (S)", shortcut="s", use_container_width=True):
            try:
                _apply_current()
                nxt = _next_target(current["event_id"])
                if nxt:
                    st.session_state["current_event"] = nxt
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

        st.markdown("**快速标注并跳转**")
        st.caption("1 完整 / 2 部分 / 3 非瞬目 / 4 不确定；保存当前人工起止后跳到下一个未复核。")
        q1, q2, q3, q4 = st.columns(4)
        quick = [
            (q1, "确认完整 (1)", CONFIRMED_COMPLETE, "1"),
            (q2, "确认部分 (2)", CONFIRMED_PARTIAL, "2"),
            (q3, "非瞬目 (3)", NON_BLINK, "3"),
            (q4, "不确定 (4)", UNCERTAIN, "4"),
        ]
        for col, label, value, shortcut in quick:
            if col.button(label, shortcut=shortcut, use_container_width=True):
                try:
                    update_event(
                        review, current["event_id"], value,
                        float(manual_start), float(manual_end), notes, reviewer,
                    )
                    _persist()
                    nxt = _next_target(current["event_id"])
                    if nxt:
                        st.session_state["current_event"] = nxt
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        if current["event_id"].startswith("M"):
            if st.button("删除此人工补录", use_container_width=True):
                delete_missed_event(review, current["event_id"])
                st.session_state["current_event"] = (
                    review["events"][0]["event_id"] if review["events"] else None
                )
                _persist()
                st.rerun()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("复核进度")
    reviewer = st.text_input("复核者编号", value=review.get("reviewer_id", ""),
                             placeholder="如 R01")
    st.session_state["reviewer"] = reviewer
    reviewed = sum(1 for e in review["events"]
                   if e["manual_label"] in {CONFIRMED_COMPLETE, CONFIRMED_PARTIAL, NON_BLINK})
    st.metric("候选已明确复核", f"{reviewed}/{len(review['events'])}")
    st.metric("人工补录漏检", str(len(review["missed_events"])))
    st.progress(reviewed / max(len(review["events"]), 1))
    full_review = st.checkbox(
        "我已完整观看整段视频，并补录所有漏检",
        value=bool(review.get("full_review", False)),
        key="full_review_"+hashlib.sha256(repr((analysis["recording_id"], [(e["auto_start_sec"],e["auto_end_sec"],e.get("auto_status")) for e in review["events"]], [(e["event_id"],e["manual_start_sec"],e["manual_end_sec"]) for e in review["missed_events"]])).encode()).hexdigest()[:16],
    )
    if bool(review.get("full_review", False)) != bool(full_review):
        review["full_review"] = bool(full_review)
        review["reviewer_id"] = reviewer.strip()
        _persist()
    if st.button("保存复核声明与进度", type="primary", use_container_width=True):
        review["reviewer_id"] = reviewer.strip()
        review["full_review"] = bool(full_review)
        _persist()
        st.success("已保存。")
    st.caption(f"标注：`{analysis['review_path'].name}`")
    st.caption("自动事件和原始视频不会被覆盖。")

    st.divider()
    st.caption("检测参数在左侧上方。修改后点“应用参数重新检测”；仅保留唯一且完全一致的候选时间和类型对应的标注；候选改变时需重新复核，整段完成声明会重置。")
    if any(params.get(key) != analysis.get("params", {}).get(key) for key in DEFAULT_PARAMS):
        st.warning("参数已修改，尚未应用。点下方按钮重新检测后才会生效。")
    if st.button("应用参数重新检测", type="primary", use_container_width=True):
        try:
            _reanalyse(analysis, params)
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.exception(exc)
    if st.button("恢复默认参数并重新检测", use_container_width=True):
        try:
            for key, value in DEFAULT_PARAMS.items():
                st.session_state[f"param_{key}"] = value
            _reanalyse(analysis, dict(DEFAULT_PARAMS))
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.exception(exc)

# ---------------------------------------------------------------- add missed
st.divider()
st.subheader("补录程序漏检的瞬目")
with st.form("missed_form", clear_on_submit=True):
    c1, c2, c3 = st.columns(3)
    ms = c1.number_input("开始（秒）", min_value=0.0, max_value=duration, value=0.0,
                         step=0.01, format="%.3f")
    me = c2.number_input("结束（秒）", min_value=0.0, max_value=duration, value=min(0.3,duration),
                         step=0.01, format="%.3f")
    ml = c3.selectbox("类型", [CONFIRMED_COMPLETE, CONFIRMED_PARTIAL])
    mn = st.text_input("备注")
    if st.form_submit_button("添加漏检事件"):
        try:
            reviewer = st.session_state.get("reviewer", "")
            eid = add_missed_event(review, ml, float(ms), float(me), mn, reviewer)
            _persist()
            st.session_state["current_event"] = eid
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

# ---------------------------------------------------------------- timeline
st.divider()
st.subheader("完整时间轴与 EAR")
st.image(_timeline(frames, review, current_id), use_container_width=True)
st.caption("橙色：自动候选；红色：当前事件；蓝色：人工补录。")

# ---------------------------------------------------------------- quality
st.divider()
st.subheader("人工复核质量")
show_metrics(st, analysis, manual=True)
result = metrics(review)
q1, q2, q3, q4 = st.columns(4)
q1.metric("TP", result["tp"])
q2.metric("FP", result["fp"])
q3.metric("FN（补录）", result["fn"])
q4.metric("未复核/不确定", f"{result['unreviewed']}/{result['uncertain']}")
if not result["detection_complete"]:
    st.info(result["reason"])
else:
    m1, m2, m3 = st.columns(3)
    m1.metric("PPV", f"{result['ppv'] * 100:.1f}%" if result["ppv"] is not None else "—")
    m2.metric("Recall", f"{result['recall'] * 100:.1f}%" if result["recall"] is not None else "—")
    m3.metric("F1", f"{result['f1'] * 100:.1f}%" if result["f1"] is not None else "—")
    st.caption("此处PPV/Recall/F1评价全部候选（含待复核候选），不是自动确认层的准确率；Recall分母包含人工补录。")
st.caption("候选层类型分类准确率只对自动类型为完整/部分、且人工确认的 TP 计算；"
           "没有自动完整/部分分类的浅瞬目候选不进入类型分母。")

st.download_button("导出人工复核后汇总 JSON", json.dumps(reviewed_summary(review,frames,summary),ensure_ascii=False,indent=2,allow_nan=False), f"{analysis['recording_id']}_reviewed_summary.json", "application/json")
st.download_button(
    "导出当前人工标注 CSV",
    analysis["review_csv"].read_bytes(),
    f"{analysis['recording_id']}_review_events.csv",
    "text/csv",
)
feedback_csv = DATA_ROOT / "feedback" / f"{analysis['recording_id']}_cases.csv"
if feedback_csv.exists():
    st.download_button(
        "下载本次错误案例表（供后续批量优化）",
        feedback_csv.read_bytes(),
        f"{analysis['recording_id']}_cases.csv",
        "text/csv",
    )
st.caption(f"版本 {VERSION}；V0.2.2 原核心未修改；研究原型，不诊断帕金森病。")
