"""PD Unified Lab — 一次采集：瞬目视频 + 语音任务 + 合并导出。

多页结构：
- 本页：统一上传、自动分析、合并导出；
- pages/2_瞬目人工复核.py：原 V0.3.2 瞬目复核页（参数、事件片段、时间轴）；
- pages/3_语音分析与汇总.py：原语音 V0.3.2 页（录音/上传、裁剪、汇总）。

云端开发测试版：文件上传至服务器，结果保存在当前会话的独立临时目录。
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pdvoice.config import (
    KEY_METRICS,
    METRIC_LABELS,
    READING_PASSAGE,
    READING_SYLLABLES,
    RECORD_DB,
    TASK_ORDER,
    TASKS,
    VERSION as VOICE_VERSION,
)
from pdvoice.store import RecordStore
from pdvoice.summary import latest_per_task, session_feature_row
from pdmm.blink_v031 import VERSION as BLINK_VERSION, GUIDE
from pdmm.blink_ui import show_metrics, capture_context
from unified_core import (
    BLINK_DATA,
    build_combined_zip,
    combined_summary_row,
    run_blink,
    run_voice,
)

st.set_page_config(page_title="PD Unified Lab", page_icon="🧠", layout="wide")
from cloud_session import cloud_gate
cloud_root = cloud_gate(st)
RECORD_DB = cloud_root / "runtime" / "voice_records.sqlite3"

AUDIO_TYPES = ["wav", "mp3", "m4a", "ogg", "flac", "aac", "opus", "wma"]
VIDEO_TYPES = ["mp4", "m4v", "mov", "mkv", "avi", "webm", "wmv", "flv", "3gp", "mts", "m2ts"]
MEDIA_TYPES = AUDIO_TYPES + VIDEO_TYPES

st.title("🧠 PD Unified Lab — 瞬目 + 语音统一采集")
st.caption("云端开发测试版 V0.1.1-cloud.1 · 上传至远程服务器分析 · 仅供开发测试")
st.caption(
    f"一次上传瞬目视频与语音任务 → 自动分析 → 合并导出｜"
    f"Blink V{BLINK_VERSION} · Voice V{VOICE_VERSION}｜研究原型，不诊断 PD"
)
st.warning(
    "本工具仅用于科研与算法开发，不诊断或排除帕金森病。真实患者视频/录音包含生物特征，"
    "必须遵循伦理、知情同意与医院数据安全要求；**不要上传到未经批准的公共云**。"
)

with st.sidebar:
    st.header("受试者信息")
    subject_id = st.text_input("受试者编号", key="subject_id_input", placeholder="如 P001")
    group = st.selectbox("分组", ["未标注", "PD", "ET", "对照", "其他"], key="group_input")
    age = st.number_input("年龄", 0, 120, 0, 1, key="age_input")
    sex = st.selectbox("性别", ["未填写", "男", "女"], key="sex_input")
    med_state = st.selectbox("药物状态", ["未填写", "开期", "关期"], key="med_state_input")
    session = st.selectbox("场次", ["s1", "s2"], key="session_input")
    subject = {
        "subject_id": subject_id.strip(),
        "group": group,
        "age": int(age) if age else "",
        "sex": sex,
        "med_state": med_state,
    }
    st.divider()
    st.markdown("**分页功能**")
    st.page_link("pages/2_瞬目人工复核.py", label="瞬目人工复核（参数/事件/时间轴）")
    st.page_link("pages/3_语音分析与汇总.py", label="语音分析与汇总（录音/裁剪/导出）")
    st.caption("主页负责一次上传和合并导出；需要细调时进入对应分页。")

if not subject["subject_id"]:
    st.info("请先在左侧填写受试者编号，再上传视频和语音。")
    st.stop()

store = RecordStore(RECORD_DB)
try:
    all_voice_records = store.load_subject(subject["subject_id"])
except Exception as exc:  # noqa: BLE001
    st.error(str(exc))
    all_voice_records = []
voice_records = [r for r in all_voice_records if (r.session or "s1") == session]
blink_analysis = st.session_state.get("analysis")
if blink_analysis and (
    blink_analysis.get("subject", {}).get("subject_id") != subject["subject_id"]
    or blink_analysis.get("session") != session
):
    st.warning("当前会话中的瞬目分析属于其他受试者/场次，未计入本次导出。")
    blink_analysis = None

top1, top2, top3 = st.columns(3)
top1.metric("瞬目结果", "已完成" if blink_analysis else "未分析")
top2.metric("语音任务", f"{len(latest_per_task(voice_records, session=session))}/6")
top3.metric("当前场次", session)

tab_collect, tab_export = st.tabs(["① 一次上传与自动分析", "② 合并导出"])

with tab_collect:
    st.subheader("A. 瞬目视频")
    st.caption(
        "上传受试者静息/自然状态的人脸视频。程序跑 Face Pass + Blink V0.3.2 自动检测；"
        "需要逐条人工复核时，进入“瞬目人工复核”分页。"
    )
    st.info(GUIDE)
    blink_protocol = st.checkbox("确认按上述规范采集正式视频", key="main_blink_protocol")
    blink_context = capture_context(st,"main_blink")
    blink_upload = st.file_uploader(
        "上传瞬目视频（mp4 / mov / mkv / avi / m4v）",
        type=VIDEO_TYPES,
        key="main_blink_video",
    )
    if blink_upload is not None:
        if st.button("分析瞬目视频", type="primary", key="main_blink_analyze"):
            try:
                with st.spinner("Face Pass + Blink V0.3.2 分析中…"):
                    analysis = run_blink(
                        blink_upload.getvalue(),
                        blink_upload.name,
                        subject,
                        session,
                        protocol_self_report=blink_protocol,
                        blink_context=blink_context,
                        data_root=cloud_root,
                    )
                st.session_state["analysis"] = analysis
                st.success(
                    f"瞬目分析完成：确认 {analysis['summary'].get('confirmed_total', 0)} 次，"
                    f"待复核 {analysis['summary'].get('review_only', 0)} 个。"
                )
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.exception(exc)
    if blink_analysis:
        summary = blink_analysis["summary"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("自动确认瞬目", summary.get("confirmed_total", 0))
        c2.metric("完整", summary.get("confirmed_complete", 0))
        c3.metric("部分", summary.get("confirmed_partial", 0))
        c4.metric("待复核候选", summary.get("review_only", 0))
        st.caption(
            f"人脸检出率 {float(summary.get('face_detection_ratio', 0)) * 100:.1f}% · "
            f"记录 {blink_analysis['recording_id']} · 人工复核请进分页"
        )
        show_metrics(st, blink_analysis, manual=True)
        event_table = blink_analysis["events"]
        show_cols = [
            col for col in ("event_number", "v030_status", "event_class",
                            "start_sec", "end_sec", "duration_sec", "ear_drop")
            if col in event_table.columns
        ]
        if show_cols:
            st.dataframe(event_table[show_cols].head(50), use_container_width=True, hide_index=True)
        st.page_link("pages/2_瞬目人工复核.py", label="→ 打开瞬目人工复核")

    st.divider()
    st.subheader("B. 语音任务")
    st.caption(
        "每个任务可上传音频或视频；视频会自动提取音轨。"
        "页面下方“分析全部语音”会逐项分析并保存到当前云端会话的临时数据库。"
    )
    st.markdown(f"**朗读固定段落（{READING_SYLLABLES} 字）**")
    st.info(READING_PASSAGE)

    uploaded_voice: dict[str, tuple[bytes, str]] = {}
    trims: dict[str, tuple[float, float]] = {}

    def voice_box(task_key: str, compact: bool = False) -> None:
        spec = TASKS[task_key]
        with st.container(border=True):
            st.markdown(f"**{spec.short_name}**")
            st.caption(spec.instruction)
            upload = st.file_uploader(
                "上传音频/视频",
                type=MEDIA_TYPES,
                key=f"main_voice_{task_key}",
                label_visibility="collapsed",
            )
            if upload is not None:
                uploaded_voice[task_key] = (upload.getvalue(), upload.name)
                st.caption(f"已选择：{upload.name}（{len(upload.getvalue()) / 1024 / 1024:.1f} MB）")
            with st.expander("裁剪起止（秒，可选）", expanded=False):
                c1, c2 = st.columns(2)
                start = c1.number_input(
                    "起点", min_value=0.0, value=0.0, step=0.1,
                    key=f"main_trim_start_{task_key}",
                )
                end = c2.number_input(
                    "终点（0=自动到末尾）", min_value=0.0, value=0.0, step=0.1,
                    key=f"main_trim_end_{task_key}",
                )
                if start > 0 and end <= 0:
                    trims[task_key] = (float(start), 1_000_000.0)
                    st.caption(f"分析片段：从 {start:.1f} s 到文件末尾")
                elif end > start:
                    trims[task_key] = (float(start), float(end))
                    st.caption(f"分析片段：{start:.1f}–{end:.1f} s")

    v1, v2, v3 = st.columns(3)
    with v1:
        voice_box("vowel", compact=True)
    with v2:
        voice_box("vowel_o", compact=True)
    with v3:
        voice_box("vowel_i", compact=True)
    voice_box("reading")
    voice_box("ddk")
    voice_box("mpt")

    reading_text_status = "unknown"
    if "reading" in uploaded_voice:
        reading_text_status = st.selectbox(
            "固定文本复核", ["unknown", "confirmed", "deviation"],
            format_func={"unknown":"未核对", "confirmed":"已核对，完整且无漏读重读",
                         "deviation":"存在漏读、重读或其他文本偏离"}.get)
    if st.button("分析全部语音", type="primary", key="main_voice_analyze"):
        if not uploaded_voice:
            st.error("还没有上传任何语音文件。")
        else:
            try:
                results, errors = run_voice(
                    uploaded_voice, subject, session, trims=trims, data_root=cloud_root, reading_text_status=reading_text_status,
                )
                for task, message in errors.items():
                    st.error(f"{TASKS[task].short_name}：{message}")
                if results:
                    st.success(f"成功分析 {len(results)} 项语音，已保存到当前云端会话的临时数据库。")
                    st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.exception(exc)

    latest = latest_per_task(voice_records, session=session)
    if latest:
        st.markdown("**本场次语音完成情况**")
        rows = []
        for task in TASK_ORDER:
            result = latest.get(task)
            rows.append({
                "任务": TASKS[task].short_name,
                "状态": "已完成" if result else "未完成",
                "质控": "通过" if result and result.quality.get("ok") else
                        ("未通过" if result else "—"),
                "测量提示": len(result.flags) if result else "—",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.page_link("pages/3_语音分析与汇总.py", label="→ 打开语音详细分析与裁剪")

with tab_export:
    st.subheader("合并导出")
    if not blink_analysis and not voice_records:
        st.info("还没有瞬目或语音结果。请先在“① 一次上传与自动分析”中完成至少一项。")
    else:
        st.markdown(
            f"受试者 **{subject['subject_id']}** · 场次 **{session}** · "
            f"瞬目 {'有' if blink_analysis else '无'} · 语音 {len(voice_records)} 条"
        )
        summary_row = combined_summary_row(blink_analysis, voice_records, subject, session)
        preview_cols = [
            "blink_confirmed_total", "blink_reviewed_tp", "blink_reviewed_fp",
            "voice_vowel_f0_median_hz", "voice_reading_reading_rate_syl_per_s",
            "voice_ddk_ddk_rate_syl_per_s", "voice_mpt_mpt_s",
        ]
        preview = {k: summary_row.get(k, "") for k in preview_cols if k in summary_row}
        st.dataframe(pd.DataFrame([preview]), use_container_width=True, hide_index=True)
        if st.button("生成合并 ZIP", type="primary", key="main_build_zip"):
            try:
                data = build_combined_zip(blink_analysis, voice_records, subject, session)
                stamp = datetime.now().strftime("%Y%m%d_%H%M")
                st.download_button(
                    "点击下载合并 ZIP",
                    data,
                    f"PD_Unified_{subject['subject_id']}_{session}_{stamp}.zip",
                    "application/zip",
                    key="main_download_zip",
                )
            except Exception as exc:  # noqa: BLE001
                st.exception(exc)
        st.caption(
            "ZIP 包含 voice/（语音逐条指标、报告、汇总）与 blink/（事件表、帧特征、"
            "人工复核 JSON/CSV），以及 combined_summary.csv/json。"
        )

st.divider()
st.caption(
    f"PD Unified Lab · Blink V{BLINK_VERSION} · Voice V{VOICE_VERSION} · "
    "分析在云端服务器完成；请及时导出测试数据 · 不诊断任何疾病"
)
