"""PD Voice Lab V0.3.2 —— 帕金森病语音筛查研究原型（Streamlit 界面）。

与 PD Blink Lab 同风格的科研原型：同页录音/上传 → 逐项分析 → 质量与提示 →
同场次汇总 → 导出。不输出诊断结论，不替代临床评估。

V0.3.x 的核心变化：
- 三个持续元音 /a/、/o/、/i/ 各录 1 次，不再做 3 个试次；
- 持续元音、朗读固定段落、/pa-ta-ka/ 轮替、最长发声放在同一个采集页面；
- 受试者可以只完成能做的项目，未完成项目可标记原因；
- 录完后一次性逐项分析，再把各段结果汇总成“完成情况 + 指标矩阵 + 宽表”；
- V0.3.1 起支持上传视频（mp4/mov/mkv 等），自动提取音轨后按音频分析；
- V0.3.2 起支持分析前裁剪音频/视频音轨，去掉引导语和首尾无效片段。
"""
from __future__ import annotations

import hashlib
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from pdvoice.audio import (
    AudioError,
    is_video_filename,
    load_audio_bytes,
    load_audio_file,
    wav_bytes,
)
from pdvoice.config import (
    DEMO_DIR,
    KEY_METRICS,
    METRIC_LABELS,
    READING_PASSAGE,
    READING_SYLLABLES,
    RECORD_DB,
    SOFTWARE_NAME,
    TASK_ORDER,
    TASKS,
    VERSION,
    VOWEL_SPECS,
)
from pdvoice.report import build_report, build_zip_bytes
from pdvoice.store import RecordStore, RecordStoreError
from pdvoice.reference import SOURCE_LIBRARY, reference_for, reference_rows
from pdvoice.summary import (
    key_metric_rows,
    latest_per_task,
    metric_matrix,
    task_status_rows,
)
from pdvoice.synthetic import make_demo_files
from pdvoice.tasks import AnalysisParams, VoiceAnalysisError, analyse_audio
from pdvoice.trim import (
    auto_silence_bounds,
    longest_voiced_bounds,
    trim_audio,
    waveform_envelope,
)

st.set_page_config(page_title="PD Voice Lab", page_icon="🎤", layout="wide")
from cloud_session import cloud_gate
cloud_root = cloud_gate(st)
RECORD_DB = cloud_root / "runtime" / "voice_records.sqlite3"
DEMO_DIR = cloud_root / "demo"

MEDIA_MIME = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".mp4": "video/mp4",
    ".m4v": "video/x-m4v",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".webm": "video/webm",
    ".wmv": "video/x-ms-wmv",
    ".flv": "video/x-flv",
    ".3gp": "video/3gpp",
    ".mts": "video/mp2t",
    ".m2ts": "video/mp2t",
    ".mpg": "video/mpeg",
    ".mpeg": "video/mpeg",
    ".ts": "video/mp2t",
    ".ogv": "video/ogg",
}
UPLOAD_TYPES = [
    "wav", "mp3", "m4a", "ogg", "flac", "aac", "opus", "wma",
    "mp4", "m4v", "mov", "mkv", "avi", "webm", "wmv", "flv",
    "3gp", "mts", "m2ts", "mpg", "mpeg", "ts", "ogv",
]
MEDIA_UPLOAD_LABEL = "或上传音频/视频（视频会自动提取音轨）"

DEMO_KEYS = {
    "vowel": ["f0_median_hz", "jitter_local_pct", "shimmer_local_pct", "hnr_db", "tremor_index"],
    "reading": ["reading_rate_syl_per_s", "pause_ratio", "f0_sd_st", "intensity_sd_db"],
    "ddk": ["ddk_rate_syl_per_s", "ddk_isi_mean_ms", "ddk_isi_cv_pct"],
    "mpt": ["mpt_s", "f0_mean_hz", "intensity_slope_db_per_s"],
}

METHOD_NOTES = """
## 为什么语音可以反映帕金森病的运动控制

帕金森病的运动迟缓与肌张力增高同样影响**喉、咽与构音肌群**，表现为运动过少型构音障碍
（hypokinetic dysarthria）的典型声学特征：

| 临床现象 | 可测量的客观指标 | 本工具的任务 |
|---|---|---|
| 说话语速变慢、迟疑 | 朗读语速（音节/s）、构音速率、停顿占比 | 朗读固定段落 |
| 声音变小（低响度言语） | 平均强度、响度起伏（dB，需设备校准才有绝对意义） | 朗读、持续元音 |
| 音调单一（单音调） | 基频标准差（半音） | 朗读 |
| 发声不稳、气息声 | 帧级频率/幅度扰动、谐噪比 | 持续元音 /a/、/o/、/i/ |
| 呼吸支持下降 | 最长发声时间（MPT）、发声强度斜率 | 最长发声 |
| 构音节律迟缓/不规整 | 轮替速率、间期变异系数 | /pa-ta-ka/ 轮替 |
| 音调颤动（4–6 Hz 声带震颤） | 3–8 Hz 音调调制指数（探索性） | 持续元音 /a/、/o/、/i/ |

三个持续元音使用同一套声学指标：/o/ 与 /i/ 改变的是唇形与舌位（构音姿态），
分析算法不变。这样做是为了观察发声稳定性是否随元音条件变化；三者当前共用
/a/ 的工程参考带，**正式研究必须按元音分别用本中心对照数据校准**。

**吞咽**：语音任务反映发声、构音与呼吸控制，不能评估吞咽。
吞咽障碍需经过验证的问卷（如 EAT-10）或仪器检查（VFSS/FEES）评估；如受试者呛咳、
进食困难、体重下降，应转诊正式吞咽评估。

## V0.3.x 采集流程

1. **同一页面完成**：三个持续元音各录 1 次（约 5 秒），再录朗读、轮替；最长发声可选。
2. **允许缺项**：受试者不能完成的项目勾选“无法完成”并写明原因，程序不会分析该项，
   汇总表会保留“未完成”占位，不用其他录音替代。
3. **统一分析**：所有录音/视频添加完后点一次“分析全部录音/视频”，程序逐项分析；某项失败
   不影响其他项目，失败原因会写回采集状态。
4. **视频上传**：支持 mp4/mov/mkv/avi/webm 等常见视频；程序调用 ffmpeg 提取音轨后
   按音频分析，文件会传至云端，视频画面不作为语音分析结果保存。视频音频多为有损压缩，科研首选原始 WAV。
5. **分析前裁剪**：每个上传项可展开“裁剪分析片段”，查看波形并拖动保留区间；
   也可自动去除首尾静音，或对元音/MPT 定位最长发声段。裁剪只影响分析，
   不修改原文件，范围写入报告和导出表。
6. **同场次汇总**：完成情况、核心指标矩阵、逐项详细结果；导出 ZIP 另含宽表
   `session_features.csv`（一个场次一行，指标名带任务前缀）与长表 `task_metrics.csv`。

## 方法说明

- 采样 16 kHz，40 ms 分析窗 / 10 ms 步长；基频用 YIN 算法，浊音帧逐帧输出；
- 强度用逐帧 RMS（dBFS）；语音段用滞回 VAD，停顿 ≥ 0.2 s 才计数；
- 朗读速度 = 固定段落字数（99 字）/ 有效时长，不依赖自动音节切分；能量峰只作交叉核对；
- jitter/shimmer 是 10 ms 帧级近似，**不是 Praat 的周期级金标准**，两者不可直接比较；
- 谐噪比由 YIN 非周期度换算（自相关法），同样不可与 Praat HNR 直接比较。

## 参考值（V0.3.x）

本版为全部 44 个指标补充了参考值/说明，来源分为文献、年龄/性别规范值、工程预设、
质控阈值和相对比较五类，可在“④ 参考值”页按任务筛选查看。**参考值不是诊断界值**：
PD 与健康对照在多数指标上明显重叠；本工具的 jitter/shimmer/HNR 与 Praat/MDVP
口径不同，不能直接互套。正式研究必须用本中心、同语言、同设备、同元音的对照数据
重新估计。完整表和文献链接见项目内 `docs/参考值说明.md`。

## 已知局限（重要）

1. **绝对响度无法由手机直接测量**：dBFS 取决于麦克风增益、距离与系统 AGC。
   要测“声音变小”，需固定机型/距离/系统设置，并用声级计校准后换算 dB SPL。
   本工具默认只报告相对强度与响度起伏。
2. 浏览器录音的系统自动增益（AGC）会压缩响度动态，可能低估“单音量”；
   科研采集建议用关闭 AGC 的录音 App，并固定距离（见采集 SOP）。
3. 参考带是文献近似/工程预设值，未在本中心验证；不是诊断界值。
4. 提示只说明“某测量值偏离预设带”，可能是设备、环境、年龄、情绪或疾病造成。
5. 本工具不输出评分与诊断，不能用于用药决策；正式研究需按 STARD 规范验证。
6. 与瞬目模块一样：需要疾病对照组（特发性震颤、帕金森叠加综合征等）、
   开/关期记录、重测信度与外部验证后才能谈筛查价值。
"""


# ---------------------------------------------------------------- 初始化
st.title("🎤 PD Voice Lab")
st.caption(
    "帕金森病语音测量科研原型｜V0.3.2：持续元音 /a/ /o/ /i/（各 1 次）"
    "· 朗读 · 轮替 · 最长发声｜音频/视频上传 + 分析前裁剪 · 同页采集、逐项分析、统一汇总"
)
st.warning(
    "本软件仅用于语音信号算法开发与科研预实验，**不诊断或排除帕金森病**。"
    "所有“提示”只是预设工程参考带的偏离标记，不是临床结论。正式患者数据须遵循"
    "伦理、知情同意与医院数据安全要求，并避免上传至未经批准的云服务。"
)

st.session_state.setdefault("voice_records", [])
record_store = RecordStore(RECORD_DB)

with st.sidebar:
    st.header("受试者信息（仅用于导出）")
    subject_id = st.text_input(
        "受试者编号", value="", placeholder="如 P001 / C001", key="subject_id_input",
    )
    group_label = st.selectbox(
        "分组", ["未标注", "PD", "ET", "对照", "其他"], index=0, key="group_input",
    )
    age = st.number_input(
        "年龄", min_value=0, max_value=120, value=0, step=1, key="age_input",
    )
    sex_label = st.selectbox(
        "性别", ["未填写", "男", "女"], index=0, key="sex_input",
    )
    med_state = st.selectbox(
        "药物状态（PD 患者）", ["未填写", "开期", "关期"], index=0, key="med_state_input",
    )
    session = st.selectbox(
        "场次", ["s1", "s2"], index=0, key="session_input",
        help="同一受试者的两次访视分别保存；分析结果按当前场次记录，导出时合并。",
    )
    st.caption(
        "以上信息只随分析结果保存，不参与任何自动判断。同一受试者的 s1/s2 会累积保存；"
        "切换受试者编号时，界面会自动加载该编号的既有记录并相互隔离。"
    )
    subject_info = {
        "subject_id": subject_id.strip(),
        "group": group_label,
        "age": int(age) if age else "",
        "sex": sex_label,
        "med_state": med_state,
    }
    st.caption("填写受试者编号后，分析结果与未完成标记会写入当前会话临时 SQLite。")

    st.divider()
    st.header("分析参数（进阶）")
    with st.expander("展开调整", expanded=False):
        vad_high = st.slider("进入语音的阈值（噪声底 + dB）", 6.0, 16.0, 10.0, 0.5, key="vad_high")
        vad_low = st.slider("退出语音的阈值（噪声底 + dB）", 4.0, 14.0, 6.0, 0.5, key="vad_low")
        min_pause = st.slider("最小停顿（秒）", 0.10, 0.50, 0.20, 0.02, key="min_pause")
        peak_distance = st.slider("能量峰最小间距（秒）", 0.06, 0.20, 0.08, 0.01, key="peak_distance")
        f0_min = st.number_input("基频下限（Hz）", 40.0, 100.0, 60.0, 1.0, key="f0_min")
        f0_max = st.number_input("基频上限（Hz）", 300.0, 500.0, 400.0, 5.0, key="f0_max")
        st.caption("建议保持默认参数分析同一批数据；改参数后应重新分析并记录参数版本。")

    st.divider()
    st.caption(f"{SOFTWARE_NAME} V{VERSION} · 科研原型，非医疗器械")


current_subject_id = subject_info["subject_id"]
try:
    st.session_state["voice_records"] = (
        record_store.load_subject(current_subject_id) if current_subject_id else []
    )
except RecordStoreError as exc:
    st.session_state["voice_records"] = []
    st.error(str(exc))

try:
    task_status = (
        record_store.load_task_status(current_subject_id) if current_subject_id else {}
    )
except RecordStoreError as exc:
    task_status = {}
    st.error(str(exc))


def current_params() -> AnalysisParams:
    return AnalysisParams(
        vad_high_db=float(vad_high),
        vad_low_db=float(vad_low),
        min_pause_sec=float(min_pause),
        min_peak_distance_sec=float(peak_distance),
        f0_min_hz=float(f0_min),
        f0_max_hz=float(f0_max),
    )


def _fmt_metric(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _fmt_time(value: str | None) -> str:
    if not value:
        return ""
    return value.replace("T", " ")


def _wk(name: str) -> str:
    """控件 key 带上受试者与场次，切换编号时不会残留上一个人的勾选/上传状态。"""
    return f"{name}__{current_subject_id or 'anonymous'}__{session}"


def _sync_skip(task: str, skipped: bool, note: str) -> None:
    """把“无法完成”标记写入当前会话临时数据库，勾选/取消时保持幂等。"""
    if not current_subject_id:
        return
    key = (session, task)
    current = task_status.get(key) or {}
    if skipped:
        if current.get("status") == "skipped" and current.get("note", "") == note:
            return
        try:
            record_store.set_task_status(
                current_subject_id, session, task, "skipped", note,
            )
            task_status[key] = {
                "status": "skipped", "note": note,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
        except RecordStoreError as exc:
            st.warning(str(exc))
    elif current.get("status") == "skipped":
        try:
            record_store.clear_task_status(current_subject_id, session, task)
            task_status.pop(key, None)
        except RecordStoreError as exc:
            st.warning(str(exc))


def _mark_failed(task: str, message: str) -> None:
    if not current_subject_id:
        return
    try:
        record_store.set_task_status(
            current_subject_id, session, task, "failed", message[:1000],
        )
        task_status[(session, task)] = {
            "status": "failed", "note": message[:1000],
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
    except RecordStoreError:
        pass


def _clear_status(task: str) -> None:
    key = (session, task)
    if key not in task_status:
        return
    try:
        record_store.clear_task_status(current_subject_id, session, task)
    except RecordStoreError:
        pass
    task_status.pop(key, None)


def show_result_block(result, subject_info) -> None:
    task = result.task
    spec = TASKS[task]
    meta = f"{spec.short_name} · {result.session or 's1'}"
    if result.trial is not None:
        meta += f" · 第 {result.trial} 次（旧版试次记录）"
    st.subheader(f"{meta}（{result.source_name}）")
    if (result.params or {}).get("source_media") == "video":
        st.caption("来源：视频文件，分析时已自动提取音轨；视频文件会传至云端，视频画面不作为语音分析结果保存。")
    params = result.params or {}
    if params.get("trim_applied"):
        st.caption(
            f"分析片段：{float(params.get('trim_start_s', 0)):.1f}–"
            f"{float(params.get('trim_end_s', 0)):.1f} s"
            f"（原长 {float(params.get('source_duration_s', 0)):.1f} s）；"
            "首尾无效段已裁掉，原文件未修改。"
        )
    if result.recorded_at:
        st.caption(f"保存时间：{_fmt_time(result.recorded_at)}")
    quality = result.quality
    if result.task == "reading" and not quality.get("reading_rate_eligible"):
        st.info("朗读与构音速率使用预期音节数。文本未核对、偏离或质控未通过时，仅保留描述值。")

    if not quality.get("ok", False):
        for item in quality.get("critical", []):
            st.error(item)
        for item in quality.get("task_issues", []):
            st.error(item)
    for note in quality["notes"]:
        st.warning(note)
    qline = (
        f"录音时长 {quality['duration_s']} s · 削波 {quality['clipping_pct']}% · "
        f"浊音帧占比 {quality['voiced_frame_ratio'] * 100:.1f}%"
    )
    if quality.get("snr_est_db") is not None:
        qline += f" · 信噪比估计 {quality['snr_est_db']} dB"
    st.caption(qline)

    cards = st.columns(4)
    for col, (key, _unit) in zip(cards, KEY_METRICS[task]):
        label, unit = METRIC_LABELS.get(key, (key, ""))
        col.metric(label, _fmt_metric(result.metrics.get(key)), unit)

    if result.flags:
        for flag in result.flags:
            low, high = flag["band"]
            st.warning(
                f"{flag['name']} {flag['direction']}：{flag['value']:g}"
                f"（预设参考带 {low:g}–{high:g}）→ {flag['text']}"
            )
    else:
        st.info("本次任务未触发任何工程提示阈值。这既不能证明“正常”，也不能排除异常。")

    tracks = pd.DataFrame(result.tracks)
    if not tracks.empty:
        plot = tracks.set_index("time_sec")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**强度包络（dBFS）**")
            st.line_chart(plot[["intensity_dbfs"]], height=200)
        with c2:
            st.markdown("**基频轨迹（Hz，仅浊音帧）**")
            st.line_chart(plot[["f0_hz"]], height=200)

    sex = str((subject_info or {}).get("sex", ""))
    used_sources: set[str] = set()
    rows = []
    for key, value in result.metrics.items():
        label, unit = METRIC_LABELS.get(key, (key, ""))
        ref_display, ref_note, sources, _kind = reference_for(task, key, sex)
        used_sources.update(sources)
        rows.append({
            "指标": label,
            "数值": _fmt_metric(value),
            "单位": unit,
            "参考值": ref_display,
            "说明": ref_note,
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if used_sources:
        st.caption(
            "参考值来源："
            + "；".join(
                SOURCE_LIBRARY[source].short
                for source in sorted(used_sources) if source in SOURCE_LIBRARY
            )
            + "。完整引用见“④ 参考值”。"
        )
    st.caption(
        "参考值来自文献汇总或工程预设，不是诊断界值；Praat/MDVP 口径的 jitter、shimmer、"
        "HNR 不能与本工具 10 ms 帧级值直接比较，只适合同工具纵向比较。"
    )
    with st.expander("查看完整文字报告"):
        st.text(build_report(result, subject_info))


# ---------------------------------------------------------------- 采集控件
def _decode_media(capture: dict):
    """解码一次并缓存；视频在这里提取音轨。失败返回 None。"""
    digest = capture["file_digest"]
    cache = st.session_state.setdefault("media_decode_cache", {})
    if digest in cache:
        cached = cache[digest]
        if cached is None:
            st.error("该文件之前读取失败；请重新上传或换一个文件。")
        return cached
    try:
        with st.spinner("正在读取音频/视频音轨…"):
            audio = load_audio_bytes(capture["bytes"], capture["name"])
    except Exception as exc:  # noqa: BLE001 —— 展示中文原因
        cache[digest] = None
        st.error(f"无法读取音频/视频：{exc}")
        return None
    if len(cache) >= 12:
        cache.pop(next(iter(cache)))
    cache[digest] = audio
    return audio


def _trim_controls(task_key: str, capture: dict) -> dict:
    """可选裁剪：只改变用于分析的片段，不改原文件。"""
    digest = capture["file_digest"]
    with st.expander("裁剪分析片段（可选）", expanded=False):
        st.caption(
            "如果文件前面有对受试者的引导语、首尾静音或其他无效片段，可在这里只保留"
            "任务片段。裁剪只影响分析，不修改、不保存原文件。"
        )
        enabled = st.checkbox(
            "启用裁剪",
            key=_wk(f"trim_enable_{task_key}_{digest[:8]}"),
        )
        if not enabled:
            return capture

        audio = _decode_media(capture)
        if audio is None:
            return capture
        capture["audio"] = audio
        duration = float(audio.duration_s)
        if duration <= 0.2:
            st.warning("文件太短，无法裁剪。")
            return capture

        trim_key = _wk(f"trim_range_{task_key}_{digest[:8]}")
        if trim_key not in st.session_state:
            st.session_state[trim_key] = (0.0, round(duration, 1))

        times, envelope = waveform_envelope(audio)
        if times.size:
            chart = pd.DataFrame({
                "时间(s)": times,
                "振幅": envelope,
            }).set_index("时间(s)")
            st.line_chart(chart, height=140)
            st.caption("波形仅用于定位；分析只使用下方滑块保留的区间。")

        button_col, vowel_col = st.columns(2)
        with button_col:
            if st.button(
                "自动去除首尾静音",
                key=_wk(f"trim_silence_{task_key}_{digest[:8]}"),
                help="只裁掉首尾低能量段，保留中间所有语音（包括引导语）。",
            ):
                start, end = auto_silence_bounds(audio)
                st.session_state[trim_key] = (round(start, 1), round(end, 1))
                st.rerun()
        with vowel_col:
            if task_key in VOWEL_SPECS or task_key == "mpt":
                if st.button(
                    "定位最长发声段",
                    key=_wk(f"trim_voiced_{task_key}_{digest[:8]}"),
                    help="按基频浊音检测定位最长持续发声，适合去掉元音/MPT 前的引导语。",
                ):
                    start, end = longest_voiced_bounds(audio)
                    st.session_state[trim_key] = (round(start, 1), round(end, 1))
                    st.rerun()

        state = st.session_state.get(trim_key, (0.0, round(duration, 1)))
        start0 = min(max(0.0, float(state[0])), max(0.0, duration - 0.1))
        end0 = min(max(start0 + 0.1, float(state[1])), duration)
        if (round(start0, 1), round(end0, 1)) != tuple(state):
            st.session_state[trim_key] = (round(start0, 1), round(end0, 1))

        start, end = st.slider(
            "保留片段（秒）",
            min_value=0.0,
            max_value=round(duration, 2),
            step=0.1,
            key=trim_key,
        )
        if end - start < 0.2:
            st.warning("保留片段过短（<0.2 秒），请扩大范围。")
            return capture

        capture["trim"] = (float(start), float(end))
        st.success(
            f"裁剪片段已选中：{start:.1f}–{end:.1f} s。"
            "可以直接分析，无需先下载再重新上传。"
        )
        st.caption(
            f"保留 {start:.1f}–{end:.1f} s，共 {end - start:.1f} s"
            f"（原长 {duration:.1f} s）。"
            + ("视频只裁音轨，不影响原视频。" if capture.get("media") == "video" else "")
        )

        try:
            trimmed = trim_audio(audio, start, end)
            st.download_button(
                "仅留档下载裁剪后的 WAV（可选）",
                wav_bytes(trimmed.samples, trimmed.sample_rate),
                file_name=(
                    f"{Path(capture['name']).stem}_trim_"
                    f"{start:.1f}-{end:.1f}s.wav"
                ),
                mime="audio/wav",
                key=_wk(f"trim_download_{task_key}_{digest[:8]}"),
            )
        except AudioError as exc:
            st.warning(str(exc))

        if current_subject_id:
            if st.button(
                "直接分析当前裁剪片段",
                key=_wk(f"trim_analyze_{task_key}_{digest[:8]}"),
                type="primary",
                width="stretch",
                help="跳过“保存文件→重新上传”，直接用当前裁剪区间分析本项。",
            ):
                outcomes = _analyze_all({task_key: capture}, force=False)
                st.session_state["collection_outcomes"] = {
                    "subject_id": current_subject_id,
                    "session": session,
                    "items": outcomes,
                }
                st.rerun()
        else:
            st.caption("填写受试者编号后，可直接分析当前裁剪片段。")
        return capture


def _choose_audio(task_key: str) -> dict | None:
    """渲染录音/上传控件，返回 {"bytes","name","mime","origin","media"} 或 None。"""
    col_rec, col_up = st.columns(2)
    with col_rec:
        recorded = st.audio_input("用麦克风直接录音", key=_wk(f"rec_{task_key}"))
    with col_up:
        uploaded = st.file_uploader(
            MEDIA_UPLOAD_LABEL,
            type=UPLOAD_TYPES,
            key=_wk(f"up_{task_key}"),
            help="支持音频和视频。视频只提取音轨进行分析，不保存画面。",
        )

    choice = None
    if recorded is not None and uploaded is not None:
        choice = st.radio(
            "录音和上传文件同时存在，使用哪一个？",
            ["麦克风录音", "上传文件"],
            index=0,
            horizontal=True,
            key=_wk(f"src_{task_key}"),
        )
    elif recorded is not None:
        choice = "麦克风录音"
    elif uploaded is not None:
        choice = "上传文件"
    if choice is None:
        return None

    if choice == "麦克风录音":
        audio_bytes = recorded.getvalue()
        name = "浏览器录音.wav"
        mime = "audio/wav"
        origin = "microphone"
    else:
        audio_bytes = uploaded.getvalue()
        name = uploaded.name
        mime = MEDIA_MIME.get(Path(uploaded.name).suffix.lower(), "application/octet-stream")
        origin = "upload"
    is_video = is_video_filename(name)
    size_text = f"{len(audio_bytes) / 1024 / 1024:.1f} MB" if len(audio_bytes) > 1024 * 1024 else f"{len(audio_bytes) / 1024:.0f} KB"
    if is_video:
        st.caption(
            f"已选择视频：{name}（{size_text}）。分析时只提取音轨，"
            "建议先把视频裁剪到任务所需时长。"
        )
    else:
        st.audio(audio_bytes, format=mime)
        st.caption(f"当前音频：{name}（{size_text}）")
    return {
        "bytes": audio_bytes,
        "name": name,
        "mime": mime,
        "origin": origin,
        "media": "video" if is_video else "audio",
        "file_digest": hashlib.sha1(audio_bytes).hexdigest(),
    }


def _render_item(task_key: str, compact: bool = False) -> dict | None:
    spec = TASKS[task_key]
    vowel = VOWEL_SPECS.get(task_key)
    title = f"持续元音 /{vowel.symbol}/" if vowel else spec.short_name
    existing = latest_per_task(
        st.session_state["voice_records"], session=session,
    ).get(task_key)

    with st.container(border=True):
        if existing is None:
            badge = "⬜ 未完成"
        elif existing.quality.get("ok", False):
            badge = "✅ 已完成"
        else:
            badge = "⚠️ 已完成（质控未通过）"
        st.markdown(f"**{title}** · {badge}")
        st.caption(spec.instruction)

        if spec.needs_text:
            st.info(READING_PASSAGE)
            st.caption(f"固定段落共 {READING_SYLLABLES} 字（不含标点），请自然朗读完整段落。")

        if existing is not None:
            st.caption(
                f"已有结果：{_fmt_time(existing.recorded_at)} · "
                f"{existing.source_name}。重新上传并分析会追加保存，汇总取最新一次。"
            )

        current = task_status.get((session, task_key)) or {}
        can_skip = bool(current_subject_id) and existing is None
        skip = st.checkbox(
            "受试者无法完成此项（记为未完成，不分析）",
            value=(current.get("status") == "skipped") and can_skip,
            key=_wk(f"skip_{task_key}"),
            disabled=not can_skip,
        )
        if existing is not None:
            st.caption("已有分析结果；如需改为“无法完成”，请先清空该受试者结果再重新采集。")
        if skip:
            note = st.text_input(
                "未完成原因（可选，会写入导出表）",
                value=current.get("note", "") if current.get("status") == "skipped" else "",
                key=_wk(f"skip_note_{task_key}"),
            )
            _sync_skip(task_key, True, note.strip())
            st.info("已标记为未完成：本项不会进入分析，汇总表保留缺项占位。")
            return None

        _sync_skip(task_key, False, "")
        if compact:
            if hasattr(st, "audio_input"):
                recorded = st.audio_input("用麦克风直接录音", key=_wk(f"rec_{task_key}"))
                st.caption("手机浏览器需要 HTTPS 与麦克风权限。")
            else:
                recorded = None
                st.info("当前 Streamlit 不支持浏览器录音，请上传文件。")
            uploaded = st.file_uploader(
                "或上传音频/视频", type=UPLOAD_TYPES, key=_wk(f"up_{task_key}"),
                help="视频会自动提取音轨。",
            )
            choice = None
            if recorded is not None and uploaded is not None:
                choice = st.radio(
                    "使用哪一段？", ["麦克风录音", "上传文件"], index=0,
                    horizontal=True, key=_wk(f"src_{task_key}"),
                )
            elif recorded is not None:
                choice = "麦克风录音"
            elif uploaded is not None:
                choice = "上传文件"
            if choice is None:
                return None
            if choice == "麦克风录音":
                audio_bytes = recorded.getvalue()
                name, mime, origin = "浏览器录音.wav", "audio/wav", "microphone"
            else:
                audio_bytes = uploaded.getvalue()
                name = uploaded.name
                mime = MEDIA_MIME.get(Path(uploaded.name).suffix.lower(), "application/octet-stream")
                origin = "upload"
            is_video = is_video_filename(name)
            size_text = f"{len(audio_bytes) / 1024 / 1024:.1f} MB" if len(audio_bytes) > 1024 * 1024 else f"{len(audio_bytes) / 1024:.0f} KB"
            if is_video:
                st.caption(f"已选择视频：{name}（{size_text}），分析时自动提取音轨。")
            else:
                st.audio(audio_bytes, format=mime)
                st.caption(f"当前音频：{name}（{size_text}）")
            capture = {
                "bytes": audio_bytes,
                "name": name,
                "mime": mime,
                "origin": origin,
                "media": "video" if is_video else "audio",
                "file_digest": hashlib.sha1(audio_bytes).hexdigest(),
            }
            return _trim_controls(task_key, capture)

        capture = _choose_audio(task_key)
        if capture is None:
            return None
        return _trim_controls(task_key, capture)


def _analyze_all(captures: dict[str, dict], force: bool = False) -> list[dict]:
    """逐项分析已添加的录音；单项失败不阻断其它项目。"""
    tasks_to_run = [task for task in TASK_ORDER if task in captures]
    outcomes: list[dict] = []
    if not tasks_to_run:
        return outcomes

    records = st.session_state["voice_records"]
    known = {
        (record.task, (record.params or {}).get("source_fingerprint"))
        for record in records
        if (record.session or "s1") == session
    }
    progress = st.progress(0.0, text="准备逐项分析…")
    for index, task in enumerate(tasks_to_run, start=1):
        capture = captures[task]
        file_digest = capture.get("file_digest") or hashlib.sha1(capture["bytes"]).hexdigest()
        trim = capture.get("trim")
        if trim:
            trim_signature = f"{float(trim[0]):.2f}-{float(trim[1]):.2f}"
            analysis_digest = hashlib.sha1(
                f"{file_digest}|{trim_signature}".encode("utf-8")
            ).hexdigest()
        else:
            analysis_digest = file_digest
        text_status = capture.get("reading_text_status", "unknown")
        if task == "reading":
            analysis_digest = hashlib.sha1(f"{analysis_digest}|reading:{text_status}".encode()).hexdigest()
        if not force and (task, analysis_digest) in known:
            outcomes.append({
                "task": task, "status": "跳过",
                "message": "相同录音/裁剪范围在本场次已分析并保存，未重复写入。",
            })
            progress.progress(index / len(tasks_to_run), text=f"已处理 {index}/{len(tasks_to_run)}")
            continue

        try:
            audio = capture.get("audio")
            if audio is None:
                audio = load_audio_bytes(capture["bytes"], capture["name"])
            full_duration = float(audio.duration_s)
            if trim:
                audio = trim_audio(audio, float(trim[0]), float(trim[1]))
            expected = READING_SYLLABLES if task == "reading" else None
            result = analyse_audio(
                audio, task,
                expected_syllables=expected,
                reading_text_status=text_status,
                params=current_params(),
                session=session,
                trial=None,
                subject=subject_info,
            )
            result.params["source_fingerprint"] = analysis_digest
            result.params["source_file_sha1"] = file_digest
            result.params["capture_origin"] = capture.get("origin", "")
            result.params["source_media"] = capture.get("media", "audio")
            if trim:
                result.params["trim_applied"] = True
                result.params["trim_start_s"] = round(float(trim[0]), 3)
                result.params["trim_end_s"] = round(float(trim[1]), 3)
                result.params["source_duration_s"] = round(full_duration, 3)
            record_store.save(result)
            st.session_state["voice_records"].append(result)
            known.add((task, analysis_digest))
            _clear_status(task)
            quality = "质控通过" if result.quality.get("ok") else "质控未通过，请查看提示"
            source_note = "已从视频提取音轨并保存" if capture.get("media") == "video" else "已保存"
            if trim:
                source_note += f"，分析片段 {float(trim[0]):.1f}–{float(trim[1]):.1f} s"
            outcomes.append({
                "task": task, "status": "成功",
                "message": f"{source_note}；{quality}；测量提示 {len(result.flags)} 条。",
            })
        except (AudioError, VoiceAnalysisError, RecordStoreError) as exc:
            _mark_failed(task, str(exc))
            outcomes.append({"task": task, "status": "失败", "message": str(exc)})
        except Exception as exc:  # noqa: BLE001 —— 原型界面展示全部错误便于反馈
            message = f"{type(exc).__name__}: {exc}"
            _mark_failed(task, message)
            outcomes.append({"task": task, "status": "失败", "message": message})
        progress.progress(index / len(tasks_to_run), text=f"已处理 {index}/{len(tasks_to_run)}")
    return outcomes


# ---------------------------------------------------------------- 汇总展示
def _render_summary_tables(
    records,
    session_key: str,
    subject_info,
    show_details: bool = False,
    key_prefix: str = "results",
) -> None:
    latest = latest_per_task(records, session=session_key)
    skipped = {
        task: info
        for (sess, task), info in task_status.items()
        if sess == session_key
    }
    status_rows = task_status_rows(records, session=session_key, skipped=skipped)

    st.markdown("**① 项目完成情况**")
    status_table = []
    for row in status_rows:
        status_table.append({
            "任务": row["short_name"],
            "状态": row["status"],
            "录音时长(s)": _fmt_metric(row["duration_s"]),
            "质控": row["quality_label"],
            "测量提示(条)": _fmt_metric(row["flag_count"]),
            "分析时间": _fmt_time(row["recorded_at"]),
            "录音文件": row["source_name"],
            "来源": (
                "视频（已提取音轨）" if row.get("source_media") == "video"
                else "音频" if row.get("source_media") else "—"
            ),
            "分析片段": (
                f"{float(row['trim_start_s']):.1f}–{float(row['trim_end_s']):.1f} s"
                if row.get("trim_applied") and row.get("trim_start_s") is not None
                and row.get("trim_end_s") is not None
                else "整段"
            ),
            "未完成原因": row["note"],
        })
    st.dataframe(pd.DataFrame(status_table), width="stretch", hide_index=True)
    completed = sum(1 for row in status_rows if row["completed"])
    st.caption(
        f"本场次已完成 {completed}/{len(status_rows)} 项。"
        "未完成项目按缺失处理，不做插补；标记原因会写入导出表 collection_status.csv。"
    )

    tasks, rows = key_metric_rows(records, session=session_key)
    if not tasks:
        st.info("本场次尚无分析结果。请在“① 同页采集”添加录音并点击“分析全部录音/视频”。")
        return

    st.markdown("**② 各任务核心指标**")
    table = []
    for row in rows:
        entry = {"指标": row["label"], "单位": row["unit"]}
        for task in tasks:
            entry[TASKS[task].short_name] = _fmt_metric(row["values"].get(task))
        table.append(entry)
    st.dataframe(pd.DataFrame(table), width="stretch", hide_index=True)
    st.caption(
        "“—”表示该任务未完成或该指标无法计算。三个元音当前共用 /a/ 的工程参考带，"
        "正式研究必须按元音分别校准。"
    )

    with st.expander("查看全部指标矩阵（不只看核心指标）"):
        all_tasks, all_rows = metric_matrix(records, session=session_key)
        full_table = []
        for row in all_rows:
            entry = {"指标": row["label"], "单位": row["unit"]}
            for task in all_tasks:
                entry[TASKS[task].short_name] = _fmt_metric(row["values"].get(task))
            full_table.append(entry)
        st.dataframe(pd.DataFrame(full_table), width="stretch", hide_index=True)

    if show_details:
        st.markdown("**③ 单项详细结果**")
        options = ["不显示"] + [TASKS[task].short_name for task in tasks]
        choice = st.selectbox(
            "选择要查看的任务", options, index=0,
            key=f"detail_{key_prefix}_{current_subject_id or 'none'}_{session_key}",
        )
        if choice != "不显示":
            task = next(task for task in tasks if TASKS[task].short_name == choice)
            st.divider()
            show_result_block(latest[task], subject_info)


# ---------------------------------------------------------------- 页签
tab_collect, tab_results, tab_demo, tab_reference, tab_methods = st.tabs(
    ["① 同页采集", "② 分析与汇总", "③ 合成演示", "④ 参考值", "⑤ 方法与局限"]
)

with tab_collect:
    st.subheader("同页采集：三个持续元音 + 朗读 + 轮替（+ 最长发声）")
    st.markdown(
        "**三项持续元音 /a/、/o/、/i/ 各录 1 次**，不再要求 3 个试次；朗读与轮替各录 1 次。"
        "每个项目都可以直接录音，也可以上传音频或**视频**（mp4/mov/mkv 等）；"
        "上传视频时程序会自动提取音轨，只分析声音，不保存画面。"
        "受试者不能完成的项目，请勾选该项的“无法完成”并记录原因。"
        "所有文件添加完后，到页面底部点一次“分析全部录音/视频”，程序会逐项分析并汇总。"
    )

    captures: dict[str, dict] = {}
    st.divider()
    st.subheader("① 持续元音（各 1 次，约 5 秒）")
    st.caption("按 /a/ → /o/ → /i/ 的顺序录制；每个元音只录一次，录完可在本页回放。")
    vowel_cols = st.columns(3)
    for column, vowel_task in zip(vowel_cols, ("vowel", "vowel_o", "vowel_i")):
        with column:
            capture = _render_item(vowel_task, compact=True)
            if capture:
                captures[vowel_task] = capture

    st.divider()
    st.subheader(f"② 朗读固定段落（{READING_SYLLABLES} 字）")
    capture = _render_item("reading", compact=False)
    if capture:
        capture["reading_text_status"] = st.selectbox(
            "固定文本复核", ["unknown", "confirmed", "deviation"],
            format_func={"unknown":"未核对", "confirmed":"已核对，完整且无漏读重读",
                         "deviation":"存在漏读、重读或其他文本偏离"}.get,
            key=_wk("reading_text_status_"+capture["file_digest"]))
        captures["reading"] = capture

    st.divider()
    st.subheader("③ 轮替运动 /pa-ta-ka/（约 10 秒）")
    capture = _render_item("ddk", compact=False)
    if capture:
        captures["ddk"] = capture

    with st.expander("④ 最长发声（可选；有心肺疾病者不做）", expanded=False):
        capture = _render_item("mpt", compact=False)
        if capture:
            captures["mpt"] = capture

    st.divider()
    st.subheader("⑤ 统一分析并汇总")
    st.caption(
        "程序按任务顺序逐项分析；某项失败不影响其他项目。"
        "已在本场次分析过的相同录音默认跳过，避免重复写入数据库。"
    )
    force_reanalyze = st.checkbox(
        "重新分析相同录音（忽略去重检查）", value=False, key=_wk("force_reanalyze"),
    )
    if not captures:
        st.info("尚未添加任何录音。可以在上面任一项目录音或上传文件；不能完成的项目请勾选“无法完成”。")
    if st.button(
        "分析全部录音/视频",
        key="btn_analyze_all",
        type="primary",
        width="stretch",
        disabled=not (current_subject_id and captures),
    ):
        outcomes = _analyze_all(captures, force=force_reanalyze)
        st.session_state["collection_outcomes"] = {
            "subject_id": current_subject_id,
            "session": session,
            "items": outcomes,
        }

    outcome_state = st.session_state.get("collection_outcomes")
    if (
        outcome_state
        and outcome_state.get("subject_id") == current_subject_id
        and outcome_state.get("session") == session
    ):
        st.markdown("**本次分析结果**")
        outcome_rows = [
            {
                "任务": TASKS[item["task"]].short_name,
                "结果": item["status"],
                "说明": item["message"],
            }
            for item in outcome_state["items"]
        ]
        st.dataframe(pd.DataFrame(outcome_rows), width="stretch", hide_index=True)
        successes = sum(1 for item in outcome_state["items"] if item["status"] == "成功")
        if successes:
            st.success(f"本次成功保存 {successes} 项。汇总如下，也可到“② 分析与汇总”查看逐项详情和导出。")

    if current_subject_id:
        st.divider()
        st.subheader("本场次汇总")
        _render_summary_tables(
            st.session_state["voice_records"], session, subject_info,
            show_details=False, key_prefix="collect",
        )
    else:
        st.info("请先在左侧填写受试者编号，才能分析、保存和汇总。")

# ---------------------------------------------------------------- ② 结果
with tab_results:
    records = st.session_state["voice_records"]
    if not records:
        st.info("还没有分析结果。请到“① 同页采集”完成录音并统一分析。")
    else:
        sessions = sorted({record.session or "s1" for record in records})
        default_index = sessions.index(session) if session in sessions else 0
        shown_session = st.selectbox(
            "查看场次", sessions, index=default_index,
            key=f"view_session_{current_subject_id or 'none'}",
            help="导出时仍会打包该受试者的全部场次。",
        )
        st.caption(
            f"受试者 {current_subject_id} 共 {len(records)} 条持久化记录，"
            f"{len(sessions)} 个场次；当前显示 {shown_session}。"
        )
        _render_summary_tables(
            records, shown_session, subject_info,
            show_details=True, key_prefix="results",
        )

        st.divider()
        st.subheader("导出与清空")
        export_col, reset_col = st.columns([3, 1])
        with export_col:
            if st.button("打包下载当前受试者全部结果（ZIP）", key="btn_export", type="primary"):
                try:
                    statuses_all = record_store.load_task_status(current_subject_id)
                    skipped_by_group: dict = {}
                    for (sess, task), info in statuses_all.items():
                        skipped_by_group.setdefault(
                            (current_subject_id, sess), {}
                        )[task] = info
                    zip_data = build_zip_bytes(
                        records, subject_info, skipped_by_group=skipped_by_group,
                    )
                    stamp = datetime.now().strftime("%Y%m%d_%H%M")
                    st.download_button(
                        "点击下载 ZIP",
                        zip_data,
                        f"PD_Voice_Lab_V{VERSION.replace('.', '')}_{subject_id or 'subject'}_{stamp}.zip",
                        "application/zip",
                        type="primary",
                        key="btn_download",
                    )
                except Exception as exc:  # noqa: BLE001
                    st.exception(exc)
        with reset_col:
            confirm_clear = st.checkbox(
                "确认清空该受试者",
                key=f"confirm_clear_{current_subject_id}",
            )
            if st.button(
                "清空该受试者结果",
                key="btn_clear",
                disabled=not bool(current_subject_id and confirm_clear),
            ):
                try:
                    record_store.clear_subject(current_subject_id)
                    st.session_state["voice_records"] = []
                    task_status.clear()
                    st.rerun()
                except RecordStoreError as exc:
                    st.error(str(exc))
        st.caption(
            "导出包包含：metrics.csv（逐条记录）、collection_status.csv（任务完成情况）、"
            "task_metrics.csv（逐任务指标长表）、session_features.csv（一场次一行宽表）、"
            "session_summary.txt（中文汇总）、每条记录的 report_*/tracks_*/params_*。"
            "旧版试次记录还会额外输出 vowel_trials_summary.*。原始音频上传至云端分析；不会随默认报告导出。"
        )

# ---------------------------------------------------------------- ③ 演示
with tab_demo:
    st.markdown(
        "以下为**合成演示信号**（程序生成，非真实语音）：正常样与 PD 样参数已知，"
        "用于验证算法能否把差异测出来。结果不能说明任何临床问题。"
    )
    if st.button("运行合成演示（正常样 vs PD 样，约 30 秒）", type="primary", key="btn_demo"):
        try:
            with st.spinner("正在生成并分析 8 段合成语音…"):
                files = make_demo_files(DEMO_DIR)
                demo: dict = {}
                for demo_task in ["vowel", "reading", "ddk", "mpt"]:
                    exp = READING_SYLLABLES if demo_task == "reading" else None
                    demo[demo_task] = {
                        "normal": analyse_audio(
                            load_audio_file(files[f"normal_{demo_task}"]),
                            demo_task, expected_syllables=exp,
                        ),
                        "pd": analyse_audio(
                            load_audio_file(files[f"pd_{demo_task}"]),
                            demo_task, expected_syllables=exp,
                        ),
                    }
                st.session_state["voice_demo"] = demo
                st.session_state["voice_demo_files"] = {k: str(v) for k, v in files.items()}
        except Exception as exc:  # noqa: BLE001
            st.exception(exc)

    demo = st.session_state.get("voice_demo")
    if demo:
        for demo_task, pair in demo.items():
            st.subheader(TASKS[demo_task].short_name)
            rows = []
            for key in DEMO_KEYS[demo_task]:
                label, unit = METRIC_LABELS.get(key, (key, ""))
                rows.append({
                    "指标": f"{label}（{unit}）" if unit else label,
                    "正常样": _fmt_metric(pair["normal"].metrics.get(key)),
                    "PD 样": _fmt_metric(pair["pd"].metrics.get(key)),
                })
            normal_flags = "、".join(f["name"] for f in pair["normal"].flags) or "无"
            pd_flags = "、".join(f["name"] for f in pair["pd"].flags) or "无"
            rows.append({"指标": "测量提示", "正常样": normal_flags, "PD 样": pd_flags})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            files = st.session_state.get("voice_demo_files", {})
            c1, c2 = st.columns(2)
            with c1:
                path = files.get(f"normal_{demo_task}")
                if path and Path(path).exists():
                    st.audio(Path(path).read_bytes(), format="audio/wav")
                    st.caption("正常样（合成）")
            with c2:
                path = files.get(f"pd_{demo_task}")
                if path and Path(path).exists():
                    st.audio(Path(path).read_bytes(), format="audio/wav")
                    st.caption("PD 样（合成，语速慢/声学稳定性差，非患者录音）")
        st.caption("合成信号存于当前会话的临时目录，仅用于算法演示与教学。")

# ---------------------------------------------------------------- ④ 参考值
with tab_reference:
    st.subheader("指标参考值：文献汇总 + 工程预设")
    st.warning(
        "以下参考值用于科研解释，**不是诊断界值**。表中范围是多项研究、规范值与"
        "工程经验的汇总，不是单项研究的原始阈值。文献多来自 Praat/MDVP 等不同软件、"
        "不同语言与任务；本工具的 jitter/shimmer/HNR 是 10 ms 帧级近似，不能直接套用"
        "文献界值。正式研究必须用本中心、同语言、同设备的对照数据重新估计。"
    )
    task_choices = ["全部任务"] + [TASKS[task].short_name for task in TASK_ORDER]
    picked = st.selectbox("筛选任务", task_choices, index=0, key="reference_task_filter")
    picked_task = None
    if picked != "全部任务":
        picked_task = next(
            task for task in TASK_ORDER if TASKS[task].short_name == picked
        )

    ref_rows = reference_rows(picked_task)
    ref_table = pd.DataFrame([
        {
            "指标": row["label"],
            "单位": row["unit"],
            "适用任务": row["applies_to"],
            "参考值": row["reference"],
            "说明": row["note"],
            "类型": row["kind"],
            "来源": row["sources"],
        }
        for row in ref_rows
    ])
    st.dataframe(ref_table, width="stretch", hide_index=True)
    st.caption(
        "类型说明：文献 = 文献报告的均值/范围；规范值 = 年龄/性别规范；"
        "工程预设 = 本工具任务/算法经验带；质控阈值 = 录音可用性；"
        "相对比较 = 无绝对参考，只能同人同设备纵向比较。"
    )

    st.divider()
    st.subheader("参考值来源")
    for key, citation in SOURCE_LIBRARY.items():
        st.markdown(
            f"- **{citation.short}**：{citation.full} "
            f"[{citation.url}]({citation.url})"
        )
    st.caption(
        "来源按任务与指标匹配；同一指标可能参考多项研究。文献之间的任务、语言、"
        "录音设备与算法口径并不一致，因此表中给的是“参考范围”而不是精确界值。"
    )

    st.divider()
    st.subheader("使用注意")
    st.markdown(
        """
1. **参考值不是诊断界值**：PD 与健康对照在多数声学指标上存在明显重叠，
   不能凭单个指标或单次录音诊断或排除 PD。
2. **口径不同不可互套**：本工具 jitter/shimmer 为 10 ms 帧级近似，HNR 由 YIN
   非周期度换算；文献界值多来自 Praat/MDVP 周期级算法，数值不可直接比较。
3. **元音与语言要匹配**：/a/、/o/、/i/ 的扰动分布不同；汉语声调会抬高朗读
   F0 波动。正式研究应按元音、按语言分别校准。
4. **年龄与性别**：F0 与性别/年龄强相关；MPT 男性下限 15 s、女性 10 s。
   表中给的是成人范围，老年受试者应使用本中心年龄分层数据。
5. **设备与距离**：dBFS 不是 dB SPL；绝对响度必须用声级计校准。手机 AGC 会
   压缩响度动态，影响强度类指标。
6. **缺项与重复测量**：缺项不是随机缺失；同一任务重复分析时汇总取最新一条，
   正式分析应报告缺项比例与重测信度（ICC）。
        """
    )

# ---------------------------------------------------------------- ⑤ 方法
with tab_methods:
    st.markdown(METHOD_NOTES)

st.divider()
st.caption(
    f"{SOFTWARE_NAME} V{VERSION} · YIN F0 + 强度 VAD + 任务指标 · Research prototype only · "
    "不诊断任何疾病，不用于临床决策"
)
