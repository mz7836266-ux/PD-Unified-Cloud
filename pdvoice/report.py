"""中文报告与结果打包（ZIP）。

报告只有三样东西：客观测量值、质量结论、预设参考带的偏离提示。
没有评分、没有诊断、没有"正常/异常"结论。

V0.1.1：报告与 CSV 写入受试者编号、分组、年龄、性别、药物状态，以及场次/试次；
同一任务的不同场次、不同试次分别生成报告与轨迹文件，不互相覆盖。
V0.2.0：/a/、/o/、/i/ 三个持续元音分别汇总，互不混合。
V0.3.0：同场次跨任务汇总；ZIP 增加 collection_status.csv、task_metrics.csv、
session_features.csv 与 session_summary.txt。旧版试次记录仍输出
vowel_trials_summary.* 以保持兼容。
"""
from __future__ import annotations

import csv
import io
import json
import numbers
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import (
    COLLECTION_NOTE,
    DISCLAIMER,
    METRIC_LABELS,
    SOFTWARE_NAME,
    SWALLOWING_NOTE,
    TASK_ORDER,
    VERSION,
    VOWEL_SPECS,
)
from .reference import SOURCE_LIBRARY, reference_for
from .summary import (
    session_feature_row,
    summary_text as build_session_summary_text,
    task_metric_rows,
    task_status_rows,
    trial_summary,
)
from .tasks import AnalysisResult

META_COLUMNS = [
    "subject_id", "group", "age", "sex", "med_state", "session", "trial",
    "task", "recorded_at", "source_media", "trim_start_s", "trim_end_s",
]
QUALITY_COLUMNS = [
    "software_version",
    "recording_ok",
    "task_ok",
    "quality_ok",
    "quality_critical",
    "quality_notes",
    "task_issues",
]


def _fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        return f"{float(value):.4g}"
    return str(value)


def _metric_row(key: str, value, reference_text: str | None = None) -> tuple[str, str, str, str]:
    label, unit = METRIC_LABELS.get(key, (key, ""))
    return label, unit, _fmt(value), reference_text or ""


def _normalise_subject(subject) -> dict:
    """兼容 V0.1.0 的字符串参数与 V0.1.1 的字典参数。"""
    if subject is None:
        return {}
    if isinstance(subject, str):
        return {"subject_id": subject.strip()} if subject.strip() else {}
    return {key: value for key, value in dict(subject).items()}


def _resolve_subject(result: AnalysisResult, fallback) -> dict:
    """结果自带受试者快照优先；缺失字段用界面当前值补足。"""
    merged = _normalise_subject(fallback)
    own = _normalise_subject(getattr(result, "subject", None))
    for key, value in own.items():
        if value not in (None, ""):
            merged[key] = value
    return merged


def _display(value, empty: str = "未填写") -> str:
    if value in (None, "", 0, "0"):
        return empty
    return str(value)


def _subject_lines(subject: dict) -> list[str]:
    return [
        f"受试者编号：{_display(subject.get('subject_id'), '（未填写）')}",
        f"分组：{_display(subject.get('group'), '未标注')}",
        f"年龄：{_display(subject.get('age'))}",
        f"性别：{_display(subject.get('sex'))}",
        f"药物状态：{_display(subject.get('med_state'))}",
    ]


def _fmt_time(value: str | None) -> str:
    if value:
        try:
            return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            return str(value)
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_report(result: AnalysisResult, subject=None) -> str:
    """单条结果的中文文本报告。subject 可为编号字符串或信息字典。"""
    subject_info = _resolve_subject(result, subject)
    lines: list[str] = []
    rule = "=" * 72
    lines.append(rule)
    lines.append(f"{SOFTWARE_NAME} 语音分析报告（研究原型 V{VERSION}）")
    lines.append(rule)
    lines.extend(_subject_lines(subject_info))
    lines.append(f"场次：{result.session or 's1'}")
    if result.trial is not None:
        lines.append(f"试次：第 {result.trial} 次")
    lines.append(f"分析时间：{_fmt_time(result.recorded_at)}")
    lines.append(f"任务：{result.task_name}（{result.task}）")
    if (result.params or {}).get("source_media") == "video":
        lines.append(f"源文件：{result.source_name}（视频，已自动提取音轨分析；画面未保存）")
    else:
        lines.append(f"音频文件：{result.source_name}")
    if (result.params or {}).get("trim_applied"):
        lines.append(
            f"分析片段：{float(result.params.get('trim_start_s', 0)):.2f}–"
            f"{float(result.params.get('trim_end_s', 0)):.2f} s"
            f"（原长 {float(result.params.get('source_duration_s', 0)):.2f} s；"
            "首尾无效段已裁掉，原文件未修改）"
        )

    lines.append("")
    lines.append("【质量】")
    quality = result.quality
    if quality.get("ok", False):
        lines.append("质控通过。")
    else:
        lines.append("质控未通过，请优先处理以下问题：")
        for item in quality.get("critical", []):
            lines.append(f"  ✗ {item}")
        for item in quality.get("task_issues", []):
            lines.append(f"  ✗ {item}")
    for note in quality["notes"]:
        lines.append(f"  ! {note}")
    lines.append(f"  - 录音时长 {quality['duration_s']} s；削波 {quality['clipping_pct']}%；"
                 f"浊音帧占比 {quality['voiced_frame_ratio'] * 100:.1f}%")
    if quality.get("snr_est_db") is not None:
        lines.append(f"  - 信噪比估计 {quality['snr_est_db']} dB")

    lines.append("")
    lines.append("【指标】")
    sex = str(subject_info.get("sex", ""))
    used_sources: set[str] = set()
    for key, value in result.metrics.items():
        if key in ("task", "source_name", "software_version"):
            continue
        ref_display, _ref_note, sources, _kind = reference_for(result.task, key, sex)
        used_sources.update(sources)
        label, unit, text, ref = _metric_row(key, value, ref_display)
        lines.append(f"  {label:<24} {text:>12} {unit:<8} 参考值 {ref if ref else '—'}")

    lines.append("")
    lines.append("【测量提示】")
    if result.flags:
        for flag in result.flags:
            low, high = flag["band"]
            lines.append(
                f"  ! {flag['name']} {flag['direction']}：{flag['value']:g} "
                f"（预设参考带 {low:g}–{high:g}）→ {flag['text']}"
            )
    else:
        lines.append("  本次任务未触发任何工程提示阈值。这既不能证明“正常”，也不能排除异常。")

    lines.append("")
    lines.append("【参考值说明】")
    lines.append(
        "参考值来自文献汇总、年龄/性别规范或本工具工程预设，不是诊断界值。"
        "本工具 jitter/shimmer 为 10 ms 帧级近似、HNR 由 YIN 非周期度换算，"
        "与 Praat/MDVP 的周期级口径不可直接比较；只适合同工具纵向比较。"
    )
    if used_sources:
        lines.append("主要来源：")
        for source in sorted(used_sources):
            citation = SOURCE_LIBRARY.get(source)
            if citation is not None:
                lines.append(f"  - {citation.short}：{citation.full} {citation.url}")

    lines.append("")
    lines.append("【说明】")
    lines.append(DISCLAIMER)
    lines.append(SWALLOWING_NOTE)
    return "\n".join(lines)


def _tracks_csv(task: str, tracks: dict) -> bytes:
    buffer = io.StringIO()
    columns = list(tracks.keys())
    writer = csv.writer(buffer)
    writer.writerow(columns)
    n = len(next(iter(tracks.values())))
    for i in range(n):
        row = []
        for col in columns:
            value = tracks[col][i]
            if isinstance(value, (np.floating, float)) and np.isfinite(value):
                row.append(round(float(value), 6))
            elif isinstance(value, (np.floating, float)):
                row.append("")
            else:
                row.append(int(value))
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8-sig")


def _subject_row(result: AnalysisResult, subject) -> dict:
    info = _resolve_subject(result, subject)
    return {
        "subject_id": info.get("subject_id", ""),
        "group": info.get("group", ""),
        "age": info.get("age", ""),
        "sex": info.get("sex", ""),
        "med_state": info.get("med_state", ""),
        "session": result.session or "s1",
        "trial": result.trial if result.trial is not None else "",
        "task": result.task,
        "recorded_at": result.recorded_at,
        "source_media": (result.params or {}).get("source_media", "audio"),
        "trim_start_s": (result.params or {}).get("trim_start_s", ""),
        "trim_end_s": (result.params or {}).get("trim_end_s", ""),
    }


def _metrics_csv(results: list[AnalysisResult], subject=None) -> bytes:
    buffer = io.StringIO()
    keys: list[str] = [*META_COLUMNS, *QUALITY_COLUMNS]
    for result in results:
        for key in result.metrics:
            if key not in keys:
                keys.append(key)
    writer = csv.DictWriter(buffer, fieldnames=keys, extrasaction="ignore")
    writer.writeheader()
    for result in results:
        row = _subject_row(result, subject)
        row.update({
            "software_version": result.software_version,
            "recording_ok": int(bool(result.quality.get("recording_ok", result.quality.get("ok")))),
            "task_ok": int(bool(result.quality.get("task_ok", True))),
            "quality_ok": int(bool(result.quality.get("ok", False))),
            "quality_critical": " | ".join(result.quality.get("critical", [])),
            "quality_notes": " | ".join(result.quality.get("notes", [])),
            "task_issues": " | ".join(result.quality.get("task_issues", [])),
        })
        row.update(result.metrics)
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8-sig")


def _vowel_groups(
    results: list[AnalysisResult],
) -> dict[tuple[str, str, str], list[AnalysisResult]]:
    """按 (受试者, 元音任务, 场次) 分组，任何层级都不混合。"""
    groups: dict[tuple[str, str, str], list[AnalysisResult]] = {}
    for result in results:
        if result.task in VOWEL_SPECS and result.trial is not None:
            subject_id = str((result.subject or {}).get("subject_id", "")).strip()
            groups.setdefault(
                (subject_id, result.task, result.session or "s1"), []
            ).append(result)
    return groups


def _group_order(group: tuple[str, str, str]) -> tuple[str, int, str]:
    subject_id, task, session = group
    return (subject_id, list(VOWEL_SPECS).index(task), session)


def _vowel_summary_rows(results: list[AnalysisResult], subject=None) -> list[dict]:
    """按元音任务和场次分别汇总试次；不混合不同元音，也不混合 s1/s2。"""
    groups = _vowel_groups(results)
    rows: list[dict] = []
    for group in sorted(groups, key=_group_order):
        _subject_id, task, session = group
        info = _resolve_subject(groups[group][0], subject)
        for row in trial_summary(groups[group], task, session=session):
            rows.append({
                "subject_id": info.get("subject_id", ""),
                "task": task,
                "session": session,
                **row,
            })
    return rows


def _summary_csv_bytes(rows: list[dict]) -> bytes:
    columns = ["subject_id", "task", "session", "metric", "label", "unit",
               "trial_1", "trial_2", "trial_3", "n", "mean", "sd"]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8-sig")


def _summary_text(results: list[AnalysisResult], subject=None) -> str:
    groups = _vowel_groups(results)
    lines = [f"{SOFTWARE_NAME} 持续元音三次试次汇总（V{VERSION}）"]
    for group in sorted(groups, key=_group_order):
        _subject_id, task, session = group
        spec = VOWEL_SPECS[task]
        info = _resolve_subject(groups[group][0], subject)
        lines.append("")
        lines.append(f"元音 /{spec.symbol}/（{task}）")
        lines.append(f"场次：{session}　受试者：{_display(info.get('subject_id'), '（未填写）')}")
        lines.append(f"{'指标':<26}{'第1次':>10}{'第2次':>10}{'第3次':>10}{'均值':>10}{'标准差':>10}{'n':>4}")
        for row in trial_summary(groups[group], task, session=session):
            lines.append(
                f"{row['label']:<26}{_fmt(row['trial_1']):>10}{_fmt(row['trial_2']):>10}"
                f"{_fmt(row['trial_3']):>10}{_fmt(row['mean']):>10}{_fmt(row['sd']):>10}{row['n']:>4}"
            )
    lines.append("")
    lines.append("均值为可用试次的算术平均；标准差为样本标准差（n−1），n<2 时留空。")
    lines.append("/o/、/i/ 的参考带暂沿用 /a/ 的工程预设，未按元音单独校准。")
    return "\n".join(lines)


# ---------------------------------------------------------------- 同场次汇总
def _report_groups(results: list[AnalysisResult]) -> dict[tuple[str, str], list[AnalysisResult]]:
    """按 (受试者, 场次) 分组，导出汇总时任何层级都不混合。"""
    groups: dict[tuple[str, str], list[AnalysisResult]] = {}
    for result in results:
        subject_id = str((result.subject or {}).get("subject_id", "")).strip()
        groups.setdefault((subject_id, result.session or "s1"), []).append(result)
    return groups


def _skipped_for_group(skipped_by_group, subject_id: str, session: str):
    """兼容三种传入方式：{(subject, session): {...}}、{subject: {...}}、{task: {...}}。"""
    if not skipped_by_group:
        return None
    key = (subject_id, session)
    if key in skipped_by_group:
        return skipped_by_group[key]
    if subject_id in skipped_by_group and isinstance(skipped_by_group[subject_id], dict):
        return skipped_by_group[subject_id]
    if any(task in skipped_by_group for task in TASK_ORDER):
        return skipped_by_group
    return None


def _rows_csv(rows: list[dict], preferred: tuple[str, ...] = ()) -> bytes:
    """把异构字典行写成 CSV，列顺序优先使用 preferred。"""
    if not rows:
        return b""
    columns: list[str] = [key for key in preferred if any(key in row for row in rows)]
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        cleaned = {}
        for key in columns:
            value = row.get(key)
            if isinstance(value, (bool, np.bool_)):
                value = int(value)
            elif isinstance(value, np.generic):
                value = value.item()
            cleaned[key] = "" if value is None else value
        writer.writerow(cleaned)
    return buffer.getvalue().encode("utf-8-sig")


def _collection_status_rows(results: list[AnalysisResult], subject=None,
                            skipped_by_group=None) -> list[dict]:
    rows: list[dict] = []
    for (subject_id, session), group in sorted(
        _report_groups(results).items(), key=lambda item: (item[0][0], item[0][1])
    ):
        info = _resolve_subject(group[0], subject)
        skip_map = _skipped_for_group(skipped_by_group, subject_id, session)
        for row in task_status_rows(group, session=session, skipped=skip_map):
            rows.append({
                "subject_id": info.get("subject_id", subject_id),
                "session": session,
                **row,
            })
    return rows


def _collection_metric_rows(results: list[AnalysisResult], subject=None,
                            skipped_by_group=None) -> list[dict]:
    rows: list[dict] = []
    for (subject_id, session), group in sorted(
        _report_groups(results).items(), key=lambda item: (item[0][0], item[0][1])
    ):
        info = _resolve_subject(group[0], subject)
        skip_map = _skipped_for_group(skipped_by_group, subject_id, session)
        rows.extend(task_metric_rows(
            group, session=session, subject=info, skipped=skip_map,
        ))
    return rows


def _session_feature_rows(results: list[AnalysisResult], subject=None) -> list[dict]:
    rows: list[dict] = []
    for (subject_id, session), group in sorted(
        _report_groups(results).items(), key=lambda item: (item[0][0], item[0][1])
    ):
        info = _resolve_subject(group[0], subject)
        rows.append(session_feature_row(group, session=session, subject=info))
    return rows


def _session_summary_sections(results: list[AnalysisResult], subject=None,
                              skipped_by_group=None) -> str:
    sections: list[str] = []
    for (subject_id, session), group in sorted(
        _report_groups(results).items(), key=lambda item: (item[0][0], item[0][1])
    ):
        info = _resolve_subject(group[0], subject)
        skip_map = _skipped_for_group(skipped_by_group, subject_id, session)
        sections.append(build_session_summary_text(
            group, session=session, subject=info, skipped=skip_map,
        ))
    return "\n\n".join(sections)


def _unique_base(result: AnalysisResult, used: set[str]) -> str:
    """生成不冲突的文件基名。

    - s1、无试次：保留 V0.1.0 的旧文件名（如 report_reading.txt）；
    - s2、无试次：加 _s2；
    - 有试次：统一为 _s1_t1 / _s2_t2，便于人工核对。
    """
    session = result.session or "s1"
    if result.trial is not None:
        suffix = f"_{session}_t{result.trial}"
    elif session != "s1":
        suffix = f"_{session}"
    else:
        suffix = ""
    base = f"{result.task}{suffix}"
    candidate = base
    index = 2
    while candidate in used:
        candidate = f"{base}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def build_zip_bytes(results: list[AnalysisResult], subject=None,
                    skipped_by_group=None) -> bytes:
    """把一次会话内多个任务/场次/试次的结果打包成 ZIP（同名文件自动编号）。

    V0.3.0 新增同场次跨任务汇总：
    ``collection_status.csv``、``task_metrics.csv``、``session_features.csv``、
    ``session_summary.txt``。``skipped_by_group`` 可传入未完成任务的标记，
    格式为 {(subject_id, session): {task: {"status", "note"}}}；不传时，
    没有记录的任务统一标为“未完成（未上传）”。
    """
    if not results:
        raise ValueError("没有可导出的分析结果。")
    buffer = io.BytesIO()
    common = _normalise_subject(subject)
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metrics.csv", _metrics_csv(results, common))

        header_subject = common if common else _resolve_subject(results[0], {})
        sessions = sorted({result.session or "s1" for result in results})
        report_parts = [
            f"{SOFTWARE_NAME} 研究原型 V{VERSION} 导出包",
            *_subject_lines(header_subject),
            f"记录数：{len(results)}",
            f"场次：{', '.join(sessions)}",
            f"导出时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "汇总文件：",
            "  collection_status.csv  每个任务是否完成、质控与未完成原因",
            "  task_metrics.csv       已完成任务的逐项指标（长表）",
            "  session_features.csv   一个受试者一个场次一行（宽表，指标带任务前缀）",
            "  session_summary.txt    中文汇总（完成情况 + 核心指标）",
            "",
            DISCLAIMER,
            "",
            SWALLOWING_NOTE,
            "",
            COLLECTION_NOTE,
        ]
        zf.writestr("说明.txt", "\n".join(report_parts).encode("utf-8"))

        used: set[str] = set()
        for result in results:
            base = _unique_base(result, used)
            zf.writestr(f"report_{base}.txt", build_report(result, common).encode("utf-8"))
            zf.writestr(f"tracks_{base}.csv", _tracks_csv(result.task, result.tracks))
            zf.writestr(
                f"params_{base}.json",
                json.dumps(
                    {
                        "software_version": result.software_version,
                        "source_name": result.source_name,
                        **result.params,
                    },
                    ensure_ascii=False,
                    indent=2,
                ).encode("utf-8"),
            )

        status_rows = _collection_status_rows(results, common, skipped_by_group)
        if status_rows:
            zf.writestr(
                "collection_status.csv",
                _rows_csv(
                    status_rows,
                    preferred=(
                        "subject_id", "session", "task", "task_name",
                        "status_code", "status", "completed", "quality_ok",
                        "duration_s", "flag_count", "recorded_at",
                        "source_name", "source_media",
                        "trim_applied", "trim_start_s", "trim_end_s", "note",
                    ),
                ),
            )

        metric_rows = _collection_metric_rows(results, common, skipped_by_group)
        if metric_rows:
            zf.writestr(
                "task_metrics.csv",
                _rows_csv(
                    metric_rows,
                    preferred=(
                        "subject_id", "session", "task", "task_name", "status",
                        "quality_ok", "flag_count", "metric", "label", "unit",
                        "value", "recorded_at", "source_name",
                    ),
                ),
            )

        feature_rows = _session_feature_rows(results, common)
        if feature_rows:
            zf.writestr(
                "session_features.csv",
                _rows_csv(
                    feature_rows,
                    preferred=(
                        "subject_id", "group", "age", "sex", "med_state",
                        "session", "tasks_completed", "tasks_expected",
                    ),
                ),
            )

        zf.writestr(
            "session_summary.txt",
            _session_summary_sections(results, common, skipped_by_group).encode("utf-8"),
        )

        # 兼容 V0.1.1–V0.2.0：只有存在旧版试次记录时才输出三次汇总。
        summary_rows = _vowel_summary_rows(results, common)
        if summary_rows:
            zf.writestr("vowel_trials_summary.csv", _summary_csv_bytes(summary_rows))
            zf.writestr("vowel_trials_summary.txt", _summary_text(results, common).encode("utf-8"))
    return buffer.getvalue()


def save_report(result: AnalysisResult, path: str | Path, subject=None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(build_report(result, subject), encoding="utf-8")
    return p
