"""任务结果的汇总。

包含两类汇总，二者并存：

1. **V0.1.1–V0.2.0 的持续元音试次汇总**（``trial_summary``）：同一元音、
   同一场次内最多 3 个试次的逐项结果 + 均值 + 标准差。保留它是为了让旧版
   SQLite 记录、旧导出文件和旧测试继续可用。
2. **V0.3.0 的同场次跨任务汇总**（``task_status_rows``、``metric_matrix``、
   ``session_feature_row``、``task_metric_rows``、``summary_text``）：一次采集
   中三个持续元音、朗读、轮替、最长发声各录 1 次；未完成的项目保留占位，
   已完成的项目按任务并列，供界面和 ZIP 导出使用。

所有汇总都只在同一受试者、同一场次内进行；跨受试者或跨场次会明确报错，
避免把不同人的数据静默混在一起。
"""
from __future__ import annotations

import numpy as np

from .config import (
    COLLECTION_NOTE,
    DISCLAIMER,
    KEY_METRICS,
    METRIC_LABELS,
    SESSION_SUMMARY_METRICS,
    SUMMARY_METRICS,
    TASK_ORDER,
    TASKS,
    VERSION,
    VOWEL_SPECS,
)
from .tasks import AnalysisResult

TRIAL_COLUMNS = ("trial_1", "trial_2", "trial_3")


# ---------------------------------------------------------------- 公共工具
def _numeric(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and bool(np.isfinite(value))


def _fmt_value(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, (bool, np.bool_)):
        return "是" if value else "否"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4g}"
    return str(value)


def _subject_id(result: AnalysisResult) -> str:
    return str((result.subject or {}).get("subject_id", "")).strip()


def _subject_dict(results: list[AnalysisResult], subject=None) -> dict:
    """界面传入的受试者信息优先，缺失字段用结果里的快照补足。"""
    info: dict = {}
    if isinstance(subject, str):
        info["subject_id"] = subject.strip()
    elif subject:
        info.update(dict(subject))
    for result in results:
        for key, value in (result.subject or {}).items():
            if value not in (None, "") and not info.get(key):
                info[key] = value
    return info


def _task_results(results: list[AnalysisResult]) -> list[AnalysisResult]:
    return [result for result in results if result.task in TASKS]


def _validate_single_subject(results: list[AnalysisResult], purpose: str) -> None:
    subject_ids = {
        _subject_id(result) for result in _task_results(results) if _subject_id(result)
    }
    if len(subject_ids) > 1:
        raise ValueError(f"{purpose}中包含多个受试者，必须先按 subject_id 分组。")


def _resolve_session(results: list[AnalysisResult], session: str | None) -> str:
    if session is not None:
        return str(session or "s1")
    sessions = {result.session or "s1" for result in _task_results(results)}
    if len(sessions) > 1:
        raise ValueError("汇总中包含多个场次，必须先按 session 分组。")
    return next(iter(sessions), "s1")


# ---------------------------------------------------------------- 旧版试次汇总
def latest_by_trial(
    results: list[AnalysisResult],
    task: str = "vowel",
    session: str | None = None,
) -> dict[int, AnalysisResult]:
    """同一元音、同一场次、同一试次保留 recorded_at 最新的一条。"""
    if task not in VOWEL_SPECS:
        raise ValueError(f"不是持续元音任务：{task}")
    subject_ids = {
        str((result.subject or {}).get("subject_id", "")).strip()
        for result in results
        if result.task == task
        and (session is None or (result.session or "s1") == session)
        and str((result.subject or {}).get("subject_id", "")).strip()
    }
    if len(subject_ids) > 1:
        raise ValueError("汇总中包含多个受试者，必须先按 subject_id 分组。")
    latest: dict[int, AnalysisResult] = {}
    for result in results:
        if result.task != task or result.trial is None:
            continue
        if session is not None and (result.session or "s1") != session:
            continue
        trial = int(result.trial)
        if trial < 1 or trial > 3:
            continue
        current = latest.get(trial)
        if current is None or (result.recorded_at or "") >= (current.recorded_at or ""):
            latest[trial] = result
    return latest


def trial_summary(
    results: list[AnalysisResult],
    task: str = "vowel",
    session: str | None = None,
) -> list[dict]:
    """返回指定元音任务、可直接展示/写 CSV 的试次汇总行。

    每行：metric/label/unit、trial_1..3 原始值、n（该指标可用试次数）、
    mean（算术平均）、sd（样本标准差，n≥2 时才有）。
    """
    matching = [
        result for result in results
        if result.task == task and (
            session is None or (result.session or "s1") == session
        )
    ]
    sessions = {
        result.session or "s1"
        for result in matching
        if result.trial is not None
    }
    if session is None and len(sessions) > 1:
        raise ValueError("汇总中包含多个场次，必须先按 session 分组。")
    latest = latest_by_trial(matching, task, session=session)
    trials = sorted(latest)
    if not trials:
        return []

    keys: list[str] = []
    for key in SUMMARY_METRICS:
        if any(key in latest[t].metrics for t in trials):
            keys.append(key)
    for trial in trials:
        for key, value in latest[trial].metrics.items():
            if key not in keys and _numeric(value):
                keys.append(key)

    rows: list[dict] = []
    for key in keys:
        values = {t: latest[t].metrics.get(key) for t in trials}
        numbers = [float(values[t]) for t in trials if _numeric(values[t])]
        label, unit = METRIC_LABELS.get(key, (key, ""))
        row = {
            "metric": key,
            "label": label,
            "unit": unit,
            "trial_1": values.get(1),
            "trial_2": values.get(2),
            "trial_3": values.get(3),
            "n": len(numbers),
            "mean": float(np.mean(numbers)) if numbers else None,
            "sd": float(np.std(numbers, ddof=1)) if len(numbers) >= 2 else None,
        }
        rows.append(row)
    return rows


# ---------------------------------------------------------------- 同场次跨任务
def latest_per_task(
    results: list[AnalysisResult],
    session: str | None = None,
) -> dict[str, AnalysisResult]:
    """同一场次、每个任务保留 recorded_at 最新的一条。

    V0.3.0 起每个任务只录 1 次；同一任务若因重录/重分析有多条记录，
    界面与汇总只展示最新一条，旧记录仍保留在 metrics.csv 与逐条报告中。
    """
    _validate_single_subject(results, "任务汇总")
    session_key = _resolve_session(results, session)
    latest: dict[str, AnalysisResult] = {}
    for result in results:
        if result.task not in TASKS:
            continue
        if (result.session or "s1") != session_key:
            continue
        current = latest.get(result.task)
        if current is None or (result.recorded_at or "") >= (current.recorded_at or ""):
            latest[result.task] = result
    return latest


def _normalise_skip(skipped, task: str) -> dict | None:
    if not skipped:
        return None
    info = skipped.get(task)
    if info is None:
        return None
    if isinstance(info, str):
        return {"status": "skipped", "note": info}
    return dict(info)


def task_status_rows(
    results: list[AnalysisResult],
    session: str | None = None,
    skipped: dict | None = None,
    expected_tasks: tuple[str, ...] = TASK_ORDER,
) -> list[dict]:
    """列出每个预期任务的状态：已完成 / 已完成（质控未通过）/ 未完成。

    ``skipped`` 为任务键到 ``{"status": "skipped"|"failed", "note": "..."}``
    的映射（界面从本机 SQLite 读取）。没有录音也没有状态记录的任务标为
    “未完成（未上传）”，从而在缺项时仍能生成完整的采集清单。
    """
    session_key = _resolve_session(results, session)
    latest = latest_per_task(results, session=session_key)
    rows: list[dict] = []
    for task in expected_tasks:
        if task not in TASKS:
            continue
        result = latest.get(task)
        skip_info = None if result else _normalise_skip(skipped, task)
        if result is not None:
            quality_ok = bool(result.quality.get("ok", False))
            status_code = "completed" if quality_ok else "completed_with_issues"
            status = "已完成" if quality_ok else "已完成（质控未通过）"
            quality_label = "通过" if quality_ok else "未通过"
        elif skip_info is not None:
            code = str(skip_info.get("status") or "skipped")
            if code == "failed":
                status_code, status = "failed", "未完成（分析失败）"
            else:
                status_code, status = "skipped", "未完成（受试者无法完成）"
            quality_label = "—"
        else:
            status_code, status = "missing", "未完成（未上传）"
            quality_label = "—"
        rows.append({
            "task": task,
            "task_name": TASKS[task].name,
            "short_name": TASKS[task].short_name,
            "status_code": status_code,
            "status": status,
            "completed": result is not None,
            "quality_ok": bool(result.quality.get("ok", False)) if result else False,
            "quality_label": quality_label,
            "duration_s": result.metrics.get("duration_s") if result else None,
            "flag_count": len(result.flags) if result else None,
            "recorded_at": result.recorded_at if result else "",
            "source_name": result.source_name if result else "",
            "source_media": (
                (result.params or {}).get("source_media", "audio") if result else ""
            ),
            "trim_applied": bool((result.params or {}).get("trim_applied")) if result else False,
            "trim_start_s": (result.params or {}).get("trim_start_s") if result else None,
            "trim_end_s": (result.params or {}).get("trim_end_s") if result else None,
            "note": str(skip_info.get("note", "")) if skip_info else "",
        })
    return rows


def metric_matrix(
    results: list[AnalysisResult],
    session: str | None = None,
    expected_tasks: tuple[str, ...] = TASK_ORDER,
) -> tuple[list[str], list[dict]]:
    """把已完成任务的全部数值指标排成“指标 × 任务”矩阵。

    返回 ``(tasks, rows)``：tasks 为有结果的任务键（按 TASK_ORDER），
    rows 每项含 metric/label/unit/values（task -> 值）/n。
    """
    session_key = _resolve_session(results, session)
    latest = latest_per_task(results, session=session_key)
    tasks = [task for task in expected_tasks if task in latest]

    keys: list[str] = []
    for key in SESSION_SUMMARY_METRICS:
        if any(_numeric(latest[task].metrics.get(key)) for task in tasks):
            keys.append(key)
    for task in tasks:
        for key, value in latest[task].metrics.items():
            if key not in keys and _numeric(value):
                keys.append(key)

    rows: list[dict] = []
    for key in keys:
        label, unit = METRIC_LABELS.get(key, (key, ""))
        values = {task: latest[task].metrics.get(key) for task in tasks}
        rows.append({
            "metric": key,
            "label": label,
            "unit": unit,
            "values": values,
            "n": sum(1 for value in values.values() if _numeric(value)),
        })
    return tasks, rows


def key_metric_rows(
    results: list[AnalysisResult],
    session: str | None = None,
    expected_tasks: tuple[str, ...] = TASK_ORDER,
) -> tuple[list[str], list[dict]]:
    """只保留各任务核心指标（界面默认展示），完整指标见 metric_matrix。"""
    session_key = _resolve_session(results, session)
    latest = latest_per_task(results, session=session_key)
    tasks = [task for task in expected_tasks if task in latest]

    keys: list[str] = []
    for task in tasks:
        for key, _unit in KEY_METRICS.get(task, []):
            if key not in keys and _numeric(latest[task].metrics.get(key)):
                keys.append(key)

    rows: list[dict] = []
    for key in keys:
        label, unit = METRIC_LABELS.get(key, (key, ""))
        values = {task: latest[task].metrics.get(key) for task in tasks}
        rows.append({
            "metric": key,
            "label": label,
            "unit": unit,
            "values": values,
            "n": sum(1 for value in values.values() if _numeric(value)),
        })
    return tasks, rows


def session_feature_row(
    results: list[AnalysisResult],
    session: str | None = None,
    subject=None,
) -> dict:
    """一行式特征汇总：一个受试者一个场次一行，指标名带任务前缀。

    这是给统计建模用的宽表：``vowel_f0_median_hz``、``reading_pause_ratio``、
    ``ddk_ddk_rate_syl_per_s`` 等；未完成任务只写状态列，不写数值列。
    """
    session_key = _resolve_session(results, session)
    latest = latest_per_task(results, session=session_key)
    info = _subject_dict(results, subject)
    row: dict = {
        "subject_id": info.get("subject_id", ""),
        "group": info.get("group", ""),
        "age": info.get("age", ""),
        "sex": info.get("sex", ""),
        "med_state": info.get("med_state", ""),
        "session": session_key,
        "tasks_completed": len(latest),
        "tasks_expected": len(TASK_ORDER),
    }
    for task in TASK_ORDER:
        result = latest.get(task)
        row[f"{task}_status"] = "completed" if result else "missing"
        row[f"{task}_quality_ok"] = int(bool(result.quality.get("ok", False))) if result else 0
        row[f"{task}_flag_count"] = len(result.flags) if result else ""
        if result is not None:
            for key, value in result.metrics.items():
                if task == "reading" and key in {
                    "reading_rate_syl_per_s", "reading_rate_syl_per_min", "articulation_rate_syl_per_s"
                } and not result.quality.get("reading_rate_eligible", False):
                    value = None
                row[f"{task}_{key}"] = value
    return row


def task_metric_rows(
    results: list[AnalysisResult],
    session: str | None = None,
    subject=None,
    skipped: dict | None = None,
) -> list[dict]:
    """长表：已完成任务的每个指标一行，便于按 task/metric 筛选。"""
    session_key = _resolve_session(results, session)
    latest = latest_per_task(results, session=session_key)
    info = _subject_dict(results, subject)
    status_by_task = {
        row["task"]: row
        for row in task_status_rows(results, session=session_key, skipped=skipped)
    }
    rows: list[dict] = []
    for task in TASK_ORDER:
        result = latest.get(task)
        if result is None:
            continue
        status_row = status_by_task[task]
        for key, value in result.metrics.items():
            label, unit = METRIC_LABELS.get(key, (key, ""))
            rows.append({
                "subject_id": info.get("subject_id", ""),
                "session": session_key,
                "task": task,
                "task_name": TASKS[task].name,
                "status": status_row["status"],
                "quality_ok": int(status_row["quality_ok"]),
                "flag_count": status_row["flag_count"],
                "metric": key,
                "label": label,
                "unit": unit,
                "value": value,
                "recorded_at": status_row["recorded_at"],
                "source_name": status_row["source_name"],
            })
    return rows


def summary_text(
    results: list[AnalysisResult],
    session: str | None = None,
    subject=None,
    skipped: dict | None = None,
) -> str:
    """人类可读的同场次采集汇总（写入 ZIP 的 session_summary.txt）。"""
    session_key = _resolve_session(results, session)
    info = _subject_dict(results, subject)
    latest = latest_per_task(results, session=session_key)
    status_rows = task_status_rows(results, session=session_key, skipped=skipped)

    lines: list[str] = []
    rule = "=" * 72
    lines.append(rule)
    lines.append(f"PD Voice Lab 同场次采集汇总（V{VERSION}）")
    lines.append(rule)
    lines.append(f"受试者编号：{info.get('subject_id') or '（未填写）'}")
    lines.append(f"分组：{info.get('group') or '未标注'}")
    lines.append(f"年龄：{info.get('age') or '未填写'}")
    lines.append(f"性别：{info.get('sex') or '未填写'}")
    lines.append(f"药物状态：{info.get('med_state') or '未填写'}")
    lines.append(f"场次：{session_key}")
    lines.append(f"已完成任务：{len(latest)}/{len(TASK_ORDER)}")
    lines.append("")
    lines.append("【项目完成情况】")
    for row in status_rows:
        note = f"；备注：{row['note']}" if row.get("note") else ""
        lines.append(
            f"  {row['short_name']:<14} {row['status']:<16}"
            f" 时长 {_fmt_value(row['duration_s'])} s"
            f" · 质控 {row['quality_label']}"
            f" · 提示 {_fmt_value(row['flag_count'])}{note}"
        )

    lines.append("")
    lines.append("【各任务核心指标】")
    for task in TASK_ORDER:
        result = latest.get(task)
        if result is None:
            continue
        lines.append(f"  {TASKS[task].short_name}：")
        for key, _unit in KEY_METRICS.get(task, []):
            label, unit = METRIC_LABELS.get(key, (key, ""))
            value = result.metrics.get(key)
            suffix = f" {unit}" if unit else ""
            lines.append(f"    {label}：{_fmt_value(value)}{suffix}")

    missing = [row["short_name"] for row in status_rows if not row["completed"]]
    if missing:
        lines.append("")
        lines.append(f"未完成项目：{'、'.join(missing)}。缺项按缺失值处理，不做插补。")

    lines.append("")
    lines.append("【说明】")
    lines.append(DISCLAIMER)
    lines.append(COLLECTION_NOTE)
    return "\n".join(lines)
