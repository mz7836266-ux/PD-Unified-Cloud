"""Local persistence for completed voice-analysis records.

The store intentionally keeps only derived results, not raw audio.  It is a
small SQLite-backed component so records survive browser refreshes and
Streamlit restarts without requiring an external database service.

V0.3.0 also persists per-task collection status (``skipped`` / ``failed``) so a
missing task can be distinguished from a task that was never attempted when the
session summary and ZIP export are generated later.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
import zlib
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import TASKS
from .tasks import AnalysisResult


class RecordStoreError(RuntimeError):
    """A persisted analysis record could not be read or written."""


def _to_builtin(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    return value


def _serialise(result: AnalysisResult) -> bytes:
    payload = {
        "task": result.task,
        "task_name": result.task_name,
        "duration_s": result.duration_s,
        "metrics": result.metrics,
        "quality": result.quality,
        "flags": result.flags,
        "tracks": result.tracks,
        "source_name": result.source_name,
        "params": result.params,
        "software_version": result.software_version,
        "session": result.session,
        "trial": result.trial,
        "recorded_at": result.recorded_at,
        "subject": result.subject,
    }
    raw = json.dumps(
        _to_builtin(payload),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return zlib.compress(raw, level=6)


def _deserialise(payload: bytes) -> AnalysisResult:
    data = json.loads(zlib.decompress(payload).decode("utf-8"))
    data["tracks"] = {
        key: np.asarray(values)
        for key, values in data.get("tracks", {}).items()
    }
    return AnalysisResult(**data)


class RecordStore:
    """SQLite persistence keyed by an opaque record identifier."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        connection: sqlite3.Connection | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(self.path), timeout=10.0)
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_results (
                    record_id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    session TEXT NOT NULL,
                    trial INTEGER,
                    task TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    payload BLOB NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_results_subject_recorded
                ON analysis_results(subject_id, recorded_at)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS collection_status (
                    subject_id TEXT NOT NULL,
                    session TEXT NOT NULL,
                    task TEXT NOT NULL,
                    status TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (subject_id, session, task)
                )
                """
            )
            return connection
        except (OSError, sqlite3.Error) as exc:
            if connection is not None:
                connection.close()
            raise RecordStoreError(f"无法打开本地结果数据库：{exc}") from exc

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def save(self, result: AnalysisResult) -> str:
        subject_id = str((result.subject or {}).get("subject_id", "")).strip()
        if not subject_id:
            raise RecordStoreError("保存分析结果前必须填写受试者编号。")
        record_id = uuid.uuid4().hex
        try:
            with self._connection() as connection:
                connection.execute(
                    """
                    INSERT INTO analysis_results
                    (record_id, subject_id, session, trial, task, recorded_at, payload)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record_id,
                        subject_id,
                        result.session or "s1",
                        result.trial,
                        result.task,
                        result.recorded_at,
                        _serialise(result),
                    ),
                )
        except (sqlite3.Error, TypeError, ValueError, zlib.error) as exc:
            raise RecordStoreError(f"分析结果保存失败：{exc}") from exc
        return record_id

    def load_subject(self, subject_id: str) -> list[AnalysisResult]:
        subject_id = subject_id.strip()
        if not subject_id:
            return []
        try:
            with self._connection() as connection:
                rows = connection.execute(
                    """
                    SELECT payload
                    FROM analysis_results
                    WHERE subject_id = ?
                    ORDER BY recorded_at, rowid
                    """,
                    (subject_id,),
                ).fetchall()
            return [_deserialise(row[0]) for row in rows]
        except (sqlite3.Error, TypeError, ValueError, zlib.error, json.JSONDecodeError) as exc:
            raise RecordStoreError(f"读取受试者 {subject_id} 的本地结果失败：{exc}") from exc

    def clear_subject(self, subject_id: str) -> int:
        subject_id = subject_id.strip()
        if not subject_id:
            return 0
        try:
            with self._connection() as connection:
                cursor = connection.execute(
                    "DELETE FROM analysis_results WHERE subject_id = ?",
                    (subject_id,),
                )
                connection.execute(
                    "DELETE FROM collection_status WHERE subject_id = ?",
                    (subject_id,),
                )
                return int(cursor.rowcount)
        except sqlite3.Error as exc:
            raise RecordStoreError(f"清空受试者 {subject_id} 的结果失败：{exc}") from exc

    # ------------------------------------------------------------ 采集状态
    def set_task_status(
        self,
        subject_id: str,
        session: str,
        task: str,
        status: str,
        note: str = "",
    ) -> None:
        """记录某任务未完成的原因（skipped / failed），供汇总与导出使用。"""
        subject_id = subject_id.strip()
        if not subject_id:
            raise RecordStoreError("记录采集状态前必须填写受试者编号。")
        if task not in TASKS:
            raise RecordStoreError(f"未知任务：{task}")
        status = status.strip() or "skipped"
        timestamp = datetime.now().isoformat(timespec="seconds")
        try:
            with self._connection() as connection:
                connection.execute(
                    """
                    INSERT INTO collection_status
                    (subject_id, session, task, status, note, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(subject_id, session, task) DO UPDATE SET
                        status = excluded.status,
                        note = excluded.note,
                        updated_at = excluded.updated_at
                    """,
                    (
                        subject_id,
                        str(session or "s1"),
                        task,
                        status,
                        str(note or "")[:2000],
                        timestamp,
                    ),
                )
        except sqlite3.Error as exc:
            raise RecordStoreError(f"采集状态保存失败：{exc}") from exc

    def load_task_status(
        self,
        subject_id: str,
        session: str | None = None,
    ) -> dict[tuple[str, str], dict]:
        """返回 {(session, task): {"status", "note", "updated_at"}}。"""
        subject_id = subject_id.strip()
        if not subject_id:
            return {}
        sql = (
            "SELECT session, task, status, note, updated_at "
            "FROM collection_status WHERE subject_id = ?"
        )
        params: list[Any] = [subject_id]
        if session is not None:
            sql += " AND session = ?"
            params.append(str(session or "s1"))
        sql += " ORDER BY session, task"
        try:
            with self._connection() as connection:
                rows = connection.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            raise RecordStoreError(f"读取采集状态失败：{exc}") from exc
        return {
            (str(row[0]), str(row[1])): {
                "status": str(row[2]),
                "note": str(row[3] or ""),
                "updated_at": str(row[4]),
            }
            for row in rows
        }

    def clear_task_status(
        self,
        subject_id: str,
        session: str,
        task: str,
    ) -> None:
        subject_id = subject_id.strip()
        if not subject_id:
            return
        try:
            with self._connection() as connection:
                connection.execute(
                    "DELETE FROM collection_status "
                    "WHERE subject_id = ? AND session = ? AND task = ?",
                    (subject_id, str(session or "s1"), task),
                )
        except sqlite3.Error as exc:
            raise RecordStoreError(f"清除采集状态失败：{exc}") from exc
