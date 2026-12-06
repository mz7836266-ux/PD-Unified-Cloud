"""Session/Clip 数据管理：目录布局 + SQLite 索引 + 分析运行记录。

设计原则：
- 原始文件只复制一次，按 clip 独立目录保存；重复导入同一 SHA256 时幂等返回，
  不覆盖、不删除原文件；
- 每次分析生成 analysis_id，参数、软件版本、输入 SHA256、产物 SHA256 全部落库；
- 分析失败/进程中断保留现场，状态标为 failed / interrupted，不伪装成完成；
- SQLite 只存索引和元数据，大文件（原始视频、帧表、CSV）放数据目录。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from .config import DATA_ROOT, VERSION

_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


class StorageError(RuntimeError):
    """数据保存/读取失败。"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _token(value: str, label: str) -> str:
    value = str(value).strip()
    if not _TOKEN_RE.match(value):
        raise StorageError(f"{label} 只能包含字母、数字、下划线、短横线，长度 1–80：{value!r}")
    return value


def _default_modalities(path: Path) -> tuple[str, ...]:
    suffix = path.suffix.lower()
    if suffix in {".wav", ".mp3", ".m4a", ".flac", ".ogg"}:
        return ("audio",)
    if suffix in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        return ("video", "audio")
    if suffix in {".csv", ".parquet"}:
        return ("table",)
    return ("file",)


@dataclass
class SubjectRecord:
    subject_id: str
    group: str = ""
    age: int | str = ""
    sex: str = ""
    med_state: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class SessionRecord:
    session_id: str
    subject_id: str
    session_label: str
    recorded_at: str = ""
    device: str = ""
    operator: str = ""
    status: str = "open"
    created_at: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class ClipRecord:
    clip_id: str
    session_id: str
    subject_id: str
    stage: str
    trial: int | None
    modalities: tuple[str, ...]
    raw_relpath: str
    raw_sha256: str
    original_name: str
    byte_size: int
    imported_at: str
    status: str = "imported"
    metadata: dict = field(default_factory=dict)


@dataclass
class AnalysisRun:
    analysis_id: str
    clip_id: str
    analysis_type: str
    software_version: str
    params: dict
    input_sha256: str
    status: str
    started_at: str
    finished_at: str | None = None
    output_relpath: str = ""
    error: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class ImportResult:
    clip: ClipRecord
    duplicate: bool
    raw_path: Path


class DataStore:
    """SQLite + 文件目录的数据管理。"""

    def __init__(self, root: str | Path = DATA_ROOT):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.sqlite3"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.index_path), timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _init_db(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS subjects (
                    subject_id TEXT PRIMARY KEY,
                    group_label TEXT NOT NULL DEFAULT '',
                    age INTEGER,
                    sex TEXT NOT NULL DEFAULT '',
                    med_state TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL REFERENCES subjects(subject_id),
                    session_label TEXT NOT NULL,
                    recorded_at TEXT NOT NULL DEFAULT '',
                    device TEXT NOT NULL DEFAULT '',
                    operator TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'open',
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS clips (
                    clip_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id),
                    stage TEXT NOT NULL,
                    trial INTEGER,
                    modalities_json TEXT NOT NULL,
                    raw_relpath TEXT NOT NULL,
                    raw_sha256 TEXT NOT NULL,
                    original_name TEXT NOT NULL,
                    byte_size INTEGER NOT NULL,
                    imported_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'imported',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    UNIQUE(session_id, stage, trial, raw_sha256)
                );

                CREATE INDEX IF NOT EXISTS idx_sessions_subject ON sessions(subject_id);
                CREATE INDEX IF NOT EXISTS idx_clips_session ON clips(session_id);
                CREATE INDEX IF NOT EXISTS idx_clips_sha ON clips(raw_sha256);

                CREATE TABLE IF NOT EXISTS analysis_runs (
                    analysis_id TEXT PRIMARY KEY,
                    clip_id TEXT NOT NULL REFERENCES clips(clip_id),
                    analysis_type TEXT NOT NULL,
                    software_version TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    input_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    output_relpath TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_runs_clip ON analysis_runs(clip_id);
                CREATE INDEX IF NOT EXISTS idx_runs_status ON analysis_runs(status);

                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analysis_id TEXT NOT NULL REFERENCES analysis_runs(analysis_id),
                    kind TEXT NOT NULL,
                    relpath TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    byte_size INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    # ---------------------------------------------------------------- subjects
    def add_subject(self, subject_id: str, group: str = "", age: int | str = "",
                    sex: str = "", med_state: str = "", metadata: dict | None = None) -> SubjectRecord:
        subject_id = _token(subject_id, "受试者编号")
        now = _now()
        age_value = int(age) if str(age).strip().isdigit() else None
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO subjects
                (subject_id, group_label, age, sex, med_state, created_at, updated_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(subject_id) DO UPDATE SET
                    group_label=excluded.group_label,
                    age=excluded.age,
                    sex=excluded.sex,
                    med_state=excluded.med_state,
                    updated_at=excluded.updated_at,
                    metadata_json=excluded.metadata_json
                """,
                (subject_id, group, age_value, sex, med_state, now, now, _json(metadata or {})),
            )
        return self.get_subject(subject_id)

    def get_subject(self, subject_id: str) -> SubjectRecord:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM subjects WHERE subject_id=?", (subject_id,)).fetchone()
        if row is None:
            raise StorageError(f"受试者不存在：{subject_id}")
        return self._subject_from_row(row)

    @staticmethod
    def _subject_from_row(row: sqlite3.Row) -> SubjectRecord:
        return SubjectRecord(
            subject_id=row["subject_id"], group=row["group_label"], age=row["age"] or "",
            sex=row["sex"], med_state=row["med_state"], created_at=row["created_at"],
            updated_at=row["updated_at"], metadata=json.loads(row["metadata_json"]),
        )

    # ---------------------------------------------------------------- sessions
    def create_session(self, subject_id: str, session_label: str = "s1",
                       recorded_at: str = "", device: str = "", operator: str = "",
                       metadata: dict | None = None) -> SessionRecord:
        subject_id = _token(subject_id, "受试者编号")
        session_label = _token(session_label, "场次")
        self.get_subject(subject_id)
        now = _now()
        session_id = f"{subject_id}_{session_label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        session_rel = f"subjects/{subject_id}/sessions/{session_id}"
        (self.root / session_rel).mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO sessions
                (session_id, subject_id, session_label, recorded_at, device, operator, status, created_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, 'open', ?, ?)
                """,
                (session_id, subject_id, session_label, recorded_at, device, operator, now,
                 _json(metadata or {})),
            )
        record = self.get_session(session_id)
        _atomic_write(self.root / session_rel / "session.json",
                      json.dumps(self._session_to_dict(record), ensure_ascii=False, indent=2).encode("utf-8"))
        return record

    def get_session(self, session_id: str) -> SessionRecord:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        if row is None:
            raise StorageError(f"采集记录不存在：{session_id}")
        return self._session_from_row(row)

    def list_sessions(self, subject_id: str) -> list[SessionRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM sessions WHERE subject_id=? ORDER BY created_at, session_id",
                (subject_id,),
            ).fetchall()
        return [self._session_from_row(row) for row in rows]

    @staticmethod
    def _session_from_row(row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            session_id=row["session_id"], subject_id=row["subject_id"],
            session_label=row["session_label"], recorded_at=row["recorded_at"],
            device=row["device"], operator=row["operator"], status=row["status"],
            created_at=row["created_at"], metadata=json.loads(row["metadata_json"]),
        )

    @staticmethod
    def _session_to_dict(record: SessionRecord) -> dict:
        return {
            "session_id": record.session_id, "subject_id": record.subject_id,
            "session_label": record.session_label, "recorded_at": record.recorded_at,
            "device": record.device, "operator": record.operator,
            "status": record.status, "created_at": record.created_at,
            "metadata": record.metadata,
        }

    # ---------------------------------------------------------------- clips
    def import_clip(self, session_id: str, stage: str, trial: int | None,
                    source_path: str | Path, modalities: tuple[str, ...] | None = None,
                    metadata: dict | None = None) -> ImportResult:
        session = self.get_session(session_id)
        stage = _token(stage, "阶段")
        if trial is not None:
            trial = int(trial)
            if trial < 1:
                raise StorageError("试次编号必须为正整数。")
        source = Path(source_path)
        if not source.is_file():
            raise StorageError(f"源文件不存在：{source}")
        sha = _sha256_file(source)
        source_size = source.stat().st_size

        with self._connection() as connection:
            existing = connection.execute(
                """
                SELECT * FROM clips
                WHERE session_id=? AND stage=? AND trial IS ? AND raw_sha256=?
                """,
                (session_id, stage, trial, sha),
            ).fetchone()
        if existing is not None:
            clip = self.get_clip(existing["clip_id"])
            return ImportResult(clip=clip, duplicate=True, raw_path=self.raw_path(clip))

        clip_id = f"c_{stage}_{trial if trial is not None else 0}_{uuid.uuid4().hex[:8]}"
        clip_rel = f"subjects/{session.subject_id}/sessions/{session_id}/clips/{clip_id}"
        raw_dir = self.root / clip_rel / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_name = source.name or "original.bin"
        raw_path = raw_dir / raw_name
        temp_path = raw_path.with_name(raw_path.name + ".tmp")
        try:
            shutil.copy2(source, temp_path)
            copied_sha = _sha256_file(temp_path)
            if copied_sha != sha:
                raise StorageError("复制后 SHA256 与源文件不一致。")
            os.replace(temp_path, raw_path)
        except Exception as exc:
            temp_path.unlink(missing_ok=True)
            shutil.rmtree(raw_dir.parent, ignore_errors=True)
            if isinstance(exc, StorageError):
                raise
            raise StorageError(f"原始文件复制失败：{exc}") from exc

        modalities = tuple(modalities or _default_modalities(source))
        raw_relpath = raw_path.relative_to(self.root).as_posix()
        now = _now()
        record = ClipRecord(
            clip_id=clip_id, session_id=session_id, subject_id=session.subject_id,
            stage=stage, trial=trial, modalities=modalities,
            raw_relpath=raw_relpath, raw_sha256=sha, original_name=raw_name,
            byte_size=source_size, imported_at=now, status="imported",
            metadata=dict(metadata or {}),
        )
        try:
            with self._connection() as connection:
                connection.execute(
                    """
                    INSERT INTO clips
                    (clip_id, session_id, stage, trial, modalities_json, raw_relpath,
                     raw_sha256, original_name, byte_size, imported_at, status, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'imported', ?)
                    """,
                    (clip_id, session_id, stage, trial, _json(list(modalities)),
                     raw_relpath, sha, raw_name, source_size, now, _json(record.metadata)),
                )
            _atomic_write(self.root / clip_rel / "clip.json",
                          json.dumps(self._clip_to_dict(record), ensure_ascii=False, indent=2).encode("utf-8"))
        except Exception as exc:
            raw_path.unlink(missing_ok=True)
            shutil.rmtree(raw_dir.parent, ignore_errors=True)
            raise StorageError(f"写入 clip 索引失败：{exc}") from exc
        return ImportResult(clip=record, duplicate=False, raw_path=raw_path)

    def get_clip(self, clip_id: str) -> ClipRecord:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT clips.*, sessions.subject_id AS subject_id
                FROM clips JOIN sessions ON clips.session_id = sessions.session_id
                WHERE clips.clip_id=?
                """,
                (clip_id,),
            ).fetchone()
        if row is None:
            raise StorageError(f"片段不存在：{clip_id}")
        return self._clip_from_row(row)

    def list_clips(self, session_id: str) -> list[ClipRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT clips.*, sessions.subject_id AS subject_id
                FROM clips JOIN sessions ON clips.session_id = sessions.session_id
                WHERE clips.session_id=? ORDER BY clips.imported_at, clips.clip_id
                """,
                (session_id,),
            ).fetchall()
        return [self._clip_from_row(row) for row in rows]

    def raw_path(self, clip: ClipRecord) -> Path:
        path = (self.root / clip.raw_relpath).resolve()
        if self.root not in path.parents:
            raise StorageError("原始文件路径越界。")
        return path

    @staticmethod
    def _clip_from_row(row: sqlite3.Row) -> ClipRecord:
        return ClipRecord(
            clip_id=row["clip_id"], session_id=row["session_id"],
            subject_id=row["subject_id"], stage=row["stage"], trial=row["trial"],
            modalities=tuple(json.loads(row["modalities_json"])), raw_relpath=row["raw_relpath"],
            raw_sha256=row["raw_sha256"], original_name=row["original_name"],
            byte_size=row["byte_size"], imported_at=row["imported_at"],
            status=row["status"], metadata=json.loads(row["metadata_json"]),
        )

    @staticmethod
    def _clip_to_dict(record: ClipRecord) -> dict:
        return {
            "clip_id": record.clip_id, "session_id": record.session_id,
            "subject_id": record.subject_id, "stage": record.stage, "trial": record.trial,
            "modalities": list(record.modalities), "raw_relpath": record.raw_relpath,
            "raw_sha256": record.raw_sha256, "original_name": record.original_name,
            "byte_size": record.byte_size, "imported_at": record.imported_at,
            "status": record.status, "metadata": record.metadata,
        }

    # ---------------------------------------------------------------- analyses
    def start_analysis(self, clip_id: str, analysis_type: str = "blink",
                       software_version: str = VERSION, params: dict | None = None,
                       input_sha256: str | None = None) -> AnalysisRun:
        clip = self.get_clip(clip_id)
        analysis_type = _token(analysis_type, "分析类型")
        now = _now()
        analysis_id = f"a_{clip_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        output_rel = f"{Path(clip.raw_relpath).parent.parent.as_posix()}/analysis/{analysis_id}"
        (self.root / output_rel).mkdir(parents=True, exist_ok=True)
        run = AnalysisRun(
            analysis_id=analysis_id, clip_id=clip_id, analysis_type=analysis_type,
            software_version=software_version, params=dict(params or {}),
            input_sha256=input_sha256 or clip.raw_sha256, status="running",
            started_at=now, output_relpath=output_rel,
        )
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO analysis_runs
                (analysis_id, clip_id, analysis_type, software_version, params_json,
                 input_sha256, status, started_at, output_relpath, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, 'running', ?, ?, ?)
                """,
                (analysis_id, clip_id, analysis_type, software_version,
                 _json(run.params), run.input_sha256, now, output_rel, "{}"),
            )
        return run

    def get_analysis(self, analysis_id: str) -> AnalysisRun:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM analysis_runs WHERE analysis_id=?", (analysis_id,)
            ).fetchone()
        if row is None:
            raise StorageError(f"分析记录不存在：{analysis_id}")
        return self._run_from_row(row)

    def list_analyses(self, clip_id: str) -> list[AnalysisRun]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM analysis_runs WHERE clip_id=? ORDER BY started_at, analysis_id",
                (clip_id,),
            ).fetchall()
        return [self._run_from_row(row) for row in rows]

    def finish_analysis(self, analysis_id: str, artifacts: dict[str, bytes] | None = None,
                        metadata: dict | None = None) -> AnalysisRun:
        run = self.get_analysis(analysis_id)
        if run.status != "running":
            raise StorageError(f"分析状态不是 running：{run.status}")
        output_dir = self.root / run.output_relpath
        output_dir.mkdir(parents=True, exist_ok=True)
        artifact_rows: list[dict] = []
        try:
            for kind, data in (artifacts or {}).items():
                name = Path(kind).name
                if name != kind or name in ("", ".", "..") or "/" in kind or "\\" in kind:
                    raise StorageError(f"非法产物名：{kind!r}")
                target = output_dir / name
                if isinstance(data, str):
                    data = data.encode("utf-8")
                _atomic_write(target, data)
                artifact_rows.append({
                    "kind": name, "relpath": target.relative_to(self.root).as_posix(),
                    "sha256": _sha256_file(target), "byte_size": target.stat().st_size,
                    "created_at": _now(),
                })
            with self._connection() as connection:
                for row in artifact_rows:
                    connection.execute(
                        """
                        INSERT INTO artifacts (analysis_id, kind, relpath, sha256, byte_size, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (analysis_id, row["kind"], row["relpath"], row["sha256"],
                         row["byte_size"], row["created_at"]),
                    )
                connection.execute(
                    """
                    UPDATE analysis_runs
                    SET status='completed', finished_at=?, metadata_json=?
                    WHERE analysis_id=?
                    """,
                    (_now(), _json(metadata or {}), analysis_id),
                )
            manifest = {
                "analysis_id": analysis_id,
                "clip_id": run.clip_id,
                "analysis_type": run.analysis_type,
                "software_version": run.software_version,
                "params": run.params,
                "input_sha256": run.input_sha256,
                "started_at": run.started_at,
                "finished_at": _now(),
                "status": "completed",
                "artifacts": artifact_rows,
                "metadata": metadata or {},
            }
            _atomic_write(output_dir / "manifest.json",
                          json.dumps(manifest, ensure_ascii=False, indent=2, default=str).encode("utf-8"))
        except Exception as exc:
            self.fail_analysis(analysis_id, f"写入分析产物失败：{exc}")
            raise
        return self.get_analysis(analysis_id)

    def add_artifacts(self, analysis_id: str, artifacts: dict[str, bytes],
                      metadata: dict | None = None) -> list[dict]:
        """给已完成的分析追加产物（如人工复核结果），不修改原始文件。"""
        run = self.get_analysis(analysis_id)
        if run.status != "completed":
            raise StorageError(f"只能给已完成的分析追加产物：{run.status}")
        output_dir = self.root / run.output_relpath
        output_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict] = []
        for kind, data in artifacts.items():
            name = Path(kind).name
            if name != kind or name in ("", ".", "..") or "/" in kind or "\\" in kind:
                raise StorageError(f"非法产物名：{kind!r}")
            target = output_dir / name
            if isinstance(data, str):
                data = data.encode("utf-8")
            _atomic_write(target, data)
            rows.append({
                "kind": name, "relpath": target.relative_to(self.root).as_posix(),
                "sha256": _sha256_file(target), "byte_size": target.stat().st_size,
                "created_at": _now(),
            })
        merged_metadata = dict(run.metadata)
        merged_metadata.update(metadata or {})
        with self._connection() as connection:
            for row in rows:
                connection.execute(
                    """
                    INSERT INTO artifacts (analysis_id, kind, relpath, sha256, byte_size, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (analysis_id, row["kind"], row["relpath"], row["sha256"],
                     row["byte_size"], row["created_at"]),
                )
            connection.execute(
                "UPDATE analysis_runs SET metadata_json=? WHERE analysis_id=?",
                (_json(merged_metadata), analysis_id),
            )
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.setdefault("artifacts", []).extend(rows)
            manifest["metadata"] = merged_metadata
            _atomic_write(manifest_path,
                          json.dumps(manifest, ensure_ascii=False, indent=2, default=str).encode("utf-8"))
        return rows

    def fail_analysis(self, analysis_id: str, error: str) -> None:
        run = self.get_analysis(analysis_id)
        if run.status != "running":
            return
        output_dir = self.root / run.output_relpath
        output_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write(output_dir / "error.txt", str(error).encode("utf-8"))
        with self._connection() as connection:
            connection.execute(
                """
                UPDATE analysis_runs
                SET status='failed', finished_at=?, error=?
                WHERE analysis_id=? AND status='running'
                """,
                (_now(), str(error), analysis_id),
            )

    def recover_interrupted(self) -> int:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE analysis_runs
                SET status='interrupted', finished_at=?,
                    error=CASE WHEN error='' THEN '进程中断，未正常完成。' ELSE error END
                WHERE status='running'
                """,
                (_now(),),
            )
            return int(cursor.rowcount)

    def run_analysis(self, clip_id: str, analysis_type: str, params: dict,
                     fn: Callable[[ClipRecord], dict[str, bytes]],
                     software_version: str = VERSION,
                     metadata: dict | None = None) -> AnalysisRun:
        run = self.start_analysis(clip_id, analysis_type, software_version, params)
        try:
            clip = self.get_clip(clip_id)
            artifacts = fn(clip)
            return self.finish_analysis(run.analysis_id, artifacts, metadata)
        except Exception as exc:
            self.fail_analysis(run.analysis_id, str(exc))
            raise

    @staticmethod
    def _run_from_row(row: sqlite3.Row) -> AnalysisRun:
        return AnalysisRun(
            analysis_id=row["analysis_id"], clip_id=row["clip_id"],
            analysis_type=row["analysis_type"], software_version=row["software_version"],
            params=json.loads(row["params_json"]), input_sha256=row["input_sha256"],
            status=row["status"], started_at=row["started_at"],
            finished_at=row["finished_at"], output_relpath=row["output_relpath"],
            error=row["error"], metadata=json.loads(row["metadata_json"]),
        )

    def list_artifacts(self, analysis_id: str) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM artifacts WHERE analysis_id=? ORDER BY artifact_id",
                (analysis_id,),
            ).fetchall()
        return [dict(row) for row in rows]
