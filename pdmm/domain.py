"""统一数据模型的最小版本：Session / Clip。

Phase 0 只定义结构，不做数据库；Phase 1 再扩展存储。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Clip:
    clip_id: str
    stage: str
    trial: int | None
    path: str
    modalities: tuple[str, ...]
    recorded_at: str = ""
    duration_s: float | None = None
    analysis_start_s: float | None = None
    analysis_end_s: float | None = None
    source: str = "upload"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["modalities"] = list(self.modalities)
        return data


@dataclass
class Session:
    session_id: str
    subject_id: str
    group: str = ""
    age: int | str = ""
    sex: str = ""
    med_state: str = ""
    recorded_at: str = ""
    device: str = ""
    operator: str = ""
    clips: list[Clip] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "subject_id": self.subject_id,
            "group": self.group,
            "age": self.age,
            "sex": self.sex,
            "med_state": self.med_state,
            "recorded_at": self.recorded_at,
            "device": self.device,
            "operator": self.operator,
            "clips": [clip.to_dict() for clip in self.clips],
        }
