"""Action-level schemas for offline_pipeline_v3."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ActionSegmentRecord:
    session_id: str
    pipeline_version: str
    segment_id: str
    task_target_object: str
    action_type: str
    start_ms: float
    end_ms: float
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)
