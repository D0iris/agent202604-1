"""Semantic annotation schemas for offline_pipeline_v3."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class AnnotationRecord:
    session_id: str
    pipeline_version: str
    annotation_id: str
    timestamp_ms: float
    annotation_type: str
    payload: dict[str, Any]
    evidence_refs: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)
