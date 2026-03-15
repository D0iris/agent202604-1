"""Evidence schemas for offline_pipeline_v3."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvidencePackRecord:
    session_id: str
    pipeline_version: str
    task_id: str
    task_target_object: str
    utterance_id: str
    timestamp_ms: float
    utterance: str
    candidate_clips: list[dict[str, Any]]
    target_tracks_summary: dict[str, Any]
    contact_summary: dict[str, Any]
    action_segments: list[dict[str, Any]]
    quality_summary: dict[str, Any]
    keyframes: list[dict[str, Any]]
    background_context: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)
