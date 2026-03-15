"""Track-level schemas for offline_pipeline_v3."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TargetTrackRecord:
    session_id: str
    pipeline_version: str
    track_id: str
    label: str
    alias_group: str
    frame_idx: int
    timestamp_ms: float
    bbox: list[int]
    mask_rle: dict[str, Any] | None
    track_confidence: float
    is_task_target: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HandTrackRecord:
    session_id: str
    pipeline_version: str
    frame_idx: int
    timestamp_ms: float
    hand_id: str
    side: str
    bbox: list[int]
    confidence: float
    keypoints_xy: list[list[float]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)
