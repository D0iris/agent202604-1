"""Quality schemas for offline_pipeline_v3."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class QualityScoreRecord:
    session_id: str
    pipeline_version: str
    task_id: str
    low_sharpness_ratio: float
    possible_focus_shift_ratio: float
    persistent_unusable_ratio: float
    target_lock_ratio: float
    required_action_coverage: float
    narration_alignment_ratio: float
    quality_failure_reasons: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)
