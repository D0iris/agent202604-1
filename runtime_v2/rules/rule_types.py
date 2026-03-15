"""Rule evaluation types for the task-rail controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from runtime_v2.events.event_types import Priority
from shared.schemas import ASRSegment, FocusState, ObservationSnapshot, QualityState


@dataclass
class RuleSignal:
    """One active task-rail issue signal."""

    key: str
    category: str
    priority: Priority
    confidence: float
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskRailAssessment:
    """Window-level rule output consumed by the event aggregator."""

    ts_ms: float
    task_id: str
    focus_state: FocusState
    quality_state: QualityState
    recent_transcript_summary: str
    final_transcripts: list[ASRSegment]
    signals: list[RuleSignal]
    observation: ObservationSnapshot
