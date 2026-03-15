"""Event and feedback types for runtime_v2."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Priority(str, Enum):
    """Feedback priority."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"


@dataclass
class RuntimeEvent:
    """Compressed event emitted from task-rail assessments."""

    event_id: str
    ts_ms: float
    event_type: str
    priority: Priority
    task_id: str
    summary: dict[str, Any]
    ttl_ms: int = 6000
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FeedbackMessage:
    """One non-blocking feedback item."""

    feedback_id: str
    event_id: str
    issue_key: str
    message: str
    priority: Priority
    ts_ms: float
    expires_at_ms: float
    source: str = "template"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMRequest:
    """Minimal event summary payload that may be sent to the LLM."""

    event_id: str
    ts_ms: float
    task_id: str
    issue_key: str
    priority: Priority
    recent_events: list[dict[str, Any]]
    recent_transcript_summary: str
    focus_state: dict[str, Any]
    quality_state: dict[str, Any]
    ttl_ms: int


@dataclass(frozen=True)
class LLMDecision:
    """Normalized LLM output schema."""

    event_id: str
    decision: str
    message: str
    ttl_ms: int
    metadata: dict[str, Any] = field(default_factory=dict)
