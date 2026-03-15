"""Normalized action types for robot-usable abstractions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ActionUnit:
    """One abstracted action unit derived from events and states."""

    action_id: str
    session_id: str
    start_frame: int
    end_frame: int
    start_time_ms: float
    end_time_ms: float
    action_type: str
    agent: dict[str, Any]
    object: dict[str, Any]
    evidence: dict[str, Any]
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)
