"""Event type constants and normalized event dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


ENTER = "enter"
EXIT = "exit"
MOVE = "move"
STOP = "stop"
APPROACH = "approach"
CONTACT = "contact"
SEPARATE = "separate"
PICK = "pick"
PLACE = "place"


@dataclass
class EventParticipant:
    """Single event participant with a semantic role."""

    role: str
    track_id: int
    class_name: str


@dataclass
class ParsedEvent:
    """Normalized event record before schema serialization."""

    event_id: str
    event_type: str
    start_frame: int
    end_frame: int
    start_time_ms: float
    end_time_ms: float
    duration_ms: float
    participants: list[EventParticipant]
    evidence: dict[str, Any]
    result: dict[str, Any] = field(default_factory=dict)
