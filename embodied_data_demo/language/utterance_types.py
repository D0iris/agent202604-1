"""Normalized utterance types for session-level language annotations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Utterance:
    """Single utterance aligned to a session timeline."""

    utterance_id: str
    session_id: str
    speaker: str
    start_time_ms: float
    end_time_ms: float
    raw_text: str
    asr_text: str
    language: str
    source_type: str
    metadata: dict[str, Any] = field(default_factory=dict)
