"""Normalized reasoning annotation types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ReasoningRecord:
    """One structured reasoning annotation for one utterance."""

    reasoning_id: str
    session_id: str
    utterance_id: str
    linked_action_ids: list[str]
    linked_event_ids: list[str]
    target_object: dict[str, Any]
    goal: str
    reason: str
    next_expected_action: str
    success_criterion: str
    consistency: str
    consistency_reason: str
    completeness: dict[str, Any]
    missing_fields: list[str]
    normalized_text: str
    follow_up_question: str
    confidence: float
    llm_metadata: dict[str, Any] = field(default_factory=dict)
