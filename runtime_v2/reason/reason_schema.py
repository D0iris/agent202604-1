"""Reason schema and payloads for runtime_v2."""

from __future__ import annotations

from dataclasses import dataclass


REASON_TYPES = [
    "goal",
    "efficiency",
    "correction",
    "verification",
    "preparation",
    "none",
]


@dataclass(frozen=True)
class ReasonClassification:
    """One normalized reason classification result."""

    utterance_id: str
    utterance: str
    reason_type: str
    confidence: float
    source: str

    @property
    def reason_present(self) -> bool:
        return self.reason_type != "none" and self.confidence > 0.5


@dataclass(frozen=True)
class ReasonLLMRequest:
    """Asynchronous reason-classification request."""

    utterance_id: str
    utterance: str
    task_context: str

