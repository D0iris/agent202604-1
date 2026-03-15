"""Normalized relation types for frame-level relation export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Relation:
    """One directed relation between two tracked entities."""

    relation_type: str
    subject_track_id: int
    subject_class_name: str
    object_track_id: int
    object_class_name: str
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)
