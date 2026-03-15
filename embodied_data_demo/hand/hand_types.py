"""Normalized hand pose and hand-object contact types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class HandPose:
    """One detected hand with bbox, keypoints, and left/right identity."""

    hand_id: str
    bbox_xyxy: list[float]
    keypoints_xy: list[list[float]]
    handedness_score: float
    detection_score: float
    frame_id: int
    timestamp_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HandObjectContact:
    """One hand-object proximity/contact proxy record."""

    hand_id: str
    object_track_id: int
    object_class_name: str
    distance_score: float
    contact_state: str
    contact_duration: int
    frame_id: int
    timestamp_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)
