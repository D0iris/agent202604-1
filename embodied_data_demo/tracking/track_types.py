"""Standardized tracked-object types used outside the tracker implementation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class TrackedObject:
    """Normalized tracked object with detection and identity metadata."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]
    mask: np.ndarray
    is_confirmed: bool
    frame_id: int
    timestamp_ms: float
    object_state: dict[str, Any] = field(default_factory=dict)
