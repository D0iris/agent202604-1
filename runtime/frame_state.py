"""Shared runtime frame state for decoupled preview UIs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from embodied_data_demo.hand.hand_types import HandObjectContact, HandPose
from embodied_data_demo.tracking.track_types import TrackedObject
from embodied_data_demo.utils.metrics import MetricsSnapshot


@dataclass(slots=True)
class PipelineFrameState:
    """Full per-frame runtime state produced by the processing pipeline."""

    raw_frame_bgr: np.ndarray
    annotated_frame_bgr: np.ndarray
    frame_id: int
    timestamp_ms: float
    timestamp_sec: float
    session_id: str
    metrics: MetricsSnapshot
    stage_timings: dict[str, float]
    tracked_objects: list[TrackedObject]
    hand_poses: list[HandPose]
    hand_contacts: list[HandObjectContact]
    emitted_events: list[dict[str, Any]]
    emitted_actions: list[dict[str, Any]]


@dataclass(slots=True)
class PreviewFramePayload:
    """Lightweight, UI-facing preview payload safe to move across threads."""

    frame_rgb: np.ndarray
    frame_id: int
    timestamp_sec: float
    session_id: str
    source_fps: float
    pipeline_latency_ms: float
    stage_timings: dict[str, float] = field(default_factory=dict)
    main_object_label: str = ""
    main_action_label: str = ""
    hand_status_summary: str = ""
    utterance_summary: str = ""
    reasoning_summary: str = ""
    warning_flags: list[str] = field(default_factory=list)
