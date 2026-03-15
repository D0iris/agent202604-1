"""Shared structured payloads used by runtime_v2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class DetectedObject:
    """One normalized object detection."""

    class_name: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HandPose:
    """One normalized hand detection."""

    hand_id: str
    bbox_xyxy: tuple[int, int, int, int]
    confidence: float
    keypoints_xy: list[list[float]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FramePacket:
    """Video frame packet shared across capture, recorder, and online workers."""

    frame_id: int
    pts_ms: float
    capture_ts_ms: float
    monotonic_sec: float
    frame_bgr: np.ndarray
    width: int
    height: int
    source_id: str = "cam_front"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def timestamp_ms(self) -> float:
        return self.capture_ts_ms

    @property
    def pts(self) -> float:
        return self.pts_ms


@dataclass
class AudioChunk:
    """Audio chunk shared across capture, recorder, ASR, and health paths."""

    chunk_id: int
    start_ts_ms: float
    end_ts_ms: float
    sample_rate: int
    num_samples: int
    channels: int
    monotonic_sec: float
    samples: np.ndarray
    rms_level: float
    source_id: str = "mic"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def timestamp_ms(self) -> float:
        return self.end_ts_ms

    @property
    def pts(self) -> float:
        return self.end_ts_ms

    @property
    def duration_ms(self) -> float:
        return max(0.0, self.end_ts_ms - self.start_ts_ms)

    @property
    def energy(self) -> float:
        return self.rms_level


@dataclass
class ASRSegment:
    """Partial or final ASR segment used by the online control path."""

    segment_id: str
    text: str
    start_time_ms: float
    end_time_ms: float
    timestamp_ms: float
    language: str
    source_type: str
    is_final: bool = True
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectorObservation:
    """Task-focused detector summary for online control."""

    ts_ms: float
    frame_id: int
    focus_objects_seen: list[str]
    background_objects_seen: list[str]
    focus_presence_score: float
    primary_focus_candidate: str
    detector_conf_summary: dict[str, float]
    focus_detections: list[DetectedObject] = field(default_factory=list)
    background_detections: list[DetectedObject] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HandObservation:
    """Coarse online hand observation used for feedback control."""

    ts_ms: float
    frame_id: int
    left_hand_visible: bool
    right_hand_visible: bool
    any_hand_visible: bool
    hand_near_focus_object: bool
    two_hand_state: str
    hand_poses: list[HandPose] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class QualityState:
    """Window-level capture usability state."""

    ts_ms: float
    window_ms: int
    low_sharpness_ratio: float
    focus_visible_ratio: float
    hand_visible_ratio: float
    audio_usable_ratio: float
    quality_state: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FocusState:
    """Task focus tracking state shared across rules, guidance, and preview."""

    task_id: str
    ts_ms: float
    focus_objects_present: list[str]
    primary_focus_candidate: str
    focus_lock_state: str
    focus_lock_confidence: float
    interaction_strength: float = 0.0
    focus_presence_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ObservationSnapshot:
    """One fused lightweight observation used by the task-rail controller."""

    ts_ms: float
    task_id: str
    frame_id: int | None
    detector: DetectorObservation | None = None
    hand: HandObservation | None = None
    asr_segments: list[ASRSegment] = field(default_factory=list)
    quality: QualityState | None = None
    focus: FocusState | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreviewStatePacket:
    """Latest preview packet for the non-blocking UI path."""

    frame_id: int
    timestamp_ms: float
    frame_bgr: np.ndarray
    recording_status: str
    current_phase: str
    short_hint: str
    status_lights: dict[str, str] = field(default_factory=dict)
    focus_objects_present: list[str] = field(default_factory=list)
    primary_focus_candidate: str | None = None
    focus_lock_state: str = "unknown"
    focus_lock_confidence: float = 0.0
    latest_utterance: str | None = None
    asr_status: str = "语音待机"
    audio_level: float = 0.0
    active_issue: str | None = None
    quality_state: str = "good"


@dataclass
class PreviewFeedbackPacket:
    """UI-safe feedback item shown in the preview window."""

    feedback_id: str
    message: str
    priority: str
    created_at_ms: float
    source: str = "template"
    issue_key: str | None = None
