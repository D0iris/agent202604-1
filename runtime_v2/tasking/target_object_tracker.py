"""Task focus tracking for realtime collection control."""

from __future__ import annotations

from dataclasses import dataclass

from runtime_v2.tasking.task_profiles import TaskProfile
from runtime_v2.tasking.task_target_config import canonicalize_label
from shared.schemas import DetectorObservation, FocusState, HandObservation


@dataclass(frozen=True)
class FocusTrackResult:
    """Window-level task focus tracking result."""

    task_id: str
    focus_objects_present: list[str]
    primary_focus_candidate: str
    focus_lock_state: str
    focus_lock_confidence: float
    interaction_strength: float
    focus_presence_score: float


class TargetObjectTracker:
    """Track a task focus set without letting background context dominate feedback."""

    def __init__(self, *, stable_threshold: float = 0.62, tentative_threshold: float = 0.35) -> None:
        self.stable_threshold = stable_threshold
        self.tentative_threshold = tentative_threshold

    def track(
        self,
        *,
        detector_observation: DetectorObservation | None,
        hand_observation: HandObservation | None,
        task_profile: TaskProfile,
    ) -> FocusTrackResult:
        if detector_observation is None:
            return FocusTrackResult(
                task_id=task_profile.task_id,
                focus_objects_present=[],
                primary_focus_candidate="unknown",
                focus_lock_state="unknown",
                focus_lock_confidence=0.0,
                interaction_strength=1.0 if hand_observation and hand_observation.hand_near_focus_object else 0.0,
                focus_presence_score=0.0,
            )

        focus_present = [
            canonicalize_label(name) or name
            for name in detector_observation.focus_objects_seen
            if canonicalize_label(name) in task_profile.focus_set
        ]
        focus_present = list(dict.fromkeys(focus_present))
        primary = canonicalize_label(detector_observation.primary_focus_candidate)
        if primary not in task_profile.focus_set:
            primary = focus_present[0] if focus_present else "unknown"

        presence = max(0.0, min(float(detector_observation.focus_presence_score), 1.0))
        interaction_strength = 1.0 if hand_observation and hand_observation.hand_near_focus_object else 0.0
        lock_confidence = max(0.0, min(presence * 0.7 + interaction_strength * 0.3, 1.0))
        if lock_confidence >= self.stable_threshold and focus_present:
            lock_state = "stable"
        elif lock_confidence >= self.tentative_threshold and focus_present:
            lock_state = "tentative"
        else:
            lock_state = "unknown"
            if not focus_present:
                primary = "unknown"

        return FocusTrackResult(
            task_id=task_profile.task_id,
            focus_objects_present=focus_present,
            primary_focus_candidate=primary,
            focus_lock_state=lock_state,
            focus_lock_confidence=round(lock_confidence, 4),
            interaction_strength=round(interaction_strength, 4),
            focus_presence_score=round(presence, 4),
        )

    @staticmethod
    def to_focus_state(result: FocusTrackResult, *, ts_ms: float) -> FocusState:
        """Convert a focus track result into the shared FocusState schema."""

        return FocusState(
            task_id=result.task_id,
            ts_ms=ts_ms,
            focus_objects_present=list(result.focus_objects_present),
            primary_focus_candidate=result.primary_focus_candidate,
            focus_lock_state=result.focus_lock_state,
            focus_lock_confidence=result.focus_lock_confidence,
            interaction_strength=result.interaction_strength,
            focus_presence_score=result.focus_presence_score,
        )
