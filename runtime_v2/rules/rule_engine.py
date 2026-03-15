"""Task-rail rule engine for runtime_v2."""

from __future__ import annotations

from collections import deque

from runtime_v2.events.event_types import Priority
from runtime_v2.rules.rule_types import RuleSignal, TaskRailAssessment
from runtime_v2.state.session_state import SessionState
from runtime_v2.tasking.task_profiles import TaskProfile
from shared.schemas import ASRSegment, FocusState, ObservationSnapshot, QualityState


class RuleEngine:
    """Maintain whether collection is still on the main task rail."""

    def __init__(
        self,
        *,
        focus_missing_window_ms: int,
        hand_missing_window_ms: int,
        narration_sparse_window_ms: int,
        drift_window_ms: int,
    ) -> None:
        self.focus_missing_window_ms = focus_missing_window_ms
        self.hand_missing_window_ms = hand_missing_window_ms
        self.narration_sparse_window_ms = narration_sparse_window_ms
        self.drift_window_ms = drift_window_ms
        self._focus_samples: deque[tuple[float, float]] = deque()
        self._hand_samples: deque[tuple[float, float]] = deque()
        self._interaction_samples: deque[tuple[float, float]] = deque()
        self._relevant_transcript_ts: deque[float] = deque()

    def evaluate(
        self,
        *,
        observation: ObservationSnapshot,
        focus_state: FocusState,
        quality_state: QualityState,
        final_segments: list[ASRSegment],
        state: SessionState,
        task_profile: TaskProfile,
    ) -> TaskRailAssessment:
        ts_ms = observation.ts_ms
        relevant_texts = [segment.text for segment in final_segments if _is_task_related(segment.text, task_profile)]
        state.note_final_segments(final_segments, relevant_texts=relevant_texts)
        self._focus_samples.append((ts_ms, 1.0 if focus_state.focus_lock_state != "unknown" else 0.0))
        hand_visible = 1.0 if observation.hand and observation.hand.any_hand_visible else 0.0
        self._hand_samples.append((ts_ms, hand_visible))
        self._interaction_samples.append((ts_ms, focus_state.interaction_strength))
        if relevant_texts:
            self._relevant_transcript_ts.append(ts_ms)
        self._trim(ts_ms)

        focus_ratio = _window_ratio(self._focus_samples, ts_ms, self.focus_missing_window_ms)
        hand_ratio = _window_ratio(self._hand_samples, ts_ms, self.hand_missing_window_ms)
        interaction_ratio = _window_ratio(self._interaction_samples, ts_ms, self.drift_window_ms)
        recent_relevant_gap = ts_ms - self._relevant_transcript_ts[-1] if self._relevant_transcript_ts else 1e12

        signals: list[RuleSignal] = []
        if quality_state.quality_state != "good":
            signals.append(
                RuleSignal(
                    key="persistent_low_quality",
                    category="quality_event",
                    priority=Priority.HIGH if quality_state.quality_state == "high_risk" else Priority.MEDIUM,
                    confidence=0.82 if quality_state.quality_state == "high_risk" else 0.65,
                    summary={
                        "issue_key": "persistent_low_quality",
                        "quality_state": quality_state.quality_state,
                        "focus_visible_ratio": quality_state.focus_visible_ratio,
                        "hand_visible_ratio": quality_state.hand_visible_ratio,
                        "low_sharpness_ratio": quality_state.low_sharpness_ratio,
                        "audio_usable_ratio": quality_state.audio_usable_ratio,
                    },
                )
            )
        if focus_ratio < 0.25:
            signals.append(
                RuleSignal(
                    key="task_focus_missing",
                    category="task_focus_event",
                    priority=Priority.HIGH,
                    confidence=round(1.0 - focus_ratio, 3),
                    summary={
                        "issue_key": "task_focus_missing",
                        "focus_visible_ratio": round(focus_ratio, 4),
                        "focus_lock_state": focus_state.focus_lock_state,
                        "primary_focus_candidate": focus_state.primary_focus_candidate,
                    },
                )
            )
        if hand_ratio < 0.25:
            signals.append(
                RuleSignal(
                    key="hand_missing",
                    category="task_focus_event",
                    priority=Priority.MEDIUM,
                    confidence=round(1.0 - hand_ratio, 3),
                    summary={
                        "issue_key": "hand_missing",
                        "hand_visible_ratio": round(hand_ratio, 4),
                        "focus_visible_ratio": round(focus_ratio, 4),
                    },
                )
            )
        if recent_relevant_gap >= self.narration_sparse_window_ms:
            signals.append(
                RuleSignal(
                    key="narration_too_sparse",
                    category="narration_event",
                    priority=Priority.MEDIUM,
                    confidence=0.75,
                    summary={
                        "issue_key": "narration_too_sparse",
                        "gap_ms": round(recent_relevant_gap, 3),
                        "recent_transcript_summary": state.recent_transcript_summary(),
                    },
                )
            )
        if focus_ratio < 0.35 and interaction_ratio < 0.2 and recent_relevant_gap >= 8000.0:
            signals.append(
                RuleSignal(
                    key="task_drift_risk",
                    category="task_focus_event",
                    priority=Priority.HIGH,
                    confidence=round(max(0.0, 1.0 - max(focus_ratio, interaction_ratio)), 3),
                    summary={
                        "issue_key": "task_drift_risk",
                        "focus_visible_ratio": round(focus_ratio, 4),
                        "interaction_ratio": round(interaction_ratio, 4),
                        "recent_relevant_gap_ms": round(recent_relevant_gap, 3),
                    },
                )
            )

        return TaskRailAssessment(
            ts_ms=ts_ms,
            task_id=task_profile.task_id,
            focus_state=focus_state,
            quality_state=quality_state,
            recent_transcript_summary=state.recent_transcript_summary(),
            final_transcripts=final_segments,
            signals=signals,
            observation=observation,
        )

    def _trim(self, now_ms: float) -> None:
        floor = now_ms - max(
            self.focus_missing_window_ms,
            self.hand_missing_window_ms,
            self.narration_sparse_window_ms,
            self.drift_window_ms,
        ) - 250.0
        for bucket in (self._focus_samples, self._hand_samples, self._interaction_samples):
            while bucket and bucket[0][0] < floor:
                bucket.popleft()
        while self._relevant_transcript_ts and self._relevant_transcript_ts[0] < floor:
            self._relevant_transcript_ts.popleft()


def _window_ratio(values: deque[tuple[float, float]], now_ms: float, window_ms: int) -> float:
    relevant = [value for ts_ms, value in values if now_ms - ts_ms <= window_ms]
    if not relevant:
        return 0.0
    return float(sum(relevant) / len(relevant))


def _is_task_related(text: str, task_profile: TaskProfile) -> bool:
    lowered = (text or "").strip().lower()
    if not lowered:
        return False
    for keyword in task_profile.narrative_hint_set:
        if keyword and keyword.lower() in lowered:
            return True
    return len(lowered) >= 4
