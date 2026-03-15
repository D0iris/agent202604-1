"""Aggregate task-rail assessments into a low-rate event stream."""

from __future__ import annotations

from uuid import uuid4

from runtime_v2.events.event_types import RuntimeEvent
from runtime_v2.rules.rule_types import RuleSignal, TaskRailAssessment


class EventAggregator:
    """Compress repeated rule assessments into a few high-value events."""

    def __init__(self, *, dedupe_window_ms: int = 4000, default_ttl_ms: int = 6000) -> None:
        self.dedupe_window_ms = dedupe_window_ms
        self.default_ttl_ms = default_ttl_ms
        self._last_event_ts_by_key: dict[str, float] = {}
        self._last_signature_by_category: dict[str, str] = {}

    def aggregate(self, assessment: TaskRailAssessment) -> list[RuntimeEvent]:
        events: list[RuntimeEvent] = []
        best_by_category: dict[str, RuleSignal] = {}
        for signal in assessment.signals:
            current = best_by_category.get(signal.category)
            if current is None or _rank(signal) > _rank(current):
                best_by_category[signal.category] = signal

        for category, signal in best_by_category.items():
            issue_key = signal.key
            signature = f"{category}:{issue_key}:{round(signal.confidence, 2)}:{assessment.focus_state.focus_lock_state}:{assessment.quality_state.quality_state}"
            last_ts = self._last_event_ts_by_key.get(issue_key)
            if signature == self._last_signature_by_category.get(category) and last_ts is not None:
                if assessment.ts_ms - last_ts < self.dedupe_window_ms:
                    continue
            events.append(
                RuntimeEvent(
                    event_id=self._new_event_id(),
                    ts_ms=assessment.ts_ms,
                    event_type=category,
                    priority=signal.priority,
                    task_id=assessment.task_id,
                    summary={
                        **dict(signal.summary),
                        "recent_transcript_summary": assessment.recent_transcript_summary,
                        "focus_state": {
                            "focus_objects_present": list(assessment.focus_state.focus_objects_present),
                            "primary_focus_candidate": assessment.focus_state.primary_focus_candidate,
                            "focus_lock_state": assessment.focus_state.focus_lock_state,
                            "focus_lock_confidence": assessment.focus_state.focus_lock_confidence,
                        },
                        "quality_state": {
                            "quality_state": assessment.quality_state.quality_state,
                            "focus_visible_ratio": assessment.quality_state.focus_visible_ratio,
                            "hand_visible_ratio": assessment.quality_state.hand_visible_ratio,
                            "low_sharpness_ratio": assessment.quality_state.low_sharpness_ratio,
                            "audio_usable_ratio": assessment.quality_state.audio_usable_ratio,
                        },
                    },
                    ttl_ms=self.default_ttl_ms,
                    metadata={"confidence": signal.confidence},
                )
            )
            self._last_event_ts_by_key[issue_key] = assessment.ts_ms
            self._last_signature_by_category[category] = signature
        return events

    @staticmethod
    def _new_event_id() -> str:
        return f"evt_{uuid4().hex[:12]}"


def _rank(signal: RuleSignal) -> tuple[int, float]:
    priority_rank = {
        "critical": 3,
        "high": 2,
        "medium": 1,
    }
    return priority_rank.get(signal.priority.value, 0), signal.confidence
