"""Local session state for task-rail control and feedback throttling."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from runtime_v2.events.event_types import RuntimeEvent
from runtime_v2.tasking.task_profiles import TaskProfile, get_task_profile
from shared.schemas import ASRSegment, FocusState, QualityState


@dataclass
class SessionState:
    """Local state owned by one worker, never shared across threads."""

    current_task_id: str
    recording_status: str = "starting"
    current_phase: str = "准备开始"
    active_issue: str | None = None
    focus_lock_state: str = "unknown"
    focus_lock_confidence: float = 0.0
    primary_focus_candidate: str = "unknown"
    focus_objects_present: list[str] = field(default_factory=list)
    latest_quality_state: str = "good"
    latest_asr_status: str = "语音待机"
    latest_audio_level: float = 0.0
    last_final_utterance: str | None = None
    last_any_transcript_ts_ms: float | None = None
    last_relevant_transcript_ts_ms: float | None = None
    last_feedback_at_ms: dict[str, float] = field(default_factory=dict)
    issue_feedback_count: dict[str, int] = field(default_factory=dict)
    recent_events: deque[RuntimeEvent] = field(default_factory=lambda: deque(maxlen=8))
    recent_final_texts: deque[str] = field(default_factory=lambda: deque(maxlen=5))

    @classmethod
    def for_task(cls, task_id: str, *, recording_status: str = "starting") -> "SessionState":
        return cls(current_task_id=task_id, recording_status=recording_status)

    @property
    def task_profile(self) -> TaskProfile:
        return get_task_profile(self.current_task_id)

    def update_focus(self, focus_state: FocusState) -> None:
        self.focus_lock_state = focus_state.focus_lock_state
        self.focus_lock_confidence = focus_state.focus_lock_confidence
        self.primary_focus_candidate = focus_state.primary_focus_candidate
        self.focus_objects_present = list(focus_state.focus_objects_present)

    def update_quality(self, quality_state: QualityState) -> None:
        self.latest_quality_state = quality_state.quality_state

    def update_asr_snapshot(self, snapshot: dict[str, object]) -> None:
        self.latest_asr_status = str(snapshot.get("status", "语音待机"))
        self.latest_audio_level = float(snapshot.get("audio_level", 0.0))

    def note_final_segments(self, segments: list[ASRSegment], *, relevant_texts: list[str]) -> None:
        for segment in segments:
            self.last_any_transcript_ts_ms = segment.timestamp_ms
            if segment.is_final:
                self.last_final_utterance = segment.text or self.last_final_utterance
                if segment.text:
                    self.recent_final_texts.append(segment.text)
        if relevant_texts and segments:
            self.last_relevant_transcript_ts_ms = segments[-1].timestamp_ms

    def should_emit_feedback(self, key: str, now_ms: float, cooldown_ms: int) -> bool:
        last_time = self.last_feedback_at_ms.get(key)
        if last_time is None:
            return True
        return now_ms - last_time >= cooldown_ms

    def mark_feedback(self, key: str, timestamp_ms: float, *, source: str) -> None:
        self.last_feedback_at_ms[key] = timestamp_ms
        if source == "template":
            self.issue_feedback_count[key] = self.issue_feedback_count.get(key, 0) + 1

    def template_attempts(self, key: str) -> int:
        return self.issue_feedback_count.get(key, 0)

    def register_event(self, event: RuntimeEvent) -> None:
        self.recent_events.append(event)
        issue_key = str(event.summary.get("issue_key", ""))
        self.active_issue = issue_key or self.active_issue

    def recent_event_payloads(self) -> list[dict[str, Any]]:
        return [
            {
                "ts_ms": round(event.ts_ms, 3),
                "event_type": event.event_type,
                "priority": event.priority.value,
                "summary": dict(event.summary),
            }
            for event in self.recent_events
        ]

    def recent_transcript_summary(self) -> str:
        return " | ".join(self.recent_final_texts)

    def update_phase(self) -> None:
        if self.latest_quality_state == "high_risk":
            self.current_phase = "先调整采集质量"
            return
        if self.focus_lock_state == "unknown":
            self.current_phase = "让关键对象进入画面"
            return
        if not self.focus_objects_present:
            self.current_phase = "让操作对象保持可见"
            return
        self.current_phase = "继续完成当前步骤"
