"""Guidance worker that converts low-rate events into feedback messages."""

from __future__ import annotations

import queue
import threading
from uuid import uuid4

from runtime_v2.events.event_types import FeedbackMessage, LLMRequest, RuntimeEvent
from runtime_v2.guidance.llm_responder import should_call_llm
from runtime_v2.metrics.metrics_logger import MetricsLogger
from runtime_v2.state.session_state import SessionState


class GuidanceManager(threading.Thread):
    """Consume events and enqueue template-first, low-frequency feedback."""

    def __init__(
        self,
        *,
        event_queue: queue.Queue,
        feedback_queue: queue.Queue,
        llm_request_queue: queue.Queue,
        template_responder,
        metrics: MetricsLogger,
        state: SessionState,
        stop_event: threading.Event,
        now_ms,
        quality_cooldown_ms: int,
        task_cooldown_ms: int,
        narration_cooldown_ms: int,
        llm_enabled: bool,
    ) -> None:
        super().__init__(name="runtime-v2-guidance", daemon=True)
        self.event_queue = event_queue
        self.feedback_queue = feedback_queue
        self.llm_request_queue = llm_request_queue
        self.template_responder = template_responder
        self.metrics = metrics
        self.state = state
        self.stop_event = stop_event
        self.now_ms = now_ms
        self.quality_cooldown_ms = quality_cooldown_ms
        self.task_cooldown_ms = task_cooldown_ms
        self.narration_cooldown_ms = narration_cooldown_ms
        self.llm_enabled = llm_enabled

    def run(self) -> None:
        post_stop_empty_polls = 0
        while True:
            try:
                event: RuntimeEvent = self.event_queue.get(timeout=0.2)
            except queue.Empty:
                if self.stop_event.is_set():
                    post_stop_empty_polls += 1
                    if post_stop_empty_polls >= 5:
                        break
                continue
            post_stop_empty_polls = 0
            now_ms = self.now_ms()
            if now_ms - event.ts_ms > event.ttl_ms:
                continue
            self.state.register_event(event)
            issue_key = self.template_responder.select_issue(event)
            if issue_key is None:
                continue
            cooldown_ms = self._cooldown_for(event.event_type)
            if not self.state.should_emit_feedback(issue_key, now_ms, cooldown_ms):
                continue

            rendered = self.template_responder.render(event)
            if rendered is not None:
                _, message = rendered
                feedback = FeedbackMessage(
                    feedback_id=f"fb_{uuid4().hex[:12]}",
                    event_id=event.event_id,
                    issue_key=issue_key,
                    message=message,
                    priority=event.priority,
                    ts_ms=now_ms,
                    expires_at_ms=now_ms + min(event.ttl_ms, 4000),
                    source="template",
                    metadata={"event_type": event.event_type},
                )
                self._offer_drop_oldest(self.feedback_queue, feedback)
                self.state.mark_feedback(issue_key, now_ms, source="template")
                self.metrics.set_queue_size("feedback_queue", self.feedback_queue.qsize())

            if not self.llm_enabled:
                continue
            confidence = float(event.metadata.get("confidence", 0.0))
            if not should_call_llm(
                issue_key,
                template_attempts=self.state.template_attempts(issue_key),
                priority=event.priority.value,
                confidence=confidence,
            ):
                continue
            request = LLMRequest(
                event_id=event.event_id,
                ts_ms=event.ts_ms,
                task_id=event.task_id,
                issue_key=issue_key,
                priority=event.priority,
                recent_events=self.state.recent_event_payloads(),
                recent_transcript_summary=self.state.recent_transcript_summary(),
                focus_state=dict(event.summary.get("focus_state", {})),
                quality_state=dict(event.summary.get("quality_state", {})),
                ttl_ms=min(event.ttl_ms, 4000),
            )
            self._offer_drop_oldest(self.llm_request_queue, request)
            self.metrics.set_queue_size("llm_request_queue", self.llm_request_queue.qsize())

    def _cooldown_for(self, event_type: str) -> int:
        if event_type == "quality_event":
            return self.quality_cooldown_ms
        if event_type == "narration_event":
            return self.narration_cooldown_ms
        return self.task_cooldown_ms

    @staticmethod
    def _offer_drop_oldest(target_queue: queue.Queue, item) -> None:
        while True:
            try:
                target_queue.put_nowait(item)
                return
            except queue.Full:
                try:
                    target_queue.get_nowait()
                except queue.Empty:
                    return
