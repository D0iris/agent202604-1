"""Non-blocking feedback output worker."""

from __future__ import annotations

import queue
import threading

from runtime_v2.events.event_types import FeedbackMessage
from runtime_v2.metrics.metrics_logger import MetricsLogger
from runtime_v2.queues.queue_factory import QueueFactory
from shared.schemas import PreviewFeedbackPacket
from shared.writers import JSONLWriter


class FeedbackWorker(threading.Thread):
    """Emit feedback to log/UI without affecting recorder-first runtime paths."""

    def __init__(
        self,
        *,
        feedback_queue: queue.Queue,
        feedback_writer: JSONLWriter,
        metrics: MetricsLogger,
        stop_event: threading.Event,
        now_ms,
        session_id: str,
        preview_feedback_queue: queue.Queue | None = None,
    ) -> None:
        super().__init__(name="runtime-v2-feedback", daemon=True)
        self.feedback_queue = feedback_queue
        self.feedback_writer = feedback_writer
        self.metrics = metrics
        self.stop_event = stop_event
        self.now_ms = now_ms
        self.session_id = session_id
        self.preview_feedback_queue = preview_feedback_queue

    def run(self) -> None:
        post_stop_empty_polls = 0
        while True:
            try:
                feedback: FeedbackMessage = self.feedback_queue.get(timeout=0.2)
            except queue.Empty:
                if self.stop_event.is_set():
                    post_stop_empty_polls += 1
                    if post_stop_empty_polls >= 5:
                        break
                continue
            post_stop_empty_polls = 0
            if self.now_ms() > feedback.expires_at_ms:
                continue
            self.feedback_writer.write_record(
                {
                    "session_id": self.session_id,
                    "ts_ms": round(feedback.ts_ms, 3),
                    "feedback_id": feedback.feedback_id,
                    "event_id": feedback.event_id,
                    "issue_key": feedback.issue_key,
                    "message": feedback.message,
                    "priority": feedback.priority.value,
                    "expires_at_ms": round(feedback.expires_at_ms, 3),
                    "source": feedback.source,
                    "metadata": dict(feedback.metadata),
                }
            )
            if self.preview_feedback_queue is not None:
                QueueFactory.offer_drop_oldest(
                    self.preview_feedback_queue,
                    PreviewFeedbackPacket(
                        feedback_id=feedback.feedback_id,
                        message=feedback.message,
                        priority=feedback.priority.value,
                        created_at_ms=feedback.ts_ms,
                        source=feedback.source,
                        issue_key=feedback.issue_key,
                    ),
                )
            self.metrics.record_feedback()
            self.metrics.set_queue_size("feedback_queue", self.feedback_queue.qsize())
