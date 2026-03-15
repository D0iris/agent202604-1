"""Aggregation worker that writes and forwards low-rate events."""

from __future__ import annotations

import queue
import threading

from runtime_v2.events.event_aggregator import EventAggregator
from runtime_v2.metrics.metrics_logger import MetricsLogger
from runtime_v2.queues.queue_factory import QueueFactory
from runtime_v2.rules.rule_types import TaskRailAssessment
from shared.writers import JSONLWriter


class EventAggregationWorker(threading.Thread):
    """Convert task-rail assessments into deduplicated realtime events."""

    def __init__(
        self,
        *,
        assessment_queue: queue.Queue,
        event_queue: queue.Queue,
        aggregator: EventAggregator,
        metrics: MetricsLogger,
        event_writer: JSONLWriter,
        stop_event: threading.Event,
        session_id: str,
    ) -> None:
        super().__init__(name="runtime-v2-event-aggregator", daemon=True)
        self.assessment_queue = assessment_queue
        self.event_queue = event_queue
        self.aggregator = aggregator
        self.metrics = metrics
        self.event_writer = event_writer
        self.stop_event = stop_event
        self.session_id = session_id

    def run(self) -> None:
        post_stop_empty_polls = 0
        while True:
            try:
                assessment: TaskRailAssessment = self.assessment_queue.get(timeout=0.2)
            except queue.Empty:
                if self.stop_event.is_set():
                    post_stop_empty_polls += 1
                    if post_stop_empty_polls >= 5:
                        break
                continue
            post_stop_empty_polls = 0
            for event in self.aggregator.aggregate(assessment):
                self.event_writer.write_record(
                    {
                        "session_id": self.session_id,
                        "ts_ms": round(event.ts_ms, 3),
                        "event_id": event.event_id,
                        "event_type": event.event_type,
                        "priority": event.priority.value,
                        "task_id": event.task_id,
                        "summary": dict(event.summary),
                        "metadata": dict(event.metadata),
                    }
                )
                QueueFactory.offer_drop_oldest(self.event_queue, event)
                self.metrics.record_event()
                self.metrics.set_queue_size("event_queue", self.event_queue.qsize())
