"""Runtime health collection and periodic logging."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable

from shared.logging import get_logger
from shared.writers import JSONLWriter


LOGGER = get_logger("runtime_v2.metrics")


@dataclass
class MetricsSnapshot:
    """Current runtime_v2 health snapshot."""

    ts_ms: float = 0.0
    camera: dict[str, Any] = field(default_factory=dict)
    mic: dict[str, Any] = field(default_factory=dict)
    recorder: dict[str, Any] = field(default_factory=dict)
    queues: dict[str, int] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)
    worker_errors: dict[str, str] = field(default_factory=dict)


class MetricsLogger(threading.Thread):
    """Collect health snapshots without blocking recorder-first runtime paths."""

    def __init__(
        self,
        *,
        interval_sec: float,
        stop_event: threading.Event,
        now_ms: Callable[[], float],
        session_id: str,
        health_writer: JSONLWriter | None = None,
    ) -> None:
        super().__init__(name="runtime-v2-health", daemon=True)
        self.interval_sec = max(0.5, float(interval_sec))
        self.stop_event = stop_event
        self.now_ms = now_ms
        self.session_id = session_id
        self.health_writer = health_writer
        self._lock = threading.Lock()
        self._camera: dict[str, Any] = {}
        self._mic: dict[str, Any] = {}
        self._recorder: dict[str, Any] = {}
        self._queue_sizes: dict[str, int] = {}
        self._worker_errors: dict[str, str] = {}
        self._capture_total = 0
        self._recorder_total = 0
        self._observation_total = 0
        self._event_total = 0
        self._feedback_total = 0
        self._drop_total = 0
        self._last_snapshot = MetricsSnapshot()
        self._last_capture = 0
        self._last_recorder = 0
        self._last_time = perf_counter()

    def record_capture(self, count: int = 1) -> None:
        with self._lock:
            self._capture_total += max(0, count)

    def record_recorder_write(self, count: int = 1) -> None:
        with self._lock:
            self._recorder_total += max(0, count)

    def record_observation(self, count: int = 1) -> None:
        with self._lock:
            self._observation_total += max(0, count)

    def record_event(self, count: int = 1) -> None:
        with self._lock:
            self._event_total += max(0, count)

    def record_feedback(self, count: int = 1) -> None:
        with self._lock:
            self._feedback_total += max(0, count)

    def record_drop(self, count: int = 1) -> None:
        with self._lock:
            self._drop_total += max(0, count)

    def update_camera_health(self, **payload: Any) -> None:
        with self._lock:
            self._camera.update(payload)

    def update_mic_health(self, **payload: Any) -> None:
        with self._lock:
            self._mic.update(payload)

    def update_recorder_health(self, kind: str, **payload: Any) -> None:
        with self._lock:
            base = dict(self._recorder.get(kind, {}))
            base.update(payload)
            self._recorder[kind] = base

    def set_queue_size(self, name: str, size: int) -> None:
        with self._lock:
            self._queue_sizes[name] = size

    def record_worker_error(self, worker: str, message: str) -> None:
        with self._lock:
            self._worker_errors[worker] = message[:500]

    def clear_worker_error(self, worker: str) -> None:
        with self._lock:
            self._worker_errors.pop(worker, None)

    def snapshot(self) -> MetricsSnapshot:
        with self._lock:
            return MetricsSnapshot(
                ts_ms=self._last_snapshot.ts_ms,
                camera=dict(self._last_snapshot.camera),
                mic=dict(self._last_snapshot.mic),
                recorder=dict(self._last_snapshot.recorder),
                queues=dict(self._last_snapshot.queues),
                counters=dict(self._last_snapshot.counters),
                worker_errors=dict(self._last_snapshot.worker_errors),
            )

    def run(self) -> None:
        while not self.stop_event.wait(self.interval_sec):
            self.flush_once()
        self.flush_once()

    def flush_once(self) -> None:
        now = perf_counter()
        elapsed = max(1e-6, now - self._last_time)
        with self._lock:
            capture_rate = round((self._capture_total - self._last_capture) / elapsed, 2)
            recorder_rate = round((self._recorder_total - self._last_recorder) / elapsed, 2)
            counters = {
                "capture_rate": capture_rate,
                "recorder_write_rate": recorder_rate,
                "observation_count": self._observation_total,
                "event_count": self._event_total,
                "feedback_count": self._feedback_total,
                "dropped_frame_count": self._drop_total,
            }
            self._last_snapshot = MetricsSnapshot(
                ts_ms=round(self.now_ms(), 3),
                camera=dict(self._camera),
                mic=dict(self._mic),
                recorder=dict(self._recorder),
                queues=dict(self._queue_sizes),
                counters=counters,
                worker_errors=dict(self._worker_errors),
            )
            payload = {
                "session_id": self.session_id,
                "ts_ms": self._last_snapshot.ts_ms,
                "camera": self._last_snapshot.camera,
                "mic": self._last_snapshot.mic,
                "recorder": self._last_snapshot.recorder,
                "queues": self._last_snapshot.queues,
                "counters": self._last_snapshot.counters,
                "worker_errors": self._last_snapshot.worker_errors,
            }
            self._last_capture = self._capture_total
            self._last_recorder = self._recorder_total
        self._last_time = now
        LOGGER.info("health | %s", payload)
        if self.health_writer is not None:
            self.health_writer.write_record(payload)
