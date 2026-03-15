"""Centralized runtime metrics collection for the real-time pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

from embodied_data_demo.utils.fps import FPSCounter


@dataclass(frozen=True)
class MetricsSnapshot:
    """Current pipeline metrics snapshot for logs and overlay rendering."""

    capture_fps: float = 0.0
    inference_fps: float = 0.0
    render_fps: float = 0.0
    tracked_count: int = 0
    queue_size: int = 0
    dropped_frames: int = 0
    inference_latency_ms: float = 0.0
    total_latency_ms: float = 0.0


class MetricsStore:
    """Thread-safe performance metrics store shared across worker and pipeline."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._capture_counter = FPSCounter()
        self._inference_counter = FPSCounter()
        self._render_counter = FPSCounter()
        self._snapshot = MetricsSnapshot()

    def record_capture(self, queue_size: int, dropped_frames: int) -> MetricsSnapshot:
        """Update capture-side metrics when a new frame is received."""

        capture_stats = self._capture_counter.update()
        with self._lock:
            self._snapshot = MetricsSnapshot(
                capture_fps=capture_stats.average_fps,
                inference_fps=self._snapshot.inference_fps,
                render_fps=self._snapshot.render_fps,
                tracked_count=self._snapshot.tracked_count,
                queue_size=queue_size,
                dropped_frames=dropped_frames,
                inference_latency_ms=self._snapshot.inference_latency_ms,
                total_latency_ms=self._snapshot.total_latency_ms,
            )
            return self._snapshot

    def record_inference(
        self,
        inference_latency_ms: float,
        queue_size: int,
        dropped_frames: int,
    ) -> MetricsSnapshot:
        """Update metrics after a frame finishes model inference."""

        inference_stats = self._inference_counter.update()
        with self._lock:
            self._snapshot = MetricsSnapshot(
                capture_fps=self._snapshot.capture_fps,
                inference_fps=inference_stats.average_fps,
                render_fps=self._snapshot.render_fps,
                tracked_count=self._snapshot.tracked_count,
                queue_size=queue_size,
                dropped_frames=dropped_frames,
                inference_latency_ms=inference_latency_ms,
                total_latency_ms=self._snapshot.total_latency_ms,
            )
            return self._snapshot

    def record_render(
        self,
        total_latency_ms: float,
        queue_size: int,
        dropped_frames: int,
        tracked_count: int,
    ) -> MetricsSnapshot:
        """Update metrics after a frame completes render preparation."""

        render_stats = self._render_counter.update()
        with self._lock:
            self._snapshot = MetricsSnapshot(
                capture_fps=self._snapshot.capture_fps,
                inference_fps=self._snapshot.inference_fps,
                render_fps=render_stats.average_fps,
                tracked_count=tracked_count,
                queue_size=queue_size,
                dropped_frames=dropped_frames,
                inference_latency_ms=self._snapshot.inference_latency_ms,
                total_latency_ms=total_latency_ms,
            )
            return self._snapshot

    def snapshot(self) -> MetricsSnapshot:
        """Return a copy of the latest metrics state."""

        with self._lock:
            return MetricsSnapshot(
                capture_fps=self._snapshot.capture_fps,
                inference_fps=self._snapshot.inference_fps,
                render_fps=self._snapshot.render_fps,
                tracked_count=self._snapshot.tracked_count,
                queue_size=self._snapshot.queue_size,
                dropped_frames=self._snapshot.dropped_frames,
                inference_latency_ms=self._snapshot.inference_latency_ms,
                total_latency_ms=self._snapshot.total_latency_ms,
            )
