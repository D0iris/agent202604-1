"""Task-focused detector worker."""

from __future__ import annotations

import queue
import threading
from time import perf_counter

from runtime_v2.metrics.metrics_logger import MetricsLogger
from runtime_v2.queues.queue_factory import QueueFactory
from runtime_v2.tasking.task_profiles import TaskProfile
from runtime_v2.tasking.task_target_config import canonicalize_label
from shared.schemas import DetectedObject, DetectorObservation, FramePacket


class DetectorWorker(threading.Thread):
    """Run low-rate focus-object detection for the online control path."""

    def __init__(
        self,
        *,
        frame_queue: queue.Queue,
        result_queue: queue.Queue,
        detector,
        task_profile: TaskProfile,
        metrics: MetricsLogger,
        stop_event: threading.Event,
        max_fps: float,
    ) -> None:
        super().__init__(name="runtime-v2-detector", daemon=True)
        self.frame_queue = frame_queue
        self.result_queue = result_queue
        self.detector = detector
        self.task_profile = task_profile
        self.metrics = metrics
        self.stop_event = stop_event
        self.min_interval_sec = 0.0 if max_fps <= 0 else 1.0 / max_fps
        self._last_run = 0.0
        self._latest: DetectorObservation | None = None
        self._lock = threading.Lock()

    def latest_observation(self) -> DetectorObservation | None:
        with self._lock:
            return self._latest

    def run(self) -> None:
        while not self.stop_event.is_set() or not self.frame_queue.empty():
            try:
                packet: FramePacket = self.frame_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            now = perf_counter()
            if self.min_interval_sec > 0.0 and now - self._last_run < self.min_interval_sec:
                continue
            self._last_run = now
            detections, latency_ms = self.detector.detect(packet.frame_bgr)
            observation = self._summarize(packet, detections, latency_ms)
            with self._lock:
                self._latest = observation
            QueueFactory.offer_drop_oldest(self.result_queue, observation)
            self.metrics.set_queue_size("detector_result_queue", self.result_queue.qsize())

    def _summarize(
        self,
        packet: FramePacket,
        detections: list[DetectedObject],
        latency_ms: float,
    ) -> DetectorObservation:
        focus_detections: list[DetectedObject] = []
        background_detections: list[DetectedObject] = []
        conf_summary: dict[str, float] = {}
        for item in detections:
            label = canonicalize_label(item.class_name) or item.class_name
            conf_summary[label] = round(max(conf_summary.get(label, 0.0), item.confidence), 4)
            normalized = DetectedObject(
                class_name=label,
                confidence=item.confidence,
                bbox_xyxy=item.bbox_xyxy,
                metadata=dict(item.metadata),
            )
            if label in self.task_profile.focus_set:
                focus_detections.append(normalized)
            elif label in self.task_profile.background_set:
                background_detections.append(normalized)
        focus_detections.sort(key=lambda item: item.confidence, reverse=True)
        background_detections.sort(key=lambda item: item.confidence, reverse=True)
        primary = focus_detections[0].class_name if focus_detections else "unknown"
        focus_presence_score = focus_detections[0].confidence if focus_detections else 0.0
        return DetectorObservation(
            ts_ms=packet.capture_ts_ms,
            frame_id=packet.frame_id,
            focus_objects_seen=[item.class_name for item in focus_detections],
            background_objects_seen=[item.class_name for item in background_detections],
            focus_presence_score=float(focus_presence_score),
            primary_focus_candidate=primary,
            detector_conf_summary=conf_summary,
            focus_detections=focus_detections,
            background_detections=background_detections,
            metadata={"detector_latency_ms": round(latency_ms, 3)},
        )
