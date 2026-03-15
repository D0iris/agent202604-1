"""Coarse hand observation worker."""

from __future__ import annotations

import math
import queue
import threading
from time import perf_counter

from runtime_v2.metrics.metrics_logger import MetricsLogger
from runtime_v2.queues.queue_factory import QueueFactory
from shared.schemas import FramePacket, HandObservation, HandPose


class HandWorker(threading.Thread):
    """Run coarse hand visibility tracking for online control."""

    def __init__(
        self,
        *,
        frame_queue: queue.Queue,
        result_queue: queue.Queue,
        hand_detector,
        latest_detector_observation,
        metrics: MetricsLogger,
        stop_event: threading.Event,
        max_fps: float,
    ) -> None:
        super().__init__(name="runtime-v2-hand", daemon=True)
        self.frame_queue = frame_queue
        self.result_queue = result_queue
        self.hand_detector = hand_detector
        self.latest_detector_observation = latest_detector_observation
        self.metrics = metrics
        self.stop_event = stop_event
        self.min_interval_sec = 0.0 if max_fps <= 0 else 1.0 / max_fps
        self._last_run = 0.0
        self._latest: HandObservation | None = None
        self._lock = threading.Lock()

    def latest_observation(self) -> HandObservation | None:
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
            hand_poses = self.hand_detector.detect(packet.frame_bgr)
            observation = self._summarize(packet, hand_poses)
            with self._lock:
                self._latest = observation
            QueueFactory.offer_drop_oldest(self.result_queue, observation)
            self.metrics.set_queue_size("hand_result_queue", self.result_queue.qsize())

    def _summarize(self, packet: FramePacket, hand_poses: list[HandPose]) -> HandObservation:
        left_hand_visible = any(item.hand_id.startswith("left") for item in hand_poses)
        right_hand_visible = any(item.hand_id.startswith("right") for item in hand_poses)
        if not left_hand_visible and not right_hand_visible and hand_poses:
            left_hand_visible = True
        count = len(hand_poses)
        if count <= 0:
            two_hand_state = "none"
        elif count == 1:
            two_hand_state = "single_active"
        else:
            two_hand_state = "both_visible"
        detector_observation = self.latest_detector_observation()
        hand_near_focus_object = False
        if detector_observation is not None:
            for hand in hand_poses:
                for item in detector_observation.focus_detections:
                    if _bbox_distance(hand.bbox_xyxy, item.bbox_xyxy) <= 180.0:
                        hand_near_focus_object = True
                        break
                if hand_near_focus_object:
                    break
        return HandObservation(
            ts_ms=packet.capture_ts_ms,
            frame_id=packet.frame_id,
            left_hand_visible=left_hand_visible,
            right_hand_visible=right_hand_visible or (count > 1 and not right_hand_visible),
            any_hand_visible=bool(hand_poses),
            hand_near_focus_object=hand_near_focus_object,
            two_hand_state=two_hand_state,
            hand_poses=hand_poses,
        )


def _bbox_distance(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax = (a[0] + a[2]) / 2.0
    ay = (a[1] + a[3]) / 2.0
    bx = (b[0] + b[2]) / 2.0
    by = (b[1] + b[3]) / 2.0
    return math.dist((ax, ay), (bx, by))
