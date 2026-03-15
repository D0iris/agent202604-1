"""Window-level quality worker for online capture usability."""

from __future__ import annotations

import queue
import threading
from collections import deque
from dataclasses import dataclass

import cv2

from runtime_v2.metrics.metrics_logger import MetricsLogger
from runtime_v2.quality.blur_detector import detect_blur
from runtime_v2.queues.queue_factory import QueueFactory
from shared.schemas import AudioChunk, DetectorObservation, FramePacket, HandObservation, QualityState


@dataclass
class _BoolSample:
    ts_ms: float
    value: float


class QualityWorker(threading.Thread):
    """Run sampled window-level quality analysis without touching capture timing."""

    def __init__(
        self,
        *,
        frame_queue: queue.Queue,
        audio_queue: queue.Queue,
        state_queue: queue.Queue,
        latest_detector_observation,
        latest_hand_observation,
        metrics: MetricsLogger,
        stop_event: threading.Event,
        sample_fps: float,
        window_ms: int,
        recovery_window_ms: int,
    ) -> None:
        super().__init__(name="runtime-v2-quality", daemon=True)
        self.frame_queue = frame_queue
        self.audio_queue = audio_queue
        self.state_queue = state_queue
        self.latest_detector_observation = latest_detector_observation
        self.latest_hand_observation = latest_hand_observation
        self.metrics = metrics
        self.stop_event = stop_event
        self.min_interval_ms = 0.0 if sample_fps <= 0 else 1000.0 / sample_fps
        self.window_ms = window_ms
        self.recovery_window_ms = recovery_window_ms
        self._last_sample_ms = -1e9
        self._low_sharpness: deque[_BoolSample] = deque()
        self._focus_visible: deque[_BoolSample] = deque()
        self._hand_visible: deque[_BoolSample] = deque()
        self._audio_usable: deque[_BoolSample] = deque()
        self._latest: QualityState | None = None
        self._latest_lock = threading.Lock()

    def latest_state(self) -> QualityState | None:
        with self._latest_lock:
            return self._latest

    def run(self) -> None:
        while (
            not self.stop_event.is_set()
            or not self.frame_queue.empty()
            or not self.audio_queue.empty()
        ):
            self._drain_audio_queue()
            try:
                frame_packet: FramePacket = self.frame_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if frame_packet.capture_ts_ms - self._last_sample_ms < self.min_interval_ms:
                continue
            self._last_sample_ms = frame_packet.capture_ts_ms
            state = self._sample(frame_packet)
            with self._latest_lock:
                self._latest = state
            QueueFactory.offer_drop_oldest(self.state_queue, state)
            self.metrics.set_queue_size("quality_state_queue", self.state_queue.qsize())

    def _drain_audio_queue(self) -> None:
        while True:
            try:
                chunk: AudioChunk = self.audio_queue.get_nowait()
            except queue.Empty:
                break
            clipping_ratio = float(chunk.metadata.get("clipping_ratio", 0.0))
            usable = float(chunk.rms_level >= 0.01 and clipping_ratio < 0.1)
            self._audio_usable.append(_BoolSample(ts_ms=chunk.end_ts_ms, value=usable))
        self.metrics.set_queue_size("quality_audio_queue", self.audio_queue.qsize())

    def _sample(self, frame_packet: FramePacket) -> QualityState:
        blur_score, blur_label = detect_blur(frame_packet.frame_bgr)
        _brightness = float(cv2.cvtColor(frame_packet.frame_bgr, cv2.COLOR_BGR2GRAY).mean())
        detector_observation: DetectorObservation | None = self.latest_detector_observation()
        hand_observation: HandObservation | None = self.latest_hand_observation()
        self._low_sharpness.append(_BoolSample(ts_ms=frame_packet.capture_ts_ms, value=1.0 if blur_label == "blurry" else 0.0))
        self._focus_visible.append(
            _BoolSample(
                ts_ms=frame_packet.capture_ts_ms,
                value=1.0 if detector_observation and detector_observation.focus_objects_seen else 0.0,
            )
        )
        self._hand_visible.append(
            _BoolSample(
                ts_ms=frame_packet.capture_ts_ms,
                value=1.0 if hand_observation and hand_observation.any_hand_visible else 0.0,
            )
        )
        self._trim_window(frame_packet.capture_ts_ms)

        low_sharpness_ratio = _ratio(self._low_sharpness, frame_packet.capture_ts_ms, self.window_ms)
        focus_visible_ratio = _ratio(self._focus_visible, frame_packet.capture_ts_ms, self.window_ms)
        hand_visible_ratio = _ratio(self._hand_visible, frame_packet.capture_ts_ms, self.window_ms)
        audio_usable_ratio = _ratio(self._audio_usable, frame_packet.capture_ts_ms, self.window_ms, default=1.0)

        candidate = "good"
        if low_sharpness_ratio >= 0.6 or focus_visible_ratio <= 0.25 or hand_visible_ratio <= 0.2:
            candidate = "high_risk"
        elif low_sharpness_ratio >= 0.4 or focus_visible_ratio <= 0.45 or hand_visible_ratio <= 0.35 or audio_usable_ratio <= 0.3:
            candidate = "warning"

        if self._latest is not None and self._latest.quality_state != "good":
            recent_low = _ratio(self._low_sharpness, frame_packet.capture_ts_ms, self.recovery_window_ms)
            recent_focus = _ratio(self._focus_visible, frame_packet.capture_ts_ms, self.recovery_window_ms)
            recent_hand = _ratio(self._hand_visible, frame_packet.capture_ts_ms, self.recovery_window_ms)
            recent_audio = _ratio(self._audio_usable, frame_packet.capture_ts_ms, self.recovery_window_ms, default=1.0)
            if recent_low > 0.25 or recent_focus < 0.6 or recent_hand < 0.5 or recent_audio < 0.4:
                candidate = self._latest.quality_state

        return QualityState(
            ts_ms=frame_packet.capture_ts_ms,
            window_ms=self.window_ms,
            low_sharpness_ratio=round(low_sharpness_ratio, 4),
            focus_visible_ratio=round(focus_visible_ratio, 4),
            hand_visible_ratio=round(hand_visible_ratio, 4),
            audio_usable_ratio=round(audio_usable_ratio, 4),
            quality_state=candidate,
            metadata={
                "blur_score": round(float(blur_score), 3),
                "brightness": round(_brightness, 3),
            },
        )

    def _trim_window(self, ts_ms: float) -> None:
        floor = ts_ms - max(self.window_ms, self.recovery_window_ms) - 250.0
        for bucket in (self._low_sharpness, self._focus_visible, self._hand_visible, self._audio_usable):
            while bucket and bucket[0].ts_ms < floor:
                bucket.popleft()


def _ratio(items: deque[_BoolSample], now_ms: float, window_ms: int, *, default: float = 0.0) -> float:
    if window_ms <= 0:
        return 1.0
    relevant = [item.value for item in items if now_ms - item.ts_ms <= window_ms]
    if not relevant:
        return default
    return float(sum(relevant) / len(relevant))
