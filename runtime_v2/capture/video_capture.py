"""Video capture worker with recorder-first behavior and health monitoring."""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from time import perf_counter, sleep

import cv2

from runtime_v2.metrics.metrics_logger import MetricsLogger
from runtime_v2.queues.queue_factory import QueueFactory
from shared.logging import get_logger
from shared.schemas import FramePacket
from shared.timing import SessionClock


LOGGER = get_logger("runtime_v2.video_capture")


class VideoCaptureWorker(threading.Thread):
    """Read video frames and split them into recorder and online-control branches."""

    def __init__(
        self,
        *,
        source: str,
        source_id: str,
        frame_width: int,
        frame_height: int,
        detector_queue,
        hand_queue,
        quality_queue,
        preview_frame_queue,
        recorder_queue,
        metrics: MetricsLogger,
        stop_event: threading.Event,
        clock: SessionClock,
        playback_fps: float,
    ) -> None:
        super().__init__(name="runtime-v2-video-capture", daemon=True)
        self.source = source
        self.source_id = source_id
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.detector_queue = detector_queue
        self.hand_queue = hand_queue
        self.quality_queue = quality_queue
        self.preview_frame_queue = preview_frame_queue
        self.recorder_queue = recorder_queue
        self.metrics = metrics
        self.stop_event = stop_event
        self.clock = clock
        self.playback_fps = playback_fps
        self._is_camera = source.isdigit()
        self._dropped_frame_count = 0
        self._fps_window_start = perf_counter()
        self._fps_window_frames = 0

    def run(self) -> None:
        capture = self._open_capture()
        frame_id = 0
        frame_interval_sec = 0.0 if self.playback_fps <= 0 else 1.0 / self.playback_fps
        self.metrics.update_camera_health(source_alive=True, dropped_frame_count=0)
        try:
            while not self.stop_event.is_set():
                started = perf_counter()
                ok, frame = capture.read()
                read_latency_ms = (perf_counter() - started) * 1000.0
                if not ok or frame is None:
                    self.metrics.update_camera_health(source_alive=self._is_camera, read_latency_ms=round(read_latency_ms, 3))
                    if self._is_camera:
                        sleep(0.01)
                        continue
                    LOGGER.info("video source reached EOF")
                    self.stop_event.set()
                    break

                frame_id += 1
                monotonic_sec = perf_counter()
                capture_ts_ms = self.clock.to_session_ms(monotonic_sec)
                pts_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                if pts_ms <= 0.0:
                    pts_ms = capture_ts_ms
                height, width = frame.shape[:2]
                packet = FramePacket(
                    frame_id=frame_id,
                    pts_ms=pts_ms,
                    capture_ts_ms=capture_ts_ms,
                    monotonic_sec=monotonic_sec,
                    frame_bgr=frame,
                    width=width,
                    height=height,
                    source_id=self.source_id,
                )
                self._offer_recorder(packet)
                self._offer_perception(packet)
                self.metrics.record_capture()
                self._fps_window_frames += 1
                self._update_health(read_latency_ms)

                if not self._is_camera and frame_interval_sec > 0.0:
                    elapsed = perf_counter() - started
                    if elapsed < frame_interval_sec:
                        sleep(frame_interval_sec - elapsed)
        finally:
            self.metrics.update_camera_health(source_alive=False)
            capture.release()

    def _offer_recorder(self, packet: FramePacket) -> None:
        try:
            self.recorder_queue.put_nowait(packet)
        except queue.Full:
            self._dropped_frame_count += 1
            self.metrics.record_drop()
            self.metrics.record_worker_error("video_recorder", "video recorder queue overflow")
            LOGGER.error("video recorder queue overflow; frame dropped from raw recorder path")
        self.metrics.set_queue_size("video_recorder_queue", self.recorder_queue.qsize())

    def _offer_perception(self, packet: FramePacket) -> None:
        for name, target_queue in (
            ("detector_frame_queue", self.detector_queue),
            ("hand_frame_queue", self.hand_queue),
            ("quality_frame_queue", self.quality_queue),
            ("preview_frame_queue", self.preview_frame_queue),
        ):
            if target_queue is None:
                continue
            dropped = QueueFactory.offer_drop_oldest(target_queue, packet)
            if dropped:
                self._dropped_frame_count += 1
                self.metrics.record_drop()
            self.metrics.set_queue_size(name, target_queue.qsize())

    def _update_health(self, read_latency_ms: float) -> None:
        now = perf_counter()
        elapsed = max(1e-6, now - self._fps_window_start)
        capture_fps = self._fps_window_frames / elapsed
        self.metrics.update_camera_health(
            capture_fps=round(capture_fps, 2),
            read_latency_ms=round(read_latency_ms, 3),
            dropped_frame_count=self._dropped_frame_count,
            source_alive=True,
        )
        if elapsed >= 1.0:
            self._fps_window_start = now
            self._fps_window_frames = 0

    def _open_capture(self) -> cv2.VideoCapture:
        if self._is_camera:
            capture = cv2.VideoCapture(int(self.source))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        else:
            path = Path(self.source).expanduser()
            capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")
        return capture
