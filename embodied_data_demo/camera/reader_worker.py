"""Reader worker that continuously captures frames into the latest-frame buffer."""

from __future__ import annotations

from threading import Event, Thread
from time import perf_counter, sleep

from embodied_data_demo.camera.stream import CameraStream
from embodied_data_demo.core.logger import get_logger
from embodied_data_demo.utils.metrics import MetricsStore
from embodied_data_demo.utils.queue_buffer import FramePacket, LatestFrameBuffer


LOGGER = get_logger("embodied_data_demo.reader_worker")


class CameraReaderWorker(Thread):
    """Dedicated camera reader thread for decoupled frame capture."""

    def __init__(
        self,
        camera: CameraStream,
        buffer: LatestFrameBuffer,
        metrics: MetricsStore,
    ) -> None:
        super().__init__(name="camera-reader-worker", daemon=False)
        self.camera = camera
        self.buffer = buffer
        self.metrics = metrics
        self.frame_id = 0
        self.dropped_frames = 0
        self.last_error: Exception | None = None
        self._stop_event = Event()
        self._last_read_failure_log_time = 0.0

    def stop(self) -> None:
        """Signal the worker to stop after the current iteration."""

        self._stop_event.set()

    def run(self) -> None:
        """Read frames from the camera and push them into the bounded buffer."""

        LOGGER.info("camera reader worker started")
        try:
            while not self._stop_event.is_set():
                ok, frame = self.camera.read()
                if not ok or frame is None:
                    self._log_read_failure()
                    sleep(0.01)
                    continue

                self.frame_id += 1
                packet = FramePacket(
                    frame_id=self.frame_id,
                    timestamp=perf_counter(),
                    frame=frame,
                )
                dropped_now = self.buffer.put_latest(packet)
                self.dropped_frames += dropped_now
                self.metrics.record_capture(
                    queue_size=self.buffer.size(),
                    dropped_frames=self.buffer.dropped_count(),
                )
        except Exception as exc:  # pragma: no cover - depends on device runtime.
            self.last_error = exc
            LOGGER.exception("camera reader worker failed: %s", exc)
        finally:
            LOGGER.info(
                "camera reader worker stopped | frames=%s dropped=%s",
                self.frame_id,
                self.buffer.dropped_count(),
            )

    def _log_read_failure(self) -> None:
        """Throttle noisy camera read failure logs during transient issues."""

        current_time = perf_counter()
        if current_time - self._last_read_failure_log_time >= 1.0:
            LOGGER.warning("camera read returned an empty frame")
            self._last_read_failure_log_time = current_time
