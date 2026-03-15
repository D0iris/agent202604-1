"""Audio recorder worker."""

from __future__ import annotations

import queue
import threading

from runtime_v2.metrics.metrics_logger import MetricsLogger
from shared.schemas import AudioChunk
from shared.writers import WaveAudioWriter


class AudioRecorderWorker(threading.Thread):
    """Write raw audio without blocking capture and keep draining on writer failure."""

    def __init__(
        self,
        *,
        recorder_queue: queue.Queue,
        writer: WaveAudioWriter,
        metrics: MetricsLogger,
        stop_event: threading.Event,
        now_ms,
    ) -> None:
        super().__init__(name="runtime-v2-audio-recorder", daemon=True)
        self.recorder_queue = recorder_queue
        self.writer = writer
        self.metrics = metrics
        self.stop_event = stop_event
        self.now_ms = now_ms
        self._write_enabled = True

    def run(self) -> None:
        while not self.stop_event.is_set() or not self.recorder_queue.empty():
            try:
                packet: AudioChunk = self.recorder_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if self._write_enabled:
                try:
                    self.writer.write_chunk(packet.samples)
                    self.metrics.record_recorder_write()
                    self.metrics.update_recorder_health("audio", source_alive=True, last_write_ts_ms=round(self.now_ms(), 3))
                except Exception as exc:
                    self._write_enabled = False
                    self.metrics.record_worker_error("audio_recorder", str(exc))
                    self.metrics.update_recorder_health("audio", source_alive=False, last_error=str(exc))
            self.metrics.set_queue_size("audio_recorder_queue", self.recorder_queue.qsize())
