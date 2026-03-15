"""Audio capture worker with microphone/mock modes and health monitoring."""

from __future__ import annotations

import queue
import threading
from collections import deque
from time import perf_counter, sleep

import numpy as np

from runtime_v2.metrics.metrics_logger import MetricsLogger
from runtime_v2.queues.queue_factory import QueueFactory
from shared.logging import get_logger
from shared.schemas import AudioChunk
from shared.timing import SessionClock


LOGGER = get_logger("runtime_v2.audio_capture")


class AudioCaptureWorker(threading.Thread):
    """Capture audio chunks and split them into recorder, ASR, and quality branches."""

    def __init__(
        self,
        *,
        source_mode: str,
        source_id: str,
        sample_rate: int,
        channels: int,
        chunk_ms: int,
        asr_queue,
        quality_audio_queue,
        recorder_queue,
        metrics: MetricsLogger,
        stop_event: threading.Event,
        clock: SessionClock,
    ) -> None:
        super().__init__(name="runtime-v2-audio-capture", daemon=True)
        self.source_mode = source_mode
        self.source_id = source_id
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_ms = chunk_ms
        self.asr_queue = asr_queue
        self.quality_audio_queue = quality_audio_queue
        self.recorder_queue = recorder_queue
        self.metrics = metrics
        self.stop_event = stop_event
        self.clock = clock
        self._stream = None
        self._sounddevice = None
        self._chunk_window_start = perf_counter()
        self._chunk_window_count = 0
        self._silence_window: deque[float] = deque(maxlen=12)
        self._clipping_window: deque[float] = deque(maxlen=12)

    def run(self) -> None:
        if self.source_mode == "microphone" and not self._open_microphone():
            LOGGER.warning("microphone unavailable; falling back to mock audio")
            self.source_mode = "mock"
        self.metrics.update_mic_health(source_alive=True, rms_level=0.0, silence_ratio=1.0, clipping_ratio=0.0)

        chunk_id = 0
        frames_per_chunk = max(1, int(self.sample_rate * self.chunk_ms / 1000.0))
        chunk_duration_sec = self.chunk_ms / 1000.0
        try:
            while not self.stop_event.is_set():
                started = perf_counter()
                samples = self._read_chunk(frames_per_chunk)
                chunk_id += 1
                monotonic_sec = perf_counter()
                end_ts_ms = self.clock.to_session_ms(monotonic_sec)
                start_ts_ms = max(0.0, end_ts_ms - self.chunk_ms)
                rms_level = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
                clipping_ratio = float(np.mean(np.abs(samples) >= 0.98)) if samples.size else 0.0
                silence_flag = 1.0 if rms_level < 0.01 else 0.0
                self._silence_window.append(silence_flag)
                self._clipping_window.append(clipping_ratio)
                chunk = AudioChunk(
                    chunk_id=chunk_id,
                    start_ts_ms=start_ts_ms,
                    end_ts_ms=end_ts_ms,
                    sample_rate=self.sample_rate,
                    num_samples=int(samples.shape[0]) if samples.ndim > 0 else 0,
                    channels=self.channels,
                    monotonic_sec=monotonic_sec,
                    samples=samples,
                    rms_level=rms_level,
                    source_id=self.source_id,
                    metadata={
                        "source_mode": self.source_mode,
                        "clipping_ratio": clipping_ratio,
                    },
                )
                self._offer_recorder(chunk)
                self._offer_online(chunk)
                self._chunk_window_count += 1
                self._update_health(rms_level)

                elapsed = perf_counter() - started
                if elapsed < chunk_duration_sec:
                    sleep(chunk_duration_sec - elapsed)
        finally:
            self.metrics.update_mic_health(source_alive=False)
            if self._stream is not None:
                self._stream.close()
                self._stream = None

    def _offer_recorder(self, chunk: AudioChunk) -> None:
        try:
            self.recorder_queue.put_nowait(chunk)
        except queue.Full:
            self.metrics.record_drop()
            self.metrics.record_worker_error("audio_recorder", "audio recorder queue overflow")
            LOGGER.error("audio recorder queue overflow; chunk dropped from raw recorder path")
        self.metrics.set_queue_size("audio_recorder_queue", self.recorder_queue.qsize())

    def _offer_online(self, chunk: AudioChunk) -> None:
        for name, target_queue in (
            ("asr_audio_queue", self.asr_queue),
            ("quality_audio_queue", self.quality_audio_queue),
        ):
            if target_queue is None:
                continue
            dropped = QueueFactory.offer_drop_oldest(target_queue, chunk)
            if dropped:
                self.metrics.record_drop()
            self.metrics.set_queue_size(name, target_queue.qsize())

    def _update_health(self, rms_level: float) -> None:
        now = perf_counter()
        elapsed = max(1e-6, now - self._chunk_window_start)
        chunk_rate = self._chunk_window_count / elapsed
        silence_ratio = float(sum(self._silence_window) / max(len(self._silence_window), 1))
        clipping_ratio = float(sum(self._clipping_window) / max(len(self._clipping_window), 1))
        self.metrics.update_mic_health(
            chunk_rate=round(chunk_rate, 2),
            rms_level=round(rms_level, 5),
            silence_ratio=round(silence_ratio, 4),
            clipping_ratio=round(clipping_ratio, 4),
            source_alive=True,
        )
        if elapsed >= 1.0:
            self._chunk_window_start = now
            self._chunk_window_count = 0

    def _open_microphone(self) -> bool:
        try:
            import sounddevice as sounddevice
        except Exception:
            return False
        self._sounddevice = sounddevice
        try:
            self._stream = sounddevice.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
            )
            self._stream.start()
            return True
        except Exception:
            self._stream = None
            return False

    def _read_chunk(self, frames_per_chunk: int) -> np.ndarray:
        if self.source_mode == "microphone" and self._stream is not None:
            data, _ = self._stream.read(frames_per_chunk)
            if self.channels == 1:
                return np.asarray(data, dtype=np.float32).reshape(-1)
            return np.asarray(data, dtype=np.float32).reshape(-1, self.channels)
        if self.channels == 1:
            return np.zeros((frames_per_chunk,), dtype=np.float32)
        return np.zeros((frames_per_chunk, self.channels), dtype=np.float32)
