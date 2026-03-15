"""ASR worker for low-cost online narration capture."""

from __future__ import annotations

import queue
import threading

from runtime_v2.metrics.metrics_logger import MetricsLogger
from runtime_v2.queues.queue_factory import QueueFactory
from shared.schemas import ASRSegment, AudioChunk
from shared.writers import JSONLWriter


class ASRWorker(threading.Thread):
    """Consume audio chunks and emit partial/final ASR observations."""

    def __init__(
        self,
        *,
        audio_queue: queue.Queue,
        result_queue: queue.Queue,
        transcript_input,
        local_whisper_asr,
        metrics: MetricsLogger,
        narration_writer: JSONLWriter,
        stop_event: threading.Event,
        now_ms,
        session_id: str,
    ) -> None:
        super().__init__(name="runtime-v2-asr", daemon=True)
        self.audio_queue = audio_queue
        self.result_queue = result_queue
        self.transcript_input = transcript_input
        self.local_whisper_asr = local_whisper_asr
        self.metrics = metrics
        self.narration_writer = narration_writer
        self.stop_event = stop_event
        self.now_ms = now_ms
        self.session_id = session_id

    def start_engines(self) -> None:
        self.transcript_input.start()
        if self.local_whisper_asr is not None:
            self.local_whisper_asr.start()

    def stop_engines(self) -> None:
        self.transcript_input.stop()
        if self.local_whisper_asr is not None:
            self.local_whisper_asr.stop()

    def snapshot(self) -> dict[str, object]:
        if self.local_whisper_asr is not None:
            return self.local_whisper_asr.snapshot()
        return {
            "status": "语音待机",
            "audio_level": 0.0,
            "last_text": "",
            "speech_active": False,
            "is_transcribing": False,
        }

    def has_pending(self) -> bool:
        return self.local_whisper_asr.has_pending() if self.local_whisper_asr is not None else False

    def run(self) -> None:
        while not self.stop_event.is_set() or not self.audio_queue.empty() or self.has_pending():
            audio_chunks = self._drain_audio_chunks(timeout=0.2)
            current_time_ms = audio_chunks[-1].end_ts_ms if audio_chunks else self.now_ms()
            segments = list(self.transcript_input.consume_ready(current_time_ms))
            if self.local_whisper_asr is not None:
                segments.extend(self.local_whisper_asr.consume(audio_chunks))
            segments.sort(key=lambda item: item.timestamp_ms)
            for segment in segments:
                self._emit_segment(segment)

    def _emit_segment(self, segment: ASRSegment) -> None:
        QueueFactory.offer_drop_oldest(self.result_queue, segment)
        self.metrics.set_queue_size("asr_result_queue", self.result_queue.qsize())
        self.narration_writer.write_record(
            {
                "session_id": self.session_id,
                "ts_ms": round(segment.timestamp_ms, 3),
                "utterance_id": segment.segment_id,
                "start_ts_ms": round(segment.start_time_ms, 3),
                "end_ts_ms": round(segment.end_time_ms, 3),
                "text": segment.text,
                "is_final": segment.is_final,
                "source_type": segment.source_type,
                "avg_logprob": segment.avg_logprob,
                "no_speech_prob": segment.no_speech_prob,
                "metadata": dict(segment.metadata),
            }
        )

    def _drain_audio_chunks(self, timeout: float) -> list[AudioChunk]:
        items: list[AudioChunk] = []
        try:
            items.append(self.audio_queue.get(timeout=timeout))
        except queue.Empty:
            return items
        while True:
            try:
                items.append(self.audio_queue.get_nowait())
            except queue.Empty:
                break
        self.metrics.set_queue_size("asr_audio_queue", self.audio_queue.qsize())
        return items
