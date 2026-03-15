"""Local Whisper ASR for runtime_v2 microphone transcription."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import numpy as np

from shared.logging import get_logger
from shared.schemas import ASRSegment, AudioChunk


LOGGER = get_logger("shared.local_whisper_asr")


@dataclass
class LocalWhisperASRConfig:
    """Configuration for local Whisper ASR."""

    language: str = "zh-CN"
    whisper_model_name: str = "tiny"
    whisper_device: str = "cpu"
    vad_threshold: float = 0.015
    silence_duration_sec: float = 0.8
    min_speech_duration_sec: float = 0.35
    partial_emit_interval_ms: float = 600.0


class LocalWhisperASR:
    """Chunk-driven local Whisper transcriber with simple VAD."""

    def __init__(self, config: LocalWhisperASRConfig) -> None:
        self.config = config
        self._stop_event = threading.Event()
        self._audio_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._segment_queue: queue.Queue[ASRSegment] = queue.Queue()
        self._transcribe_thread: threading.Thread | None = None
        self._whisper_model = None
        self._speech_active = False
        self._speech_start_ms = 0.0
        self._speech_end_ms = 0.0
        self._speech_chunks: list[np.ndarray] = []
        self._silence_ms = 0.0
        self._status_lock = threading.Lock()
        self._status = "语音待机"
        self._last_rms = 0.0
        self._last_text = ""
        self._is_transcribing = False
        self._last_partial_emit_ms = -1e9

    def start(self) -> None:
        """Load Whisper model and start background transcription."""

        if self._transcribe_thread is not None:
            return

        try:
            import whisper
        except ImportError as exc:
            raise RuntimeError("本地 ASR 需要 openai-whisper 依赖。") from exc

        try:
            self._whisper_model = whisper.load_model(
                self.config.whisper_model_name,
                device=self.config.whisper_device,
            )
        except Exception as exc:
            if self.config.whisper_device != "cpu":
                LOGGER.warning("Whisper 在 %s 上加载失败，回退到 cpu: %s", self.config.whisper_device, exc)
                self.config.whisper_device = "cpu"
                self._whisper_model = whisper.load_model(
                    self.config.whisper_model_name,
                    device=self.config.whisper_device,
                )
            else:
                raise RuntimeError(f"加载本地 Whisper 模型失败: {exc}") from exc

        self._transcribe_thread = threading.Thread(
            target=self._transcribe_loop,
            name="runtime-v2-local-whisper",
            daemon=True,
        )
        self._transcribe_thread.start()
        self._set_status("语音待机")

    def stop(self) -> None:
        """Flush pending speech and stop background transcription."""

        self._stop_event.set()
        self._flush_current_speech()
        if self._transcribe_thread is not None and self._transcribe_thread.is_alive():
            self._transcribe_thread.join(timeout=5.0)
        self._set_status("语音已停止")

    def consume(self, audio_chunks: list[AudioChunk]) -> list[ASRSegment]:
        """Ingest audio chunks and drain ready ASR segments."""

        for chunk in audio_chunks:
            self._ingest_chunk(chunk)

        utterances: list[ASRSegment] = []
        while True:
            try:
                utterances.append(self._segment_queue.get_nowait())
            except queue.Empty:
                break
        utterances.sort(key=lambda item: item.timestamp_ms)
        return utterances

    def has_pending(self) -> bool:
        """Return whether speech or transcription work is still pending."""

        return (
            self._speech_active
            or not self._audio_queue.empty()
            or not self._segment_queue.empty()
            or self._is_transcribing
        )

    def snapshot(self) -> dict[str, Any]:
        """Expose UI-safe ASR state for preview rendering."""

        with self._status_lock:
            return {
                "status": self._status,
                "audio_level": self._last_rms,
                "last_text": self._last_text,
                "speech_active": self._speech_active,
                "is_transcribing": self._is_transcribing,
            }

    def _ingest_chunk(self, chunk: AudioChunk) -> None:
        samples = np.asarray(chunk.samples, dtype=np.float32)
        if samples.ndim > 1:
            samples = samples[:, 0]
        if samples.size == 0:
            return

        rms = float(np.sqrt(np.mean(np.square(samples))))
        self._last_rms = rms
        chunk_start_ms = float(chunk.start_ts_ms)
        chunk_end_ms = float(chunk.end_ts_ms)

        if not self._speech_active:
            if rms >= self.config.vad_threshold:
                self._speech_active = True
                self._speech_start_ms = chunk_start_ms
                self._speech_end_ms = chunk_end_ms
                self._speech_chunks = [samples]
                self._silence_ms = 0.0
                self._last_partial_emit_ms = chunk_end_ms
                self._emit_partial(chunk_end_ms)
                self._set_status("检测到说话，请继续")
            else:
                self._set_status("等待你说话")
            return

        self._speech_chunks.append(samples)
        self._speech_end_ms = chunk_end_ms
        if chunk_end_ms - self._last_partial_emit_ms >= self.config.partial_emit_interval_ms:
            self._emit_partial(chunk_end_ms)
            self._last_partial_emit_ms = chunk_end_ms
        if rms >= self.config.vad_threshold:
            self._silence_ms = 0.0
            self._set_status("正在收音，请说完后停一下")
            return

        self._silence_ms += float(chunk.duration_ms)
        if self._silence_ms >= self.config.silence_duration_sec * 1000.0:
            self._flush_current_speech()
        else:
            self._set_status("检测到停顿，准备转写")

    def _emit_partial(self, chunk_end_ms: float) -> None:
        self._segment_queue.put(
            ASRSegment(
                segment_id=f"asr_partial_{uuid4().hex[:12]}",
                text="",
                start_time_ms=self._speech_start_ms,
                end_time_ms=chunk_end_ms,
                timestamp_ms=chunk_end_ms,
                language=self.config.language,
                source_type="asr_local_whisper",
                is_final=False,
                avg_logprob=None,
                no_speech_prob=0.0,
                metadata={
                    "whisper_model": self.config.whisper_model_name,
                    "whisper_device": self.config.whisper_device,
                },
            )
        )

    def _flush_current_speech(self) -> None:
        if not self._speech_active or not self._speech_chunks:
            self._speech_active = False
            self._speech_chunks = []
            self._silence_ms = 0.0
            return

        audio = np.concatenate(self._speech_chunks).astype(np.float32)
        duration_sec = len(audio) / 16000.0
        if duration_sec >= self.config.min_speech_duration_sec:
            self._set_status("正在转写...")
            self._audio_queue.put(
                {
                    "audio": audio,
                    "start_time_ms": self._speech_start_ms,
                    "end_time_ms": self._speech_end_ms,
                }
            )
        else:
            self._set_status("语音太短，请再说清楚一点")

        self._speech_active = False
        self._speech_chunks = []
        self._silence_ms = 0.0

    def _transcribe_loop(self) -> None:
        while not self._stop_event.is_set() or not self._audio_queue.empty():
            try:
                item = self._audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                self._is_transcribing = True
                result = self._whisper_model.transcribe(
                    item["audio"],
                    language=self.config.language.split("-")[0],
                    task="transcribe",
                    verbose=False,
                    fp16=False,
                    condition_on_previous_text=False,
                    temperature=0.0,
                )
                text = str(result.get("text", "")).strip()
                if text:
                    self._last_text = text
                    avg_logprob = _avg_metric(result.get("segments", []), "avg_logprob")
                    no_speech_prob = _avg_metric(result.get("segments", []), "no_speech_prob")
                    self._set_status(f"识别到: {text}")
                    self._segment_queue.put(
                        ASRSegment(
                            segment_id=f"asr_{uuid4().hex[:12]}",
                            text=text,
                            start_time_ms=float(item["start_time_ms"]),
                            end_time_ms=float(item["end_time_ms"]),
                            timestamp_ms=float(item["end_time_ms"]),
                            language=self.config.language,
                            source_type="asr_local_whisper",
                            is_final=True,
                            avg_logprob=avg_logprob,
                            no_speech_prob=no_speech_prob,
                            metadata={
                                "whisper_model": self.config.whisper_model_name,
                                "whisper_device": self.config.whisper_device,
                            },
                        )
                    )
                    LOGGER.info("本地 Whisper 识别结果: %s", text)
                else:
                    self._set_status("没有识别到有效语音")
            except Exception as exc:
                LOGGER.warning("本地 Whisper 转写失败: %s", exc)
                self._set_status("转写失败，请再说一遍")
            finally:
                self._is_transcribing = False

    def _set_status(self, value: str) -> None:
        with self._status_lock:
            self._status = value


def _avg_metric(segments: list[dict[str, Any]], key: str) -> float | None:
    values = [float(item.get(key)) for item in segments if item.get(key) is not None]
    if not values:
        return None
    return round(sum(values) / len(values), 4)
