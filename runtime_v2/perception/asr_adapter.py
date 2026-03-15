"""ASR adapter supporting mock/manual input and local Whisper."""

from __future__ import annotations

from shared.schemas import ASRSegment, AudioChunk
from shared.transcript_input import TranscriptInput


class ASRAdapter:
    """Convert audio time progression into final transcript events."""

    def __init__(self, transcript_input: TranscriptInput, local_whisper_asr=None) -> None:
        self.transcript_input = transcript_input
        self.local_whisper_asr = local_whisper_asr

    def start(self) -> None:
        if self.local_whisper_asr is not None:
            self.local_whisper_asr.start()

    def stop(self) -> None:
        if self.local_whisper_asr is not None:
            self.local_whisper_asr.stop()

    def consume(self, audio_chunks: list[AudioChunk], current_time_ms: float) -> list[ASRSegment]:
        if not audio_chunks and current_time_ms <= 0.0 and self.local_whisper_asr is None:
            return []
        results = list(self.transcript_input.consume_ready(current_time_ms))
        if self.local_whisper_asr is not None:
            results.extend(self.local_whisper_asr.consume(audio_chunks))
        results.sort(key=lambda item: item.timestamp_ms)
        return results

    def has_pending(self) -> bool:
        if self.local_whisper_asr is None:
            return False
        return self.local_whisper_asr.has_pending()

    def preview_state(self) -> dict[str, object]:
        if self.local_whisper_asr is not None:
            return self.local_whisper_asr.snapshot()
        return {
            "status": "语音待机",
            "audio_level": 0.0,
            "last_text": "",
            "speech_active": False,
            "is_transcribing": False,
        }
