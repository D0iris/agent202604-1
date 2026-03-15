"""Session-scoped utterance writer with consistent schema and lifecycle helpers."""

from __future__ import annotations

from typing import Any

from embodied_data_demo.dataset.schemas import build_utterance_record
from embodied_data_demo.dataset.writers import JSONLWriter
from embodied_data_demo.language.utterance_types import Utterance


class UtteranceWriter:
    """Create, cache, and persist utterance records for one session."""

    def __init__(self, session_id: str, writer: JSONLWriter | None = None) -> None:
        self.session_id = session_id
        self.writer = writer
        self._counter = 0
        self._records: list[Utterance] = []

    def add_utterance(
        self,
        *,
        speaker: str,
        start_time_ms: float,
        end_time_ms: float,
        raw_text: str,
        asr_text: str | None = None,
        language: str = "zh-CN",
        source_type: str = "manual",
        metadata: dict[str, Any] | None = None,
    ) -> Utterance:
        """Create one utterance record and optionally persist it immediately."""

        self._counter += 1
        utterance = Utterance(
            utterance_id=f"utt_{self._counter:05d}",
            session_id=self.session_id,
            speaker=speaker,
            start_time_ms=float(start_time_ms),
            end_time_ms=float(end_time_ms),
            raw_text=raw_text,
            asr_text=asr_text if asr_text is not None else raw_text,
            language=language,
            source_type=source_type,
            metadata=dict(metadata or {}),
        )
        self._records.append(utterance)
        if self.writer is not None:
            self.writer.write_record(build_utterance_record(utterance))
        return utterance

    def add_from_payload(self, payload: dict[str, Any]) -> Utterance:
        """Persist one normalized utterance payload."""

        return self.add_utterance(
            speaker=str(payload.get("speaker", "user")),
            start_time_ms=float(payload.get("start_time_ms", 0.0)),
            end_time_ms=float(payload.get("end_time_ms", payload.get("start_time_ms", 0.0))),
            raw_text=str(payload.get("raw_text", "")),
            asr_text=str(payload.get("asr_text", payload.get("raw_text", ""))),
            language=str(payload.get("language", "zh-CN")),
            source_type=str(payload.get("source_type", "manual")),
            metadata=dict(payload.get("metadata", {}) or {}),
        )

    def write_batch(self, utterances: list[dict[str, Any]]) -> list[Utterance]:
        """Persist a batch of normalized utterance payloads."""

        return [self.add_from_payload(item) for item in utterances]

    def records(self) -> list[Utterance]:
        """Return all utterances written for the current session."""

        return list(self._records)

    def flush(self) -> None:
        """Flush the underlying JSONL writer when present."""

        if self.writer is not None:
            self.writer.flush()

    def close(self) -> None:
        """Close the underlying JSONL writer when present."""

        if self.writer is not None:
            self.writer.close()
