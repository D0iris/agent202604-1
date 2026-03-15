"""Shared manual/mock transcript input for ASR placeholders."""

from __future__ import annotations

import json
import queue
import select
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Any
from uuid import uuid4

from shared.logging import get_logger
from shared.schemas import ASRSegment


LOGGER = get_logger("shared.transcript_input")


@dataclass
class _PendingTranscript:
    """Internal pending transcript record."""

    text: str
    timestamp_ms: float
    language: str
    source_type: str
    metadata: dict[str, Any]


class TranscriptInput:
    """Collect transcripts from manual stdin or timestamped mock files."""

    def __init__(
        self,
        *,
        mode: str,
        language: str,
        clock_ms: Callable[[], float],
        mock_file: str | None = None,
        inline_items: list[dict[str, Any]] | None = None,
    ) -> None:
        self.mode = mode
        self.language = language
        self.clock_ms = clock_ms
        self.mock_file = mock_file
        self.inline_items = list(inline_items or [])
        self._pending_manual: queue.Queue[_PendingTranscript] = queue.Queue()
        self._mock_items = self._load_mock_items()
        self._mock_index = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start background manual transcript input when enabled."""

        if self.mode != "manual" or self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._manual_loop,
            name="runtime-v2-transcript-input",
            daemon=True,
        )
        self._thread.start()
        LOGGER.info("manual transcript input enabled")

    def stop(self) -> None:
        """Stop background manual transcript input."""

        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)

    def submit_text(self, text: str, *, source_type: str = "manual", metadata: dict[str, Any] | None = None) -> None:
        """Programmatically submit one transcript item."""

        stripped = text.strip()
        if not stripped:
            return
        self._pending_manual.put(
            _PendingTranscript(
                text=stripped,
                timestamp_ms=self.clock_ms(),
                language=self.language,
                source_type=source_type,
                metadata=dict(metadata or {}),
            )
        )

    def consume_ready(self, current_time_ms: float) -> list[ASRSegment]:
        """Return ready transcripts without blocking."""

        results: list[ASRSegment] = []

        while True:
            try:
                item = self._pending_manual.get_nowait()
            except queue.Empty:
                break
            results.append(self._to_segment(item.text, item.timestamp_ms, item.language, item.source_type, item.metadata))

        while self._mock_index < len(self._mock_items):
            item = self._mock_items[self._mock_index]
            if float(item.get("timestamp_ms", 0.0)) > current_time_ms:
                break
            self._mock_index += 1
            text = str(item.get("text", item.get("raw_text", ""))).strip()
            if not text:
                continue
            timestamp_ms = float(item.get("timestamp_ms", current_time_ms))
            results.append(
                self._to_segment(
                    text=text,
                    timestamp_ms=timestamp_ms,
                    language=str(item.get("language", self.language)),
                    source_type=str(item.get("source_type", "mock")),
                    metadata=dict(item.get("metadata", {}) or {}),
                )
            )
        return results

    def _manual_loop(self) -> None:
        if not sys.stdin or sys.stdin.closed:
            LOGGER.warning("stdin unavailable; manual transcript mode disabled")
            return

        while not self._stop_event.is_set():
            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            line = sys.stdin.readline()
            if line == "":
                return
            self.submit_text(line)

    def _load_mock_items(self) -> list[dict[str, Any]]:
        if self.mode != "mock":
            return list(self.inline_items)
        if self.mock_file:
            path = Path(self.mock_file).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"Transcript mock file not found: {path}")
            if path.suffix.lower() == ".jsonl":
                items: list[dict[str, Any]] = []
                with path.open("r", encoding="utf-8") as file:
                    for line in file:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        payload = json.loads(stripped)
                        if isinstance(payload, dict):
                            items.append(payload)
                return items
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                payload = data.get("utterances", [])
                return list(payload) if isinstance(payload, list) else []
            if isinstance(data, list):
                return data
            return []
        return list(self.inline_items)

    @staticmethod
    def _to_segment(
        text: str,
        timestamp_ms: float,
        language: str,
        source_type: str,
        metadata: dict[str, Any],
    ) -> ASRSegment:
        return ASRSegment(
            segment_id=f"asr_{uuid4().hex[:12]}",
            text=text,
            start_time_ms=timestamp_ms,
            end_time_ms=timestamp_ms,
            timestamp_ms=timestamp_ms,
            language=language,
            source_type=source_type,
            is_final=True,
            metadata=metadata,
        )

