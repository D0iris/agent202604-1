"""Unified utterance input layer for manual text, mock files, and ASR placeholders."""

from __future__ import annotations

import json
import queue
import select
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Any

from embodied_data_demo.core.logger import get_logger


LOGGER = get_logger("embodied_data_demo.utterance_input")


@dataclass
class _ManualUtterance:
    """Pending manual utterance captured from stdin before session-time conversion."""

    speaker: str
    raw_text: str
    asr_text: str
    language: str
    source_type: str
    start_monotonic_sec: float
    end_monotonic_sec: float
    metadata: dict[str, Any]


class UtteranceInput:
    """Collect utterances from manual stdin, mock files, or ASR placeholders."""

    def __init__(
        self,
        *,
        mode: str,
        language: str,
        speaker: str = "user",
        mock_file: str | None = None,
        inline_mock_utterances: list[dict[str, Any]] | None = None,
    ) -> None:
        self.mode = mode
        self.language = language
        self.speaker = speaker
        self.mock_file = mock_file
        self.inline_mock_utterances = list(inline_mock_utterances or [])
        self._manual_queue: queue.Queue[_ManualUtterance] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start background input capture when manual mode is enabled."""

        if self.mode != "manual":
            return
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._manual_input_loop,
            name="utterance-input",
            daemon=True,
        )
        self._thread.start()
        LOGGER.info("manual utterance input enabled; type in the terminal and press Enter")

    def stop(self) -> None:
        """Stop background input capture and join briefly."""

        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
            if self._thread.is_alive():
                LOGGER.warning("manual utterance input thread did not stop within timeout")

    def get_new_utterances(
        self,
        monotonic_to_session_ms: Callable[[float], float],
    ) -> list[dict[str, Any]]:
        """Drain and normalize newly captured utterances."""

        utterances: list[dict[str, Any]] = []
        while True:
            try:
                pending = self._manual_queue.get_nowait()
            except queue.Empty:
                break
            utterances.append(
                {
                    "speaker": pending.speaker,
                    "start_time_ms": monotonic_to_session_ms(pending.start_monotonic_sec),
                    "end_time_ms": monotonic_to_session_ms(pending.end_monotonic_sec),
                    "raw_text": pending.raw_text,
                    "asr_text": pending.asr_text,
                    "language": pending.language,
                    "source_type": pending.source_type,
                    "metadata": dict(pending.metadata),
                }
            )
        return utterances

    def load_mock_utterances(self) -> list[dict[str, Any]]:
        """Load mock utterances from file or inline config."""

        if self.mock_file:
            return self._load_mock_file(Path(self.mock_file).expanduser())
        return self._normalize_mock_records(self.inline_mock_utterances)

    def get_asr_placeholder_utterances(self) -> list[dict[str, Any]]:
        """Reserved hook for future ASR integration; currently returns no utterances."""

        return []

    def submit_manual_text(
        self,
        text: str,
        *,
        speaker: str | None = None,
        start_monotonic_sec: float | None = None,
        end_monotonic_sec: float | None = None,
        source_type: str = "manual",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Programmatically enqueue one manual utterance for tests or future UI hooks."""

        stripped = text.strip()
        if not stripped:
            return
        timestamp = perf_counter()
        self._manual_queue.put(
            _ManualUtterance(
                speaker=speaker or self.speaker,
                raw_text=stripped,
                asr_text=stripped,
                language=self.language,
                source_type=source_type,
                start_monotonic_sec=start_monotonic_sec if start_monotonic_sec is not None else timestamp,
                end_monotonic_sec=end_monotonic_sec if end_monotonic_sec is not None else timestamp,
                metadata=dict(metadata or {}),
            )
        )

    def _manual_input_loop(self) -> None:
        if not sys.stdin or sys.stdin.closed:
            LOGGER.warning("stdin is unavailable; manual utterance input is disabled")
            return

        while not self._stop_event.is_set():
            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            start_time = perf_counter()
            line = sys.stdin.readline()
            end_time = perf_counter()
            if line == "":
                return
            self.submit_manual_text(
                line,
                start_monotonic_sec=start_time,
                end_monotonic_sec=end_time,
            )

    def _load_mock_file(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            raise FileNotFoundError(f"Utterance mock file not found: {path}")
        if path.suffix.lower() == ".json":
            return self._load_json_file(path)
        if path.suffix.lower() == ".jsonl":
            return self._load_jsonl_file(path)
        if path.suffix.lower() == ".txt":
            return self._load_txt_file(path)
        raise ValueError(f"Unsupported utterance mock file format: {path}")

    def _load_json_file(self, path: Path) -> list[dict[str, Any]]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Failed to parse utterance mock json {path}: {exc}") from exc

        if isinstance(data, dict):
            items = data.get("utterances", [])
        elif isinstance(data, list):
            items = data
        else:
            raise ValueError(f"Utterance mock json must be a list or an object with 'utterances': {path}")
        return self._normalize_mock_records(list(items))

    def _load_jsonl_file(self, path: Path) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Failed to parse utterance mock jsonl {path} at line {line_number}: {exc}"
                    ) from exc
                if not isinstance(payload, dict):
                    raise ValueError(f"Utterance mock jsonl record must be an object: {path}:{line_number}")
                items.append(payload)
        return self._normalize_mock_records(items)

    def _load_txt_file(self, path: Path) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as file:
            for index, line in enumerate(file):
                stripped = line.strip()
                if not stripped:
                    continue
                if "\t" in stripped:
                    parts = stripped.split("\t", 3)
                    if len(parts) == 4:
                        start_time_ms, end_time_ms, speaker, raw_text = parts
                        items.append(
                            {
                                "start_time_ms": float(start_time_ms),
                                "end_time_ms": float(end_time_ms),
                                "speaker": speaker,
                                "raw_text": raw_text,
                            }
                        )
                        continue
                # Fallback: one plain utterance per line, spaced by one second.
                items.append(
                    {
                        "start_time_ms": float(index * 1000.0),
                        "end_time_ms": float(index * 1000.0),
                        "speaker": self.speaker,
                        "raw_text": stripped,
                    }
                )
        return self._normalize_mock_records(items)

    def _normalize_mock_records(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for index, item in enumerate(items):
            start_time_ms = float(item.get("start_time_ms", index * 1000.0))
            end_time_ms = float(item.get("end_time_ms", start_time_ms))
            raw_text = str(item.get("raw_text", "")).strip()
            if not raw_text:
                continue
            normalized.append(
                {
                    "speaker": str(item.get("speaker", self.speaker)),
                    "start_time_ms": start_time_ms,
                    "end_time_ms": end_time_ms,
                    "raw_text": raw_text,
                    "asr_text": str(item.get("asr_text", raw_text)),
                    "language": str(item.get("language", self.language)),
                    "source_type": str(item.get("source_type", "mock")),
                    "metadata": dict(item.get("metadata", {}) or {}),
                }
            )
        return normalized
