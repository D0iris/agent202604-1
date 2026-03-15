"""Shared writers for JSONL, video, and audio."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from shared.logging import get_logger


LOGGER = get_logger("shared.writers")


class JSONLWriter:
    """Append-only JSONL writer."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8", buffering=1)
        self._enabled = True

    def write_record(self, record: dict[str, Any]) -> None:
        if not self._enabled:
            return
        try:
            self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as exc:
            LOGGER.exception("jsonl write failed for %s: %s", self.path, exc)
            self._enabled = False
            self.close()

    def flush(self) -> None:
        if self._enabled:
            self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


class OpenCVVideoWriter:
    """MP4 writer for raw video."""

    def __init__(self, path: str | Path, fps: float, frame_size: tuple[int, int]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = cv2.VideoWriter(
            str(self.path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            frame_size,
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open video writer: {self.path}")

    def write_frame(self, frame_bgr: np.ndarray) -> None:
        self._writer.write(frame_bgr)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None


class WaveAudioWriter:
    """Simple PCM wave writer for audio chunks."""

    def __init__(self, path: str | Path, sample_rate: int, channels: int) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate
        self.channels = channels
        self._writer = wave.open(str(self.path), "wb")
        self._writer.setnchannels(channels)
        self._writer.setsampwidth(2)
        self._writer.setframerate(sample_rate)

    def write_chunk(self, samples: np.ndarray) -> None:
        pcm = np.clip(samples, -1.0, 1.0)
        if pcm.ndim == 1 and self.channels > 1:
            pcm = np.repeat(pcm[:, None], self.channels, axis=1)
        if pcm.ndim == 2 and pcm.shape[1] != self.channels:
            raise ValueError("Audio chunk channels do not match writer channels")
        pcm16 = (pcm * 32767.0).astype(np.int16)
        self._writer.writeframes(pcm16.tobytes())

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

