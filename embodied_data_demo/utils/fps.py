"""FPS measurement helpers for live video rendering."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from time import perf_counter


@dataclass
class FPSStats:
    """Instant and moving-average FPS values."""

    instant_fps: float
    average_fps: float


class FPSCounter:
    """Track per-frame FPS and a short moving average window."""

    def __init__(self, window_size: int = 30) -> None:
        self.window_size = window_size
        self._last_timestamp: float | None = None
        self._history: deque[float] = deque(maxlen=window_size)

    def update(self) -> FPSStats:
        """Update FPS statistics using the latest frame timestamp."""

        current_timestamp = perf_counter()
        if self._last_timestamp is None:
            self._last_timestamp = current_timestamp
            return FPSStats(instant_fps=0.0, average_fps=0.0)

        delta = current_timestamp - self._last_timestamp
        self._last_timestamp = current_timestamp
        instant_fps = 0.0 if delta <= 0.0 else 1.0 / delta
        self._history.append(instant_fps)

        average_fps = sum(self._history) / len(self._history) if self._history else 0.0
        return FPSStats(instant_fps=instant_fps, average_fps=average_fps)
