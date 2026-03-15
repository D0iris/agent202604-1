"""Sliding blurry-ratio window."""

from __future__ import annotations

from collections import deque


class BlurWindow:
    """Track blurry-frame ratios over a short rolling window."""

    def __init__(self, window_ms: float = 1000.0) -> None:
        self.window_ms = float(window_ms)
        self._items: deque[tuple[float, bool]] = deque()

    def add(self, *, timestamp_ms: float, is_blurry: bool) -> None:
        self._items.append((timestamp_ms, is_blurry))
        cutoff = timestamp_ms - self.window_ms
        while self._items and self._items[0][0] < cutoff:
            self._items.popleft()

    def ratio(self) -> float:
        if not self._items:
            return 0.0
        blurry = sum(1 for _, is_blurry in self._items if is_blurry)
        return blurry / float(len(self._items))
