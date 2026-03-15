"""Sliding reason window for delayed reason appearance."""

from __future__ import annotations

from collections import deque

from runtime_v2.reason.reason_schema import ReasonClassification


class ReasonWindowTracker:
    """Track recent utterances and whether at least one contains a reason."""

    def __init__(self, window_size: int = 3) -> None:
        self.window_size = max(1, int(window_size))
        self._items: deque[ReasonClassification] = deque(maxlen=self.window_size)

    def add(self, classification: ReasonClassification) -> None:
        self._items.append(classification)

    def recent_items(self) -> list[ReasonClassification]:
        return list(self._items)

    def reason_present(self) -> bool:
        return any(item.reason_present for item in self._items)

    def latest_reason_type(self) -> str:
        for item in reversed(self._items):
            if item.reason_present:
                return item.reason_type
        return "none"
