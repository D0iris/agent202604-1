"""Startup camera-check gate for runtime_v2."""

from __future__ import annotations


class CameraCheckStage:
    """Require stable basic quality before considering the task ready."""

    def __init__(self, required_ms: float = 2000.0) -> None:
        self.required_ms = float(required_ms)
        self._passed = False
        self._good_since_ms: float | None = None

    @property
    def passed(self) -> bool:
        return self._passed

    def update(
        self,
        *,
        timestamp_ms: float,
        blur_score: float,
        hand_visible: bool,
        object_visible: bool,
    ) -> bool:
        if self._passed:
            return True
        is_good = blur_score > 80.0 and hand_visible and object_visible
        if not is_good:
            self._good_since_ms = None
            return False
        if self._good_since_ms is None:
            self._good_since_ms = timestamp_ms
            return False
        if timestamp_ms - self._good_since_ms >= self.required_ms:
            self._passed = True
        return self._passed
