"""Shared time helpers and session clock."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter


def utc_now_iso() -> str:
    """Return the current UTC time in ISO-8601 format."""

    return datetime.now(timezone.utc).isoformat()


@dataclass
class SessionClock:
    """Convert monotonic runtime timestamps into session-relative milliseconds."""

    start_monotonic_sec: float
    start_wall_time_iso: str

    @classmethod
    def start(cls) -> "SessionClock":
        return cls(
            start_monotonic_sec=perf_counter(),
            start_wall_time_iso=utc_now_iso(),
        )

    def now_ms(self) -> float:
        return self.to_session_ms(perf_counter())

    def to_session_ms(self, monotonic_sec: float) -> float:
        return max(0.0, (monotonic_sec - self.start_monotonic_sec) * 1000.0)

