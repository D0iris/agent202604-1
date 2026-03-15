"""Thread-safe latest-frame buffer with bounded capacity."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Lock

import numpy as np


@dataclass
class FramePacket:
    """Single captured frame and the metadata needed for pipeline timing."""

    frame_id: int
    timestamp: float
    frame: np.ndarray


class LatestFrameBuffer:
    """Bounded buffer that keeps the newest frames and drops stale ones."""

    def __init__(self, maxsize: int = 1, enable_frame_drop: bool = True) -> None:
        if maxsize < 1:
            raise ValueError("LatestFrameBuffer maxsize must be >= 1.")

        self.maxsize = maxsize
        self.enable_frame_drop = enable_frame_drop
        self._buffer: deque[FramePacket] = deque()
        self._dropped_frames = 0
        self._lock = Lock()

    def put_latest(self, packet: FramePacket) -> int:
        """Insert a new frame without blocking and drop old frames when configured."""

        dropped_now = 0
        with self._lock:
            if len(self._buffer) >= self.maxsize:
                if self.enable_frame_drop:
                    while len(self._buffer) >= self.maxsize:
                        self._buffer.popleft()
                        dropped_now += 1
                    self._buffer.append(packet)
                else:
                    dropped_now = 1
            else:
                self._buffer.append(packet)

            self._dropped_frames += dropped_now

        return dropped_now

    def get_latest(self) -> FramePacket | None:
        """Return the newest frame and discard any older buffered frames."""

        with self._lock:
            if not self._buffer:
                return None

            latest_packet = self._buffer.pop()
            stale_frames = len(self._buffer)
            if stale_frames:
                self._dropped_frames += stale_frames
                self._buffer.clear()

            return latest_packet

    def size(self) -> int:
        """Return the current number of buffered frames."""

        with self._lock:
            return len(self._buffer)

    def dropped_count(self) -> int:
        """Return the cumulative number of frames dropped by the buffer."""

        with self._lock:
            return self._dropped_frames
